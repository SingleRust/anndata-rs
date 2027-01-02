//! Chunked datasets: which chunks a read needs, and where their rows go.

use super::{
    SERIAL_BYTES, SERIAL_BYTES_FILTERED,
    codec::Codec,
    file::OpenFile,
    output::{Output, copy},
    source::{Pick, to_picks},
};
use crate::compress::stores_partial_chunks_unfiltered;
use anndata::{backend::run_isolated, data::utils::to_usize};
use hdf5::{dataset::Dataset, filters::Filter};
use libdeflater::Decompressor;
use rayon::prelude::*;
use std::{mem::MaybeUninit, ops::Range, sync::Mutex};

/// Decoded bytes kept per dataset for the next read.
pub(super) const MAX_KEPT_BYTES: usize = 8 * 1024 * 1024;

pub(super) struct Chunks {
    /// Row-major in the chunk grid.
    pub(super) locations: Vec<Location>,
    /// Chunks per band. A band is one row of the chunk grid.
    per_band: usize,
    chunk_bytes: usize,
    grid: Grid,
    filters: Vec<Codec>,
    pub(super) kept: Mutex<Kept>,
}

/// Decoded bands for the next read.
#[derive(Default)]
pub(super) struct Kept {
    end: usize,
    pub(super) bands: Vec<Band>,
}

#[derive(Clone, Copy)]
pub(super) struct Location {
    pub(super) offset: u64,
    pub(super) size: usize,
    /// Bit `i`: filter `i` was skipped.
    skipped: u32,
}

struct Grid {
    shape: Vec<usize>,
    chunk: Vec<usize>,
    item: usize,
}

pub(super) struct Band {
    index: usize,
    pub(super) bytes: Vec<u8>,
}

/// The needed rows of a band and their destination.
struct Piece<'a> {
    band: usize,
    rows: Range<usize>,
    out: Output<'a>,
}

#[derive(Default)]
struct Scratch {
    stored: Vec<u8>,
    partial: Vec<u8>,
    chunk: Vec<u8>,
    inflate: Option<Decompressor>,
}

/// `None`: one is not supported.
fn to_codecs(dataset: &Dataset, item: usize) -> Option<Vec<Codec>> {
    // `Dataset::filters` returns none if one is unknown.
    let filters = dataset.create_plist().ok()?.get_filters().ok()?;
    let to_codec = |filter: &Filter| match filter {
        Filter::Deflate(_) => Some(Codec::Deflate),
        Filter::Shuffle => Some(Codec::Shuffle(item)),
        Filter::Blosc(..) => Some(Codec::Blosc),
        _ => None,
    };
    filters.iter().map(to_codec).collect()
}

/// All chunks of the grid. `None`: some are missing, or the file is damaged.
fn find_chunks(dataset: &Dataset, chunk: &[usize], grid_shape: &[usize]) -> Option<Vec<Location>> {
    // Unwritten chunks have no location, and shapes can be damaged
    let n_chunks = grid_shape
        .iter()
        .try_fold(1_usize, |a, b| a.checked_mul(*b))?;
    if dataset.num_chunks()? != n_chunks {
        return None;
    }
    let mut slots: Vec<Option<Location>> = vec![None; n_chunks];
    let mut valid = true;
    dataset
        .chunks_visit(|info| {
            let mut index = Some(0);
            for ((&start, &c), &n) in info.offset.iter().zip(chunk).zip(grid_shape) {
                let start = to_usize(start);
                let position = start / c;
                index = index
                    .filter(|_| start.is_multiple_of(c) && position < n)
                    .map(|i| i * n + position);
            }
            let location = Location {
                offset: info.addr,
                size: to_usize(info.size),
                skipped: info.filter_mask,
            };
            let is_new = index.is_some_and(|i| slots[i].replace(location).is_none());
            valid &= is_new;
            0
        })
        .ok()?;
    let locations = slots.into_iter().collect::<Option<Vec<_>>>()?;
    valid.then_some(locations)
}

impl Chunks {
    pub(super) fn locate(dataset: &Dataset, shape: &[usize], item: usize) -> Option<Self> {
        let chunk = dataset.chunk()?;
        if chunk.len() != shape.len() || chunk.contains(&0) {
            return None;
        }
        let filters = to_codecs(dataset, item)?;
        if filters.len() > 2 || stores_partial_chunks_unfiltered(dataset)? {
            return None;
        }

        let grid_shape: Vec<usize> = shape
            .iter()
            .zip(&chunk)
            .map(|(&n, &c)| n.div_ceil(c))
            .collect();
        Some(Self {
            locations: find_chunks(dataset, &chunk, &grid_shape)?,
            per_band: grid_shape[1..].iter().product(),
            chunk_bytes: chunk.iter().product::<usize>().checked_mul(item)?,
            grid: Grid {
                shape: shape.to_vec(),
                chunk,
                item,
            },
            filters,
            kept: Mutex::default(),
        })
    }

    pub(super) fn read_rows(
        &self,
        file: &OpenFile,
        rows: Range<usize>,
        out: &mut [MaybeUninit<u8>],
    ) -> Option<()> {
        let row_bytes = out.len() / rows.len();
        let (size, total) = (self.grid.chunk[0], self.grid.shape[0]);
        let (first, last) = (rows.start / size, (rows.end - 1) / size);
        let used = |band: usize| {
            let start = band * size;
            rows.start.max(start) - start..rows.end.min(start + size) - start
        };
        if self.filters.is_empty() {
            let mut rest = out;
            let pieces = (first..=last).map(|band| {
                let rows = used(band);
                let (out, tail) = std::mem::take(&mut rest).split_at_mut(rows.len() * row_bytes);
                rest = tail;
                let out = Output::new(out);
                Piece { band, rows, out }
            });
            return self.read_pieces(file, &pieces.collect::<Vec<_>>(), SERIAL_BYTES);
        }

        let max_kept = MAX_KEPT_BYTES.max(out.len()) / (size * row_bytes).max(1);
        let mut kept = std::mem::take(&mut *self.kept.lock().ok()?);
        let is_next = rows.start > 0 && rows.start == kept.end;
        if !is_next {
            // Drop bands outside this read.
            kept.bands.retain(|x| (first..=last).contains(&x.index));
        }

        // Copy kept bands, collect the others.
        let mut rest = out;
        let mut pieces = Vec::with_capacity(last - first + 1);
        let mut unfinished = None;
        for band in first..=last {
            let rows = used(band);
            let bytes = rows.start * row_bytes..rows.end * row_bytes;
            let (out, tail) = std::mem::take(&mut rest).split_at_mut(bytes.len());
            rest = tail;
            if let Some(band) = kept.bands.iter().find(|x| x.index == band) {
                copy(&band.bytes[bytes], out);
            } else if band == last && rows.end < size.min(total - band * size) && max_kept > 0 {
                unfinished = Some((bytes, out));
            } else {
                let out = Output::new(out);
                pieces.push(Piece { band, rows, out });
            }
        }

        // Keep the last band if partly needed, and more after small reads.
        let n_missing = pieces.len() + usize::from(unfinished.is_some());
        let n_ahead = if is_next {
            self.n_ahead(n_missing, max_kept)
        } else {
            0
        };
        let ahead = (last + 1..total.div_ceil(size)).take(n_ahead);
        let whole = unfinished.iter().map(|_| last).chain(ahead);
        let whole = self.read_bands(file, pieces, whole, row_bytes)?;
        kept.end = rows.end;
        kept.bands.extend(whole);
        if let Some((bytes, out)) = unfinished {
            let band = kept.bands.iter().find(|x| x.index == last)?;
            copy(&band.bytes[bytes], out);
        }
        // Drop finished bands.
        kept.bands
            .retain(|x| x.index * size >= rows.end || x.index == last);
        if rows.end == total.min((last + 1) * size) {
            kept.bands.retain(|x| x.index != last);
        }
        *self.kept.lock().ok()? = kept;
        Some(())
    }

    /// Bands to decode for the next reads: as many as there are idle threads.
    fn n_ahead(&self, n_missing: usize, max_kept: usize) -> usize {
        if n_missing == 0 {
            return 0;
        }
        let n_tasks = rayon::current_num_threads().div_ceil(self.per_band);
        n_tasks
            .saturating_sub(n_missing)
            .min(max_kept.saturating_sub(1))
    }

    /// Read `pieces`, and return the bands `whole`.
    fn read_bands(
        &self,
        file: &OpenFile,
        pieces: Vec<Piece>,
        whole: impl Iterator<Item = usize>,
        row_bytes: usize,
    ) -> Option<Vec<Band>> {
        let (size, total) = (self.grid.chunk[0], self.grid.shape[0]);
        let mut decoded: Vec<(usize, usize, Vec<u8>)> = whole
            .map(|band| {
                let n = size.min(total - band * size);
                (band, n, Vec::with_capacity(n * row_bytes))
            })
            .collect();
        let mut pieces = pieces;
        pieces.extend(decoded.iter_mut().map(|(band, n, bytes)| Piece {
            band: *band,
            rows: 0..*n,
            out: Output::new(&mut bytes.spare_capacity_mut()[..*n * row_bytes]),
        }));
        self.read_pieces(file, &pieces, SERIAL_BYTES_FILTERED)?;
        drop(pieces);
        let bands = decoded.into_iter().map(|(index, n, mut bytes)| {
            // SAFETY: fully written by `read_pieces`.
            unsafe { bytes.set_len(n * row_bytes) };
            Band { index, bytes }
        });
        Some(bands.collect())
    }

    /// Read many ranges of rows: each chunk once.
    pub(super) fn pick_rows(
        &self,
        file: &OpenFile,
        rows: &[Range<usize>],
        row_bytes: usize,
        out: &Output,
    ) -> Option<()> {
        let size = self.grid.chunk[0];
        let picks = to_picks(rows, size, row_bytes);
        let bands: Vec<&[Pick]> = picks
            .chunk_by(|a, b| a.rows.start / size == b.rows.start / size)
            .collect();
        let read = |scratch: &mut Scratch, i: usize| {
            let (picks, i) = (bands[i / self.per_band], i % self.per_band);
            let band = picks[0].rows.start / size;
            let first = picks[0].rows.start;
            let end = picks.iter().map(|x| x.rows.end).max()?;
            let rows = first - band * size..end - band * size;
            let start = self.load_rows(
                file,
                self.locations[band * self.per_band + i],
                &rows,
                scratch,
            )?;
            let chunk_row = self.chunk_bytes / size;
            for x in picks {
                let n = x.rows.len();
                let from = &scratch.chunk[start + (x.rows.start - first) * chunk_row..];
                let to = x.to..x.to + n * row_bytes;
                if self.is_one_wide() {
                    // SAFETY: picks have separate places, the band has no other chunk.
                    copy(&from[..to.len()], unsafe { out.part(to) });
                } else {
                    self.grid.scatter(i, from, n, &out.sub(to));
                }
            }
            Some(())
        };
        let n_chunks = bands.len() * self.per_band;
        let (n_bytes, max_serial) = if self.filters.is_empty() {
            (out.len, SERIAL_BYTES)
        } else {
            (n_chunks * self.chunk_bytes, SERIAL_BYTES_FILTERED)
        };
        if n_chunks < 2 || n_bytes <= max_serial {
            let mut scratch = Scratch::default();
            return (0..n_chunks).try_for_each(|i| read(&mut scratch, i));
        }
        run_isolated(|| {
            (0..n_chunks)
                .into_par_iter()
                .try_for_each_init(Scratch::default, read)
        })
    }

    /// Whether chunks have the same layout as the output.
    fn is_one_wide(&self) -> bool {
        self.grid.shape[1..] == self.grid.chunk[1..]
    }

    /// Read all pieces, in parallel above `max_serial` bytes.
    fn read_pieces(&self, file: &OpenFile, pieces: &[Piece], max_serial: usize) -> Option<()> {
        let n_chunks = pieces.len() * self.per_band;
        let read = |scratch: &mut Scratch, i: usize| {
            self.read_chunk(file, &pieces[i / self.per_band], i % self.per_band, scratch)
        };
        let n_bytes: usize = pieces.iter().map(|x| x.out.len).sum();
        if n_chunks < 2 || n_bytes <= max_serial {
            let mut scratch = Scratch::default();
            return (0..n_chunks).try_for_each(|i| read(&mut scratch, i));
        }
        run_isolated(|| {
            (0..n_chunks)
                .into_par_iter()
                .try_for_each_init(Scratch::default, read)
        })
    }

    /// Read chunk `i` of a band.
    fn read_chunk(
        &self,
        file: &OpenFile,
        piece: &Piece,
        i: usize,
        scratch: &mut Scratch,
    ) -> Option<()> {
        let (rows, out) = (&piece.rows, &piece.out);
        let location = self.locations[piece.band * self.per_band + i];
        let is_plain = self.codecs(location).0.is_none();
        let row_bytes = self.chunk_bytes / self.grid.chunk[0];
        let needed = rows.start * row_bytes..rows.end * row_bytes;
        if is_plain && needed.end > location.size {
            return None;
        }

        // Same layout as the output: no copy needed.
        if self.is_one_wide() {
            // SAFETY: the band has no other chunk.
            let out = unsafe { out.part(0..out.len) };
            if is_plain {
                return file.read_into(location.offset + needed.start as u64, out);
            }
            if out.len() == self.chunk_bytes {
                return self.decode(file, location, out, scratch);
            }
        }

        let start = self.load_rows(file, location, rows, scratch)?;
        self.grid
            .scatter(i, &scratch.chunk[start..], rows.len(), out);
        Some(())
    }

    /// Read rows of a chunk into `scratch.chunk`. Returns where they start.
    fn load_rows(
        &self,
        file: &OpenFile,
        location: Location,
        rows: &Range<usize>,
        scratch: &mut Scratch,
    ) -> Option<usize> {
        let is_plain = self.codecs(location).0.is_none();
        let row_bytes = self.chunk_bytes / self.grid.chunk[0];
        let needed = rows.start * row_bytes..rows.end * row_bytes;
        if is_plain && needed.end > location.size {
            return None;
        }
        let mut chunk = std::mem::take(&mut scratch.chunk);
        chunk.clear();
        chunk.reserve(self.chunk_bytes);
        let (n, start) = if is_plain {
            (needed.len(), 0)
        } else {
            (self.chunk_bytes, needed.start)
        };
        let memory = &mut chunk.spare_capacity_mut()[..n];
        if is_plain {
            file.read_into(location.offset + needed.start as u64, memory)?;
        } else {
            self.decode(file, location, memory, scratch)?;
        }
        // SAFETY: fully written on success.
        unsafe { chunk.set_len(n) };
        scratch.chunk = chunk;
        Some(start)
    }

    fn decode(
        &self,
        file: &OpenFile,
        location: Location,
        out: &mut [MaybeUninit<u8>],
        scratch: &mut Scratch,
    ) -> Option<()> {
        let (first, second) = self.codecs(location);
        let Some(first) = first else {
            if location.size != out.len() {
                return None;
            }
            return file.read_into(location.offset, out);
        };
        let Scratch {
            stored,
            partial,
            inflate,
            ..
        } = scratch;
        file.read(location.offset, location.size, stored)?;
        match second {
            None => first.decode(stored, out, inflate),
            Some(second) => {
                partial.clear();
                partial.reserve(out.len());
                let memory = &mut partial.spare_capacity_mut()[..out.len()];
                second.decode(stored, memory, inflate)?;
                // SAFETY: fully written on success.
                unsafe { partial.set_len(out.len()) };
                first.decode(partial, out, inflate)
            }
        }
    }

    fn codecs(&self, location: Location) -> (Option<Codec>, Option<Codec>) {
        let mut applied = (0..)
            .zip(&self.filters)
            .filter(|(i, _)| location.skipped & (1 << i) == 0)
            .map(|(_, codec)| *codec);
        (applied.next(), applied.next())
    }
}

impl Grid {
    /// Copy the first `n_rows` of chunk `i` to their place, without padding.
    fn scatter(&self, i: usize, chunk: &[u8], n_rows: usize, out: &Output) {
        let last = self.shape.len() - 1;
        // Position in the band and used size.
        let mut origin = vec![0; last + 1];
        let mut rest = i;
        for axis in (1..=last).rev() {
            let n = self.shape[axis].div_ceil(self.chunk[axis]);
            origin[axis] = rest % n * self.chunk[axis];
            rest /= n;
        }
        let mut used: Vec<usize> = (0..=last)
            .map(|axis| self.chunk[axis].min(self.shape[axis] - origin[axis]))
            .collect();
        used[0] = n_rows;

        let run = used[last] * self.item;
        let n_runs: usize = used[..last].iter().product();
        for run_index in 0..n_runs {
            let (mut from, mut to) = (0, origin[last]);
            let (mut chunk_stride, mut band_stride) = (self.chunk[last], self.shape[last]);
            let mut rest = run_index;
            for axis in (0..last).rev() {
                let position = rest % used[axis];
                rest /= used[axis];
                from += position * chunk_stride;
                to += (origin[axis] + position) * band_stride;
                chunk_stride *= self.chunk[axis];
                band_stride *= self.shape[axis];
            }
            let (from, to) = (from * self.item, to * self.item);
            // SAFETY: chunks and runs do not overlap.
            copy(&chunk[from..from + run], unsafe { out.part(to..to + run) });
        }
    }
}
