//! Which parts of arrays and sparse matrices to load.

use super::{
    RemoteStore,
    cache::{Limits, Part},
    requests::Wanted,
};
use crate::{ZarrDataset, ZarrGroup, select};
use anndata::{
    backend::{BackendData, DatasetOp, GroupOp, Value},
    data::{SelectInfoBounds, SelectInfoElem, SelectInfoElemBounds, utils::to_usize},
};
use anyhow::Result;
use ndarray::{Array, ArrayD, Axis, Dimension, Ix1};
use std::ops::Range;
use zarrs::array::{ArrayShardedExt, ArrayShardedReadableExt, ArraySubset};
use zarrs_storage::{StoreKey, byte_range::ByteRange};

/// Guess for a string.
const STRING_BYTES: u64 = 16;

/// Contiguous rows to read, and which of them to keep.
struct Piece {
    subset: ArraySubset,
    /// Per axis, relative to `subset`. Empty: all.
    picks: Vec<SelectInfoElem>,
}

fn to_selection(subset: &ArraySubset) -> Vec<SelectInfoElem> {
    let ranges = subset.to_ranges().into_iter();
    ranges
        .map(|x| (to_usize(x.start)..to_usize(x.end)).into())
        .collect()
}

/// The part of an axis to read, and which of it to keep. `None`: all.
fn to_range(selected: &SelectInfoElemBounds) -> (Range<u64>, Option<Vec<usize>>) {
    if let SelectInfoElemBounds::Slice(x) = selected
        && x.step == 1
    {
        return (x.start as u64..x.end as u64, None);
    }
    let mut picks = selected.to_vec();
    let start = picks.iter().min().map_or(0, |x| *x);
    let end = picks.iter().max().map_or(0, |x| *x + 1);
    for x in &mut picks {
        *x -= start;
    }
    (start as u64..end as u64, Some(picks))
}

/// Chunks next to each other, and the rows to keep of them. A chunk has `unit` rows, a run up to
/// `max_rows`.
fn to_runs(
    sorted_rows: impl Iterator<Item = u64>,
    unit: u64,
    max_rows: u64,
) -> Vec<(Range<u64>, Vec<u64>)> {
    let mut runs: Vec<(Range<u64>, Vec<u64>)> = Vec::new();
    for row in sorted_rows {
        let chunk = row / unit;
        match runs.last_mut() {
            Some((chunks, run))
                if chunk <= chunks.end && (chunk + 1 - chunks.start) * unit <= max_rows =>
            {
                chunks.end = chunk + 1;
                run.push(row);
            }
            _ => runs.push((chunk..chunk + 1, vec![row])),
        }
    }
    runs
}

/// Cut at multiples of `step`.
fn split(range: Range<u64>, step: u64) -> impl Iterator<Item = Range<u64>> {
    let parts = range.start / step..range.end.div_ceil(step);
    parts.map(move |i| range.start.max(i * step)..range.end.min((i + 1) * step))
}

impl ZarrDataset {
    fn item_bytes(&self) -> u64 {
        let size = self.dataset.data_type().fixed_size();
        size.map_or(STRING_BYTES, |x| x as u64)
    }

    /// Number of rows in a chunk, and in a whole shard if it is small.
    fn unit_rows(&self, limits: Limits) -> Result<(u64, u64)> {
        let origin = vec![0; self.dataset.dimensionality()];
        let shard = self.dataset.chunk_shape(&origin)?;
        let bytes = shard.iter().map(|x| x.get()).product::<u64>() * self.item_bytes();
        let chunk = self.dataset.subchunk_shape();
        let chunk = chunk.map_or(shard[0], |x| x[0]).get();
        let is_small = bytes <= limits.shard_bytes;
        Ok((chunk, if is_small { shard[0].get() } else { chunk }))
    }

    /// The parts of objects needed for `subset`.
    fn wanted(&self, remote: &RemoteStore, subset: &ArraySubset) -> Result<Vec<Wanted>> {
        let array = &self.dataset;
        let is_sharded = array.is_exclusively_sharded();
        let is_compressed = !array.codecs().bytes_to_bytes_codecs().is_empty();
        let chunk = array.subchunk_shape();
        let chunk_items = chunk.iter().flat_map(|x| x.iter().map(|x| x.get()));
        let chunk_items: u64 = chunk_items.product();
        let mut wanted = Vec::new();
        let mut shards = Vec::new();
        for i in &array
            .chunks_in_array_subset(subset)?
            .map_or_else(Vec::new, |x| x.indices().into_iter().collect())
        {
            let bounds = array.chunk_subset_bounded(i)?;
            let overlap = bounds.overlap(subset)?;
            let is_whole = overlap == bounds;
            let bytes = bounds.num_elements() * self.item_bytes();
            let key = array.chunk_key(i);
            if is_sharded && !(is_whole && bytes <= remote.shared.limits.shard_bytes) {
                shards.push((key, overlap));
            } else if is_sharded || is_whole || is_compressed {
                // Shards: each chunk, and the index
                let n_chunks = to_usize(bounds.num_elements().div_ceil(chunk_items));
                let n_reads = if is_sharded { n_chunks + 1 } else { 1 };
                wanted.push(Wanted {
                    key,
                    part: Part::Full,
                    n_reads,
                });
            }
        }
        if !shards.is_empty() {
            wanted.extend(self.wanted_in_shards(remote, shards)?);
        }
        Ok(wanted)
    }

    /// Single chunks of shards. Loads the indexes, which have their places.
    fn wanted_in_shards(
        &self,
        remote: &RemoteStore,
        shards: Vec<(StoreKey, ArraySubset)>,
    ) -> Result<Vec<Wanted>> {
        let array = &self.dataset;
        let Some(chunk) = array.subchunk_shape() else {
            return Ok(Vec::new());
        };
        let shard = array.chunk_shape(&vec![0; array.dimensionality()])?;
        let n_chunks: u64 = shard
            .iter()
            .zip(&*chunk)
            .map(|(a, b)| a.get() / *b)
            .product();
        // Offset and size of each chunk, and a checksum
        let index = Part::Tail(16 * n_chunks + 4);
        let indexes = shards.iter().map(|x| Wanted {
            key: x.0.clone(),
            part: index.clone(),
            n_reads: 1,
        });
        RemoteStore::wait(remote.load(indexes.collect()))?;
        let grid = array.subchunk_grid();
        let mut wanted = Vec::new();
        for (key, overlap) in shards {
            let chunks = grid.chunks_in_array_subset(&overlap)?;
            for i in &chunks.map_or_else(Vec::new, |x| x.indices().into_iter().collect()) {
                if let Some(ByteRange::FromStart(start, Some(n))) =
                    array.subchunk_byte_range(&self.cache, i)?
                {
                    wanted.push(Wanted {
                        key: key.clone(),
                        part: Part::Range(start..start.saturating_add(n)),
                        n_reads: 1,
                    });
                }
            }
        }
        Ok(wanted)
    }

    /// What to read for a selection, and the order of its rows if it is not sorted.
    fn pieces(
        &self,
        bounds: &SelectInfoBounds<'_>,
        limits: Limits,
    ) -> Result<(Vec<Piece>, Option<Vec<usize>>)> {
        let (ranges, mut picks): (Vec<_>, Vec<_>) = bounds.iter().map(to_range).unzip();
        let rows = ranges[0].clone();
        let picked = picks[0].take();
        let columns = ranges[1..].iter().map(|x| x.end - x.start);
        let row_bytes = (columns.product::<u64>() * self.item_bytes()).max(1);
        let (chunk_rows, shard_rows) = self.unit_rows(limits)?;
        let unit = if picked.is_some() {
            chunk_rows
        } else {
            shard_rows
        };
        let step = (limits.piece_bytes / row_bytes / unit).max(1) * unit;
        let to_piece = |rows: Range<u64>, picked: Option<Vec<usize>>| {
            let mut ranges = ranges.clone();
            ranges[0] = rows;
            let mut picks = picks.clone();
            picks[0] = picked;
            if picks.iter().all(Option::is_none) {
                picks.clear();
            }
            let picks = picks.into_iter();
            Piece {
                subset: ArraySubset::new_with_ranges(&ranges),
                picks: picks
                    .map(|x| x.map_or_else(SelectInfoElem::full, Into::into))
                    .collect(),
            }
        };
        let Some(picked) = picked else {
            let pieces = if rows.end - rows.start <= step {
                vec![to_piece(rows, None)]
            } else {
                split(rows, step).map(|x| to_piece(x, None)).collect()
            };
            return Ok((pieces, None));
        };

        // Only chunks with picked rows
        let mut order: Vec<usize> = (0..picked.len()).collect();
        order.sort_by_key(|i| picked[*i]);
        let sorted = order.iter().map(|i| rows.start + picked[*i] as u64);
        let pieces = to_runs(sorted, unit, step).into_iter();
        let pieces = pieces.map(|(chunks, run)| {
            let start = rows.start.max(chunks.start * unit);
            let end = rows.end.min(chunks.end * unit);
            let picked = run.iter().map(|x| to_usize(x - start)).collect();
            to_piece(start..end, Some(picked))
        });
        let mut places = vec![0; order.len()];
        for (place, i) in order.iter().enumerate() {
            places[*i] = place;
        }
        Ok((pieces.collect(), (!order.is_sorted()).then_some(places)))
    }

    /// Load the chunks of `selection`. `None`: they are ready for the normal read.
    pub(crate) fn read_remote<T, S, D>(
        &self,
        remote: &RemoteStore,
        selection: &[S],
    ) -> Result<Option<Array<T, D>>>
    where
        T: BackendData,
        S: AsRef<SelectInfoElem>,
        D: Dimension,
    {
        remote.check_process()?;
        let bounds = SelectInfoBounds::new(&selection, &self.shape())?;
        let mut shape = bounds.out_shape().as_ref().to_vec();
        if shape.is_empty() {
            return Ok(None);
        }
        if shape.contains(&0) {
            return Ok(Some(
                Array::from_shape_vec(shape, vec![])?.into_dimensionality()?,
            ));
        }
        let (pieces, places) = self.pieces(&bounds, remote.shared.limits)?;
        if let [Piece { subset, picks }] = pieces.as_slice()
            && picks.is_empty()
        {
            RemoteStore::wait(remote.load(self.wanted(remote, subset)?))?;
            self.load_next(remote, subset)?;
            return Ok(None);
        }

        let mut data: Vec<T> = Vec::with_capacity(shape.iter().product());
        let bytes = |x: &Piece| x.subset.num_elements() * self.item_bytes();
        let (mut n_loaded, mut bytes_ahead) = (0, 0);
        for (i, piece) in pieces.iter().enumerate() {
            let mut wanted = Vec::new();
            while let Some(next) = pieces.get(n_loaded)
                && (n_loaded <= i || bytes_ahead < 2 * remote.shared.limits.piece_bytes)
            {
                wanted.extend(self.wanted(remote, &next.subset)?);
                bytes_ahead += bytes(next);
                n_loaded += 1;
            }
            drop(remote.load(wanted));
            let mut part: ArrayD<T> = self.read_array_slice(&to_selection(&piece.subset))?;
            if !piece.picks.is_empty() {
                part = select(part.view(), &piece.picks)?;
            }
            bytes_ahead -= bytes(piece);
            if part.is_standard_layout() {
                data.append(&mut part.into_raw_vec_and_offset().0);
            } else {
                data.extend(part);
            }
        }
        shape[0] = data.len() / shape[1..].iter().product::<usize>();
        let mut array = ArrayD::from_shape_vec(shape, data)?;
        if let Some(places) = places {
            array = array.select(Axis(0), &places);
        }
        Ok(Some(array.into_dimensionality()?))
    }

    /// Load sorted ranges of a 1D array: the first ones now.
    fn load_ranges(&self, remote: &RemoteStore, ranges: &[Range<u64>]) -> Result<()> {
        let size = self.dataset.shape()[0];
        let limits = remote.shared.limits;
        let (unit, shard) = self.unit_rows(limits)?;
        let max = (limits.piece_bytes / self.item_bytes() / shard).max(1) * shard;
        let mut runs: Vec<Range<u64>> = Vec::new();
        // Broken ranges fail when they are read
        for range in ranges.iter().filter(|x| x.start < x.end && x.end <= size) {
            let start = range.start / unit * unit;
            let end = range.end.next_multiple_of(unit).min(size);
            match runs.last_mut() {
                Some(last) if start <= last.end => last.end = last.end.max(end),
                _ => runs.push(start..end),
            }
        }
        let (mut now, mut later) = (Vec::new(), Vec::new());
        let mut bytes = 0;
        for piece in runs.into_iter().flat_map(|x| split(x, max)) {
            bytes += (piece.end - piece.start) * self.item_bytes();
            let wanted = self.wanted(remote, &ArraySubset::new_with_ranges(&[piece]))?;
            let is_first = bytes <= 2 * limits.piece_bytes;
            if is_first { &mut now } else { &mut later }.extend(wanted);
        }
        remote.plan(later);
        drop(remote.load(now));
        Ok(())
    }

    /// Load ahead if blocks are read in order.
    fn load_next(&self, remote: &RemoteStore, subset: &ArraySubset) -> Result<()> {
        let mut ranges = subset.to_ranges();
        let n_rows = self.dataset.shape()[0];
        let rows = ranges[0].clone();
        let bytes = subset.num_elements() * self.item_bytes();
        if rows.end == n_rows || bytes > remote.shared.limits.ahead_bytes {
            return Ok(());
        }
        let row_bytes = bytes / (rows.end - rows.start);
        let (path, (_, unit)) = (
            self.dataset.path().as_str(),
            self.unit_rows(remote.shared.limits)?,
        );
        let mut state = remote.shared.lock();
        let next = state.next_rows(path, rows, row_bytes, n_rows, unit);
        drop(state);
        if let Some(next) = next {
            ranges[0] = next;
            if let Ok(next) = self.wanted(remote, &ArraySubset::new_with_ranges(&ranges)) {
                drop(remote.load(next));
            }
        }
        Ok(())
    }
}

impl ZarrGroup {
    /// Load the selected rows of a sparse matrix, or columns if it is CSC.
    pub(crate) fn load_selection<S>(&self, remote: &RemoteStore, selection: &[S]) -> Result<()>
    where
        S: AsRef<SelectInfoElem>,
    {
        remote.check_process()?;
        let attributes = self.group.attributes();
        let axis = match attributes.get("encoding-type").and_then(Value::as_str) {
            Some("csr_matrix") => 0,
            Some("csc_matrix") => 1,
            _ => return Ok(()),
        };
        let size = attributes.get("shape").and_then(|x| x.get(axis)?.as_u64());
        let (Some(size), Some(rows)) = (size, selection.get(axis)) else {
            return Ok(());
        };
        let rows = SelectInfoElemBounds::new(rows, to_usize(size))?;
        if matches!(&rows, SelectInfoElemBounds::Slice(x) if x.step == 1) {
            return Ok(());
        }
        let mut rows = rows.to_vec();
        if rows.is_sorted_by(|a, b| a + 1 == *b) {
            return Ok(());
        }
        rows.sort_unstable();
        rows.dedup();
        // Start and end of each run of rows
        let mut ends = Vec::new();
        for i in rows {
            if ends.last() == Some(&i) {
                ends.pop();
            } else {
                ends.push(i);
            }
            ends.push(i + 1);
        }
        let indptr = self.open_dataset("indptr")?;
        let offsets = indptr.read_array_slice_cast::<u64, Ix1, _>(&[SelectInfoElem::from(ends)])?;
        let offsets = offsets.into_raw_vec_and_offset().0;
        let (ranges, _) = offsets.as_chunks::<2>();
        let ranges: Vec<_> = ranges.iter().map(|x| x[0]..x[1]).collect();
        for name in ["indices", "data"] {
            self.open_dataset(name)?.load_ranges(remote, &ranges)?;
        }
        Ok(())
    }
}
