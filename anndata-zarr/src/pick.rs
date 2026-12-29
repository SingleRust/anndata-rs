//! Reads local chunks: each is decoded once, and only one per thread is in memory.

use super::{
    ZarrDataset,
    decode::{Decoder, as_bytes},
    to_array_subset,
};
use anndata::{
    backend::{BackendData, DatasetOp, ScalarType, advise_huge_pages, run_isolated},
    data::{DynArray, SelectInfoBounds},
};
use anyhow::{Context, Result, ensure};
use ndarray::{Array1, ArrayD};
use rayon::prelude::*;
use std::{
    borrow::Cow,
    fs::File,
    io::{ErrorKind, Read, Seek, SeekFrom},
    marker::PhantomData,
    ops::Range,
    path::Path,
};
use zarrs::{
    array::{
        ArrayBytes, ArrayShardedExt, ArrayShardedReadableExt, ArrayToBytesCodecTraits, ChunkShape,
        CodecChain, CodecMetadataOptions, CodecOptions, ElementOwned,
        codec::ShardingCodecConfiguration,
    },
    metadata::ConfigurationSerialize,
    plugin::ExtensionName,
};

/// Items next to each other, in a chunk and in the output.
struct Run {
    chunk: usize,
    /// Start in the chunk.
    from: usize,
    /// Start in the output.
    to: usize,
    len: usize,
}

/// Cut `ranges` at chunks of `size`, sorted by chunk.
fn to_runs(ranges: impl IntoIterator<Item = Range<usize>>, size: usize) -> Vec<Run> {
    let mut runs = Vec::new();
    let mut to = 0;
    for mut range in ranges {
        while !range.is_empty() {
            let from = range.start % size;
            let len = range.len().min(size - from);
            let chunk = range.start / size;
            runs.push(Run {
                chunk,
                from,
                to,
                len,
            });
            to += len;
            range.start += len;
        }
    }
    runs.sort_by_key(|x| x.chunk);
    runs
}

/// Memory that several threads fill, each another part.
struct Output<'a, E> {
    start: *mut E,
    len: usize,
    data: PhantomData<&'a mut [E]>,
}

// SAFETY: threads only get parts, see `part`.
unsafe impl<E: Send> Sync for Output<'_, E> {}

impl<'a, E> Output<'a, E> {
    fn new(data: &'a mut [E]) -> Self {
        advise_huge_pages(data);
        Self {
            start: data.as_mut_ptr(),
            len: data.len(),
            data: PhantomData,
        }
    }

    /// # Safety
    ///
    /// Nothing else may use this part at the same time.
    #[allow(clippy::mut_from_ref, reason = "see above")]
    unsafe fn part(&self, start: usize, len: usize) -> &mut [E] {
        assert!(start <= self.len && len <= self.len - start);
        // SAFETY: within the data. The caller ensures the rest.
        unsafe { std::slice::from_raw_parts_mut(self.start.add(start), len) }
    }

    /// Copy the parts in `runs`, one list per axis, to what begins at `start`.
    ///
    /// # Safety
    ///
    /// Nothing else may use the places in `runs` at the same time.
    unsafe fn copy(
        &self,
        (from, from_shape): (&[E], &[usize]),
        (start, shape): (usize, &[usize]),
        runs: &[&[Run]],
    ) where
        E: Clone,
    {
        let [first, rest @ ..] = runs else {
            // A single value. SAFETY: see above.
            unsafe { self.part(start, 1) }.clone_from_slice(from);
            return;
        };
        let from_step: usize = from_shape[1..].iter().product();
        let step: usize = shape[1..].iter().product();
        for x in *first {
            if rest.is_empty() {
                // SAFETY: see above.
                let to = unsafe { self.part(start + x.to, x.len) };
                to.clone_from_slice(&from[x.from..x.from + x.len]);
                continue;
            }
            for i in 0..x.len {
                let from = (
                    &from[(x.from + i) * from_step..][..from_step],
                    &from_shape[1..],
                );
                let to = (start + (x.to + i) * step, &shape[1..]);
                // SAFETY: see above.
                unsafe { self.copy(from, to, rest) };
            }
        }
    }
}

/// Items that are next to each other in a chunk and in the output.
struct Block {
    from: usize,
    to: usize,
    len: usize,
}

impl Block {
    /// `None`: `runs` are several blocks.
    fn new(runs: &[&[Run]], chunk: &[usize], out: &[usize]) -> Option<Self> {
        let Some(([rows], others)) = runs.split_first() else {
            let is_single_value = runs.is_empty();
            return is_single_value.then_some(Self {
                from: 0,
                to: 0,
                len: 1,
            });
        };
        let is_whole = |(runs, n): (&&[Run], &usize)| matches!(runs, [x] if x.len == *n);
        if chunk[1..] != out[1..] || !others.iter().zip(&chunk[1..]).all(is_whole) {
            return None;
        }
        let step: usize = chunk[1..].iter().product();
        Some(Self {
            from: rows.from * step,
            to: rows.to * step,
            len: rows.len * step,
        })
    }
}

/// Reused for several chunks.
struct Scratch<E> {
    encoded: Vec<u8>,
    items: Vec<E>,
}

/// The parts that can be decoded alone: chunks, or those in shards.
struct Units {
    shape: Vec<usize>,
    size: usize,
    in_shards: bool,
    /// Codecs of the parts of shards. `None`: use `zarrs`, which copies the data more often.
    codecs: Option<(CodecChain, ChunkShape)>,
    /// `None`: use `zarrs`.
    decoder: Option<Decoder>,
}

/// Damaged metadata can have any size.
const MAX_CHUNK_BYTES: usize = 1 << 30;

impl ZarrDataset {
    /// `None` if they have different shapes.
    fn units<E: BackendData>(&self) -> Option<Units> {
        let array = &self.dataset;
        if array.chunk_grid().name_v3().as_deref() != Some("regular") {
            return None;
        }
        let in_shards = array.is_sharded() && array.codecs().bytes_to_bytes_codecs().is_empty();
        let grid = if in_shards {
            array.subchunk_grid()
        } else {
            array.chunk_grid().clone()
        };
        let shape = grid.chunk_shape(&vec![0; array.dimensionality()]).ok()??;
        let shape = shape.iter().map(|x| usize::try_from(x.get()).ok());
        let shape = shape.collect::<Option<Vec<_>>>()?;
        let size = shape.iter().try_fold(1_usize, |x, y| x.checked_mul(*y))?;
        let codecs = self.shard_codecs();
        let has_decoder = size.checked_mul(size_of::<E>())? <= MAX_CHUNK_BYTES
            && self.dtype().is_ok_and(|x| x == E::DTYPE)
            && array.storage_transformers().create_metadatas().is_empty()
            && self.store.remote.is_none();
        let decoder = match &codecs {
            _ if !has_decoder => None,
            Some((codecs, _)) => Decoder::new(codecs, E::DTYPE),
            None if array.is_sharded() => None,
            None => Decoder::new(&array.codecs(), E::DTYPE),
        };
        Some(Units {
            shape,
            size,
            in_shards,
            codecs,
            decoder,
        })
    }

    fn shard_codecs(&self) -> Option<(CodecChain, ChunkShape)> {
        let array = &self.dataset;
        if !array.is_exclusively_sharded() {
            return None;
        }
        let codec = array.codecs().array_to_bytes_codec().clone();
        let config = codec.configuration_v3(&CodecMetadataOptions::default())?;
        match ShardingCodecConfiguration::try_from_configuration(config).ok()? {
            ShardingCodecConfiguration::V1(x) => {
                Some((CodecChain::from_metadata(&x.codecs).ok()?, x.chunk_shape))
            }
            _ => None,
        }
    }

    /// Decode the items from `start` to `out`. `false`: the chunk is missing, or only
    /// [`Self::read_unit`] can do it.
    fn decode_unit<E: BackendData>(
        &self,
        units: &Units,
        chunk: &[u64],
        encoded: &mut Vec<u8>,
        start: usize,
        out: &mut [E],
    ) -> Result<bool> {
        let Some(decoder) = units.decoder else {
            return Ok(false);
        };
        let is_whole = out.len() == units.size;
        if !is_whole && matches!(decoder, Decoder::Zstd) {
            return Ok(false);
        }
        let in_shard;
        let encoded = if units.in_shards {
            let array = &self.dataset;
            let Some(bytes) = array.retrieve_encoded_subchunk(&self.cache, chunk)? else {
                return Ok(false);
            };
            in_shard = bytes;
            &in_shard
        } else {
            let path = self.store.path.join(self.dataset.chunk_key(chunk).as_str());
            let Some(mut file) = open_file(&path)? else {
                return Ok(false);
            };
            if matches!(decoder, Decoder::Raw) {
                let len = file.metadata()?.len();
                let is_valid = len == (units.size * size_of::<E>()) as u64;
                ensure!(is_valid, "a chunk has the wrong size");
                file.seek(SeekFrom::Start((start * size_of::<E>()) as u64))?;
                file.read_exact(as_bytes(out))?;
                return Ok(true);
            }
            encoded.clear();
            file.read_to_end(encoded)?;
            encoded
        };
        if is_whole {
            decoder.decode(encoded, as_bytes(out))?;
            return Ok(true);
        }
        decoder.decode_part(encoded, units.size, start, out)
    }

    fn read_unit<'a, E: ElementOwned + BackendData + Default>(
        &self,
        units: &Units,
        chunk: &[u64],
        scratch: &'a mut Scratch<E>,
    ) -> Result<Cow<'a, [E]>> {
        let array = &self.dataset;
        let options = CodecOptions::default();
        if units.decoder.is_some() {
            let Scratch { encoded, items } = scratch;
            items.resize(units.size, E::default());
            if self.decode_unit(units, chunk, encoded, 0, items)? {
                return Ok(Cow::Borrowed(items));
            }
        }
        let items: Vec<E> = if !units.in_shards {
            array.retrieve_chunk_opt(chunk, &options)?
        } else if let Some((codecs, shape)) = &units.codecs {
            let (dtype, fill) = (array.data_type(), array.fill_value());
            let size = shape.iter().map(|x| x.get()).product();
            let bytes = match array.retrieve_encoded_subchunk(&self.cache, chunk)? {
                Some(bytes) => codecs.decode(bytes.into(), shape, dtype, fill, &options)?,
                None => ArrayBytes::new_fill_value(dtype, size, fill)?,
            };
            bytes.validate(size, dtype)?;
            E::from_array_bytes(dtype, bytes)?
        } else {
            array.retrieve_subchunk_opt(&self.cache, chunk, &options)?
        };
        ensure!(items.len() == units.size, "a chunk has the wrong size");
        Ok(items.into())
    }

    /// Call `read` for the chunks with `runs`, one list per axis.
    fn for_each_unit<E, F>(runs: &[Vec<Run>], read: F) -> Result<()>
    where
        E: Send,
        F: Fn(&[u64], &[&[Run]], &mut Scratch<E>) -> Result<()> + Sync,
    {
        let by_chunk = |x: &Vec<Run>| -> Vec<Range<usize>> {
            let mut end = 0;
            let groups = x.chunk_by(|a, b| a.chunk == b.chunk);
            groups
                .map(|x| {
                    end += x.len();
                    end - x.len()..end
                })
                .collect()
        };
        let groups: Vec<Vec<Range<usize>>> = runs.iter().map(by_chunk).collect();
        let n_chunks: usize = groups.iter().map(Vec::len).product();
        let scratch = || Scratch {
            encoded: Vec::new(),
            items: Vec::new(),
        };
        run_isolated(|| {
            let chunks = (0..n_chunks).into_par_iter();
            chunks.try_for_each_init(scratch, |scratch, mut i| {
                let mut picked = Vec::with_capacity(runs.len());
                for (runs, groups) in runs.iter().zip(&groups).rev() {
                    picked.push(&runs[groups[i % groups.len()].clone()]);
                    i /= groups.len();
                }
                picked.reverse();
                let chunk: Vec<u64> = picked.iter().map(|x| x[0].chunk as u64).collect();
                read(&chunk, &picked, scratch)
            })
        })
    }

    /// `shape`: of the output.
    fn read_runs<E>(&self, units: &Units, runs: &[Vec<Run>], shape: &[usize]) -> Result<Vec<E>>
    where
        E: ElementOwned + BackendData + Default,
    {
        let mut data = vec![E::default(); shape.iter().product()];
        let out = Output::new(&mut data);
        Self::for_each_unit::<E, _>(runs, |chunk, picked, scratch| {
            if units.decoder.is_some()
                && let Some(block) = Block::new(picked, &units.shape, shape)
            {
                // SAFETY: each place in the output is in one run.
                let out = unsafe { out.part(block.to, block.len) };
                if self.decode_unit(units, chunk, &mut scratch.encoded, block.from, out)? {
                    return Ok(());
                }
            }
            let items = self.read_unit(units, chunk, scratch)?;
            // SAFETY: as above.
            unsafe { out.copy((&items, &units.shape), (0, shape), picked) };
            Ok(())
        })?;
        Ok(data)
    }

    /// Read a selection. `None`: not possible for these chunks, or not faster than `zarrs`.
    pub(super) fn read_picked<E>(&self, bounds: &SelectInfoBounds) -> Result<Option<ArrayD<E>>>
    where
        E: ElementOwned + BackendData + Default,
    {
        let Some(units) = self.units::<E>() else {
            return Ok(None);
        };
        let is_block = to_array_subset(bounds).is_some();
        if is_block && units.decoder.is_none() && !self.dataset.is_sharded() {
            return Ok(None);
        }
        let runs = bounds.iter().zip(&units.shape);
        let runs: Vec<_> = runs
            .map(|(x, size)| to_runs(x.to_ranges(), *size))
            .collect();
        let shape = bounds.out_shape().as_ref().to_vec();
        let data = self.read_runs(&units, &runs, &shape)?;
        Ok(Some(ArrayD::from_shape_vec(shape, data)?))
    }

    /// Read ranges of a 1D array. `None`: not possible for these chunks.
    pub(super) fn read_picked_ranges<T: BackendData>(
        &self,
        ranges: &[Range<usize>],
    ) -> Result<Option<Vec<T>>> {
        let n = self.dataset.shape();
        ensure!(n.len() == 1, "expecting an array with one dimension");
        ensure!(
            ranges
                .iter()
                .all(|x| x.start <= x.end && x.end as u64 <= n[0]),
            "a range is out of bounds"
        );
        macro_rules! read {
            ($ty:ty) => {
                self.convert_ranges::<$ty, T>(ranges)
            };
        }
        match self.dtype()? {
            ScalarType::I8 => read!(i8),
            ScalarType::I16 => read!(i16),
            ScalarType::I32 => read!(i32),
            ScalarType::I64 => read!(i64),
            ScalarType::U8 => read!(u8),
            ScalarType::U16 => read!(u16),
            ScalarType::U32 => read!(u32),
            ScalarType::U64 => read!(u64),
            ScalarType::F32 => read!(f32),
            ScalarType::F64 => read!(f64),
            ScalarType::Bool => read!(bool),
            ScalarType::String => read!(String),
        }
    }

    fn convert_ranges<E, T>(&self, ranges: &[Range<usize>]) -> Result<Option<Vec<T>>>
    where
        E: ElementOwned + BackendData + Default,
        T: BackendData,
        ArrayD<E>: Into<DynArray>,
    {
        let Some(units) = self.units::<E>() else {
            return Ok(None);
        };
        let convert = |items: Vec<E>| -> Result<Vec<T>> {
            let items = Array1::from(items).into_dyn().into();
            Ok(T::from_dyn_arr(items)?.into_raw_vec_and_offset().0)
        };
        let runs = [to_runs(ranges.iter().cloned(), units.shape[0])];
        let len = runs[0].iter().map(|x| x.len).sum();
        if E::DTYPE == T::DTYPE {
            return convert(self.read_runs(&units, &runs, &[len])?).map(Some);
        }

        let mut data = zeros::<T>(len)?;
        let out = Output::new(&mut data);
        Self::for_each_unit::<E, _>(&runs, |chunk, runs, scratch| {
            let items = self.read_unit(&units, chunk, scratch)?;
            // Convert only what is needed
            let parts = runs[0].iter().map(|x| &items[x.from..x.from + x.len]);
            let items = convert(parts.flatten().cloned().collect())?;
            let mut next = 0;
            for x in runs[0] {
                // SAFETY: each place in the output is in one run.
                let to = unsafe { out.part(x.to, x.len) };
                to.clone_from_slice(&items[next..next + x.len]);
                next += x.len;
            }
            Ok(())
        })?;
        Ok(Some(data))
    }
}

/// `None` if it does not exist.
fn open_file(path: &Path) -> Result<Option<File>> {
    match File::open(path) {
        Ok(file) => Ok(Some(file)),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error).with_context(|| format!("cannot read {}", path.display())),
    }
}

fn zeros<T: BackendData>(len: usize) -> Result<Vec<T>> {
    macro_rules! zeros {
        ($ty:ty) => {
            Array1::<$ty>::default(len).into_dyn().into()
        };
    }
    let zeros = match T::DTYPE {
        ScalarType::I8 => zeros!(i8),
        ScalarType::I16 => zeros!(i16),
        ScalarType::I32 => zeros!(i32),
        ScalarType::I64 => zeros!(i64),
        ScalarType::U8 => zeros!(u8),
        ScalarType::U16 => zeros!(u16),
        ScalarType::U32 => zeros!(u32),
        ScalarType::U64 => zeros!(u64),
        ScalarType::F32 => zeros!(f32),
        ScalarType::F64 => zeros!(f64),
        ScalarType::Bool => zeros!(bool),
        ScalarType::String => zeros!(String),
    };
    Ok(T::from_dyn_arr(zeros)?.into_raw_vec_and_offset().0)
}

#[cfg(test)]
mod tests {
    use crate::{
        Zarr,
        remote::tests::{LAYOUTS, check, create, random_case, random_selection, set},
    };
    use anndata::{
        Backend,
        backend::{DatasetOp, GroupOp},
        data::SelectInfoElem,
    };
    use anyhow::Result;
    use ndarray::{Array1, ArrayD, Axis};
    use ndarray_rand::rand::{Rng, SeedableRng, rngs::StdRng};
    use std::ops::Range;

    fn random_ranges(rng: &mut StdRng, size: usize) -> Vec<Range<usize>> {
        let n = rng.random_range(0..30);
        let ranges = (0..n).map(|_| {
            let start = rng.random_range(0..=size);
            start..rng.random_range(start..=size.min(start + size.div_ceil(5)))
        });
        ranges.collect()
    }

    /// All layouts: axes in any order, repeated, with steps.
    #[test]
    fn test_local_selections() -> Result<()> {
        for (seed, layout) in LAYOUTS.into_iter().enumerate() {
            let mut rng = StdRng::seed_from_u64(100 + seed as u64);
            for _ in 0..12 {
                let dir = tempfile::tempdir()?;
                let store = Zarr::new(dir.path().join("x"))?;
                let array = random_case(&mut rng, layout, &store, layout);
                for _ in 0..25 {
                    let shape = array.shape().iter();
                    let selection: Vec<_> = shape.map(|n| random_selection(&mut rng, *n)).collect();
                    check(&store, layout, &array, &selection);
                }
                if array.ndim() > 1 {
                    let dataset = store.open_dataset(layout)?;
                    assert!(dataset.read_ranges_cast::<i32>(&[0..1, 0..1]).is_err());
                    continue;
                }
                let dataset = store.open_dataset(layout)?;
                for _ in 0..25 {
                    let ranges = random_ranges(&mut rng, array.len());
                    let picked: Vec<usize> = ranges.iter().cloned().flatten().collect();
                    let expected = array.select(Axis(0), &picked);
                    let found = dataset.read_ranges_cast::<i32>(&ranges)?;
                    assert_eq!(found, expected.iter().copied().collect::<Vec<_>>());
                    let found = dataset.read_ranges_cast::<f64>(&ranges)?;
                    let expected = expected.iter().map(|x| f64::from(*x));
                    assert_eq!(found, expected.collect::<Vec<_>>());
                }
                let n = array.len();
                assert!(dataset.read_ranges_cast::<i32>(&[0..1, n..n + 1]).is_err());
            }
        }
        Ok(())
    }

    /// An error or wrong values, but no crash.
    #[test]
    fn test_damaged_chunks() -> Result<()> {
        let mut rng = StdRng::seed_from_u64(0);
        for (layout, chunk) in [
            ("shards", "c/0"),
            ("shards_blosc", "c/0"),
            ("chunks", "c/0"),
            ("v2", "0"),
            ("v2_blosc", "0"),
            ("v2_raw", "0"),
        ] {
            let dir = tempfile::tempdir()?;
            let path = dir.path().join("x");
            let store = Zarr::new(&path)?;
            let array = ArrayD::from_shape_fn(vec![1000], |x| i32::try_from(x[0] % 97).unwrap());
            create(&store, layout, layout, &array, &[1000], &[1000]);
            let path = path.join(layout).join(chunk);
            let whole = std::fs::read(&path)?;
            let read = || -> Result<ArrayD<i32>> { store.open_dataset(layout)?.read_array() };
            let part = || -> Result<ArrayD<i32>> {
                store
                    .open_dataset(layout)?
                    .read_array_slice(&[SelectInfoElem::from(300..700)])
            };
            assert_eq!(read()?, array, "{layout}");
            assert_eq!(part()?, array.slice(ndarray::s![300..700]).into_dyn());
            for len in [0, 1, 15, whole.len() / 2, whole.len() - 1] {
                std::fs::write(&path, &whole[..len])?;
                assert!(read().is_err(), "{layout}, {len} bytes");
                assert!(part().is_err(), "{layout}, {len} bytes");
            }
            for _ in 0..300 {
                let mut data = whole.clone();
                for _ in 0..rng.random_range(1..4) {
                    let i = rng.random_range(0..data.len());
                    data[i] = rng.random();
                }
                std::fs::write(&path, data)?;
                assert!(read().is_ok_and(|x| x.len() == 1000) || layout != "v2_raw");
                let _ = part();
            }
        }
        Ok(())
    }

    /// Missing chunks and missing shards.
    #[test]
    fn test_fill_value() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let store = Zarr::new(dir.path().join("x"))?;
        for (name, shard) in [("shards", 6), ("chunks", 2)] {
            let bytes = r#"{"name": "bytes", "configuration": {"endian": "little"}}"#;
            let codecs = if name == "shards" {
                format!(
                    r#"{{"name": "sharding_indexed", "configuration": {{"chunk_shape": [2],
                    "codecs": [{bytes}], "index_codecs": [{bytes}], "index_location": "end"}}}}"#
                )
            } else {
                bytes.to_string()
            };
            let text = format!(
                r#"{{"zarr_format": 3, "node_type": "array", "shape": [20], "data_type": "int32",
                "chunk_grid": {{"name": "regular", "configuration": {{"chunk_shape": [{shard}]}}}},
                "chunk_key_encoding": {{"name": "default", "configuration": {{"separator": "/"}}}},
                "fill_value": 5, "codecs": [{codecs}], "attributes": {{}}}}"#
            );
            set(&store, &format!("{name}/zarr.json"), &text.parse()?);
            let dataset = store.open_dataset(name)?;
            let part = [SelectInfoElem::from(9..11)];
            dataset.write_array_slice(Array1::from(vec![1, 2]).view().into(), &part)?;
            let mut expected = ArrayD::from_elem(vec![20], 5);
            expected[[9]] = 1;
            expected[[10]] = 2;
            for selection in [
                SelectInfoElem::full(),
                vec![10, 9, 19, 0].into(),
                (8..12).into(),
            ] {
                check(&store, name, &expected, &[selection]);
            }
            let found = dataset.read_ranges_cast::<i64>(&[8..12, 0..1])?;
            assert_eq!(found, [5, 1, 2, 5, 5]);
        }
        Ok(())
    }

    /// Chunks of different sizes are read some other way.
    #[test]
    fn test_other_grids() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let store = Zarr::new(dir.path().join("x"))?;
        let array = ArrayD::from_shape_fn(vec![6, 5], |x| i32::try_from(x[0] * 5 + x[1]).unwrap());
        for (i, grid) in [
            r#"{"name": "rectangular", "configuration": {"chunk_shape": [[2, 1, 3], 5]}}"#,
            r#"{"name": "rectilinear", "configuration": {"kind": "inline",
                "chunk_shapes": [[2, 1, 3], 5]}}"#,
            r#"{"name": "zarrs.regular_bounded", "configuration": {"chunk_shape": [4, 3]}}"#,
            r#"{"name": "regular", "configuration": {"chunk_shape": [4, 3]}}"#,
        ]
        .into_iter()
        .enumerate()
        {
            let name = format!("x{i}");
            let text = format!(
                r#"{{"zarr_format": 3, "node_type": "array", "shape": [6, 5],
                "data_type": "int32", "chunk_grid": {grid}, "fill_value": 0, "attributes": {{}},
                "chunk_key_encoding": {{"name": "default", "configuration": {{"separator": "/"}}}},
                "codecs": [{{"name": "bytes", "configuration": {{"endian": "little"}}}}]}}"#
            );
            set(&store, &format!("{name}/zarr.json"), &text.parse()?);
            let dataset = store.open_dataset(&name)?;
            let full = [SelectInfoElem::full(), SelectInfoElem::full()];
            dataset.write_array_slice(array.view().into(), &full)?;
            for rows in [vec![5, 0, 2, 3], vec![1, 4], vec![0, 2, 5]] {
                check(&store, &name, &array, &[rows.into(), vec![4, 0, 3].into()]);
            }
        }
        Ok(())
    }

    #[test]
    fn test_other_types() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let store = Zarr::new(dir.path().join("x"))?;
        let config = || anndata::backend::WriteConfig {
            block_size: Some(vec![7].into()),
            ..Default::default()
        };
        let texts = Array1::from_iter((0..60).map(|i| "ü".repeat(i % 5)));
        let flags = Array1::from_iter((0..60).map(|i| i % 3 == 0));
        let texts_in_file = store.new_array_dataset("texts", texts.view().into(), config())?;
        let flags_in_file = store.new_array_dataset("flags", flags.view().into(), config())?;
        let picked = [59, 3, 3, 40, 41, 42, 0];
        let ranges = [59..60, 3..4, 5..5, 3..4, 40..43, 0..1];
        let selection = [SelectInfoElem::from(picked.to_vec())];
        let expected = texts.select(Axis(0), &picked);
        let found: Array1<String> = texts_in_file.read_array_slice(&selection)?;
        assert_eq!(found, expected);
        let found = texts_in_file.read_ranges_cast::<String>(&ranges)?;
        assert_eq!(found, expected.to_vec());
        let expected = flags.select(Axis(0), &picked);
        let found: Array1<bool> = flags_in_file.read_array_slice(&selection)?;
        assert_eq!(found, expected);
        let found = flags_in_file.read_ranges_cast::<bool>(&ranges)?;
        assert_eq!(found, expected.to_vec());
        assert!(texts_in_file.read_ranges_cast::<i32>(&ranges).is_err());
        Ok(())
    }
}
