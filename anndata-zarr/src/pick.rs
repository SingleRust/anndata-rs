//! Reads from many places: each chunk is decoded once, and only one per thread is in memory.

use super::ZarrDataset;
use anndata::{
    backend::{BackendData, DatasetOp, ScalarType, run_isolated},
    data::{DynArray, SelectInfoBounds},
};
use anyhow::{Result, ensure};
use ndarray::{Array1, ArrayD};
use rayon::prelude::*;
use std::{
    ops::Range,
    sync::{Mutex, PoisonError},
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

/// Copy the parts in `runs`, one list per axis.
fn copy_runs<E: Clone>(
    (from, from_shape): (&[E], &[usize]),
    (to, to_shape): (&mut [E], &[usize]),
    runs: &[&[Run]],
) {
    let [first, rest @ ..] = runs else { return };
    let from_step: usize = from_shape[1..].iter().product();
    let to_step: usize = to_shape[1..].iter().product();
    for x in *first {
        if rest.is_empty() {
            to[x.to..x.to + x.len].clone_from_slice(&from[x.from..x.from + x.len]);
            continue;
        }
        for i in 0..x.len {
            let from = &from[(x.from + i) * from_step..][..from_step];
            let to = &mut to[(x.to + i) * to_step..][..to_step];
            copy_runs((from, &from_shape[1..]), (to, &to_shape[1..]), rest);
        }
    }
}

/// The parts that can be decoded alone: chunks, or those in shards.
struct Units {
    shape: Vec<usize>,
    in_shards: bool,
    /// Codecs of the parts of shards. `None`: use `zarrs`, which copies the data more often.
    codecs: Option<(CodecChain, ChunkShape)>,
}

impl ZarrDataset {
    /// `None` if they have different shapes.
    fn units(&self) -> Option<Units> {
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
        Some(Units {
            shape: shape.collect::<Option<_>>()?,
            in_shards,
            codecs: self.shard_codecs(),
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

    fn read_unit<E: ElementOwned>(&self, units: &Units, chunk: &[u64]) -> Result<Vec<E>> {
        let array = &self.dataset;
        let options = CodecOptions::default();
        if !units.in_shards {
            return Ok(array.retrieve_chunk_opt(chunk, &options)?);
        }
        let Some((codecs, shape)) = &units.codecs else {
            return Ok(array.retrieve_subchunk_opt(&self.cache, chunk, &options)?);
        };
        let (dtype, fill) = (array.data_type(), array.fill_value());
        let size = shape.iter().map(|x| x.get()).product();
        let bytes = match array.retrieve_encoded_subchunk(&self.cache, chunk)? {
            Some(bytes) => codecs.decode(bytes.into(), shape, dtype, fill, &options)?,
            None => ArrayBytes::new_fill_value(dtype, size, fill)?,
        };
        bytes.validate(size, dtype)?;
        Ok(E::from_array_bytes(dtype, bytes)?)
    }

    /// Decode the chunks with `runs`, one list per axis, and call `copy` for each.
    fn decode_runs<E, F>(&self, units: &Units, runs: &[Vec<Run>], copy: F) -> Result<()>
    where
        E: ElementOwned,
        F: Fn(Vec<E>, &[&[Run]]) -> Result<()> + Sync,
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
        let size: usize = units.shape.iter().product();
        run_isolated(|| {
            (0..n_chunks).into_par_iter().try_for_each(|mut i| {
                let mut picked = Vec::with_capacity(runs.len());
                for (runs, groups) in runs.iter().zip(&groups).rev() {
                    picked.push(&runs[groups[i % groups.len()].clone()]);
                    i /= groups.len();
                }
                picked.reverse();
                let chunk: Vec<u64> = picked.iter().map(|x| x[0].chunk as u64).collect();
                let items: Vec<E> = self.read_unit(units, &chunk)?;
                ensure!(items.len() == size, "a chunk has the wrong size");
                copy(items, &picked)
            })
        })
    }

    /// Read a selection. `None`: not possible for these chunks.
    pub(super) fn read_picked<E>(&self, bounds: &SelectInfoBounds) -> Result<Option<ArrayD<E>>>
    where
        E: ElementOwned + Clone + Default + Send,
    {
        let Some(units) = self.units() else {
            return Ok(None);
        };
        let runs = bounds.iter().zip(&units.shape);
        let runs: Vec<_> = runs
            .map(|(x, size)| to_runs(x.to_ranges(), *size))
            .collect();
        let shape = bounds.out_shape().as_ref().to_vec();
        let out = Mutex::new(vec![E::default(); shape.iter().product()]);
        self.decode_runs::<E, _>(&units, &runs, |items, runs| {
            let mut out = out.lock().unwrap_or_else(PoisonError::into_inner);
            copy_runs((&items, &units.shape), (&mut out, &shape), runs);
            Ok(())
        })?;
        let out = out.into_inner().unwrap_or_else(PoisonError::into_inner);
        Ok(Some(ArrayD::from_shape_vec(shape, out)?))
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
        let Some(units) = self.units() else {
            return Ok(None);
        };
        let runs = [to_runs(ranges.iter().cloned(), units.shape[0])];
        macro_rules! read {
            ($ty:ty) => {
                self.convert_runs::<$ty, T>(&units, &runs)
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
        .map(Some)
    }

    fn convert_runs<E, T>(&self, units: &Units, runs: &[Vec<Run>; 1]) -> Result<Vec<T>>
    where
        E: ElementOwned + BackendData,
        T: BackendData,
        ArrayD<E>: Into<DynArray>,
    {
        let len = runs[0].iter().map(|x| x.len).sum();
        let out = Mutex::new(zeros::<T>(len)?);
        let is_same = E::DTYPE == T::DTYPE;
        self.decode_runs::<E, _>(units, runs, |mut items, runs| {
            let runs = runs[0];
            if !is_same {
                // Convert only what is needed
                let parts = runs.iter().map(|x| &items[x.from..x.from + x.len]);
                items = parts.flatten().cloned().collect();
            }
            let items = Array1::from(items).into_dyn().into();
            let items = T::from_dyn_arr(items)?.into_raw_vec_and_offset().0;
            let mut out = out.lock().unwrap_or_else(PoisonError::into_inner);
            let mut next = 0;
            for x in runs {
                let from = if is_same { x.from } else { next };
                out[x.to..x.to + x.len].clone_from_slice(&items[from..from + x.len]);
                next += x.len;
            }
            Ok(())
        })?;
        Ok(out.into_inner().unwrap_or_else(PoisonError::into_inner))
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
        remote::tests::{LAYOUTS, check, random_case, random_selection, set},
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
