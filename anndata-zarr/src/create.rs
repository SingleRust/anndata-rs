//! New arrays: chunks, shards and compression.

use crate::{ZarrDataset, ZarrStore, draft, edit};
use anndata::{
    backend::{BackendData, Compression, ScalarType, WriteConfig},
    data::Shape,
};
use anyhow::{Context, Result};
use std::{num::NonZeroU64, sync::Arc};
use zarrs::array::{
    BytesToBytesCodecTraits, FillValue, ZARR_NAN_F32, ZARR_NAN_F64,
    codec::{
        ShardingCodecBuilder, SubchunkWriteOrder,
        bytes_to_bytes::{
            blosc::{BloscCodec, BloscCompressionLevel, BloscCompressor, BloscShuffleMode},
            gzip::GzipCodec,
            zstd::ZstdCodec,
        },
    },
    data_type,
};

/// a direct port of <https://github.com/zarr-developers/zarr-python/blob/cdb5846c33fdc217c4ac743a5cdb3e5c54b1868c/src/zarr/core/chunk_grids.py#L831-L865>
/// for a fixed shard shape
pub(super) fn compute_shard_shape(
    chunk_size: &[u64],
    element_size: u64,
    shape: &[u64],
    max_bytes: u64,
) -> Vec<u64> {
    let bytes_per_chunk = chunk_size.iter().product::<u64>() * element_size;
    if bytes_per_chunk > max_bytes {
        return chunk_size.to_vec();
    }
    let num_axes = chunk_size.len().try_into().expect("too many axes");
    let mut chunks_per_shard = 1u64;
    while (bytes_per_chunk * (chunks_per_shard + 1).pow(num_axes)) <= max_bytes
        && chunk_size
            .iter()
            .zip(shape.iter())
            .all(|(c, s)| (c * (chunks_per_shard + 1)) <= *s)
    {
        chunks_per_shard += 1;
    }
    // Unlike Python: no second shard that is mostly padding, if one more chunk covers the array
    let next = chunks_per_shard + 1;
    if chunk_size.iter().zip(shape).all(|(c, s)| c * next >= *s)
        && bytes_per_chunk * next.pow(num_axes) <= max_bytes
        && chunk_size
            .iter()
            .zip(shape)
            .any(|(c, s)| c * chunks_per_shard < *s)
    {
        chunks_per_shard = next;
    }
    let shard: Vec<u64> = chunk_size.iter().map(|c| c * chunks_per_shard).collect();
    grow_narrow_shard(&shard, chunk_size, element_size, shape, max_bytes).unwrap_or(shard)
}

/// Unlike Python: a narrow matrix, such as 1 million cells and 50 components, is not one file
/// per chunk. `None`: the array is wide, or the shard is large already.
fn grow_narrow_shard(
    shard: &[u64],
    chunk_size: &[u64],
    element_size: u64,
    shape: &[u64],
    max_bytes: u64,
) -> Option<Vec<u64>> {
    let max_bytes = max_bytes.min(REMOTE_SHARD_BYTES);
    let long = (0..shape.len()).max_by_key(|i| shape[*i].div_ceil(shard[*i]))?;
    let mut grown = shard.to_vec();
    grown[long] = chunk_size[long];
    for i in (0..shape.len()).filter(|i| *i != long) {
        if grown[i] < shape[i] {
            grown[i] += chunk_size[i];
        }
        if grown[i] < shape[i] {
            return None;
        }
    }
    let bytes = grown.iter().product::<u64>() * element_size;
    let n = shape[long]
        .div_ceil(chunk_size[long])
        .min(max_bytes / bytes);
    grown[long] *= n;
    (grown[long] > shard[long]).then_some(grown)
}

/// As in Python.
pub(super) const SHARD_BYTES: u64 = 1_000_000_000;

/// Each shard is one request.
const REMOTE_SHARD_BYTES: u64 = 64 << 20;

/// Level 3 takes up to 1.5 times as long, for files of the same size.
pub(super) const AUTO: Compression = Compression::Zst(1);

/// Whether to sort the data by the place of its bytes before it is compressed.
///
/// Sparse indices then take 25% less space and half the time. Decimals and matrices can take
/// twice the space.
pub(super) fn is_shuffled(dtype: ScalarType, n_axes: usize) -> bool {
    use ScalarType::{I16, I32, I64, U16, U32, U64};
    n_axes == 1 && matches!(dtype, I16 | I32 | I64 | U16 | U32 | U64)
}

/// See `edit::compressor` for version 2.
fn compression(
    config: Option<Compression>,
    is_shuffled: bool,
    item_size: Option<usize>,
) -> Result<Vec<Arc<dyn BytesToBytesCodecTraits>>> {
    let blosc = |kind, level| -> Result<Arc<dyn BytesToBytesCodecTraits>> {
        let level = BloscCompressionLevel::try_from(level);
        let level = level.ok().context("invalid compression level")?;
        let shuffle = if is_shuffled {
            BloscShuffleMode::Shuffle
        } else {
            BloscShuffleMode::NoShuffle
        };
        let codec = BloscCodec::new(kind, level, None, shuffle, item_size.or(Some(1)))?;
        Ok(Arc::new(codec))
    };
    let codec = match config {
        None => return Ok(Vec::new()),
        Some(Compression::Auto) => return compression(Some(AUTO), is_shuffled, item_size),
        Some(Compression::Zst(level)) if is_shuffled => {
            blosc(BloscCompressor::Zstd, Compression::blosc_level(level))?
        }
        Some(Compression::Zst(level)) => Arc::new(ZstdCodec::new(level.into(), false)),
        Some(Compression::Lz4(level)) => blosc(BloscCompressor::LZ4, level.clamp(1, 9))?,
        Some(Compression::Gzip(level)) => Arc::new(GzipCodec::new(level.clamp(1, 9).into())?),
    };
    Ok(vec![codec])
}

/// Shard shape for an array that grows along the first axis: as wide as the array.
fn compute_growing_shard_shape(chunk_size: &[u64], element_size: u64, shape: &[u64]) -> Vec<u64> {
    const TARGET_SHARD_SIZE: u64 = 8 << 20;
    let mut shard: Vec<u64> = chunk_size
        .iter()
        .zip(shape)
        .map(|(c, s)| s.next_multiple_of(*c).max(*c))
        .collect();
    shard[0] = chunk_size[0];
    let bytes = shard.iter().product::<u64>() * element_size;
    shard[0] *= (TARGET_SHARD_SIZE / bytes).max(1);
    shard
}

pub(super) fn create_dataset<T: BackendData>(
    store: &ZarrStore,
    path: &str,
    shape: &Shape,
    config: WriteConfig,
    is_growing: bool,
) -> Result<ZarrDataset> {
    let name = path.trim_matches('/');
    let is_in_draft = name.split('/').next().is_some_and(draft::is_draft);
    let is_old = || store.remote.is_some() || store.path.join(name).exists();
    if !name.is_empty() && !is_in_draft && is_old() {
        // Old chunks would become part of the new array
        draft::delete(store, name)?;
    }
    let dataset = match store.prepare_change(edit::parent(path))? {
        edit::Version::V2 => edit::new_array::<T>(store, path, shape, &config, is_growing)?,
        edit::Version::V3 => {
            let shard_bytes = if store.remote.is_some() {
                REMOTE_SHARD_BYTES
            } else {
                SHARD_BYTES
            };
            let store = store.inner.clone();
            new_empty_dataset_helper::<T, _>(store, path, shape, config, is_growing, shard_bytes)?
        }
    };
    dataset.store_metadata()?;
    let cache = zarrs::array::ArrayShardedReadableExtCache::new(&dataset);
    Ok(ZarrDataset {
        dataset,
        cache,
        store: store.clone(),
    })
}

pub(super) fn new_empty_dataset_helper<T: BackendData, S: ?Sized>(
    store: Arc<S>,
    path: &str,
    shape: &Shape,
    config: WriteConfig,
    is_growing: bool,
    shard_bytes: u64,
) -> Result<zarrs::array::Array<S>> {
    let (datatype, fill) = match T::DTYPE {
        ScalarType::U8 => (data_type::uint8(), FillValue::from(0u8)),
        ScalarType::U16 => (data_type::uint16(), FillValue::from(0u16)),
        ScalarType::U32 => (data_type::uint32(), FillValue::from(0u32)),
        ScalarType::U64 => (data_type::uint64(), FillValue::from(0u64)),
        ScalarType::I8 => (data_type::int8(), FillValue::from(0i8)),
        ScalarType::I16 => (data_type::int16(), FillValue::from(0i16)),
        ScalarType::I32 => (data_type::int32(), FillValue::from(0i32)),
        ScalarType::I64 => (data_type::int64(), FillValue::from(0i64)),
        ScalarType::F32 => (data_type::float32(), FillValue::from(ZARR_NAN_F32)),
        ScalarType::F64 => (data_type::float64(), FillValue::from(ZARR_NAN_F64)),
        ScalarType::Bool => (data_type::bool(), FillValue::from(false)),
        ScalarType::String => (data_type::string(), FillValue::from("")),
    };

    let shape = shape.as_ref();
    let is_shuffled = is_shuffled(T::DTYPE, shape.len());
    let compression = compression(config.compression, is_shuffled, datatype.fixed_size())?;
    let chunk_size: Vec<u64> = match config.block_size {
        Some(s) => s
            .as_ref()
            .iter()
            .map(|x| (*x).max(1) as u64)
            .collect::<Vec<_>>(),
        _ => {
            if shape.len() == 1 {
                vec![shape[0].clamp(1, 16384) as u64]
            } else {
                shape.iter().map(|&x| x.clamp(1, 128) as u64).collect()
            }
        }
    };

    let mut use_sharding = true;
    if datatype == data_type::string() || shape.is_empty() {
        // Strings are not sharded, they are stored as a single chunk.
        // Scalars are also not sharded
        use_sharding = false;
    }

    let array = if let Some(fixed_size) = datatype.fixed_size()
        && use_sharding
    {
        let element_size = u64::try_from(fixed_size)?;
        let shape: Vec<_> = shape.iter().map(|x| *x as u64).collect();
        let shard_shape = if is_growing {
            compute_growing_shard_shape(&chunk_size, element_size, &shape)
        } else {
            compute_shard_shape(&chunk_size, element_size, &shape, shard_bytes)
        };

        let mut sharding_codec_builder = ShardingCodecBuilder::new(
            chunk_size
                .iter()
                .map(|e| NonZeroU64::try_from(*e))
                .collect::<Result<Vec<NonZeroU64>, _>>()?,
            &datatype,
        );
        sharding_codec_builder.bytes_to_bytes_codecs(compression);
        // For 1D arrays, use lexicographic ordering to improve performance for contiguous reads.
        // TODO: morton ordering for 2D, possibly: https://github.com/zarrs/zarrs/pull/364
        let mut sharding_codec = sharding_codec_builder.build();
        if shape.len() == 1 {
            sharding_codec = sharding_codec.with_subchunk_write_order(SubchunkWriteOrder::C);
        }
        zarrs::array::ArrayBuilder::new(shape, shard_shape.as_slice(), datatype, fill)
            .array_to_bytes_codec(Arc::new(sharding_codec))
            .build(store, path)?
    } else {
        zarrs::array::ArrayBuilder::new(
            shape.iter().map(|x| *x as u64).collect::<Vec<_>>(),
            chunk_size.as_slice(),
            datatype,
            fill,
        )
        .bytes_to_bytes_codecs(compression)
        .build(store, path)?
    };

    Ok(array)
}
