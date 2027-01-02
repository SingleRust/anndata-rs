//! Changes in existing stores, which Python must still be able to read:
//! - Consolidated metadata is a copy of the metadata of all parts. Python trusts it even if
//!   it is outdated, so it is removed before a change.
//! - New parts get the zarr version of the store. Python looks for only one.

use crate::{
    ZarrStore,
    create::{AUTO, is_shuffled},
};
use anndata::{backend::*, data::Shape};
use anyhow::{Context, Result};
use serde_json::json;
use std::{
    collections::HashSet,
    num::NonZeroU64,
    sync::{Arc, MutexGuard, PoisonError},
};
use zarrs::{
    array::Array,
    group::{Group, GroupBuilder},
    metadata::{
        FillValueMetadata,
        v2::{ArrayMetadataV2, DataTypeMetadataV2, GroupMetadataV2, MetadataV2},
    },
    storage::{ReadableWritableListableStorageTraits, StoreKey},
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Version {
    V2,
    #[default]
    V3,
}

#[derive(Default)]
pub(crate) struct Changes {
    /// Of the store.
    version: Version,
    /// Groups without consolidated metadata.
    ready: HashSet<String>,
    /// Whether old drafts were deleted.
    pub(crate) is_clean: bool,
    /// Draft of a commit that failed, of which the store can have a part.
    pub(crate) failed: Option<String>,
}

/// The group that contains `path`.
pub(crate) fn parent(path: &str) -> &str {
    path.trim_matches('/').rsplit_once('/').map_or("", |x| x.0)
}

impl ZarrStore {
    /// Call before a change in `group`, except to array values.
    /// Returns the version for new parts.
    pub(crate) fn prepare_change(&self, group: &str) -> Result<Version> {
        let mut changes = self.lock_changes();
        let group = group.trim_matches('/');
        let parents = group.match_indices('/').map(|x| x.0);
        for end in std::iter::once(0).chain(parents).chain([group.len()]) {
            let path = &group[..end];
            if !changes.ready.contains(path) {
                let version = self.remove_consolidated_metadata(path)?;
                if path.is_empty() {
                    changes.version = version;
                }
                changes.ready.insert(path.to_owned());
            }
        }
        Ok(changes.version)
    }

    fn remove_consolidated_metadata(&self, group: &str) -> Result<Version> {
        let key = |name| StoreKey::new(format!("{group}/{name}").trim_matches('/'));
        let v3 = key("zarr.json")?;
        if let Some(metadata) = self.get(&v3)? {
            let mut metadata: Value = serde_json::from_slice(&metadata)?;
            let fields = metadata.as_object_mut().context("invalid zarr.json")?;
            if fields.remove("consolidated_metadata").is_some() {
                self.set(&v3, serde_json::to_vec_pretty(&metadata)?.into())?;
            }
            Ok(Version::V3)
        } else if self.get(&key(".zgroup")?)?.is_some() {
            self.erase(&key(".zmetadata")?)?;
            Ok(Version::V2)
        } else {
            Ok(Version::V3)
        }
    }

    /// Call before a change of what other programs can see: they can add consolidated
    /// metadata at any time.
    pub(crate) fn check_metadata(&self) {
        let mut changes = self.lock_changes();
        if self.remote.is_some() {
            // One request. It is always in the root
            changes.ready.remove("");
        } else {
            changes.ready.clear();
        }
    }

    pub(crate) fn lock_changes(&self) -> MutexGuard<'_, Changes> {
        self.changes.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Call after the root of a new store was written.
    pub(crate) fn reset_changes(&self) {
        *self.lock_changes() = Changes::default();
    }

    pub(crate) fn create_group(
        &self,
        path: &str,
    ) -> Result<Group<dyn ReadableWritableListableStorageTraits>> {
        let group = match self.prepare_change(parent(path))? {
            Version::V2 => {
                Group::new_with_metadata(self.inner.clone(), path, GroupMetadataV2::new().into())?
            }
            Version::V3 => GroupBuilder::new().build(self.inner.clone(), path)?,
        };
        group.store_metadata()?;
        self.mark_ready(path.trim_matches('/'));
        Ok(group)
    }

    /// For new groups.
    pub(crate) fn mark_ready(&self, path: &str) {
        self.lock_changes().ready.insert(path.to_owned());
    }
}

/// Each chunk is a file: up to `items` items and 512 columns, in equal parts.
fn chunk_shape(shape: &[usize], mut items: usize) -> Vec<usize> {
    let mut chunk = vec![1; shape.len()];
    for (axis, &n) in shape.iter().enumerate().rev() {
        let max = if axis == 0 { items } else { items.min(512) };
        chunk[axis] = n.div_ceil(n.div_ceil(max).max(1)).max(1);
        items = (items / chunk[axis]).max(1);
    }
    chunk
}

/// The same for an array that grows along the first axis: as wide as the array.
fn growing_chunk_shape(shape: &[usize], items: usize) -> Vec<usize> {
    let mut chunk: Vec<usize> = shape.iter().map(|x| (*x).max(1)).collect();
    chunk[0] = (items / chunk[1..].iter().product::<usize>()).max(1);
    chunk
}

/// The default of `anndata` is for the parts of a shard, too small for files.
fn is_default_block(block: &Shape, shape: &[usize]) -> bool {
    let max = if shape.len() == 1 { 16_384 } else { 128 };
    let default = shape.iter().map(|x| (*x).min(max));
    block.as_ref().iter().copied().eq(default)
}

/// Create a zarr v2 array.
fn compressor(config: Option<Compression>, is_shuffled: bool) -> Result<Option<MetadataV2>> {
    let blosc = |name: &str, level: u8| {
        json!({"id": "blosc", "cname": name, "clevel": level, "shuffle": u8::from(is_shuffled),
            "blocksize": 0})
    };
    let codec = match config {
        None => return Ok(None),
        Some(Compression::Auto) => return compressor(Some(AUTO), is_shuffled),
        Some(Compression::Zst(level)) if is_shuffled => {
            blosc("zstd", Compression::blosc_level(level))
        }
        Some(Compression::Zst(level)) => json!({"id": "zstd", "level": level}),
        Some(Compression::Lz4(level)) => blosc("lz4", level.clamp(1, 9)),
        Some(Compression::Gzip(level)) => json!({"id": "gzip", "level": level.clamp(1, 9)}),
    };
    Ok(Some(serde_json::from_value(codec)?))
}

pub(crate) fn new_array<T: BackendData>(
    store: &ZarrStore,
    path: &str,
    shape: &Shape,
    config: &WriteConfig,
    is_growing: bool,
) -> Result<Array<dyn ReadableWritableListableStorageTraits>> {
    let nan = || FillValueMetadata::from("NaN");
    let (dtype, fill): (_, FillValueMetadata) = match T::DTYPE {
        ScalarType::U8 => ("|u1", 0.into()),
        ScalarType::U16 => ("<u2", 0.into()),
        ScalarType::U32 => ("<u4", 0.into()),
        ScalarType::U64 => ("<u8", 0.into()),
        ScalarType::I8 => ("|i1", 0.into()),
        ScalarType::I16 => ("<i2", 0.into()),
        ScalarType::I32 => ("<i4", 0.into()),
        ScalarType::I64 => ("<i8", 0.into()),
        ScalarType::F32 => ("<f4", nan()),
        ScalarType::F64 => ("<f8", nan()),
        ScalarType::Bool => ("|b1", false.into()),
        ScalarType::String => ("|O", "".into()),
    };
    let is_text = T::DTYPE == ScalarType::String;
    let items = if is_text { 65_536 } else { 262_144 };
    let shape = shape.as_ref();
    let chunk = match &config.block_size {
        _ if is_growing => growing_chunk_shape(shape, items),
        Some(block) if !is_default_block(block, shape) => {
            block.as_ref().iter().map(|x| (*x).max(1)).collect()
        }
        _ => chunk_shape(shape, items),
    };
    let chunk = chunk.into_iter().map(|x| NonZeroU64::try_from(x as u64));
    let compressor = compressor(config.compression, is_shuffled(T::DTYPE, shape.len()))?;
    let filters: Option<Vec<MetadataV2>> = if is_text {
        serde_json::from_str(r#"[{"id": "vlen-utf8"}]"#)?
    } else {
        None
    };
    let metadata = ArrayMetadataV2::new(
        shape.iter().map(|x| *x as u64).collect(),
        chunk.collect::<Result<Vec<_>, _>>()?,
        DataTypeMetadataV2::Simple(dtype.to_owned()),
        fill,
        compressor,
        filters,
    );
    let store: Arc<dyn ReadableWritableListableStorageTraits> = store.inner.clone();
    Ok(Array::new_with_metadata(store, path, metadata.into())?)
}

#[cfg(test)]
mod tests;
