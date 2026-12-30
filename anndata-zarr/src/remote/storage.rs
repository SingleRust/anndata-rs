//! What `zarrs` needs from a store.

use super::{RemoteStore, cache::Part, other};
use crate::is_metadata;
use anndata::data::utils::to_usize;
use zarrs_storage::{
    Bytes, ListableStorageTraits, MaybeBytes, MaybeBytesIterator, OffsetBytesIterator,
    ReadableStorageTraits, StorageError, StoreKey, StoreKeys, StoreKeysPrefixes, StorePrefix,
    WritableStorageTraits,
    byte_range::{ByteRange, ByteRangeIterator},
};

impl ReadableStorageTraits for RemoteStore {
    fn get(&self, key: &StoreKey) -> Result<MaybeBytes, StorageError> {
        if is_metadata(key) {
            self.metadata(key)
        } else {
            self.read(key, &Part::Full)
        }
    }

    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<MaybeBytesIterator<'a>, StorageError> {
        let mut out = Vec::new();
        for range in byte_ranges {
            let (part, skip) = match range {
                ByteRange::FromStart(start, Some(n)) => {
                    (Part::Range(start..start.saturating_add(n)), 0)
                }
                ByteRange::FromStart(start, None) => (Part::Full, start),
                ByteRange::Suffix(n) => (Part::Tail(n), 0),
            };
            let Some(bytes) = self.read(key, &part)? else {
                return Ok(None);
            };
            out.push(Ok(bytes.slice(to_usize(skip).min(bytes.len())..)));
        }
        Ok(Some(Box::new(out.into_iter())))
    }

    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        if let Some(bytes) = self.shared.lock().held.get(key) {
            return Ok(Some(bytes.len() as u64));
        }
        self.store()?.size_key(key)
    }

    fn supports_get_partial(&self) -> bool {
        true
    }
}

impl WritableStorageTraits for RemoteStore {
    fn set(&self, key: &StoreKey, value: Bytes) -> Result<(), StorageError> {
        self.check_process()?;
        let mut state = self.shared.lock();
        if is_metadata(key) && state.is_hidden(key.as_str()) {
            state.held.insert(key.clone(), value);
            return Ok(());
        }
        drop(state);
        self.write(|x| x == key, |store| store.set(key, value))
    }

    fn set_partial_many(
        &self,
        key: &StoreKey,
        offset_values: OffsetBytesIterator,
    ) -> Result<(), StorageError> {
        self.write(
            |x| x == key,
            |store| store.set_partial_many(key, offset_values),
        )
    }

    fn erase(&self, key: &StoreKey) -> Result<(), StorageError> {
        self.shared.lock().held.remove(key);
        self.write(|x| x == key, |store| store.erase(key))
    }

    fn erase_prefix(&self, prefix: &StorePrefix) -> Result<(), StorageError> {
        self.shared.lock().held.retain(|x, _| !x.has_prefix(prefix));
        self.write(|x| x.has_prefix(prefix), |store| store.erase_prefix(prefix))
    }

    fn supports_set_partial(&self) -> bool {
        self.store.supports_set_partial()
    }
}

impl ListableStorageTraits for RemoteStore {
    fn list(&self) -> Result<StoreKeys, StorageError> {
        self.store()?.list()
    }

    fn list_prefix(&self, prefix: &StorePrefix) -> Result<StoreKeys, StorageError> {
        self.store()?.list_prefix(prefix)
    }

    fn list_dir(&self, prefix: &StorePrefix) -> Result<StoreKeysPrefixes, StorageError> {
        let store = self.store()?;
        let can_list = self.shared.lock().can_list;
        let found = if can_list {
            store.list_dir(prefix)?
        } else if let Some(found) = self.names_in_metadata(prefix)? {
            found
        } else {
            let list = store.list_dir(prefix);
            list.map_err(|e| other(format!("no consolidated metadata, and no list: {e}")))?
        };
        let state = self.shared.lock();
        let held = state.held.keys().filter_map(|x| {
            let (name, _) = x.as_str().strip_prefix(prefix.as_str())?.split_once('/')?;
            StorePrefix::new(format!("{}{name}/", prefix.as_str())).ok()
        });
        let mut prefixes = found.prefixes().clone();
        prefixes.extend(held);
        prefixes.sort();
        prefixes.dedup();
        Ok(StoreKeysPrefixes::new(found.keys().clone(), prefixes))
    }

    fn size_prefix(&self, prefix: &StorePrefix) -> Result<u64, StorageError> {
        self.store()?.size_prefix(prefix)
    }
}
