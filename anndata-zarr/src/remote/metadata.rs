//! Metadata, and the names of elements.

use super::{RemoteStore, cache::Part, other, requests::Wanted};
use crate::METADATA;
use std::{collections::BTreeSet, time::Instant};
use zarrs_storage::{
    ListableStorageTraits, MaybeBytes, StorageError, StoreKey, StoreKeysPrefixes, StorePrefix,
};

impl RemoteStore {
    /// `zarr.json`, `.zgroup`, ...
    pub(super) fn metadata(&self, key: &StoreKey) -> Result<MaybeBytes, StorageError> {
        self.check_process()?;
        let (folder, name) = key.as_str().rsplit_once('/').unwrap_or(("", key.as_str()));
        let is_in_root = !folder.is_empty() && !folder.contains('/');
        let state = self.shared.lock();
        if let Some(bytes) = state.held.get(key) {
            return Ok(Some(bytes.clone()));
        }
        let root = state.root.as_ref().filter(|x| Instant::now() < x.0);
        if is_in_root && root.is_some_and(|x| !x.1.contains(folder)) {
            return Ok(None);
        }
        let (is_v2, writes) = (state.is_v2, state.writes);
        let needs_list = is_in_root && root.is_none() && state.can_list;
        drop(state);
        if is_v2 && name == "zarr.json" {
            let names = [name, ".zarray", ".zgroup", ".zattrs"];
            let keys = names.map(|x| StoreKey::new(format!("{folder}/{x}").trim_matches('/')));
            let keys = keys.into_iter().collect::<Result<Vec<_>, _>>();
            let keys = keys.map_err(other)?;
            let keys = keys.into_iter().map(|key| Wanted {
                key,
                part: Part::Full,
                n_reads: 1,
            });
            drop(self.load(keys.collect()));
        }
        let bytes = self.read(key, &Part::Full)?;
        if bytes.is_some() && name != "zarr.json" {
            self.shared.lock().is_v2 = true;
        }
        if bytes.is_none() && needs_list {
            self.list_root(writes);
        }
        Ok(bytes)
    }

    /// `writes`: before this.
    fn list_root(&self, writes: u64) {
        let names = self.store.list_dir(&StorePrefix::root());
        let end = Instant::now() + self.shared.limits.keep;
        let mut state = self.shared.lock();
        // Reading can be allowed without listing
        state.can_list = names.is_ok();
        if let Ok(names) = names
            && state.writes == writes
        {
            let has = |file: &str| names.keys().iter().any(|x| x.as_str() == file);
            state.is_v2 |= has(".zgroup") && !has("zarr.json");
            let names = names.prefixes().iter();
            let names = names.map(|x| x.as_str().trim_matches('/').to_owned());
            state.root = Some((end, names.collect()));
        }
    }

    /// Folders in the store. Empty if the server does not allow listing them.
    pub(crate) fn names_in_root(&self) -> Result<Vec<String>, StorageError> {
        self.check_process()?;
        let state = self.shared.lock();
        let (writes, can_list) = (state.writes, state.can_list);
        drop(state);
        if can_list {
            self.list_root(writes);
        }
        let state = self.shared.lock();
        let names = state.root.iter().flat_map(|x| x.1.iter().cloned());
        Ok(names.collect())
    }

    /// From the consolidated metadata, for servers that cannot list. `None` if there is none.
    pub(super) fn names_in_metadata(
        &self,
        prefix: &StorePrefix,
    ) -> Result<Option<StoreKeysPrefixes>, StorageError> {
        let read = |name: &str| {
            let bytes = self.read(&StoreKey::new(name).map_err(other)?, &Part::Full)?;
            let value = bytes.map(|x| serde_json::from_slice::<serde_json::Value>(&x));
            value.transpose().map_err(other)
        };
        let mut paths = Vec::new();
        if let Some(root) = read("zarr.json")? {
            let elements = root.pointer("/consolidated_metadata/metadata");
            let Some(elements) = elements.and_then(|x| x.as_object()) else {
                return Ok(None);
            };
            paths.extend(elements.keys().cloned());
        } else if let Some(root) = read(".zmetadata")? {
            let files = root.pointer("/metadata").and_then(|x| x.as_object());
            let files = files.into_iter().flat_map(|x| x.keys());
            paths.extend(files.filter_map(|x| Some(x.rsplit_once('/')?.0.to_owned())));
        } else {
            return Ok(None);
        }
        let names: BTreeSet<_> = paths
            .iter()
            .filter_map(|x| x.strip_prefix(prefix.as_str())?.split('/').next())
            .collect();
        let prefixes = names
            .into_iter()
            .map(|x| StorePrefix::new(format!("{}{x}/", prefix.as_str())));
        let prefixes = prefixes.collect::<Result<_, _>>().map_err(other)?;
        Ok(Some(StoreKeysPrefixes::new(vec![], prefixes)))
    }

    /// Of several elements at the same time.
    pub(crate) fn load_metadata(&self, names: &[String]) -> Result<(), StorageError> {
        self.check_process()?;
        let is_v2 = self.shared.lock().is_v2;
        let files = if is_v2 {
            &METADATA[1..]
        } else {
            &METADATA[..1]
        };
        let mut wanted = Vec::new();
        for name in names {
            for file in files {
                wanted.push(Wanted {
                    key: StoreKey::new(format!("{name}/{file}")).map_err(other)?,
                    part: Part::Full,
                    n_reads: 1,
                });
            }
        }
        drop(self.load(wanted));
        Ok(())
    }
}
