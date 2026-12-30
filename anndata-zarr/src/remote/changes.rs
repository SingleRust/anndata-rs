//! Changes, in an order in which nobody can read a part of an element as if it was complete.

use super::{RemoteStore, other};
use crate::{is_metadata, runtime::RUNTIME};
use futures::StreamExt;
use object_store::{Error, ObjectStore, ObjectStoreExt, path::Path};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    sync::Arc,
};
use zarrs_storage::{
    Bytes, ListableStorageTraits, ReadableStorageTraits, StorageError, StoreKey, StorePrefix,
    WritableStorageTraits,
};

impl RemoteStore {
    /// Keep the metadata of the element at `path` here until [`Self::show`], so that nobody
    /// reads an element without all its data.
    pub(crate) fn hide(&self, path: &str) -> Result<(), StorageError> {
        let mut root = None;
        if path.is_empty() {
            // Of a new store. Other elements are not there yet
            self.set(&unfinished()?, Bytes::from_static(b"{}"))?;
            let key = StoreKey::new("zarr.json").map_err(other)?;
            root = self.metadata(&key)?.map(|x| (key.clone(), x));
            self.erase(&key)?;
        }
        let mut state = self.shared.lock();
        state.hidden.push(to_prefix(path));
        state.held.extend(root);
        Ok(())
    }

    /// End [`Self::hide`].
    pub(crate) fn show(&self, path: &str, is_complete: bool) -> Result<(), StorageError> {
        let prefix = to_prefix(path);
        let mut state = self.shared.lock();
        if let Some(i) = state.hidden.iter().position(|x| *x == prefix) {
            state.hidden.swap_remove(i);
        }
        if is_complete && state.is_hidden(&prefix) {
            return Ok(());
        }
        let is_inside = |x: &StoreKey| x.as_str().starts_with(&prefix);
        let held = std::mem::take(&mut state.held);
        let (ready, others) = held.into_iter().partition(|x| is_inside(&x.0));
        state.held = others;
        drop(state);
        let ready: BTreeMap<StoreKey, Bytes> = ready;
        if !is_complete {
            // What was written of these elements
            let names = ready.keys().filter_map(|x| {
                let (name, _) = x.as_str()[prefix.len()..].split_once('/')?;
                Some(format!("{prefix}{name}/"))
            });
            for name in names.collect::<HashSet<_>>() {
                self.erase_prefix(&StorePrefix::new(name)?)?;
            }
            if prefix.is_empty() {
                self.erase(&unfinished()?)?;
            }
            return Ok(());
        }
        let is_own = |x: &(StoreKey, Bytes)| !x.0.as_str()[prefix.len()..].contains('/');
        let (own, inner): (Vec<_>, Vec<_>) = ready.into_iter().partition(is_own);
        self.write(is_inside, |store| {
            let values: HashMap<_, _> = inner.iter().map(|x| (x.0.as_str(), &x.1)).collect();
            let keys: Vec<_> = inner.iter().map(|x| &x.0).collect();
            let put = |objects: Arc<dyn ObjectStore>, key: String| {
                let value = values.get(key.as_str()).map(|x| (*x).clone());
                async move {
                    let value = value.unwrap_or_default();
                    objects.put(&Path::from(key), value.into()).await.map(drop)
                }
            };
            self.for_all(&keys, put).map_err(|x| x.1)?;
            // Attributes before what shows the element
            let is_attributes = |x: &&(StoreKey, Bytes)| x.0.as_str().ends_with(".zattrs");
            let (first, last): (Vec<_>, Vec<_>) = own.iter().partition(is_attributes);
            for (key, value) in first.into_iter().chain(last) {
                store.set(key, value.clone())?;
            }
            if prefix.is_empty() {
                store.erase(&unfinished()?)?;
            }
            Ok(())
        })
    }

    /// Whether the program that wrote this store was killed.
    pub(crate) fn is_unfinished(&self) -> Result<bool, StorageError> {
        Ok(self.get(&unfinished()?)?.is_some())
    }

    /// Delete an element. If that stops, nobody can read a part of it.
    pub(crate) fn delete(&self, prefix: &StorePrefix) -> Result<(), StorageError> {
        self.shared.lock().held.retain(|x, _| !x.has_prefix(prefix));
        self.write(
            |x| x.has_prefix(prefix),
            |store| {
                let keys = store.list_prefix(prefix)?;
                let (metadata, data): (Vec<_>, Vec<_>) = keys.iter().partition(|x| is_metadata(x));
                let is_own = |x: &&StoreKey| !x.as_str()[prefix.as_str().len()..].contains('/');
                let (own, inner): (Vec<_>, Vec<_>) = metadata.into_iter().partition(is_own);
                for keys in [own, inner, data] {
                    let paths = keys.iter().map(|x| Ok(Path::from(x.as_str())));
                    let paths = futures::stream::iter(paths.collect::<Vec<_>>()).boxed();
                    let deleted = self.shared.objects.delete_stream(paths);
                    let is_missing = |x: &Error| matches!(x, Error::NotFound { .. });
                    for x in RUNTIME.block_on(deleted.collect::<Vec<_>>()) {
                        x.map(drop)
                            .or_else(|e| is_missing(&e).then_some(()).ok_or(e))
                            .map_err(other)?;
                    }
                }
                Ok(())
            },
        )
    }
}

/// Only there while a new store is written.
fn unfinished() -> Result<StoreKey, StorageError> {
    StoreKey::new(".unfinished").map_err(other)
}

fn to_prefix(path: &str) -> String {
    let path = path.trim_matches('/');
    let end = if path.is_empty() { "" } else { "/" };
    format!("{path}{end}")
}

impl RemoteStore {
    /// Copy the objects of `from` over those of `to`, and delete the others there except in
    /// `keep`. All are prefixes that end with `/`. An error comes with whether nothing is
    /// changed. Can be repeated after an error.
    pub(crate) fn replace(
        &self,
        from: &str,
        to: &str,
        keep: Option<&str>,
    ) -> Result<(), (bool, StorageError)> {
        let mut is_undone = true;
        let result = self.replace_all(from, to, keep, &mut is_undone);
        result.map_err(|error| (is_undone, error))
    }

    fn replace_all(
        &self,
        from: &str,
        to: &str,
        keep: Option<&str>,
        is_undone: &mut bool,
    ) -> Result<(), StorageError> {
        let store = self.store()?;
        let new = store.list_prefix(&StorePrefix::new(from)?)?;
        if new.is_empty() {
            return Err(other(format!("there is no data in {from}")));
        }
        let old = store.list_prefix(&StorePrefix::new(to)?)?;
        let target = |x: &StoreKey| StoreKey::new(x.as_str().replacen(from, to, 1));
        let targets = new.iter().map(target).collect::<Result<HashSet<_>, _>>()?;
        let (metadata, data): (Vec<_>, Vec<_>) = new.iter().partition(|x| is_metadata(x));
        let prefix = StorePrefix::new(to)?;
        let copy = |keys: &[&StoreKey]| {
            self.for_all(keys, |objects, key| async move {
                let target = key.replacen(from, to, 1);
                objects.copy(&Path::from(key), &Path::from(target)).await
            })
        };
        let delete = |keys: &[&StoreKey]| {
            let run = |objects: Arc<dyn ObjectStore>, key: String| async move {
                objects.delete(&Path::from(key)).await
            };
            self.for_all(keys, run).map_err(|x| x.1)
        };
        let is_outdated = |x: &&StoreKey| {
            !targets.contains(*x) && !keep.is_some_and(|keep| x.as_str().starts_with(keep))
        };
        let outdated: Vec<_> = old.iter().filter(is_outdated).collect();
        // Without these there is no element: readers in between must not get a mix of
        // old and new data
        let is_own = |x: &&StoreKey| is_metadata(x) && !x.as_str()[to.len()..].contains('/');
        let own: Vec<_> = old.iter().filter(is_own).collect();
        let saved = own.iter().map(|x| store.get(x));
        let saved = saved.collect::<Result<Vec<_>, _>>()?;
        self.write(
            |x| x.has_prefix(&prefix),
            |_| {
                *is_undone = false;
                delete(&own)?;
                if let Err((n_copied, error)) = copy(&data) {
                    // For example if the server does not support it
                    if n_copied == 0 {
                        for (key, value) in own.iter().zip(saved) {
                            value.map_or(Ok(()), |value| store.set(key, value))?;
                        }
                        *is_undone = true;
                    }
                    return Err(error);
                }
                copy(&metadata).map_err(|x| x.1)?;
                delete(&outdated)
            },
        )
    }

    /// Several at the same time. Returns after the last one. An error comes with how many
    /// worked.
    fn for_all<F: Future<Output = object_store::Result<()>> + Send>(
        &self,
        keys: &[&StoreKey],
        run: impl Fn(Arc<dyn ObjectStore>, String) -> F,
    ) -> Result<(), (usize, StorageError)> {
        let tasks = keys.iter().map(|key| {
            let task = run(self.shared.objects.clone(), key.as_str().to_owned());
            async move {
                let _permit = self.shared.requests.acquire().await;
                task.await
            }
        });
        let results = RUNTIME.block_on(futures::future::join_all(tasks));
        let n_done = results.iter().filter(|x| x.is_ok()).count();
        let result = results.into_iter().collect::<object_store::Result<()>>();
        result.map_err(|x| (n_done, other(x)))
    }
}
