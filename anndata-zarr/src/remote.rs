//! Remote stores with few requests:
//! - No size request before a read.
//! - All chunks of a read load at once, close ones in one request.
//! - Blocks read in order: the next ones load ahead.
//! - Loaded parts are used again for a while, see [`LIMITS`].
//!   Changes by other programs can stay unseen for that long.

mod arrays;
mod cache;
mod changes;
mod metadata;
mod requests;
mod storage;

use crate::runtime::{RUNTIME, TokioBlockOn};
use cache::{FULL, LIMITS, Limits, Part, State};
use object_store::{Error, ObjectStore, ObjectStoreExt, path::Path};
use requests::{Shared, Task, Wanted, to_requests};
use std::{
    collections::HashMap,
    sync::{Arc, Condvar, Mutex, PoisonError},
    time::Duration,
};
use tokio::sync::Semaphore;
use zarrs_object_store::AsyncObjectStore;
use zarrs_storage::{
    MaybeBytes, StorageError, StoreKey, storage_adapter::async_to_sync::AsyncToSyncStorageAdapter,
};

fn other(e: impl std::fmt::Display) -> StorageError {
    StorageError::Other(e.to_string())
}

type SyncStore = AsyncToSyncStorageAdapter<AsyncObjectStore<Arc<dyn ObjectStore>>, TokioBlockOn>;

pub(crate) struct RemoteStore {
    /// Requests and connections do not work in a fork of this process.
    process: u32,
    shared: Arc<Shared>,
    store: SyncStore,
}

impl RemoteStore {
    pub(crate) fn new(objects: Arc<dyn ObjectStore>, can_list: bool) -> Self {
        Self::with_limits(objects, can_list, LIMITS)
    }

    fn with_limits(objects: Arc<dyn ObjectStore>, can_list: bool, limits: Limits) -> Self {
        let store = Arc::new(AsyncObjectStore::new(objects.clone()));
        let mut state = State::new(limits);
        state.can_list = can_list;
        Self {
            process: std::process::id(),
            shared: Arc::new(Shared {
                limits,
                objects,
                state: Mutex::new(state),
                done: Condvar::new(),
                requests: Semaphore::new(limits.requests),
            }),
            store: AsyncToSyncStorageAdapter::new(store, TokioBlockOn),
        }
    }

    pub(super) fn check_process(&self) -> Result<(), StorageError> {
        if self.process == std::process::id() {
            Ok(())
        } else {
            Err(other(
                "remote stores opened before a fork cannot be used in the forked process, \
                 open the store again there",
            ))
        }
    }

    /// For everything but reads.
    fn store(&self) -> Result<&SyncStore, StorageError> {
        self.check_process().map(|()| &self.store)
    }

    fn read(&self, key: &StoreKey, part: &Part) -> Result<MaybeBytes, StorageError> {
        self.check_process()?;
        let mut state = self.shared.lock();
        let task = loop {
            if let Some(bytes) = state.read(key, part) {
                return Ok(bytes);
            }
            let planned = state.take_planned(key, part);
            for (range, n) in &planned {
                let part = Part::Range(range.clone());
                drop(self.shared.start(&mut state, key.clone(), part, *n));
            }
            if planned.is_empty() && !state.is_loading(key, part) {
                break self.shared.start(&mut state, key.clone(), part.clone(), 0);
            }
            let wait = self.shared.done.wait(state);
            state = wait.unwrap_or_else(PoisonError::into_inner);
        };
        drop(state);
        let Some(loaded) = RUNTIME.block_on(task).map_err(other)?? else {
            return Ok(None);
        };
        let error = || {
            let (size, start) = (loaded.bytes.len(), loaded.start);
            other(format!(
                "{key}: expected {part:?}, got {size} bytes at {start}"
            ))
        };
        loaded.cut(part).map(Some).ok_or_else(error)
    }

    /// Start loading what is not there yet.
    fn load(&self, wanted: Vec<Wanted>) -> Vec<Task> {
        let mut state = self.shared.lock();
        let mut tasks = Vec::new();
        let mut ranges = HashMap::new();
        let mut found = HashMap::new();
        for x in wanted {
            let (key, part, n_reads) = (x.key, x.part, x.n_reads);
            if state.is_missing(&key) || state.is_loading(&key, &part) {
                continue;
            }
            if let Some((_, segment)) = state.find(&key, &part) {
                *found.entry((key, segment.loaded.start)).or_insert(0) += n_reads;
                continue;
            }
            let planned = state.take_planned(&key, &part);
            if !planned.is_empty() {
                for (range, n) in planned {
                    let part = Part::Range(range);
                    tasks.push(self.shared.start(&mut state, key.clone(), part, n));
                }
            } else if let Part::Range(range) = part {
                let list = ranges.entry(key).or_insert_with(Vec::new);
                list.push((range, n_reads));
            } else {
                tasks.push(self.shared.start(&mut state, key, part, n_reads));
            }
        }
        // Keep what is there until it is read
        for ((key, start), n_reads) in found {
            let object = state.objects.get_mut(&key);
            for x in object.into_iter().flat_map(|x| &mut x.segments) {
                if x.loaded.start == start {
                    x.unread = x.unread.max(n_reads);
                }
            }
        }
        for (key, ranges) in ranges {
            for (range, n) in to_requests(ranges, self.shared.limits) {
                let part = Part::Range(range);
                tasks.push(self.shared.start(&mut state, key.clone(), part, n));
            }
        }
        tasks
    }

    /// Load when the first of these ranges is read.
    fn plan(&self, wanted: Vec<Wanted>) {
        let mut ranges = HashMap::new();
        for x in wanted {
            let range = match x.part {
                Part::Range(range) => range,
                Part::Full => FULL,
                Part::Tail(_) => continue,
            };
            let list = ranges.entry(x.key).or_insert_with(Vec::new);
            list.push((range, x.n_reads));
        }
        let ranges = ranges.into_iter();
        let requests = ranges.map(|(key, ranges)| (key, to_requests(ranges, self.shared.limits)));
        self.shared.lock().planned.extend(requests);
    }

    fn wait(tasks: Vec<Task>) -> Result<(), StorageError> {
        RUNTIME.block_on(async {
            for task in tasks {
                task.await.map_err(other)??;
            }
            Ok(())
        })
    }

    /// Time since an object was written.
    pub(crate) fn age(&self, key: &StoreKey) -> Result<Option<Duration>, StorageError> {
        self.check_process()?;
        let path = Path::from(key.as_str());
        match RUNTIME.block_on(self.shared.objects.head(&path)) {
            Ok(x) => {
                let time = std::time::SystemTime::from(x.last_modified);
                Ok(Some(time.elapsed().unwrap_or_default()))
            }
            Err(Error::NotFound { .. }) => Ok(None),
            Err(error) => Err(other(error)),
        }
    }

    /// Before and after a write, for requests at the same time.
    fn write<T>(
        &self,
        is_changed: impl Fn(&StoreKey) -> bool,
        write: impl FnOnce(&SyncStore) -> Result<T, StorageError>,
    ) -> Result<T, StorageError> {
        let store = self.store()?;
        self.shared.lock().forget(&is_changed);
        let result = write(store);
        let mut state = self.shared.lock();
        state.forget(is_changed);
        state.root = None;
        result
    }
}

#[cfg(test)]
pub(crate) mod tests;
