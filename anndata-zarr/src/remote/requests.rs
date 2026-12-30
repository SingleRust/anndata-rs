//! Requests, several at the same time.

use super::{
    cache::{FULL, Limits, Loaded, Part, Request, State},
    other,
};
use crate::runtime::RUNTIME;
use object_store::{Error, GetOptions, GetRange, ObjectStore, ObjectStoreExt, path::Path};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use tokio::{sync::Semaphore, task::JoinHandle};
use zarrs_storage::{StorageError, StoreKey};

/// A part to load.
pub(super) struct Wanted {
    pub(super) key: StoreKey,
    pub(super) part: Part,
    /// Expected number of reads.
    pub(super) n_reads: usize,
}

pub(super) type Task = JoinHandle<Result<Option<Loaded>, StorageError>>;

pub(super) struct Shared {
    pub(super) limits: Limits,
    pub(super) objects: Arc<dyn ObjectStore>,
    pub(super) state: Mutex<State>,
    /// A request is done.
    pub(super) done: Condvar,
    pub(super) requests: Semaphore,
}

/// Removes a request from `loading`.
struct Loading {
    shared: Arc<Shared>,
    key: StoreKey,
    id: u64,
}

impl Drop for Loading {
    fn drop(&mut self) {
        let mut state = self.shared.lock();
        if let Some(parts) = state.loading.get_mut(&self.key) {
            parts.retain(|x| x.0 != self.id);
            if parts.is_empty() {
                state.loading.remove(&self.key);
            }
        }
        drop(state);
        self.shared.done.notify_all();
    }
}

impl Shared {
    pub(super) fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(super) fn start(
        self: &Arc<Self>,
        state: &mut State,
        key: StoreKey,
        part: Part,
        n: usize,
    ) -> Task {
        let part = match part {
            Part::Tail(n) => Part::Tail(n.max(self.limits.tail_bytes)),
            Part::Range(FULL) => Part::Full,
            part => part,
        };
        // `Range` comes from an index: only valid for the same version.
        let version = match &part {
            Part::Range(_) => state.objects.get(&key).and_then(|x| x.version.clone()),
            _ => None,
        };
        let (id, writes) = (state.tick(), state.writes);
        let parts = state.loading.entry(key.clone()).or_default();
        parts.push((id, part.clone()));
        let loading = Loading {
            shared: self.clone(),
            key,
            id,
        };
        RUNTIME.spawn(async move {
            let Loading { shared, key, .. } = &loading;
            let loaded = shared.fetch(key, part, version).await;
            let mut state = shared.lock();
            match &loaded {
                Ok(loaded) if state.writes == writes => {
                    state.insert(key, loaded.as_ref(), n);
                }
                Ok(_) => {}
                Err(_) => state.forget(|_| true),
            }
            drop(state);
            loaded
        })
    }

    async fn fetch(
        &self,
        key: &StoreKey,
        part: Part,
        version: Option<String>,
    ) -> Result<Option<Loaded>, StorageError> {
        let _permit = self.requests.acquire().await.map_err(other)?;
        let path = Path::from(key.as_str());
        let options = |range| {
            // Weak versions never match.
            let version = version.clone().filter(|x| !x.starts_with("W/"));
            GetOptions::new().with_range(range).with_if_match(version)
        };
        let result = match part {
            Part::Full => self.objects.get_opts(&path, options(None)).await,
            Part::Range(range) => {
                let range = Some(GetRange::Bounded(range));
                self.objects.get_opts(&path, options(range)).await
            }
            Part::Tail(n) => {
                let range = Some(GetRange::Suffix(n));
                match self.objects.get_opts(&path, options(range)).await {
                    result @ (Ok(_) | Err(Error::NotFound { .. })) => result,
                    // Not supported by Azure
                    Err(_) => match self.objects.head(&path).await {
                        Ok(x) => {
                            let range = x.size.saturating_sub(n)..x.size;
                            let range = Some(GetRange::Bounded(range));
                            self.objects.get_opts(&path, options(range)).await
                        }
                        Err(e) => Err(e),
                    },
                }
            }
        };
        match result {
            Ok(x) => Ok(Some(Loaded {
                start: x.range.start,
                size: x.meta.size,
                version: x.meta.e_tag.clone(),
                bytes: x.bytes().await.map_err(other)?,
            })),
            Err(Error::NotFound { .. }) => Ok(None),
            Err(Error::Precondition { .. }) => Err(other(format!(
                "{key} was changed by another program, open the file again"
            ))),
            Err(e) => Err(other(e)),
        }
    }
}

/// Combine ranges that are close.
pub(super) fn to_requests(mut ranges: Vec<Request>, limits: Limits) -> Vec<Request> {
    ranges.sort_unstable_by_key(|x| x.0.start);
    let mut requests: Vec<Request> = Vec::new();
    for (range, n_reads) in ranges {
        match requests.last_mut() {
            Some((last, n))
                if range.start <= last.end.saturating_add(limits.gap)
                    && range.end.saturating_sub(last.start) <= limits.request_bytes =>
            {
                last.end = last.end.max(range.end);
                *n += n_reads;
            }
            _ => requests.push((range, n_reads)),
        }
    }
    requests
}
