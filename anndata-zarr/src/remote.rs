//! Remote stores with few requests:
//! - No size request before a read.
//! - All chunks of a read load at once, close ones in one request.
//! - Blocks read in order: the next ones load ahead.
//! - Loaded parts are used again for a while, see [`LIMITS`].
//!   Changes by other programs can stay unseen for that long.

use super::{METADATA, RUNTIME, TokioBlockOn, ZarrDataset, ZarrGroup, is_metadata, select};
use anndata::backend::{BackendData, DatasetOp, GroupOp, Value};
use anndata::data::utils::to_usize;
use anndata::data::{SelectInfoBounds, SelectInfoElem, SelectInfoElemBounds};
use anyhow::Result;
use futures::StreamExt;
use ndarray::{Array, ArrayD, Axis, Dimension, Ix1};
use object_store::{Error, GetOptions, GetRange, ObjectStore, ObjectStoreExt, path::Path};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    ops::Range,
    sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError},
    time::{Duration, Instant},
};
use tokio::{sync::Semaphore, task::JoinHandle};
use zarrs::array::{ArrayShardedExt, ArrayShardedReadableExt, ArraySubset};
use zarrs_object_store::AsyncObjectStore;
use zarrs_storage::{
    Bytes, ListableStorageTraits, MaybeBytes, MaybeBytesIterator, OffsetBytesIterator,
    ReadableStorageTraits, StorageError, StoreKey, StoreKeys, StoreKeysPrefixes, StorePrefix,
    WritableStorageTraits,
    byte_range::{ByteRange, ByteRangeIterator},
    storage_adapter::async_to_sync::AsyncToSyncStorageAdapter,
};

/// Guess for a string.
const STRING_BYTES: u64 = 16;

#[derive(Clone, Copy)]
struct Limits {
    /// Loaded parts are used for this long.
    keep: Duration,
    /// Requests at the same time.
    requests: usize,
    /// Ranges closer than this are one request.
    gap: u64,
    /// Requests are split at this size, but not within a chunk.
    request_bytes: u64,
    /// Small arrays fit in the request for their index.
    tail_bytes: u64,
    /// For parts that were read before.
    read_bytes: usize,
    /// For parts that are read soon.
    unread_bytes: usize,
    /// Smaller parts count as unread.
    small_bytes: usize,
    /// More are kept only if a part is loaded.
    objects: usize,

    // Uncompressed sizes
    /// Larger reads are done in pieces.
    piece_bytes: u64,
    /// Smaller shards load without a request for their index.
    shard_bytes: u64,
    /// For loading ahead.
    ahead_bytes: u64,
}

const LIMITS: Limits = Limits {
    keep: Duration::from_secs(60),
    requests: 32,
    gap: 256 << 10,
    request_bytes: 8 << 20,
    tail_bytes: 16 << 10,
    read_bytes: 32 << 20,
    unread_bytes: 256 << 20,
    small_bytes: 8 << 10,
    objects: 10_000,
    piece_bytes: 32 << 20,
    shard_bytes: 16 << 20,
    ahead_bytes: 16 << 20,
};

/// A part of an object.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Part {
    Full,
    Range(Range<u64>),
    Tail(u64),
}

/// A part to load.
struct Wanted {
    key: StoreKey,
    part: Part,
    /// Expected number of reads.
    n_reads: usize,
}

/// Bytes, and the expected number of reads. All bytes: [`FULL`].
type Request = (Range<u64>, usize);
const FULL: Range<u64> = 0..u64::MAX;

type Task = JoinHandle<Result<Option<Loaded>, StorageError>>;

#[derive(Clone)]
struct Loaded {
    start: u64,
    size: u64,
    version: Option<String>,
    bytes: Bytes,
}

impl Loaded {
    fn cut(&self, part: &Part) -> Option<Bytes> {
        let range = match part {
            Part::Full => 0..self.size,
            Part::Range(range) => range.clone(),
            Part::Tail(n) => self.size.saturating_sub(*n)..self.size,
        };
        let start = range.start.checked_sub(self.start)?;
        let end = range.end.checked_sub(self.start)?;
        (start <= end && end <= self.bytes.len() as u64)
            .then(|| self.bytes.slice(to_usize(start)..to_usize(end)))
    }
}

struct Segment {
    loaded: Loaded,
    /// Not used after this.
    end: Instant,
    /// Last use.
    used: u64,
    /// Expected number of reads.
    unread: usize,
}

impl Segment {
    fn is_unread(&self) -> bool {
        self.unread > 0 && Instant::now() < self.end
    }
}

#[derive(Default)]
struct Object {
    version: Option<String>,
    /// No such object, valid until then.
    missing: Option<Instant>,
    segments: Vec<Segment>,
}

/// Reads in order along the first axis.
struct Stream {
    rows: Range<u64>,
    /// End of what is loaded.
    ahead: u64,
    window_bytes: u64,
}

struct State {
    limits: Limits,
    objects: HashMap<StoreKey, Object>,
    loading: HashMap<StoreKey, Vec<(u64, Part)>>,
    streams: HashMap<String, Stream>,
    /// Requests for later, and the number of reads each is for.
    planned: HashMap<StoreKey, Vec<Request>>,
    /// Names in the root folder, valid until then.
    root: Option<(Instant, HashSet<String>)>,
    /// Prefixes whose metadata is written last, see [`RemoteStore::hide`].
    hidden: Vec<String>,
    held: BTreeMap<StoreKey, Bytes>,
    can_list: bool,
    is_v2: bool,
    bytes: usize,
    /// Check the limits from this size on.
    evict_at: usize,
    /// Counts uses and requests.
    clock: u64,
    /// Counts writes: a request from before is not kept.
    writes: u64,
}

impl State {
    fn new(limits: Limits) -> Self {
        Self {
            limits,
            objects: HashMap::new(),
            loading: HashMap::new(),
            streams: HashMap::new(),
            planned: HashMap::new(),
            root: None,
            hidden: Vec::new(),
            held: BTreeMap::new(),
            can_list: true,
            is_v2: false,
            bytes: 0,
            evict_at: limits.read_bytes,
            clock: 0,
            writes: 0,
        }
    }

    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    fn find(&mut self, key: &StoreKey, part: &Part) -> Option<(Bytes, &mut Segment)> {
        let clock = self.tick();
        let object = self.objects.get_mut(key)?;
        object.segments.iter_mut().find_map(|segment| {
            let bytes = segment.loaded.cut(part)?;
            (Instant::now() < segment.end).then(|| {
                segment.used = clock;
                (bytes, segment)
            })
        })
    }

    /// See [`RemoteStore::hide`].
    fn is_hidden(&self, path: &str) -> bool {
        self.hidden.iter().any(|x| path.starts_with(x))
    }

    fn is_missing(&self, key: &StoreKey) -> bool {
        let object = self.objects.get(key);
        object
            .and_then(|x| x.missing)
            .is_some_and(|end| Instant::now() < end)
    }

    fn read(&mut self, key: &StoreKey, part: &Part) -> Option<MaybeBytes> {
        if self.is_missing(key) {
            return Some(None);
        }
        let (bytes, segment) = self.find(key, part)?;
        segment.unread = segment.unread.saturating_sub(1);
        Some(Some(bytes))
    }

    fn is_loading(&self, key: &StoreKey, part: &Part) -> bool {
        self.loading.get(key).is_some_and(|parts| {
            parts.iter().any(|(_, x)| match (x, part) {
                (Part::Range(x), Part::Range(part)) => x.start <= part.start && part.end <= x.end,
                (Part::Range(_), _) => false,
                _ => true,
            })
        })
    }

    fn insert(&mut self, key: &StoreKey, loaded: Option<&Loaded>, unread: usize) {
        let used = self.tick();
        let end = Instant::now() + self.limits.keep;
        let object = self.objects.entry(key.clone()).or_default();
        let count = |x: &[Segment]| x.iter().map(|x| x.loaded.bytes.len()).sum::<usize>();
        let before = count(&object.segments);
        let version = loaded.and_then(|x| x.version.clone());
        if loaded.is_none() || object.version != version {
            object.segments.clear();
        }
        object.version = version;
        object.missing = loaded.is_none().then_some(end);
        if let Some(loaded) = loaded {
            object.segments.push(Segment {
                loaded: loaded.clone(),
                end,
                used,
                unread,
            });
        }
        self.bytes = self.bytes + count(&object.segments) - before;
        if self.bytes > self.evict_at {
            self.evict();
            let limit = self.limits.read_bytes;
            self.evict_at = limit.max(self.bytes + limit / 4);
        }
    }

    fn evict(&mut self) {
        let limits = self.limits;
        let (mut used, mut unread) = (Vec::new(), Vec::new());
        for (key, object) in &self.objects {
            for x in &object.segments {
                let size = x.loaded.bytes.len();
                let is_kept = x.is_unread() || size <= self.limits.small_bytes;
                let list = if is_kept { &mut unread } else { &mut used };
                list.push((x.used, size, key.clone()));
            }
        }
        for (mut segments, limit) in [(used, limits.read_bytes), (unread, limits.unread_bytes)] {
            let mut bytes = segments.iter().map(|x| x.1).sum::<usize>();
            segments.sort_unstable_by_key(|x| x.0);
            for (id, size, key) in segments {
                if bytes <= limit {
                    break;
                }
                if let Some(object) = self.objects.get_mut(&key) {
                    object.segments.retain(|x| x.used != id);
                }
                bytes -= size;
                self.bytes -= size;
            }
        }
        if self.objects.len() > limits.objects {
            self.objects.retain(|_, x| !x.segments.is_empty());
        }
    }

    /// The planned request with this part, and the one after it.
    fn take_planned(&mut self, key: &StoreKey, part: &Part) -> Vec<Request> {
        let Some(requests) = self.planned.get_mut(key) else {
            return Vec::new();
        };
        let range = match part {
            Part::Range(range) => range,
            Part::Full | Part::Tail(_) => &FULL,
        };
        let i = requests.partition_point(|x| x.0.end < range.end);
        match requests.get(i) {
            Some(x) if x.0.start <= range.start => {
                let is_low = self.bytes < self.limits.unread_bytes / 2;
                let end = i + if is_low { 2 } else { 1 };
                requests.drain(i..requests.len().min(end)).collect()
            }
            _ => Vec::new(),
        }
    }

    fn forget(&mut self, is_old: impl Fn(&StoreKey) -> bool) {
        self.writes += 1;
        self.objects.retain(|key, object| {
            let keep = !is_old(key);
            if !keep {
                let bytes = object.segments.iter().map(|x| x.loaded.bytes.len());
                self.bytes -= bytes.sum::<usize>();
            }
            keep
        });
        self.streams.clear();
        self.planned.clear();
    }

    /// The next rows to load if `rows` follow the last read.
    fn next_rows(
        &mut self,
        path: &str,
        rows: Range<u64>,
        row_bytes: u64,
        n_rows: u64,
        unit: u64,
    ) -> Option<Range<u64>> {
        let bytes = (rows.end - rows.start) * row_bytes;
        let stream = self.streams.get_mut(path).filter(|x| {
            x.rows.start < rows.start && rows.start <= x.rows.end && x.rows.end < rows.end
        });
        let Some(stream) = stream else {
            let stream = Stream {
                ahead: rows.end,
                rows,
                window_bytes: 0,
            };
            self.streams.insert(path.to_owned(), stream);
            return None;
        };
        stream.ahead = stream.ahead.max(rows.end);
        stream.rows = rows;
        if (stream.ahead - stream.rows.end) * row_bytes > stream.window_bytes / 2 {
            return None;
        }
        stream.window_bytes = (2 * stream.window_bytes.max(bytes)).min(self.limits.ahead_bytes);
        let end = stream.rows.end + stream.window_bytes / row_bytes.max(1);
        let end = end.next_multiple_of(unit).min(n_rows);
        let start = stream.ahead;
        stream.ahead = start.max(end);
        (start < end).then_some(start..end)
    }
}

struct Shared {
    limits: Limits,
    objects: Arc<dyn ObjectStore>,
    state: Mutex<State>,
    /// A request is done.
    done: Condvar,
    requests: Semaphore,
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

fn other(e: impl std::fmt::Display) -> StorageError {
    StorageError::Other(e.to_string())
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn start(self: &Arc<Self>, state: &mut State, key: StoreKey, part: Part, n: usize) -> Task {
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
fn to_requests(mut ranges: Vec<Request>, limits: Limits) -> Vec<Request> {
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

    /// `zarr.json`, `.zgroup`, ...
    fn metadata(&self, key: &StoreKey) -> Result<MaybeBytes, StorageError> {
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
    fn names_in_metadata(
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

/// Only there while a new store is written.
fn unfinished() -> Result<StoreKey, StorageError> {
    StoreKey::new(".unfinished").map_err(other)
}

fn to_prefix(path: &str) -> String {
    let path = path.trim_matches('/');
    let end = if path.is_empty() { "" } else { "/" };
    format!("{path}{end}")
}

// Commits of drafts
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
        if let (false, Some(chunk)) = (shards.is_empty(), chunk) {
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
        }
        Ok(wanted)
    }

    /// What to read for a selection, and the order of its rows if it is not sorted.
    fn pieces(
        &self,
        bounds: &SelectInfoBounds<'_>,
        limits: Limits,
    ) -> Result<(Vec<Piece>, Option<Vec<usize>>)> {
        let mut ranges = Vec::new();
        let mut picks = Vec::new();
        for x in bounds.iter() {
            if let SelectInfoElemBounds::Slice(x) = x
                && x.step == 1
            {
                ranges.push(x.start as u64..x.end as u64);
                picks.push(None);
            } else {
                let mut x = x.to_vec();
                let start = x.iter().min().map_or(0, |x| *x);
                let end = x.iter().max().map_or(0, |x| *x + 1);
                for x in &mut x {
                    *x -= start;
                }
                ranges.push(start as u64..end as u64);
                picks.push(Some(x));
            }
        }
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
        let mut runs: Vec<(Range<u64>, Vec<u64>)> = Vec::new();
        for i in &order {
            let row = rows.start + picked[*i] as u64;
            let chunk = row / unit;
            match runs.last_mut() {
                Some((chunks, run))
                    if chunk <= chunks.end && (chunk + 1 - chunks.start) * unit <= step =>
                {
                    chunks.end = chunk + 1;
                    run.push(row);
                }
                _ => runs.push((chunk..chunk + 1, vec![row])),
            }
        }
        let pieces = runs.into_iter().map(|(chunks, run)| {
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
    pub(super) fn read_remote<T, S, D>(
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
    pub(super) fn load_selection<S>(&self, remote: &RemoteStore, selection: &[S]) -> Result<()>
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

#[cfg(test)]
pub(crate) mod tests;
