//! What is loaded, for how long, and what comes next.

use anndata::data::utils::to_usize;
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    ops::Range,
    time::{Duration, Instant},
};
use zarrs_storage::{Bytes, MaybeBytes, StoreKey};

#[derive(Clone, Copy)]
pub(super) struct Limits {
    /// Loaded parts are used for this long.
    pub(super) keep: Duration,
    /// Requests at the same time.
    pub(super) requests: usize,
    /// Ranges closer than this are one request.
    pub(super) gap: u64,
    /// Requests are split at this size, but not within a chunk.
    pub(super) request_bytes: u64,
    /// Small arrays fit in the request for their index.
    pub(super) tail_bytes: u64,
    /// For parts that were read before.
    pub(super) read_bytes: usize,
    /// For parts that are read soon.
    pub(super) unread_bytes: usize,
    /// Smaller parts count as unread.
    pub(super) small_bytes: usize,
    /// More are kept only if a part is loaded.
    pub(super) objects: usize,

    // Uncompressed sizes
    /// Larger reads are done in pieces.
    pub(super) piece_bytes: u64,
    /// Smaller shards load without a request for their index.
    pub(super) shard_bytes: u64,
    /// For loading ahead.
    pub(super) ahead_bytes: u64,
}

pub(super) const LIMITS: Limits = Limits {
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

/// Bytes, and the expected number of reads. All bytes: [`FULL`].
pub(super) type Request = (Range<u64>, usize);

pub(super) const FULL: Range<u64> = 0..u64::MAX;

#[derive(Clone)]
pub(super) struct Loaded {
    pub(super) start: u64,
    pub(super) size: u64,
    pub(super) version: Option<String>,
    pub(super) bytes: Bytes,
}

impl Loaded {
    pub(super) fn cut(&self, part: &Part) -> Option<Bytes> {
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

pub(super) struct Segment {
    pub(super) loaded: Loaded,
    /// Not used after this.
    end: Instant,
    /// Last use.
    used: u64,
    /// Expected number of reads.
    pub(super) unread: usize,
}

impl Segment {
    fn is_unread(&self) -> bool {
        self.unread > 0 && Instant::now() < self.end
    }
}

#[derive(Default)]
pub(super) struct Object {
    pub(super) version: Option<String>,
    /// No such object, valid until then.
    missing: Option<Instant>,
    pub(super) segments: Vec<Segment>,
}

/// Reads in order along the first axis.
struct Stream {
    rows: Range<u64>,
    /// End of what is loaded.
    ahead: u64,
    window_bytes: u64,
}

pub(super) struct State {
    limits: Limits,
    pub(super) objects: HashMap<StoreKey, Object>,
    pub(super) loading: HashMap<StoreKey, Vec<(u64, Part)>>,
    streams: HashMap<String, Stream>,
    /// Requests for later, and the number of reads each is for.
    pub(super) planned: HashMap<StoreKey, Vec<Request>>,
    /// Names in the root folder, valid until then.
    pub(super) root: Option<(Instant, HashSet<String>)>,
    /// Prefixes whose metadata is written last, see [`RemoteStore::hide`].
    pub(super) hidden: Vec<String>,
    pub(super) held: BTreeMap<StoreKey, Bytes>,
    pub(super) can_list: bool,
    pub(super) is_v2: bool,
    pub(super) bytes: usize,
    /// Check the limits from this size on.
    evict_at: usize,
    /// Counts uses and requests.
    clock: u64,
    /// Counts writes: a request from before is not kept.
    pub(super) writes: u64,
}

impl State {
    pub(super) fn new(limits: Limits) -> Self {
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

    pub(super) fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    pub(super) fn find(&mut self, key: &StoreKey, part: &Part) -> Option<(Bytes, &mut Segment)> {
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
    pub(super) fn is_hidden(&self, path: &str) -> bool {
        self.hidden.iter().any(|x| path.starts_with(x))
    }

    pub(super) fn is_missing(&self, key: &StoreKey) -> bool {
        let object = self.objects.get(key);
        object
            .and_then(|x| x.missing)
            .is_some_and(|end| Instant::now() < end)
    }

    pub(super) fn read(&mut self, key: &StoreKey, part: &Part) -> Option<MaybeBytes> {
        if self.is_missing(key) {
            return Some(None);
        }
        let (bytes, segment) = self.find(key, part)?;
        segment.unread = segment.unread.saturating_sub(1);
        Some(Some(bytes))
    }

    pub(super) fn is_loading(&self, key: &StoreKey, part: &Part) -> bool {
        self.loading.get(key).is_some_and(|parts| {
            parts.iter().any(|(_, x)| match (x, part) {
                (Part::Range(x), Part::Range(part)) => x.start <= part.start && part.end <= x.end,
                (Part::Range(_), _) => false,
                _ => true,
            })
        })
    }

    pub(super) fn insert(&mut self, key: &StoreKey, loaded: Option<&Loaded>, unread: usize) {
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
    pub(super) fn take_planned(&mut self, key: &StoreKey, part: &Part) -> Vec<Request> {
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

    pub(super) fn forget(&mut self, is_old: impl Fn(&StoreKey) -> bool) {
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
    pub(super) fn next_rows(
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
