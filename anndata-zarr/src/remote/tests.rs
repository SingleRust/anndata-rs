mod stops;

use super::*;
use crate::{Zarr, ZarrStore, select};
use anndata::{
    AnnData, AnnDataOp, ArrayData, ArrayElemOp,
    backend::{AttributeOp, DatasetOp, GroupOp, Value},
    data::SelectInfoElem,
};
use futures::{StreamExt, stream::BoxStream};
use ndarray::{Array1, ArrayD, Ix1, IxDyn};
use ndarray_rand::rand::{Rng, SeedableRng, rngs::StdRng};
use object_store::{
    CopyOptions, GetOptions, GetRange, GetResult, ListResult, MultipartUpload, ObjectMeta,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, memory::InMemory,
};
use std::{
    fmt::{Debug, Display, Formatter},
    sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed},
};
use zarrs_storage::{
    ListableStorageTraits, ReadableStorageTraits, StorePrefix, WritableStorageTraits,
    byte_range::ByteRange,
};

/// An object store in memory that logs its requests.
#[derive(Default)]
struct Objects {
    data: InMemory,
    log: Mutex<Vec<String>>,
    has_no_suffix: bool,
    has_no_list: bool,
    /// Every n-th read fails.
    fail: AtomicUsize,
    is_slow: AtomicBool,
    /// Answers arrive after this many milliseconds.
    delay: AtomicU64,
    /// Changes so far, and from which one on they fail. 0: never.
    changes: AtomicUsize,
    fail_from: AtomicUsize,
    /// Only that one fails.
    fails_once: AtomicBool,
}

impl Objects {
    fn log(&self, kind: &str, path: Option<&Path>, range: Option<&GetRange>) -> usize {
        let mut log = self.log.lock().unwrap();
        log.push(format!("{kind} {path:?} {range:?}"));
        log.len()
    }

    fn change(&self) -> object_store::Result<()> {
        let i = self.changes.fetch_add(1, Relaxed) + 1;
        let from = self.fail_from.load(Relaxed);
        if from > 0 && (i == from || (i > from && !self.fails_once.load(Relaxed))) {
            return Err(Error::Generic {
                store: "test",
                source: "stopped".into(),
            });
        }
        Ok(())
    }

    /// Requests since the last call.
    fn take(&self) -> Vec<String> {
        std::mem::take(&mut self.log.lock().unwrap())
    }
}

impl Display for Objects {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "test")
    }
}

impl Debug for Objects {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "test")
    }
}

#[async_trait::async_trait]
impl ObjectStore for Objects {
    async fn put_opts(
        &self,
        path: &Path,
        data: PutPayload,
        options: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.change()?;
        self.data.put_opts(path, data, options).await
    }

    async fn put_multipart_opts(
        &self,
        path: &Path,
        options: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.data.put_multipart_opts(path, options).await
    }

    async fn get_opts(&self, path: &Path, options: GetOptions) -> object_store::Result<GetResult> {
        let kind = if options.head { "head" } else { "get" };
        let i = self.log(kind, Some(path), options.range.as_ref());
        if self.is_slow.load(Relaxed) {
            std::thread::sleep(Duration::from_micros((i as u64 * 7919) % 500));
        }
        let fail = self.fail.load(Relaxed);
        if fail > 0 && i.is_multiple_of(fail) {
            return Err(Error::Generic {
                store: "test",
                source: "broken".into(),
            });
        }
        if self.has_no_suffix && matches!(options.range, Some(GetRange::Suffix(_))) {
            return Err(Error::NotSupported {
                source: "suffix".into(),
            });
        }
        let result = self.data.get_opts(path, options).await;
        std::thread::sleep(Duration::from_millis(self.delay.load(Relaxed)));
        result
    }

    fn delete_stream(
        &self,
        paths: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        // One at a time, as if the program stops in between
        let results = futures::executor::block_on(paths.collect::<Vec<_>>());
        let delete = |path: object_store::Result<Path>| {
            self.change()?;
            let path = path?;
            let one = futures::stream::iter([Ok(path.clone())]).boxed();
            for x in futures::executor::block_on(self.data.delete_stream(one).collect::<Vec<_>>()) {
                x?;
            }
            Ok(path)
        };
        let results: Vec<_> = results.into_iter().map(delete).collect();
        futures::stream::iter(results).boxed()
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.log("list", prefix, None);
        self.data.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.log("list", prefix, None);
        if self.has_no_list {
            return Err(Error::NotImplemented {
                operation: "list".into(),
                implementer: "test".into(),
            });
        }
        self.data.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.change()?;
        self.data.copy_opts(from, to, options).await
    }
}

/// Small enough that every limit is reached.
const SMALL: Limits = Limits {
    keep: Duration::from_secs(60),
    requests: 4,
    gap: 100,
    request_bytes: 2000,
    tail_bytes: 50,
    read_bytes: 3000,
    unread_bytes: 10_000,
    small_bytes: 100,
    objects: 5,
    piece_bytes: 5000,
    shard_bytes: 1500,
    ahead_bytes: 3000,
};

fn open(objects: &Arc<Objects>, limits: Limits) -> ZarrStore {
    let remote = Arc::new(RemoteStore::with_limits(objects.clone(), true, limits));
    ZarrStore {
        inner: remote.clone(),
        remote: Some(remote),
        ..ZarrStore::open("memory").unwrap()
    }
}

/// Copy a local store.
fn upload(folder: &std::path::Path, objects: &Objects) {
    let mut folders = vec![folder.to_path_buf()];
    while let Some(x) = folders.pop() {
        for x in std::fs::read_dir(x).unwrap() {
            let file = x.unwrap().path();
            if file.is_dir() {
                folders.push(file);
            } else {
                let name = file.strip_prefix(folder).unwrap().to_str().unwrap();
                let data = std::fs::read(&file).unwrap();
                let path = Path::from(name);
                RUNTIME
                    .block_on(objects.data.put(&path, data.into()))
                    .unwrap();
            }
        }
    }
}

pub(crate) fn set(store: &ZarrStore, key: &str, value: &Value) {
    let value = value.to_string().into_bytes();
    store
        .set(&StoreKey::new(key).unwrap(), value.into())
        .unwrap();
}

pub(crate) const LAYOUTS: [&str; 12] = [
    "shards",
    "shards_raw",
    "shards_blosc",
    "index_first",
    "chunks",
    "chunks_raw",
    "v2",
    "v2_raw",
    "v2_blosc",
    "outer_codec",
    "transposed_in_shards",
    "transposed_shards",
];

/// Write an array the way `layout` says, `shard` is a multiple of `chunk`.
pub(crate) fn create(
    store: &ZarrStore,
    name: &str,
    layout: &str,
    array: &ArrayD<i32>,
    chunk: &[usize],
    shard: &[usize],
) {
    if layout.starts_with("v2") {
        let codec = match layout {
            "v2" => r#"{"id": "zstd", "level": 3}"#,
            // As in Python
            "v2_blosc" => {
                r#"{"id": "blosc", "cname": "lz4", "clevel": 5, "shuffle": 1, "blocksize": 0}"#
            }
            _ => "null",
        };
        let shape = array.shape();
        let text = format!(
            r#"{{"zarr_format": 2, "shape": {shape:?}, "chunks": {chunk:?}, "dtype": "<i4",
            "compressor": {codec}, "fill_value": 0, "order": "C", "filters": null}}"#
        );
        set(store, &format!("{name}/.zarray"), &text.parse().unwrap());
    } else {
        let bytes = r#"{"name": "bytes", "configuration": {"endian": "little"}}"#;
        let zstd = r#"{"name": "zstd", "configuration": {"level": 3, "checksum": false}}"#;
        let blosc = r#"{"name": "blosc", "configuration": {"typesize": 4, "cname": "zstd",
            "clevel": 1, "shuffle": "shuffle", "blocksize": 0}}"#;
        let order: Vec<usize> = (0..array.ndim()).rev().collect();
        let transpose =
            format!(r#"{{"name": "transpose", "configuration": {{"order": {order:?}}}}}"#);
        let inner = match layout {
            "shards_raw" => bytes.into(),
            "shards_blosc" => format!("{bytes}, {blosc}"),
            "transposed_in_shards" => {
                let bytes = bytes.replace("little", "big");
                format!(r#"{transpose}, {bytes}, {zstd}, {{"name": "crc32c"}}"#)
            }
            _ => format!("{bytes}, {zstd}"),
        };
        let place = if layout == "index_first" {
            "start"
        } else {
            "end"
        };
        let sharding = format!(
            r#"{{"name": "sharding_indexed", "configuration": {{"chunk_shape": {chunk:?},
            "codecs": [{inner}], "index_codecs": [{bytes}, {{"name": "crc32c"}}],
            "index_location": "{place}"}}}}"#
        );
        let (grid, codecs) = match layout {
            "chunks" => (chunk, format!("{bytes}, {zstd}")),
            "chunks_raw" => (chunk, bytes.to_owned()),
            "outer_codec" => (shard, format!("{sharding}, {zstd}")),
            "transposed_shards" => {
                // The shard is transposed before it is cut
                let turned: Vec<usize> = chunk.iter().rev().copied().collect();
                let cut = |x: &[usize]| format!(r#""chunk_shape": {x:?}"#);
                let sharding = sharding.replace(&cut(chunk), &cut(&turned));
                (shard, format!("{transpose}, {sharding}"))
            }
            _ => (shard, sharding),
        };
        let shape = array.shape();
        let text = format!(
            r#"{{"zarr_format": 3, "node_type": "array", "shape": {shape:?}, "data_type": "int32",
            "chunk_grid": {{"name": "regular", "configuration": {{"chunk_shape": {grid:?}}}}},
            "chunk_key_encoding": {{"name": "default", "configuration": {{"separator": "/"}}}},
            "fill_value": 0, "codecs": [{codecs}], "attributes": {{}}}}"#
        );
        set(store, &format!("{name}/zarr.json"), &text.parse().unwrap());
    }
    write(store, name, array);
}

fn write(store: &ZarrStore, name: &str, array: &ArrayD<i32>) {
    let dataset = store.open_dataset(name).unwrap();
    let full = vec![SelectInfoElem::full(); array.ndim()];
    dataset
        .write_array_slice(array.view().into(), &full)
        .unwrap();
}

/// Partly zeros, so some chunks are missing.
fn random_array(rng: &mut StdRng, shape: &[usize]) -> ArrayD<i32> {
    let mut zeros = 0;
    let data = (0..shape.iter().product()).map(|_| {
        if zeros == 0 && rng.random_ratio(1, 200) {
            zeros = rng.random_range(1..400);
        }
        zeros = i32::max(zeros - 1, 0);
        if zeros > 0 { 0 } else { rng.random() }
    });
    ArrayD::from_shape_vec(shape, data.collect()).unwrap()
}

pub(crate) fn random_selection(rng: &mut StdRng, size: usize) -> SelectInfoElem {
    let n = rng.random_range(0..=size.min(40));
    let mut picked: Vec<usize> = (0..n).map(|_| rng.random_range(0..size)).collect();
    let (a, b) = (rng.random_range(0..=size), rng.random_range(0..=size));
    match rng.random_range(0..6) {
        0 => SelectInfoElem::full(),
        1 | 2 => (a.min(b)..a.max(b)).into(),
        3 => picked.into(),
        4 => {
            picked.sort_unstable();
            picked.into()
        }
        _ => {
            let step = rng.random_range(1..9);
            (a.min(b)..a.max(b))
                .step_by(step)
                .collect::<Vec<_>>()
                .into()
        }
    }
}

pub(crate) fn check(
    store: &ZarrStore,
    name: &str,
    array: &ArrayD<i32>,
    selection: &[SelectInfoElem],
) {
    let dataset = store.open_dataset(name).unwrap();
    let found: ArrayD<i32> = dataset.read_array_slice(selection).unwrap();
    let expected: ArrayD<i32> = select(array.view(), selection).unwrap();
    assert!(
        found == expected,
        "{name} {:?} {selection:?}",
        array.shape()
    );
}

pub(crate) fn random_case(
    rng: &mut StdRng,
    layout: &str,
    store: &ZarrStore,
    name: &str,
) -> ArrayD<i32> {
    let (mut shape, mut chunk, mut shard) = (vec![], vec![], vec![]);
    for max in [[4000_usize, 1, 1], [300, 20, 1], [60, 12, 8]][rng.random_range(0..3)] {
        if max > 1 {
            shape.push(rng.random_range(1..=max));
            chunk.push(rng.random_range(1..=max.div_ceil(8)));
            shard.push(chunk[chunk.len() - 1] * rng.random_range(1..=8));
        }
    }
    let array = random_array(rng, &shape);
    create(store, name, layout, &array, &chunk, &shard);
    array
}

#[test]
fn test_random_selections() {
    for (seed, layout) in LAYOUTS.into_iter().enumerate() {
        let mut rng = StdRng::seed_from_u64(seed as u64);
        for i in 0..12 {
            let objects = Arc::new(Objects {
                has_no_suffix: i % 4 == 3,
                ..Default::default()
            });
            let array = random_case(&mut rng, layout, &open(&objects, SMALL), layout);
            for limits in [SMALL, LIMITS] {
                let store = open(&objects, limits);
                for _ in 0..25 {
                    let selection: Vec<_> = array
                        .shape()
                        .iter()
                        .map(|n| random_selection(&mut rng, *n))
                        .collect();
                    check(&store, layout, &array, &selection);
                }
                // In order, for loading ahead
                let step = rng.random_range(1..=array.shape()[0].div_ceil(5));
                for start in (0..array.shape()[0]).step_by(step) {
                    let mut selection = vec![SelectInfoElem::full(); array.ndim()];
                    selection[0] = (start..array.shape()[0].min(start + step)).into();
                    check(&store, layout, &array, &selection);
                }
            }
        }
    }
}

#[test]
fn test_strings() {
    let objects = Arc::new(Objects::default());
    let store = open(&objects, SMALL);
    let array = Array1::from_shape_fn(3000, |i| format!("name {}", i * i));
    let config = anndata::backend::WriteConfig {
        block_size: Some(vec![100].into()),
        ..Default::default()
    };
    let group = store.new_group("group").unwrap();
    group
        .new_array_dataset("names", array.view().into(), config)
        .unwrap();
    let mut rng = StdRng::seed_from_u64(0);
    for _ in 0..50 {
        let selection = [random_selection(&mut rng, 3000)];
        let dataset = open(&objects, SMALL).open_group("group").unwrap();
        let dataset = dataset.open_dataset("names").unwrap();
        let found: Array1<String> = dataset.read_array_slice(&selection).unwrap();
        let expected: Array1<String> = select(array.view(), &selection).unwrap();
        assert_eq!(found, expected);
    }
}

#[test]
fn test_threads() {
    let objects = Arc::new(Objects::default());
    let mut rng = StdRng::seed_from_u64(5);
    let writer = open(&objects, SMALL);
    let arrays = ["shards", "chunks", "v2"].map(|x| (x, random_case(&mut rng, x, &writer, x)));
    objects.is_slow.store(true, Relaxed);
    let store = open(&objects, SMALL);
    std::thread::scope(|scope| {
        for seed in 0..8 {
            let (arrays, store) = (&arrays, &store);
            scope.spawn(move || {
                let mut rng = StdRng::seed_from_u64(seed);
                for _ in 0..40 {
                    let (name, array) = &arrays[rng.random_range(0..3)];
                    let shape = array.shape().iter();
                    let selection: Vec<_> = shape.map(|n| random_selection(&mut rng, *n)).collect();
                    check(store, name, array, &selection);
                }
            });
        }
    });
    wait_for_requests(&store);
}

#[test]
fn test_reads_after_writes() {
    for layout in LAYOUTS {
        let objects = Arc::new(Objects::default());
        objects.is_slow.store(true, Relaxed);
        let store = open(&objects, SMALL);
        let mut rng = StdRng::seed_from_u64(1);
        let mut array = random_array(&mut rng, &[900]);
        create(&store, "x", layout, &array, &[10], &[80]);
        let dataset = store.open_dataset("x").unwrap();
        for _ in 0..15 {
            // Other reads at the same time, and loading ahead
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    for i in 0..20 {
                        let rows = [SelectInfoElem::from(i * 40..i * 40 + 40)];
                        let other = store.open_dataset("x").unwrap();
                        let _ = other.read_array_slice::<i32, _, Ix1>(&rows);
                    }
                });
                let start = rng.random_range(0..800);
                let part = random_array(&mut rng, &[100]);
                let rows = [SelectInfoElem::from(start..start + 100)];
                dataset
                    .write_array_slice(part.view().into(), &rows)
                    .unwrap();
                array
                    .slice_mut(ndarray::s![start..start + 100])
                    .assign(&part);
                let read: ArrayD<i32> = dataset.read_array_slice(&rows).unwrap();
                assert_eq!(read, part, "{layout}");
            });
            check(&store, "x", &array, &[SelectInfoElem::full()]);
        }
        store.delete("x").unwrap();
        assert!(!store.exists("x").unwrap());
        assert!(store.open_dataset("x").is_err());
    }
}

#[test]
fn test_new_names() {
    let objects = Arc::new(Objects::default());
    let store = open(&objects, LIMITS);
    store.new_group("a").unwrap();
    assert!(!store.exists("b").unwrap());
    objects.take();
    // Known from the list of names
    assert!(!store.exists("c").unwrap() && store.open_group("d").is_err());
    assert_eq!(objects.take(), Vec::<String>::new());
    let group = store.new_group("b").unwrap();
    assert!(store.exists("b").unwrap() && !group.exists("x").unwrap());
    objects.take();
    assert!(!group.exists("x").unwrap() && objects.take().is_empty());
    group.new_group("x").unwrap();
    assert!(group.exists("x").unwrap());
    store.delete("b").unwrap();
    assert!(!store.exists("b").unwrap() && store.exists("a").unwrap());
}

#[test]
fn test_write_during_read() {
    let objects = Arc::new(Objects::default());
    let store = open(&objects, LIMITS);
    let key = StoreKey::new("x").unwrap();
    store.set(&key, vec![1].into()).unwrap();
    objects.delay.store(100, Relaxed);
    std::thread::scope(|scope| {
        scope.spawn(|| store.get(&key).unwrap());
        while objects.take().is_empty() {
            std::thread::yield_now();
        }
        store.set(&key, vec![2].into()).unwrap();
    });
    wait_for_requests(&store);
    assert_eq!(store.get(&key).unwrap().unwrap(), vec![2]);
}

#[test]
fn test_parts_of_two_versions() {
    let objects = Arc::new(Objects::default());
    let key = StoreKey::new("x").unwrap();
    let write = |x| {
        let store = open(&objects, LIMITS);
        store.set(&key, vec![x; 20].into()).unwrap();
    };
    let store = open(&objects, LIMITS);
    let read = || {
        let range = ByteRange::FromStart(0, Some(2));
        store.get_partial(&key, range).unwrap().unwrap()
    };
    write(1);
    assert_eq!(read(), vec![1; 2]);
    write(2);
    assert_eq!(store.get(&key).unwrap().unwrap(), vec![2; 20]);
    assert_eq!(read(), vec![2; 2]);
}

#[test]
fn test_store_without_list() {
    let objects = Arc::new(Objects {
        has_no_list: true,
        ..Default::default()
    });
    let store = open(&objects, LIMITS);
    store.new_group("a").unwrap();
    for name in ["b", "c", "d"] {
        assert!(!store.exists(name).unwrap());
    }
    assert!(store.exists("a").unwrap());
    let log = objects.take();
    assert_eq!(log.iter().filter(|x| x.starts_with("list")).count(), 1);
}

#[test]
fn test_changed_by_others() {
    let objects = Arc::new(Objects::default());
    let mut rng = StdRng::seed_from_u64(1);
    // No zeros: each chunk needs a request
    let [old, new] = [0, 1].map(|_| random_array(&mut rng, &[4000]).mapv(|x| x | 1));
    create(&open(&objects, SMALL), "x", "shards", &old, &[50], &[4000]);
    let store = open(&objects, SMALL);
    let dataset = store.open_dataset("x").unwrap();
    let read =
        |a: usize| dataset.read_array_slice::<i32, _, Ix1>(&[SelectInfoElem::from(a..a + 9)]);
    read(0).unwrap();
    write(&open(&objects, SMALL), "x", &new);
    // The index in memory is for the old file
    let error = read(2000).unwrap_err();
    assert!(
        format!("{error:?}").contains("changed by another program"),
        "{error:?}"
    );
    check(&store, "x", &new, &[SelectInfoElem::from(2000..2009)]);

    let limits = Limits {
        keep: Duration::ZERO,
        ..SMALL
    };
    let store = open(&objects, limits);
    check(&store, "x", &new, &[SelectInfoElem::from(5..3000)]);
    write(&open(&objects, SMALL), "x", &old);
    check(&store, "x", &old, &[SelectInfoElem::from(5..3000)]);
}

#[test]
fn test_errors() {
    for layout in LAYOUTS {
        let objects = Arc::new(Objects::default());
        let mut rng = StdRng::seed_from_u64(3);
        let array = random_array(&mut rng, &[3000]);
        create(&open(&objects, SMALL), "x", layout, &array, &[30], &[600]);
        let store = open(&objects, SMALL);
        let mut n_errors = 0;
        for i in 0..60 {
            objects.fail.store(if i % 3 == 2 { 0 } else { 5 }, Relaxed);
            let selection = [random_selection(&mut rng, 3000)];
            let expected: ArrayD<i32> = select(array.view(), &selection).unwrap();
            let dataset = store.open_dataset("x").map_err(anyhow::Error::from);
            match dataset.and_then(|x| x.read_array_slice::<i32, _, IxDyn>(&selection)) {
                Ok(x) => assert_eq!(x, expected, "{layout}"),
                Err(e) => {
                    n_errors += 1;
                    assert!(i % 3 != 2, "{layout} {e:?}");
                }
            }
        }
        assert!(n_errors > 0, "{layout}");
    }
}

/// A CSR group with 500 rows of 1 to 59 values, every other row has 1. Returns `indptr` and `data`.
fn sparse_group(store: &ZarrStore, layout: &str) -> (ArrayD<i32>, ArrayD<i32>) {
    let mut rng = StdRng::seed_from_u64(6);
    let mut group = store.new_group("x").unwrap();
    group
        .new_json_attr("encoding-type", &"csr_matrix".into())
        .unwrap();
    group.new_json_attr("shape", &vec![500, 9].into()).unwrap();
    let mut indptr = vec![0];
    for i in 0..500 {
        let n = if i % 2 == 0 {
            rng.random_range(1..60)
        } else {
            1
        };
        indptr.push(indptr[i] + n);
    }
    let n = usize::try_from(indptr[500]).unwrap();
    let data = random_array(&mut rng, &[n]).mapv(|x| x | 1);
    let indptr = ArrayD::from_shape_vec(vec![501], indptr).unwrap();
    create(store, "x/indptr", layout, &indptr, &[20], &[100]);
    for name in ["data", "indices"] {
        create(store, &format!("x/{name}"), layout, &data, &[25], &[300]);
    }
    (indptr, data)
}

/// Read the rows like `CsMatI::read_select`. It reads neighbours together, so there are none here.
fn read_rows(store: &ZarrStore, rows: &[usize], indptr: &ArrayD<i32>, data: &ArrayD<i32>) {
    let group = store.open_group("x").unwrap();
    for name in ["data", "indices"] {
        let dataset = group.open_dataset(name).unwrap();
        for i in rows {
            let [start, end] = [indptr[[*i]], indptr[[i + 1]]].map(|x| usize::try_from(x).unwrap());
            let found: ArrayD<i32> = dataset
                .read_array_slice(&[SelectInfoElem::from(start..end)])
                .unwrap();
            assert_eq!(found.as_slice(), data.as_slice().unwrap().get(start..end));
        }
    }
}

fn wait_for_requests(store: &ZarrStore) {
    let remote = store.remote.as_ref().unwrap();
    while !remote.shared.lock().loading.is_empty() {
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn test_picked_rows() {
    for layout in LAYOUTS {
        let objects = Arc::new(Objects::default());
        let (indptr, data) = sparse_group(&open(&objects, SMALL), layout);
        let mut rng = StdRng::seed_from_u64(7);
        let half: Vec<usize> = (0..500).step_by(2).collect();
        for limits in [SMALL, LIMITS] {
            let store = open(&objects, limits);
            for n in [1, 3, 30, 300] {
                let rows: Vec<usize> = (0..n).map(|_| rng.random_range(0..500)).collect();
                let group = store.open_group("x").unwrap();
                group
                    .prepare_select(&[SelectInfoElem::from(rows.clone())])
                    .unwrap();
                read_rows(&store, &rows, &indptr, &data);
            }
        }

        // The even rows are in every chunk. Most is loaded later, but still in whole shards.
        let limits = Limits {
            unread_bytes: 1 << 20,
            ..SMALL
        };
        let store = open(&objects, limits);
        let group = store.open_group("x").unwrap();
        objects.take();
        group
            .prepare_select(&[SelectInfoElem::from(half.clone())])
            .unwrap();
        read_rows(&store, &half, &indptr, &data);
        let is_chunk =
            |x: &&String| x.contains("x/data/") && !x.contains("/.z") && !x.contains("zarr.json");
        let n = objects.take().iter().filter(is_chunk).count();
        let n_objects = match layout {
            "chunks" | "chunks_raw" | "v2" | "v2_raw" | "v2_blosc" => data.len().div_ceil(25),
            _ => data.len().div_ceil(300),
        };
        assert!(
            n <= n_objects + 2,
            "{layout}: {n} requests for {n_objects} objects"
        );
    }
}

#[test]
fn test_loaded_parts_are_kept_until_read() {
    let objects = Arc::new(Objects::default());
    let (indptr, data) = sparse_group(&open(&objects, SMALL), "index_first");
    let limits = Limits {
        read_bytes: 10_000,
        unread_bytes: 1 << 20,
        small_bytes: 0,
        piece_bytes: 1 << 20,
        shard_bytes: 0,
        ..SMALL
    };
    let store = open(&objects, limits);
    let group = store.open_group("x").unwrap();
    let mut rng = StdRng::seed_from_u64(8);
    for _ in 0..20 {
        let mut rows: Vec<usize> = (0..60).map(|_| 2 * rng.random_range(0..250)).collect();
        rows.sort_unstable();
        rows.dedup();
        group
            .prepare_select(&[SelectInfoElem::from(rows.clone())])
            .unwrap();
        wait_for_requests(&store);
        objects.take();
        read_rows(&store, &rows, &indptr, &data);
        let log = objects.take();
        // The index at the start is not loaded before
        let is_other = |x: &&String| !x.contains("Bounded(0..") && x.contains("/c/");
        let log: Vec<_> = log.iter().filter(is_other).collect();
        assert!(log.is_empty(), "{log:#?}");
    }
}

/// 20,000 rows with 100 values each: about 10 MB.
fn sparse_file(objects: &Objects, is_csr: bool) -> ArrayData {
    let mut rng = StdRng::seed_from_u64(2);
    let (n, n_columns) = (20_000, 500);
    let mut indices = Vec::new();
    let mut indptr = vec![0_u64];
    for _ in 0..n {
        let mut columns: Vec<i32> = (0..100).map(|_| rng.random_range(0..n_columns)).collect();
        columns.sort_unstable();
        columns.dedup();
        indices.extend(columns);
        indptr.push(indices.len() as u64);
    }
    let data: Vec<f32> = indices.iter().map(|_| rng.random()).collect();
    let n_columns = usize::try_from(n_columns).unwrap();
    let x: ArrayData = if is_csr {
        sprs::CsMatI::new((n, n_columns), indptr, indices, data).into()
    } else {
        sprs::CsMatI::new_csc((n_columns, n), indptr, indices, data).into()
    };
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("x.zarr");
    let adata = AnnData::<Zarr>::new(&path).unwrap();
    adata.set_x(x.clone()).unwrap();
    adata.close().unwrap();
    upload(&path, objects);
    x
}

#[test]
fn test_sparse() {
    for is_csr in [true, false] {
        let objects = Arc::new(Objects::default());
        let x = sparse_file(&objects, is_csr);
        let mut rng = StdRng::seed_from_u64(4);
        for limits in [LIMITS, SMALL] {
            let n = if limits.requests == SMALL.requests {
                100
            } else {
                20_000
            };
            let adata = AnnData::<Zarr>::open(open(&objects, limits)).unwrap();
            objects.take();
            let elem = adata.x().unwrap();
            let rows: [Vec<usize>; 4] = [
                (0..n).filter(|_| rng.random()).collect(),
                (0..n / 80).map(|_| rng.random_range(0..n)).collect(),
                (0..n).step_by(3).collect(),
                vec![5],
            ];
            for rows in rows {
                let mut selection = [SelectInfoElem::from(rows), (100..400).into()];
                if !is_csr {
                    selection.reverse();
                }
                let found: ArrayData = elem.slice(&selection).unwrap().unwrap();
                let is_same = found == anndata::Selectable::try_select(&x, &selection).unwrap();
                assert!(is_same);
                let n = objects.take().len();
                assert!(limits.requests == SMALL.requests || n < 40, "{n} requests");
            }
        }
    }
}

#[test]
fn test_number_of_requests() {
    let objects = Arc::new(Objects::default());
    let x = sparse_file(&objects, true);
    let open = || AnnData::<Zarr>::open(open(&objects, LIMITS)).unwrap();
    let n_requests = || {
        let log = objects.take();
        assert!(!log.iter().any(|x| x.starts_with("head")), "{log:#?}");
        assert!(
            !log.iter()
                .any(|x| log.iter().filter(|y| x == *y).count() > 1),
            "{log:#?}"
        );
        log.len()
    };

    objects.take();
    let found: ArrayData = open().x().unwrap().read().unwrap().unwrap();
    let is_same = found == x;
    assert!(is_same);
    let n = n_requests();
    assert!(n < 25, "whole: {n}");

    let adata = open();
    let mut blocks = adata
        .x()
        .unwrap()
        .chunks::<ArrayData>(500)
        .unwrap()
        .unwrap();
    assert_eq!(blocks.by_ref().count(), 40);
    let n = n_requests();
    assert!(n < 30, "blocks: {n}");
}

#[test]
fn test_memory() {
    let objects = Arc::new(Objects::default());
    let mut rng = StdRng::seed_from_u64(1);
    let array = random_array(&mut rng, &[40_000, 5]);
    create(
        &open(&objects, SMALL),
        "x",
        "shards",
        &array,
        &[10, 5],
        &[2000, 5],
    );
    let store = open(&objects, SMALL);
    let bytes = |limit: usize| {
        let state = store.remote.as_ref().unwrap().shared.lock();
        let segments = state.objects.values().flat_map(|x| &x.segments);
        let bytes: usize = segments.map(|x| x.loaded.bytes.len()).sum();
        assert_eq!(bytes, state.bytes);
        assert!(bytes < limit, "{bytes}");
    };
    // A request can be added before the next check
    let slack = usize::try_from(SMALL.request_bytes).unwrap();
    for i in 0..200 {
        check(
            &store,
            "x",
            &array,
            &[(i * 200..i * 200 + 200).into(), SelectInfoElem::full()],
        );
        bytes(SMALL.unread_bytes + SMALL.read_bytes + 2 * slack);
    }
    let rows: Vec<usize> = (0..2000).map(|_| rng.random_range(0..40_000)).collect();
    check(&store, "x", &array, &[rows.into(), SelectInfoElem::full()]);
    bytes(SMALL.unread_bytes + SMALL.read_bytes + 2 * slack);
}

/// Forks need new connections and threads.
#[cfg(target_os = "linux")]
#[test]
fn test_forked_process() {
    let objects = Arc::new(Objects::default());
    let array = random_array(&mut StdRng::seed_from_u64(0), &[1000]);
    let store = open(&objects, LIMITS);
    create(&store, "x", "shards", &array, &[10], &[100]);
    check(&store, "x", &array, &[SelectInfoElem::full()]);
    let dataset = store.open_dataset("x").unwrap();

    let works_in_fork = || {
        // SAFETY: the child exits below.
        let child = unsafe { libc::fork() };
        assert!(child >= 0, "failed to fork");
        if child == 0 {
            // SAFETY: ends the process, after 5 s at the latest.
            unsafe { libc::alarm(5) };
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let errors = [
                    dataset.read_array::<i32, IxDyn>().unwrap_err(),
                    store.new_group("new").err().unwrap(),
                    store.delete("x").unwrap_err(),
                ];
                for error in errors {
                    assert!(format!("{error:#}").contains("before a fork"), "{error:#}");
                }
                let store = open(&objects, LIMITS);
                check(&store, "x", &array, &[SelectInfoElem::full()]);
            }));
            // SAFETY: ends the process.
            unsafe { libc::_exit(i32::from(result.is_err())) }
        }
        let mut status = 0;
        // SAFETY: `child` was started above.
        unsafe { libc::waitpid(child, &raw mut status, 0) };
        status == 0
    };
    // Retry: other tests may hold a lock during the fork.
    assert!((0..5).any(|_| works_in_fork()));
    check(&store, "x", &array, &[SelectInfoElem::full()]);
}
