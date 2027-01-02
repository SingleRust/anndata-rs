//! `s3://` paths, with a small S3 server in this process or a real bucket:
//! ```text
//! AWS_ENDPOINT_URL=... AWS_REGION=... AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=... \
//!   ANNDATA_TEST_S3_URL=s3://bucket cargo test -p anndata-test-utils --test s3 -- --nocapture
//! ```
//! Uses a new folder in the bucket and deletes only that.
#![allow(
    clippy::unwrap_used,
    clippy::cast_precision_loss,
    clippy::format_push_string,
    clippy::needless_pass_by_value,
    clippy::single_match_else,
    reason = "test support code"
)]

use anndata::data::{ArrayData, SelectInfoElem};
use anndata::{AnnData, AnnDataOp, AnnDataSet, ArrayElemOp, AxisArraysOp, Backend};
use anndata_zarr::{Zarr, ZarrStore};
use anyhow::Result;
use itertools::Itertools as _;
use ndarray::{Array2, Axis, s};
use polars::{df, prelude::DataFrame};
use sprs::{CsMatI, TriMatI};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicI64, Ordering::SeqCst};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use zarrs_storage::{
    ListableStorageTraits, ReadableStorageTraits, StoreKey, StorePrefix, WritableStorageTraits,
};

/// How many more copies work.
static COPIES: AtomicI64 = AtomicI64::new(i64::MAX);

type Objects = Arc<Mutex<BTreeMap<String, Vec<u8>>>>;

fn decode(text: &str) -> String {
    let mut parts = text.split('%');
    let first = parts.next().unwrap().to_string();
    parts.fold(first, |out, x| {
        let c = char::from(u8::from_str_radix(&x[..2], 16).unwrap());
        format!("{out}{c}{}", &x[2..])
    })
}

fn list(objects: &BTreeMap<String, Vec<u8>>, query: &str) -> String {
    let param = |name: &str| {
        let mut pairs = query.split('&').filter_map(|x| x.split_once('='));
        pairs.find(|x| x.0 == name).map(|x| decode(x.1))
    };
    let prefix = param("prefix").unwrap_or_default();
    let mut dirs = BTreeSet::new();
    let mut xml = String::from("<ListBucketResult><IsTruncated>false</IsTruncated>");
    for (key, value) in objects.iter().filter(|x| x.0.starts_with(&prefix)) {
        let end = key[prefix.len()..].find('/').map(|x| prefix.len() + x + 1);
        match end.filter(|_| param("delimiter").is_some()) {
            Some(end) => drop(dirs.insert(&key[..end])),
            None => {
                let entry = format!(
                    "<Contents><Key>{key}</Key><Size>{}</Size><ETag>\"0\"</ETag>\
                    <LastModified>2020-01-01T00:00:00.000Z</LastModified></Contents>",
                    value.len()
                );
                xml.push_str(&entry);
            }
        }
    }
    for dir in dirs {
        xml.push_str(&format!(
            "<CommonPrefixes><Prefix>{dir}</Prefix></CommonPrefixes>"
        ));
    }
    xml + "</ListBucketResult>"
}

fn serve(stream: TcpStream, objects: Objects) -> Option<()> {
    let mut input = BufReader::new(stream.try_clone().ok()?);
    let mut output = stream;
    loop {
        let mut line = String::new();
        input.read_line(&mut line).ok().filter(|x| *x > 0)?;
        let mut words = line.split(' ');
        let (method, target) = (words.next()?.to_string(), words.next()?.to_string());
        let mut headers = BTreeMap::new();
        loop {
            let mut line = String::new();
            input.read_line(&mut line).ok()?;
            let Some((name, value)) = line.trim().split_once(": ") else {
                break;
            };
            headers.insert(name.to_lowercase(), value.to_string());
        }
        let size = headers.get("content-length").map_or("0", |x| x);
        let mut body = vec![0; size.parse().ok()?];
        input.read_exact(&mut body).ok()?;

        let (path, query) = target.split_once('?').unwrap_or((&target, ""));
        let key = decode(path.strip_prefix("/data")?.trim_start_matches('/'));
        let mut objects = objects.lock().unwrap();
        let signed = headers
            .get("authorization")
            .is_some_and(|x| x.contains("Credential=test-key/") && x.contains("/eu-test-1/s3/"));
        let mut extra = String::new();
        let (status, content) = match method.as_str() {
            _ if !signed => (403, vec![]),
            "GET" if key.is_empty() => (200, list(&objects, query).into_bytes()),
            "POST" if key.is_empty() => {
                let body = String::from_utf8(body).unwrap();
                let mut xml = String::from("<DeleteResult>");
                for x in body.split("<Key>").skip(1) {
                    let key = x.split("</Key>").next()?;
                    objects.remove(key);
                    xml.push_str(&format!("<Deleted><Key>{key}</Key></Deleted>"));
                }
                (200, (xml + "</DeleteResult>").into_bytes())
            }
            "PUT" => {
                let source = headers.get("x-amz-copy-source").map(|x| decode(x));
                if source.is_some() && COPIES.fetch_sub(1, SeqCst) <= 0 {
                    (403, vec![])
                } else {
                    let body = match source {
                        Some(x) => objects.get(x.trim_start_matches('/').strip_prefix("data/")?)?,
                        None => &body,
                    };
                    let body = body.clone();
                    objects.insert(key, body);
                    let xml = "<CopyObjectResult><ETag>0</ETag></CopyObjectResult>";
                    (200, xml.into())
                }
            }
            "DELETE" => {
                objects.remove(&key);
                (204, vec![])
            }
            _ => match (objects.get(&key), headers.get("range")) {
                (None, _) => (404, vec![]),
                (Some(x), None) => (200, x.clone()),
                (Some(x), Some(range)) => {
                    let (a, b) = range.strip_prefix("bytes=")?.split_once('-')?;
                    let last = x.len() - 1;
                    let (a, b): (usize, usize) = if a.is_empty() {
                        (x.len().saturating_sub(b.parse().ok()?), last)
                    } else {
                        (a.parse().ok()?, last.min(b.parse().ok()?))
                    };
                    extra = format!("Content-Range: bytes {a}-{b}/{}\r\n", x.len());
                    (206, x[a..=b].to_vec())
                }
            },
        };
        drop(objects);
        let head = format!(
            "HTTP/1.1 {status} -\r\nContent-Length: {}\r\nETag: \"0\"\r\n\
            Last-Modified: Wed, 01 Jan 2020 00:00:00 GMT\r\n{extra}\r\n",
            content.len()
        );
        let mut answer = head.into_bytes();
        if method != "HEAD" {
            answer.extend(content);
        }
        output.write_all(&answer).ok()?;
    }
}

fn start_server() -> Result<()> {
    let objects = Objects::default();
    let listener = TcpListener::bind("127.0.0.1:0")?;
    // Only one test here, so nothing else uses the environment.
    for (name, value) in [
        (
            "AWS_ENDPOINT_URL",
            format!("http://{}", listener.local_addr()?),
        ),
        ("AWS_ALLOW_HTTP", "true".to_string()),
        ("AWS_ACCESS_KEY_ID", "test-key".to_string()),
        ("AWS_SECRET_ACCESS_KEY", "test-secret".to_string()),
        ("AWS_REGION", "eu-test-1".to_string()),
    ] {
        // SAFETY: no other thread reads it yet.
        unsafe { std::env::set_var(name, value) };
    }
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let objects = objects.clone();
            std::thread::spawn(move || serve(stream.unwrap(), objects));
        }
    });
    Ok(())
}

/// A new folder, deleted on drop.
struct Folder {
    url: String,
    files: ZarrStore,
}

impl Folder {
    fn new() -> Result<Self> {
        let bucket = match std::env::var("ANNDATA_TEST_S3_URL") {
            Ok(url) => url,
            Err(_) => {
                start_server()?;
                "s3://data".to_string()
            }
        };
        let time = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let url = format!("{}/anndata-rs-test-{time}", bucket.trim_end_matches('/'));
        println!("testing in {url}");
        let files = Zarr::open_rw(&url)?;
        for store in [Zarr::open(&url)?, Zarr::open_rw(&url)?] {
            let error = AnnData::<Zarr>::open(store).unwrap_err();
            assert!(error.to_string().contains("no zarr store"), "{error}");
        }
        Ok(Self { url, files })
    }

    fn count(&self, prefix: &str) -> Result<usize> {
        Ok(self.files.list_prefix(&StorePrefix::new(prefix)?)?.len())
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        match self.files.erase_prefix(&StorePrefix::root()) {
            Ok(()) => println!("deleted {}", self.url),
            Err(e) => println!("failed to delete {}: {e}", self.url),
        }
    }
}

fn write(path: &str, x: &Array2<f32>) -> Result<AnnData<Zarr>> {
    let adata = AnnData::<Zarr>::new(path)?;
    adata.set_x(ArrayData::from(x.clone()))?;
    adata.set_obs_names((0..x.nrows()).map(|i| format!("cell{i}")).collect())?;
    adata.set_var_names((0..x.ncols()).map(|i| format!("gene{i}")).collect())?;
    Ok(adata)
}

fn to_sparse(x: &Array2<f32>) -> CsMatI<f32, i64, u64> {
    let mut out = TriMatI::new(x.dim());
    for ((i, j), v) in x.indexed_iter().filter(|x| *x.1 != 0.0) {
        out.add_triplet(i, j, *v);
    }
    out.to_csr()
}

/// The server fails after some copies.
fn check_failed_copies(adata: &AnnData<Zarr>, url: &str) -> Result<()> {
    let open = || AnnData::<Zarr>::open(Zarr::open(url)?);
    let new = Array2::from_shape_fn((3, 5), |(i, j)| (i + j) as f32);
    let read = |name: &str| open()?.obsm()?.get_item::<Array2<f32>>(name);
    let old = read("new")?;
    COPIES.store(0, SeqCst);
    let error = adata.obsm()?.add("new", new.clone()).err().unwrap();
    let error = format!("{error:#}");
    assert!(error.contains("obsm/new is unchanged"), "{error}");
    assert!(old.is_some());
    assert_eq!(read("new")?, old);
    // Not a mix of old and new data
    COPIES.store(1, SeqCst);
    let error = adata.obsm()?.add("new", new.clone()).err().unwrap();
    let error = format!("{error:#}");
    assert!(error.contains("obsm/new is incomplete"), "{error}");
    let error = read("new").err().unwrap();
    let error = format!("{error:#}");
    assert!(error.contains("was interrupted"), "{error}");
    COPIES.store(i64::MAX, SeqCst);
    // The next change finishes it
    adata.obsm()?.add("other", new.clone())?;
    assert_eq!(read("new")?, Some(new));
    adata.obsm()?.remove("other")?;
    Ok(())
}

#[test]
fn test_s3() -> Result<()> {
    let folder = Folder::new()?;
    let path = |name: &str| format!("{}/{name}", folder.url);
    for key in [
        "a.zarr/.zgroup",
        "a.zarr/notes.txt",
        "a.zarr/other/x",
        "a.zarrx/zarr.json",
    ] {
        folder.files.set(&StoreKey::new(key)?, vec![1].into())?;
    }
    let x = Array2::from_shape_fn((300, 7), |(i, j)| (i * 7 + j) as f32);

    let adata = write(&path("a.zarr"), &x)?;
    adata.obsm()?.add("pca", x.clone())?;
    adata.close()?;
    let adata = AnnData::<Zarr>::open(Zarr::open(path("a.zarr"))?)?;
    assert_eq!(adata.x()?.read::<Array2<f32>>()?.unwrap(), x);
    assert_eq!(adata.obs_names()?.into_vec()[299], "cell299");
    let rows = [(100..200).into(), SelectInfoElem::full()];
    let part: Array2<f32> = adata.x()?.slice(rows)?.unwrap();
    assert_eq!(part, x.slice(s![100..200, ..]));

    let adata = AnnData::<Zarr>::open(Zarr::open_rw(path("a.zarr"))?)?;
    adata.obsm()?.remove("pca")?;
    adata.obsm()?.add("new", x.clone())?;
    assert_eq!(folder.count("a.zarr/obsm/pca/")?, 0);
    let adata = AnnData::<Zarr>::open(Zarr::open(path("a.zarr"))?)?;
    assert_eq!(adata.obsm()?.get_item::<Array2<f32>>("new")?.unwrap(), x);

    // Replace: sparse has other objects than dense
    let adata = AnnData::<Zarr>::open(Zarr::open_rw(path("a.zarr"))?)?;
    let names = |start: &str| (0..300).map(|i| format!("{start}{i}")).collect();
    let numbers = (0..300).collect_vec();
    let table = df!("a" => &numbers, "b" => numbers.iter().map(|i| i % 7).collect_vec())?;
    let sparse = to_sparse(&x);
    adata.set_x(sparse.clone())?;
    adata.set_obs(table.clone())?;
    adata.set_obs_names(names("new"))?;
    adata.obsm()?.add("table", table.clone())?;
    adata.set_obs(table.select(["b"])?)?;
    adata.set_obs_names(names("newer"))?;
    // The chunks are of different types
    let chunks = [ArrayData::from(x.clone()), sparse.into()];
    let obsm = adata.obsm()?;
    assert!(obsm.add_iter("new", chunks.clone().into_iter()).is_err());
    assert!(obsm.add_iter("other", chunks.into_iter()).is_err());
    let check = |adata: &AnnData<Zarr>, rows: &[usize]| -> Result<()> {
        let picked = x.select(Axis(0), rows);
        assert_eq!(
            adata.x()?.read::<CsMatI<f32, i64, u64>>()?.unwrap(),
            to_sparse(&picked)
        );
        let expected = rows.iter().map(|i| i32::try_from(i % 7).unwrap());
        assert_eq!(adata.read_obs()?, df!("b" => expected.collect_vec())?);
        let name = format!("newer{}", rows[1]);
        assert_eq!(adata.obs_names()?.into_vec()[1], name);
        let obsm = adata.obsm()?;
        assert_eq!(obsm.get_item::<Array2<f32>>("new")?.unwrap(), picked);
        let frame = obsm.get_item::<DataFrame>("table")?.unwrap();
        assert_eq!((frame.height(), frame.width()), (rows.len(), 2));
        assert_eq!(obsm.keys()?.len(), 2);
        Ok(())
    };
    let open = || AnnData::<Zarr>::open(Zarr::open(path("a.zarr"))?);
    check(&adata, &(0..300).collect_vec())?;
    check(&open()?, &(0..300).collect_vec())?;
    let rows = vec![5, 100, 299];
    adata.subset([rows.clone().into(), SelectInfoElem::full()])?;
    check(&adata, &rows)?;
    check(&open()?, &rows)?;
    for key in ["a.zarr/X/zarr.json", "a.zarr/X/indices/zarr.json"] {
        assert!(folder.files.get(&StoreKey::new(key)?)?.is_some(), "{key}");
    }
    assert_eq!(folder.count("a.zarr/X/c/")?, 0);
    let all = folder.files.list_prefix(&StorePrefix::new("a.zarr/")?)?;
    assert!(!all.iter().any(|x| x.as_str().contains("partial")));

    if std::env::var("ANNDATA_TEST_S3_URL").is_err() {
        check_failed_copies(&adata, &path("a.zarr"))?;
    }

    // Overwrite, other objects stay
    write(&path("a.zarr"), &x)?;
    assert_eq!(folder.count("a.zarr/obsm/new/")?, 0);
    let exists = |key| anyhow::Ok(folder.files.get(&StoreKey::new(key)?)?.is_some());
    assert!(!exists("a.zarr/.zgroup")?);
    for key in ["a.zarr/notes.txt", "a.zarr/other/x", "a.zarrx/zarr.json"] {
        assert!(exists(key)?, "{key}");
    }

    for absolute in [true, false] {
        let parts = ["a.zarr", "b.zarr"].map(|p| (p, write(&path(p), &x).unwrap()));
        AnnDataSet::new(parts, path("set.zarr"), "sample", absolute)?.close()?;
        let data = AnnDataSet::<Zarr>::open::<&str>(Zarr::open(path("set.zarr"))?, None)?;
        let all: Array2<f32> = data.x()?.read()?.unwrap();
        assert_eq!((all.nrows(), all.slice(s![300.., ..])), (600, x.view()));
    }
    Ok(())
}
