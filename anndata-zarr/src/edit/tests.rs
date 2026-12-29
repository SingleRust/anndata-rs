use super::*;
use crate::Zarr;
use anndata::data::{ArrayData, SelectInfoElem};
use anndata::{AnnData, AnnDataOp, ArrayElemOp, AxisArraysOp};
use ndarray::{Array, Array1, Array2, Dimension, array};
use std::path::Path;
use tempfile::{TempDir, tempdir};
use zarrs_storage::storage_adapter::performance_metrics::PerformanceMetricsStorageAdapter;

const GROUP_V2: &str = r#"{"zarr_format": 2}"#;
const GROUP_V3: &str = r#"{"zarr_format": 3, "node_type": "group", "attributes": {"a": "b"},
    "consolidated_metadata": {"kind": "inline", "must_understand": false, "metadata": {}}}"#;
const ARRAY_V2: &str = r#"{"zarr_format": 2, "shape": [2], "chunks": [2], "dtype": "<i4",
    "compressor": null, "fill_value": 0, "order": "C", "filters": null}"#;
const ARRAY_V3: &str = r#"{"zarr_format": 3, "node_type": "array", "shape": [2],
    "data_type": "int32", "fill_value": 0, "attributes": {},
    "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}},
    "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
    "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]}"#;

/// Like from Python: groups `/`, `g` and `g/h`, arrays `x`, `g/x` and `g/h/x`.
/// Each group has consolidated metadata.
fn python_store(version: Version) -> TempDir {
    let folder = tempdir().unwrap();
    let write = |name: String, data: &[u8]| {
        let path = folder.path().join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, data).unwrap();
    };
    let values = [1, 0, 0, 0, 2, 0, 0, 0];
    for group in ["", "g/", "g/h/"] {
        if version == Version::V2 {
            write(format!("{group}.zgroup"), GROUP_V2.as_bytes());
            write(format!("{group}.zattrs"), br#"{"a": "b"}"#);
            write(format!("{group}.zmetadata"), br#"{"metadata": {}}"#);
            write(format!("{group}x/.zarray"), ARRAY_V2.as_bytes());
            write(format!("{group}x/0"), &values);
        } else {
            write(format!("{group}zarr.json"), GROUP_V3.as_bytes());
            write(format!("{group}x/zarr.json"), ARRAY_V3.as_bytes());
            write(format!("{group}x/c/0"), &values);
        }
    }
    folder
}

/// All files, with their content.
fn files(root: &Path) -> Vec<(String, Vec<u8>)> {
    let (mut files, mut folders) = (Vec::new(), vec![root.to_path_buf()]);
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(folder).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                folders.push(path);
            } else {
                let name = path.strip_prefix(root).unwrap().to_str().unwrap();
                let name = name.replace(std::path::MAIN_SEPARATOR, "/");
                files.push((name, std::fs::read(&path).unwrap()));
            }
        }
    }
    files.sort();
    files
}

/// Groups with consolidated metadata.
fn consolidated(root: &Path) -> Vec<String> {
    let has = |(name, data): (String, Vec<u8>)| {
        let is_v2 = name.ends_with(".zmetadata");
        let is_v3 = name.ends_with("zarr.json")
            && String::from_utf8(data)
                .unwrap()
                .contains("consolidated_metadata");
        (is_v2 || is_v3).then(|| parent(&name).to_owned())
    };
    files(root).into_iter().filter_map(has).collect()
}

fn has_only(root: &Path, version: Version) {
    for (name, _) in files(root) {
        let name = name.rsplit('/').next().unwrap();
        let is_other = match version {
            Version::V2 => name == "zarr.json",
            Version::V3 => name.starts_with(".z"),
        };
        assert!(!is_other, "{name} in a store with {version:?}");
    }
}

#[test]
fn test_each_change_removes_consolidated_metadata() {
    type Change = fn(&ZarrStore) -> Result<()>;
    // Groups that still have it after the change
    let changes: [(Change, &[&str]); 11] = [
        (|x| x.new_group("new").map(drop), &["g", "g/h"]),
        (|x| x.new_scalar_dataset("new", &1).map(drop), &["g", "g/h"]),
        (|x| x.delete("x"), &["g", "g/h"]),
        (|x| x.delete("g"), &[]),
        (|x| x.delete("g/h/x"), &[]),
        (|x| x.open_dataset("x")?.new_attr("a", 1), &["g", "g/h"]),
        (|x| x.open_group("g")?.new_group("new").map(drop), &["g/h"]),
        (|x| x.open_group("g")?.delete("x"), &["g/h"]),
        (|x| x.open_group("g")?.new_attr("a", 1), &["g/h"]),
        (
            |x| x.open_group("g/h")?.new_scalar_dataset("new", &1).map(drop),
            &[],
        ),
        (
            |x| {
                let mut x = x.open_group("g")?.open_dataset("x")?;
                x.reshape(&[9].as_slice().into())
            },
            &["g/h"],
        ),
    ];
    for version in [Version::V2, Version::V3] {
        for (i, (change, rest)) in changes.iter().enumerate() {
            let folder = python_store(version);
            assert_eq!(consolidated(folder.path()).len(), 3);
            change(&Zarr::open_rw(folder.path()).unwrap()).unwrap();
            let mut found = consolidated(folder.path());
            found.sort();
            assert_eq!(found, *rest, "change {i}, {version:?}");
            has_only(folder.path(), version);
        }
    }
}

#[test]
fn test_reading_changes_nothing() -> Result<()> {
    for version in [Version::V2, Version::V3] {
        let folder = python_store(version);
        let before = files(folder.path());
        let store = Zarr::open_rw(folder.path())?;
        let group = store.open_group("g")?;
        assert_eq!(group.list()?.len(), 2);
        assert!(store.exists("x")? && !group.exists("y")?);
        let values = group.open_dataset("x")?.read_array::<i32, _>()?;
        assert_eq!(values, array![1, 2]);
        assert_eq!(group.get_attr::<String>("a")?, "b");
        // Values are not in the metadata
        let new = array![1, 2_i32];
        store.open_dataset("x")?.write_array(new.into())?;
        let is_same = files(folder.path()) == before;
        assert!(is_same);
    }
    Ok(())
}

#[test]
fn test_groups_opened_before_a_change() -> Result<()> {
    for version in [Version::V2, Version::V3] {
        let folder = python_store(version);
        let store = Zarr::open_rw(folder.path())?;
        let mut group = store.open_group("g")?;
        store.open_group("g")?.new_attr("c", 1)?;
        group.new_attr("d", 2)?;
        assert_eq!(consolidated(folder.path()), ["g/h"]);
        assert_eq!(group.get_attr::<String>("a")?, "b");
    }
    Ok(())
}

#[test]
fn test_new_arrays() -> Result<()> {
    macro_rules! check {
        ($folder:expr, $($type:ident: $array:expr),*) => { $(
            let array: Array<$type, _> = $array;
            let group = Zarr::open_rw($folder)?.open_group("g")?;
            let name = stringify!($type);
            let config = get_default_write_config();
            let mut new = group.new_array_dataset(name, array.view().into(), config)?;
            new.new_attr("encoding-type", "array")?;
            let read = Zarr::open($folder)?.open_group("g")?.open_dataset(name)?;
            assert_eq!(read.read_array::<$type, _>()?, array);
            assert_eq!(read.get_attr::<String>("encoding-type")?, "array");
        )* };
    }
    for version in [Version::V2, Version::V3] {
        let folder = python_store(version);
        let path = folder.path();
        check!(
            path,
            u8: array![[1, 2], [3, 4]], u16: array![1], u32: array![1], u64: array![u64::MAX],
            i8: array![-1], i16: array![-1], i32: array![-1, 2, 3], i64: array![i64::MIN],
            f32: array![0.5, 0.], f64: array![-0.5], bool: array![true, false],
            String: array!["a".to_owned(), String::new(), "naïve ☃".to_owned()]
        );
        let store = Zarr::open_rw(path)?;
        store.new_scalar_dataset("text", &"é".to_owned())?;
        let text = Zarr::open(path)?.open_dataset("text")?;
        assert_eq!(text.read_scalar::<String>()?, "é");
        let empty = Array2::<f32>::zeros((0, 3));
        store.new_array_dataset("empty", empty.view().into(), get_default_write_config())?;
        assert_eq!(store.open_dataset("empty")?.read_array::<f32, _>()?, empty);
        has_only(path, version);
    }
    Ok(())
}

/// Old chunks are not part of the new array.
#[test]
fn test_new_array_in_place_of_another() -> Result<()> {
    for version in [Version::V2, Version::V3] {
        let folder = python_store(version);
        let store = Zarr::open_rw(folder.path())?;
        let config = get_default_write_config();
        for (group, len) in [("g", 50_000), ("g", 3), ("g/h", 40_000)] {
            let array = Array1::from_iter(0..len);
            let group = store.open_group(group)?;
            group.new_array_dataset("x", array.view().into(), config.clone())?;
            assert_eq!(group.open_dataset("x")?.read_array::<i32, _>()?, array);
            let empty =
                group.new_empty_dataset::<i64>("x", &vec![60_000].into(), config.clone())?;
            assert_eq!(empty.read_array::<i64, _>()?, Array1::<i64>::zeros(60_000));
        }
        has_only(folder.path(), version);
    }
    Ok(())
}

/// Metadata and size in bytes of a new array.
fn compressed<T, D>(
    folder: &Path,
    array: &Array<T, D>,
    compression: Option<Compression>,
) -> Result<(String, usize)>
where
    T: BackendData + PartialEq,
    D: Dimension,
{
    let store = Zarr::open_rw(folder)?;
    let config = WriteConfig {
        compression,
        block_size: None,
    };
    store.new_array_dataset("x", array.view().into(), config)?;
    assert_eq!(store.open_dataset("x")?.read_array::<T, D>()?, *array);
    let path = folder.join("x");
    let read = |x: &str| std::fs::read_to_string(path.join(x));
    let metadata = read("zarr.json").or_else(|_| read(".zarray"))?;
    let bytes = files(&path).iter().map(|x| x.1.len()).sum();
    store.delete("x")?;
    Ok((metadata.split_whitespace().collect(), bytes))
}

#[test]
fn test_compression() -> Result<()> {
    use Compression::{Auto, Gzip, Lz4, Zst};
    for version in [Version::V2, Version::V3] {
        let folder = python_store(version);
        let path = folder.path();
        let is_v2 = version == Version::V2;
        // The name of the codec and its level, for integers and for matrices
        let blosc = |name: &str, level: u8, shuffle: u8| {
            let shuffle = if is_v2 {
                shuffle.to_string()
            } else {
                ["\"noshuffle\"", "\"shuffle\""][usize::from(shuffle)].to_owned()
            };
            vec![
                format!(r#""cname":"{name}""#),
                format!(r#""clevel":{level}"#),
                format!(r#""shuffle":{shuffle}"#),
            ]
        };
        let plain = |name: &str, level: u8| {
            let key = if is_v2 { "id" } else { "name" };
            vec![
                format!(r#""{key}":"{name}""#),
                format!(r#""level":{level}"#),
            ]
        };
        let cases = [
            (Some(Auto), blosc("zstd", 1, 1), plain("zstd", 1)),
            (Some(Zst(1)), blosc("zstd", 1, 1), plain("zstd", 1)),
            (Some(Zst(10)), blosc("zstd", 6, 1), plain("zstd", 10)),
            (Some(Zst(22)), blosc("zstd", 9, 1), plain("zstd", 22)),
            (Some(Lz4(5)), blosc("lz4", 5, 1), blosc("lz4", 5, 0)),
            (Some(Gzip(4)), plain("gzip", 4), plain("gzip", 4)),
            (None, Vec::new(), Vec::new()),
        ];
        let line = Array1::from_iter((0..50_000_i32).map(|x| x % 1_000));
        let matrix = Array2::from_shape_fn((300, 200), |(i, j)| i64::from(i * j % 7 == 0));
        for (config, for_line, for_matrix) in cases {
            let results = [
                (compressed(path, &line, config)?, for_line, 200_000),
                (compressed(path, &matrix, config)?, for_matrix, 480_000),
            ];
            for ((metadata, bytes), expected, all) in results {
                let is_compressed = config.is_some();
                assert_eq!(bytes < all / 2, is_compressed, "{config:?}: {bytes}");
                assert!(is_compressed || bytes >= all, "{config:?}: {bytes}");
                for x in expected {
                    assert!(metadata.contains(&x), "{config:?}: no {x} in {metadata}");
                }
            }
            let text = Array1::from_iter((0..3_000).map(|x| format!("text {x}")));
            compressed(path, &text, config)?;
            let (metadata, _) = compressed(path, &Array1::from_elem(9, true), config)?;
            for name in ["zstd", "lz4", "gzip"] {
                assert!(!metadata.contains(name), "small arrays are not compressed");
            }
        }
    }
    Ok(())
}

#[test]
fn test_number_of_files() -> Result<()> {
    let folder = python_store(Version::V2);
    let store = Zarr::open_rw(folder.path())?;
    let values = Array1::from_iter(0..1_000_000);
    store.new_array_dataset("new", values.view().into(), get_default_write_config())?;
    let config = WriteConfig {
        block_size: Some(vec![250_000].into()),
        ..get_default_write_config()
    };
    store.new_array_dataset("blocks", values.view().into(), config)?;
    for name in ["new", "blocks"] {
        let n_files = files(&folder.path().join(name)).len();
        // `.zarray` and `.zattrs`
        assert_eq!(n_files, 4 + 2, "{name}");
        let rows = [SelectInfoElem::from(249_990..500_010)];
        let read: Array1<i32> = store.open_dataset(name)?.read_array_slice(&rows)?;
        assert_eq!(read, values.slice(ndarray::s![249_990..500_010]));
    }
    Ok(())
}

/// A new store has version 3, also in place of an old one.
#[test]
fn test_new_store() -> Result<()> {
    let folder = python_store(Version::V2);
    let store = Zarr::new(folder.path())?;
    store.new_group("g")?.new_scalar_dataset("x", &1)?;
    store.delete("g")?;
    store.new_group("g")?.new_group("h")?;
    has_only(folder.path(), Version::V3);
    assert_eq!(store.prepare_change("")?, Version::V3);
    // The old version is forgotten
    let old = python_store(Version::V2);
    let store = Zarr::open_rw(old.path())?;
    assert_eq!(store.prepare_change("g")?, Version::V2);
    store.erase_prefix(&zarrs::storage::StorePrefix::root())?;
    GroupBuilder::new()
        .build(store.inner.clone(), "/")?
        .store_metadata()?;
    store.reset_changes();
    assert_eq!(store.prepare_change("g")?, Version::V3);
    Ok(())
}

#[test]
fn test_anndata() -> Result<()> {
    for version in [Version::V2, Version::V3] {
        let folder = python_store(version);
        let path = folder.path().join("g");
        for name in ["x", "h"] {
            Zarr::open_rw(&path)?.delete(name)?;
        }
        let open = || AnnData::<Zarr>::open(Zarr::open_rw(&path)?);
        let x = Array2::from_shape_fn((60_000, 9), |(i, j)| u32::try_from(i * 9 + j).unwrap());
        let blocks = || {
            x.axis_chunks_iter(ndarray::Axis(0), 7000)
                .map(|x| x.to_owned())
        };

        let adata = open()?;
        adata.set_x_from_iter(blocks())?;
        let n_files = files(&path.join("X")).len();
        assert!(n_files <= 5, "{n_files} files in {version:?}");
        adata.set_obs_names((0..x.nrows()).map(|i| i.to_string()).collect())?;
        adata.obsm()?.add("a", x.clone())?;
        adata.obsm()?.add("b", x.clone())?;
        adata.close()?;

        let adata = open()?;
        assert_eq!(adata.x()?.read::<Array2<u32>>()?.unwrap(), x);
        adata.set_x(ArrayData::from(x.mapv(|x| x + 1)))?;
        adata.obsm()?.remove("a")?;
        let rows = vec![59_999_usize, 0, 7];
        adata.subset([SelectInfoElem::from(rows.clone()), SelectInfoElem::full()])?;
        adata.close()?;

        let adata = open()?;
        let expected = x.select(ndarray::Axis(0), &rows);
        assert_eq!(adata.x()?.read::<Array2<u32>>()?.unwrap(), &expected + 1);
        assert_eq!(
            adata.obsm()?.get_item::<Array2<u32>>("b")?.unwrap(),
            expected
        );
        assert!(adata.obsm()?.get_item::<Array2<u32>>("a")?.is_none());
        assert_eq!(adata.obs_names()?.into_vec(), ["59999", "0", "7"]);
        has_only(&path, version);
    }
    Ok(())
}

#[test]
fn test_chunk_shape() {
    let cases: [(&[usize], &[usize]); 9] = [
        (&[], &[]),
        (&[0], &[1]),
        (&[100], &[100]),
        (&[262_144], &[262_144]),
        (&[262_145], &[131_073]),
        (&[100_000_000], &[261_781]),
        (&[300, 7], &[300, 7]),
        (&[1_000_000, 50], &[5_236, 50]),
        (&[100_000, 2_000], &[524, 500]),
    ];
    for (shape, expected) in cases {
        assert_eq!(chunk_shape(shape, 262_144), expected, "{shape:?}");
    }
    let growing: [(&[usize], &[usize]); 4] = [
        (&[7], &[262_144]),
        (&[7, 50], &[5_242, 50]),
        (&[7, 0], &[262_144, 1]),
        (&[7, 1_000_000], &[1, 1_000_000]),
    ];
    for (shape, expected) in growing {
        assert_eq!(growing_chunk_shape(shape, 262_144), expected, "{shape:?}");
    }
}

#[test]
fn test_attributes_are_written_together() -> Result<()> {
    for version in [Version::V2, Version::V3] {
        let folder = python_store(version);
        let store = ZarrStore::open(folder.path())?;
        let counter = Arc::new(PerformanceMetricsStorageAdapter::new(store.inner.clone()));
        let store = ZarrStore {
            inner: counter.clone(),
            ..store
        };
        let mut group = store.open_group("g")?;
        let mut dataset = group.open_dataset("x")?;
        let attrs = [("b", 1.into()), ("c", "d".into()), ("e", vec![2, 3].into())];
        store.prepare_change("g")?;
        let before = counter.writes();
        group.new_json_attrs(&attrs)?;
        dataset.new_json_attrs(&attrs)?;
        // Version 2 has a file for attributes and one for the rest
        let n_files = if version == Version::V2 { 2 } else { 1 };
        assert_eq!(counter.writes() - before, 2 * n_files);

        let group = Zarr::open(folder.path())?.open_group("g")?;
        assert_eq!(group.get_attr::<String>("a")?, "b");
        let dataset = group.open_dataset("x")?;
        for (name, value) in &attrs {
            assert_eq!(&group.get_json_attr(name)?, value);
            assert_eq!(&dataset.get_json_attr(name)?, value);
        }
        assert_eq!(dataset.read_array::<i32, _>()?, array![1, 2]);
    }
    Ok(())
}
