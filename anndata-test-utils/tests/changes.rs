//! Changes that are refused, joined files, and data that has to stay the same.
#![allow(
    clippy::unwrap_used,
    clippy::type_complexity,
    reason = "test code with small numbers"
)]

use anndata::backend::{AttributeOp, DatasetOp, GroupOp, ScalarType, StoreOp, WriteConfig};
use anndata::concat::{JoinType, concat};
use anndata::data::{CsrNonCanonical, DataFrameIndex, SelectInfoElem};
use anndata::{
    AnnData, AnnDataOp, AnnDataSet, ArrayData, ArrayElemOp, AxisArraysOp, Backend, ElemCollectionOp,
};
use anndata_hdf5::H5;
use anndata_zarr::Zarr;
use ndarray::{Array1, Array2, Array3, array};
use polars::prelude::{Column, DataFrame, DataType};
use sprs::{CsMatI, TriMatI};
use std::path::Path;

fn both(test_h5: impl Fn(&Path), test_zarr: impl Fn(&Path)) {
    let dirs = [(); 2].map(|()| tempfile::tempdir().unwrap());
    test_h5(dirs[0].path());
    test_zarr(dirs[1].path());
}

fn new<B: Backend>(dir: &Path, name: &str) -> AnnData<B> {
    AnnData::new(dir.join(name)).unwrap()
}

fn names(names: &[&str]) -> DataFrameIndex {
    names.iter().map(ToString::to_string).collect()
}

fn text(values: &[&str]) -> Vec<String> {
    values.iter().map(ToString::to_string).collect()
}

fn sparse<I: sprs::SpIndex>(
    n: usize,
    m: usize,
    entries: &[(usize, usize, f32)],
) -> CsMatI<f32, I, u64> {
    let mut matrix = TriMatI::<f32, I>::new((n, m));
    for (i, j, x) in entries {
        matrix.add_triplet(*i, *j, *x);
    }
    let matrix: CsMatI<f32, I> = matrix.to_csr();
    let (indptr, indices, data) = matrix.into_raw_storage();
    CsMatI::new(
        (n, m),
        indptr.iter().map(|x| x.index() as u64).collect(),
        indices,
        data,
    )
}

fn dense<B: Backend>(x: &anndata::ArrayElem<B>) -> Array2<f32> {
    if matches!(x.dtype(), Some(anndata::backend::DataType::Array(_))) {
        return x.read().unwrap().unwrap();
    }
    let x: CsMatI<f32, i64, u64> = x.read_cast().unwrap().unwrap();
    x.to_dense()
}

fn item<B: Backend>(arrays: &anndata::AxisArrays<B>, key: &str) -> Array2<f32> {
    dense(&arrays.get(key).unwrap().unwrap())
}

#[test]
fn test_refused_arrays_change_nothing() {
    fn test<B: Backend>(dir: &Path) {
        let a = new::<B>(dir, "a");
        a.set_n_obs(4).unwrap();
        // Wrong rows, so the unknown number of columns has to stay unknown
        a.set_x(Array2::<f32>::ones((5, 3))).unwrap_err();
        a.set_x_from_iter([Array2::<f32>::ones((5, 3))].into_iter())
            .unwrap_err();
        let layers = a.layers().unwrap();
        layers.add("a", Array2::<f32>::ones((5, 3))).unwrap_err();
        assert_eq!((a.n_obs().unwrap(), a.n_vars().unwrap()), (4, 0));
        // Too few dimensions
        let ones = Array1::<f32>::ones(4);
        a.set_x(ones.clone()).unwrap_err();
        layers.add("a", ones.clone()).unwrap_err();
        a.obsp().unwrap().add("a", ones.clone()).unwrap_err();
        a.obsp()
            .unwrap()
            .add_iter("a", [ones].into_iter())
            .unwrap_err();
        a.obsm()
            .unwrap()
            .add("a", ArrayData::from(ndarray::arr0(1.0_f32).into_dyn()))
            .unwrap_err();
        assert!(layers.is_empty() && a.obsp().unwrap().is_empty());
        a.set_x(Array3::<f32>::ones((4, 7, 2))).unwrap();
        assert_eq!((a.n_obs().unwrap(), a.n_vars().unwrap()), (4, 7));
        a.close().unwrap();
        let a = AnnData::<B>::open(B::open(dir.join("a")).unwrap()).unwrap();
        assert_eq!((a.n_obs().unwrap(), a.n_vars().unwrap()), (4, 7));
    }
    both(test::<H5>, test::<Zarr>);
}

/// The blocks of the new array are read from the array that it replaces.
#[test]
fn test_replace_with_blocks_of_itself() {
    fn test<B: Backend>(dir: &Path) {
        let a = new::<B>(dir, "a");
        let data = Array2::from_shape_fn((10, 3), |(i, j)| {
            f32::from(u8::try_from(3 * i + j).unwrap())
        });
        a.set_x(data.clone()).unwrap();
        a.layers().unwrap().add("x", data.clone()).unwrap();
        let blocks = |x: &anndata::ArrayElem<B>| {
            let x = x.clone();
            (0..10).step_by(4).map(move |i| {
                let rows = SelectInfoElem::from(i..10.min(i + 4));
                let block: Option<Array2<f32>> = x.slice_axis(0, rows).unwrap();
                block.unwrap() * 2.0
            })
        };
        a.set_x_from_iter(blocks(a.get_x())).unwrap();
        assert_eq!(dense(a.get_x()), &data * 2.0);
        let layers = a.layers().unwrap();
        let x = layers.get("x").unwrap().unwrap();
        layers.add_iter("x", blocks(&x)).unwrap();
        layers.add_iter("y", blocks(&x)).unwrap();
        assert_eq!(item(layers, "x"), &data * 2.0);
        assert_eq!(item(layers, "y"), &data * 4.0);
    }
    both(test::<H5>, test::<Zarr>);
}

#[test]
fn test_changes_in_threads() {
    fn test<B: Backend>(dir: &Path)
    where
        AnnData<B>: Sync,
    {
        let a = new::<B>(dir, "a");
        a.set_x(Array2::<f32>::ones((400, 3))).unwrap();
        a.obsm()
            .unwrap()
            .add("a", Array2::<f32>::ones((400, 2)))
            .unwrap();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for n in (300..400).rev() {
                    let rows = SelectInfoElem::from(0..n);
                    a.subset([rows, SelectInfoElem::full()]).unwrap();
                }
            });
            scope.spawn(|| {
                for i in 0..100 {
                    let ones = Array2::<f32>::ones((a.n_obs().unwrap(), 2));
                    // Refused if there are fewer rows by now
                    let _ = a.obsm().unwrap().add("b", ones.clone());
                    let _ = a.obsm().unwrap().add_iter("c", [ones].into_iter());
                    let ones = Array2::<f32>::ones((a.n_obs().unwrap(), 3));
                    let _ = a.set_x_from_iter([ones].into_iter());
                    a.uns().unwrap().add("i", i).unwrap();
                }
            });
        });
        assert_eq!(a.n_obs().unwrap(), 300);
        a.close().unwrap();
        let a = AnnData::<B>::open(B::open(dir.join("a")).unwrap()).unwrap();
        for (name, shape) in [("a", (300, 2)), ("b", (300, 2)), ("c", (300, 2))] {
            if let Some(x) = a.obsm().unwrap().get(name).unwrap() {
                assert_eq!(dense(&x).dim(), shape);
            }
        }
        assert_eq!(dense(a.get_x()).dim(), (300, 3));
    }
    both(test::<H5>, test::<Zarr>);
}

#[test]
fn test_blocks_of_size_0() {
    let dir = tempfile::tempdir().unwrap();
    let a = new::<H5>(dir.path(), "a");
    a.set_x(Array2::<f32>::ones((4, 3))).unwrap();
    assert!(a.get_x().chunks::<ArrayData>(0).is_err());
    assert!(
        a.write::<H5, _>(dir.path().join("b"), None, Some(0))
            .is_err()
    );
}

/// Python writes `int32` or `int64`, depending on the size of the matrix.
#[test]
fn test_index_types() {
    fn test<B: Backend>(dir: &Path) {
        let entries = [[(0, 1, 1.0), (2, 0, 2.0)], [(0, 0, 3.0), (1, 2, 4.0)]];
        let expected = array![
            [0., 1., 0.],
            [0., 0., 0.],
            [2., 0., 0.],
            [3., 0., 0.],
            [0., 0., 4.]
        ];
        let (a, b) = (new::<B>(dir, "a"), new::<B>(dir, "b"));
        a.set_x(sparse::<i32>(3, 3, &entries[0])).unwrap();
        b.set_x(sparse::<i64>(2, 3, &entries[1])).unwrap();
        a.obsm()
            .unwrap()
            .add("s", sparse::<i64>(3, 3, &entries[0]))
            .unwrap();
        b.obsm()
            .unwrap()
            .add("s", sparse::<i32>(2, 3, &entries[1]))
            .unwrap();

        // Blocks are written with `int32`, if the columns fit
        let c = new::<B>(dir, "c");
        let blocks = [a.get_x(), b.get_x()].map(|x| x.read::<ArrayData>().unwrap().unwrap());
        c.set_x_from_iter(blocks.into_iter()).unwrap();
        assert_eq!(dense(c.get_x()), expected);
        c.obsm()
            .unwrap()
            .add_iter(
                "large",
                [sparse::<i64>(5, 1 << 40, &[(4, 1 << 39, 1.0)])].into_iter(),
            )
            .unwrap();
        c.close().unwrap();
        let c = B::open(dir.join("c")).unwrap();
        let dtype = |path: &[&str]| {
            let mut group = c.open_group(path[0]).unwrap();
            for name in &path[1..] {
                group = group.open_group(name).unwrap();
            }
            group.open_dataset("indices").unwrap().dtype().unwrap()
        };
        assert_eq!(dtype(&["X"]), ScalarType::I32);
        assert_eq!(dtype(&["obsm", "large"]), ScalarType::I64);

        let set = AnnDataSet::new([("a", a), ("b", b)], dir.join("set"), "sample", true).unwrap();
        assert_eq!(set.n_obs().unwrap(), 5);
        let table = set.adatas().inner().unwrap().get_obsm()["s"].clone();
        let table: Option<CsMatI<f32, i64, u64>> = table.read_cast().unwrap();
        assert_eq!(table.unwrap().to_dense(), expected);
        let set = set.to_adata::<B, _>(dir.join("d"), true).unwrap();
        assert_eq!(dense(set.get_x()), expected);
    }
    both(test::<H5>, test::<Zarr>);
}

/// Files that were changed after they were joined.
#[test]
fn test_set_with_changed_files() {
    fn test<B: Backend>(dir: &Path) {
        let files = ["a", "b"].map(|name| {
            let a = new::<B>(dir, name);
            a.set_x(Array2::<f32>::ones((4, 3))).unwrap();
            a.obsm()
                .unwrap()
                .add("m", Array2::<f32>::ones((4, 2)))
                .unwrap();
            (name, a)
        });
        let set = AnnDataSet::new(files, dir.join("set"), "sample", true).unwrap();
        set.close().unwrap();
        let open = || AnnDataSet::<B>::open::<&str>(B::open(dir.join("set")).unwrap(), None);
        open().unwrap().close().unwrap();
        let b = AnnData::<B>::open(B::open_rw(dir.join("b")).unwrap()).unwrap();
        b.subset([SelectInfoElem::from(0..3), SelectInfoElem::full()])
            .unwrap();
        b.close().unwrap();
        let error = open().err().unwrap().to_string();
        assert!(error.contains("7 rows, not 8"), "{error}");
    }
    both(test::<H5>, test::<Zarr>);
}

#[test]
fn test_concat_tables() {
    let dir = tempfile::tempdir().unwrap();
    let (a, b) = (new::<H5>(dir.path(), "a"), new::<H5>(dir.path(), "b"));
    a.set_x(array![[1.0_f32, 2.0], [3.0, 4.0]]).unwrap();
    b.set_x(array![[5.0_f32, 6.0]]).unwrap();
    a.set_var_names(names(&["x", "y"])).unwrap();
    b.set_var_names(names(&["y", "x"])).unwrap();
    let frame = |columns: Vec<Column>| DataFrame::new_infer_height(columns).unwrap();
    a.set_obs(frame(vec![
        Column::new("n".into(), [1_i32, 2]),
        Column::new("only_a".into(), [1_i32, 2]),
    ]))
    .unwrap();
    b.set_obs(frame(vec![Column::new("n".into(), [1.5_f64])]))
        .unwrap();
    a.set_var(frame(vec![Column::new("v".into(), [1_i64, 1])]))
        .unwrap();
    b.set_var(frame(vec![Column::new("v".into(), [1.5_f64, 2.5])]))
        .unwrap();
    let adatas = [a, b];

    for (i, join) in [JoinType::Inner, JoinType::Outer].into_iter().enumerate() {
        let out = new::<H5>(dir.path(), &format!("out{i}"));
        concat(&adatas, join, Some("file"), Some(&["a", "b"]), &out).unwrap();
        assert_eq!(dense(out.get_x()), array![[1., 2.], [3., 4.], [6., 5.]]);
        let obs = out.read_obs().unwrap();
        let expected: &[&str] = if i == 0 {
            &["file", "n"]
        } else {
            &["file", "n", "only_a"]
        };
        assert_eq!(obs.get_column_names(), expected);
        let n: Vec<_> = obs["n"].f64().unwrap().iter().flatten().collect();
        assert_eq!(n, [1.0, 2.0, 1.5]);
        let var = out.read_var().unwrap();
        let v: Vec<_> = var["v"].f64().unwrap().iter().flatten().collect();
        assert_eq!(v, [2.5, 1.5]);
    }

    let out = new::<H5>(dir.path(), "keys");
    let keys = Some(["a"].as_slice());
    concat(&adatas, JoinType::Inner, None, keys, &out).unwrap_err();
    adatas[1].set_var_names(names(&["x", "x"])).unwrap();
    let error = concat::<_, _, &str>(&adatas, JoinType::Inner, None, None, &out).unwrap_err();
    assert!(error.to_string().contains("unique"), "{error}");
}

/// Only names, and rows with unsorted columns.
#[test]
fn test_concat_without_tables() {
    let dir = tempfile::tempdir().unwrap();
    let (a, b) = (new::<H5>(dir.path(), "a"), new::<H5>(dir.path(), "b"));
    let unsorted = CsrNonCanonical::from_csr_data(
        2,
        2,
        vec![0, 2, 3],
        vec![1_u64, 0, 1],
        vec![1.0_f32, 2.0, 3.0],
    );
    a.set_x(unsorted.unwrap()).unwrap();
    b.set_x(sparse::<i64>(1, 2, &[(0, 0, 4.0)])).unwrap();
    for x in [&a, &b] {
        x.set_var_names(names(&["x", "y"])).unwrap();
    }
    a.set_obs_names(names(&["1", "2"])).unwrap();
    b.set_obs_names(names(&["3"])).unwrap();
    let out = new::<H5>(dir.path(), "out");
    let keys = Some(["a", "b"].as_slice());
    concat(&[a, b], JoinType::Inner, None, keys, &out).unwrap();
    assert_eq!(dense(out.get_x()), array![[2., 1.], [0., 3.], [4., 0.]]);
    let obs = out.read_obs().unwrap();
    let label: Vec<_> = obs["label"].str().unwrap().iter().flatten().collect();
    assert_eq!(label, ["a", "a", "b"]);
}

/// Python can write these, and columns that aren't sorted.
#[test]
fn test_unsorted_csc() {
    fn test<B: Backend>(dir: &Path) {
        let a = new::<B>(dir, "a");
        a.set_x(Array2::<f32>::zeros((3, 2))).unwrap();
        a.close().unwrap();
        let store = B::open_rw(dir.join("a")).unwrap();
        store.delete("X").unwrap();
        let mut x = store.new_group("X").unwrap();
        x.new_attr("encoding-type", "csc_matrix").unwrap();
        x.new_attr("encoding-version", "0.1.0").unwrap();
        x.new_attr("shape", [3_u64, 2].as_slice()).unwrap();
        x.new_array_dataset("indptr", array![0_i32, 2, 3].into(), WriteConfig::default())
            .unwrap();
        x.new_array_dataset(
            "indices",
            array![2_i32, 0, 1].into(),
            WriteConfig::default(),
        )
        .unwrap();
        x.new_array_dataset(
            "data",
            array![1.0_f32, 2.0, 3.0].into(),
            WriteConfig::default(),
        )
        .unwrap();
        store.close().unwrap();
        let expected = array![[2.0_f32, 0.], [0., 3.], [1., 0.]];
        let a = AnnData::<B>::open(B::open(dir.join("a")).unwrap()).unwrap();
        let read = |a: &AnnData<B>| {
            let x: CsMatI<f32, i32, u64> = a.get_x().read().unwrap().unwrap();
            x.to_dense()
        };
        assert_eq!(read(&a), expected);
        let rows = SelectInfoElem::from(1..3);
        let x: Option<CsMatI<f32, i32, u64>> = a.get_x().slice_axis(0, rows).unwrap();
        assert_eq!(x.unwrap().to_dense(), expected.slice(ndarray::s![1.., ..]));
        // Blocks of rows cannot be written for it
        a.write::<B, _>(dir.join("b"), None, Some(1)).unwrap();
        let b = AnnData::<B>::open(B::open(dir.join("b")).unwrap()).unwrap();
        assert_eq!(read(&b), expected);
    }
    both(test::<H5>, test::<Zarr>);
}

/// Categories, whether they are ordered, and the values of `obs['c']`.
fn categories<B: Backend>(path: &Path) -> Option<(Vec<String>, bool, Vec<i32>)> {
    let group = B::open(path).unwrap().open_group("obs").unwrap();
    let group = group.open_group("c").ok()?;
    let codes: Array1<i32> = group
        .open_dataset("codes")
        .unwrap()
        .read_array_cast()
        .unwrap();
    let categories = group.open_dataset("categories").unwrap();
    let categories: Array1<String> = categories.read_array().unwrap();
    let ordered = group.get_attr("ordered").unwrap();
    Some((categories.to_vec(), ordered, codes.to_vec()))
}

#[test]
fn test_keep_categories() {
    fn test<B: Backend>(dir: &Path) {
        let path = dir.join("a");
        let create = || {
            let _ = std::fs::remove_file(&path);
            let _ = std::fs::remove_dir_all(&path);
            let a = AnnData::<B>::new(&path).unwrap();
            let zeros = Column::new("c".into(), [0_i64; 4]);
            a.set_obs(DataFrame::new_infer_height(vec![zeros]).unwrap())
                .unwrap();
            a.close().unwrap();
            let store = B::open_rw(&path).unwrap();
            let obs = store.open_group("obs").unwrap();
            obs.delete("c").unwrap();
            let mut group = obs.new_group("c").unwrap();
            group.new_attr("encoding-type", "categorical").unwrap();
            group.new_attr("encoding-version", "0.2.0").unwrap();
            group.new_attr("ordered", true).unwrap();
            let config = || WriteConfig::default();
            group
                .new_array_dataset("codes", array![2_i8, 0, -1, 2].into(), config())
                .unwrap();
            let categories = Array1::from(text(&["low", "mid", "high"]));
            group
                .new_array_dataset("categories", categories.into(), config())
                .unwrap();
            store.close().unwrap();
            AnnData::<B>::open(B::open_rw(&path).unwrap()).unwrap()
        };
        let all = text(&["low", "mid", "high"]);
        let set = |a: &AnnData<B>, name: &str, values: &[&str]| {
            let mut obs = a.read_obs().unwrap();
            obs.with_column(Column::new(name.into(), values)).unwrap();
            a.set_obs(obs).unwrap();
        };

        // Another column
        let a = create();
        assert_eq!(a.read_obs().unwrap()["c"].dtype(), &DataType::String);
        set(&a, "new", &["1", "2", "3", "4"]);
        a.close().unwrap();
        assert_eq!(
            categories::<B>(&path),
            Some((all.clone(), true, vec![2, 0, -1, 2]))
        );

        // New values
        let a = create();
        set(&a, "c", &["mid", "mid", "low", "low"]);
        a.close().unwrap();
        assert_eq!(
            categories::<B>(&path),
            Some((all.clone(), true, vec![1, 1, 0, 0]))
        );
        let a = create();
        set(&a, "c", &["mid", "mid", "low", "other"]);
        a.close().unwrap();
        assert_eq!(categories::<B>(&path), None);

        // Copies
        let a = create();
        let copy = dir.join("copy");
        a.write::<B, _>(&copy, None, None).unwrap();
        assert_eq!(categories::<B>(&copy), Some((all, true, vec![2, 0, -1, 2])));

        // Like Python, without those that aren't used any more
        let rows = SelectInfoElem::from(vec![3, 2]);
        let select = [rows, SelectInfoElem::full()];
        let expected = Some((text(&["high"]), true, vec![0, -1]));
        let selected = dir.join("selected");
        a.write_select::<B, _, _>(&select, &selected).unwrap();
        assert_eq!(categories::<B>(&selected), expected);
        a.subset(select).unwrap();
        a.close().unwrap();
        assert_eq!(categories::<B>(&path), expected);
    }
    both(test::<H5>, test::<Zarr>);
}
