//! What Python anndata and scipy expect from a file.
use anndata::backend::{AttributeOp, DatasetOp, GroupOp, ScalarType, StoreOp};
use anndata::data::{CsrNonCanonical, DataFrameIndex, DynArray, SelectInfoElem};
use anndata::reader::MMReader;
use anndata::{AnnData, AnnDataOp, AnnDataSet, ArrayData, ArrayElemOp, AxisArraysOp, Backend};
use anndata_hdf5::H5;
use anndata_zarr::Zarr;
use ndarray::{Array1, Array2, ArrayD};
use polars::prelude::{Column, DataFrame};
use sprs::CsMatI;
use std::path::Path;

fn both(test_h5: impl Fn(&Path), test_zarr: impl Fn(&Path)) {
    let dir = tempfile::tempdir().unwrap();
    test_h5(&dir.path().join("h5"));
    test_zarr(&dir.path().join("zarr"));
}

/// Offsets and indices have the same type, never `u64`.
#[test]
fn test_types_of_sparse_matrices() {
    fn dtypes<B: Backend>(path: &Path, name: &str) -> (ScalarType, ScalarType) {
        let group = B::open(path).unwrap().open_group(name).unwrap();
        let dtype = |x| group.open_dataset(x).unwrap().dtype().unwrap();
        (dtype("indptr"), dtype("indices"))
    }
    fn test<B: Backend>(path: &Path) {
        use ScalarType::*;
        let indptr = vec![0_u64, 2, 2, 3];
        macro_rules! check {
            ($($index:ty: $expected:expr),*) => { $(
                let csr: CsMatI<f32, $index, u64> =
                    CsMatI::new((3, 3), indptr.clone(), vec![0, 2, 1], vec![1., 2., 3.]);
                for x in [csr.clone(), csr.to_csc()] {
                    let layout = x.is_csr();
                    let adata = AnnData::<B>::new(path).unwrap();
                    adata.set_x(x.clone()).unwrap();
                    let blocks = [x.clone(), x.clone()].into_iter();
                    adata.close().unwrap();
                    assert_eq!(dtypes::<B>(path, "X"), $expected);

                    // In blocks, with known and unknown matrix type.
                    for as_arrays in [true, false] {
                        let adata = AnnData::<B>::new(path).unwrap();
                        if as_arrays {
                            adata.set_x_from_iter(blocks.clone().map(ArrayData::from)).unwrap();
                        } else {
                            adata.set_x_from_iter(blocks.clone()).unwrap();
                        }
                        let x: CsMatI<f32, $index, u64> = adata.x().get().unwrap().unwrap();
                        assert_eq!((x.is_csr(), x.nnz()), (layout, 6));
                        let expected = if layout { [0, 2, 2, 3, 5, 5, 6] } else { [0, 1, 2, 3, 4, 5, 6] };
                        assert_eq!(x.indptr().raw_storage(), expected);
                        adata.close().unwrap();
                        assert_eq!(dtypes::<B>(path, "X"), $expected);
                    }
                }
            )* };
        }
        check!(i16: (I32, I16), i32: (I32, I32), i64: (I64, I64), u16: (I32, U16), u32: (I64, U32), u64: (I64, U64));

        let x =
            CsrNonCanonical::from_csr_data(3, 3, indptr, vec![2_u64, 0, 1], vec![1_f32, 2., 3.]);
        let adata = AnnData::<B>::new(path).unwrap();
        adata.set_x(x.clone()).unwrap();
        assert_eq!(adata.x().get::<CsrNonCanonical<f32>>().unwrap().unwrap(), x);
        adata.close().unwrap();
        assert_eq!(dtypes::<B>(path, "X"), (I64, I64));
    }
    both(test::<H5>, test::<Zarr>);
}

fn names(prefix: &str, rows: &[usize]) -> Vec<String> {
    rows.iter().map(|i| format!("{prefix}{i}")).collect()
}

fn table(rows: &[usize]) -> DataFrame {
    let values: Vec<_> = rows.iter().map(|x| *x as i64).collect();
    let columns = vec![
        Column::new("a".into(), values.clone()),
        Column::new("b".into(), values),
    ];
    DataFrame::new(rows.len(), columns).unwrap()
}

/// Tables must have the same row names as the file.
fn check_tables<B: Backend>(path: &Path, expected: [(&str, &str, &[String], &[usize]); 2]) {
    let store = B::open(path).unwrap();
    for (parent, group, names, rows) in expected {
        let read_names = |frame: &B::Group| -> Vec<String> {
            let index: String = frame.get_attr("_index").unwrap();
            let index: Array1<String> = frame.open_dataset(&index).unwrap().read_array().unwrap();
            index.to_vec()
        };
        assert_eq!(
            read_names(&store.open_group(parent).unwrap()),
            names,
            "{parent}"
        );
        let table = store
            .open_group(group)
            .unwrap()
            .open_group("table")
            .unwrap();
        assert_eq!(read_names(&table), names, "{group}");
        let values: Array1<i64> = table.open_dataset("a").unwrap().read_array().unwrap();
        let rows: Vec<_> = rows.iter().map(|x| *x as i64).collect();
        assert_eq!(values.to_vec(), rows, "{group}");
    }
}

#[test]
fn test_row_names_of_tables() {
    fn test<B: Backend>(path: &Path) {
        let (obs, vars): (Vec<_>, Vec<_>) = ((0..6).collect(), (0..4).collect());
        let check = |adata: AnnData<B>, cells: &str, obs: &[usize], genes: &str, vars: &[usize]| {
            adata.close().unwrap();
            let (cells, genes) = (names(cells, obs), names(genes, vars));
            check_tables::<B>(
                path,
                [("obs", "obsm", &cells, obs), ("var", "varm", &genes, vars)],
            );
        };
        let create = |names_first: bool| {
            let adata = AnnData::<B>::new(path).unwrap();
            adata.set_x(Array2::<f32>::zeros((6, 4))).unwrap();
            let set_names = || {
                adata.set_obs_names(names("cell", &obs).into()).unwrap();
                adata.set_var_names(names("gene", &vars).into()).unwrap();
            };
            if names_first {
                set_names();
            }
            adata.obsm().add("table", table(&obs)).unwrap();
            adata
                .obsm()
                .add("array", Array2::<f32>::zeros((6, 2)))
                .unwrap();
            adata.varm().add("table", table(&vars)).unwrap();
            if !names_first {
                set_names();
            }
            adata
        };
        check(create(true), "cell", &obs, "gene", &vars);
        check(create(false), "cell", &obs, "gene", &vars);

        // Numbered without names
        let adata = AnnData::<B>::new(path).unwrap();
        adata.obsm().add("table", table(&obs)).unwrap();
        adata.varm().add("table", table(&vars)).unwrap();
        adata.set_obs(table(&obs)).unwrap();
        adata.set_var(table(&vars)).unwrap();
        check(adata, "", &obs, "", &vars);

        let adata = create(true);
        adata
            .obsm()
            .add("table", table(&[5, 4, 3, 2, 1, 0]))
            .unwrap();
        adata.obsm().add("table", table(&obs)).unwrap();
        adata.set_obs_names(names("other", &obs).into()).unwrap();
        check(adata, "other", &obs, "gene", &vars);

        // Index name equals a column name
        let adata = create(true);
        let mut index: DataFrameIndex = names("cell", &obs).into();
        index.index_name = "a".to_string();
        adata.set_obs_names(index).unwrap();
        check(adata, "cell", &obs, "gene", &vars);

        // Rows removed, repeated, reordered
        for (rows, cols) in [
            (vec![4, 0, 5], vec![2, 1]),
            (vec![5, 4, 3, 2, 1, 0], vec![3, 0, 1, 2]),
            (vec![1, 1, 3], vec![0, 1, 2, 3]),
        ] {
            let selection: [SelectInfoElem; 2] = [rows.clone().into(), cols.clone().into()];
            let adata = create(true);
            adata.subset(selection.clone()).unwrap();
            check(adata, "cell", &rows, "gene", &cols);

            let other = path.with_extension("other");
            let adata = create(true);
            adata.write_select::<B, _, _>(selection, &other).unwrap();
            adata.close().unwrap();
            let (cells, genes) = (names("cell", &rows), names("gene", &cols));
            let expected = [
                ("obs", "obsm", &cells[..], &rows[..]),
                ("var", "varm", &genes[..], &cols[..]),
            ];
            check_tables::<B>(&other, expected);
        }

        let adata = create(true);
        let (h5, zarr) = (
            path.with_extension("copy.h5"),
            path.with_extension("copy.zarr"),
        );
        adata.write::<H5, _>(&h5, None, None).unwrap();
        adata.write::<Zarr, _>(&zarr, None, None).unwrap();
        let (cells, genes) = (names("cell", &obs), names("gene", &vars));
        let expected = [
            ("obs", "obsm", &cells[..], &obs[..]),
            ("var", "varm", &genes[..], &vars[..]),
        ];
        check_tables::<H5>(&h5, expected);
        check_tables::<Zarr>(&zarr, expected);
    }
    both(test::<H5>, test::<Zarr>);
}

fn import<B: Backend>(path: &Path, content: &str, sorted: bool) -> anyhow::Result<ArrayData> {
    let mtx = path.with_extension("mtx");
    std::fs::write(&mtx, content)?;
    let adata = AnnData::<B>::new(path)?;
    let mut reader = MMReader::from_path(mtx)?;
    if sorted {
        reader = reader.is_sorted();
    }
    reader.finish(&adata)?;
    let x = adata.x().get::<ArrayData>()?.unwrap();
    assert_eq!(
        (adata.n_obs(), adata.n_vars()),
        (x_shape(&x)[0], x_shape(&x)[1])
    );
    Ok(x)
}

fn x_shape(x: &ArrayData) -> Vec<usize> {
    use anndata::HasShape;
    x.shape().as_ref().to_vec()
}

fn dense(x: ArrayData) -> Array2<f64> {
    if let Ok(x) = CsMatI::<f64, i32, u64>::try_from(x.clone()) {
        return x.to_dense();
    }
    CsMatI::<i64, i32, u64>::try_from(x)
        .unwrap()
        .to_dense()
        .mapv(|x| x as f64)
}

#[test]
fn test_import_mtx() {
    fn test<B: Backend>(path: &Path) {
        // Empty rows at start, end and block borders
        let (rows, cols) = (4500, 7);
        let mut expected = Array2::<f64>::zeros((rows, cols));
        let mut lines = vec![];
        for i in (3..4400).filter(|i| i % 3 == 0 && !(1900..2100).contains(i)) {
            // Columns unordered
            for j in [(i + 4) % cols, i % cols] {
                expected[[i, j]] = (i * 10 + j) as f64 / 4.;
                lines.push(format!("{} {} {}\n", i + 1, j + 1, expected[[i, j]]));
            }
        }
        let file = |header: &str, size: &str, lines: &[String]| {
            format!(
                "%%MatrixMarket matrix coordinate {header}\n% comment\n{size}\n{}",
                lines.concat()
            )
        };
        let size = format!("{rows} {cols} {}", lines.len());
        for sorted in [false, true] {
            let x = import::<B>(path, &file("real general", &size, &lines), sorted).unwrap();
            assert_eq!(dense(x), expected);
        }
        let reversed: Vec<_> = lines.iter().rev().cloned().collect();
        let reversed = file("real general", &size, &reversed);
        assert_eq!(
            dense(import::<B>(path, &reversed, false).unwrap()),
            expected
        );
        let error = import::<B>(path, &reversed, true).unwrap_err().to_string();
        assert!(error.contains("not sorted"), "{error}");

        let small = ["1 1 5\n", "2 1 3\n", "3 2 -4\n", "2 1 1\n"].map(String::from);
        for sorted in [false, true] {
            // Duplicates are summed
            let small = if sorted {
                [&small[..2], &small[3..], &small[2..3]].concat()
            } else {
                small.to_vec()
            };
            let import = |header: &str, size: &str, n: usize| {
                import::<B>(path, &file(header, size, &small[..n]), sorted)
            };
            let x = import("integer general", "3 3 4", 4).unwrap();
            assert!(CsMatI::<i64, i32, u64>::try_from(x.clone()).is_ok());
            assert_eq!(
                dense(x),
                ndarray::arr2(&[[5., 0., 0.], [4., 0., 0.], [0., -4., 0.]])
            );
            let x = import("integer symmetric", "3 3 4", 4).unwrap();
            assert_eq!(
                dense(x),
                ndarray::arr2(&[[5., 4., 0.], [4., 0., -4.], [0., -4., 0.]])
            );
            let x = import("real skew-symmetric", "3 3 4", 4).unwrap();
            assert_eq!(
                dense(x),
                ndarray::arr2(&[[5., -4., 0.], [4., 0., 4.], [0., -4., 0.]])
            );

            for (rows, cols) in [(0, 0), (0, 4), (4, 0), (2, 3)] {
                let x = import("real general", &format!("{rows} {cols} 0"), 0).unwrap();
                assert_eq!(dense(x), Array2::<f64>::zeros((rows, cols)));
            }

            // Errors, no panic or endless loop
            for (header, size, n) in [
                ("real general", "3 3 5", 4),
                ("real general", "2 3 4", 4),
                ("real general", "3 1 4", 4),
                ("real general", "3 3", 4),
                ("real general", "3 3 x", 4),
                ("complex general", "3 3 4", 4),
                ("real hermitian", "3 3 4", 4),
            ] {
                assert!(import(header, size, n).is_err(), "{header} {size}");
            }
        }
        let adata = AnnData::<B>::new(path).unwrap();
        adata
            .set_obs_names(names("cell", &[0, 1, 2]).into())
            .unwrap();
        let mtx = path.with_extension("mtx");
        std::fs::write(&mtx, file("real general", "3 2 1", &small[..1])).unwrap();
        MMReader::from_path(mtx).unwrap().finish(&adata).unwrap();
        assert_eq!(adata.obs_names().into_vec(), names("cell", &[0, 1, 2]));
        assert!(adata.var_names().is_empty());

        for content in [
            "",
            "%%MatrixMarket matrix coordinate real general\n",
            "1 1 1\n",
        ] {
            assert!(import::<B>(path, content, false).is_err());
            assert!(import::<B>(path, content, true).is_err());
        }
    }
    both(test::<H5>, test::<Zarr>);
}

/// Arrays in `obsm` stay unchanged.
#[test]
fn test_arrays_next_to_tables() {
    fn test<B: Backend>(path: &Path) {
        let adata = AnnData::<B>::new(path).unwrap();
        let x = Array2::from_shape_fn((3, 2), |(i, j)| (i * 2 + j) as f64);
        adata.obsm().add("array", x.clone()).unwrap();
        adata.obsm().add("table", table(&[0, 1, 2])).unwrap();
        adata
            .set_obs_names(names("cell", &[0, 1, 2]).into())
            .unwrap();
        let read: DynArray = adata.obsm().get_item("array").unwrap().unwrap();
        assert_eq!(ArrayD::<f64>::try_from(read).unwrap(), x.into_dyn());
        let read: DataFrame = adata.obsm().get_item("table").unwrap().unwrap();
        assert!(read.equals(&table(&[0, 1, 2])));
    }
    both(test::<H5>, test::<Zarr>);
}

fn blocks() -> impl Iterator<Item = Array2<f32>> {
    [2, 3].map(|n| Array2::ones((n, 3))).into_iter()
}

/// Files always have `obs` and `var`, which Python requires.
#[test]
fn test_missing_obs_and_var() {
    fn test<B: Backend>(path: &Path) {
        let x = || Array2::<f32>::ones((5, 3));
        let sizes = |adata: AnnData<B>| {
            adata.close().unwrap();
            let store = B::open(path).unwrap();
            ["obs", "var"].map(|name| {
                let frame = store.open_group(name).expect(name);
                let encoding: String = frame.get_attr("encoding-type").unwrap();
                assert_eq!(encoding, "dataframe");
                let index: String = frame.get_attr("_index").unwrap();
                let index = frame.open_dataset(&index).unwrap();
                let n = index.shape()[0];
                // Integers if never set
                if index.dtype().unwrap() == ScalarType::String {
                    let index: Array1<String> = index.read_array().unwrap();
                    assert_eq!(index.to_vec(), names("", &(0..n).collect::<Vec<_>>()));
                } else {
                    let index: Array1<i64> = index.read_array().unwrap();
                    assert_eq!(index, Array1::from_iter(0..n as i64));
                }
                n
            })
        };
        // Still missing in our API
        let check_none = |adata: &AnnData<B>| {
            assert!(adata.get_obs().is_none() && adata.get_var().is_none());
            assert!(adata.obs_names().is_empty() && adata.var_names().is_empty());
            assert_eq!(adata.read_obs().unwrap().shape(), (0, 0));
        };
        let open = || AnnData::<B>::open(B::open_rw(path).unwrap()).unwrap();

        type Change<B> = fn(&AnnData<B>) -> anyhow::Result<()>;
        let x_of = |n, m| Array2::<f32>::ones((n, m));
        let changes: [(Change<B>, [usize; 2]); 11] = [
            (|_| Ok(()), [0, 0]),
            (|a| a.set_x(Array2::<f32>::ones((5, 3))), [5, 3]),
            (|a| a.set_x_from_iter(blocks()), [5, 3]),
            (|a| a.obsm().add("a", Array2::<f32>::ones((5, 2))), [5, 0]),
            (|a| a.obsm().add("a", table(&[0, 1, 2])), [3, 0]),
            (|a| a.obsp().add("a", Array2::<f32>::ones((5, 5))), [5, 0]),
            (|a| a.varm().add("a", Array2::<f32>::ones((3, 2))), [0, 3]),
            (|a| a.varp().add("a", Array2::<f32>::ones((3, 3))), [0, 3]),
            (|a| a.layers().add("a", Array2::<f32>::ones((5, 3))), [5, 3]),
            (|a| a.varm().add_iter("a", blocks()), [0, 5]),
            (|a| a.layers().add_iter("a", blocks()), [5, 3]),
        ];
        for (i, (change, expected)) in changes.into_iter().enumerate() {
            // New file, opened file, file from an older version
            for how in 0..3 {
                let mut adata = AnnData::<B>::new(path).unwrap();
                if how > 0 {
                    adata.close().unwrap();
                    if how == 2 {
                        let store = B::open_rw(path).unwrap();
                        store.delete("obs").unwrap();
                        store.delete("var").unwrap();
                        store.close().unwrap();
                    }
                    adata = open();
                }
                change(&adata).unwrap();
                check_none(&adata);
                // `obsm` alone does not give the number of variables.
                if how < 2 || expected == [5, 3] {
                    assert_eq!(sizes(adata), expected, "change {i}, {how}");
                    check_none(&open());
                }
            }
        }

        // Saving repairs older files
        let adata = AnnData::<B>::new(path).unwrap();
        adata.set_x(x()).unwrap();
        adata.close().unwrap();
        let store = B::open_rw(path).unwrap();
        store.delete("obs").unwrap();
        store.delete("var").unwrap();
        store.close().unwrap();
        let other = path.with_extension("other");
        open().write::<B, _>(&other, None, None).unwrap();
        for (name, n) in [("obs", 5), ("var", 3)] {
            let frame = B::open(&other).unwrap().open_group(name).unwrap();
            assert_eq!(frame.open_dataset("index").unwrap().shape()[0], n);
        }

        let adata = AnnData::<B>::new(path).unwrap();
        adata.set_x(x()).unwrap();
        adata.obsm().add("table", table(&[0, 1, 2, 3, 4])).unwrap();
        adata
            .varm()
            .add_iter("a", [x_of(1, 2), x_of(2, 2)].into_iter())
            .unwrap();
        adata.subset([vec![4, 0].into(), vec![2].into()]).unwrap();
        check_none(&adata);
        assert_eq!(sizes(adata), [2, 1]);
        let table_names: Array1<String> = {
            let table = B::open(path)
                .unwrap()
                .open_group("obsm")
                .unwrap()
                .open_group("table")
                .unwrap();
            table.open_dataset("index").unwrap().read_array().unwrap()
        };
        assert_eq!(table_names.to_vec(), ["0", "1"]);

        // New size after deleting everything
        let adata = open();
        adata.del_x().unwrap();
        adata.obsm().remove("table").unwrap();
        adata.varm().remove("a").unwrap();
        adata.set_n_obs(5).unwrap();
        adata.set_n_vars(3).unwrap();
        adata.set_x(x()).unwrap();
        assert_eq!(sizes(adata), [5, 3]);

        let adata = open();
        adata.set_obs(table(&[0, 1, 2, 3, 4])).unwrap();
        adata
            .set_var_names(names("gene", &[0, 1, 2]).into())
            .unwrap();
        adata.close().unwrap();
        let adata = open();
        assert_eq!(adata.read_obs().unwrap(), table(&[0, 1, 2, 3, 4]));
        assert_eq!(adata.obs_names().into_vec(), names("", &[0, 1, 2, 3, 4]));
        assert_eq!(adata.var_names().into_vec(), names("gene", &[0, 1, 2]));
        adata.del_obs().unwrap();
        adata.del_var().unwrap();
        check_none(&adata);
        assert_eq!(sizes(adata), [5, 3]);

        // Integer names that were set are kept
        let adata = open();
        adata.set_obs_names(5.into()).unwrap();
        assert_eq!(sizes(adata), [5, 3]);
        assert_eq!(open().obs_names().len(), 5);

        let adata = AnnData::<B>::new(path).unwrap();
        adata.set_x(x()).unwrap();
        let len = |name: &str| {
            let frame = B::open(&other).unwrap().open_group(name).unwrap();
            frame.open_dataset("index").unwrap().shape()[0]
        };
        adata.write::<B, _>(&other, None, None).unwrap();
        assert_eq!((len("obs"), len("var")), (5, 3));
        let rows = [vec![1, 2].into(), SelectInfoElem::full()];
        adata.write_select::<B, _, _>(rows, &other).unwrap();
        assert_eq!((len("obs"), len("var")), (2, 3));
        let keys = ["a", "b", "a", "a", "b"].map(|x| Some(x.to_string()));
        let dir = path.with_extension("split");
        for (key, part) in adata.split_obs_by::<B, _>(&keys, &dir).unwrap() {
            let expected = if key == "a" { 3 } else { 2 };
            assert!(part.get_var().is_none());
            part.close().unwrap();
            let store = B::open(dir.join(format!("{key}.h5ad"))).unwrap();
            let index = store
                .open_group("obs")
                .unwrap()
                .open_dataset("index")
                .unwrap();
            assert_eq!(index.shape()[0], expected);
            let index = store
                .open_group("var")
                .unwrap()
                .open_dataset("index")
                .unwrap();
            assert_eq!(index.shape()[0], 3);
        }
        let set = AnnDataSet::<B>::new([("a", adata)], &other, "sample", true).unwrap();
        set.close().unwrap();
        let set = AnnDataSet::<B>::open::<&str>(B::open(&other).unwrap(), None).unwrap();
        assert_eq!(
            (set.n_obs(), set.adatas().inner().get_obs().width()),
            (5, 0)
        );
    }
    both(test::<H5>, test::<Zarr>);
}
