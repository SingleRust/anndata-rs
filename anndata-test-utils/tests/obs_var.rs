//! Files without `obs` or `var`, and names of data frames in `obsm` and `varm`.
#![allow(
    clippy::unwrap_used,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::type_complexity,
    reason = "test code with small numbers"
)]

use anndata::data::{DataFrameIndex, SelectInfoElem};
use anndata::{
    AnnData, AnnDataOp, AnnDataSet, ArrayData, ArrayElemOp, AxisArraysOp, Backend,
    ElemCollectionOp, HasShape,
    backend::{AttributeOp, DatasetOp, GroupOp, ScalarType, StoreOp},
};
use anndata_hdf5::H5;
use anndata_zarr::Zarr;
use anyhow::Result;
use ndarray::{Array1, Array2};
use polars::prelude::{Column, DataFrame};
use std::path::Path;

fn names(prefix: &str, rows: &[usize]) -> Vec<String> {
    rows.iter().map(|i| format!("{prefix}{i}")).collect()
}

fn table(rows: &[usize]) -> DataFrame {
    let values: Vec<_> = rows.iter().map(|x| *x as i64).collect();
    let columns = ["a", "b"].map(|name| Column::new(name.into(), values.clone()));
    DataFrame::new(rows.len(), columns.into()).unwrap()
}

fn ones(n: usize, m: usize) -> Array2<f32> {
    Array2::ones((n, m))
}

/// Row names of the data frame at `path`.
fn index_of<B: Backend>(file: &Path, path: &[&str]) -> Vec<String> {
    let store = B::open(file).unwrap();
    let mut group = store.open_group(path[0]).unwrap();
    for name in &path[1..] {
        group = group.open_group(name).unwrap();
    }
    let encoding: String = group.get_attr("encoding-type").unwrap();
    assert_eq!(encoding, "dataframe");
    let index: String = group.get_attr("_index").unwrap();
    let index = group.open_dataset(&index).unwrap();
    // Integers if never set
    if index.dtype().unwrap() == ScalarType::String {
        index.read_array::<String, _>().unwrap().to_vec()
    } else {
        let index: Array1<i64> = index.read_array().unwrap();
        index.iter().map(ToString::to_string).collect()
    }
}

/// Number of rows of `obs` and `var`, if they were never set.
fn sizes<B: Backend>(file: &Path) -> [usize; 2] {
    ["obs", "var"].map(|name| {
        let index = index_of::<B>(file, &[name]);
        assert_eq!(index, names("", &(0..index.len()).collect::<Vec<_>>()));
        index.len()
    })
}

fn open<B: Backend>(path: &Path) -> AnnData<B> {
    AnnData::open(B::open_rw(path).unwrap()).unwrap()
}

/// `obs` and `var` are still missing for this library.
fn check_none<B: Backend>(adata: &AnnData<B>) {
    assert!(adata.get_obs().is_none() && adata.get_var().is_none());
    assert!(adata.obs_names().unwrap().is_empty() && adata.var_names().unwrap().is_empty());
    assert_eq!(adata.read_obs().unwrap().shape(), (0, 0));
}

/// Like files from older versions.
fn delete_obs_and_var<B: Backend>(path: &Path) {
    let store = B::open_rw(path).unwrap();
    store.delete("obs").unwrap();
    store.delete("var").unwrap();
    store.close().unwrap();
}

fn both(test_h5: impl Fn(&Path), test_zarr: impl Fn(&Path)) {
    let dirs = [(); 2].map(|()| tempfile::tempdir().unwrap());
    test_h5(&dirs[0].path().join("x.h5ad"));
    test_zarr(&dirs[1].path().join("x.zarr"));
}

#[test]
fn test_each_change_without_obs_and_var() {
    fn test<B: Backend>(path: &Path) {
        type Change<B> = fn(&AnnData<B>) -> Result<()>;
        let changes: [(Change<B>, [usize; 2]); 12] = [
            (|_| Ok(()), [0, 0]),
            (|a| a.uns()?.add("a", 1), [0, 0]),
            (|a| a.set_x(ones(5, 3)), [5, 3]),
            (
                |a| a.set_x_from_iter([ones(2, 3), ones(3, 3)].into_iter()),
                [5, 3],
            ),
            (|a| a.obsm()?.add("a", ones(5, 2)), [5, 0]),
            (|a| a.obsm()?.add("a", table(&[0, 1, 2])), [3, 0]),
            (|a| a.obsp()?.add("a", ones(5, 5)), [5, 0]),
            (|a| a.varm()?.add("a", ones(3, 2)), [0, 3]),
            (|a| a.varp()?.add("a", ones(3, 3)), [0, 3]),
            (|a| a.layers()?.add("a", ones(5, 3)), [5, 3]),
            (
                |a| {
                    a.varm()?
                        .add_iter("a", [ones(2, 3), ones(3, 3)].into_iter())
                },
                [0, 5],
            ),
            (
                |a| {
                    a.layers()?
                        .add_iter("a", [ones(2, 3), ones(3, 3)].into_iter())
                },
                [5, 3],
            ),
        ];
        for (i, (change, expected)) in changes.into_iter().enumerate() {
            // New file, opened file, file from an older version
            for how in 0..3 {
                let mut adata = AnnData::<B>::new(path).unwrap();
                if how > 0 {
                    adata.close().unwrap();
                    if how == 2 {
                        delete_obs_and_var::<B>(path);
                    }
                    adata = open(path);
                }
                change(&adata).unwrap();
                check_none(&adata);
                adata.close().unwrap();
                // The other elements do not give both sizes
                if how < 2 || expected == [5, 3] {
                    assert_eq!(sizes::<B>(path), expected, "change {i}, {how}");
                    check_none(&open::<B>(path));
                }
            }
        }
    }
    both(test::<H5>, test::<Zarr>);
}

#[test]
fn test_opening_writes_nothing() {
    fn test<B: Backend>(path: &Path) {
        let adata = AnnData::<B>::new(path).unwrap();
        adata.set_x(ones(5, 3)).unwrap();
        adata.close().unwrap();
        delete_obs_and_var::<B>(path);
        let adata = open::<B>(path);
        check_none(&adata);
        adata.close().unwrap();
        assert!(!B::open(path).unwrap().exists("obs").unwrap());
        AnnData::<B>::open(B::open(path).unwrap()).unwrap();
    }
    both(test::<H5>, test::<Zarr>);
}

#[test]
fn test_new_sizes_without_obs_and_var() {
    fn test<B: Backend>(path: &Path) {
        let adata = AnnData::<B>::new(path).unwrap();
        adata.set_x(ones(5, 3)).unwrap();
        adata
            .obsm()
            .unwrap()
            .add("table", table(&[0, 1, 2, 3, 4]))
            .unwrap();
        adata.varm().unwrap().add("a", ones(3, 2)).unwrap();
        adata.subset([vec![4, 0].into(), vec![2].into()]).unwrap();
        check_none(&adata);
        adata.close().unwrap();
        assert_eq!(sizes::<B>(path), [2, 1]);
        assert_eq!(index_of::<B>(path, &["obsm", "table"]), ["0", "1"]);

        // Everything is removed, then another size
        let adata = open::<B>(path);
        adata.del_x().unwrap();
        adata.obsm().unwrap().remove("table").unwrap();
        adata.varm().unwrap().remove("a").unwrap();
        adata.close().unwrap();
        let adata = open::<B>(path);
        adata.set_x(ones(5, 3)).unwrap();
        adata.close().unwrap();
        assert_eq!(sizes::<B>(path), [5, 3]);

        // Set, kept, and deleted
        let adata = open::<B>(path);
        let rows = [0, 1, 2, 3, 4];
        adata.set_obs(table(&rows)).unwrap();
        adata
            .set_var_names(names("gene", &[0, 1, 2]).into())
            .unwrap();
        adata.close().unwrap();
        let adata = open::<B>(path);
        assert_eq!(adata.read_obs().unwrap(), table(&rows));
        assert_eq!(adata.obs_names().unwrap().into_vec(), names("", &rows));
        assert_eq!(
            adata.var_names().unwrap().into_vec(),
            ["gene0", "gene1", "gene2"]
        );
        adata.set_x(ones(5, 3)).unwrap();
        assert_eq!(adata.read_obs().unwrap(), table(&rows));
        adata.set_obs_names(names("cell", &rows).into()).unwrap();
        adata.obsm().unwrap().add("table", table(&rows)).unwrap();
        adata.del_obs().unwrap();
        adata.del_var().unwrap();
        check_none(&adata);
        adata.close().unwrap();
        assert_eq!(sizes::<B>(path), [5, 3]);
        assert_eq!(index_of::<B>(path, &["obsm", "table"]), names("", &rows));

        // Numbers as names are names too
        let adata = open::<B>(path);
        adata.set_obs_names(5.into()).unwrap();
        adata.close().unwrap();
        assert_eq!(open::<B>(path).obs_names().unwrap().len(), 5);
    }
    both(test::<H5>, test::<Zarr>);
}

#[test]
fn test_written_files_without_obs_and_var() {
    fn test<B: Backend, O: Backend>(path: &Path) {
        let other = path.with_extension("other");
        let adata = AnnData::<B>::new(path).unwrap();
        adata.set_x(ones(5, 3)).unwrap();
        adata.write::<O, _>(&other, None, None).unwrap();
        assert_eq!(sizes::<O>(&other), [5, 3]);
        adata.write::<O, _>(&other, None, Some(2)).unwrap();
        assert_eq!(sizes::<O>(&other), [5, 3]);
        let only_uns = Some(["uns".to_owned()].into());
        adata.write::<O, _>(&other, only_uns, None).unwrap();
        assert_eq!(sizes::<O>(&other), [5, 3]);
        let rows = [vec![1, 2].into(), SelectInfoElem::full()];
        adata.write_select::<O, _, _>(rows, &other).unwrap();
        assert_eq!(sizes::<O>(&other), [2, 3]);

        let keys = ["a", "b", "a", "a", "b"].map(|x| Some(x.to_owned()));
        let suffix = if O::NAME == "zarr" { "zarr" } else { "h5ad" };
        let dir = path.with_extension("split");
        for (key, part) in adata.split_obs_by::<O, _>(&keys, &dir).unwrap() {
            let n = if key == "a" { 3 } else { 2 };
            check_none(&part);
            part.close().unwrap();
            assert_eq!(sizes::<O>(&dir.join(format!("{key}.{suffix}"))), [n, 3]);
        }

        // Files from older versions
        adata.close().unwrap();
        delete_obs_and_var::<B>(path);
        open::<B>(path).write::<O, _>(&other, None, None).unwrap();
        assert_eq!(sizes::<O>(&other), [5, 3]);
    }
    both(test::<H5, Zarr>, test::<Zarr, H5>);
    both(test::<H5, H5>, test::<Zarr, Zarr>);
}

/// The number of columns comes from `X`.
#[test]
fn test_data_set_without_var() {
    fn test<B: Backend>(path: &Path) {
        for has_var in [false, true] {
            let part = |i: usize| {
                let adata = AnnData::<B>::new(path.with_extension(i.to_string())).unwrap();
                adata
                    .set_x(Array2::from_elem(
                        (i, 3),
                        if i == 1 { 1.0_f32 } else { 2.0 },
                    ))
                    .unwrap();
                if has_var {
                    adata
                        .set_var_names(names("gene", &[0, 1, 2]).into())
                        .unwrap();
                }
                (i.to_string(), adata)
            };
            let check = |set: &AnnDataSet<B>| {
                assert_eq!((set.n_obs().unwrap(), set.n_vars().unwrap()), (3, 3));
                assert_eq!(set.var_names().unwrap().is_empty(), !has_var);
                let out = path.with_extension("out");
                let selections: [(SelectInfoElem, usize); 3] = [
                    ((..).into(), 3),
                    ((0..2_usize).into(), 2),
                    (vec![2, 0].into(), 2),
                ];
                for (columns, n) in selections {
                    let select = [SelectInfoElem::from(vec![2_usize, 0]), columns];
                    let adata = set.to_adata_select::<B, _, _>(select, &out, true).unwrap();
                    let x: Array2<f32> = adata.x().unwrap().read().unwrap().unwrap();
                    assert_eq!(
                        x,
                        ndarray::stack![
                            ndarray::Axis(0),
                            ones(1, n).row(0).mapv(|x| x * 2.),
                            ones(1, n).row(0)
                        ]
                    );
                    adata.close().unwrap();
                    assert_eq!(index_of::<B>(&out, &["var"]).len(), n);
                }
                let adata = set.to_adata::<B, _>(&out, true).unwrap();
                assert_eq!((adata.n_obs().unwrap(), adata.n_vars().unwrap()), (3, 3));
            };
            let file = path.with_extension("set");
            let set = AnnDataSet::<B>::new([part(1), part(2)], &file, "sample", true).unwrap();
            check(&set);
            set.close().unwrap();
            assert_eq!(index_of::<B>(&file, &["var"]).len(), 3);
            check(&AnnDataSet::open::<&str>(B::open(&file).unwrap(), None).unwrap());
        }
    }
    both(test::<H5>, test::<Zarr>);
}

/// Python refuses data frames in `obsm` and `varm` with other names.
#[test]
fn test_names_of_data_frames() {
    fn check<B: Backend>(path: &Path, cells: &[String], genes: &[String]) {
        for (parent, group, names) in [("obs", "obsm", cells), ("var", "varm", genes)] {
            assert_eq!(index_of::<B>(path, &[parent]), names);
            assert_eq!(index_of::<B>(path, &[group, "table"]), names);
        }
    }
    fn test<B: Backend>(path: &Path) {
        let (obs, vars): (Vec<_>, Vec<_>) = ((0..6).collect(), (0..4).collect());
        let (cells, genes) = (names("cell", &obs), names("gene", &vars));
        let create = |names_first: bool| {
            let adata = AnnData::<B>::new(path).unwrap();
            adata.set_x(ones(6, 4)).unwrap();
            let set_names = || {
                adata.set_obs_names(cells.clone().into()).unwrap();
                adata.set_var_names(genes.clone().into()).unwrap();
            };
            if names_first {
                set_names();
            }
            adata.obsm().unwrap().add("table", table(&obs)).unwrap();
            adata.obsm().unwrap().add("array", ones(6, 2)).unwrap();
            adata.varm().unwrap().add("table", table(&vars)).unwrap();
            if !names_first {
                set_names();
            }
            adata
        };
        for names_first in [true, false] {
            create(names_first).close().unwrap();
            check::<B>(path, &cells, &genes);
        }

        // Numbered without names
        let adata = AnnData::<B>::new(path).unwrap();
        adata.obsm().unwrap().add("table", table(&obs)).unwrap();
        adata.varm().unwrap().add("table", table(&vars)).unwrap();
        adata.set_obs(table(&obs)).unwrap();
        adata.set_var(table(&vars)).unwrap();
        adata.close().unwrap();
        check::<B>(path, &names("", &obs), &names("", &vars));

        // Index name equals a column name
        let adata = create(true);
        let mut index: DataFrameIndex = names("other", &obs).into();
        index.index_name = "id".to_owned();
        adata.set_obs_names(index).unwrap();
        adata.close().unwrap();
        check::<B>(path, &names("other", &obs), &genes);

        // Rows removed, repeated, reordered
        for (rows, cols) in [
            (vec![4, 0, 5], vec![2, 1]),
            (vec![5, 4, 3, 2, 1, 0], vec![3, 0, 1, 2]),
            (vec![1, 1, 3], vec![0, 1, 2, 3]),
        ] {
            let selection: [SelectInfoElem; 2] = [rows.clone().into(), cols.clone().into()];
            let (cells, genes) = (names("cell", &rows), names("gene", &cols));
            let adata = create(true);
            let other = path.with_extension("other");
            adata.write_select::<B, _, _>(&selection, &other).unwrap();
            check::<B>(&other, &cells, &genes);
            adata.subset(&selection).unwrap();
            let read: ArrayData = adata.obsm().unwrap().get_item("table").unwrap().unwrap();
            assert_eq!(read.shape()[0], rows.len());
            adata.close().unwrap();
            check::<B>(path, &cells, &genes);
        }

        let adata = create(true);
        let copy = path.with_extension("copy");
        adata.write::<H5, _>(&copy, None, None).unwrap();
        check::<H5>(&copy, &cells, &genes);
        let copy = path.with_extension("copy.zarr");
        adata.write::<Zarr, _>(&copy, None, None).unwrap();
        check::<Zarr>(&copy, &cells, &genes);
    }
    both(test::<H5>, test::<Zarr>);
}
