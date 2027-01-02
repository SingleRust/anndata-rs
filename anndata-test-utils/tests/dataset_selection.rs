//! Selecting from a data set matches selecting from one table with all rows.
#![allow(
    clippy::unwrap_used,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "test code with small numbers"
)]

use anndata::data::SelectInfoElem;
use anndata::{AnnData, AnnDataOp, AnnDataSet, ArrayData, Backend};
use anndata_hdf5::H5;
use anndata_zarr::Zarr;
use ndarray::{Array1, Array2, ArrayD, Axis, Slice};
use polars::prelude::{Column, DataFrame};
use sprs::CsMatI;

const COLS: usize = 4;

/// Columns per file. `a` and `b` are shared.
const NAMES: [&[&str]; 4] = [
    &["x", "b", "a"],
    &["a", "b"],
    &["b", "y", "z", "a"],
    &["b", "a"],
];
const SHARED: [&str; 2] = ["b", "a"];

fn value(row: usize, name: &str) -> i64 {
    row as i64 * 1000 + i64::from(name.as_bytes()[0])
}

fn frame(rows: &[usize], names: &[&str]) -> DataFrame {
    let columns = names.iter().map(|name| {
        let values: Vec<_> = rows.iter().map(|row| value(*row, name)).collect();
        Column::new((*name).into(), values)
    });
    DataFrame::new(rows.len(), columns.collect()).unwrap()
}

fn matrix(rows: &[usize], cols: &[usize]) -> Array2<i64> {
    Array2::from_shape_fn((rows.len(), cols.len()), |(i, j)| {
        (rows[i] * COLS + cols[j] + 1) as i64
    })
}

fn sparse(x: &Array2<i64>) -> CsMatI<i64, i32, u64> {
    let mut indptr = vec![0_u64];
    indptr.extend((1..=x.nrows()).map(|i| (i * x.ncols()) as u64));
    let indices = (0..x.nrows()).flat_map(|_| 0..x.ncols() as i32).collect();
    CsMatI::new(x.dim(), indptr, indices, x.iter().copied().collect())
}

fn to_dense(x: ArrayData) -> Array2<i64> {
    let x: CsMatI<i64, i32, u64> = x.try_into().unwrap();
    x.to_dense()
}

/// All first and last rows, with steps in both directions.
fn selections(n: usize) -> Vec<SelectInfoElem> {
    let mut res: Vec<SelectInfoElem> = vec![
        SelectInfoElem::full(),
        vec![n - 1, 0, n / 2].into(),
        vec![1, 0, n - 1, 1].into(),
        (0..n).rev().collect::<Vec<_>>().into(),
        Vec::<usize>::new().into(),
    ];
    for start in 0..=n {
        for end in start..=n {
            for step in [1, 2, 3, 5, 100, -1, -2, -4] {
                res.push(Slice::new(start as isize, Some(end as isize), step).into());
            }
        }
    }
    res
}

fn check<B: Backend>(sizes: &[usize], is_sparse: bool) {
    let dir = tempfile::tempdir().unwrap();
    let n = sizes.iter().sum();
    let all_cols: Vec<_> = (0..COLS).collect();
    let mut start = 0;
    let adatas = sizes
        .iter()
        .zip(NAMES)
        .enumerate()
        .map(|(i, (size, names))| {
            let rows: Vec<_> = (start..start + size).collect();
            start += size;
            let adata = AnnData::<B>::new(dir.path().join(i.to_string())).unwrap();
            let x = matrix(&rows, &all_cols);
            if is_sparse {
                adata.set_x(sparse(&x)).unwrap();
            } else {
                adata.set_x(x).unwrap();
            }
            adata.set_obs(frame(&rows, names)).unwrap();
            (i.to_string(), adata)
        });
    let adatas: Vec<_> = adatas.collect();
    let set = AnnDataSet::<B>::new(adatas, dir.path().join("set"), "file", false).unwrap();
    let stacked = set.adatas().inner().unwrap();

    let every_row = Array1::from_iter(0..n);
    for select in selections(n) {
        let rows = match &select {
            SelectInfoElem::Index(rows) => rows.clone(),
            SelectInfoElem::Slice(slice) => every_row.slice_axis(Axis(0), *slice).to_vec(),
        };
        let name = format!("{sizes:?}, {select:?}");

        for cols in [all_cols.clone(), vec![2, 0]] {
            let select = [select.clone(), cols.clone().into()];
            let stacked_x = stacked.get_x().unwrap();
            let x = [
                stacked_x.select::<ArrayData, _>(&select),
                stacked_x.par_select::<ArrayData, _>(&select),
            ];
            for x in x.map(|x| x.unwrap()) {
                let x = if is_sparse {
                    to_dense(x)
                } else {
                    let x: ArrayD<i64> = x.try_into().unwrap();
                    x.into_dimensionality().unwrap()
                };
                assert_eq!(x, matrix(&rows, &cols), "{name}");
            }
        }

        let obs = stacked.get_obs();
        assert_eq!(obs.data().unwrap(), frame(&every_row.to_vec(), &SHARED));
        for cols in [vec![0, 1], vec![1, 0], vec![1], vec![0]] {
            let names: Vec<_> = cols.iter().map(|i: &usize| SHARED[*i]).collect();
            let select = [select.clone(), cols.into()];
            assert_eq!(obs.select(&select).unwrap(), frame(&rows, &names), "{name}");
        }
        let select = [select, SelectInfoElem::full()];
        assert_eq!(
            obs.select(&select).unwrap(),
            frame(&rows, &SHARED),
            "{name}"
        );
    }
    let missing = [SelectInfoElem::full(), vec![SHARED.len()].into()];
    assert!(stacked.get_obs().select(&missing).is_err());
}

#[test]
fn select_from_several_files() {
    for is_sparse in [false, true] {
        check::<H5>(&[3, 1, 4], is_sparse);
        check::<H5>(&[2, 0, 0, 3], is_sparse);
        check::<Zarr>(&[3, 1, 4], is_sparse);
    }
}
