//! Writing in blocks gives the same array as writing at once, in few files.
#![allow(
    clippy::unwrap_used,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    reason = "test support code"
)]

use anndata::backend::{DatasetOp, GroupOp, ScalarType};
use anndata::data::array::utils::ExtendableDataset;
use anndata::data::{ArrayData, MatrixBuilder, SelectInfoElem};
use anndata::{AnnData, AnnDataOp, ArrayElemOp, Backend};
use anndata_hdf5::H5;
use anndata_zarr::Zarr;
use ndarray::{Array2, ArrayView1, s};
use sprs::CsMatI;
use std::ops::Range;
use std::path::Path;

/// Data files of a zarr store.
fn files(path: &Path) -> usize {
    let entries = std::fs::read_dir(path).unwrap().map(Result::unwrap);
    entries
        .map(|x| {
            if x.path().is_dir() {
                files(&x.path())
            } else {
                usize::from(x.file_name() != "zarr.json")
            }
        })
        .sum()
}

fn check_1d<B: Backend>() {
    let block = {
        let dir = tempfile::tempdir().unwrap();
        let store = B::new(dir.path().join("x")).unwrap();
        let data = ExtendableDataset::<B, i64>::with_capacity(&store, "x", 16384.into()).unwrap();
        data.finish().unwrap().write_block_shape().unwrap()[0]
    };
    let cases: [&[usize]; 5] = [
        &[],
        &[0, 7, 0, 3],
        &[30_000; 5],
        &[block - 1, 2],
        &[5, block + 5, 10],
    ];
    for sizes in cases {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x");
        let n: usize = sizes.iter().sum();
        let all: Vec<i64> = (0..n as i64).collect();
        let store = B::new(&path).unwrap();
        let mut data =
            ExtendableDataset::<B, i64>::with_capacity(&store, "x", 16384.into()).unwrap();
        let mut start = 0;
        for size in sizes {
            data.extend(0, ArrayView1::from(&all[start..start + size]))
                .unwrap();
            start += size;
        }
        data.finish().unwrap();
        let data = store.open_dataset("x").unwrap();
        assert_eq!(data.shape().as_ref(), [n]);
        let read = data.read_array::<i64, _>().unwrap();
        assert!(read == ArrayView1::from(&all), "{sizes:?}");
        if B::NAME == "zarr" {
            assert_eq!(files(&path), n.div_ceil(block), "{sizes:?}");
        }
    }
}

#[test]
fn test_1d_hdf5() {
    check_1d::<H5>();
}

#[test]
fn test_1d_zarr() {
    check_1d::<Zarr>();
}

fn check_matrices<B: Backend>() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("x");
    let (rows, cols, per_row) = (3_500, 700, 100);
    let indices: Vec<i32> = (0..rows)
        .flat_map(|i| (0..per_row).map(move |j| (j * 7 + i % 7) as i32))
        .collect();
    let values: Vec<f32> = (0..rows * per_row).map(|x| x as f32).collect();
    let offsets: Vec<u64> = (0..=rows).map(|i| (i * per_row) as u64).collect();
    let sparse = CsMatI::new((rows, cols), offsets, indices, values);
    let dense = Array2::from_shape_fn((rows, cols), |(i, j)| (i * cols + j) as f32);

    for size in [1, 90, 1_500, 5_000] {
        // Single rows are slow
        let rows = if size == 1 { 300 } else { rows };
        let blocks = || (0..rows).step_by(size).map(|i| i..(i + size).min(rows));
        // The offsets of these blocks do not start at 0
        let sparse_block = |x: Range<usize>| sparse.slice_outer(x).to_owned();
        let expected: ArrayData = sparse.slice_outer(0..rows).to_owned().into();
        let read = || {
            let adata = AnnData::<B>::open(B::open(&path).unwrap()).unwrap();
            adata.x().unwrap()
        };

        let adata = AnnData::<B>::new(&path).unwrap();
        adata.set_x_from_iter(blocks().map(sparse_block)).unwrap();
        adata.close().unwrap();
        let x: CsMatI<f32, i32, u64> = read().read().unwrap().unwrap();
        assert!(ArrayData::from(x) == expected, "blocks of {size}");
        if B::NAME == "zarr" {
            assert_eq!(files(&path.join("X")), 3, "blocks of {size}");
        }

        let adata = AnnData::<B>::new(&path).unwrap();
        let block = |x: Range<usize>| dense.slice(s![x, ..]).to_owned();
        adata.set_x_from_iter(blocks().map(block)).unwrap();
        adata.close().unwrap();
        let x: Array2<f32> = read().read().unwrap().unwrap();
        assert!(x == dense.slice(s![..rows, ..]), "blocks of {size}");
        let part = [SelectInfoElem::from(10..20), (5..600).into()];
        let part: Array2<f32> = read().slice(part).unwrap().unwrap();
        assert!(part == dense.slice(s![10..20, 5..600]), "blocks of {size}");
        if B::NAME == "zarr" {
            assert!(files(&path.join("X")) <= 2, "blocks of {size}");
        }

        let store = B::new(&path).unwrap();
        let mut sparse_x = MatrixBuilder::<B>::new_sparse(&store, "s", ScalarType::F32).unwrap();
        let mut dense_x = MatrixBuilder::<B>::new_dense(&store, "d", ScalarType::F32).unwrap();
        for x in blocks() {
            sparse_x.add(sparse_block(x.clone()).into()).unwrap();
            dense_x
                .add(dense.slice(s![x, ..]).to_owned().into())
                .unwrap();
        }
        let x: CsMatI<f32, i32, u64> = sparse_x.finish().unwrap().read_cast().unwrap().unwrap();
        assert!(ArrayData::from(x) == expected, "blocks of {size}");
        let x: Array2<f32> = dense_x.finish().unwrap().read().unwrap().unwrap();
        assert!(x == dense.slice(s![..rows, ..]), "blocks of {size}");
    }
}

#[test]
fn test_matrices_hdf5() {
    check_matrices::<H5>();
}

#[test]
fn test_matrices_zarr() {
    check_matrices::<Zarr>();
}
