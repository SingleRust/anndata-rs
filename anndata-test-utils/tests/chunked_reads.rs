//! Reads in blocks match whole reads.
#![allow(
    clippy::unwrap_used,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "test support code"
)]

use std::path::Path;

use anndata::backend::{DatasetOp, GroupOp, StoreOp};
use anndata::data::{
    CsrNonCanonical, DynArray, DynCsrNonCanonical, DynIndSparseMatrix, DynSparseMatrix,
    SelectInfoElem,
};
use anndata::{
    AnnData, AnnDataOp, ArrayData, ArrayElemOp, Backend, HasShape, Selectable, WritableArray,
};
use anndata_hdf5::H5;
use anndata_zarr::Zarr;
use itertools::Itertools;
use ndarray::{Array2, ArrayView1};
use sprs::{CsMatI, SpIndex};

const ROWS: usize = 700;
const COLS: usize = 300;

fn dense(seed: usize) -> ArrayData {
    Array2::from_shape_fn((ROWS, COLS), |(i, j)| {
        ((i * 31 + j * 7 + seed) % 997) as f32
    })
    .into()
}

/// Rows of very different length, some empty.
fn csr_parts(seed: usize) -> (Vec<u64>, Vec<i32>, Vec<f32>) {
    let (mut indptr, mut indices) = (vec![0], Vec::new());
    for i in 0..ROWS {
        let n = (i * 37 + seed) % COLS * usize::from(i % 5 != 0);
        indices.extend((0..n).map(|j| (j + (COLS - n) / 2) as i32));
        indptr.push(indices.len() as u64);
    }
    let data = (0..indices.len()).map(|i| (i + seed) as f32).collect();
    (indptr, indices, data)
}

fn sorted(seed: usize) -> CsMatI<f32, i32, u64> {
    let (indptr, indices, data) = csr_parts(seed);
    CsMatI::new((ROWS, COLS), indptr, indices, data)
}

fn csr(seed: usize) -> ArrayData {
    sorted(seed).into()
}

fn csc(seed: usize) -> ArrayData {
    sorted(seed).to_csc().into()
}

/// Every third row is in descending order.
fn unsorted_csr(seed: usize) -> ArrayData {
    let (indptr, mut indices, data) = csr_parts(seed);
    for i in (0..ROWS).step_by(3) {
        indices[indptr[i] as usize..indptr[i + 1] as usize].reverse();
    }
    let indices: Vec<u64> = indices.into_iter().map(|x| x as u64).collect();
    CsrNonCanonical::from_csr_data(ROWS, COLS, indptr, indices, data)
        .unwrap()
        .into()
}

type Rows = Vec<Vec<(usize, f32)>>;

/// Rows of any matrix type, sorted.
fn rows(x: &ArrayData) -> Rows {
    fn sparse<I: SpIndex>(x: &CsMatI<f32, I, u64>) -> Rows {
        let x = x.to_csr();
        x.outer_iterator()
            .map(|row| row.iter().map(|(i, x)| (i, *x)).collect())
            .collect()
    }
    match x {
        ArrayData::Array(DynArray::F32(x)) => x
            .outer_iter()
            .map(|row| row.iter().copied().enumerate().collect())
            .collect(),
        ArrayData::CsrMatrix(x) | ArrayData::CscMatrix(x) => match x {
            DynIndSparseMatrix::I32(DynSparseMatrix::F32(x)) => sparse(x),
            // Index type of unsorted matrices in files.
            DynIndSparseMatrix::I64(DynSparseMatrix::F32(x)) => sparse(x),
            _ => panic!("unexpected type"),
        },
        ArrayData::CsrNonCanonical(DynCsrNonCanonical::F32(x)) => {
            let (indices, values) = (x.col_indices(), x.values());
            let row = |x: &[u64]| {
                let nonzeros = x[0] as usize..x[1] as usize;
                let row = nonzeros.map(|i| (indices[i] as usize, values[i]));
                row.sorted_by_key(|x| x.0).collect()
            };
            x.row_offsets().windows(2).map(row).collect()
        }
        _ => panic!("unexpected type"),
    }
}

fn check_blocks<B: Backend>(adata: &AnnData<B>, expected: &ArrayData) {
    let (n, expected) = (expected.shape()[0], rows(expected));
    for size in [1, 13, 256, n - 1, n, n + 5] {
        let (mut end, mut found) = (0, Vec::new());
        for block in adata
            .x()
            .unwrap()
            .chunks::<ArrayData>(size)
            .unwrap()
            .unwrap()
        {
            let (block, i, j) = block.unwrap();
            assert_eq!((i, j), (end, n.min(end + size)));
            assert_eq!((block.shape()[0], block.shape()[1]), (j - i, COLS));
            found.extend(rows(&block));
            end = j;
        }
        assert!(found == expected, "blocks of {size} rows differ");
    }
}

fn write<B: Backend>(path: &Path, x: impl WritableArray + HasShape + Into<ArrayData>) {
    let adata = AnnData::<B>::new(path).unwrap();
    adata.set_x(x).unwrap();
    adata.close().unwrap();
}

fn check<B: Backend>(make: fn(usize) -> ArrayData) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("data");
    write::<B>(&path, make(0));

    let adata = AnnData::<B>::open(B::open(&path).unwrap()).unwrap();
    check_blocks(&adata, &make(0));
    let columns = SelectInfoElem::from(vec![250, 3, 100]);
    let part = [(90..400).into(), columns];
    let x: ArrayData = adata.x().unwrap().slice(&part).unwrap().unwrap();
    assert_eq!(rows(&x), rows(&make(0).try_select(&part).unwrap()));
    adata.close().unwrap();

    // Changes between reads: nothing may be cached.
    let adata = AnnData::<B>::open(B::open_rw(&path).unwrap()).unwrap();
    check_blocks(&adata, &make(0));
    adata.set_x(make(1)).unwrap();
    check_blocks(&adata, &make(1));
    let subset = [(100..450).into(), SelectInfoElem::full()];
    adata.subset(&subset).unwrap();
    check_blocks(&adata, &make(1).try_select(&subset).unwrap());
    adata.close().unwrap();

    let adata = AnnData::<B>::open(B::open(&path).unwrap()).unwrap();
    check_blocks(&adata, &make(1).try_select(&subset).unwrap());
}

#[test]
fn dense_hdf5() {
    check::<H5>(dense);
}

#[test]
fn dense_zarr() {
    check::<Zarr>(dense);
}

#[test]
fn csr_hdf5() {
    check::<H5>(csr);
}

#[test]
fn csr_zarr() {
    check::<Zarr>(csr);
}

#[test]
fn csc_hdf5() {
    check::<H5>(csc);
}

#[test]
fn csc_zarr() {
    check::<Zarr>(csc);
}

#[test]
fn unsorted_csr_hdf5() {
    check::<H5>(unsorted_csr);
}

#[test]
fn unsorted_csr_zarr() {
    check::<Zarr>(unsorted_csr);
}

/// scipy writes unsorted matrices with 32-bit indices, we use 64-bit.
fn check_unsorted_32_bit<B: Backend>() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("data");
    write::<B>(&path, csr(0));

    let (indptr, mut indices, data) = csr_parts(0);
    for i in (0..ROWS).step_by(3) {
        indices[indptr[i] as usize..indptr[i + 1] as usize].reverse();
    }
    let file = B::open_rw(&path).unwrap();
    let group = file.open_group("X").unwrap();
    let dataset = group.open_dataset("indices").unwrap();
    dataset
        .write_array(ArrayView1::from(&indices).into())
        .unwrap();
    drop((dataset, group));
    file.close().unwrap();

    let indices = indices.into_iter().map(|x| x as u64).collect();
    let expected = CsrNonCanonical::from_csr_data(ROWS, COLS, indptr, indices, data)
        .unwrap()
        .into();
    let adata = AnnData::<B>::open(B::open_rw(&path).unwrap()).unwrap();
    check_blocks(&adata, &expected);
    let subset = [(100..450).into(), SelectInfoElem::full()];
    adata.subset(&subset).unwrap();
    check_blocks(&adata, &expected.try_select(&subset).unwrap());
}

#[test]
fn unsorted_32_bit_hdf5() {
    check_unsorted_32_bit::<H5>();
}

#[test]
fn unsorted_32_bit_zarr() {
    check_unsorted_32_bit::<Zarr>();
}
