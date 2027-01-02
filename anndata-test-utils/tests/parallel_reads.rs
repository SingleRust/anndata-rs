//! Reading the same elements from many rayon tasks must not deadlock.
#![allow(
    clippy::unwrap_used,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "test support code"
)]

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::time::Duration;

use anndata::data::{CsrNonCanonical, SelectInfoElem};
use anndata::{
    AnnData, AnnDataOp, ArrayData, AxisArraysOp, Backend, Data, ElemCollectionOp, Selectable,
};
use anndata_hdf5::H5;
use anndata_zarr::Zarr;
use ndarray::Array2;
use polars::prelude::{Column, DataFrame};
use rayon::prelude::*;
use sprs::CsMatI;

const ROWS: usize = 1_000;
const COLS: usize = 400;
const PER_ROW: usize = 200;

/// Several, so that threads steal tasks while others hold a lock.
const ELEMENTS: usize = 4;
const TASKS: usize = 32;
const THREADS: usize = 6;
/// Deadlocks depend on timing.
const ROUNDS: usize = 8;
const TIMEOUT: Duration = Duration::from_secs(30);

fn dense(seed: usize) -> ArrayData {
    Array2::from_shape_fn((ROWS, COLS), |(i, j)| ((i * 31 + j + seed) % 97) as f32).into()
}

fn csr_parts(seed: usize) -> (Vec<u64>, Vec<i32>, Vec<f32>) {
    let indptr = (0..=ROWS).map(|i| (i * PER_ROW) as u64).collect();
    let indices = (0..ROWS * PER_ROW)
        .map(|i| (i % PER_ROW * (COLS / PER_ROW)) as i32)
        .collect();
    let data = (0..ROWS * PER_ROW)
        .map(|i| ((i + seed) % 50) as f32)
        .collect();
    (indptr, indices, data)
}

fn csr(seed: usize) -> ArrayData {
    let (indptr, indices, data) = csr_parts(seed);
    CsMatI::<f32, i32, u64>::new((ROWS, COLS), indptr, indices, data).into()
}

fn unsorted_csr(seed: usize) -> ArrayData {
    let (indptr, indices, data) = csr_parts(seed);
    let mut indices: Vec<u64> = indices.into_iter().map(|x| x as u64).collect();
    indices.swap(0, 1);
    CsrNonCanonical::from_csr_data(ROWS, COLS, indptr, indices, data)
        .unwrap()
        .into()
}

fn data_frame(seed: usize) -> DataFrame {
    let columns = (0..12).map(|j| {
        let values: Vec<f64> = (0..ROWS)
            .map(|i| ((i * 7 + j + seed) % 101) as f64)
            .collect();
        Column::new(j.to_string().into(), values)
    });
    DataFrame::new(ROWS, columns.collect()).unwrap()
}

/// Not consecutive, read in parallel.
fn scattered_rows() -> [SelectInfoElem; 2] {
    let rows: Vec<usize> = (0..ROWS).step_by(100).collect();
    [rows.into(), SelectInfoElem::full()]
}

/// Large enough for parallel reads.
fn block_of_rows() -> [SelectInfoElem; 2] {
    [(50..950).into(), SelectInfoElem::full()]
}

/// Read all elements from many tasks and compare.
fn check<B, T, W, R>(write: W, read: R, expected: Vec<T>)
where
    B: Backend,
    T: PartialEq + Send + Sync + 'static,
    W: Fn(&AnnData<B>, usize),
    R: Fn(&AnnData<B>, usize) -> T + Send + Sync + 'static,
{
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("data");
    let adata = AnnData::<B>::new(&path).unwrap();
    (0..ELEMENTS).for_each(|i| write(&adata, i));
    adata.close().unwrap();

    let (read, expected) = (Arc::new(read), Arc::new(expected));
    for _ in 0..ROUNDS {
        let adata = AnnData::<B>::open(B::open(&path).unwrap()).unwrap();
        let (read, expected) = (read.clone(), expected.clone());
        let (done, is_done) = channel();
        // Not joined, so that a deadlock fails the test.
        let reader = std::thread::spawn(move || {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(THREADS)
                .build()
                .unwrap();
            pool.install(|| {
                (0..TASKS).into_par_iter().for_each(|task| {
                    let i = task % ELEMENTS;
                    assert!(read(&adata, i) == expected[i], "element {i} differs");
                });
            });
            done.send(()).unwrap();
        });
        match is_done.recv_timeout(TIMEOUT) {
            Err(RecvTimeoutError::Timeout) => panic!("deadlock when reading with {}", B::NAME),
            _ => reader.join().unwrap(),
        }
    }
}

fn check_whole<B: Backend>(make: fn(usize) -> ArrayData) {
    check::<B, _, _, _>(
        |adata, i| adata.obsm().unwrap().add(&i.to_string(), make(i)).unwrap(),
        |adata, i| {
            adata
                .obsm()
                .unwrap()
                .get_item(&i.to_string())
                .unwrap()
                .unwrap()
        },
        (0..ELEMENTS).map(make).collect::<Vec<ArrayData>>(),
    );
}

fn check_rows<B: Backend>(make: fn(usize) -> ArrayData, rows: fn() -> [SelectInfoElem; 2]) {
    check::<B, _, _, _>(
        |adata, i| adata.obsm().unwrap().add(&i.to_string(), make(i)).unwrap(),
        move |adata, i| {
            adata
                .obsm()
                .unwrap()
                .get_item_slice(&i.to_string(), rows())
                .unwrap()
                .unwrap()
        },
        (0..ELEMENTS)
            .map(|i| make(i).try_select(&rows()).unwrap())
            .collect::<Vec<ArrayData>>(),
    );
}

fn check_mapping<B: Backend>() {
    let make = |i| {
        let items = [("dense", dense(i)), ("csr", csr(i))];
        Data::Mapping(HashMap::from(items.map(|(k, v)| (k.to_owned(), v.into()))).into())
    };
    check::<B, _, _, _>(
        |adata, i| adata.uns().unwrap().add(&i.to_string(), make(i)).unwrap(),
        |adata, i| {
            adata
                .uns()
                .unwrap()
                .get_item(&i.to_string())
                .unwrap()
                .unwrap()
        },
        (0..ELEMENTS).map(make).collect(),
    );
}

/// `obs` stays in memory, but is locked while selecting.
fn check_obs<B: Backend>() {
    check::<B, _, _, _>(
        |adata, i| {
            if i == 0 {
                adata.set_obs(data_frame(0)).unwrap();
            }
        },
        |adata, _| {
            let obs = adata.get_obs();
            obs.inner().unwrap().select(&scattered_rows()).unwrap()
        },
        vec![data_frame(0).try_select(&scattered_rows()).unwrap(); ELEMENTS],
    );
}

#[test]
fn dense_hdf5() {
    check_whole::<H5>(dense);
}

#[test]
fn dense_zarr() {
    check_whole::<Zarr>(dense);
}

#[test]
fn csr_hdf5() {
    check_whole::<H5>(csr);
}

#[test]
fn csr_zarr() {
    check_whole::<Zarr>(csr);
}

#[test]
fn csr_rows_hdf5() {
    check_rows::<H5>(csr, scattered_rows);
}

#[test]
fn csr_rows_zarr() {
    check_rows::<Zarr>(csr, scattered_rows);
}

#[test]
fn csr_block_hdf5() {
    check_rows::<H5>(csr, block_of_rows);
}

#[test]
fn csr_block_zarr() {
    check_rows::<Zarr>(csr, block_of_rows);
}

#[test]
fn dense_block_hdf5() {
    check_rows::<H5>(dense, block_of_rows);
}

#[test]
fn dense_block_zarr() {
    check_rows::<Zarr>(dense, block_of_rows);
}

#[test]
fn unsorted_csr_hdf5() {
    check_whole::<H5>(unsorted_csr);
}

#[test]
fn unsorted_csr_zarr() {
    check_whole::<Zarr>(unsorted_csr);
}

#[test]
fn mapping_hdf5() {
    check_mapping::<H5>();
}

#[test]
fn mapping_zarr() {
    check_mapping::<Zarr>();
}

#[test]
fn data_frame_hdf5() {
    check_whole::<H5>(|seed| ArrayData::DataFrame(data_frame(seed)));
}

#[test]
fn data_frame_zarr() {
    check_whole::<Zarr>(|seed| ArrayData::DataFrame(data_frame(seed)));
}

#[test]
fn obs_rows_hdf5() {
    check_obs::<H5>();
}

#[test]
fn obs_rows_zarr() {
    check_obs::<Zarr>();
}
