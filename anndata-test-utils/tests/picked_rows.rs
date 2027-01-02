//! Reads from many places match reads of the whole data.
#![allow(clippy::unwrap_used, reason = "test code")]

use anndata::backend::{BackendData, DatasetOp, GroupOp, WriteConfig};
use anndata::data::{ArrayConvert, DynArray, SelectInfoElem};
use anndata::{AnnData, AnnDataOp, ArrayData, ArrayElemOp, AxisArraysOp, Backend, Selectable as _};
use anndata_hdf5::H5;
use anndata_zarr::Zarr;
use ndarray::{Array1, Array2, Axis};
use sprs::{CsMatI, TriMatI};
use std::ops::Range;

const N: usize = 9_000;
/// Unsorted, empty, repeated, overlapping, close and far apart.
const RANGES: [Range<usize>; 8] = [
    8_990..9_000,
    0..1,
    500..500,
    2..700,
    100..5_000,
    5_000..5_001,
    5_003..5_004,
    2..3,
];

fn check_ranges<B: Backend, T, U>(store: &B::Store, name: &str, chunk: usize)
where
    T: BackendData + TryFrom<u8, Error: std::fmt::Debug>,
    U: BackendData + PartialEq,
    DynArray: ArrayConvert<ndarray::ArrayD<U>>,
{
    let numbers = (0..N).map(|i| T::try_from(u8::try_from(i * 7 % 101).unwrap()).unwrap());
    let numbers = Array1::from_iter(numbers);
    let config = WriteConfig {
        block_size: Some(vec![chunk].into()),
        ..Default::default()
    };
    let name = format!("{name} {:?} {:?} {chunk}", T::DTYPE, U::DTYPE);
    let data = store
        .new_array_dataset(&name, numbers.view().into(), config)
        .unwrap();
    let whole: Array1<U> = data.read_array_cast().unwrap();
    // The second read can use what is known from the first
    for _ in 0..3 {
        let picked: Vec<usize> = RANGES.into_iter().flatten().collect();
        let expected = ndarray::ArrayRef::select(&whole, Axis(0), &picked);
        let found = data.read_ranges_cast::<U>(&RANGES).unwrap();
        assert!(found == expected.to_vec(), "{name}");
        let picked = [SelectInfoElem::from(picked)];
        let found: Array1<U> = data.read_array_slice_cast(&picked).unwrap();
        assert!(found == expected, "{name}");
        assert_eq!(data.read_ranges_cast::<U>(&[]).unwrap(), []);
        assert_eq!(data.read_ranges_cast::<U>(&[3..3, 9..9]).unwrap(), []);
        let found = data.read_ranges_cast::<U>(&[7..7, 7..4_000]).unwrap();
        assert_eq!(found, whole.slice(ndarray::s![7..4_000]).to_vec());
    }
}

fn check_types<B: Backend>() {
    let dir = tempfile::tempdir().unwrap();
    let store = B::new(dir.path().join("x")).unwrap();
    for chunk in [1_000, 1_709, 20_000] {
        check_ranges::<B, f32, f32>(&store, "x", chunk);
        check_ranges::<B, f64, f32>(&store, "x", chunk);
        check_ranges::<B, i32, i32>(&store, "x", chunk);
        check_ranges::<B, i32, u64>(&store, "x", chunk);
        check_ranges::<B, i64, i32>(&store, "x", chunk);
        check_ranges::<B, u64, u32>(&store, "x", chunk);
        check_ranges::<B, u8, i64>(&store, "x", chunk);
    }
}

#[test]
fn ranges_match() {
    check_types::<H5>();
    check_types::<Zarr>();
}

fn matrix(rows: usize, cols: usize) -> CsMatI<f32, i32, usize> {
    let mut x = TriMatI::new((rows, cols));
    for i in 0..rows {
        // Some rows are empty
        for j in (0..i * 13 % 11).filter(|_| i % 5 != 2) {
            #[allow(clippy::cast_precision_loss)]
            x.add_triplet(i, (i * 7 + j * 3) % cols, (i * 100 + j) as f32);
        }
    }
    x.to_csr()
}

fn selections(n: usize) -> Vec<SelectInfoElem> {
    vec![
        (0..n).filter(|i| i * i % 7 < 3).collect::<Vec<_>>().into(),
        (0..n).rev().step_by(3).collect::<Vec<_>>().into(),
        vec![n - 1, 5, 5, 6, 7, 0, 5].into(),
        Vec::<usize>::new().into(),
        vec![2].into(),
        SelectInfoElem::from(ndarray::Slice::new(3, None, 4)),
        SelectInfoElem::from(ndarray::Slice::new(3, None, -4)),
        (10..n - 10).into(),
    ]
}

fn check_matrices<B: Backend>() {
    let (n, m) = (3_000, 40);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("x");
    let csr = matrix(n, m);
    let (indptr, indices, data) = csr.clone().into_raw_storage();
    let csr: CsMatI<f32, i32, u64> = CsMatI::new(
        (n, m),
        indptr.into_iter().map(|x| x as u64).collect(),
        indices,
        data,
    );
    let csc = csr.to_csc();
    let dense: Array2<f32> = csr.to_dense();
    let adata = AnnData::<B>::new(&path).unwrap();
    adata.set_x(csr).unwrap();
    adata.obsm().unwrap().add("dense", dense.clone()).unwrap();
    adata.layers().unwrap().add("csc", csc).unwrap();
    adata.close().unwrap();
    let adata = AnnData::<B>::open(B::open(&path).unwrap()).unwrap();
    for rows in selections(n) {
        for cols in [
            SelectInfoElem::full(),
            vec![39, 0, 7].into(),
            (3..20).into(),
        ] {
            let select = [rows.clone(), cols];
            let expected: ArrayData = dense.clone().into();
            let expected: Array2<f32> = expected.try_select(&select).unwrap().try_into().unwrap();
            let x: CsMatI<f32, i32, u64> = adata.x().unwrap().slice(&select).unwrap().unwrap();
            assert_eq!(x.to_dense(), expected);
            let x: Array2<f32> = adata
                .obsm()
                .unwrap()
                .get("dense")
                .unwrap()
                .slice(&select)
                .unwrap()
                .unwrap();
            assert_eq!(x, expected);
        }
        // Columns of CSC
        let cols = [SelectInfoElem::full(), vec![39, 0, 7, 8].into()];
        let x = adata.layers().unwrap().get("csc").unwrap();
        let x: ArrayData = x.slice(&cols).unwrap().unwrap();
        let expected = ndarray::ArrayRef::select(&dense, Axis(1), &[39, 0, 7, 8]);
        let ArrayData::CscMatrix(x) = x else { panic!() };
        let x: CsMatI<f32, i32, u64> = x.try_convert().unwrap();
        assert_eq!(x.to_dense(), expected);
    }
}

#[test]
fn matrices_match() {
    check_matrices::<H5>();
    check_matrices::<Zarr>();
}
