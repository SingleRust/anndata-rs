//! Writing in blocks gives the same matrix as writing at once, in few files.
use anndata::backend::{DatasetOp, GroupOp};
use anndata::data::SelectInfoElem;
use anndata::data::array::utils::ExtendableDataset;
use anndata::{AnnData, AnnDataOp, ArrayData, ArrayElemOp, Backend};
use anndata_hdf5::H5;
use anndata_zarr::Zarr;
use ndarray::{Array2, ArrayView1, s};
use sprs::CsMatI;
use std::path::Path;

/// Items per zarr chunk.
const CHUNK: usize = 262_144;

fn files(path: &Path) -> (usize, u64) {
    let (mut count, mut bytes) = (0, 0);
    for entry in std::fs::read_dir(path).unwrap() {
        let entry = entry.unwrap();
        let (n, size) = match entry.metadata().unwrap() {
            x if x.is_dir() => files(&entry.path()),
            x => (usize::from(entry.file_name() != "zarr.json"), x.len()),
        };
        count += n;
        bytes += size;
    }
    (count, bytes)
}

fn check_1d<B: Backend>() {
    let sizes: [&[usize]; 9] = [
        &[],
        &[0, 0],
        &[0, 7, 0, 3],
        &[CHUNK],
        &[CHUNK - 1, 1],
        &[CHUNK - 1, 2],
        &[1, CHUNK],
        &[100_000; 7],
        &[5, 2 * CHUNK + 5, CHUNK - 10, 1],
    ];
    for sizes in sizes {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x");
        let n: usize = sizes.iter().sum();
        let all: Vec<i32> = (0..n as i32).collect();
        let store = B::new(&path).unwrap();
        let group = store.new_group("group").unwrap();
        let mut data =
            ExtendableDataset::<B, i32>::with_capacity(&group, "x", 1000.into()).unwrap();
        let mut start = 0;
        for size in sizes {
            let block = ArrayView1::from(&all[start..start + size]);
            data.extend(0, block).unwrap();
            start += size;
        }
        let data = data.finish().unwrap();
        assert_eq!(data.shape().as_ref(), [n]);
        assert_eq!(
            data.read_array::<i32, _>().unwrap(),
            ArrayView1::from(&all),
            "{sizes:?}"
        );
        let data = group.open_dataset("x").unwrap();
        assert_eq!(
            data.read_array::<i32, _>().unwrap(),
            ArrayView1::from(&all),
            "{sizes:?}"
        );
        if B::NAME == "zarr" {
            let (count, bytes) = files(&path);
            assert_eq!(count, n.div_ceil(CHUNK), "{sizes:?}");
            let stored = if n < CHUNK { n } else { count * CHUNK };
            assert!(
                bytes < stored as u64 * 4 + 5_000,
                "{bytes} bytes for {sizes:?}"
            );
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

    for size in [1, 90, 1_000, 1_500, 5_000] {
        // Single rows are slow
        let rows = if size == 1 { 300 } else { rows };
        let blocks = || (0..rows).step_by(size).map(|i| i..(i + size).min(rows));

        let adata = AnnData::<B>::new(&path).unwrap();
        let block = |x: std::ops::Range<usize>| sparse.slice_outer(x).to_owned();
        adata.set_x_from_iter(blocks().map(block)).unwrap();
        adata.close().unwrap();
        let adata = AnnData::<B>::open(B::open(&path).unwrap()).unwrap();
        let x: CsMatI<f32, i32, u64> = adata.x().get().unwrap().unwrap();
        assert_eq!(
            x,
            sparse.slice_outer(0..rows).to_owned(),
            "blocks of {size}"
        );
        adata.close().unwrap();

        let adata = AnnData::<B>::new(&path).unwrap();
        let block = |x: std::ops::Range<usize>| dense.slice(s![x, ..]).to_owned();
        adata.set_x_from_iter(blocks().map(block)).unwrap();
        adata.close().unwrap();
        let adata = AnnData::<B>::open(B::open(&path).unwrap()).unwrap();
        let x: Array2<f32> = adata.x().get().unwrap().unwrap();
        assert_eq!(x, dense.slice(s![..rows, ..]), "blocks of {size}");
        let part: ArrayData = adata
            .x()
            .slice([SelectInfoElem::from(10..20), (5..600).into()])
            .unwrap()
            .unwrap();
        assert_eq!(part, dense.slice(s![10..20, 5..600]).to_owned().into());
        adata.close().unwrap();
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
