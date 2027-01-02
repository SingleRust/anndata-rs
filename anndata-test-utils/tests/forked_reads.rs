//! Reads in forked processes, such as `PyTorch` workers, which have no threads.
//!
//! Only one test here: other test threads could hold a lock during the fork.
#![cfg(target_os = "linux")]
#![allow(
    clippy::unwrap_used,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    reason = "test code with small numbers"
)]
#![allow(clippy::manual_assert_eq, reason = "too long to print")]

use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anndata::backend::{GroupOp, StoreOp};
use anndata::data::SelectInfoElem;
use anndata::{
    AnnData, AnnDataOp, AnnDataSet, ArrayData, AxisArraysOp, Backend, ElemCollectionOp, Selectable,
};
use anndata_hdf5::H5;
use anndata_zarr::Zarr;
use itertools::Itertools;
use ndarray::Array2;
use polars::prelude::{Column, DataFrame};
use sprs::CsMatI;

const ROWS: usize = 2_000;
const COLS: usize = 300;
const TIMEOUT: Duration = Duration::from_secs(30);

fn block() -> [SelectInfoElem; 2] {
    [(100..1_900).into(), SelectInfoElem::full()]
}

fn read<B: Backend>(adata: &AnnData<B>) -> Vec<ArrayData> {
    let names = adata.obsm().unwrap().keys().unwrap().into_iter().sorted();
    let arrays = names.flat_map(|name| {
        let whole = adata.obsm().unwrap().get_item(&name).unwrap().unwrap();
        let part = adata
            .obsm()
            .unwrap()
            .get_item_slice(&name, block())
            .unwrap();
        [whole, part.unwrap()]
    });
    let obs = adata.get_obs().inner().unwrap().select(&block()).unwrap();
    let uns: DataFrame = adata.uns().unwrap().get_item("frame").unwrap().unwrap();
    let frames = [adata.read_obs().unwrap(), obs, uns];
    arrays.chain(frames.map(ArrayData::from)).collect()
}

fn read_set<B: Backend>(set: &AnnDataSet<B>) -> Vec<ArrayData> {
    let stacked = set.adatas().inner().unwrap();
    let x = stacked.get_x().unwrap();
    let rows: Vec<usize> = (0..2 * ROWS).step_by(7).rev().collect();
    let select = [SelectInfoElem::from(rows), SelectInfoElem::full()];
    vec![
        x.data().unwrap(),
        x.par_data().unwrap(),
        x.par_select(&select).unwrap(),
        x.select(&select).unwrap(),
        stacked.get_obs().data().unwrap().into(),
        stacked.get_obs().select(&block()).unwrap().into(),
        stacked.get_obs().select(&select).unwrap().into(),
        set.read_obs().unwrap().into(),
    ]
}

fn dense(seed: usize) -> ArrayData {
    Array2::from_shape_fn((ROWS, COLS), |(i, j)| (i * 31 + j + seed) as f32).into()
}

fn frame() -> DataFrame {
    let numbers = Column::new("numbers".into(), (0..ROWS as i64).collect::<Vec<_>>());
    let words = (0..ROWS).map(|i| format!("word {i}")).collect::<Vec<_>>();
    DataFrame::new(ROWS, vec![numbers, Column::new("words".into(), words)]).unwrap()
}

fn create<B: Backend>(path: &Path) {
    let adata = AnnData::<B>::new(path).unwrap();
    let csr = CsMatI::<f32, i32, u64>::new(
        (ROWS, COLS),
        (0..=ROWS).map(|i| (i * COLS) as u64).collect(),
        (0..ROWS * COLS).map(|i| (i % COLS) as i32).collect(),
        (0..ROWS * COLS).map(|i| i as f32).collect(),
    );
    adata.set_x(dense(7)).unwrap();
    adata.set_obs(frame()).unwrap();
    adata.obsm().unwrap().add("dense", dense(0)).unwrap();
    adata.obsm().unwrap().add("csr", csr).unwrap();
    adata.uns().unwrap().add("frame", frame()).unwrap();
    adata.close().unwrap();
}

fn in_fork(name: &str, check: impl FnOnce() -> bool) {
    // SAFETY: the child exits below.
    let child = unsafe { libc::fork() };
    assert!(child >= 0, "failed to fork");
    if child == 0 {
        let is_ok = catch_unwind(AssertUnwindSafe(check));
        // SAFETY: ends the process.
        unsafe { libc::_exit(i32::from(!is_ok.unwrap_or(false))) }
    }

    let start = Instant::now();
    let mut status = 0;
    // SAFETY: `child` was started above, not waited for yet.
    while unsafe { libc::waitpid(child, &raw mut status, libc::WNOHANG) } == 0 {
        if start.elapsed() > TIMEOUT {
            // SAFETY: as above.
            unsafe {
                libc::kill(child, libc::SIGKILL);
                libc::waitpid(child, &raw mut status, 0);
            }
            panic!("{name}: the forked process hangs");
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(status, 0, "{name}: the forked process read something else");
}

type Open<B> = fn(PathBuf) -> anyhow::Result<<B as Backend>::Store>;

fn check_opening<B: Backend>(dir: &Path) {
    let path = dir.join("data");
    create::<B>(&path);
    let modes: [(&str, Open<B>); 2] = [("r", B::open), ("r+", B::open_rw)];
    let expected = read(&AnnData::<B>::open(B::open(&path).unwrap()).unwrap());
    let bytes = || std::fs::read(&path).ok();
    let before = bytes();

    let read_new = |open: Open<B>| {
        // Also closes it.
        read(&AnnData::<B>::open(open(path.clone()).unwrap()).unwrap()) == expected
    };
    for (mode, open) in modes {
        in_fork(&format!("{mode}, not open"), || read_new(open));
        for (other, open_other) in modes {
            // Not possible in HDF5, forked or not.
            let is_possible = B::NAME != "hdf5" || (mode, other) != ("r", "r+");
            let name = format!("{mode}, then {other}");
            let adata = AnnData::<B>::open(open(path.clone()).unwrap()).unwrap();
            // Second round: threads are already running.
            for _ in 0..2 {
                in_fork(&name, || read(&adata) == expected);
                if is_possible {
                    in_fork(&name, || read_new(open_other));
                }
                assert!(read(&adata) == expected);
            }
        }
    }

    let paths = [dir.join("first"), dir.join("second")];
    for x in &paths {
        create::<B>(x);
    }
    let adatas = paths.iter().enumerate().map(|(i, x)| {
        let adata = AnnData::<B>::open(B::open(x).unwrap()).unwrap();
        (i.to_string(), adata)
    });
    let path = dir.join("set");
    let set = AnnDataSet::<B>::new(adatas, &path, "file", true).unwrap();
    set.close().unwrap();
    let open_set = |open: Open<B>| {
        AnnDataSet::<B>::open(
            open(path.clone()).unwrap(),
            None::<Result<HashMap<_, _>, PathBuf>>,
        )
        .unwrap()
    };
    let expected_set = read_set(&open_set(B::open));
    for (mode, open) in modes {
        in_fork(&format!("set {mode}, not open"), || {
            read_set(&open_set(open)) == expected_set
        });
        let set = open_set(open);
        assert!(read_set(&set) == expected_set);
        in_fork(&format!("set {mode}"), || read_set(&set) == expected_set);
        in_fork(&format!("set {mode}, twice"), || {
            read_set(&open_set(open)) == expected_set
        });
    }
    assert!(before == bytes(), "the file changed");
}

/// Only the parent may write to a changed file.
fn check_changed_file(path: &Path) {
    let part = |data: ArrayData| data.try_select(&block()).unwrap();
    let bytes = || std::fs::read(path).unwrap();
    create::<H5>(path);
    let adata = AnnData::<H5>::open(H5::open_rw(path).unwrap()).unwrap();
    let mut expected = read(&adata);
    for (seed, name) in [(1, "new"), (2, "other")] {
        adata.obsm().unwrap().add(name, dense(seed)).unwrap();
        // Skip the data frames.
        let end = expected.len() - 3;
        expected.splice(end..end, [dense(seed), part(dense(seed))]);
        let before = bytes();
        in_fork("changed", || read(&adata) == expected);
        for open in [H5::open, H5::open_rw] {
            in_fork("changed, then opened", || {
                let error = open(path).err().unwrap().to_string();
                error.contains("in a forked process") && read(&adata) == expected
            });
        }
        assert!(before == bytes(), "the file changed");
        // Locations are cached from here on.
        assert!(read(&adata) == expected);
    }
    adata.close().unwrap();

    let read_new = || read(&AnnData::<H5>::open(H5::open(path).unwrap()).unwrap()) == expected;
    in_fork("saved", read_new);
    assert!(read_new());

    let path = path.with_extension("unsaved");
    let bytes = || std::fs::read(&path).unwrap();
    let file = H5::new(&path).unwrap();
    file.new_group("group").unwrap();
    let before = bytes();
    in_fork("unsaved", || {
        let is_same = file.exists("group").unwrap() && H5::open(&path).is_err();
        StoreOp::close(file.clone()).unwrap();
        is_same
    });
    assert!(before == bytes(), "the file changed");
    StoreOp::close(file).unwrap();
    assert!(before != bytes(), "nothing was unsaved");
    assert!(H5::open(&path).unwrap().exists("group").unwrap());
}

#[test]
fn reads_in_a_forked_process() {
    let dir = tempfile::tempdir().unwrap();
    let new_dir = |name: &str| {
        let dir = dir.path().join(name);
        std::fs::create_dir(&dir).unwrap();
        dir
    };
    check_opening::<H5>(&new_dir("hdf5"));
    check_opening::<Zarr>(&new_dir("zarr"));
    check_changed_file(&dir.path().join("changed"));
}
