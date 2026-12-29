//! Reads from writable files always give the latest data, through any handle.
#![allow(
    clippy::unwrap_used,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::single_match_else,
    reason = "test support code"
)]

use std::collections::BTreeMap;
use std::ops::Range;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

use anndata::backend::{
    AttributeOp, Backend, Compression, DatasetOp, GroupOp, StoreOp, WriteConfig,
};
use anndata::data::SelectInfoElem;
use anndata_hdf5::{H5, H5Dataset, H5File, H5Group};
use ndarray::{Array1, Array2, Ix1, Ix2};
use rand::{Rng, SeedableRng, rngs::StdRng};

fn config(compression: Option<Compression>, block: &[usize]) -> WriteConfig {
    WriteConfig {
        compression,
        block_size: Some(block.into()),
    }
}

const COMPRESSIONS: [Option<Compression>; 5] = [
    None,
    Some(Compression::Auto),
    Some(Compression::Gzip(2)),
    Some(Compression::Lz4(5)),
    Some(Compression::Zst(9)),
];

fn rows(dataset: &H5Dataset, rows: Range<usize>) -> Vec<i32> {
    dataset
        .read_array_slice::<i32, _, Ix1>(&[SelectInfoElem::from(rows)])
        .unwrap()
        .to_vec()
}

fn all(dataset: &H5Dataset) -> Vec<i32> {
    dataset.read_array::<i32, Ix1>().unwrap().to_vec()
}

fn write(dataset: &H5Dataset, start: usize, data: &[i32]) {
    let rows = [SelectInfoElem::from(start..start + data.len())];
    dataset
        .write_array_slice(Array1::from(data.to_vec()).into(), &rows)
        .unwrap();
}

fn noise(rng: &mut StdRng, n: usize) -> Vec<i32> {
    let range = [10, 1_000, i32::MAX][rng.gen_range(0..3)];
    (0..n).map(|_| rng.gen_range(0..range)).collect()
}

fn create(file: &H5File, name: &str, data: &[i32], config: WriteConfig) {
    let (group, name) = name.rsplit_once('/').unwrap();
    let group = file.open_group(group).unwrap();
    group
        .new_array_dataset(name, Array1::from(data.to_vec()).into(), config)
        .unwrap();
}

/// Random operations through old and new handles, compared with expected values.
fn check_random_operations(path: &Path, seed: u64) {
    const NAMES: [&str; 3] = ["a/x", "a/y", "b/x"];
    let mut rng = StdRng::seed_from_u64(seed);
    let mut file = H5::new(path).unwrap();
    file.new_group("a").unwrap();
    file.new_group("b").unwrap();
    let mut expected = BTreeMap::<&str, Vec<i32>>::new();
    let mut groups: Vec<(&str, H5Group)> = Vec::new();
    let mut open: Vec<(&str, H5Dataset)> = Vec::new();

    for step in 0..600 {
        let name = NAMES[rng.gen_range(0..NAMES.len())];
        let (parent, child) = name.split_once('/').unwrap();
        let Some(data) = expected.get_mut(name) else {
            let n = rng.gen_range(1..60_000);
            let data = noise(&mut rng, n);
            let compression = COMPRESSIONS[rng.gen_range(0..3)];
            let block = rng.gen_range(500..20_000);
            create(&file, name, &data, config(compression, &[block]));
            expected.insert(name, data);
            continue;
        };
        // An open handle, or by name from any group.
        let i = open.iter().position(|x| x.0 == name);
        let reopened;
        let dataset = match i.filter(|_| rng.gen_bool(0.5)) {
            Some(i) => &mut open[i].1,
            None => {
                let group = match groups.iter().position(|x| x.0 == parent) {
                    Some(i) if rng.gen_bool(0.8) => &groups[i].1,
                    _ => {
                        groups.push((parent, file.open_group(parent).unwrap()));
                        &groups.last().unwrap().1
                    }
                };
                reopened = group.open_dataset(child).unwrap();
                open.push((name, reopened));
                &mut open.last_mut().unwrap().1
            }
        };
        let n = data.len();
        match rng.gen_range(0..100) {
            0..45 => {
                for _ in 0..rng.gen_range(1..5) {
                    let start = rng.gen_range(0..n);
                    let end = rng.gen_range(start..=n);
                    assert_eq!(rows(dataset, start..end), data[start..end], "step {step}");
                }
            }
            45..60 => assert_eq!(all(dataset), *data, "step {step}"),
            60..80 => {
                let start = rng.gen_range(0..n);
                let n = rng.gen_range(1..=n - start);
                let new = noise(&mut rng, n);
                write(dataset, start, &new);
                data[start..start + new.len()].copy_from_slice(&new);
            }
            80..88 => {
                let n = rng.gen_range(1..60_000);
                dataset.reshape(&[n].as_slice().into()).unwrap();
                data.resize(n, 0);
            }
            88..94 => {
                // Handles to the old dataset are invalid.
                open.retain(|x| x.0 != name);
                match rng.gen_range(0..2) {
                    0 => file.delete(name).unwrap(),
                    _ => file.open_group(parent).unwrap().delete(child).unwrap(),
                }
                expected.remove(name);
            }
            94..97 => {
                open.clear();
                groups.clear();
            }
            _ => {
                open.clear();
                groups.clear();
                file.close().unwrap();
                file = H5::open_rw(path).unwrap();
            }
        }
    }
    for (name, data) in &expected {
        assert_eq!(all(&file.open_dataset(name).unwrap()), *data);
    }
    drop((open, groups));
    file.close().unwrap();
    let file = H5::open(path).unwrap();
    for (name, data) in &expected {
        assert_eq!(all(&file.open_dataset(name).unwrap()), *data);
    }
}

#[test]
fn reads_follow_random_operations() {
    let dir = tempfile::tempdir().unwrap();
    thread::scope(|scope| {
        for seed in 0..12 {
            let path = dir.path().join(format!("{seed}.h5"));
            scope.spawn(move || check_random_operations(&path, seed));
        }
    });
}

struct SetOnDrop<'a>(&'a AtomicBool);

impl Drop for SetOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// One writer, several readers. Each read must come from a single write.
#[test]
fn reads_during_writes_are_not_mixed_up() {
    const ROWS: usize = 40;
    // Too large for HDF5's cache: written right away.
    const COLS: usize = 10_000;
    const ROUNDS: usize = 200;
    // First item: round. Rest: patterns of different compressed size, so chunks move.
    let patterns: Vec<Array2<i32>> = (1..9)
        .map(|k| {
            Array2::from_shape_fn((ROWS, COLS), |(i, j)| {
                let x = if j < k * 1_237 { i * 7 + j * j * k } else { k };
                x as i32
            })
        })
        .collect();
    let pattern = |round: usize| &patterns[round % patterns.len()];
    let make = |round: usize| {
        let mut data = pattern(round).clone();
        data.column_mut(0).fill(round as i32);
        data
    };

    let dir = tempfile::tempdir().unwrap();
    for (i, compression) in COMPRESSIONS.into_iter().enumerate() {
        let file = H5::new(dir.path().join(format!("{i}.h5"))).unwrap();
        let group = file.new_group("a").unwrap();
        let config = config(compression, &[7, COLS]);
        group
            .new_array_dataset("x", make(0).into(), config.clone())
            .unwrap();

        let is_done = AtomicBool::new(false);
        thread::scope(|scope| {
            for reader in 0..4 {
                let (file, group, is_done) = (&file, &group, &is_done);
                scope.spawn(move || {
                    let mut last = 0;
                    while !is_done.load(Ordering::Relaxed) {
                        let dataset = match reader % 2 {
                            0 => group.open_dataset("x").unwrap(),
                            _ => file.open_dataset("a/x").unwrap(),
                        };
                        let part = if reader < 2 { 0..ROWS } else { 3..ROWS - 4 };
                        let select = [part.clone().into(), SelectInfoElem::full()];
                        let block = dataset.read_array_slice::<i32, _, Ix2>(&select).unwrap();
                        let round = block[[0, 0]] as usize;
                        assert!(round >= last, "went back from {last} to {round}");
                        last = round;
                        for (row, i) in block.outer_iter().zip(part) {
                            let (row, expected) = (row.to_slice().unwrap(), pattern(round).row(i));
                            assert_eq!(row[0] as usize, round, "row {i}");
                            let is_same = row[1..] == expected.to_slice().unwrap()[1..];
                            assert!(is_same, "row {i} of round {round}");
                        }
                    }
                });
            }
            // Stops the readers on a panic too.
            let _done = SetOnDrop(&is_done);
            let dataset = group.open_dataset("x").unwrap();
            for round in 1..ROUNDS {
                dataset.write_array(make(round).into()).unwrap();
                // Uses up freed space.
                if round % 10 == 0 {
                    group
                        .new_array_dataset("other", make(0).into(), config.clone())
                        .unwrap();
                    group.delete("other").unwrap();
                }
            }
        });
        let dataset = group.open_dataset("x").unwrap();
        assert_eq!(dataset.read_array::<i32, Ix2>().unwrap(), make(ROUNDS - 1));
    }
}

#[test]
fn changes_from_outside_are_not_missed() {
    let dir = tempfile::tempdir().unwrap();
    let data: Vec<i32> = (0..50_000).collect();
    let changed: Vec<i32> = data.iter().map(|x| x / 3).collect();
    let make = |name: &str| {
        let file = H5::new(dir.path().join(name)).unwrap();
        file.new_group("a").unwrap();
        create(&file, "a/x", &data, config(COMPRESSIONS[1], &[5_000]));
        let group = file.open_group("a").unwrap();
        let dataset = group.open_dataset("x").unwrap();
        for _ in 0..2 {
            assert_eq!(rows(&dataset, 100..200), data[100..200]);
        }
        (file, group, dataset)
    };
    let check = |group: &H5Group, dataset: &H5Dataset| {
        for _ in 0..2 {
            assert_eq!(rows(dataset, 100..200), changed[100..200]);
            assert_eq!(all(dataset), changed);
            let dataset = group.open_dataset("x").unwrap();
            assert_eq!(rows(&dataset, 100..200), changed[100..200]);
        }
    };

    let (_file, group, dataset) = make("dataset.h5");
    let raw: hdf5::Dataset = (*dataset).clone();
    check_unchanged(&dataset, &data);
    raw.write(&changed).unwrap();
    check(&group, &dataset);

    let (_file, group, dataset) = make("group.h5");
    let raw = hdf5::Group::dataset(&group, "x").unwrap();
    check_unchanged(&dataset, &data);
    raw.write(&changed).unwrap();
    check(&group, &dataset);

    let (file, group, dataset) = make("file.h5");
    let raw = hdf5::Group::dataset(&file, "a/x").unwrap();
    check_unchanged(&dataset, &data);
    raw.write(&changed).unwrap();
    check(&group, &dataset);
    // Still applies to new handles, after the old ones are gone.
    let raw: hdf5::File = (*file).clone();
    drop((file, group, dataset));
    // Opening a file drops the state of unused ones.
    H5::new(dir.path().join("other.h5")).unwrap();
    let file = H5::open_rw(dir.path().join("file.h5")).unwrap();
    let dataset = file.open_dataset("a/x").unwrap();
    for _ in 0..2 {
        assert_eq!(rows(&dataset, 100..200), changed[100..200]);
    }
    raw.dataset("a/x").unwrap().write(&data).unwrap();
    check_unchanged(&dataset, &data);
}

fn check_unchanged(dataset: &H5Dataset, data: &[i32]) {
    for _ in 0..2 {
        assert_eq!(rows(dataset, 100..200), data[100..200]);
        assert_eq!(all(dataset), data);
    }
}

/// Names moved through an HDF5 handle.
#[test]
fn names_changed_from_outside_are_not_missed() {
    let dir = tempfile::tempdir().unwrap();
    let file = H5::new(dir.path().join("x.h5")).unwrap();
    file.new_group("a").unwrap();
    let (x, y): (Vec<i32>, Vec<i32>) = ((0..50_000).collect(), (7..50_007).collect());
    create(&file, "a/x", &x, config(None, &[5_000]));
    create(&file, "a/y", &y, config(None, &[5_000]));
    let group = file.open_group("a").unwrap();
    let read = |name| rows(&group.open_dataset(name).unwrap(), 5..9);
    for _ in 0..2 {
        assert_eq!((read("x"), read("y")), (x[5..9].into(), y[5..9].into()));
    }
    for (from, to) in [("x", "z"), ("y", "x"), ("z", "y")] {
        group.relink(from, to).unwrap();
    }
    for _ in 0..2 {
        assert_eq!((read("x"), read("y")), (y[5..9].into(), x[5..9].into()));
    }
}

/// Cached handles must not block freeing space or closing the file.
#[test]
fn nothing_is_held_on_to() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("x.h5");
    let data = noise(&mut StdRng::seed_from_u64(0), 500_000);
    let file = H5::new(&path).unwrap();
    file.new_group("a").unwrap();
    let mut groups = Vec::new();
    let mut sizes = Vec::new();
    for i in 0..6 {
        create(&file, "a/x", &data, config(None, &[10_000]));
        let group = file.open_group("a").unwrap();
        // Never used again, so it misses the deletion.
        let unused = file.open_group("a").unwrap();
        for _ in 0..2 {
            assert_eq!(rows(&group.open_dataset("x").unwrap(), 5..50), data[5..50]);
            assert_eq!(rows(&unused.open_dataset("x").unwrap(), 5..50), data[5..50]);
        }
        match i % 2 {
            0 => file.delete("/a/x").unwrap(),
            _ => group.store().unwrap().delete("a/x").unwrap(),
        }
        assert!(group.open_dataset("x").is_err());
        sizes.push(std::fs::metadata(&path).unwrap().len());
        groups.push((group, unused));
    }
    let expected = sizes[0] + sizes[0] / 10;
    assert!(sizes.iter().all(|x| *x < expected), "{sizes:?}");

    create(&file, "a/x", &data, config(None, &[10_000]));
    let group = file.open_group("a").unwrap();
    for _ in 0..2 {
        assert_eq!(rows(&group.open_dataset("x").unwrap(), 5..50), data[5..50]);
    }
    drop((group, groups));
    file.close().unwrap();
    // Fails if the file is still open.
    drop(H5::new(&path).unwrap());
}

/// Datasets behind external links belong to another file.
#[test]
fn external_links_are_followed() {
    let dir = tempfile::tempdir().unwrap();
    let (main, other) = (dir.path().join("main.h5"), dir.path().join("other.h5"));
    let data: Vec<i32> = (0..50_000).collect();
    let changed: Vec<i32> = data.iter().map(|x| x * 2).collect();
    let file = H5::new(&other).unwrap();
    file.new_group("a").unwrap();
    create(&file, "a/x", &data, config(None, &[5_000]));

    let raw = hdf5::File::create(&main).unwrap();
    raw.link_external("other.h5", "/a", "a").unwrap();
    raw.close().unwrap();
    let linking = H5::open_rw(&main).unwrap();
    let linked = linking.open_group("a").unwrap();
    let group = file.open_group("a").unwrap();
    for (writer, reader) in [(&group, &linked), (&linked, &group)] {
        writer.open_dataset("x").unwrap();
        write(&writer.open_dataset("x").unwrap(), 0, &data);
        for _ in 0..2 {
            assert_eq!(rows(&reader.open_dataset("x").unwrap(), 5..50), data[5..50]);
        }
        write(&writer.open_dataset("x").unwrap(), 0, &changed);
        for _ in 0..2 {
            let dataset = reader.open_dataset("x").unwrap();
            assert_eq!(rows(&dataset, 5..50), changed[5..50]);
        }
        writer.delete("x").unwrap();
        assert!(reader.open_dataset("x").is_err());
        create(&file, "a/x", &changed, config(None, &[5_000]));
        assert_eq!(all(&reader.open_dataset("x").unwrap()), changed);
    }
}
