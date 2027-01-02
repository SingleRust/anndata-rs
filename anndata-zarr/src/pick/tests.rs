use crate::{
    Zarr,
    remote::tests::{LAYOUTS, check, create, random_case, random_selection, set},
};
use anndata::{
    Backend,
    backend::{DatasetOp, GroupOp},
    data::SelectInfoElem,
};
use anyhow::Result;
use ndarray::{Array1, ArrayD, Axis};
use ndarray_rand::rand::{Rng, SeedableRng, rngs::StdRng};
use std::ops::Range;

fn random_ranges(rng: &mut StdRng, size: usize) -> Vec<Range<usize>> {
    let n = rng.random_range(0..30);
    let ranges = (0..n).map(|_| {
        let start = rng.random_range(0..=size);
        start..rng.random_range(start..=size.min(start + size.div_ceil(5)))
    });
    ranges.collect()
}

/// All layouts: axes in any order, repeated, with steps.
#[test]
fn test_local_selections() -> Result<()> {
    for (seed, layout) in LAYOUTS.into_iter().enumerate() {
        let mut rng = StdRng::seed_from_u64(100 + seed as u64);
        for _ in 0..12 {
            let dir = tempfile::tempdir()?;
            let store = Zarr::new(dir.path().join("x"))?;
            let array = random_case(&mut rng, layout, &store, layout);
            for _ in 0..25 {
                let shape = array.shape().iter();
                let selection: Vec<_> = shape.map(|n| random_selection(&mut rng, *n)).collect();
                check(&store, layout, &array, &selection);
            }
            if array.ndim() > 1 {
                let dataset = store.open_dataset(layout)?;
                assert!(dataset.read_ranges_cast::<i32>(&[0..1, 0..1]).is_err());
                continue;
            }
            let dataset = store.open_dataset(layout)?;
            for _ in 0..25 {
                let ranges = random_ranges(&mut rng, array.len());
                let picked: Vec<usize> = ranges.iter().cloned().flatten().collect();
                let expected = array.select(Axis(0), &picked);
                let found = dataset.read_ranges_cast::<i32>(&ranges)?;
                assert_eq!(found, expected.iter().copied().collect::<Vec<_>>());
                let found = dataset.read_ranges_cast::<f64>(&ranges)?;
                let expected = expected.iter().map(|x| f64::from(*x));
                assert_eq!(found, expected.collect::<Vec<_>>());
            }
            let n = array.len();
            assert!(dataset.read_ranges_cast::<i32>(&[0..1, n..n + 1]).is_err());
        }
    }
    Ok(())
}

/// An error or wrong values, but no crash.
#[test]
fn test_damaged_chunks() -> Result<()> {
    let mut rng = StdRng::seed_from_u64(0);
    for (layout, chunk) in [
        ("shards", "c/0"),
        ("shards_blosc", "c/0"),
        ("chunks", "c/0"),
        ("v2", "0"),
        ("v2_blosc", "0"),
        ("v2_raw", "0"),
    ] {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("x");
        let store = Zarr::new(&path)?;
        let array = ArrayD::from_shape_fn(vec![1000], |x| i32::try_from(x[0] % 97).unwrap());
        create(&store, layout, layout, &array, &[1000], &[1000]);
        let path = path.join(layout).join(chunk);
        let whole = std::fs::read(&path)?;
        let read = || -> Result<ArrayD<i32>> { store.open_dataset(layout)?.read_array() };
        let part = || -> Result<ArrayD<i32>> {
            store
                .open_dataset(layout)?
                .read_array_slice(&[SelectInfoElem::from(300..700)])
        };
        assert_eq!(read()?, array, "{layout}");
        assert_eq!(part()?, array.slice(ndarray::s![300..700]).into_dyn());
        for len in [0, 1, 15, whole.len() / 2, whole.len() - 1] {
            std::fs::write(&path, &whole[..len])?;
            assert!(read().is_err(), "{layout}, {len} bytes");
            assert!(part().is_err(), "{layout}, {len} bytes");
        }
        for _ in 0..300 {
            let mut data = whole.clone();
            for _ in 0..rng.random_range(1..4) {
                let i = rng.random_range(0..data.len());
                data[i] = rng.random();
            }
            std::fs::write(&path, data)?;
            assert!(read().is_ok_and(|x| x.len() == 1000) || layout != "v2_raw");
            let _ = part();
        }
    }
    Ok(())
}

/// Missing chunks and missing shards.
#[test]
fn test_fill_value() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let store = Zarr::new(dir.path().join("x"))?;
    for (name, shard) in [("shards", 6), ("chunks", 2)] {
        let bytes = r#"{"name": "bytes", "configuration": {"endian": "little"}}"#;
        let codecs = if name == "shards" {
            format!(
                r#"{{"name": "sharding_indexed", "configuration": {{"chunk_shape": [2],
                "codecs": [{bytes}], "index_codecs": [{bytes}], "index_location": "end"}}}}"#
            )
        } else {
            bytes.to_string()
        };
        let text = format!(
            r#"{{"zarr_format": 3, "node_type": "array", "shape": [20], "data_type": "int32",
            "chunk_grid": {{"name": "regular", "configuration": {{"chunk_shape": [{shard}]}}}},
            "chunk_key_encoding": {{"name": "default", "configuration": {{"separator": "/"}}}},
            "fill_value": 5, "codecs": [{codecs}], "attributes": {{}}}}"#
        );
        set(&store, &format!("{name}/zarr.json"), &text.parse()?);
        let dataset = store.open_dataset(name)?;
        let part = [SelectInfoElem::from(9..11)];
        dataset.write_array_slice(Array1::from(vec![1, 2]).view().into(), &part)?;
        let mut expected = ArrayD::from_elem(vec![20], 5);
        expected[[9]] = 1;
        expected[[10]] = 2;
        for selection in [
            SelectInfoElem::full(),
            vec![10, 9, 19, 0].into(),
            (8..12).into(),
        ] {
            check(&store, name, &expected, &[selection]);
        }
        let found = dataset.read_ranges_cast::<i64>(&[8..12, 0..1])?;
        assert_eq!(found, [5, 1, 2, 5, 5]);
    }
    Ok(())
}

/// Chunks of different sizes are read some other way.
#[test]
fn test_other_grids() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let store = Zarr::new(dir.path().join("x"))?;
    let array = ArrayD::from_shape_fn(vec![6, 5], |x| i32::try_from(x[0] * 5 + x[1]).unwrap());
    for (i, grid) in [
        r#"{"name": "rectangular", "configuration": {"chunk_shape": [[2, 1, 3], 5]}}"#,
        r#"{"name": "rectilinear", "configuration": {"kind": "inline",
            "chunk_shapes": [[2, 1, 3], 5]}}"#,
        r#"{"name": "zarrs.regular_bounded", "configuration": {"chunk_shape": [4, 3]}}"#,
        r#"{"name": "regular", "configuration": {"chunk_shape": [4, 3]}}"#,
    ]
    .into_iter()
    .enumerate()
    {
        let name = format!("x{i}");
        let text = format!(
            r#"{{"zarr_format": 3, "node_type": "array", "shape": [6, 5],
            "data_type": "int32", "chunk_grid": {grid}, "fill_value": 0, "attributes": {{}},
            "chunk_key_encoding": {{"name": "default", "configuration": {{"separator": "/"}}}},
            "codecs": [{{"name": "bytes", "configuration": {{"endian": "little"}}}}]}}"#
        );
        set(&store, &format!("{name}/zarr.json"), &text.parse()?);
        let dataset = store.open_dataset(&name)?;
        let full = [SelectInfoElem::full(), SelectInfoElem::full()];
        dataset.write_array_slice(array.view().into(), &full)?;
        for rows in [vec![5, 0, 2, 3], vec![1, 4], vec![0, 2, 5]] {
            check(&store, &name, &array, &[rows.into(), vec![4, 0, 3].into()]);
        }
    }
    Ok(())
}

#[test]
fn test_other_types() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let store = Zarr::new(dir.path().join("x"))?;
    let config = || anndata::backend::WriteConfig {
        block_size: Some(vec![7].into()),
        ..Default::default()
    };
    let texts = Array1::from_iter((0..60).map(|i| "ü".repeat(i % 5)));
    let flags = Array1::from_iter((0..60).map(|i| i % 3 == 0));
    let texts_in_file = store.new_array_dataset("texts", texts.view().into(), config())?;
    let flags_in_file = store.new_array_dataset("flags", flags.view().into(), config())?;
    let picked = [59, 3, 3, 40, 41, 42, 0];
    let ranges = [59..60, 3..4, 5..5, 3..4, 40..43, 0..1];
    let selection = [SelectInfoElem::from(picked.to_vec())];
    let expected = texts.select(Axis(0), &picked);
    let found: Array1<String> = texts_in_file.read_array_slice(&selection)?;
    assert_eq!(found, expected);
    let found = texts_in_file.read_ranges_cast::<String>(&ranges)?;
    assert_eq!(found, expected.to_vec());
    let expected = flags.select(Axis(0), &picked);
    let found: Array1<bool> = flags_in_file.read_array_slice(&selection)?;
    assert_eq!(found, expected);
    let found = flags_in_file.read_ranges_cast::<bool>(&ranges)?;
    assert_eq!(found, expected.to_vec());
    assert!(texts_in_file.read_ranges_cast::<i32>(&ranges).is_err());
    Ok(())
}
