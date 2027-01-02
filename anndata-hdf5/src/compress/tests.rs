use super::super::{H5, H5File, open_dataset};
use super::*;
use anndata::backend::{Backend, DatasetOp};
use anndata::data::SelectInfoElem;
use hdf5::Extents;
use ndarray::{Array, ArrayD, s};

fn create(file: &H5File, name: &str, shape: &[usize], chunk: &[usize], filter: &str) -> Dataset {
    let shape: Extents = hdf5::SimpleExtents::resizable(shape).into();
    let builder = file.file.new_dataset::<f32>().chunk(chunk);
    let builder = match filter {
        "gzip" => builder.deflate(4),
        "blosc" => builder.blosc_zstd(2, BloscShuffle::Byte),
        "bits" => builder.blosc_zstd(5, BloscShuffle::Bit),
        "lz4" => builder.blosc_lz4(5, BloscShuffle::Byte),
        _ => builder.shuffle().deflate(4),
    };
    builder.shape(shape).create(name).unwrap()
}

fn chunks(dataset: &Dataset) -> Vec<(Vec<u64>, u32, Vec<u8>)> {
    let path = std::path::PathBuf::from(dataset.filename());
    dataset.file().unwrap().flush().unwrap();
    let file = std::fs::read(path).unwrap();
    let mut chunks = Vec::new();
    let visit = |x: hdf5::dataset::ChunkInfoRef<'_>| {
        let start = usize::try_from(x.addr).unwrap();
        let end = start + usize::try_from(x.size).unwrap();
        chunks.push((x.offset.to_vec(), x.filter_mask, file[start..end].to_vec()));
        0
    };
    dataset.chunks_visit(visit).unwrap();
    chunks.sort();
    chunks
}

/// Same bytes as from HDF5.
#[test]
fn test_same_as_hdf5() {
    let dir = tempfile::tempdir().unwrap();
    let file = H5::new(dir.path().join("x.h5")).unwrap();
    let cases: [(&[usize], &[usize]); 6] = [
        (&[100_000], &[16_384]),
        (&[40_000], &[5_000]),
        (&[700, 300], &[128, 128]),
        (&[3_000, 50], &[128, 50]),
        (&[50_000, 1], &[999, 1]),
        (&[90, 40, 30], &[32, 40, 7]),
    ];
    for (i, (shape, chunk)) in cases.into_iter().enumerate() {
        for filter in ["blosc", "bits", "lz4", "gzip", "shuffle"] {
            for is_random in [false, true] {
                let mut x = 1_u32;
                let next = |j: usize| {
                    x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let value = if is_random { x } else { x >> 29 };
                    #[expect(clippy::cast_precision_loss, reason = "any value")]
                    let small = value as f32 + (j / 1_000) as f32;
                    // Random bytes don't get smaller
                    if is_random {
                        f32::from_bits(x & 0xbfff_ffff)
                    } else {
                        small
                    }
                };
                let n = shape.iter().product::<usize>();
                let array: Array<f32, _> = (0..n).map(next).collect();
                let array: ArrayD<f32> = array.into_shape_with_order(shape).unwrap();

                let name = format!("{i} {filter} {is_random}");
                let theirs = create(&file, &format!("{name} theirs"), shape, chunk, filter);
                theirs.write(&array).unwrap();
                let select = vec![SelectInfoElem::full(); shape.len()];
                let mut fortran = Array::zeros(ndarray::ShapeBuilder::f(array.raw_dim()));
                fortran.assign(&array);
                for (order, array) in [("c", array.view()), ("f", fortran.view())] {
                    let name = format!("{name} {order}");
                    create(&file, &name, shape, chunk, filter);
                    let ours = open_dataset(&file.file, &file.state, &name).unwrap();
                    ours.write_array_slice(array.clone().into(), &select)
                        .unwrap();
                    assert_eq!(ours.dataset.read_dyn::<f32>().unwrap(), array, "{name}");
                    // HDF5 leaves out filters that make a chunk larger
                    if !is_random {
                        assert!(chunks(&ours.dataset) == chunks(&theirs), "{name}");
                    }
                }
            }
        }
    }
}

#[test]
fn test_in_order() {
    use std::{cell::RefCell, thread::sleep, time::Duration};

    let slow = |i: usize| sleep(Duration::from_micros(i as u64 * 7919 % 300));
    for n_threads in [1, 2, 3, 16] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(n_threads);
        let run = |n_tasks, bad_task: Option<usize>, bad_write: Option<usize>, panics| {
            let written = RefCell::new(Vec::new());
            let prepare = |i: usize, n_done: &mut usize, buffer: &mut Vec<usize>| {
                slow(i);
                *n_done += 1;
                buffer.clear();
                buffer.push(i);
                assert!(!panics || bad_task != Some(i), "expected");
                (bad_task != Some(i)).then_some(())
            };
            let result = in_order(n_tasks, prepare, |i, buffer: &Vec<usize>| {
                assert_eq!(buffer, &[i]);
                slow(i + 1);
                written.borrow_mut().push(i);
                ensure!(bad_write != Some(i), "full");
                Ok(())
            });
            (result, written.into_inner())
        };
        pool.build_scoped(rayon::ThreadBuilder::run, |pool| {
            pool.install(|| {
                for n in [0, 1, 2, 5, 200] {
                    let (result, written) = run(n, None, None, false);
                    result.unwrap();
                    assert!(written.into_iter().eq(0..n));
                }
                for bad in [0, 1, 50, 199] {
                    let (result, written) = run(200, Some(bad), None, false);
                    assert!(result.is_err());
                    // Others can still be unfinished
                    assert!(written.len() <= bad);
                    assert!(written.iter().copied().eq(0..written.len()));
                    let (result, written) = run(200, None, Some(bad), false);
                    assert!(result.is_err());
                    assert!(written.into_iter().eq(0..=bad));
                }
                // In one of the threads, also in this one
                let result = catch_unwind(AssertUnwindSafe(|| run(200, Some(77), None, true)));
                assert!(result.map_or(true, |x| x.0.is_err()));
            });
        })
        .unwrap();
    }
}

/// Rows that begin and end within chunks, in a dataset that grows.
#[test]
fn test_partial_chunks() {
    let dir = tempfile::tempdir().unwrap();
    let file = H5::new(dir.path().join("x.h5")).unwrap();
    create(&file, "x", &[10, 70], &[128, 32], "blosc");
    let mut dataset = open_dataset(&file.file, &file.state, "x").unwrap();
    #[expect(clippy::cast_precision_loss, reason = "small")]
    let array = Array::from_shape_fn((5_000, 70), |(i, j)| (i * 71 + j) as f32);
    let mut start = 0;
    for end in [700, 1_000, 1_024, 3_333, 3_334, 5_000] {
        // More space than needed, as in `ExtendableDataset`
        dataset.reshape(&(end + 300, 70).into()).unwrap();
        let rows = array.slice(s![start..end, ..]);
        let select: [SelectInfoElem; 2] = [(start..end).into(), SelectInfoElem::full()];
        dataset.write_array_slice(rows.into(), &select).unwrap();
        start = end;
    }
    // Overwrite complete chunks that HDF5 has in memory
    let part = array.slice(s![100..2_000, ..]).mapv(|x| -x);
    let select: [SelectInfoElem; 2] = [(100..2_000).into(), SelectInfoElem::full()];
    dataset
        .write_array_slice(part.view().into(), &select)
        .unwrap();
    dataset.reshape(&(5_000, 70).into()).unwrap();
    let mut expected = array.clone();
    expected.slice_mut(s![100..2_000, ..]).assign(&part);
    assert_eq!(dataset.dataset.read_2d::<f32>().unwrap(), expected);
    file.file.flush().unwrap();
    dataset.reshape(&(5_200, 70).into()).unwrap();
    let read = dataset.dataset.read_2d::<f32>().unwrap();
    assert_eq!(read.slice(s![..5_000, ..]), expected);
    assert!(read.slice(s![5_000.., ..]).iter().all(|x| *x == 0.0));
}
