#![allow(clippy::cast_possible_truncation, reason = "64-bit only")]

use anndata::concat::{JoinType, concat};
use anndata::data::SelectInfoElem;
use anndata::reader::MMReader;
use anndata::{AnnData, AnnDataOp, ArrayData, ArrayElemOp, AxisArraysOp, Backend, Selectable};
use anndata_hdf5::H5;
use anndata_test_utils as utils;
use anndata_test_utils::with_tmp_dir;
use anndata_zarr::Zarr;
use anyhow::Context as _;
use itertools::Itertools as _;
use sprs::{CsMatI, TriMatI};
use std::path::Path;

#[test]
fn test_basic() {
    utils::test_basic::<H5>();
    utils::test_basic::<Zarr>();
}

#[test]
fn test_complex_dataframe() {
    let input = "tests/data/sample.h5ad";
    with_tmp_dir(|dir| {
        let file = dir.join("test.h5");
        let adata = AnnData::<H5>::open(H5::open(input).unwrap()).unwrap();
        adata.write::<H5, _>(file, None, None).unwrap();
    });

    with_tmp_dir(|dir| {
        let file = dir.join("test.zarr");
        let adata = AnnData::<H5>::open(H5::open(input).unwrap()).unwrap();
        adata.write::<Zarr, _>(file, None, None).unwrap();
    });
}

fn read_mtx<B: Backend>(dir: &Path, content: &str, sorted: bool) -> anyhow::Result<ArrayData> {
    let mtx = dir.join("x.mtx");
    std::fs::write(&mtx, format!("%%MatrixMarket matrix coordinate {content}"))?;
    let adata = AnnData::<B>::new(dir.join("x"))?;
    let reader = MMReader::from_path(&mtx)?;
    let reader = if sorted { reader.is_sorted() } else { reader };
    reader.finish(&adata)?;
    adata.x()?.read()?.context("no `X`")
}

/// Both read paths, including empty (incl. trailing) rows, symmetric and empty matrices.
#[test]
fn test_read_mtx() {
    fn test<B: Backend>() {
        type Csr<T> = CsMatI<T, i32, u64>;
        with_tmp_dir(|dir| {
            for sorted in [false, true] {
                let read = |content: &str| read_mtx::<B>(&dir, content, sorted).unwrap();
                let x = read("pattern general\n4 4 3\n1 2\n1 4\n3 1\n");
                let expected = Csr::new((4, 4), vec![0, 2, 2, 3, 3], vec![1, 3, 0], vec![1.0; 3]);
                assert_eq!(Csr::<f64>::try_from(x).unwrap(), expected);

                // Stays an integer, and duplicates are summed.
                let x = read("integer general\n2 3 4\n1 3 5\n2 1 7\n2 1 1\n2 2 -2\n");
                let expected = Csr::new((2, 3), vec![0, 1, 3], vec![2, 0, 1], vec![5, 8, -2]);
                assert_eq!(Csr::<i64>::try_from(x).unwrap(), expected);

                let x = read("real symmetric\n3 3 2\n2 2 0.5\n3 1 2\n");
                let expected = Csr::new((3, 3), vec![0, 1, 2, 3], vec![2, 1, 0], vec![2., 0.5, 2.]);
                assert_eq!(Csr::<f64>::try_from(x).unwrap(), expected);

                for (rows, cols) in [(0, 0), (0, 3), (3, 0), (4000, 2)] {
                    let x = read(&format!("real general\n{rows} {cols} 0\n"));
                    let expected = Csr::zero((rows, cols)).to_csr();
                    assert_eq!(Csr::<f64>::try_from(x).unwrap(), expected);
                }

                for bad in ["real general\n", "real general\n2 2 2\n1 1 1.0\n"] {
                    assert!(read_mtx::<B>(&dir, bad, sorted).is_err(), "{bad}");
                }
            }
            let unsorted = "real general\n9000 1 2\n9000 1 1\n1 1 1\n";
            assert!(read_mtx::<B>(&dir, unsorted, false).is_ok());
            assert!(read_mtx::<B>(&dir, unsorted, true).is_err());
        });
    }
    test::<H5>();
    test::<Zarr>();
}

/// Longer than the text and the rows that are read at once.
#[test]
fn test_read_long_mtx() {
    let (rows, cols) = (30_000, 500);
    let entries: Vec<_> = (0..rows)
        .filter(|row| !(7000..9500).contains(row) && row % 7 != 0)
        .flat_map(|row| {
            (0..40).map(move |i| {
                (
                    row,
                    (row + i * 11) % cols,
                    f64::from(u32::try_from(row * i).unwrap()) / 8.,
                )
            })
        })
        .collect();
    let mut expected = TriMatI::<f64, i32>::new((rows, cols));
    for (row, col, value) in &entries {
        expected.add_triplet(*row, *col, *value);
    }
    let expected: CsMatI<f64, i32, u64> = expected.to_csr();
    let content = |by_column: bool| {
        let mut entries = entries.clone();
        if by_column {
            entries.sort_by_key(|x| (x.1, x.0));
        }
        let lines = entries
            .iter()
            .map(|(row, col, value)| format!("{} {} {value}\n", row + 1, col + 1));
        let lines: String = lines.collect();
        format!("real general\n{rows} {cols} {}\n{lines}", entries.len())
    };
    with_tmp_dir(|dir| {
        for (by_column, sorted) in [(false, false), (false, true), (true, false)] {
            let x = read_mtx::<H5>(&dir, &content(by_column), sorted).unwrap();
            assert!(
                CsMatI::<f64, i32, u64>::try_from(x).unwrap() == expected,
                "by_column={by_column} sorted={sorted}"
            );
        }
    });
}

#[test]
fn test_mixed_layers() {
    utils::test_mixed_layers::<H5>();
    utils::test_mixed_layers::<Zarr>();
}

#[test]
fn test_pairwise() {
    utils::test_pairwise::<H5>();
    utils::test_pairwise::<Zarr>();
}

#[test]
fn test_sparse_edge_cases() {
    utils::test_sparse_edge_cases::<H5>();
    utils::test_sparse_edge_cases::<Zarr>();
}

#[test]
fn test_corrupt_sparse_full_read() {
    utils::test_corrupt_sparse_full_read::<H5>();
    utils::test_corrupt_sparse_full_read::<Zarr>();
}

#[test]
fn test_sparse_extraction_select() {
    utils::test_sparse_extraction_select::<H5>();
    utils::test_sparse_extraction_select::<Zarr>();
}

#[test]
fn test_parallel_reading_stress() {
    utils::test_parallel_reading_stress::<H5>();
    utils::test_parallel_reading_stress::<Zarr>();
}

#[test]
fn test_dataframe_index() {
    utils::test_dataframe_index::<H5>();
    utils::test_dataframe_index::<Zarr>();
}

#[test]
fn test_save() {
    utils::test_save::<H5>();
    utils::test_save::<Zarr>();
}

#[test]
fn test_speacial_cases() {
    with_tmp_dir(|dir| {
        let file = dir.join("test.h5");
        let adata_gen = || AnnData::<H5>::new(&file).unwrap();
        utils::test_speacial_cases(adata_gen);

        let file = dir.join("test.zarr");
        let adata_gen = || AnnData::<Zarr>::new(&file).unwrap();
        utils::test_speacial_cases(adata_gen);
    });
}

#[test]
fn test_noncanonical() {
    with_tmp_dir(|dir| {
        let file = dir.join("test.h5");
        let adata_gen = || AnnData::<H5>::new(&file).unwrap();
        utils::test_noncanonical(adata_gen);

        let file = dir.join("test.zarr");
        let adata_gen = || AnnData::<Zarr>::new(&file).unwrap();
        utils::test_noncanonical(adata_gen);
    });
}

#[test]
fn test_io() {
    with_tmp_dir(|dir| {
        let file = dir.join("test.h5");
        let adata_gen = || AnnData::<H5>::new(&file).unwrap();
        utils::test_io(adata_gen);

        let file = dir.join("test.zarr");
        let adata_gen = || AnnData::<Zarr>::new(&file).unwrap();
        utils::test_io(adata_gen);
    });
}

#[test]
fn test_index() {
    with_tmp_dir(|dir| {
        let file = dir.join("test.h5");
        let adata_gen = || AnnData::<H5>::new(&file).unwrap();
        utils::test_index(adata_gen);

        let file = dir.join("test.zarr");
        let adata_gen = || AnnData::<Zarr>::new(&file).unwrap();
        utils::test_index(adata_gen);
    });
}

#[test]
fn test_iterator() {
    with_tmp_dir(|dir| {
        let file = dir.join("test.h5");
        let adata_gen = || AnnData::<H5>::new(&file).unwrap();
        utils::test_iterator(adata_gen);

        let file = dir.join("test.zarr");
        let adata_gen = || AnnData::<Zarr>::new(&file).unwrap();
        utils::test_iterator(adata_gen);
    });
}

/// Rows of a file with names only are kept.
#[test]
fn test_concat_without_columns() {
    use polars::prelude::{Column, DataFrame};
    with_tmp_dir(|dir| {
        let [first, second, output] = ["first", "second", "output"]
            .map(|name| AnnData::<H5>::new(dir.join(name).with_extension("h5ad")).unwrap());
        let names = ["o1", "o2"].map(String::from).to_vec();
        first.set_obs_names(names.into()).unwrap();
        second.set_obs_names(vec!["o3".into()].into()).unwrap();
        second
            .set_obs(DataFrame::new(1, vec![Column::new("n".into(), [7_i64])]).unwrap())
            .unwrap();

        concat::<_, _, String>(&[first, second], JoinType::Outer, None, None, &output).unwrap();
        let expected = Column::new("n".into(), [None, None, Some(7_i64)]);
        let obs = output.read_obs().unwrap();
        assert!(obs.column("n").unwrap().equals_missing(&expected));
    });
}

#[test]
fn test_concat_sparse_outer() {
    with_tmp_dir(|dir| {
        let adata1 = AnnData::<H5>::new(dir.join("input1.h5ad")).unwrap();
        let adata2 = AnnData::<H5>::new(dir.join("input2.h5ad")).unwrap();
        let output = AnnData::<H5>::new(dir.join("output.h5ad")).unwrap();

        let x1 = CsMatI::<i64, i64, u64>::new((2, 2), vec![0, 2, 3], vec![0, 1, 1], vec![1, 2, 3]);
        let x2 = CsMatI::<i64, i64, u64>::new((1, 2), vec![0, 2], vec![0, 1], vec![4, 5]);
        adata1.set_x(x1.clone()).unwrap();
        adata1
            .set_obs_names(vec!["o1".to_string(), "o2".to_string()].into())
            .unwrap();
        adata1
            .set_var_names(vec!["a".to_string(), "b".to_string()].into())
            .unwrap();
        adata2.set_x(x2.clone()).unwrap();
        adata2.set_obs_names(vec!["o3".to_string()].into()).unwrap();
        adata2
            .set_var_names(vec!["b".to_string(), "c".to_string()].into())
            .unwrap();
        // layers must be aligned to the joined vars like X
        adata1.layers().unwrap().add("counts", x1).unwrap();
        adata2.layers().unwrap().add("counts", x2).unwrap();
        // obsp must be combined block-diagonally
        let p1 = CsMatI::<i64, i64, u64>::new((2, 2), vec![0, 1, 2], vec![1, 0], vec![6, 7]);
        let p2 = CsMatI::<i64, i64, u64>::new((1, 1), vec![0, 1], vec![0], vec![8]);
        adata1.obsp().unwrap().add("conn", p1).unwrap();
        adata2.obsp().unwrap().add("conn", p2).unwrap();

        concat::<_, _, String>(&[adata1, adata2], JoinType::Outer, None, None, &output).unwrap();

        let expected = CsMatI::<i64, i64, u64>::new(
            (3, 3),
            vec![0, 2, 3, 5],
            vec![0, 1, 1, 1, 2],
            vec![1, 2, 3, 4, 5],
        );
        assert_eq!(
            output
                .x()
                .unwrap()
                .read::<CsMatI<i64, i64, u64>>()
                .unwrap()
                .unwrap(),
            expected
        );
        assert_eq!(
            output
                .layers()
                .unwrap()
                .get_item::<CsMatI<i64, i64, u64>>("counts")
                .unwrap()
                .unwrap(),
            expected
        );
        let expected_obsp =
            CsMatI::<i64, i64, u64>::new((3, 3), vec![0, 1, 2, 3], vec![1, 0, 2], vec![6, 7, 8]);
        assert_eq!(
            output
                .obsp()
                .unwrap()
                .get_item::<CsMatI<i64, i64, u64>>("conn")
                .unwrap()
                .unwrap(),
            expected_obsp
        );
    });
}

#[test]
fn test_split_sparse() {
    with_tmp_dir(|dir| {
        let adata = AnnData::<H5>::new(dir.join("input.h5ad")).unwrap();
        let x = CsMatI::<i64, i64, u64>::new(
            (5, 3),
            vec![0, 2, 3, 4, 6, 7],
            vec![0, 2, 1, 2, 0, 1, 2],
            vec![1, 2, 3, 4, 5, 6, 7],
        );
        adata.set_x(x.clone()).unwrap();
        adata
            .set_obs_names((0..5).map(|x| x.to_string()).collect())
            .unwrap();
        adata
            .set_var_names((0..3).map(|x| x.to_string()).collect())
            .unwrap();

        let keys = ["A", "A", "B", "A", "B"].map(|key| Some(key.to_string()));
        let split = adata
            .split_obs_by::<H5, _>(&keys, dir.join("split"))
            .unwrap();
        let expected_a = x
            .try_select(&[SelectInfoElem::from(vec![0, 1, 3]), SelectInfoElem::full()])
            .unwrap();

        assert_eq!(
            split["A"]
                .x()
                .unwrap()
                .read::<CsMatI<i64, i64, u64>>()
                .unwrap()
                .unwrap(),
            expected_a
        );
    });
}

#[test]
fn test_concat_small() {
    utils::test_concat_small::<H5>();
    utils::test_concat_small::<Zarr>();
}

#[test]
fn test_refused_changes() {
    utils::test_refused_changes::<H5>();
    utils::test_refused_changes::<Zarr>();
}

#[test]
fn test_failed_writes() {
    utils::test_failed_writes::<H5>();
    utils::test_failed_writes::<Zarr>();
}

#[test]
fn test_names_on_demand() {
    utils::test_names_on_demand::<H5>();
    utils::test_names_on_demand::<Zarr>();
}

#[test]
fn test_unreadable_names() {
    utils::test_unreadable_names::<H5>();
    utils::test_unreadable_names::<Zarr>();
}

#[test]
fn test_index_column() {
    utils::test_index_column::<H5>();
    utils::test_index_column::<Zarr>();
}

#[test]
fn test_take_x() {
    utils::test_take_x::<H5>();
    utils::test_take_x::<Zarr>();
}

#[test]
fn test_obsm_drain() {
    utils::test_obsm_drain::<H5>();
    utils::test_obsm_drain::<Zarr>();
}

#[test]
fn test_backend_interop() {
    utils::test_backend_interop::<H5, Zarr>();
    utils::test_backend_interop::<Zarr, H5>();
}

#[test]
fn test_uns_nesting() {
    utils::test_uns_nesting::<H5>();
    utils::test_uns_nesting::<Zarr>();
}

/// `set_default_write_config` must reach the sparse write path. It previously
/// built its own `WriteConfig::default()`, so sparse data was always written
/// with Zstd no matter what the caller configured.
#[test]
fn test_write_config_reaches_sparse_path() {
    use anndata::backend::{
        Compression, WriteConfig, get_default_write_config, set_default_write_config,
    };

    // Highly compressible payload, so the two settings give clearly different
    // file sizes when the config is actually honoured.
    let (rows, cols, per_row) = (500usize, 400usize, 40usize);
    let mut indptr = vec![0u64];
    let mut indices: Vec<i32> = Vec::new();
    let mut data: Vec<f64> = Vec::new();
    for r in 0..rows {
        let mut row: Vec<i32> = (0..per_row)
            .map(|k| i32::try_from((k * 7 + r) % cols))
            .try_collect()
            .unwrap();
        row.sort_unstable();
        row.dedup();
        #[expect(clippy::cast_precision_loss, reason = "arbitrary test values")]
        #[expect(clippy::cast_sign_loss, reason = "arbitrary test values")]
        data.extend(row.iter().map(|c| ((r + *c as usize) % 3) as f64));
        indices.extend(row);
        indptr.push(indices.len() as u64);
    }
    let mtx: CsMatI<f64, i32, u64> = CsMatI::new((rows, cols), indptr, indices, data);

    let file_size = |compression: Option<Compression>| -> u64 {
        with_tmp_dir(|dir| {
            let path = dir.join("config.h5");
            set_default_write_config(WriteConfig {
                compression,
                block_size: None,
            });
            let adata = AnnData::<H5>::new(&path).unwrap();
            adata.set_x(&mtx).unwrap();
            adata.close().unwrap();
            std::fs::metadata(&path).unwrap().len()
        })
    };

    let compressed = file_size(Some(Compression::Zst(2)));
    let uncompressed = file_size(None);

    // Restore the default for any other test sharing this thread.
    set_default_write_config(WriteConfig::default());
    assert_eq!(
        get_default_write_config().compression,
        Some(Compression::Auto)
    );

    assert!(
        compressed < uncompressed,
        "compression setting was ignored: zstd={compressed} bytes, none={uncompressed} bytes"
    );

    // File size alone is too weak: it still moves if only some of the three
    // arrays honour the config. The payload is chosen to compress hard, so an
    // uncompressed file must be at least as large as the raw arrays. If any of
    // data/indices/indptr were still forced through Zstd, this would not hold.
    let nnz = mtx.nnz() as u64;
    let raw_bytes = nnz * (size_of::<f64>() + size_of::<i32>()) as u64
        + (rows as u64 + 1) * size_of::<u64>() as u64;
    assert!(
        uncompressed >= raw_bytes,
        "some sparse array is still compressed: file={uncompressed} bytes < raw={raw_bytes} bytes"
    );

    // The data must survive a round-trip either way.
    with_tmp_dir(|dir| {
        let path = dir.join("roundtrip.h5");
        set_default_write_config(WriteConfig {
            compression: None,
            block_size: None,
        });
        let adata = AnnData::<H5>::new(&path).unwrap();
        adata.set_x(&mtx).unwrap();
        adata.close().unwrap();

        let reopened = AnnData::<H5>::open(H5::open(&path).unwrap()).unwrap();
        let back = reopened
            .x()
            .unwrap()
            .read::<CsMatI<f64, i32, u64>>()
            .unwrap()
            .unwrap();
        set_default_write_config(WriteConfig::default());
        assert_eq!(back, mtx);
    });
}
