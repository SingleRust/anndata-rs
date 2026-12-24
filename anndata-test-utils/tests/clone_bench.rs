//! Manual benchmark isolating deep-clone cost by sparse index dtype.
//!
//! scipy defaults to `int32` indices; this crate is frequently used with `i64`.
//! The same logical matrix then moves 1.5x the bytes, which shows up as a clone
//! regression that is really a dtype difference. Run with:
//! ```text
//! cargo test --release -p anndata-test-utils --test clone_bench -- --ignored --nocapture
//! ```
use std::hint::black_box;
use std::time::Instant;

use anndata::backend::BackendData;
use num::ToPrimitive;
use sprs::{CsMatI, SpIndex};

fn make_csr<T>(rows: usize, cols: usize, per_row: usize) -> CsMatI<f32, T, u64>
where
    T: BackendData + SpIndex + ToPrimitive + num::Integer + num::FromPrimitive,
{
    let mut indptr = Vec::with_capacity(rows + 1);
    let mut indices = Vec::with_capacity(rows * per_row);
    let mut data = Vec::with_capacity(rows * per_row);
    indptr.push(0);

    let step = 7919usize;
    for row in 0..rows {
        let mut cols_for_row = (0..per_row)
            .map(|k| <T as SpIndex>::from_usize((row + k * step) % cols))
            .collect::<Vec<_>>();
        cols_for_row.sort_unstable();
        cols_for_row.dedup();
        data.extend((0..cols_for_row.len()).map(|k| k as f32));
        indices.extend(cols_for_row);
        indptr.push(indices.len() as u64);
    }
    CsMatI::new((rows, cols), indptr, indices, data)
}

fn bench_param(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|x| x.parse().ok())
        .unwrap_or(default)
}

fn bench_clone<T>(label: &str, rows: usize, cols: usize, per_row: usize, repeats: usize)
where
    T: BackendData + SpIndex + ToPrimitive + num::Integer + num::FromPrimitive,
{
    let csr = make_csr::<T>(rows, cols, per_row);
    let bytes = csr.nnz() * (size_of::<f32>() + size_of::<T>()) + (rows + 1) * size_of::<u64>();

    black_box(csr.clone());
    let start = Instant::now();
    for _ in 0..repeats {
        black_box(csr.clone());
    }
    let ms = start.elapsed().as_secs_f64() * 1000.0 / repeats as f64;
    let gbs = bytes as f64 / (ms / 1000.0) / 1e9;

    println!(
        "{label:<28} {ms:>8.3} ms/iter   {:>6.1} MB   {gbs:>5.1} GB/s",
        bytes as f64 / (1024.0 * 1024.0)
    );
}

#[test]
#[ignore = "manual sparse clone benchmark"]
fn bench_sparse_clone() {
    let repeats = bench_param("ANNDATA_BENCH_REPEATS", 20);
    for (label, rows, cols, per_row) in [
        ("small", 5_000usize, 2_000usize, 100usize),
        ("medium", 20_000, 10_000, 500),
    ] {
        println!("\n=== {label}: {rows}x{cols} ===");
        bench_clone::<i32>("clone (i32 idx, scipy-like)", rows, cols, per_row, repeats);
        bench_clone::<i64>("clone (i64 idx)", rows, cols, per_row, repeats);
    }
}
