//! Manual benchmark for loading an existing `.h5ad` fully into memory.
//!
//! Unlike `io_bench`, this reads a file written by Python `anndata`, so both
//! sides load the same bytes. Create the file and get the reference numbers with
//! `uv run --package anndata-rs-benchmarks bench-load`, then:
//! ```text
//! ANNDATA_BENCH_FILE=/path/to/file.h5ad RAYON_NUM_THREADS=1 \
//!   cargo test --release -p anndata-test-utils --test load_bench -- --ignored --nocapture
//! ```
use std::hint::black_box;
use std::time::Instant;

use anndata::{AnnData, AnnDataOp, ArrayData, ArrayElemOp, Backend};
use anndata_hdf5::H5;

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(f64::total_cmp);
    xs[xs.len() / 2]
}

#[test]
#[ignore = "manual h5ad load benchmark"]
fn bench_h5ad_load() {
    let file = std::env::var("ANNDATA_BENCH_FILE").expect("set ANNDATA_BENCH_FILE");
    let repeats: usize = std::env::var("ANNDATA_BENCH_REPEATS")
        .ok()
        .and_then(|x| x.parse().ok())
        .unwrap_or(15);

    const PHASES: [&str; 5] = ["open", "names", "X", "obs", "var"];
    let mut phases: [Vec<f64>; 5] = Default::default();
    let mut total = Vec::new();
    let mut variant = "";
    for _ in 0..repeats {
        let start = Instant::now();
        let mut last = start;
        let mut phase = 0;
        let mut lap = || {
            let now = Instant::now();
            phases[phase].push((now - last).as_secs_f64() * 1000.0);
            last = now;
            phase += 1;
        };

        let adata = AnnData::<H5>::open(H5::open(&file).unwrap()).unwrap();
        lap();
        let names = (adata.obs_names(), adata.var_names());
        lap();
        let x = adata.x().get::<ArrayData>().unwrap().unwrap();
        lap();
        let obs = adata.read_obs().unwrap();
        lap();
        let var = adata.read_var().unwrap();
        lap();
        total.push(start.elapsed().as_secs_f64() * 1000.0);

        variant = match &x {
            ArrayData::CsrMatrix(_) => "csr",
            ArrayData::CsrNonCanonical(_) => "csr-noncanonical",
            _ => "other",
        };
        black_box((x, names, obs, var));
    }

    print!("load {:>7.1} ms  ", median(total));
    for (name, times) in PHASES.iter().zip(phases) {
        print!(" {name} {:.1}", median(times));
    }
    println!("   {variant}");
}
