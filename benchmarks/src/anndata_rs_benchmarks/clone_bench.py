"""scipy reference for deep-clone cost, at both index dtypes.

Mirrors ``anndata-test-utils/tests/clone_bench.rs``. Run via:

    uv run bench-clone
"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp

from .select_bench import bench_param, make_csr


def bench_clone(label: str, csr: sp.csr_matrix, repeats: int) -> None:
    nbytes = csr.data.nbytes + csr.indices.nbytes + csr.indptr.nbytes

    csr.copy()  # warmup
    start = time.perf_counter()
    for _ in range(repeats):
        csr.copy()
    ms = (time.perf_counter() - start) * 1000.0 / repeats
    gbs = nbytes / (ms / 1000.0) / 1e9

    print(
        f"{label:<28} {ms:>8.3f} ms/iter   "
        f"{nbytes / (1024 * 1024):>6.1f} MB   {gbs:>5.1f} GB/s"
    )


def main() -> None:
    repeats = bench_param("ANNDATA_BENCH_REPEATS", 20)
    for label, rows, cols, per_row in [
        ("small", 5_000, 2_000, 100),
        ("medium", 20_000, 10_000, 500),
    ]:
        csr = make_csr(rows, cols, per_row)
        print(f"\n=== {label}: {rows}x{cols} ===")

        as_i32 = csr.copy()
        as_i32.indices = as_i32.indices.astype(np.int32)
        as_i32.indptr = as_i32.indptr.astype(np.int32)
        bench_clone("clone (int32 idx, default)", as_i32, repeats)

        as_i64 = csr.copy()
        as_i64.indices = as_i64.indices.astype(np.int64)
        as_i64.indptr = as_i64.indptr.astype(np.int64)
        bench_clone("clone (int64 idx)", as_i64, repeats)


if __name__ == "__main__":
    main()
