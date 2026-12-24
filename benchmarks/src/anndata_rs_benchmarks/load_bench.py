"""Native anndata reference for loading an existing h5ad into memory.

Counterpart of ``anndata-test-utils/tests/load_bench.rs``; both read the file
named by ``ANNDATA_BENCH_FILE``. The file is generated if it does not exist.

    ANNDATA_BENCH_FILE=/tmp/x.h5ad uv run --package anndata-rs-benchmarks bench-load
"""

from __future__ import annotations

import os
import statistics
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from .select_bench import bench_param


def make_file(path: Path) -> None:
    rows = bench_param("ANNDATA_BENCH_ROWS", 50_000)
    cols = bench_param("ANNDATA_BENCH_COLS", 5_000)
    density = float(os.environ.get("ANNDATA_BENCH_DENSITY", 0.1))
    compression = os.environ.get("ANNDATA_BENCH_COMPRESSION") or None

    rng = np.random.default_rng(0)
    # Expression-like: density varies per gene, values are log-normalised.
    per_gene = np.clip(rng.gamma(1.0, density, cols), 0, 0.95)
    blocks = []
    for start in range(0, rows, 5_000):
        n = min(5_000, rows - start)
        blocks.append(sp.csr_matrix(rng.random((n, cols), dtype=np.float32) < per_gene))
    x = sp.vstack(blocks, format="csr").astype(np.float32)
    x.data = np.log1p(rng.gamma(2.0, 1.0, x.nnz)).astype(np.float32)
    x.sort_indices()
    if os.environ.get("ANNDATA_BENCH_UNSORTED"):
        # Swap the first two entries of the first row that has two.
        i = x.indptr[np.flatnonzero(np.diff(x.indptr) >= 2)[0]]
        x.indices[[i, i + 1]] = x.indices[[i + 1, i]]

    obs = pd.DataFrame(
        {
            "cell_type": pd.Categorical(rng.choice(list("abcdefgh"), rows)),
            "n_counts": rng.random(rows),
        },
        index=[f"cell_{i}" for i in range(rows)],
    )
    var = pd.DataFrame({"mean": rng.random(cols)}, index=[f"gene_{i}" for i in range(cols)])
    ad.AnnData(X=x, obs=obs, var=var).write_h5ad(path, compression=compression)
    print(f"wrote {path.name}: {rows}x{cols}, nnz={x.nnz}, compression={compression}")


def main() -> None:
    path = Path(os.environ["ANNDATA_BENCH_FILE"])
    if not path.exists():
        make_file(path)

    times = []
    for _ in range(bench_param("ANNDATA_BENCH_REPEATS", 15)):
        start = time.perf_counter()
        ad.read_h5ad(path)
        times.append((time.perf_counter() - start) * 1000.0)
    if times:
        print(f"load {statistics.median(times):>7.1f} ms")


if __name__ == "__main__":
    main()
