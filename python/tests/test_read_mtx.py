"""`read_mtx` against scipy."""

from __future__ import annotations

import gzip
from typing import TYPE_CHECKING, Literal

import h5py
import hdf5plugin
import numpy as np
import pytest
from scipy import io, sparse

from anndata_rs import read_mtx

try:
    from anndata.io import read_elem
except ImportError:  # before 0.11
    from anndata.experimental import read_elem

if TYPE_CHECKING:
    from pathlib import Path

hdf5plugin.register()


def matrix(n_rows: int, n_cols: int, dtype: str) -> sparse.csr_matrix:
    x = sparse.random(n_rows, n_cols, 0.3, "csr", random_state=n_rows)
    x.data = np.arange(1, x.nnz + 1).astype(dtype)
    return x


def check(path: Path, x: sparse.csr_matrix, *, is_sorted: bool, **kwargs: str) -> None:
    mtx = path / "x.mtx"
    io.mmwrite(mtx, x, **kwargs)
    # Empty matrices are always written as real ones.
    dtype = "float64" if io.mmread(mtx).dtype.kind == "f" else "int64"

    for suffix in ["", ".gz"]:
        if suffix:
            mtx = mtx.with_name("x.mtx.gz")
            mtx.write_bytes(gzip.compress((path / "x.mtx").read_bytes()))
        file = path / f"x{suffix}.h5ad"
        backed = read_mtx(mtx, file=file, sorted=is_sorted)
        read = [backed.X[:]]
        backed.close()
        with h5py.File(file) as f:
            read.append(read_elem(f["X"]))
        read.append(read_mtx(mtx, sorted=is_sorted).X)
        for actual in read:
            assert actual.dtype == dtype
            assert actual.has_canonical_format
            np.testing.assert_array_equal(actual.toarray(), x.toarray())


@pytest.mark.parametrize("is_sorted", [False, True])
@pytest.mark.parametrize("dtype", ["int64", "uint32", "float64"])
@pytest.mark.parametrize("shape", [(5000, 3), (60, 21), (1, 5), (4, 0), (0, 5)])
def test_general(
    tmp_path: Path, shape: tuple[int, int], dtype: str, *, is_sorted: bool
) -> None:
    check(tmp_path, matrix(*shape, dtype), is_sorted=is_sorted)


@pytest.mark.parametrize("is_sorted", [False, True])
@pytest.mark.parametrize("symmetry", ["symmetric", "skew-symmetric"])
def test_symmetric(
    tmp_path: Path,
    symmetry: Literal["symmetric", "skew-symmetric"],
    *,
    is_sorted: bool,
) -> None:
    x = matrix(30, 30, "float64")
    x = x + x.T if symmetry == "symmetric" else x - x.T
    check(tmp_path, x, is_sorted=is_sorted, symmetry=symmetry)
