import uuid
from itertools import product
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import *
from scipy.sparse import csc_matrix, csr_matrix, issparse

from anndata_rs import AnnData, AnnDataSet

BACKENDS = ["hdf5", "zarr"]


def h5ad(dir=Path("./")):
    dir.mkdir(exist_ok=True)
    return str(dir / Path(str(uuid.uuid4()) + ".h5ad"))


@pytest.mark.parametrize("backend", BACKENDS)
@given(
    x=arrays(integer_dtypes(endianness="="), (47, 79)),
    ridx=st.lists(st.integers(min_value=0, max_value=46), min_size=0, max_size=50),
    cidx=st.lists(st.integers(min_value=0, max_value=78), min_size=0, max_size=100),
    mask=st.lists(st.booleans(), min_size=79, max_size=79),
)
@settings(deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_index(x, ridx, cidx, mask, tmp_path, backend):
    x_ = csr_matrix(x)
    adata = AnnData(
        X=x,
        obsm=dict(x=x_),
        filename=h5ad(tmp_path),
        backend=backend,
    )

    np.testing.assert_array_equal(adata.X[:10, 4:50], x[:10, 4:50])
    np.testing.assert_array_equal(adata.X[ridx, cidx], x[np.ix_(ridx, cidx)])
    np.testing.assert_array_equal(adata.X[ridx, :], x[ridx, :])
    np.testing.assert_array_equal(adata.X[pl.Series(ridx), :], x[ridx, :])
    np.testing.assert_array_equal(adata.X[:, cidx], x[:, cidx])
    np.testing.assert_array_equal(adata.X[:, pl.Series(cidx)], x[:, cidx])
    np.testing.assert_array_equal(adata.X[:, mask], x[:, mask])
    np.testing.assert_array_equal(adata.X[:, np.array(mask)], x[:, np.array(mask)])
    np.testing.assert_array_equal(adata.X[:, pl.Series(mask)], x[:, np.array(mask)])

    np.testing.assert_array_equal(
        adata.obsm.el("x")[ridx, cidx].todense(),
        x[np.ix_(ridx, cidx)],
    )
    np.testing.assert_array_equal(adata.obsm.el("x")[ridx, :].todense(), x[ridx, :])
    np.testing.assert_array_equal(adata.obsm.el("x")[:, cidx].todense(), x[:, cidx])
    np.testing.assert_array_equal(adata.obsm.el("x")[:, mask].todense(), x[:, mask])
    np.testing.assert_array_equal(
        adata.obsm.el("x")[:, np.array(mask)].todense(), x[:, np.array(mask)]
    )
    np.testing.assert_array_equal(
        adata.obsm.el("x")[:, pl.Series(mask)].todense(), x[:, np.array(mask)]
    )


@pytest.mark.parametrize("backend", BACKENDS)
@given(
    x1=arrays(np.int64, (15, 179)),
    x2=arrays(np.int64, (47, 179)),
    x3=arrays(np.int64, (77, 179)),
    row_idx=st.lists(
        st.integers(min_value=0, max_value=15 + 47 + 76), min_size=1, max_size=500
    ),
    col_idx=st.lists(st.integers(min_value=0, max_value=178), min_size=1, max_size=200),
)
@settings(deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_index_anndataset(x1, x2, x3, row_idx, col_idx, tmp_path, backend):
    merged = np.concatenate([x1, x2, x3], axis=0)

    # dense array
    adata1 = AnnData(X=x1, filename=h5ad(tmp_path), backend=backend)
    adata2 = AnnData(X=x2, filename=h5ad(tmp_path), backend=backend)
    adata3 = AnnData(X=x3, filename=h5ad(tmp_path), backend=backend)
    dataset = AnnDataSet(
        adatas=[("1", adata1), ("2", adata2), ("3", adata3)],
        filename=h5ad(tmp_path),
        add_key="batch",
        backend=backend,
    )
    np.testing.assert_array_equal(merged, dataset.X[:])
    np.testing.assert_array_equal(merged[row_idx, :], dataset.X[row_idx, :])
    np.testing.assert_array_equal(merged[:, col_idx], dataset.X[:, col_idx])
    np.testing.assert_array_equal(
        merged[np.ix_(row_idx, col_idx)], dataset.X[row_idx, col_idx]
    )

    # sparse array
    adata1 = AnnData(X=csr_matrix(x1), filename=h5ad(tmp_path), backend=backend)
    adata2 = AnnData(X=csr_matrix(x2), filename=h5ad(tmp_path), backend=backend)
    adata3 = AnnData(X=csr_matrix(x3), filename=h5ad(tmp_path), backend=backend)
    dataset = AnnDataSet(
        adatas=[("1", adata1), ("2", adata2), ("3", adata3)],
        filename=h5ad(tmp_path),
        add_key="batch",
        backend=backend,
    )
    np.testing.assert_array_equal(merged, dataset.X[:].todense())
    np.testing.assert_array_equal(merged[:, col_idx], dataset.X[:, col_idx].todense())
    np.testing.assert_array_equal(
        merged[:, col_idx], dataset.X[:, pl.Series(col_idx)].todense()
    )
    np.testing.assert_array_equal(
        merged[np.ix_(row_idx, col_idx)], dataset.X[row_idx, col_idx].todense()
    )


def to_dense(x):
    return x.toarray() if issparse(x) else x


@pytest.mark.parametrize("convert", [np.array, csr_matrix, csc_matrix])
@pytest.mark.parametrize("backend", BACKENDS)
def test_index_slices(convert, tmp_path, backend):
    x = np.arange(1, 57).reshape(14, 4)
    adata = AnnData(
        X=convert(x), obsm=dict(x=convert(x)), filename=h5ad(tmp_path), backend=backend
    )
    edges, steps = [None, 0, 1, 6, 13, 14, 20, -1, -4, -20], [None, 2, 5, -1, -2, -5]
    for rows in [slice(*x) for x in product(edges, edges, steps)]:
        for elem in (adata.X, adata.obsm.el("x")):
            np.testing.assert_array_equal(to_dense(elem[rows, :]), x[rows], str(rows))
    for cols in [
        slice(None, None, -1),
        slice(3, 0, -2),
        slice(0, 3, -1),
        slice(1, None, 2),
    ]:
        for rows in (slice(None), slice(9, 2, -3)):
            np.testing.assert_array_equal(to_dense(adata.X[rows, cols]), x[rows, cols])
    adata.subset(slice(9, 2, -2), slice(None, None, -1))
    np.testing.assert_array_equal(to_dense(adata.X[:]), x[9:2:-2, ::-1])


def table(n_rows, n_cols, start=0):
    """Unique values, to notice wrong rows and columns."""
    values = np.arange(start, start + n_rows * n_cols).reshape(n_rows, n_cols)
    return values, {f"c{i}": values[:, i] for i in range(n_cols)}


def check_table_selection(elem, values, names=None):
    n_rows, n_cols = values.shape
    names = names or [f"c{i}" for i in range(n_cols)]
    row_mask, col_mask = np.arange(n_rows) % 3 == 1, np.arange(n_cols) % 2 == 0
    rows = [
        slice(None),
        slice(0, n_rows - 1),
        slice(1, 3),
        slice(n_rows - 2, None),
        slice(-3, -1),
        slice(0, 10 * n_rows),
        [0, 1, n_rows - 1],
        np.array([1, n_rows - 1]),
        row_mask,
        row_mask.tolist(),
        [n_rows - 1, 0, 1],
        [],
        slice(0, n_rows, 2),
        slice(1, None, 3),
        slice(None, None, -1),
        slice(n_rows - 1, 0, -2),
        slice(3, 1),
        slice(n_rows, None),
    ]
    cols = [
        slice(None),
        slice(0, 1),
        slice(1, None),
        slice(-1, None),
        slice(0, n_cols, 2),
        [n_cols - 1, 0],
        col_mask,
        col_mask.tolist(),
        slice(None, None, -1),
    ]
    for r, c in product(rows, cols):
        row_idx, col_idx = np.arange(n_rows)[r], np.arange(n_cols)[c]
        selected = elem[r, c]
        message = f"rows {r}, columns {c}"
        assert selected.columns == [names[i] for i in col_idx], message
        np.testing.assert_array_equal(
            selected.to_numpy(), values[np.ix_(row_idx, col_idx)], message
        )


@pytest.mark.parametrize(("n_rows", "n_cols"), [(50, 2), (4, 9), (6, 6)])
@pytest.mark.parametrize("backend", BACKENDS)
def test_index_obs_var(n_rows, n_cols, tmp_path, backend):
    values, columns = table(n_rows, n_cols)
    x = np.zeros((n_rows, n_rows + 3))
    adata = AnnData(X=x, obs=columns, filename=h5ad(tmp_path), backend=backend)
    check_table_selection(adata.obs, values)
    adata = AnnData(X=x.T, var=columns, filename=h5ad(tmp_path), backend=backend)
    check_table_selection(adata.var, values)


@pytest.mark.parametrize(("n_rows", "n_cols"), [((20, 1, 30), 2), ((2, 1, 3), 9)])
@pytest.mark.parametrize("backend", BACKENDS)
def test_index_obs_anndataset(n_rows, n_cols, tmp_path, backend):
    values, adatas = [], []
    for i, n in enumerate(n_rows):
        x, columns = table(n, n_cols, start=1000 * i)
        values.append(x)
        adata = AnnData(
            X=np.zeros((n, 5)), obs=columns, filename=h5ad(tmp_path), backend=backend
        )
        adatas.append((str(i), adata))
    dataset = AnnDataSet(
        adatas=adatas, filename=h5ad(tmp_path), add_key="batch", backend=backend
    )
    check_table_selection(dataset.adatas.obs, np.concatenate(values))


# Only shared columns are part of the data set.
@pytest.mark.parametrize(
    ("columns", "shared"),
    [
        (["ab", "abc"], "ab"),
        (["xab", "yab"], "ab"),
        (["ab", "ba"], "ab"),
        (["xbaz", "abyz", "bwza"], "baz"),
    ],
)
@pytest.mark.parametrize("backend", BACKENDS)
def test_index_obs_different_columns(columns, shared, tmp_path, backend):
    n, adatas = 4, []

    def value(row, name):
        return 1000 * row + ord(name)

    for i, names in enumerate(columns):
        obs = {name: [value(i * n + row, name) for row in range(n)] for name in names}
        adata = AnnData(
            X=np.zeros((n, 5)), obs=obs, filename=h5ad(tmp_path), backend=backend
        )
        adatas.append((str(i), adata))
    dataset = AnnDataSet(
        adatas=adatas, filename=h5ad(tmp_path), add_key="batch", backend=backend
    )
    obs = dataset.adatas.obs
    values = np.array([
        [value(row, name) for name in shared] for row in range(n * len(columns))
    ])
    assert obs[:].columns == list(shared)
    np.testing.assert_array_equal(obs[:].to_numpy(), values)
    check_table_selection(obs, values, list(shared))


@pytest.mark.parametrize("n_rows", [(5, 3, 6), (1, 1, 2, 1, 9), (4, 0, 5), (14,)])
@pytest.mark.parametrize("backend", BACKENDS)
def test_index_anndataset_slices(n_rows, tmp_path, backend):
    n, start = sum(n_rows), 0
    x = np.arange(1, 3 * n + 1).reshape(n, 3)
    adatas = {np.array: [], csr_matrix: []}
    for i, size in enumerate(n_rows):
        part = x[start : start + size].copy()
        start += size
        for convert, list_ in adatas.items():
            data = convert(part)
            adata = AnnData(
                X=data,
                obsm=dict(x=data),
                obs=dict(row=part[:, 0]),
                filename=h5ad(tmp_path),
                backend=backend,
            )
            list_.append((str(i), adata))
    datasets = [
        AnnDataSet(adatas=x, filename=h5ad(tmp_path), add_key="batch", backend=backend)
        for x in adatas.values()
    ]
    first, last = [None, 0, 1, 6, n - 1, n, -4], [None, 0, 2, 8, n, n + 5, -3]
    steps = [None, 1, 2, 3, 7, 100, -1, -2, -5]
    for rows in [slice(*x) for x in product(first, last, steps)]:
        for data in datasets:
            for elem in (data.X, data.adatas.obsm["x"]):
                np.testing.assert_array_equal(
                    to_dense(elem[rows, :]), x[rows], str(rows)
                )
            np.testing.assert_array_equal(
                data.adatas.obs[rows, :]["row"], x[rows, 0], str(rows)
            )


@pytest.mark.parametrize("backend", BACKENDS)
def test_anndataset_to_adata(tmp_path, backend):
    x = np.arange(1, 43).reshape(14, 3)
    adatas = [
        (
            str(start),
            AnnData(
                X=csr_matrix(x[start:end]),
                obs=dict(row=x[start:end, 0].copy()),
                var=dict(gene=np.arange(3)),
                filename=h5ad(tmp_path),
                backend=backend,
            ),
        )
        for start, end in [(0, 5), (5, 8), (8, 14)]
    ]
    dataset = AnnDataSet(
        adatas=adatas, filename=h5ad(tmp_path), add_key="batch", backend=backend
    )
    dataset.obsm["x"] = x
    for rows in (
        slice(None, None, 3),
        slice(None, None, -1),
        slice(9, 2, -2),
        [9, 0, 6],
    ):
        for cols in (slice(None), slice(None, None, -1), [2, 0]):
            adata = dataset.to_adata(rows, cols, file=h5ad(tmp_path), backend=backend)
            np.testing.assert_array_equal(adata.X[:].toarray(), x[rows][:, cols])
            np.testing.assert_array_equal(adata.obsm["x"], x[rows])
