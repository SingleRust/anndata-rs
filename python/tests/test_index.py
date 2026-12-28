from hypothesis import given, settings, HealthCheck, strategies as st
from hypothesis.extra.numpy import *
from anndata_rs import AnnData, AnnDataSet

import pytest
import polars as pl
import numpy as np
from pathlib import Path
import uuid
from scipy.sparse import csr_matrix

BACKENDS = ["hdf5"]

def h5ad(dir=Path("./")):
    dir.mkdir(exist_ok=True)
    return str(dir / Path(str(uuid.uuid4()) + ".h5ad"))

@pytest.mark.parametrize("backend", BACKENDS)
@given(
    x = arrays(integer_dtypes(endianness='='), (47, 79)),
    ridx = st.lists(st.integers(min_value=0, max_value=46), min_size=0, max_size=50),
    cidx = st.lists(st.integers(min_value=0, max_value=78), min_size=0, max_size=100),
    mask = st.lists(st.booleans(), min_size=79, max_size=79),
)
@settings(deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_index(x, ridx, cidx, mask, tmp_path, backend):
    x_ = csr_matrix(x)
    adata = AnnData(
        X=x,
        obsm=dict(x=x_),
        filename = h5ad(tmp_path),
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
        adata.obsm.el('x')[ridx, cidx].todense(),
        x[np.ix_(ridx, cidx)],
    )
    np.testing.assert_array_equal(adata.obsm.el('x')[ridx, :].todense(), x[ridx, :])
    np.testing.assert_array_equal(adata.obsm.el('x')[:, cidx].todense(), x[:, cidx])
    np.testing.assert_array_equal(adata.obsm.el('x')[:, mask].todense(), x[:, mask])
    np.testing.assert_array_equal(adata.obsm.el('x')[:, np.array(mask)].todense(), x[:, np.array(mask)])
    np.testing.assert_array_equal(adata.obsm.el('x')[:, pl.Series(mask)].todense(), x[:, np.array(mask)])

@pytest.mark.parametrize("backend", BACKENDS)
@given(
    x1 = arrays(np.int64, (15, 179)),
    x2 = arrays(np.int64, (47, 179)),
    x3 = arrays(np.int64, (77, 179)),
    row_idx = st.lists(st.integers(min_value=0, max_value=15+47+76), min_size=1, max_size=500),
    col_idx = st.lists(st.integers(min_value=0, max_value=178), min_size=1, max_size=200),
)
@settings(deadline=None, suppress_health_check = [HealthCheck.function_scoped_fixture])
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
    np.testing.assert_array_equal(merged[np.ix_(row_idx, col_idx)], dataset.X[row_idx, col_idx])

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
    np.testing.assert_array_equal(merged[:, col_idx], dataset.X[:, pl.Series(col_idx)].todense())
    np.testing.assert_array_equal(merged[np.ix_(row_idx, col_idx)], dataset.X[row_idx, col_idx].todense())

def table(n_rows, n_cols, start=0):
    """Unique values, to notice wrong rows and columns."""
    values = np.arange(start, start + n_rows * n_cols).reshape(n_rows, n_cols)
    return values, {f"c{i}": values[:, i] for i in range(n_cols)}

def check_table_selection(elem, values, names=None):
    n_rows, n_cols = values.shape
    names = names or [f"c{i}" for i in range(n_cols)]
    row_mask, col_mask = np.arange(n_rows) % 3 == 1, np.arange(n_cols) % 2 == 0
    rows = [
        slice(None), slice(0, n_rows - 1), slice(1, 3), slice(n_rows - 2, None), slice(-3, -1),
        slice(0, 10 * n_rows), [0, 1, n_rows - 1], np.array([1, n_rows - 1]),
        row_mask, row_mask.tolist(), [n_rows - 1, 0, 1], [], slice(0, n_rows, 2), slice(1, None, 3),
        slice(None, None, -1), slice(n_rows - 1, 0, -2), slice(3, 1), slice(n_rows, None),
    ]
    cols = [
        slice(None), slice(0, 1), slice(1, None), slice(-1, None), slice(0, n_cols, 2),
        [n_cols - 1, 0], col_mask, col_mask.tolist(), slice(None, None, -1),
    ]
    for r in rows:
        for c in cols:
            row_idx, col_idx = np.arange(n_rows)[r], np.arange(n_cols)[c]
            selected = elem[r, c]
            message = f"rows {r}, columns {c}"
            assert selected.columns == [names[i] for i in col_idx], message
            np.testing.assert_array_equal(
                selected.to_numpy(), values[np.ix_(row_idx, col_idx)], message,
            )

@pytest.mark.parametrize("n_rows, n_cols", [(50, 2), (4, 9), (6, 6)])
@pytest.mark.parametrize("backend", BACKENDS)
def test_index_obs_var(n_rows, n_cols, tmp_path, backend):
    values, columns = table(n_rows, n_cols)
    n_other = n_rows + 3
    adata = AnnData(
        X=np.zeros((n_rows, n_other)), obs=columns, filename=h5ad(tmp_path), backend=backend,
    )
    check_table_selection(adata.obs, values)
    adata = AnnData(
        X=np.zeros((n_other, n_rows)), var=columns, filename=h5ad(tmp_path), backend=backend,
    )
    check_table_selection(adata.var, values)

@pytest.mark.parametrize("n_rows, n_cols", [((20, 1, 30), 2), ((2, 1, 3), 9)])
@pytest.mark.parametrize("backend", BACKENDS)
def test_index_obs_anndataset(n_rows, n_cols, tmp_path, backend):
    values, adatas = [], []
    for i, n in enumerate(n_rows):
        x, columns = table(n, n_cols, start=1000 * i)
        values.append(x)
        adatas.append((str(i), AnnData(
            X=np.zeros((n, 5)), obs=columns, filename=h5ad(tmp_path), backend=backend,
        )))
    dataset = AnnDataSet(adatas=adatas, filename=h5ad(tmp_path), add_key="batch", backend=backend)
    check_table_selection(dataset.adatas.obs, np.concatenate(values))

# Only shared columns are part of the data set.
@pytest.mark.parametrize("columns, shared", [
    (["ab", "abc"], "ab"),
    (["xab", "yab"], "ab"),
    (["ab", "ba"], "ab"),
    (["xbaz", "abyz", "bwza"], "baz"),
])
@pytest.mark.parametrize("backend", BACKENDS)
def test_index_obs_different_columns(columns, shared, tmp_path, backend):
    n, adatas = 4, []
    value = lambda row, name: 1000 * row + ord(name)
    for i, names in enumerate(columns):
        obs = {name: [value(i * n + row, name) for row in range(n)] for name in names}
        adatas.append((str(i), AnnData(
            X=np.zeros((n, 5)), obs=obs, filename=h5ad(tmp_path), backend=backend,
        )))
    dataset = AnnDataSet(adatas=adatas, filename=h5ad(tmp_path), add_key="batch", backend=backend)
    obs = dataset.adatas.obs
    values = np.array([[value(row, name) for name in shared] for row in range(n * len(columns))])
    assert obs[:].columns == list(shared)
    np.testing.assert_array_equal(obs[:].to_numpy(), values)
    check_table_selection(obs, values, list(shared))

@pytest.mark.parametrize("n_rows", [(5, 3, 6), (1, 1, 2, 1, 9), (4, 0, 5), (14,)])
@pytest.mark.parametrize("backend", BACKENDS)
def test_index_anndataset_slices(n_rows, tmp_path, backend):
    n, start = sum(n_rows), 0
    x = np.arange(1, 3 * n + 1).reshape(n, 3)
    dense, sparse = [], []
    for i, size in enumerate(n_rows):
        part = x[start:start + size].copy()
        start += size
        for adatas, data in [(dense, part), (sparse, csr_matrix(part))]:
            adatas.append((str(i), AnnData(
                X=data, obsm=dict(x=data), obs=dict(row=part[:, 0]), filename=h5ad(tmp_path), backend=backend,
            )))
    dense, sparse = [
        AnnDataSet(adatas=adatas, filename=h5ad(tmp_path), add_key="batch", backend=backend)
        for adatas in (dense, sparse)
    ]
    for first in [None, 0, 1, 6, n - 1, n, -4]:
        for last in [None, 0, 2, 8, n, n + 5, -3]:
            for step in [None, 1, 2, 3, 7, 100, -1, -2, -5]:
                rows = slice(first, last, step)
                np.testing.assert_array_equal(dense.X[rows, :], x[rows], str(rows))
                np.testing.assert_array_equal(sparse.X[rows, :].toarray(), x[rows], str(rows))
                np.testing.assert_array_equal(sparse.adatas.obsm["x"][rows].toarray(), x[rows], str(rows))
                np.testing.assert_array_equal(dense.adatas.obs[rows, :]["row"], x[rows, 0], str(rows))
