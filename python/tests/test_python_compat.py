"""Files work in Python anndata, and the other way around."""

import gzip

import anndata as ad
import hdf5plugin  # noqa: F401, Python needs it to read compressed data
import numpy as np
import pandas as pd
import polars as pl
import pytest
from scipy import io, sparse

from anndata_rs import AnnData, read, read_mtx


def matrix(n_rows, n_cols, layout="csr", dtype="float32"):
    x = sparse.random(n_rows, n_cols, 0.3, layout, random_state=n_rows)
    x.data = np.arange(1, x.nnz + 1).astype(dtype)
    return x.astype(dtype)


def check(actual, expected):
    np.testing.assert_array_equal(actual.toarray(), expected.toarray())


@pytest.mark.parametrize("layout", ["csr", "csc"])
@pytest.mark.parametrize("index_type", ["int32", "int64"])
def test_select_in_python(tmp_path, layout, index_type):
    x = matrix(40, 30, layout)
    x.indices = x.indices.astype(index_type)
    x.indptr = x.indptr.astype(index_type)
    file = str(tmp_path / "x.h5ad")
    adata = AnnData(filename=file, X=x)
    adata.obs_names = [f"cell{i}" for i in range(40)]
    adata.var_names = [f"gene{i}" for i in range(30)]
    adata.layers["unsorted"] = unsorted = matrix(40, 30)[:, ::-1]
    adata.close()

    adata = ad.read_h5ad(file)
    check(adata.X[3:9], x[3:9])
    check(adata.X[:, 3:9], x[:, 3:9])
    check(adata[3:9].X, x[3:9])
    check(adata[[5, 1], 2:20].copy().X, x[[5, 1]][:, 2:20])
    check(adata.layers["unsorted"][3:9, 2:5], unsorted[3:9, 2:5])


@pytest.fixture(params=["mtx", "mtx.gz"])
def write_mtx(tmp_path, request):
    def write(x, **kwargs):
        file = tmp_path / f"x.{request.param}"
        io.mmwrite(tmp_path / "x.mtx", x, **kwargs)
        if request.param == "mtx.gz":
            file.write_bytes(gzip.compress((tmp_path / "x.mtx").read_bytes()))
        return str(file)

    return write


@pytest.mark.parametrize("sorted", [False, True])
@pytest.mark.parametrize("dtype", ["int64", "float64"])
@pytest.mark.parametrize("shape", [(60, 21), (5000, 3), (1, 5), (4, 0), (0, 5)])
def test_read_mtx(tmp_path, write_mtx, shape, dtype, sorted):
    x = matrix(*shape, dtype=dtype)
    if shape[0] > 50:
        x = sparse.vstack([matrix(9, shape[1]) * 0, x, matrix(9, shape[1]) * 0], "csr").astype(dtype)
        x.eliminate_zeros()
    mtx = write_mtx(x)
    file = str(tmp_path / "x.h5ad")
    adata = read_mtx(mtx, file=file, sorted=sorted)
    check(adata.X[:], x)
    assert adata.X[:].dtype == io.mmread(mtx).dtype
    adata.close()
    adata = ad.read_h5ad(file)
    check(adata.X, x)
    assert list(adata.obs_names) == [str(i) for i in range(shape[0] + 18 * (shape[0] > 50))]

    check(read_mtx(mtx, sorted=sorted).X, x)


@pytest.mark.parametrize("sorted", [False, True])
@pytest.mark.parametrize("symmetry", ["symmetric", "skew-symmetric"])
def test_read_mtx_symmetric(tmp_path, write_mtx, symmetry, sorted):
    x = matrix(30, 30, dtype="float64")
    x = x + x.T if symmetry == "symmetric" else x - x.T
    mtx = write_mtx(x, symmetry=symmetry)
    check(read_mtx(mtx, file=str(tmp_path / "x.h5ad"), sorted=sorted).X[:], x)


def test_read_mtx_names(tmp_path, write_mtx):
    x = matrix(6, 4)
    obs, var = [f"cell{i}" for i in range(6)], [f"gene{i}" for i in range(4)]
    (tmp_path / "obs.tsv").write_text("".join(f"{i}\tx\n" for i in obs))
    (tmp_path / "var.tsv").write_text("\n".join(var))
    adata = read_mtx(
        write_mtx(x),
        obs_names=str(tmp_path / "obs.tsv"),
        var_names=str(tmp_path / "var.tsv"),
        file=str(tmp_path / "x.h5ad"),
    )
    assert (list(adata.obs_names), list(adata.var_names)) == (obs, var)


def table_file(tmp_path):
    obs, var = [f"cell{i}" for i in range(6)], [f"gene{i}" for i in range(4)]
    adata = ad.AnnData(
        X=np.arange(24.0).reshape(6, 4),
        obs=pd.DataFrame({"n": range(6)}, index=obs),
        var=pd.DataFrame({"n": range(4)}, index=var),
        obsm={"table": pd.DataFrame({"n": range(6)}, index=obs), "array": np.ones((6, 2))},
        varm={"table": pd.DataFrame({"n": range(4)}, index=var)},
    )
    adata.write_h5ad(tmp_path / "python.h5ad")
    return str(tmp_path / "python.h5ad")


def check_tables(file, obs_names):
    """anndata up to 0.12 refuses files with other row names."""
    adata = ad.read_h5ad(file)
    assert list(adata.obs_names) == obs_names
    for main, table in ((adata.obs, adata.obsm["table"]), (adata.var, adata.varm["table"])):
        assert list(table.index) == list(main.index)
        assert list(table["n"]) == list(main["n"])


def test_tables(tmp_path):
    adata = read(table_file(tmp_path), backed="r")
    names = list(adata.obs_names)
    adata.write(str(tmp_path / "all.h5ad"))
    check_tables(tmp_path / "all.h5ad", names)
    rows = [4, 0, 5]
    adata.subset(rows, [2, 1], out=str(tmp_path / "some.h5ad"), inplace=False)
    check_tables(tmp_path / "some.h5ad", [names[i] for i in rows])
    in_memory = adata.to_memory()
    assert list(in_memory.obsm["table"]["n"]) == list(range(6))


def test_tables_in_place(tmp_path):
    file = table_file(tmp_path)
    adata = read(file, backed="r+")
    adata.subset([5, 4, 3, 2, 1, 0], [3, 0, 1, 2])
    adata.close()
    check_tables(file, [f"cell{i}" for i in reversed(range(6))])

    adata = read(file, backed="r+")
    adata.obs_names = [f"other{i}" for i in range(6)]
    adata.obsm["table"] = pl.DataFrame({"n": [5, 4, 3, 2, 1, 0]})
    adata.close()
    check_tables(file, [f"other{i}" for i in range(6)])


X = np.arange(15.0).reshape(5, 3)


@pytest.mark.parametrize(
    "change, shape",
    [
        (lambda a: None, (0, 0)),
        (lambda a: setattr(a, "X", X), (5, 3)),
        (lambda a: setattr(a, "X", sparse.csr_matrix(X)), (5, 3)),
        (lambda a: a.obsm.__setitem__("a", X), (5, 0)),
        (lambda a: a.obsm.__setitem__("a", pl.DataFrame({"n": range(5)})), (5, 0)),
        (lambda a: a.layers.__setitem__("a", X), (5, 3)),
        (lambda a: setattr(a, "obs", pl.DataFrame({"n": range(5)})), (5, 0)),
        (lambda a: setattr(a, "obs_names", ["a", "b"]), (2, 0)),
        (lambda a: setattr(a, "var_names", ["a", "b"]), (0, 2)),
    ],
)
def test_without_obs_or_var(tmp_path, change, shape):
    file = str(tmp_path / "x.h5ad")
    adata = AnnData(filename=file)
    change(adata)
    names = list(adata.obs_names), list(adata.var_names)
    adata.close()

    in_python = ad.read_h5ad(file)
    assert in_python.shape == shape
    for expected, found in zip(names, (in_python.obs_names, in_python.var_names)):
        assert list(found) == (expected or [str(i) for i in range(len(found))])

    adata = read(file, backed="r+")
    assert (list(adata.obs_names), list(adata.var_names)) == names
    assert (adata.obs is None, adata.var is None) == (not names[0], not names[1])
    if shape == (5, 3):
        adata.subset([4, 1], [2])
        adata.close()
        in_python = ad.read_h5ad(file)
        assert in_python.shape == (2, 1)
        assert list(in_python.obs_names) == ["0", "1"]


def test_delete_obs(tmp_path):
    file = str(tmp_path / "x.h5ad")
    adata = AnnData(filename=file, X=X, obs=pl.DataFrame({"n": range(5)}))
    adata.obs = None
    assert adata.obs is None
    adata.close()
    in_python = ad.read_h5ad(file)
    assert (in_python.shape, in_python.obs.shape) == ((5, 3), (5, 0))
