"""Files without `obs` or `var`, and data frames in `obsm` and `varm`, read by Python."""

import anndata as ad
import numpy as np
import pandas as pd
import polars as pl
import pytest
from scipy import sparse

from anndata_rs import AnnData, AnnDataSet, read

X = np.arange(15.0).reshape(5, 3)


@pytest.mark.parametrize(
    ("change", "shape"),
    [
        (lambda a: None, (0, 0)),
        (lambda a: setattr(a, "X", X), (5, 3)),
        (lambda a: setattr(a, "X", sparse.csr_matrix(X)), (5, 3)),
        (lambda a: a.obsm.__setitem__("a", X), (5, 0)),
        (lambda a: a.obsm.__setitem__("a", pl.DataFrame({"n": range(5)})), (5, 0)),
        (lambda a: a.layers.__setitem__("a", X), (5, 3)),
        (lambda a: a.varm.__setitem__("a", X.T), (0, 3)),
        (lambda a: a.uns.__setitem__("a", X), (0, 0)),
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
    for expected, found in zip(
        names, (in_python.obs_names, in_python.var_names), strict=True
    ):
        assert list(found) == (expected or [str(i) for i in range(len(found))])

    adata = read(file, backed="r+")
    assert (list(adata.obs_names), list(adata.var_names)) == names
    assert (adata.obs is None, adata.var is None) == (not names[0], not names[1])
    in_memory = adata.to_memory()
    assert in_memory.shape == shape
    if shape == (5, 3):
        adata.subset([4, 1], [2])
        adata.close()
        in_python = ad.read_h5ad(file)
        assert in_python.shape == (2, 1)
        assert list(in_python.obs_names) == ["0", "1"]


def test_delete_obs(tmp_path):
    file = str(tmp_path / "x.h5ad")
    table = pl.DataFrame({"n": range(5)})
    adata = AnnData(filename=file, X=X, obs=table, obsm={"table": table})
    adata.obs_names = list("abcde")
    adata.obs = None
    assert adata.obs is None
    adata.close()
    in_python = ad.read_h5ad(file)
    assert (in_python.shape, in_python.obs.shape) == ((5, 3), (5, 0))
    assert list(in_python.obsm["table"].index) == list("01234")


@pytest.fixture
def table_file(tmp_path):
    obs, var = [f"cell{i}" for i in range(6)], [f"gene{i}" for i in range(4)]
    adata = ad.AnnData(
        X=np.arange(24.0).reshape(6, 4),
        obs=pd.DataFrame({"n": range(6)}, index=obs),
        var=pd.DataFrame({"n": range(4)}, index=var),
        obsm={
            "table": pd.DataFrame({"n": range(6)}, index=obs),
            "array": np.ones((6, 2)),
        },
        varm={"table": pd.DataFrame({"n": range(4)}, index=var)},
    )
    adata.write_h5ad(tmp_path / "python.h5ad")
    return str(tmp_path / "python.h5ad")


def check_tables(adata, obs_names):
    assert list(adata.obs_names) == obs_names
    for main, table in (
        (adata.obs, adata.obsm["table"]),
        (adata.var, adata.varm["table"]),
    ):
        assert list(table.index) == list(main.index)
        assert list(table["n"]) == list(main["n"])


def test_tables(tmp_path, table_file):
    adata = read(table_file, backed="r")
    names = list(adata.obs_names)
    check_tables(adata.to_memory(), names)
    adata.write(str(tmp_path / "all.h5ad"))
    check_tables(ad.read_h5ad(tmp_path / "all.h5ad"), names)
    rows = [4, 0, 5]
    adata.subset(rows, [2, 1], out=str(tmp_path / "some.h5ad"), inplace=False)
    check_tables(ad.read_h5ad(tmp_path / "some.h5ad"), [names[i] for i in rows])


def test_tables_in_place(table_file):
    adata = read(table_file, backed="r+")
    adata.subset([5, 4, 3, 2, 1, 0], [3, 0, 1, 2])
    adata.close()
    names = [f"cell{i}" for i in reversed(range(6))]
    check_tables(ad.read_h5ad(table_file), names)

    adata = read(table_file, backed="r+")
    adata.obs_names = names = [f"other{i}" for i in range(6)]
    adata.obsm["table"] = pl.DataFrame({"n": [5, 4, 3, 2, 1, 0]})
    adata.close()
    check_tables(ad.read_h5ad(table_file), names)


@pytest.mark.parametrize("var_names", [None, ["a", "b", "c"]])
def test_data_set_without_var(tmp_path, var_names):
    adatas = []
    for name, rows in (("1", slice(0, 2)), ("2", slice(2, 5))):
        adata = AnnData(X=X[rows].copy(), filename=str(tmp_path / f"{name}.h5ad"))
        if var_names:
            adata.var_names = var_names
        adatas.append((name, adata))
    dataset = AnnDataSet(
        adatas=adatas, filename=str(tmp_path / "set.h5ad"), add_key="x"
    )
    assert dataset.shape == (5, 3)
    for i, columns in enumerate([slice(None), slice(0, 2), [2, 0]]):
        file = str(tmp_path / f"out{i}.h5ad")
        dataset.to_adata([3, 0], columns, file=file).close()
        in_python = ad.read_h5ad(file)
        np.testing.assert_array_equal(in_python.X, X[[3, 0]][:, columns])
    dataset.close()
    in_python = ad.read_h5ad(tmp_path / "set.h5ad")
    assert in_python.shape == (5, 3)
