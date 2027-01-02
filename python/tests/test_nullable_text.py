"""Files with text as Python writes it with pandas 3: values and a mask."""

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import polars as pl
import pytest
from scipy import sparse

from anndata_rs import AnnDataSet, concat, read

# Before 0.11, `anndata` can't write it. 0.11 can, but not with pandas 3, see conftest.py
IS_PANDAS_3 = int(pd.__version__.split(".")[0]) >= 3
if not hasattr(ad, "settings") or (IS_PANDAS_3 and not pd.options.future.infer_string):
    pytest.skip("this anndata can't write such files", allow_module_level=True)

N = 6


@pytest.fixture(autouse=True)
def nullable_text():
    """With older pandas, `anndata` writes this format only if asked."""
    with ad.settings.override(allow_write_nullable_strings=True):
        yield


def table(prefix="cell"):
    names = pd.Index([f"{prefix}{i}" for i in range(N)], dtype="string")
    return pd.DataFrame(
        {
            "text": pd.array(["a", "", "ü", "d", "e", "f"], dtype="string"),
            "gaps": pd.array(["a", None, "c", "d", "e", "f"], dtype="string"),
            "kind": pd.Categorical(["x", "y", None, "x", "y", "x"]),
            "n": np.arange(N),
        },
        index=names,
    )


def write(file, prefix="cell", *, tables=True):
    adata = ad.AnnData(
        sparse.random(N, 3, 0.5, "csr", dtype="float32", random_state=0),
        obs=table(prefix),
        var=pd.DataFrame(index=pd.Index(["g0", "g1", "g2"], dtype="string")),
    )
    if tables:
        adata.obsm["table"] = table(prefix)
    adata.uns["words"] = pd.array(["a", "b"], dtype="string")
    adata.write_h5ad(file, convert_strings_to_categoricals=False)
    with h5py.File(file) as f:
        for x in (
            f["obs/_index"],
            f["obs/text"],
            f["obs/gaps"],
            f["var/_index"],
            f["uns/words"],
        ):
            assert x.attrs["encoding-type"] == "nullable-string-array"
    return file


def check(found, rows=range(N)):
    expected = pl.from_pandas(table().reset_index(drop=True))[list(rows)]
    assert found.columns == expected.columns
    for name in expected.columns:
        assert found[name].to_list() == expected[name].to_list()


@pytest.mark.parametrize("backed", ["r", "r+"])
def test_read(tmp_path, backed):
    adata = read(write(tmp_path / "x.h5ad"), backed=backed)
    assert list(adata.obs_names) == [f"cell{i}" for i in range(N)]
    assert list(adata.var_names) == ["g0", "g1", "g2"]
    assert list(adata.obs_ix(["cell4", "cell1"])) == [4, 1]
    check(adata.obs[:])
    check(adata.obs[[4, 1], :], [4, 1])
    check(adata.obsm["table"])
    assert list(adata.uns["words"]) == ["a", "b"]

    in_memory = adata.to_memory()
    assert list(in_memory.obs_names) == list(adata.obs_names)
    assert in_memory.obs["text"].tolist() == table()["text"].tolist()
    assert in_memory.obs["gaps"].isna().tolist() == [i == 1 for i in range(N)]


def test_edit(tmp_path):
    """Python can still read a file that was changed in place."""
    file = write(tmp_path / "x.h5ad")
    adata = read(file, backed="r+")
    adata.obs["new"] = np.arange(N)
    adata.subset([4, 1], None)
    adata.close()
    in_python = ad.read_h5ad(file)
    assert list(in_python.obs_names) == ["cell4", "cell1"]
    assert list(in_python.obsm["table"].index) == ["cell4", "cell1"]
    assert in_python.obs["text"].tolist() == ["e", ""]
    assert in_python.obs["gaps"].isna().tolist() == [False, True]
    assert in_python.obs["new"].tolist() == [4, 1]

    adata = read(file, backed="r+")
    adata.obs_names = ["a", "b"]
    adata.close()
    assert list(ad.read_h5ad(file).obs_names) == ["a", "b"]


def test_copy_and_combine(tmp_path):
    files = [write(tmp_path / f"{x}.h5ad", x) for x in "ab"]
    names = [f"{x}{i}" for x in "ab" for i in range(N)]
    read(files[0], backed="r").write(tmp_path / "copy.h5ad")
    assert list(ad.read_h5ad(tmp_path / "copy.h5ad").obs_names) == names[:N]

    data = AnnDataSet(
        adatas=[(x.stem, x) for x in files], filename=tmp_path / "s.h5ads"
    )
    assert list(data.obs_names) == names
    gaps = ["a", None, "c", "d", "e", "f"]
    assert data.adatas.obs["gaps"].to_list() == gaps * 2
    data.close()

    # `concat` cannot join tables with text
    files = [write(tmp_path / f"{x}2.h5ad", x, tables=False) for x in "ab"]
    joined = concat([read(x, backed="r") for x in files], file=tmp_path / "joined.h5ad")
    assert list(joined.obs_names) == names
