"""Reads in forked processes, such as PyTorch workers, which have no threads."""
import multiprocessing
import sys

import numpy as np
import pytest
from anndata_rs import AnnData, AnnDataSet, read, read_dataset
from scipy.sparse import random as random_csr

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="forking is not safe elsewhere"
)

N_OBS, N_VARS = 1000, 200
# Set before forking, cannot be pickled.
INHERITED = None


def create(path):
    adata = AnnData(
        filename=path,
        X=random_csr(N_OBS, N_VARS, 0.1, format="csr", random_state=1),
        obs=dict(number=np.arange(N_OBS), text=[f"cell {i}" for i in range(N_OBS)]),
        var=dict(number=np.arange(N_VARS)),
        obsm=dict(dense=np.arange(N_OBS * 5.0).reshape(N_OBS, 5)),
    )
    adata.close()
    return path


def content(adata):
    rows = np.random.default_rng(0).permutation(N_OBS)[:300]
    return [
        adata.X[:].toarray(),
        adata.X[100:900, :].toarray(),
        adata.X[rows, :].toarray(),
        np.asarray(adata.obsm["dense"][:]),
        np.asarray(adata.obsm["dense"][rows]),
        np.asarray(adata.obs["number"]),
        np.asarray(adata.obs[:]["text"].to_list()),
        np.asarray(adata.obs[rows, 0:2]["text"].to_list()),
        np.asarray(adata.var_names),
    ]


def read_inherited(_):
    return content(INHERITED)


def read_new(args):
    path, options = args
    return content(read(path, **options))


def stacked_content(data):
    rows = [1500, 3, 700, 1999]
    return [
        data.X[:].toarray(),
        data.X[rows, :].toarray(),
        np.asarray(data.obs["file"].to_list()),
        np.asarray(data.adatas.obs[rows, 0:2]["text"].to_list()),
        np.asarray(data.adatas.obsm["dense"][rows]),
    ]


def stacked_inherited(_):
    return stacked_content(INHERITED)


def stacked_new(args):
    path, mode = args
    return stacked_content(read_dataset(path, mode=mode))


def in_workers(function, argument=None):
    """Run in two workers, with a timeout."""
    with multiprocessing.get_context("fork").Pool(2) as pool:
        return pool.map_async(function, [argument] * 4, chunksize=1).get(timeout=60)


def assert_same(results, expected):
    for result in results:
        for x, y in zip(result, expected, strict=True):
            np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("mode", ["r", "r+", None])
def test_read_in_worker(tmp_path, mode):
    global INHERITED
    path = create(tmp_path / "data.h5ad")
    adata = read(path, backed=mode or "r")
    expected = content(adata)
    if mode is None:
        adata.close()
    else:
        INHERITED = adata
        assert_same(in_workers(read_inherited), expected)

    before = path.read_bytes()
    assert_same(in_workers(read_new, (path, dict(backed="r"))), expected)
    if mode == "r+":
        assert_same(in_workers(read_new, (path, {})), expected)
    if mode is not None:
        assert_same([content(adata)], expected)
    assert before == path.read_bytes()


@pytest.mark.parametrize("mode", ["r", "r+"])
def test_read_dataset_in_worker(tmp_path, mode):
    global INHERITED
    paths = [(name, create(tmp_path / f"{name}.h5ad")) for name in "ab"]
    path = tmp_path / "data.h5ads"
    AnnDataSet(adatas=paths, filename=path, add_key="file").close()

    INHERITED = read_dataset(path, mode=mode)
    expected = stacked_content(INHERITED)
    assert_same(in_workers(stacked_inherited), expected)
    assert_same(in_workers(stacked_new, (path, mode)), expected)


def test_unsaved_changes(tmp_path):
    """Workers cannot open files with unsaved changes."""
    path = create(tmp_path / "data.h5ad")
    adata = read(path)
    adata.obsm["new"] = np.ones((N_OBS, 3))
    before = path.read_bytes()
    with pytest.raises(RuntimeError, match="in a forked process"):
        in_workers(read_new, (path, dict(backed="r")))
    assert before == path.read_bytes()

    np.testing.assert_array_equal(adata.obsm["new"][:], np.ones((N_OBS, 3)))
    expected = content(adata)
    adata.close()
    assert_same(in_workers(read_new, (path, dict(backed="r"))), expected)
