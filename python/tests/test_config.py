"""
Example usage of WriteConfig in anndata_rs Python bindings.

This demonstrates how to configure compression and block size
for dataset writes using thread-local configuration.
"""

import uuid
from pathlib import Path

import anndata as ad
import hdf5plugin
import numpy as np
import polars as pl
import pytest
from scipy import sparse

import anndata_rs

hdf5plugin.register()


def h5ad(dir=Path("./")):
    dir.mkdir(exist_ok=True)
    return str(dir / Path(str(uuid.uuid4()) + ".h5ad"))


def test_config():
    def_config = anndata_rs.get_write_options()
    print(
        f"Compression: {def_config['compression']}, Block size: {def_config['block_size']}"
    )

    # Example 2: Set Gzip compression with custom block size
    anndata_rs.set_write_options({
        "compression": anndata_rs.Compression.gzip(9),
        "block_size": [1024, 1024],
    })
    config = anndata_rs.get_write_options()
    assert config["compression"] == anndata_rs.Compression.gzip(9)
    assert config["block_size"] == [1024, 1024]

    # Example 3: Set only compression
    anndata_rs.set_write_options({
        "compression": anndata_rs.Compression.zstd(10),
    })
    config = anndata_rs.get_write_options()
    assert config["compression"] == anndata_rs.Compression.zstd(10)
    assert config["block_size"] == [1024, 1024]

    anndata_rs.set_write_options({"compression": None, "block_size": None})
    config = anndata_rs.get_write_options()
    assert config["compression"] is None
    assert config["block_size"] is None

    anndata_rs.set_write_options(def_config)
    config = anndata_rs.get_write_options()
    assert config == def_config


def test_compression(tmp_path):
    filename = h5ad(tmp_path)
    anndata_rs.set_write_options({"compression": anndata_rs.Compression.gzip(9)})

    data = anndata_rs.AnnData(X=np.random.rand(100, 100), filename=filename)
    data.obs_names = [str(i) for i in range(100)]
    data.var_names = [str(i) for i in range(100)]
    data.close()

    ad.read_h5ad(filename)
    anndata_rs.set_write_options({"compression": anndata_rs.Compression.zstd(2)})


@pytest.fixture
def without_old():
    anndata_rs.set_write_options({"keep_old": False})
    yield
    anndata_rs.set_write_options({"keep_old": True})


@pytest.mark.parametrize("ending", ["h5ad", "zarr"])
def test_without_old_data(tmp_path, ending, without_old):
    """Large arrays are deleted first, but the result is the same."""
    assert anndata_rs.get_write_options()["keep_old"] is False
    rng = np.random.default_rng(0)
    n, m = 3_000, 200
    file = str(tmp_path / f"x.{ending}")
    table = pl.DataFrame({"a": np.arange(n), "b": [f"text {i}" for i in range(n)]})
    kinds = {
        "dense": lambda: rng.random((n, m)).astype("f4"),
        "sparse": lambda: sparse.random(n, m, 0.2, "csr", "f4", rng),
        "small": lambda: np.ones((n, 1), "i1"),
    }
    adata = anndata_rs.AnnData(filename=file, X=kinds["dense"]())
    adata.obs_names = names = [f"c{i}" for i in range(n)]
    adata.uns["other"] = other = rng.random(1_000)
    for name in kinds:
        adata.obsm[name] = kinds["dense"]()
        adata.layers[name] = kinds["sparse"]()
    adata.obsm["table"] = kinds["dense"]()
    x, elem = adata.X, adata.obsm["dense"]

    expected = {}
    for _ in range(2):
        for name, create in kinds.items():
            adata.obsm[name] = expected["obsm", name] = create()
        adata.layers["dense"] = expected["layers", "dense"] = kinds["dense"]()
        adata.layers["sparse"] = expected["layers", "sparse"] = kinds["sparse"]()
        adata.obsm["table"] = table
        for name in ("dense", "sparse"):
            adata.X = expected_x = kinds[name]()

    def check(adata):
        def same(a, b):
            a, b = (x.toarray() if sparse.issparse(x) else x for x in (a[:], b))
            np.testing.assert_array_equal(a, b)

        same(adata.X, expected_x)
        for (field, name), data in expected.items():
            same(getattr(adata, field)[name], data)
        assert list(adata.obs_names) == names
        np.testing.assert_array_equal(adata.uns["other"], other)

    check(adata)
    del x, elem
    adata.close()
    check(anndata_rs.read(file, backed="r"))
    if ending == "h5ad":
        in_python = ad.read_h5ad(file)
        check(in_python)
        assert list(in_python.obsm["table"]["b"]) == table["b"].to_list()


def test_failure_without_old_data(tmp_path, without_old):
    """Arrays that don't fit are refused before anything is deleted."""
    adata = anndata_rs.AnnData(filename=h5ad(tmp_path), X=np.ones((500, 300)))
    adata.obsm["a"] = np.ones((500, 40))
    for wrong in (np.ones((499, 300)), np.ones((500, 299))):
        with pytest.raises(Exception, match=r"."):
            adata.X = wrong
    with pytest.raises(Exception, match=r"."):
        adata.obsm["a"] = np.ones((499, 40))
    assert adata.X[:].sum() == 150_000
    assert adata.obsm["a"].sum() == 20_000


def test_own_data_without_old_data(tmp_path, without_old):
    """The old data can be the source of the new data."""
    x = np.random.default_rng(0).random((5_000, 100))
    adata = anndata_rs.AnnData(filename=h5ad(tmp_path), X=x)
    adata.X = adata.X[:] * 2
    np.testing.assert_array_equal(adata.X[:], x * 2)
    whole = adata.X
    adata.X = whole[:] + 1
    # Handles from before have the new data
    np.testing.assert_array_equal(whole[:], x * 2 + 1)
