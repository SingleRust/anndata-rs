import uuid
from pathlib import Path

import anndata as ad
import hdf5plugin
import numpy as np
import pandas as pd
import polars as pl
import pytest
from scipy.sparse import csr_matrix

from anndata_rs import AnnData, concat, read

# h5py needs the Blosc filter to read what the HDF5 backend writes (importing already does this)
hdf5plugin.register()

BACKENDS = ["hdf5", "zarr"]


def h5ad(dir=Path("./")):
    dir.mkdir(exist_ok=True)
    return str(dir / Path(str(uuid.uuid4()) + ".h5ad"))


class AnnDataFile:
    """A new file, closed at the end."""

    def __init__(self, path):
        self.adata = AnnData(filename=path)

    def __enter__(self):
        return self.adata

    def __exit__(self, *_):
        self.adata.close()


@pytest.mark.parametrize("backend", BACKENDS)
def test_concat_same_object(tmp_path, backend):
    x = np.arange(6).reshape(3, 2)
    names = dict(obs=dict(name=["x", "y", "z"]), var=dict(name=["a", "b"]))
    first = AnnData(X=x, **names, filename=h5ad(tmp_path), backend=backend)
    second = AnnData(X=x + 10, **names, filename=h5ad(tmp_path), backend=backend)
    out = concat([first, second, first, first], file=h5ad(tmp_path), backend=backend)
    np.testing.assert_array_equal(out.X[:], np.concatenate([x, x + 10, x, x]))
    np.testing.assert_array_equal(first.X[:], x)


@pytest.mark.parametrize("join", ["inner", "outer"])
@pytest.mark.parametrize("source", ["memory", "a.h5ad", "a.zarr"])
@pytest.mark.parametrize("target", [None, "b.h5ad", "b.zarr"])
@pytest.mark.parametrize("names", ["shared", "different", "none"])
@pytest.mark.parametrize("array", [np.array, csr_matrix])
def test_same_as_python(tmp_path, join, source, target, names, array):
    def create(n, start):
        x = np.arange(1, n * 4 + 1, dtype="float32").reshape(n, 4)
        adata = ad.AnnData(X=array(x))
        if names != "none":
            columns = [f"g{i + start * (names == 'different')}" for i in range(4)]
            adata.var_names = columns
            adata.obs_names = [f"c{i + start}" for i in range(n)]
            adata.obs["batch"] = np.arange(n) + start
        adata.layers["l"] = adata.X * 2
        adata.obsm["o"] = x[:, :2]
        return adata

    inputs = [create(3, 0), create(2, 10)]
    if ad.__version__.startswith("0.9.") and (names, join) == ("different", "inner"):
        pytest.skip("anndata 0.9 can't concatenate nothing with numpy 2")
    expected = ad.concat(inputs, join=join, fill_value=0)
    if source != "memory":
        for i, adata in enumerate(inputs):
            path = tmp_path / f"{i}{source}"
            with AnnDataFile(path) as file:
                file.X = adata.X
                file.layers["l"] = adata.layers["l"]
                file.obsm["o"] = adata.obsm["o"]
                if names != "none":
                    file.obs = pl.DataFrame({"batch": adata.obs["batch"].to_numpy()})
                    file.obs_names = list(adata.obs_names)
                    file.var_names = list(adata.var_names)
        inputs = [read(tmp_path / f"{i}{source}", backed="r") for i in range(2)]

    out = concat(inputs, join=join, file=target and tmp_path / target)
    if target:
        out.close()
        # With Python, unless its zarr is too old
        out = read(tmp_path / target, backed=None)
    assert out.shape == expected.shape
    assert list(out.obs_names) == list(expected.obs_names)
    # Python sorts them for `outer`
    assert sorted(out.var_names) == sorted(expected.var_names)
    expected = expected[:, list(out.var_names)]
    assert list(out.obs.columns) == list(expected.obs.columns)
    for column in expected.obs:
        assert out.obs[column].to_list() == expected.obs[column].to_list()
    for found, wanted in [
        (out.X, expected.X),
        (out.layers["l"], expected.layers["l"]),
        (out.obsm["o"], expected.obsm["o"]),
    ]:
        found = found if isinstance(found, np.ndarray) else found.toarray()
        wanted = wanted if isinstance(wanted, np.ndarray) else wanted.toarray()
        np.testing.assert_array_equal(found, wanted)


def assert_same_matrix(found, expected):
    assert type(found) is type(expected)
    assert found.dtype == expected.dtype
    if isinstance(found, np.ndarray):
        np.testing.assert_array_equal(found, expected)
        return
    found.check_format()
    assert found.indices.dtype == expected.indices.dtype
    for name in ("indptr", "indices", "data"):
        np.testing.assert_array_equal(getattr(found, name), getattr(expected, name))


def to_matrix(x, kind):
    """`x` as users can have it: some of these can't be stacked as they are."""
    m = csr_matrix(x)
    match kind:
        case "dense":
            return x
        case "fortran":
            return np.asfortranarray(x)
        case "gaps":
            return np.repeat(x, 2, axis=1)[:, ::2]
        case "int64":
            m.indices, m.indptr = m.indices.astype("int64"), m.indptr.astype("int64")
        case "unused":
            # There can be more at the end than `indptr` says
            m.data = np.concatenate([m.data, [7, 7]]).astype(m.dtype)
            m.indices = np.concatenate([m.indices, [0, 0]]).astype(m.indices.dtype)
        case "unsorted":
            for start, end in zip(m.indptr[:-1], m.indptr[1:], strict=True):
                m.data[start:end] = m.data[start:end][::-1].copy()
                m.indices[start:end] = m.indices[start:end][::-1].copy()
            m.has_sorted_indices = m.has_canonical_format = False
    return m


@pytest.mark.parametrize(
    "dtype", ["float32", "float64", "int8", "int64", "uint16", "bool"]
)
@pytest.mark.parametrize(
    "kind", ["csr", "int64", "unused", "unsorted", "dense", "fortran", "gaps", "mixed"]
)
def test_same_genes_in_memory(dtype, kind):
    rng = np.random.default_rng(0)
    parts = [(rng.random((n, 30)) < 0.3).astype(dtype) for n in (5, 0, 1, 40)]
    parts[3] = (parts[3] * rng.integers(1, 9, parts[3].shape)).astype(dtype)
    parts[3][7] = 0
    kinds = ["csr", "unsorted", "int64", "csr"] if kind == "mixed" else [kind] * 4
    inputs = []
    for i, (x, one) in enumerate(zip(parts, kinds, strict=True)):
        adata = ad.AnnData(to_matrix(x, one), layers={"l": to_matrix(x, one)})
        adata.var_names = [f"g{j}" for j in range(30)]
        adata.obs_names = [f"c{i}_{j}" for j in range(len(x))]
        adata.obsm["o"] = to_matrix(x[:, :3], one)
        adata.obsm["three"] = np.stack([x, x], axis=2)
        inputs.append(adata)
    before = [[y.copy() for y in (x.X, x.layers["l"], x.obsm["o"])] for x in inputs]

    out = concat(inputs)
    assert out.shape == (46, 30)
    assert list(out.obs_names) == [name for x in inputs for name in x.obs_names]
    assert list(out.var_names) == list(inputs[0].var_names)
    x = np.concatenate(parts)
    np.testing.assert_array_equal(out.obsm["three"], np.stack([x, x], axis=2))
    is_dense = kind in {"dense", "fortran", "gaps"}
    for found, wanted in [(out.X, x), (out.layers["l"], x), (out.obsm["o"], x[:, :3])]:
        if kind in {"unsorted", "mixed"}:
            np.testing.assert_array_equal(found.toarray(), wanted)
            # Arrays in `obsm` stay as they are
            assert found.has_sorted_indices or found is out.obsm["o"]
        else:
            assert_same_matrix(found, wanted if is_dense else csr_matrix(wanted))

    # Not the same memory, also for a single object
    for result in (out, concat(inputs[:1])):
        for y in (result.X, result.layers["l"], result.obsm["o"]):
            (y if is_dense else y.data)[...] = 0
    for adata, old in zip(inputs, before, strict=True):
        for y, was in zip(
            (adata.X, adata.layers["l"], adata.obsm["o"]), old, strict=True
        ):
            np.testing.assert_array_equal(
                *(z if is_dense else z.toarray() for z in (y, was))
            )


@pytest.mark.parametrize("join", ["inner", "outer"])
@pytest.mark.parametrize("target", [None, "b.h5ad", "b.zarr"])
@pytest.mark.parametrize("kind", ["csr", "unsorted", "dense", "fortran"])
def test_other_genes(tmp_path, join, target, kind):
    """Some of the same lists of genes, others in another order or with other genes."""
    rng = np.random.default_rng(0)
    first = [f"g{i}" for i in range(20)]
    lists = [
        first,
        first,
        first[::-1],
        first[5:],
        [*rng.permutation(first)[:12], "a", "b"],
    ]
    inputs = []
    for i, names in enumerate(lists):
        x = rng.integers(0, 3, (6, len(names))).astype("float32")
        adata = ad.AnnData(to_matrix(x, kind), layers={"l": to_matrix(x * 2, kind)})
        adata.var_names = names
        adata.obs_names = [f"c{i}_{j}" for j in range(6)]
        adata.var["same"] = [f"about {name}" for name in names]
        adata.var["group"] = pd.Categorical([name[-1] for name in names])
        adata.var["number"] = [int(name[1:] or -1) for name in names]
        inputs.append(adata)
    expected = ad.concat(inputs, join=join, fill_value=0)

    out = concat(inputs, join=join, file=target and tmp_path / target)
    if target:
        out.close()
        out = read(tmp_path / target, backed=None)
    names = [x for x in first if all(x in y for y in lists)]
    assert list(out.var_names) == (names if join == "inner" else [*first, "a", "b"])
    expected = expected[:, list(out.var_names)]
    for found, wanted in [(out.X, expected.X), (out.layers["l"], expected.layers["l"])]:
        found, wanted = (
            x if isinstance(x, np.ndarray) else x.toarray() for x in (found, wanted)
        )
        np.testing.assert_array_equal(found, wanted)
    assert list(out.var["same"]) == [f"about {name}" for name in out.var_names]
    assert list(out.var["group"]) == [name[-1] for name in out.var_names]
    assert list(out.var["number"]) == [int(name[1:] or -1) for name in out.var_names]


@pytest.mark.parametrize("backend", BACKENDS)
def test_concat(tmp_path, backend):
    adata1 = AnnData(filename=h5ad(tmp_path), backend=backend)
    adata2 = AnnData(filename=h5ad(tmp_path), backend=backend)
    adata3 = AnnData(filename=h5ad(tmp_path), backend=backend)

    x1 = np.array([
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9],
    ])
    x2 = np.array([
        [1, 2],
        [4, 5],
        [7, 8],
    ])
    x3 = np.array([
        [10, 20],
        [40, 50],
        [70, 80],
        [1, 1],
    ])
    x_merged = np.array([
        [1, 2, 3, 0, 0, 0],
        [4, 5, 6, 0, 0, 0],
        [7, 8, 9, 0, 0, 0],
        [0, 1, 0, 2, 0, 0],
        [0, 4, 0, 5, 0, 0],
        [0, 7, 0, 8, 0, 0],
        [0, 0, 0, 0, 10, 20],
        [0, 0, 0, 0, 40, 50],
        [0, 0, 0, 0, 70, 80],
        [0, 0, 0, 0, 1, 1],
    ])

    df1 = pl.DataFrame(
        {
            "text": ["a", "b", "c"],
            "int16": [2, 5, 8],
        },
        schema={"text": pl.String, "int16": pl.Int16},
    )
    df2 = pl.DataFrame(
        {
            "f32": [2.2, 5.1],
            "text": ["a", "a"],
            "cat": ["a", "a"],
        },
        schema={"f32": pl.Float32, "text": pl.Categorical, "cat": pl.Categorical},
    )
    df3 = pl.DataFrame(
        {
            "text": ["3", "3"],
        },
        schema={"text": pl.String},
    )

    adata1.X = x1
    adata1.obs_names = ["1", "2", "3"]
    adata1.var_names = ["a", "b", "c"]
    adata1.var = df1

    adata2.X = x2
    adata2.obs_names = ["1", "2", "3"]
    adata2.var_names = ["b", "d"]
    adata2.var = df2

    adata3.X = x3
    adata3.obs_names = ["1", "2", "3", "4"]
    adata3.var_names = ["e", "f"]
    adata3.var = df3

    out = h5ad(tmp_path)
    merged = concat([adata1, adata2, adata3], join="outer", file=out)
    assert merged.obs_names == ["1", "2", "3", "1", "2", "3", "1", "2", "3", "4"]
    assert merged.var_names == ["a", "b", "c", "d", "e", "f"]
    np.testing.assert_array_equal(merged.X[:], x_merged)

    merged.close()
    if backend == "hdf5":
        data = ad.read_h5ad(out)
        assert (
            data.var["text"].to_list()
            == pl.Series(["a", "a", "c", "a", "3", "3"], dtype=pl.Categorical).to_list()
        )
        print(data.var["cat"].to_list())
        assert (
            data.var["int16"].array
            == pd.Series([2, 5, 8, pd.NA, pd.NA, pd.NA], dtype="Int16").array
        )
        assert (
            data.var["f32"].array
            == pd.Series([pd.NA, 2.2, pd.NA, 5.1, pd.NA, pd.NA], dtype="Float32").array
        )

    adata1.X = csr_matrix(x1)
    adata2.X = csr_matrix(x2)
    adata3.X = csr_matrix(x3)
    out = h5ad(tmp_path)
    merged = concat([adata1, adata2, adata3], join="outer", file=out)
    assert merged.obs_names == ["1", "2", "3", "1", "2", "3", "1", "2", "3", "4"]
    assert merged.var_names == ["a", "b", "c", "d", "e", "f"]
    np.testing.assert_array_equal(merged.X[:].todense(), x_merged)
