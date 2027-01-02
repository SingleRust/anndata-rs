"""Names, indices, tables with an index, and objects that several threads use."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from typing import TYPE_CHECKING

import anndata as ad
import numpy as np
import pandas as pd
import polars as pl
import pytest
from scipy import sparse

from anndata_rs import AnnData, AnnDataSet, concat, get_write_options, read
from anndata_rs import set_write_options as configure

if TYPE_CHECKING:
    from pathlib import Path

X = np.arange(12.0).reshape(4, 3)
CELLS = list("abcd")

backends = pytest.mark.parametrize("ending", ["h5ad", "zarr"])


def create(path: Path, **parts) -> AnnData:
    adata = AnnData(filename=path, X=X, **parts)
    adata.obs_names = CELLS
    return adata


@backends
def test_errors(tmp_path: Path, ending: str) -> None:
    with pytest.raises(FileNotFoundError):
        read(tmp_path / f"missing.{ending}")
    adata = create(tmp_path / f"x.{ending}", obs=pl.DataFrame({"n": range(4)}))
    for part in (adata.obs, adata.obsm, adata.uns, adata.layers):
        assert "x" not in part
        with pytest.raises(KeyError):
            part["x"]
    for index in (4, -5, [0, 4], np.array([0, -5])):
        with pytest.raises(IndexError):
            adata.X[index, :]
    for wrong in (np.ones(3, bool), [True, False]):
        with pytest.raises(IndexError):
            adata.X[wrong, :]
    with pytest.raises(ValueError, match="cannot take 5 of 4 rows"):
        adata.X.chunk(5, replace=False)
    with pytest.raises(RuntimeError, match="chunk size"):
        adata.chunked_X(0)


@backends
@pytest.mark.parametrize(
    "rows",
    [-1, np.int64(2), np.uint8(1), [-1, 0], np.array([-1, 0]), np.array([1, 3], "u1")],
)
def test_indices(tmp_path: Path, ending: str, rows) -> None:
    adata = create(tmp_path / f"x.{ending}")
    expected = X[rows if np.ndim(rows) else [rows], :]
    np.testing.assert_array_equal(adata.X[rows, :], expected)


@backends
def test_random_rows(tmp_path: Path, ending: str) -> None:
    adata = create(tmp_path / f"x.{ending}")
    rows = adata.X.chunk(4, replace=False)
    np.testing.assert_array_equal(np.sort(rows, axis=0), X)
    assert adata.X.chunk(50).shape == (50, 3)
    empty = AnnData(filename=tmp_path / f"empty.{ending}", X=np.ones((0, 3)))
    with pytest.raises(ValueError, match="of 0 rows"):
        empty.X.chunk(1)


@backends
def test_index_of_tables(tmp_path: Path, ending: str) -> None:
    path = tmp_path / f"x.{ending}"
    table = pd.DataFrame({"n": range(4)}, index=CELLS)
    adata = AnnData(filename=path, X=X, obs=table, obsm={"table": table})
    assert adata.obs_names == CELLS

    # Other names, for the tables in `obsm` too
    adata.obs = table.rename(str.upper)
    assert adata.obs_names == list("ABCD")
    adata.obs = table.reset_index(drop=True) + 1
    assert adata.obs_names == list("ABCD")
    adata.obsm["new"] = table.rename(str.upper)
    for wrong in (table, table.rename(str.upper)[::-1]):
        with pytest.raises(ValueError, match="does not match"):
            adata.obsm["new"] = wrong
        with pytest.raises(ValueError, match="does not match"):
            adata.obsm = {"new": wrong}
    adata.var = pd.DataFrame(index=["x", "y", "z"])
    adata.close()

    found = read(path, backed=None)
    assert list(found.var_names) == ["x", "y", "z"]
    for x in (found.obs, found.obsm["table"], found.obsm["new"]):
        assert list(x.index) == list("ABCD")
    assert list(found.obs["n"]) == [1, 2, 3, 4]


def names_in_file(path: Path) -> dict:
    """Every element."""
    found = read(path, backed=None)
    parts = {k: getattr(found, k) for k in ("obsm", "uns", "layers")}
    return {
        "obs": list(found.obs.columns),
        "x": found.X.tolist(),
        **{k: sorted(x for x in v if x is not None) for k, v in parts.items()},
    }


@backends
@pytest.mark.parametrize(
    "name", ["/X", "../X", "", ".", "a//b", "a/", "zarr.json", "__x"]
)
def test_names(tmp_path: Path, ending: str, name: str) -> None:
    path = tmp_path / f"x.{ending}"
    adata = create(path, obs=pl.DataFrame({"n": range(4)}), uns={"d": {"x": 1}})
    changes = [
        lambda: adata.obsm.__setitem__(name, X),
        lambda: adata.uns.__setitem__(name, X),
        lambda: adata.uns.__setitem__("d", {"x": 1, name: X}),
        lambda: adata.uns.__setitem__("new", {"x": {name: X}}),
        lambda: setattr(adata, "obs", pl.DataFrame({"n": range(4), name: range(4)})),
        lambda: adata.obsm.__setitem__("t", pl.DataFrame({name: range(4)})),
    ]
    if name == "../X":
        # A column can be in a folder called `..`
        changes = changes[: 6 if ending == "zarr" else 4]
    is_allowed = ending == "h5ad" and name in {"zarr.json", "__x"}
    before = {"obs": ["n"], "x": X.tolist(), "obsm": [], "uns": ["d"], "layers": []}
    for change in changes:
        if is_allowed:
            change()
            continue
        with pytest.raises(RuntimeError, match="cannot be the name"):
            change()
    np.testing.assert_array_equal(adata.X[:], X)
    adata.close()
    if not is_allowed:
        assert names_in_file(path) == before
    else:
        found = read(path, "r")
        assert list(found.obs[name]) == [0, 1, 2, 3]
        np.testing.assert_array_equal(found.uns["new"]["x"][name], X)


@backends
def test_column_with_slash(tmp_path: Path, ending: str) -> None:
    """Older versions of Python's `anndata` write these."""
    path = tmp_path / f"x.{ending}"
    table = pl.DataFrame({"CD4/CD8": [1.0, 2.0, 3.0, 4.0], "n": range(4)})
    adata = create(path, obs=table)
    adata.obs["n"] = [1, 1, 1, 1]
    adata.subset([3, 0])
    adata.write(tmp_path / f"copy.{ending}")
    adata.close()
    for x in (path, tmp_path / f"copy.{ending}"):
        assert list(read(x, "r").obs["CD4/CD8"]) == [4.0, 1.0]
        assert list(read(x, None).obs["CD4/CD8"]) == [4.0, 1.0]


@backends
def test_failed_data_set(tmp_path: Path, ending: str) -> None:
    """The objects are still open afterwards."""
    a, b, c = (create(tmp_path / f"{x}.{ending}") for x in "abc")
    a.var_names = b.var_names = ["x", "y", "z"]
    c.var_names = ["x", "y", "other"]
    out = tmp_path / f"all.{ending}s"
    inputs = [("a", a), ("b", tmp_path / f"b.{ending}"), ("c", c)]
    b.close()
    with pytest.raises(RuntimeError, match="var_names"):
        AnnDataSet(inputs, filename=out)
    with pytest.raises(RuntimeError, match="closed"):
        AnnDataSet([("a", a), ("again", a)], filename=out)
    with pytest.raises(FileNotFoundError):
        AnnDataSet([("a", a), ("x", tmp_path / f"no.{ending}")], filename=out)
    for x in (a, c):
        np.testing.assert_array_equal(x.X[:], X)
    assert AnnDataSet(inputs[:2], filename=out).shape == (8, 3)
    assert a.is_closed()


@backends
def test_split_by_categories(tmp_path: Path, ending: str) -> None:
    kinds = pl.Series(["x", "y", "x", "y"], dtype=pl.Categorical)
    adata = create(tmp_path / f"x.{ending}", obs=pl.DataFrame({"kind": kinds}))
    parts = adata.split_obs_by("kind", tmp_path / "parts")
    assert {k: v.obs_names for k, v in parts.items()} == {
        "x": ["a", "c"],
        "y": ["b", "d"],
    }


@backends
def test_block_size(tmp_path: Path, ending: str) -> None:
    """Only for arrays with as many dimensions."""
    before = get_write_options()
    configure({"block_size": [2, 2]})
    try:
        adata = create(tmp_path / f"x.{ending}", obs=pl.DataFrame({"n": range(4)}))
        adata.obsm["x"] = np.ones((4, 2, 2))
    finally:
        configure(before)
    np.testing.assert_array_equal(adata.X[:], X)
    assert adata.obsm["x"].shape == (4, 2, 2)


THREADS = """
import faulthandler, sys, threading
import numpy as np, pandas as pd
from anndata_rs import AnnData, concat, read

faulthandler.dump_traceback_later(60, exit=True)
sys.setswitchinterval(1e-6)
folder, ending = sys.argv[1:]
names = [f"cell {i}" for i in range(300)]
table = pd.DataFrame({"n": range(300), "s": names}, index=names)
a, b = (
    AnnData(filename=f"{folder}/{x}.{ending}", X=np.ones((300, 5)), obs=table) for x in "ab"
)
stop = threading.Event()
errors = []

def repeat(function):
    try:
        while not stop.is_set():
            function()
    except BaseException as e:
        errors.append(e)
        raise

def change():
    a.obs = table

changes = [
    change,
    lambda: a.to_memory(),
    lambda: a.subset(list(range(9)), out=None, inplace=False),
    lambda: (a.shape, str(a), a.obs_names, a.is_closed()),
    lambda: a.obs[:, :],
    lambda: concat([a, b]),
    lambda: concat([b, a]),
]
threads = [threading.Thread(target=repeat, args=(x,)) for x in changes]
for x in threads:
    x.start()
stop.wait(3)
stop.set()
for x in threads:
    x.join()
assert not errors
print("done")
"""


@backends
def test_threads(tmp_path: Path, ending: str) -> None:
    """Without waiting for each other forever."""
    command = [sys.executable, "-c", THREADS, tmp_path, ending]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    assert done.stdout == "done\n", done.stderr


WARNINGS = """
import faulthandler, logging, sys
from anndata_rs import read

faulthandler.dump_traceback_later(60, exit=True)
logging.basicConfig(format="%(levelname)s %(name)s %(message)s", stream=sys.stdout)
adata = read(sys.argv[1], sys.argv[2])
print(sorted(adata.uns.keys()), adata.uns["dict"])
"""


@backends
@pytest.mark.parametrize("mode", ["r", "r+"])
def test_unknown_elements(tmp_path: Path, ending: str, mode: str) -> None:
    """They are skipped with a message, which comes from another thread."""
    if ending == "zarr":
        pytest.importorskip("zarr")
    if ad.__version__.startswith("0.9."):
        pytest.skip("anndata 0.9 can't read records with numpy 2")
    path = tmp_path / f"x.{ending}"
    records = np.array([(1, 2.0)], dtype=[("a", "i4"), ("b", "f4")])
    in_python = ad.AnnData(X, uns={"dict": {"x": 1, "r": records}, "records": records})
    getattr(in_python, f"write_{ending}")(path)
    command = [sys.executable, "-c", WARNINGS, path, mode]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    lines = done.stdout.splitlines()
    assert "['dict'] {'x': 1}" in lines, done.stdout + done.stderr
    found = [x for x in lines if x.startswith("WARNING anndata")]
    assert any("/uns/records" in x for x in found), lines

    # Replacing them works, and all others stay
    adata = read(path, "r+")
    adata.uns["records"] = 5
    adata.close()
    found = getattr(ad, f"read_{ending}")(path)
    assert found.uns["records"] == 5
    assert set(found.uns["dict"]) == {"x", "r"}


def test_labels_without_keys(tmp_path: Path) -> None:
    parts = [create(tmp_path / f"{x}.h5ad") for x in "ab"]
    expected = ["0"] * 4 + ["1"] * 4
    for x in (parts, [x.to_memory() for x in parts]):
        for out in (None, tmp_path / "all.h5ad"):
            found = concat(x, label="part", file=out)
            assert list(found.obs["part"]) == expected
            if out:
                found.close()


def test_concat_categories_in_memory() -> None:
    parts = [
        ad.AnnData(X, obs=pd.DataFrame({"kind": pd.Categorical(kinds)}, index=CELLS))
        for kinds in (list("xyxy"), list("yzzz"))
    ]
    found = concat(parts)
    assert list(found.obs["kind"]) == list("xyxyyzzz")


def test_types_in_memory(tmp_path: Path) -> None:
    obs = pd.DataFrame(
        {
            "kind": pd.Categorical(["x", "y", None, "x"], categories=["y", "x", "z"]),
            "order": pd.Categorical(list("abab"), categories=["b", "a"], ordered=True),
            "whole": pd.array([1, None, 3, 4], dtype="Int64"),
            "flag": pd.array([True, None, False, True], dtype="boolean"),
            "text": list("wxyz"),
            "number": [1.5, 2.5, 3.5, 4.5],
        },
        index=CELLS,
    )
    ad.AnnData(X, obs=obs).write_h5ad(tmp_path / "x.h5ad")
    expected = ad.read_h5ad(tmp_path / "x.h5ad").obs
    found = read(tmp_path / "x.h5ad", "r").to_memory().obs
    # Text depends on the version of pandas
    text = {"text": object}
    pd.testing.assert_frame_equal(found.astype(text), expected.astype(text))


@backends
def test_tables_in_uns(tmp_path: Path, ending: str) -> None:
    """Row names and categories are only in the file, but copies have them too."""
    if ending == "zarr":
        pytest.importorskip("zarr")
    table = pd.DataFrame(
        {
            "kind": pd.Categorical(["b", "a", "b"], ["b", "a", "c"], ordered=True),
            "n": [1.5, 2.5, 3.5],
        },
        index=["x", "y", "z"],
    )
    numbers = table.set_index(pd.Index([5, 3, 1]))
    uns = {"table": table, "in": {"side": {"numbers": numbers, "a": 1}}}
    source = tmp_path / f"x.{ending}"
    getattr(ad.AnnData(X, uns=uns), f"write_{ending}")(source)
    adata = read(source, "r")
    copies = {"memory": adata.to_memory().uns}
    for other in ("h5ad", "zarr"):
        adata.write(tmp_path / f"copy.{other}")
        adata.subset([1, 2], out=tmp_path / f"part.{other}", inplace=False).close()
        for name in ("copy", "part"):
            path = tmp_path / f"{name}.{other}"
            copies[str(path)] = read(path, None).uns
    for name, found in copies.items():
        inside = found["in"]["side"]
        assert inside["a"] == 1, name
        pd.testing.assert_frame_equal(found["table"], table)
        pd.testing.assert_frame_equal(
            inside["numbers"], numbers, check_index_type=False
        )


@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="permissions")
@backends
def test_read_only_folder(tmp_path: Path, ending: str) -> None:
    """Whatever still works there: the old data is never lost."""
    folder = tmp_path / "folder"
    folder.mkdir()
    path = folder / f"x.{ending}"
    create(path, uns={"a": 1}).close()
    other = AnnData(filename=tmp_path / f"y.{ending}", X=X + 1, uns={"a": 2})
    folder.chmod(0o555)
    try:
        try:
            other.write(path)
            expected = 2
        except (OSError, RuntimeError):
            expected = 1
        in_memory = read(path, None)
        assert in_memory.uns["a"] == expected
        np.testing.assert_array_equal(in_memory.X, X + expected - 1)
        adata = read(path)
        adata.obsm["x"] = X
        adata.uns["b"] = 3
        adata.close()
    finally:
        folder.chmod(0o755)
    adata = read(path, "r")
    assert adata.uns["b"] == 3
    np.testing.assert_array_equal(adata.obsm["x"], X)
    assert [x.name for x in folder.iterdir()] == [path.name]


def test_consolidated_while_open(tmp_path: Path) -> None:
    """Python must not see outdated metadata after the next change."""
    zarr = pytest.importorskip("zarr")
    path = tmp_path / "x.zarr"
    ad.AnnData(X, uns={"a": 1}).write_zarr(path)
    adata = read(path)
    for i in range(3):
        zarr.consolidate_metadata(str(path))
        adata.uns["a"] = f"text {i}"
        adata.obsm[f"x{i}"] = X
        in_python = ad.read_zarr(path)
        assert in_python.uns["a"] == f"text {i}"
        assert len(in_python.obsm) == i + 1


@pytest.mark.parametrize("minutes", [0, 20])
def test_unfinished_change_of_other_machine(tmp_path: Path, minutes: int) -> None:
    """It can still run, so it is only finished later, and never ignored."""
    path = tmp_path / "x.zarr"
    adata = create(path, uns={"a": 1, "b": 1})
    adata.uns["new"] = 2
    adata.close()
    folder = path / ".elsewhere-123-0.complete"
    folder.mkdir()
    (path / "uns" / "new").rename(folder / "0")
    change = {"name": "0", "target": "uns/a", "keep": None}
    (folder / "changes.json").write_text(json.dumps([change]))
    before = time.time() - 60 * minutes
    os.utime(folder, (before, before))
    with pytest.raises(
        RuntimeError, match="another program" if minutes == 0 else "was interrupted"
    ):
        read(path, "r")
    if minutes == 0:
        with pytest.raises(RuntimeError, match="another program"):
            read(path, "r+")
        assert folder.exists()
        return
    adata = read(path, "r+")
    assert (adata.uns["a"], adata.uns["b"]) == (2, 1)
    assert not folder.exists()


@pytest.fixture
def web_server(tmp_path: Path):
    command = [sys.executable, "-u", "-m", "http.server", "0", "--bind", "127.0.0.1"]
    server = subprocess.Popen(
        command,
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    try:
        port = server.stdout.readline().split("port ")[1].split()[0]
        yield f"http://127.0.0.1:{port}"
    finally:
        server.kill()
        server.wait()


def test_http(tmp_path: Path, web_server: str) -> None:
    """Without a way to list files, the metadata has to be consolidated."""
    zarr = pytest.importorskip("zarr")
    obs = pd.DataFrame({"kind": pd.Categorical(list("xyxy"))}, index=CELLS)
    uns = {"a": 1, "d": {"e": {"f": 2}}}
    in_python = ad.AnnData(X, obs=obs, uns=uns, obsm={"x": X}, layers={"y": X})
    in_python.write_zarr(tmp_path / "x.zarr")
    zarr.consolidate_metadata(str(tmp_path / "x.zarr"))
    adata = read(f"{web_server}/x.zarr", "r")
    for x in (adata.X[:], adata.obsm["x"], adata.layers["y"]):
        np.testing.assert_array_equal(x, X)
    names = adata.uns.keys()
    assert {x: adata.uns[x] for x in names} == uns
    pd.testing.assert_frame_equal(adata.to_memory().obs, obs)
    with pytest.raises(RuntimeError, match="no zarr store"):
        read(f"{web_server}/missing.zarr", "r")


def test_messages_do_not_block(tmp_path: Path) -> None:
    """Reading elsewhere while the main thread is busy."""
    records = np.array([(1, 2.0)], dtype=[("a", "i4"), ("b", "f4")])
    ad.AnnData(X, uns={str(i): records for i in range(50)}).write_h5ad(
        tmp_path / "x.h5ad"
    )
    shapes = []
    threads = [
        threading.Thread(
            target=lambda: shapes.append(read(tmp_path / "x.h5ad", "r").shape)
        )
        for _ in range(4)
    ]
    for x in threads:
        x.start()
    for x in threads:
        x.join(60)
    assert shapes == [(4, 3)] * 4


@pytest.mark.parametrize("n", [3, 40_000])
def test_order_in_memory(tmp_path, n):
    """Arrays with gaps, in another order, or that belong to others. Large ones are copied in parallel."""
    rng = np.random.default_rng(0)
    x = rng.random((n, 60))
    arrays = {
        "c": x,
        "fortran": np.asfortranarray(x),
        "gaps": np.repeat(x, 2, axis=0)[::2],
        "columns": np.repeat(x, 2, axis=1)[:, ::2],
        "reversed": x[::-1][:, ::-1],
        "read only": np.broadcast_to(x[:1], x.shape),
        "bool": x > 0.5,
        "small": (x * 100).astype("i1"),
        "3d": np.asfortranarray(x.reshape(n, 6, 10)),
    }
    adata = AnnData(filename=str(tmp_path / "x.h5ad"), X=x)
    for name, array in arrays.items():
        adata.obsm[name] = array
        array_found = adata.obsm[name]
        assert array_found.dtype == array.dtype
        np.testing.assert_array_equal(array_found, array, err_msg=name)


@pytest.mark.parametrize("index", ["int32", "int64"])
@pytest.mark.parametrize("kind", ["csr", "csc"])
def test_sparse_with_gaps(tmp_path, kind, index):
    """The arrays of a matrix can be parts of others. They stay as they are."""
    x = sparse.random(3_000, 700, 0.8, kind, "f4", np.random.default_rng(0))
    parts = [x.data, x.indices.astype(index), x.indptr.astype(index)]
    whole = [np.repeat(part, 2) for part in parts]
    before = [part.copy() for part in whole]
    y = getattr(sparse, f"{kind}_matrix")(x.shape, dtype="f4")
    y.data, y.indices, y.indptr = (part[::2] for part in whole)
    adata = AnnData(filename=str(tmp_path / "x.h5ad"), X=y)
    assert (adata.X[:] != x).nnz == 0
    for part, expected in zip(whole, before, strict=True):
        np.testing.assert_array_equal(part, expected)


@pytest.mark.parametrize("n", [4, 5_000])
@pytest.mark.parametrize("kind", ["csr", "csc"])
def test_invalid_sparse(tmp_path, kind, n):
    """Matrices with wrong indices are refused, wherever they are."""
    create = getattr(sparse, f"{kind}_matrix")
    adata = AnnData(filename=str(tmp_path / "x.h5ad"))
    for at in (0, n // 2, n - 1):
        for wrong in (-1, 6, 2**31 - 1):
            indices = np.tile([1, 3, 5], n).astype("i4")
            indices[3 * at + (0 if wrong < 0 else 2)] = wrong
            shape = (n, 6) if kind == "csr" else (6, n)
            x = create(shape, dtype="f4")
            x.data = np.ones(n * 3, "f4")
            x.indices, x.indptr = indices, np.arange(n + 1, dtype="i4") * 3
            x.has_sorted_indices = x.has_canonical_format = True
            with pytest.raises(ValueError, match=r"ind|range|sorted"):
                adata.uns["x"] = x
            assert "x" not in adata.uns
