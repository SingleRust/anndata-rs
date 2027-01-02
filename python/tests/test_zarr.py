"""Zarr stores: file names, read-only mode, other formats, Python `anndata`, `s3://`."""

import os
import subprocess
import sys
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

import anndata as ad
import hdf5plugin
import numpy as np
import polars as pl
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse import random as random_sparse

from anndata_rs import (
    AnnData,
    AnnDataSet,
    Compression,
    concat,
    get_write_options,
    read,
    set_write_options,
)

# h5py needs the Blosc filter to read what the HDF5 backend writes (importing already does this)
hdf5plugin.register()

# Older versions can't read format 3, which we write
IS_ZARR_3 = find_spec("zarr") and not version("zarr").startswith("2.")
N_OBS, N_VARS = 300, 40
ROWS = np.random.default_rng(0).permutation(N_OBS)[:90]


def create(path, **kwargs) -> AnnData:
    return AnnData(
        filename=path,
        X=random_sparse(N_OBS, N_VARS, 0.2, format="csr", random_state=1),
        obs=pl.DataFrame({
            "number": np.arange(N_OBS),
            "text": [f"cell {i}" for i in range(N_OBS)],
            "group": pl.Series(["a", "b"] * (N_OBS // 2), dtype=pl.Categorical),
        }),
        var=dict(number=np.arange(N_VARS)),
        obsm=dict(dense=np.arange(N_OBS * 5.0).reshape(N_OBS, 5)),
        uns=dict(a=1, b=dict(c="text")),
        **kwargs,
    )


def load(path) -> ad.AnnData:
    """Read with Python `anndata` if possible."""
    if Path(path).suffix == ".h5ad":
        return ad.read_h5ad(path)
    return ad.read_zarr(path) if IS_ZARR_3 else read(path, backed=None)


def assert_same(found, expected) -> None:
    """Backed or not."""
    for rows in (slice(None), slice(20, 250), ROWS):
        for name in ("X", "dense"):
            pair = [x.X if name == "X" else x.obsm[name] for x in (found, expected)]
            pair = [x[rows, :] for x in pair]
            pair = [x.toarray() if hasattr(x, "toarray") else x for x in pair]
            np.testing.assert_array_equal(*pair)
    for name in ("number", "text", "group"):
        pair = [np.asarray(x.obs[name]).astype(str) for x in (found, expected)]
        np.testing.assert_array_equal(*pair)
    assert list(found.obs_names) == list(expected.obs_names)
    assert list(found.var_names) == list(expected.var_names)
    assert found.uns["a"] == expected.uns["a"] == 1


@pytest.mark.parametrize("to_path", [str, Path])
def test_backend_of_names(tmp_path, to_path):
    for name, backend, expected in [
        ("a.zarr", None, "zarr"),
        ("a.h5ad", None, "hdf5"),
        ("a", None, "hdf5"),
        ("b.h5ad", "zarr", "zarr"),
        ("b.zarr", "hdf5", "hdf5"),
        ("b", "zarr", "zarr"),
    ]:
        path = to_path(tmp_path / name)
        adata = create(path, backend=backend)
        assert adata.backend == expected
        assert Path(path).is_dir() == (expected == "zarr")
        adata.close()
        # Folders are zarr, also with other names
        found = read(path, backend=None if name != "b.zarr" else backend)
        assert found.backend == expected
        found.close()
    with pytest.raises(Exception, match="nknown backend"):
        create(tmp_path / "c", backend="other")


def test_read_only(tmp_path):
    path = tmp_path / "a.zarr"
    create(path).close()
    expected = load(path)
    ones = np.ones((N_OBS, N_VARS))

    def change(adata, name, value):
        adata.obsm[name] = value

    for f in [
        lambda x: setattr(x, "X", ones),
        lambda x: setattr(x, "obs", dict(a=np.arange(N_OBS))),
        lambda x: change(x, "dense", ones),
        lambda x: change(x, "new", ones),
        lambda x: x.subset(slice(10)),
    ]:
        adata = read(path, backed="r")
        with pytest.raises(Exception, match="read only|read-only"):
            f(adata)
        adata.close()
    assert_same(load(path), expected)
    assert list(read(path, backed="r").obsm.keys()) == ["dense"]

    adata = read(path)
    adata.obsm["new"] = ones
    adata.close()
    np.testing.assert_array_equal(load(path).obsm["new"], ones)


@pytest.mark.parametrize("backed", ["r", "r+", None])
@pytest.mark.parametrize("name", ["a.zarr", "a.h5ad"])
def test_missing(tmp_path, backed, name):
    with pytest.raises((OSError, RuntimeError)):
        read(tmp_path / name, backed=backed)
    assert not (tmp_path / name).exists()


def test_other_folders_are_kept(tmp_path):
    (tmp_path / "notes.txt").write_text("text")
    adata = create(tmp_path / "a.h5ad")
    for f in [
        lambda: AnnData(filename=tmp_path),
        lambda: adata.write(tmp_path),
        lambda: adata.copy(tmp_path, backend="zarr"),
        lambda: concat([adata, adata], file=tmp_path),
    ]:
        with pytest.raises(Exception, match="not a zarr store"):
            f()
    assert sorted(os.listdir(tmp_path)) == ["a.h5ad", "notes.txt"]


@pytest.mark.parametrize("name", ["a.zarr", "a.h5ad"])
def test_inputs_are_not_overwritten(tmp_path, monkeypatch, name):
    path = tmp_path / name
    adata = create(path)
    expected = adata.to_memory()
    monkeypatch.chdir(tmp_path)
    for output in [path, Path(name), tmp_path / "x" / ".." / name]:
        (tmp_path / "x").mkdir(exist_ok=True)
        for f in [
            lambda x: adata.write(x),
            lambda x: adata.copy(x),
            lambda x: adata.subset(slice(0, 5), out=x, inplace=False),
            lambda x: concat([adata, adata], file=x),
            lambda x: AnnDataSet([("a", adata)], filename=x),
        ]:
            with pytest.raises(Exception, match="cannot overwrite"):
                f(output)
    assert_same(adata, expected)


@pytest.mark.parametrize("source", ["zarr", "h5ad"])
@pytest.mark.parametrize("target", ["zarr", "h5ad"])
def test_other_formats(tmp_path, source, target):
    adata = create(tmp_path / f"a.{source}")
    expected = adata.to_memory()

    adata.write(tmp_path / f"b.{target}")
    assert_same(load(tmp_path / f"b.{target}"), expected)
    assert_same(read(tmp_path / f"b.{target}", backed=None), expected)
    copy = adata.copy(tmp_path / f"c.{target}")
    assert_same(copy, expected)

    part = adata.subset(ROWS, out=tmp_path / f"d.{target}", inplace=False)
    np.testing.assert_array_equal(part.X[:].toarray(), expected.X[ROWS].toarray())

    joined = concat([adata, adata], file=tmp_path / f"e.{target}")
    np.testing.assert_array_equal(joined.X[N_OBS:, :].toarray(), expected.X.toarray())

    data = AnnDataSet([("a", copy), ("b", part)], filename=tmp_path / f"f.{target}s")
    rows = [N_OBS + 5, 3]
    picked = expected.X[[ROWS[5], 3]].toarray()
    selected = data.to_adata(rows, file=tmp_path / f"g.{target}")
    np.testing.assert_array_equal(selected.X[:].toarray(), picked)
    data.close()


def test_split(tmp_path):
    for backend in ("zarr", "h5ad"):
        adata = create(tmp_path / f"a.{backend}")
        parts = adata.split_obs_by("group", tmp_path / backend)
        assert sorted(parts) == ["a", "b"]
        assert sorted(os.listdir(tmp_path / backend)) == [
            f"a.{backend}",
            f"b.{backend}",
        ]
        odd = adata.to_memory().X[1::2].toarray()
        np.testing.assert_array_equal(parts["b"].X[:].toarray(), odd)


def test_mixed_formats(tmp_path):
    adatas = [create(tmp_path / "a.zarr"), create(tmp_path / "a.h5ad")]
    with pytest.raises(Exception, match="hdf5"):
        concat(adatas, file=tmp_path / "b.zarr")
    with pytest.raises(Exception, match="hdf5"):
        AnnDataSet([("a", adatas[0]), ("b", adatas[1])], filename=tmp_path / "c.zarrs")
    # Still open
    assert [x.X[:].shape for x in adatas] == [(N_OBS, N_VARS)] * 2


def write_in_python(data: ad.AnnData, path, zarr_format) -> None:
    pytest.importorskip("zarr")
    if IS_ZARR_3:
        with ad.settings.override(zarr_write_format=zarr_format):
            data.write_zarr(path)
    elif zarr_format == 2:
        data.write_zarr(path)
    else:
        pytest.skip("needs zarr 3")


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_compressions(tmp_path, zarr_format):
    """Python can read each of them, also in its own stores."""
    path = tmp_path / "a.zarr"
    expected = create(tmp_path / "a.h5ad").to_memory()
    write_in_python(expected, path, zarr_format)
    options = get_write_options()
    try:
        for i, compression in enumerate([
            None,
            Compression.auto(),
            Compression.lz4(),
            Compression.gzip(),
            Compression.zstd(22),
        ]):
            set_write_options({"compression": compression})
            adata = read(path)
            adata.X = expected.X = random_sparse(
                N_OBS, N_VARS, 0.2, "csr", random_state=i
            )
            adata.obsm["dense"] = expected.obsm["dense"] = expected.obsm["dense"] + 1
            adata.obs["text"] = expected.obs["text"] = [
                f"{i} {x}" for x in range(N_OBS)
            ]
            adata.close()
            assert_same(ad.read_zarr(path), expected)
            assert_same(read(path, backed="r"), expected)
    finally:
        set_write_options(options)


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_python_anndata(tmp_path, zarr_format):
    path = tmp_path / "a.zarr"
    expected = create(tmp_path / "a.h5ad").to_memory()
    write_in_python(expected, path, zarr_format)
    assert (path / ".zgroup").exists() == (zarr_format == 2)
    assert (path / "zarr.json").exists() == (zarr_format == 3)
    assert_same(read(path, backed="r"), expected)
    assert_same(read(path, backed=None), expected)

    # Changes keep the version, and Python reads them
    adata = read(path)
    adata.obsm["dense"] = adata.obsm["dense"][:] + 1
    adata.obsm["sparse"] = csr_matrix(np.eye(N_OBS))
    adata.uns["new"] = "text"
    adata.close()
    expected.obsm["dense"] = expected.obsm["dense"] + 1
    found = ad.read_zarr(path)
    assert_same(found, expected)
    np.testing.assert_array_equal(found.obsm["sparse"].toarray(), np.eye(N_OBS))
    assert found.uns["new"] == "text"
    names = {x.name for x in path.rglob("*")}
    assert (".zarray" in names, "zarr.json" in names) == (
        zarr_format == 2,
        zarr_format == 3,
    )


# In its own process: the other code holds the GIL while it waits for an answer
SERVER = r"""
import re, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit

objects = {}

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *args): pass
    def answer(self, status, data=b"", **headers):
        self.send_response(status)
        for k, v in {"Content-Length": len(data), "ETag": '"0"',
                     "Last-Modified": "Wed, 01 Jan 2020 00:00:00 GMT", **headers}.items():
            self.send_header(k.replace("_", "-"), str(v))
        self.end_headers()
        if self.command != "HEAD": self.wfile.write(data)
    def handle_all(self):
        url = urlsplit(self.path)
        key = unquote(url.path).removeprefix("/data").lstrip("/")
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if "Credential=test-key/" not in self.headers.get("Authorization", ""):
            return self.answer(403)
        if self.command == "PUT":
            objects[key] = body
            return self.answer(200)
        if self.command == "DELETE":
            objects.pop(key, None)
            return self.answer(204)
        if self.command == "POST":
            keys = re.findall("<Key>(.*?)</Key>", body.decode())
            for k in keys: objects.pop(k, None)
            text = "".join(f"<Deleted><Key>{k}</Key></Deleted>" for k in keys)
            return self.answer(200, f"<DeleteResult>{text}</DeleteResult>".encode())
        if not key:
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            prefix, dirs, text = query.get("prefix", ""), set(), ""
            for k in sorted(objects):
                if not k.startswith(prefix): continue
                first, slash, _ = k[len(prefix):].partition("/")
                if slash and "delimiter" in query: dirs.add(prefix + first + "/")
                else: text += (f'<Contents><Key>{k}</Key><Size>{len(objects[k])}</Size><ETag>"0"</ETag>'
                               "<LastModified>2020-01-01T00:00:00.000Z</LastModified></Contents>")
            text += "".join(f"<CommonPrefixes><Prefix>{d}</Prefix></CommonPrefixes>" for d in sorted(dirs))
            text = f"<ListBucketResult><IsTruncated>false</IsTruncated>{text}</ListBucketResult>"
            return self.answer(200, text.encode())
        if key not in objects: return self.answer(404)
        data = objects[key]
        if (r := self.headers.get("Range")) is None: return self.answer(200, data)
        a, b = r.removeprefix("bytes=").split("-")
        n = len(data)
        a, b = (max(n - int(b), 0), n - 1) if not a else (int(a), min(int(b or n), n - 1))
        self.answer(206, data[a:b + 1], Content_Range=f"bytes {a}-{b}/{n}")
    do_GET = do_HEAD = do_PUT = do_DELETE = do_POST = handle_all

server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
print(server.server_port, flush=True)
server.serve_forever()
"""


@pytest.fixture
def s3(monkeypatch):
    server = subprocess.Popen(
        [sys.executable, "-c", SERVER], stdout=subprocess.PIPE, text=True
    )
    try:
        for name, value in dict(
            AWS_ENDPOINT_URL=f"http://127.0.0.1:{server.stdout.readline().strip()}",
            AWS_ALLOW_HTTP="true",
            AWS_ACCESS_KEY_ID="test-key",
            AWS_SECRET_ACCESS_KEY="test-secret",
            AWS_REGION="eu-test-1",
        ).items():
            monkeypatch.setenv(name, value)
        yield "s3://data"
    finally:
        server.kill()
        server.wait()


@pytest.mark.parametrize("to_path", [str, Path])
def test_s3(tmp_path, s3, to_path):
    local = create(tmp_path / "a.h5ad")
    expected = local.to_memory()
    url = to_path(f"{s3}/folder/a")
    local.write(url)

    adata = read(url, backed="r")
    assert adata.backend == "zarr"
    assert_same(adata, expected)
    with pytest.raises(Exception, match="read only|read-only"):
        adata.obsm["new"] = np.ones((N_OBS, 2))
    adata.close()

    adata = read(url)
    adata.obsm["new"] = np.ones((N_OBS, 2))
    adata.close()
    found = read(url, backed=None)
    assert isinstance(found, ad.AnnData)
    assert_same(found, expected)
    np.testing.assert_array_equal(found.obsm["new"], np.ones((N_OBS, 2)))

    adata = read(url, backed="r")
    adata.write(tmp_path / "b.zarr")
    assert_same(load(tmp_path / "b.zarr"), expected)
    with pytest.raises(Exception, match="cannot overwrite"):
        adata.write(url)
    for backed in ("r", None):
        with pytest.raises(RuntimeError, match="no zarr store"):
            read(to_path(f"{s3}/folder/missing"), backed=backed)
