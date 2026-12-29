"""Work in forked processes, such as `PyTorch` workers, which have no threads."""

from __future__ import annotations

import multiprocessing
import sys
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
import pytest
from scipy.sparse import random as random_csr

from anndata_rs import AnnData, AnnDataSet, concat, read, read_dataset

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="forking is not safe elsewhere"
)

N_OBS, N_VARS = 1000, 200
ROWS = np.random.default_rng(0).permutation(N_OBS)[:300]
STACKED_ROWS = [1500, 3, 700, 1999]


def create(path: Path) -> Path:
    adata = AnnData(
        filename=path,
        X=random_csr(N_OBS, N_VARS, 0.1, format="csr", random_state=1),
        obs=pl.DataFrame({
            "number": np.arange(N_OBS),
            "text": [f"cell {i}" for i in range(N_OBS)],
            "group": pl.Series(["a", "b"] * (N_OBS // 2), dtype=pl.Categorical),
        }),
        var=dict(number=np.arange(N_VARS)),
        obsm=dict(dense=np.arange(N_OBS * 5.0).reshape(N_OBS, 5)),
    )
    adata.close()
    return path


def in_memory(adata: Any) -> list[Any]:
    return [
        adata.X.toarray(),
        adata.obs["text"],
        adata.obs["group"].astype(str),
        adata.obs_names,
        adata.obsm["dense"],
    ]


def content(adata: AnnData) -> list[Any]:
    return [
        adata.X[:].toarray(),
        adata.X[100:900, :].toarray(),
        adata.X[ROWS, :].toarray(),
        adata.obsm["dense"][:],
        adata.obsm["dense"][ROWS],
        adata.obs["number"],
        adata.obs[:]["text"].to_list(),
        adata.obs[ROWS, 0:2]["text"].to_list(),
        adata.var_names,
        *in_memory(adata.to_memory()),
    ]


def stacked_content(data: AnnDataSet) -> list[Any]:
    selected = data.to_adata(STACKED_ROWS)
    return [
        data.X[:].toarray(),
        data.X[STACKED_ROWS, :].toarray(),
        data.obs["file"].to_list(),
        data.adatas.obs[:]["text"].to_list(),
        data.adatas.obs[900:1100, 0:2]["text"].to_list(),
        data.adatas.obs[STACKED_ROWS, 0:2]["text"].to_list(),
        data.adatas.obsm["dense"][STACKED_ROWS],
        selected.X.toarray(),
        selected.obs["file"],
        selected.obs_names,
    ]


def in_workers(function: Callable[[], list[Any]]) -> list[list[Any]]:
    """Run in two workers, with a timeout."""
    context = multiprocessing.get_context("fork")
    # Inherited, because `function` cannot be pickled.
    connections = [context.Pipe(duplex=False) for _ in range(2)]
    workers = [
        context.Process(
            target=lambda sender=sender: sender.send(function()), daemon=True
        )
        for _, sender in connections
    ]
    for worker in workers:
        worker.start()
    try:
        results = []
        for receiver, sender in connections:
            sender.close()
            assert receiver.poll(60), "the worker hangs"
            results.append(receiver.recv())
        return results
    finally:
        for worker in workers:
            worker.kill()
            worker.join()


def assert_same(results: list[list[Any]], expected: list[Any]) -> None:
    for result in results:
        for x, y in zip(result, expected, strict=True):
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


@pytest.mark.parametrize("mode", ["r", "r+", None])
def test_read(tmp_path: Path, mode: str | None) -> None:
    path = create(tmp_path / "data.h5ad")
    adata = read(path, backed=mode or "r")
    expected = content(adata)
    if mode is None:
        adata.close()
    else:
        assert_same(in_workers(lambda: content(adata)), expected)

    before = path.read_bytes()
    assert_same(in_workers(lambda: content(read(path, backed="r"))), expected)
    if mode == "r+":
        assert_same(in_workers(lambda: content(read(path))), expected)
    if mode is not None:
        assert_same([content(adata)], expected)
    assert before == path.read_bytes()


@pytest.mark.parametrize("mode", ["r", "r+"])
def test_read_dataset(tmp_path: Path, mode: str) -> None:
    paths = [(name, create(tmp_path / f"{name}.h5ad")) for name in "ab"]
    path = tmp_path / "data.h5ads"
    AnnDataSet(adatas=paths, filename=path, add_key="file").close()

    data = read_dataset(path, mode=mode)
    expected = stacked_content(data)
    assert_same(in_workers(lambda: stacked_content(data)), expected)
    assert_same(
        in_workers(lambda: stacked_content(read_dataset(path, mode=mode))), expected
    )


def test_write(tmp_path: Path) -> None:
    path = create(tmp_path / "data.h5ad")
    adata = read(path, backed="r")

    def subset(name: str) -> list[Any]:
        output = tmp_path / f"{name}_{multiprocessing.current_process().name}.h5ad"
        part = adata.subset(ROWS, out=output, inplace=False)
        both = concat([adata, part], join="outer", file=output.with_suffix(".both"))
        return [
            *in_memory(read(output, backed="r").to_memory()),
            both.X[:].toarray(),
            both.obs["text"].to_list(),
        ]

    expected = subset("parent")
    assert_same(in_workers(lambda: subset("worker")), expected)


@pytest.mark.parametrize("ending", ["h5ad", "zarr"])
def test_change(tmp_path: Path, ending: str) -> None:
    """The threads that this process used before don't exist in workers."""

    def change(name: str) -> list[Any]:
        path = tmp_path / f"{name}_{multiprocessing.current_process().name}.{ending}"
        dense = np.arange(N_OBS * 300.0).reshape(N_OBS, 300)
        adata = AnnData(filename=path, X=dense, obsm=dict(old=dense[:, :2]))
        adata.X = dense + 1
        adata.obsm["old"] = dense
        adata.obsm["new"] = dense[:, :50]
        adata.close()
        adata = read(path, backed="r")
        return [adata.X[:], adata.obsm["old"][:], adata.obsm["new"][:]]

    expected = change("parent")
    assert_same(in_workers(lambda: change("worker")), expected)


def test_unsaved_changes(tmp_path: Path) -> None:
    """Workers cannot open files with unsaved changes."""
    path = create(tmp_path / "data.h5ad")
    adata = read(path)
    adata.obsm["new"] = np.ones((N_OBS, 3))
    before = path.read_bytes()

    def error() -> list[str]:
        with pytest.raises(RuntimeError) as info:
            read(path, backed="r")
        return ["in a forked process" in str(info.value)]

    assert_same(in_workers(error), [True])
    assert before == path.read_bytes()

    np.testing.assert_array_equal(adata.obsm["new"][:], np.ones((N_OBS, 3)))
    expected = content(adata)
    adata.close()
    assert_same(in_workers(lambda: content(read(path, backed="r"))), expected)
