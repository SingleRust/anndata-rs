"""If a change fails or the program is killed, the old data stays."""

from __future__ import annotations

import subprocess
import sys
import time
from typing import TYPE_CHECKING

import hdf5plugin
import numpy as np
import pytest

from anndata_rs import AnnData, read

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="needs signals")

hdf5plugin.register()

SHAPE = (2000, 50)
NAMES = [f"cell {i}" for i in range(SHAPE[0])]

# Files cannot grow, as if the disk is full
CHANGE_WITHOUT_SPACE = """
import resource, signal, sys, os
from pathlib import Path
import numpy as np
from anndata_rs import read

path, name = Path(sys.argv[1]), sys.argv[2]
n = 2000
big = np.random.default_rng(0).random((n, 500))
changes = {
    "x": lambda: setattr(adata, "X", big[:, :50]),
    "obsm": lambda: adata.obsm.__setitem__("x", big),
    "new": lambda: adata.obsm.__setitem__("new", big),
    "uns": lambda: adata.uns.__setitem__("x", dict(a=1, b=big)),
    "names": lambda: setattr(adata, "obs_names", [os.urandom(100).hex() for _ in range(n)]),
}
adata = read(path)
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
size = os.path.getsize(path) if path.is_file() else 0
resource.setrlimit(resource.RLIMIT_FSIZE, (size + 20_000, resource.RLIM_INFINITY))
try:
    changes[name]()
except Exception:
    assert adata.X[3, 0] == 0
    adata.close()
    print("failed")
"""

CHANGE_FOREVER = """
import sys
import numpy as np
from anndata_rs import read

adata = read(sys.argv[1])
print("ready", flush=True)
i = 0
while True:
    i += 1
    adata.obsm["x"] = np.full((2000, 10 + i % 90), float(i))
    adata.uns["x"] = dict(a=np.full(1000 * (i % 9 + 1), i), b=i)
    adata.obs_names = [f"{i}_{j}" for j in range(2000)]
"""


def create(path: Path) -> None:
    adata = AnnData(filename=path, X=np.zeros(SHAPE), obsm=dict(x=np.ones(SHAPE)))
    adata.obs_names = NAMES
    adata.uns["x"] = dict(a=np.zeros(1000), b=0)
    adata.close()


@pytest.mark.parametrize("ending", ["h5ad", "zarr"])
@pytest.mark.parametrize("name", ["x", "obsm", "new", "uns", "names"])
def test_no_space(tmp_path: Path, name: str, ending: str) -> None:
    path = tmp_path / f"data.{ending}"
    create(path)
    command = [sys.executable, "-c", CHANGE_WITHOUT_SPACE, path, name]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    assert done.stdout == "failed\n", done.stderr

    adata = read(path, backed=None)
    np.testing.assert_array_equal(adata.X, np.zeros(SHAPE))
    np.testing.assert_array_equal(adata.obsm["x"], np.ones(SHAPE))
    assert list(adata.obsm) == ["x"]
    assert list(adata.obs_names) == NAMES
    assert adata.uns["x"]["b"] == 0
    assert [x.name for x in tmp_path.iterdir()] == [path.name]


def test_killed(tmp_path: Path) -> None:
    """For `.h5ad`, see `test_finish` in Rust: HDF5 can be killed within a write."""
    path = tmp_path / "data.zarr"
    create(path)
    for i in range(5):
        command = [sys.executable, "-c", CHANGE_FOREVER, path]
        with subprocess.Popen(command, stdout=subprocess.PIPE) as program:
            assert program.stdout.readline() == b"ready\n"
            time.sleep(0.05 + i * 0.013)
            program.kill()
        # Finishes a change that was interrupted
        read(path).close()
        adata = read(path, backed=None)
        x = adata.obsm["x"]
        assert x.shape[0] == SHAPE[0]
        assert (x == x[0, 0]).all()
        assert (adata.uns["x"]["a"] == adata.uns["x"]["b"]).all()
        assert len({x.split("_")[0].split()[0] for x in adata.obs_names}) == 1
        np.testing.assert_array_equal(adata.X, np.zeros(SHAPE))
