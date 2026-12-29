# AnnData-RS

A high-performance, out-of-core implementation of the [AnnData](https://anndata.readthedocs.io/) format for Rust, with Python bindings via the `anndata_rs` package.

`anndata-rs` complements the original Python `anndata` package by focusing on lazy, backed access to datasets that are too large to fit in memory. Opening a file reads metadata only; arrays, sparse matrices, and tables are loaded when requested.

## AnnData model

AnnData stores an annotated matrix for single-cell and other high-dimensional data:

- `X`: the primary observations × variables matrix, dense or sparse CSR/CSC.
- `obs` / `var`: observation and variable annotations.
- `obsm` / `varm`: multi-dimensional annotations.
- `obsp` / `varp`: pairwise annotations.
- `layers`: alternative matrices with the same shape as `X`.
- `uns`: unstructured metadata.

`anndata-rs` also provides `AnnDataSet` for lazily combining multiple AnnData objects without materializing the full concatenated matrix in memory.

## Key features

- **Backed, lazy access**: fields are loaded on demand; opening a large file uses minimal memory.
- **HDF5 and Zarr backends**: Rust supports `.h5ad`/HDF5 and Zarr stores, including local and object-store-backed Zarr paths.
- **Cloud native Zarr**: read and write Zarr through `object_store` integrations such as S3 and HTTP.
- **Fast sparse matrices**: canonical sparse matrices use `sprs::CsMatI` with `u64` index pointers and preserved index dtypes.
- **Efficient full reads**: full sparse reads move backend buffers directly into `sprs` after validation, avoiding extra full-matrix copies.
- **Selection and streaming**: subset, split, concatenate, and chunk data without loading entire AnnData objects.

## Quick start: Rust

```rust
use anndata::{AnnData, AnnDataOp, ArrayData, ArrayElemOp, Backend};
use anndata::data::SelectInfoElem;
use anndata_hdf5::H5;

// Open a file lazily.
let adata = AnnData::<H5>::open(H5::open("data.h5ad")?)?;

// Load X into memory only when requested.
let x = adata.x()?.read::<ArrayData>()?;

// Load a row subset of X.
let subset = adata.x()?.slice::<ArrayData, _>(&[
    SelectInfoElem::from(0..100),
    SelectInfoElem::full(),
])?;
```

For detailed Rust examples on cloud storage, subsetting, and memory-efficient loading, see the [crate documentation](https://docs.rs/anndata).

## Quick start: Python

The user-facing Python package is `anndata_rs` and lives under `python/` in this repository. The `pyanndata/` crate is the internal PyO3 implementation used by that package.

```bash
pip install anndata_rs
```

```python
import anndata_rs as ad

# Backed open; data stays on disk until accessed.
adata = ad.read("data.h5ad", backed="r")

# Load X into memory.
x = adata.X[:]

# Convert selected fields to an in-memory Python anndata.AnnData.
mem = adata.to_memory(partial=["X", "obs", "var"])
```

Zarr stores work the same way, on disk and in object stores. Credentials, region and endpoint are read from the `AWS_*` environment variables.

```python
adata = ad.read("s3://bucket/data.zarr", backed="r")
adata.write("data.zarr")
```

`https://` works too, read-only. If the server cannot list files, the store needs consolidated metadata (`zarr.consolidate_metadata`).

## Changing files

A change replaces an element as a whole. If it fails, because the disk is full or the program is killed, the old data stays:

- `.h5ad`: what is needed to finish a change is kept in a small journal next to the file, `<name>.h5ad.anndata-journal`, which is deleted at the end. If it is still there after a crash, open the file once with `anndata_rs` for writing. Until then, other programs cannot open the file.
- Zarr: new data is written next to the old one, and then swapped with it. In object stores, the copy at the end is not atomic. An interrupted one is finished the next time the store is opened for writing.

Keeping the old data means that large arrays in `.h5ad` files are written twice. The following is faster, but if a write fails, the array that was being replaced is gone (nothing else is):

```python
anndata_rs.set_write_options({"keep_old": False})
```

This covers crashes of the program, not power cuts: writes do not wait for the disk.

## Compression

New data is compressed. How can be set for `.h5ad` and Zarr:

```python
from anndata_rs import Compression, set_write_options

set_write_options({"compression": Compression.lz4()})
```

| | |
|---|---|
| `Compression.auto()` | The default: `zstd` with a fast level |
| `Compression.lz4()` | Faster to write, mostly with few cores or without `keep_old`. Files are up to 50% larger |
| `Compression.zstd(level)` | Levels 1 to 22. From 9 on, writing takes several times as long, for files that are about 5% smaller |
| `Compression.gzip(level)` | Levels 1 to 9. Several times as slow, but every program can read such `.h5ad` files without a plugin |
| `None` | Not compressed. Files are several times as large |

## Installation

### Rust

Add the crates you need to `Cargo.toml`:

```toml
[dependencies]
anndata = "0.12"
anndata-hdf5 = "0.7" # HDF5/.h5ad support
anndata-zarr = "0.4" # Zarr support
```

### Python from source

```bash
git clone https://github.com/scverse/anndata-rs.git
cd anndata-rs/python
pip install .
```

## Documentation

- [Python docs](https://anndata-rs.readthedocs.io/)
- [Rust docs](https://docs.rs/anndata)
- [AnnData specification](https://anndata.readthedocs.io/)

## License

Licensed under the Apache License, Version 2.0.
