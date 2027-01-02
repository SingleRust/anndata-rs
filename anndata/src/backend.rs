mod datatype;
mod draft;
mod lock;
mod memory;
mod pool;
use crate::data::{
    DynArray, SelectInfo, SelectInfoBounds, SelectInfoElem, SelectInfoElemBounds, Shape,
};
pub use datatype::{BackendData, DataType, ScalarType};
pub use draft::{
    Draft, DraftOp, Replacement, exchange, find_old, is_abandoned, is_draft_name,
    is_from_this_process, list_drafts, new_draft_name, remove_abandoned, rename_if_exists, sibling,
};
pub(crate) use draft::{Hidden, add, write_file};
pub use lock::FileLock;
#[cfg(unix)]
pub use lock::flock;
pub use memory::{MIN_HUGE_PAGES_BYTES, advise_huge_pages};
pub(crate) use pool::run_on_elements;
pub use pool::{PerProcess, run_isolated};

use anyhow::{Result, bail, ensure};
use core::fmt::{Debug, Formatter};
use log::warn;
use ndarray::{Array, CowArray, Dimension, Ix0, Ix1, IxDyn, arr0};
use rayon::prelude::*;
use serde::Deserialize;
pub use serde_json::Value;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ops::Range;
use std::path::{Path, PathBuf};

/// The error of [`GroupOp::open_group`] and [`GroupOp::open_dataset`],
/// telling a missing group or dataset apart from other failures.
#[derive(Debug)]
pub enum IoError {
    /// There is no group or dataset with this name.
    NotFound(String),
    /// It could not be opened for another reason.
    Other(anyhow::Error),
}

impl std::fmt::Display for IoError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotFound(name) => write!(f, "no group or dataset named {name:?}"),
            Self::Other(e) => std::fmt::Display::fmt(e, f),
        }
    }
}

impl IoError {
    fn into_inner(self) -> anyhow::Error {
        match self {
            Self::Other(e) => e,
            e @ Self::NotFound(_) => e.into(),
        }
    }
}

impl std::error::Error for IoError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::NotFound(_) => None,
            Self::Other(e) => e.source(),
        }
    }
}

impl From<anyhow::Error> for IoError {
    fn from(e: anyhow::Error) -> Self {
        Self::Other(e)
    }
}

/// An element of a kind that this library cannot read. Others in the file are not affected.
#[derive(Debug)]
pub struct Unsupported(pub String);

impl std::fmt::Display for Unsupported {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Unsupported {}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Compression {
    /// The default: `zstd` with a fast level that suits the backend.
    Auto,
    /// Levels 1 to 9.
    Gzip(u8),
    /// Levels 1 to 22. See [`blosc_level`](Self::blosc_level) for where there are fewer.
    Zst(u8),
    /// Levels 1 to 9. Faster than the others, for larger files.
    Lz4(u8),
}

impl Compression {
    /// The level of Blosc that is closest to this level of `zstd`.
    ///
    /// Blosc has nine, for the levels 1, 3, 5, ... 15 and 22. It doesn't compress with others.
    #[must_use]
    pub const fn blosc_level(zstd: u8) -> u8 {
        match zstd {
            0 | 1 => 1,
            2..=14 => zstd / 2 + 1,
            15..=18 => 8,
            _ => 9,
        }
    }
}

#[derive(Debug, Clone)]
pub struct WriteConfig {
    pub compression: Option<Compression>,
    /// For arrays with as many dimensions.
    pub block_size: Option<Shape>,
}

impl Default for WriteConfig {
    fn default() -> Self {
        Self {
            compression: Some(Compression::Auto),
            block_size: None,
        }
    }
}

impl WriteConfig {
    /// Fill in the block size and drop compression for tiny arrays, given the dataset's shape.
    pub(crate) fn for_shape(self, shape: &[usize]) -> Self {
        let block_size = self.block_size.filter(|x| x.ndim() == shape.len());
        let block_size = block_size.unwrap_or_else(|| {
            if shape.len() == 1 {
                shape[0].min(16384).into()
            } else {
                shape.iter().map(|&x| x.min(128)).collect::<Vec<_>>().into()
            }
        });
        let compression = if shape.iter().product::<usize>() > 128 {
            self.compression
        } else {
            None
        };
        Self {
            compression,
            block_size: Some(block_size),
        }
    }
}

/// Rows of the first axis to convert at once when casting while reading or writing:
/// about a million elements, rounded up to whole storage blocks so each is accessed once.
/// Smaller pieces make the per-call overhead dominate.
pub(crate) fn cast_block_rows(block_shape: Option<Shape>, row_size: usize) -> usize {
    let rows = ((1 << 20) / row_size.max(1)).max(1);
    block_shape.map_or(rows, |b| rows.next_multiple_of(b[0].max(1)))
}

/// Split `range` into pieces aligned to blocks of `block` rows, so each block is accessed once.
pub(crate) fn block_ranges(
    range: std::ops::Range<usize>,
    block: usize,
) -> impl Iterator<Item = std::ops::Range<usize>> {
    let std::ops::Range { start, end } = range;
    (start / block * block..end)
        .step_by(block)
        .map(move |s| s.max(start)..(s + block).min(end))
        .filter(|r| !r.is_empty())
}

thread_local! {
    static DEFAULT_WRITE_CONFIG: RefCell<WriteConfig> = RefCell::new(WriteConfig::default());
    static KEEP_OLD: Cell<bool> = const { Cell::new(true) };
}

/// Whether old arrays stay until the new data is complete, which is the default.
///
/// `false`: large arrays in HDF5 files are deleted first. This is faster, as the data is written
/// once instead of twice.
///
/// - If the write fails or the program is killed, this array is gone. The rest of the file stays.
/// - Only for `X`, `layers`, `obsm`, `obsp`, `varm` and `varp`, written by this thread.
/// - Other backends always keep the old data, as it takes no extra time there.
pub fn set_keep_old(keep: bool) {
    KEEP_OLD.set(keep);
}

/// See [`set_keep_old`].
#[must_use]
pub fn keeps_old() -> bool {
    KEEP_OLD.get()
}

/// Set the default write configuration for all subsequent write operations.
pub fn set_default_write_config(config: WriteConfig) {
    DEFAULT_WRITE_CONFIG.with(|c| *c.borrow_mut() = config);
}

/// Get the current default write configuration.
#[must_use]
pub fn get_default_write_config() -> WriteConfig {
    DEFAULT_WRITE_CONFIG.with(|c| c.borrow().clone())
}

pub trait Backend: 'static {
    /// The name of the backend.
    const NAME: &'static str;
    /// From this many items, two arrays are read by two threads.
    const MIN_PARALLEL_READ: usize = 1 << 17;

    /// Data store
    type Store: StoreOp<Self> + GroupOp<Self> + Clone + Send + Sync;

    /// Groups work like directories and can contain groups or datasets.
    type Group: GroupOp<Self> + AttributeOp<Self> + Send + Sync;

    /// Datasets store multi-dimensional arrays.
    type Dataset: DatasetOp<Self> + AttributeOp<Self> + Send + Sync;

    /// New data that is not in its place yet.
    type Draft: DraftOp<Self>;

    /// Create a new file at the given path.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be created at `path`, e.g. it already exists or the location is not writable.
    fn new<P: AsRef<Path>>(path: P) -> Result<Self::Store>;

    /// Opens a file as read-only, file must exist.
    ///
    /// # Errors
    ///
    /// Returns an error if the file does not exist or cannot be opened.
    fn open<P: AsRef<Path>>(path: P) -> Result<Self::Store>;

    /// Opens a file as read/write, file must exist.
    ///
    /// # Errors
    ///
    /// Returns an error if the file does not exist or cannot be opened for writing.
    fn open_rw<P: AsRef<Path>>(path: P) -> Result<Self::Store>;

    /// Called before a new file replaces the file or folder at `path`.
    ///
    /// # Errors
    ///
    /// Returns an error if [`new`](Self::new) would not replace it, or it is in use.
    fn check_replaceable(_path: &Path) -> Result<()> {
        Ok(())
    }

    /// Whether `path` is a file or folder of this computer.
    #[must_use]
    fn is_local(_path: &Path) -> bool {
        true
    }

    /// Called before an element is written.
    ///
    /// # Errors
    ///
    /// Returns an error if this cannot be the name of an element.
    fn check_name(name: &str) -> Result<()> {
        ensure!(
            !name.is_empty() && name != "." && !name.contains(['/', '\0']),
            "{name:?} cannot be the name of an element"
        );
        Ok(())
    }

    /// `/` is allowed: older versions of Python's `anndata` write such columns to groups.
    ///
    /// # Errors
    ///
    /// Returns an error if this cannot be the name of a column.
    fn check_column_name(name: &str) -> Result<()> {
        name.split('/').try_for_each(Self::check_name)
    }
}

pub trait StoreOp<B: Backend + ?Sized> {
    /// Returns the file path.
    fn filename(&self) -> PathBuf;

    /// Close the file.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to close the file.
    fn close(self) -> Result<()>;

    /// Called if nothing was found in the store.
    ///
    /// # Errors
    ///
    /// Returns an error if there is no store. The default is for backends that notice it on opening.
    fn check_exists(&self) -> Result<()> {
        Ok(())
    }

    /// Whether the store refuses all changes.
    fn is_read_only(&self) -> bool {
        false
    }

    /// Start to replace data. `only`: nothing else than the element at this path.
    ///
    /// # Errors
    ///
    /// Returns an error if there is no place to write to.
    fn new_draft(&self, only: Option<&str>) -> Result<B::Draft>;

    /// Whether a draft for this element writes its data twice.
    fn writes_twice(&self, _path: &str) -> bool {
        false
    }

    /// Whether drafts take no extra time, so that new data uses them too.
    fn commits_by_renaming(&self) -> bool {
        false
    }

    /// Readers don't see what is written at `path` until [`Self::show`]. For stores without
    /// other ways to add an element at once.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to hide what is there.
    fn hide(&self, _path: &str) -> Result<()> {
        Ok(())
    }

    /// End [`Self::hide`]. If the data is not `complete`, it is deleted.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to write.
    fn show(&self, _path: &str, _is_complete: bool) -> Result<()> {
        Ok(())
    }
}

pub trait GroupOp<B: Backend + ?Sized> {
    /// List all groups and datasets in this group.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to list the group's children.
    fn list(&self) -> Result<Vec<String>>;

    /// Create a new group.
    ///
    /// # Errors
    ///
    /// Returns an error if the group cannot be created, e.g. `name` already exists.
    fn new_group(&self, name: &str) -> Result<B::Group>;

    /// Create a group that is not part of the file. What is in it can be moved to this one
    /// with [`GroupOp::adopt`], the rest is deleted with the group.
    ///
    /// `None` if the backend cannot do this.
    ///
    /// # Errors
    ///
    /// Returns an error if the group cannot be created.
    fn new_hidden_group(&self) -> Result<Option<B::Group>> {
        Ok(None)
    }

    /// Move `name` from a hidden group to this group, all or nothing.
    ///
    /// # Errors
    ///
    /// Returns an error if the element cannot be moved.
    fn adopt(&self, _hidden: &B::Group, _name: &str) -> Result<()> {
        bail!("not supported by this backend")
    }

    /// Open an existing group.
    ///
    /// # Errors
    ///
    /// Returns [`IoError::NotFound`] if the group does not exist,
    /// or [`IoError::Other`] if it cannot be opened.
    fn open_group(&self, name: &str) -> Result<B::Group, IoError>;

    /// Create an empty dataset holding an array value.
    ///
    /// # Errors
    ///
    /// Returns an error if the dataset cannot be created, e.g. `name` already exists.
    fn new_empty_dataset<T: BackendData>(
        &self,
        name: &str,
        shape: &Shape,
        config: WriteConfig,
    ) -> Result<B::Dataset>;

    /// Like [`new_empty_dataset`](Self::new_empty_dataset), for a dataset that grows along
    /// the first axis.
    ///
    /// # Errors
    ///
    /// Returns an error if the dataset cannot be created, e.g. `name` already exists.
    fn new_growing_dataset<T: BackendData>(
        &self,
        name: &str,
        shape: &Shape,
        config: WriteConfig,
    ) -> Result<B::Dataset> {
        self.new_empty_dataset::<T>(name, shape, config)
    }

    /// Open an existing dataset.
    ///
    /// # Errors
    ///
    /// Returns [`IoError::NotFound`] if the dataset does not exist,
    /// or [`IoError::Other`] if it cannot be opened.
    fn open_dataset(&self, name: &str) -> Result<B::Dataset, IoError>;

    /// Delete a group or dataset.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to delete `name`.
    fn delete(&self, name: &str) -> Result<()>;

    /// Check if a group or dataset exists.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to check for `name`.
    fn exists(&self, name: &str) -> Result<bool>;

    /// Called before a selection of an array in this group is read.
    /// Remote stores can load its parts together.
    ///
    /// # Errors
    ///
    /// Returns an error if the selection is invalid or cannot be loaded.
    fn prepare_select<S: AsRef<SelectInfoElem>>(&self, _selection: &[S]) -> Result<()> {
        Ok(())
    }

    /// Create a dataset named `name` and write `arr` to it.
    ///
    /// # Errors
    ///
    /// Returns an error if the dataset cannot be created or the array cannot be written.
    fn new_array_dataset<D, Dim>(
        &self,
        name: &str,
        arr: CowArray<'_, D, Dim>,
        config: WriteConfig,
    ) -> Result<B::Dataset>
    where
        D: BackendData,
        Dim: Dimension,
    {
        let shape = arr.shape();
        let config = config.for_shape(shape);
        let dataset = self.new_empty_dataset::<D>(name, &shape.into(), config)?;
        dataset.write_array(arr)?;
        Ok(dataset)
    }

    /// Create a scalar dataset named `name` holding `data`.
    ///
    /// # Errors
    ///
    /// Returns an error if the dataset cannot be created or the scalar cannot be written.
    fn new_scalar_dataset<D: BackendData>(&self, name: &str, data: &D) -> Result<B::Dataset> {
        self.new_array_dataset(name, arr0(data.clone()).into(), get_default_write_config())
    }
}

pub trait AttributeOp<B: Backend + ?Sized> {
    /// Returns the Root.
    ///
    /// # Errors
    ///
    /// Returns an error if the store cannot be obtained from the backend.
    fn store(&self) -> Result<B::Store>;

    /// Returns the path of the location relative to the file root.
    fn path(&self) -> PathBuf;

    /// Write a attribute at a given location.
    ///
    /// # Errors
    ///
    /// Returns an error if the attribute cannot be written.
    fn new_json_attr(&mut self, name: &str, value: &Value) -> Result<()>;

    /// Write several attributes. Some backends need only one request for all of them.
    ///
    /// # Errors
    ///
    /// Returns an error if an attribute cannot be written.
    fn new_json_attrs(&mut self, attrs: &[(&str, Value)]) -> Result<()> {
        attrs
            .iter()
            .try_for_each(|(name, value)| self.new_json_attr(name, value))
    }

    /// Read the attribute `name` as a JSON value.
    ///
    /// # Errors
    ///
    /// Returns an error if the attribute does not exist or cannot be read.
    fn get_json_attr(&self, name: &str) -> Result<Value>;

    /// Read the attribute `name` and deserialize it into `T`.
    ///
    /// # Errors
    ///
    /// Returns an error if the attribute does not exist, cannot be read, or cannot be deserialized into `T`.
    fn get_attr<'de, T>(&self, name: &str) -> Result<T>
    where
        T: Deserialize<'de>,
    {
        let value = self.get_json_attr(name)?;
        T::deserialize(value).map_err(Into::into)
    }

    /// Write the attribute `name` from any value convertible to JSON.
    ///
    /// # Errors
    ///
    /// Returns an error if the attribute cannot be written.
    fn new_attr<T: Into<Value>>(&mut self, name: &str, value: T) -> Result<()> {
        self.new_json_attr(name, &value.into())
    }
}

pub trait DatasetOp<B: Backend + ?Sized> {
    // Required methods

    /// The scalar type of the stored elements.
    ///
    /// # Errors
    ///
    /// Returns an error if the dtype cannot be read from the backend.
    fn dtype(&self) -> Result<ScalarType>;
    fn shape(&self) -> Shape;
    /// Resize the dataset to `shape`.
    ///
    /// # Errors
    ///
    /// Returns an error if the dataset cannot be resized to `shape`.
    fn reshape(&mut self, shape: &Shape) -> Result<()>;

    /// The shape of the blocks the dataset is stored in, each best written in one call.
    /// `None` if the whole dataset is best written in one call.
    fn write_block_shape(&self) -> Option<Shape> {
        None
    }

    /// Write `arr` into the part of the dataset given by `selection`.
    ///
    /// # Errors
    ///
    /// Returns an error if the selection is invalid for the dataset or the backend fails to write.
    fn write_array_slice<S, T, D>(&self, arr: CowArray<'_, T, D>, selection: &[S]) -> Result<()>
    where
        T: BackendData,
        S: AsRef<SelectInfoElem>,
        D: Dimension;

    /// Overwrite a single value where it is. Returns false if the type differs, or if the
    /// file could be left with half of the new value.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to write.
    fn overwrite_scalar<T: BackendData>(&self, _value: &T) -> Result<bool> {
        Ok(false)
    }

    /// Read the part of the dataset given by `selection`.
    ///
    /// # Errors
    ///
    /// Returns an error if the selection is invalid for the dataset or the backend fails to read.
    fn read_array_slice<T: BackendData, S, D>(&self, selection: &[S]) -> Result<Array<T, D>>
    where
        S: AsRef<SelectInfoElem>,
        D: Dimension;

    // Optional methods

    /// Read the part of the dataset given by `selection` with its stored dtype.
    ///
    /// # Errors
    ///
    /// Returns an error if the selection is invalid, the dtype cannot be determined, or the backend fails to read.
    fn read_dyn_array_slice<S>(&self, selection: &[S]) -> Result<DynArray>
    where
        S: AsRef<SelectInfoElem>,
    {
        macro_rules! fun {
            ($ty:ty) => {
                self.read_array_slice::<$ty, _, IxDyn>(selection)?.into()
            };
        }
        Ok(crate::macros::dyn_match!(self.dtype()?, ScalarType, fun))
    }

    /// Read the part of the dataset given by `selection`, converting to `T`.
    ///
    /// A contiguous range of the first axis is converted in pieces of whole storage blocks
    /// (Zarr shards, HDF5 chunks) of about a million elements,
    /// so the unconverted data is never all in memory.
    /// Other selections are converted at once.
    ///
    /// # Errors
    ///
    /// Returns an error if the selection is invalid, the backend fails to read, or the data cannot be converted to `T`.
    fn read_array_slice_cast<T, D, S>(&self, selection: &[S]) -> Result<Array<T, D>>
    where
        T: BackendData,
        D: Dimension,
        S: AsRef<SelectInfoElem>,
    {
        if self.dtype()? == T::DTYPE {
            return self.read_array_slice(selection);
        }
        let shape = self.shape();
        let bounds = SelectInfoBounds::new(&selection, &shape)?;
        let Some(SelectInfoElemBounds::Slice(first)) = bounds.iter().next().filter(|s| match s {
            SelectInfoElemBounds::Slice(s) => s.step == 1,
            SelectInfoElemBounds::Index(_) => false,
        }) else {
            // Scalars and index selections are converted at once:
            // in pieces, index selections would decompress the same blocks repeatedly.
            let arr = T::from_dyn_arr(self.read_dyn_array_slice(selection)?)?;
            return Ok(arr.into_dimensionality()?);
        };
        let out_shape = bounds.out_shape();
        let block = cast_block_rows(
            self.write_block_shape(),
            out_shape.as_ref()[1..].iter().product(),
        );
        let rest = selection.get(1..).unwrap_or_default();
        let mut data = Vec::with_capacity(bounds.out_size());
        for piece in block_ranges(first.start..first.end, block) {
            let piece = SelectInfoElem::from(piece);
            let sel: Vec<SelectInfoElem> = std::iter::once(piece)
                .chain(rest.iter().map(|s| s.as_ref().clone()))
                .collect();
            let arr = T::from_dyn_arr(self.read_dyn_array_slice(&sel)?)?;
            // iterating an `ArrayD` is slow, so move the buffer when it is in logical order
            if arr.is_standard_layout() {
                data.append(&mut arr.into_raw_vec_and_offset().0);
            } else {
                data.extend(arr);
            }
        }
        Ok(Array::from_shape_vec(out_shape.as_ref(), data)?.into_dimensionality()?)
    }

    /// Read ranges of a 1D dataset, one after the other, converting to `T`.
    /// They can overlap, and be in any order.
    ///
    /// # Errors
    ///
    /// Returns an error if a range is out of bounds, the backend fails to read, or the data cannot be converted to `T`.
    fn read_ranges_cast<T: BackendData>(&self, ranges: &[Range<usize>]) -> Result<Vec<T>>
    where
        Self: Sized + Sync,
    {
        read_each_range(self, ranges)
    }

    /// Read the whole dataset.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to read the dataset or `D` does not match its dimensionality.
    fn read_array<T: BackendData, D>(&self) -> Result<Array<T, D>>
    where
        D: Dimension,
    {
        self.read_array_slice(SelectInfo::full_slice(self.shape().ndim()).as_ref())
    }

    /// Read the whole dataset with its stored dtype.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to read the dataset.
    fn read_dyn_array(&self) -> Result<DynArray> {
        self.read_dyn_array_slice(SelectInfo::full_slice(self.shape().ndim()).as_ref())
    }

    /// Read the whole dataset, converting to `T`.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to read the dataset or the data cannot be converted to `T`.
    fn read_array_cast<T, D>(&self) -> Result<Array<T, D>>
    where
        T: BackendData,
        D: Dimension,
    {
        self.read_array_slice_cast(SelectInfo::full_slice(self.shape().ndim()).as_ref())
    }

    /// Read the dataset as a scalar.
    ///
    /// # Errors
    ///
    /// Returns an error if the dataset is not a scalar or the backend fails to read it.
    fn read_scalar<T: BackendData>(&self) -> Result<T> {
        self.read_array::<T, Ix0>().map(Array::into_scalar)
    }

    /// Write `arr` over the whole dataset.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to write the array.
    fn write_array<D, Dim>(&self, arr: CowArray<'_, D, Dim>) -> Result<()>
    where
        D: BackendData,
        Dim: Dimension,
    {
        let ndim = arr.ndim();
        self.write_array_slice(arr, SelectInfo::full_slice(ndim).as_ref())
    }
}

/// For backends without a faster way to read many ranges.
///
/// # Errors
///
/// Returns an error if a range is out of bounds, the backend fails to read, or the data cannot be converted to `T`.
pub fn read_each_range<B, D, T>(dataset: &D, ranges: &[Range<usize>]) -> Result<Vec<T>>
where
    B: Backend + ?Sized,
    D: DatasetOp<B> + Sync,
    T: BackendData,
{
    let read = |range: &Range<usize>| {
        let range = [SelectInfoElem::from(range.clone())];
        let items = dataset.read_array_slice_cast::<T, Ix1, _>(&range)?;
        anyhow::Ok(items.into_raw_vec_and_offset().0)
    };
    if let [range] = ranges {
        return read(range);
    }
    let parts: Vec<Vec<T>> = run_isolated(|| ranges.par_iter().map(read).collect::<Result<_>>())?;
    let mut items = Vec::with_capacity(parts.iter().map(Vec::len).sum());
    for part in parts {
        items.extend(part);
    }
    Ok(items)
}

#[derive(Default)]
pub enum DataContainer<B: Backend> {
    Group(B::Group),
    Dataset(B::Dataset),
    #[default]
    Null,
}

impl<B: Backend> Debug for DataContainer<B> {
    fn fmt(&self, f: &mut Formatter<'_>) -> Result<(), std::fmt::Error> {
        match self {
            DataContainer::Group(g) => write!(f, "Group({:?})", g.path()),
            DataContainer::Dataset(d) => write!(f, "Dataset({:?})", d.path()),
            DataContainer::Null => write!(f, "Null"),
        }
    }
}

impl<B: Backend> AttributeOp<B> for DataContainer<B> {
    fn store(&self) -> Result<B::Store> {
        match self {
            DataContainer::Group(g) => g.store(),
            DataContainer::Dataset(d) => d.store(),
            DataContainer::Null => bail!("Null container"),
        }
    }
    fn path(&self) -> PathBuf {
        match self {
            DataContainer::Group(g) => g.path(),
            DataContainer::Dataset(d) => d.path(),
            DataContainer::Null => PathBuf::new(),
        }
    }

    fn new_json_attr(&mut self, name: &str, value: &Value) -> Result<()> {
        match self {
            DataContainer::Group(g) => g.new_json_attr(name, value),
            DataContainer::Dataset(d) => d.new_json_attr(name, value),
            DataContainer::Null => bail!("Null container"),
        }
    }
    fn new_json_attrs(&mut self, attrs: &[(&str, Value)]) -> Result<()> {
        match self {
            DataContainer::Group(g) => g.new_json_attrs(attrs),
            DataContainer::Dataset(d) => d.new_json_attrs(attrs),
            DataContainer::Null => bail!("Null container"),
        }
    }
    fn get_json_attr(&self, name: &str) -> Result<Value> {
        match self {
            DataContainer::Group(g) => g.get_json_attr(name),
            DataContainer::Dataset(d) => d.get_json_attr(name),
            DataContainer::Null => bail!("Null container"),
        }
    }
}

impl<B: Backend> DataContainer<B> {
    /// Open the group or dataset `name`.
    ///
    /// # Errors
    ///
    /// Returns [`IoError::NotFound`] if `name` does not exist in the group,
    /// or [`IoError::Other`] if it can be opened neither as a dataset nor as a group.
    pub fn open<G: GroupOp<B>>(group: &G, name: &str) -> Result<Self, IoError> {
        match group.open_dataset(name) {
            Ok(d) => Ok(DataContainer::Dataset(d)),
            Err(e1) => match group.open_group(name) {
                Ok(g) => Ok(DataContainer::Group(g)),
                Err(IoError::NotFound(_)) if matches!(e1, IoError::NotFound(_)) => {
                    Err(IoError::NotFound(name.to_owned()))
                }
                Err(_) if matches!(&e1, IoError::Other(e) if e.is::<Unsupported>()) => Err(e1),
                Err(e2) => Err(IoError::Other(anyhow::Error::from(e2).context(e1).context(
                    format!("Error opening group or dataset named '{name}' in group"),
                ))),
            },
        }
    }

    /// Open the values of the array `name`, and its mask if it can have missing values.
    /// Python stores text from pandas 3 like this, also row names.
    pub(crate) fn open_values<G: GroupOp<B>>(
        group: &G,
        name: &str,
    ) -> Result<(B::Dataset, Option<B::Dataset>)> {
        match Self::open(group, name)? {
            DataContainer::Dataset(values) => Ok((values, None)),
            container => {
                let ty = container.encoding_type()?;
                ensure!(
                    ty == DataType::NullableArray,
                    "expecting an array but found: '{ty}'"
                );
                let group = container.as_group()?;
                Ok((
                    group.open_dataset("values")?,
                    Some(group.open_dataset("mask")?),
                ))
            }
        }
    }

    /// Call before a change, which would otherwise fail halfway and leave wrong data in memory.
    ///
    /// # Errors
    ///
    /// Returns an error if the container is `Null` or its store is read-only.
    pub fn check_writable(&self) -> Result<()> {
        ensure!(
            !self.store()?.is_read_only(),
            "cannot change {}: the file is open read-only",
            self.path().display()
        );
        Ok(())
    }

    /// Delete the container from its store.
    ///
    /// # Errors
    ///
    /// Returns an error if the container is `Null` or the backend fails to delete it.
    pub fn delete(container: &DataContainer<B>) -> Result<()> {
        container
            .store()?
            .delete(&container.path().to_string_lossy())
    }

    /// The encoding type of the container.
    ///
    /// # Errors
    ///
    /// Returns an error if the container is `Null`, the encoding type is unsupported, or the backend fails to read the required attributes or datasets.
    pub fn encoding_type(&self) -> Result<DataType> {
        let enc = match self {
            DataContainer::Group(group) => group
                .get_attr("encoding-type")
                .unwrap_or("dict".to_string()),
            DataContainer::Dataset(dataset) => dataset
                .get_attr("encoding-type")
                .unwrap_or("numeric-scalar".to_string()),
            DataContainer::Null => bail!("Null container"),
        };
        let ty = match enc.as_str() {
            "string" => DataType::Scalar(ScalarType::String),
            "numeric-scalar" => DataType::Scalar(self.as_dataset()?.dtype()?),
            "categorical" => DataType::Categorical,
            "string-array" => DataType::Array(ScalarType::String),
            "array" => DataType::Array(self.as_dataset()?.dtype()?),
            "csc_matrix" => DataType::CscMatrix {
                dtype: self.as_group()?.open_dataset("data")?.dtype()?,
                index_dtype: self.as_group()?.open_dataset("indices")?.dtype()?,
            },
            "csr_matrix" => DataType::CsrMatrix {
                dtype: self.as_group()?.open_dataset("data")?.dtype()?,
                index_dtype: self.as_group()?.open_dataset("indices")?.dtype()?,
            },
            "dataframe" => DataType::DataFrame,
            "mapping" | "dict" => DataType::Mapping,
            "nullable-integer" | "nullable-boolean" | "nullable-string-array" => {
                DataType::NullableArray
            }
            ty => bail!(Unsupported(format!("unsupported encoding type: '{ty}'"))),
        };
        Ok(ty)
    }

    /// The container as a group.
    ///
    /// # Errors
    ///
    /// Returns an error if the container is not a group.
    pub fn as_group(&self) -> Result<&B::Group> {
        match self {
            Self::Group(x) => Ok(x),
            _ => bail!("Expecting Group"),
        }
    }

    /// The container as a dataset.
    ///
    /// # Errors
    ///
    /// Returns an error if the container is not a dataset.
    pub fn as_dataset(&self) -> Result<&B::Dataset> {
        match self {
            Self::Dataset(x) => Ok(x),
            _ => bail!("Expecting Dataset"),
        }
    }
}

/// Call before memory is needed for an array of a file: damaged ones can have any shape. The
/// program would be stopped then.
///
/// # Errors
///
/// Returns an error if there is not enough memory for the array.
pub fn check_memory<T>(shape: &Shape) -> Result<()> {
    const SMALL: usize = 1 << 30;
    let sizes = shape.as_ref().iter().chain([&size_of::<T>()]);
    let bytes = sizes.copied().try_fold(1, usize::checked_mul);
    let is_possible = |n| n <= SMALL || Vec::<u8>::new().try_reserve_exact(n).is_ok();
    ensure!(
        bytes.is_some_and(is_possible),
        "there is not enough memory for an array of the shape {shape:?}"
    );
    Ok(())
}

/// Open every child of `group` in parallel and convert it with `f`. Those that cannot be read
/// are left out, with a warning.
///
/// # Errors
///
/// Returns an error if the group cannot be listed or any child fails to open or convert.
pub fn read_containers<B: Backend, T: Send>(
    group: &B::Group,
    f: impl Fn(DataContainer<B>) -> Result<T> + Sync + Send,
) -> Result<HashMap<String, T>> {
    use rayon::prelude::*;
    let names = group.list()?;
    let read = |name: String| match DataContainer::open(group, &name) {
        // For example after a failed write
        Err(IoError::NotFound(_)) => Ok((name, Err("no metadata".to_owned()))),
        x => match x.map_err(IoError::into_inner).and_then(&f) {
            Ok(x) => Ok((name, Ok(x))),
            Err(e) if e.is::<Unsupported>() => Ok((name, Err(e.to_string()))),
            Err(e) => {
                let path = group.path().join(name);
                Err(e.context(format!("cannot read {}", path.display())))
            }
        },
    };
    let all = run_isolated(|| names.into_par_iter().map(read).collect::<Result<Vec<_>>>())?;
    let mut found = HashMap::with_capacity(all.len());
    for (name, x) in all {
        match x {
            Ok(x) => drop(found.insert(name, x)),
            // Not in the pool: loggers can need a lock of this thread
            Err(e) => warn!("ignoring {}/{name}: {e}", group.path().display()),
        }
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::{Compression, block_ranges, check_memory};

    #[test]
    fn test_blosc_level() {
        // As in Blosc
        let zstd = |blosc: u8| if blosc < 9 { blosc * 2 - 1 } else { 22 };
        for level in 0..=u8::MAX {
            let near = Compression::blosc_level(level);
            let distance = |x: u8| zstd(x).abs_diff(level);
            assert!((1..=9).contains(&near), "{level}");
            let is_closest = (1..=9).all(|x| distance(near) <= distance(x));
            assert!(is_closest, "{level}: {near}");
        }
    }

    #[test]
    fn test_check_memory() {
        let check = |x: &[usize]| check_memory::<f64>(&x.into()).is_ok();
        assert!(check(&[]) && check(&[0, usize::MAX]) && check(&[1000, 1000]));
        assert!(!check(&[1 << 62]) && !check(&[1 << 59]) && !check(&[1 << 40, 1 << 40]));
    }

    #[test]
    fn test_block_ranges() {
        let r = |range, block| block_ranges(range, block).collect::<Vec<_>>();
        assert_eq!(r(5..14, 4), [5..8, 8..12, 12..14]);
        assert_eq!(r(0..8, 4), [0..4, 4..8]);
        assert_eq!(r(5..5, 4), [] as [std::ops::Range<usize>; 0]);
    }
}
