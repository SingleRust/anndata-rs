mod compress;
#[cfg(unix)]
mod direct;
mod draft;
#[cfg(unix)]
mod driver;
#[cfg(unix)]
mod journal;
#[cfg_attr(not(unix), allow(dead_code))]
mod state;
mod text;

use anndata::{
    backend::*,
    data::{
        DynArray, DynCowArray, DynScalar, SelectInfoBounds, SelectInfoElem, SelectInfoElemBounds,
        Shape,
    },
};

use anyhow::{Context, Ok, Result, bail, ensure};
use bytemuck::Pod;
use hdf5::filters::BloscShuffle;
use hdf5::types::IntSize::{U1, U2, U4, U8};
use hdf5::{
    File, Group, H5Type, Location, Selection,
    dataset::Dataset,
    datatype::Datatype,
    types::{FloatSize, TypeDescriptor, VarLenUnicode},
};
use itertools::Itertools;
use ndarray::{Array, ArrayD, ArrayView, Axis, CowArray, Dimension, IxDyn, SliceInfo};
use std::collections::HashMap;
use std::ops::{Deref, Range};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use compress::ChunkWriter;
pub use draft::H5Draft;
use state::{DatasetState, FileState};

/// For what is around the data of new objects.
const OBJECT_BYTES: u64 = 1 << 12;
/// More is written in parts.
const WRITE_BYTES: usize = 1 << 26;

//-----------------------------------------------------------------------------
// Type definitions
//-----------------------------------------------------------------------------

pub struct H5;

/// Derefs to [`hdf5::File`]. For writable files this turns off fast reads, as
/// changes can go unnoticed. Same for [`H5Group`] and [`H5Dataset`].
#[derive(Clone)]
pub struct H5File {
    file: File,
    state: FileState,
}

impl H5File {
    fn new(file: File) -> Self {
        let state = FileState::of(&file);
        Self { file, state }
    }
}

impl Deref for H5File {
    type Target = File;

    fn deref(&self) -> &Self::Target {
        self.state.expose();
        &self.file
    }
}

pub struct H5Group {
    group: Group,
    state: FileState,
    known: Mutex<KnownDatasets>,
}

/// Open datasets of a group by name, for reads in parts.
#[derive(Default)]
struct KnownDatasets {
    /// Deletion count this is valid for.
    deletions: u64,
    by_name: HashMap<String, Arc<DatasetState>>,
}

impl H5Group {
    fn new(group: Group, file: &FileState) -> Self {
        Self {
            state: file.follow(&group),
            group,
            known: Mutex::default(),
        }
    }
}

impl Deref for H5Group {
    type Target = Group;

    fn deref(&self) -> &Self::Target {
        self.state.expose();
        &self.group
    }
}

pub struct H5Dataset {
    dataset: Dataset,
    state: Arc<DatasetState>,
    /// Deletion count from before this was opened.
    deletions: Option<u64>,
    dtype: OnceLock<ScalarType>,
}

impl H5Dataset {
    fn new(dataset: Dataset, state: Arc<DatasetState>, deletions: Option<u64>) -> Self {
        Self {
            dataset,
            state,
            deletions,
            dtype: OnceLock::new(),
        }
    }

    fn created(dataset: Dataset, file: &FileState) -> Self {
        let state = file.dataset(&dataset);
        Self::new(dataset, state, None)
    }
}

impl Deref for H5Dataset {
    type Target = Dataset;

    fn deref(&self) -> &Self::Target {
        self.state.file().expose();
        &self.dataset
    }
}

//-----------------------------------------------------------------------------
// Backend implementation
//-----------------------------------------------------------------------------

impl Backend for H5 {
    const NAME: &'static str = "hdf5";

    type Store = H5File;
    type Group = H5Group;
    type Dataset = H5Dataset;
    type Draft = H5Draft;

    fn new<P: AsRef<Path>>(path: P) -> Result<Self::Store> {
        let path = path.as_ref();
        #[cfg(unix)]
        let file = driver::open(path, &driver::Mode::Create)?;
        #[cfg(not(unix))]
        let file = File::create(path)?;
        // Complete while it is empty too
        flush(&file)?;
        Ok(H5File::new(file))
    }

    /// Opens a file as read-only, file must exist.
    fn open<P: AsRef<Path>>(path: P) -> Result<Self::Store> {
        let path = path.as_ref();
        #[cfg(unix)]
        let file = driver::open(path, &driver::Mode::Read)?;
        #[cfg(not(unix))]
        let file = File::open(path)?;
        open(path, file)
    }

    /// Opens a file as read/write, file must exist.
    fn open_rw<P: AsRef<Path>>(path: P) -> Result<Self::Store> {
        let path = path.as_ref();
        #[cfg(unix)]
        let file = driver::open(path, &driver::Mode::Write)?;
        #[cfg(not(unix))]
        let file = File::open_rw(path)?;
        open(path, file)
    }

    fn check_replaceable(path: &Path) -> Result<()> {
        draft::check_replaceable(path)
    }
}

fn open(path: &Path, file: File) -> Result<H5File> {
    let file = H5File::new(file);
    if file.state.is_unsaved_copy() {
        // Closing the parent's file in a fork would write to it.
        std::mem::forget(file);
        bail!(
            "cannot open {} in a forked process, because its parent has the file open for \
             writing and may have unsaved changes. Close it before starting worker processes.",
            path.display()
        );
    }
    draft::finish(&file.file, &file.state)?;
    Ok(file)
}

/// Write what is only in memory.
fn flush(location: &Location) -> Result<()> {
    #[cfg(unix)]
    return driver::flush(location);
    #[cfg(not(unix))]
    Ok(location.file()?.flush()?)
}

impl StoreOp<H5> for H5File {
    fn filename(&self) -> PathBuf {
        self.file.filename().into()
    }

    fn close(self) -> Result<()> {
        // It can also be finished later
        let _ = draft::finish_failed(&self.file, &self.state);
        #[cfg(unix)]
        return driver::close(self.file);
        #[cfg(not(unix))]
        Ok(self.file.close()?)
    }

    fn is_read_only(&self) -> bool {
        self.file.is_read_only()
    }

    fn new_draft(&self, only: Option<&str>) -> Result<H5Draft> {
        match only {
            Some(old) if draft::is_inside(&self.file, old) => H5Draft::new_inside(self),
            _ => H5Draft::new(self),
        }
    }

    fn writes_twice(&self, path: &str) -> bool {
        !draft::is_inside(&self.file, path)
    }
}

// Generic GroupOp implementations

fn list(group: &Group) -> Result<Vec<String>> {
    Ok(group.member_names()?)
}

fn create_group(group: &Group, state: &FileState, name: &str) -> Result<H5Group> {
    state.reserve(group, OBJECT_BYTES)?;
    let _change = state.change();
    Ok(H5Group::new(group.create_group(name)?, state))
}

fn open_group(group: &Group, state: &FileState, name: &str) -> Result<H5Group, IoError> {
    group
        .group(name)
        .map(|x| H5Group::new(x, state))
        .map_err(|e| io_error(e, name))
}

fn io_error(e: hdf5::Error, name: &str) -> IoError {
    if e.contains_minor(hdf5::MinorErrorCode::NotFound) {
        IoError::NotFound(name.to_owned())
    } else {
        IoError::Other(e.into())
    }
}

fn new_dataset<T: BackendData>(
    group: &Group,
    state: &FileState,
    name: &str,
    shape: &Shape,
    config: WriteConfig,
) -> Result<H5Dataset> {
    state.reserve(group, OBJECT_BYTES)?;
    let _change = state.change();
    let dtype = T::DTYPE;
    let mut builder = match dtype {
        ScalarType::U8 => group.new_dataset::<u8>(),
        ScalarType::U16 => group.new_dataset::<u16>(),
        ScalarType::U32 => group.new_dataset::<u32>(),
        ScalarType::U64 => group.new_dataset::<u64>(),
        ScalarType::I8 => group.new_dataset::<i8>(),
        ScalarType::I16 => group.new_dataset::<i16>(),
        ScalarType::I32 => group.new_dataset::<i32>(),
        ScalarType::I64 => group.new_dataset::<i64>(),
        ScalarType::F32 => group.new_dataset::<f32>(),
        ScalarType::F64 => group.new_dataset::<f64>(),
        ScalarType::Bool => group.new_dataset::<bool>(),
        ScalarType::String => group.new_dataset::<VarLenUnicode>(),
    };

    let is_decimal = matches!(dtype, ScalarType::F32 | ScalarType::F64);
    let shuffle = if is_decimal && shape.ndim() > 1 {
        // Sorted by the place of bytes, they can take twice the space
        BloscShuffle::None
    } else {
        BloscShuffle::Byte
    };
    builder = match config.compression {
        None => builder,
        Some(Compression::Gzip(level)) => builder.deflate(level.clamp(1, 9)),
        // Only references, the text itself is never compressed
        Some(_) if dtype == ScalarType::String => builder.shuffle().deflate(1),
        Some(Compression::Auto) => builder.blosc_zstd(2, shuffle),
        Some(Compression::Zst(level)) => {
            builder.blosc_zstd(Compression::blosc_level(level), shuffle)
        }
        Some(Compression::Lz4(level)) => builder.blosc_lz4(level.clamp(1, 9), shuffle),
    };

    builder = if let Some(s) = config.block_size {
        if s.as_ref().iter().all(|&x| x > 0) {
            builder.chunk(s.as_ref())
        } else {
            builder
        }
    } else {
        builder
    };

    let s: hdf5::Extents = hdf5::SimpleExtents::resizable(shape.as_ref()).into();
    let dataset = builder.shape(s).create(name)?;
    Ok(H5Dataset::created(dataset, state))
}

fn open_dataset(group: &Group, state: &FileState, name: &str) -> Result<H5Dataset, IoError> {
    let deletions = state.deletions();
    let dataset = group.dataset(name).map_err(|e| io_error(e, name))?;
    let state = state.dataset(&dataset);
    Result::Ok(H5Dataset::new(dataset, state, deletions))
}

fn delete(group: &Group, state: &FileState, name: &str) -> Result<()> {
    draft::finish_failed(group, state)?;
    text::finish(group, state)?;
    state.delete(|| group.unlink(name))?;
    // Before the space is used again
    flush(group)
}

fn exists(group: &Group, name: &str) -> Result<bool> {
    Ok(group.link_exists(name))
}

fn create_scalar_data<D: BackendData>(
    group: &Group,
    state: &FileState,
    name: &str,
    data: &D,
) -> Result<H5Dataset> {
    let data = data.as_dyn();
    let len = match &data {
        DynScalar::String(x) => 2 * x.len() as u64,
        _ => 0,
    };
    state.reserve(group, OBJECT_BYTES + len)?;
    let _change = state.change();
    match data {
        DynScalar::U8(x) => {
            let dataset = group.new_dataset::<u8>().create(name)?;
            dataset.write_scalar(&x)?;
            Ok(dataset)
        }
        DynScalar::U16(x) => {
            let dataset = group.new_dataset::<u16>().create(name)?;
            dataset.write_scalar(&x)?;
            Ok(dataset)
        }
        DynScalar::U32(x) => {
            let dataset = group.new_dataset::<u32>().create(name)?;
            dataset.write_scalar(&x)?;
            Ok(dataset)
        }
        DynScalar::U64(x) => {
            let dataset = group.new_dataset::<u64>().create(name)?;
            dataset.write_scalar(&x)?;
            Ok(dataset)
        }
        DynScalar::I8(x) => {
            let dataset = group.new_dataset::<i8>().create(name)?;
            dataset.write_scalar(&x)?;
            Ok(dataset)
        }
        DynScalar::I16(x) => {
            let dataset = group.new_dataset::<i16>().create(name)?;
            dataset.write_scalar(&x)?;
            Ok(dataset)
        }
        DynScalar::I32(x) => {
            let dataset = group.new_dataset::<i32>().create(name)?;
            dataset.write_scalar(&x)?;
            Ok(dataset)
        }
        DynScalar::I64(x) => {
            let dataset = group.new_dataset::<i64>().create(name)?;
            dataset.write_scalar(&x)?;
            Ok(dataset)
        }
        DynScalar::F32(x) => {
            let dataset = group.new_dataset::<f32>().create(name)?;
            dataset.write_scalar(&x)?;
            Ok(dataset)
        }
        DynScalar::F64(x) => {
            let dataset = group.new_dataset::<f64>().create(name)?;
            dataset.write_scalar(&x)?;
            Ok(dataset)
        }
        DynScalar::Bool(x) => {
            let dataset = group.new_dataset::<bool>().create(name)?;
            dataset.write_scalar(&x)?;
            Ok(dataset)
        }
        DynScalar::String(x) => {
            let dataset = group.new_dataset::<VarLenUnicode>().create(name)?;
            dataset.write_scalar(&x.parse::<VarLenUnicode>()?)?;
            Ok(dataset)
        }
    }
    .map(|x| H5Dataset::created(x, state))
}

/// `rows` is set if the selection consists of whole rows.
fn read_numeric<T: H5Type + bytemuck::Pod, D: Dimension>(
    from: &H5Dataset,
    rows: Option<Range<usize>>,
    select: Selection,
) -> Result<Array<T, D>> {
    let dataset = &from.dataset;
    #[cfg(unix)]
    {
        let direct = rows.and_then(|rows| {
            if rows.len() == dataset.shape()[0] {
                direct::read(dataset, &from.state)
            } else {
                direct::read_rows(dataset, &from.state, &[rows])
            }
        });
        if let Some(arr) = direct.or_else(|| direct::read_large(dataset, select.clone())) {
            return Ok(arr);
        }
    }
    #[cfg(not(unix))]
    let _ = rows;
    Ok(dataset.read_slice::<T, _, D>(select)?)
}

/// Read ranges of whole rows, one after the other. `None`: not possible, or few bytes.
#[cfg(unix)]
fn read_row_ranges(from: &H5Dataset, rows: &[Range<usize>]) -> Option<DynArray> {
    macro_rules! read {
        ($ty:ty) => {
            direct::read_rows::<$ty, IxDyn>(&from.dataset, &from.state, rows).map(Into::into)
        };
    }
    match from.dtype().ok()? {
        ScalarType::I8 => read!(i8),
        ScalarType::I16 => read!(i16),
        ScalarType::I32 => read!(i32),
        ScalarType::I64 => read!(i64),
        ScalarType::U8 => read!(u8),
        ScalarType::U16 => read!(u16),
        ScalarType::U32 => read!(u32),
        ScalarType::U64 => read!(u64),
        ScalarType::F32 => read!(f32),
        ScalarType::F64 => read!(f64),
        ScalarType::Bool | ScalarType::String => None,
    }
}

/// The selected rows, if consecutive and complete.
fn selected_rows(bounds: &SelectInfoBounds, shape: &Shape) -> Option<Range<usize>> {
    let (rows, rest) = bounds.as_ref().split_first()?;
    let is_full = |(x, &n): (&SelectInfoElemBounds, &usize)| x.is_full(n);
    match rows {
        SelectInfoElemBounds::Slice(x)
            if x.step == 1
                && x.start <= x.end
                && bounds.as_ref().len() == shape.ndim()
                && rest.iter().zip(&shape.as_ref()[1..]).all(is_full) =>
        {
            Some(x.start..x.end)
        }
        _ => None,
    }
}

/// Parts of up to [`WRITE_BYTES`]. `None`: write at once.
fn split_rows<T>(
    dataset: &H5Dataset,
    bounds: &SelectInfoBounds,
) -> Option<impl Iterator<Item = Range<usize>> + use<T>> {
    let (rows, rest) = bounds.as_ref().split_first()?;
    let SelectInfoElemBounds::Slice(rows) = rows else {
        return None;
    };
    let row_bytes = size_of::<T>()
        * rest
            .iter()
            .map(SelectInfoElemBounds::len)
            .product::<usize>();
    if rows.step != 1 || rows.end.saturating_sub(rows.start) * row_bytes <= WRITE_BYTES {
        return None;
    }
    let chunk = dataset.dataset.chunk().map_or(1, |x| x[0]);
    let step = (WRITE_BYTES / row_bytes).max(1).next_multiple_of(chunk);
    let (start, end) = (rows.start, rows.end);
    Some(
        (start / step..end.div_ceil(step))
            .map(move |i| (i * step).max(start)..((i + 1) * step).min(end)),
    )
}

/// `more` counts bytes outside of the array.
fn write_array_impl<T, S>(
    container: &H5Dataset,
    arr: &CowArray<'_, T, IxDyn>,
    selection: &[S],
    more: Option<fn(&T) -> usize>,
) -> Result<()>
where
    T: H5Type + Clone,
    S: AsRef<SelectInfoElem>,
{
    let bounds = SelectInfoBounds::new(&selection, &container.shape())?;
    ensure!(
        bounds
            .iter()
            .map(SelectInfoElemBounds::len)
            .eq(arr.shape().iter().copied()),
        "cannot write an array of shape {:?} to {} selected elements",
        arr.shape(),
        bounds.iter().map(SelectInfoElemBounds::len).join(" x ")
    );
    let Some(parts) = split_rows::<T>(container, &bounds) else {
        return write_part(container, &arr.view(), selection, &bounds, more);
    };
    let mut selection: Vec<_> = selection.iter().map(|x| x.as_ref().clone()).collect();
    let mut start = 0;
    for rows in parts {
        let end = start + rows.len();
        selection[0] = rows.into();
        let arr = arr.slice_axis(Axis(0), (start..end).into());
        let bounds = SelectInfoBounds::new(&selection, &container.shape())?;
        write_part(container, &arr, &selection, &bounds, more)?;
        start = end;
    }
    Ok(())
}

fn write_part<T, S>(
    container: &H5Dataset,
    arr: &ArrayView<'_, T, IxDyn>,
    selection: &[S],
    bounds: &SelectInfoBounds,
    more: Option<fn(&T) -> usize>,
) -> Result<()>
where
    T: H5Type + Clone,
    S: AsRef<SelectInfoElem>,
{
    // Small items can waste half of their space
    let more = more.map_or(0, |f| arr.iter().map(|x| 2 * f(x) + 64).sum());
    let bytes = written_bytes(&container.dataset, bounds, size_of::<T>()) + more as u64;
    let state = &container.state;
    state.file().reserve(&container.dataset, bytes)?;
    let (select, _) = into_selection(selection, container.shape())?;
    let _change = state.change();
    container
        .dataset
        .write_slice(&arr.as_standard_layout(), select)?;
    Ok(())
}

/// Compressed on all threads if possible.
fn write_numeric<T, S>(
    container: &H5Dataset,
    arr: &CowArray<'_, T, IxDyn>,
    selection: &[S],
) -> Result<()>
where
    T: H5Type + Pod + Sync,
    S: AsRef<SelectInfoElem>,
{
    let dataset = &container.dataset;
    let shape = container.shape();
    if let Some(writer) = ChunkWriter::new::<T>(dataset, arr.len() * size_of::<T>())
        && let bounds = SelectInfoBounds::new(&selection, &shape)?
        && let Some(rows) = selected_rows(&bounds, &shape)
        && rows.len() == arr.len_of(Axis(0))
        && arr.shape()[1..] == shape.as_ref()[1..]
        && let whole = writer.whole_rows(&rows)
        && !whole.is_empty()
    {
        let mut selection: Vec<_> = selection.iter().map(|x| x.as_ref().clone()).collect();
        let get = |part: &Range<usize>| {
            let part = part.start - rows.start..part.end - rows.start;
            arr.slice_axis(Axis(0), part.into())
        };
        for part in [rows.start..whole.start, whole.end..rows.end] {
            if !part.is_empty() {
                let arr = get(&part).into();
                selection[0] = part.into();
                write_array_impl(container, &arr, &selection, None)?;
            }
        }
        let state = &container.state;
        for part in writer.parts(whole, size_of::<T>()) {
            selection[0] = part.clone().into();
            if !writer.is_new(&part) {
                write_array_impl(container, &get(&part).into(), &selection, None)?;
                continue;
            }
            let bounds = SelectInfoBounds::new(&selection, &shape)?;
            let bytes = written_bytes(dataset, &bounds, size_of::<T>());
            state.file().reserve(dataset, bytes)?;
            let _change = state.change();
            writer.write(&get(&part), part.start)?;
        }
        return Ok(());
    }
    write_array_impl(container, arr, selection, None)
}

/// The most that a write to these elements adds to the file.
fn written_bytes(dataset: &Dataset, bounds: &SelectInfoBounds, item: usize) -> u64 {
    let shape = dataset.shape();
    let Some(chunk) = dataset.chunk() else {
        return (shape.iter().product::<usize>() * item) as u64;
    };
    let n_chunks = |((x, &chunk), &n): ((&SelectInfoElemBounds, &usize), &usize)| match x {
        _ if x.is_empty() => 0,
        SelectInfoElemBounds::Slice(_) => {
            let (a, b) = (x.index(0) / chunk, x.index(x.len() - 1) / chunk);
            a.abs_diff(b) + 1
        }
        SelectInfoElemBounds::Index(x) => x.len().min(n.div_ceil(chunk)),
    };
    let n: usize = bounds
        .iter()
        .zip(&chunk)
        .zip(&shape)
        .map(n_chunks)
        .product();
    // Compression can add some, and each chunk is in an index
    let bytes = chunk.iter().product::<usize>() * item;
    (n * (bytes + bytes / 64 + 256)) as u64
}

impl DatasetOp<H5> for H5Dataset {
    fn dtype(&self) -> Result<ScalarType> {
        if let Some(dtype) = self.dtype.get() {
            return Ok(*dtype);
        }
        if let Some(dtype) = self.state.dtype() {
            return Ok(*self.dtype.get_or_init(|| dtype));
        }
        let dtype = self.dataset.dtype()?.to_descriptor();
        let ty = match dtype.map_err(|x| Unsupported(x.to_string()))? {
            TypeDescriptor::Unsigned(U1) => ScalarType::U8,
            TypeDescriptor::Unsigned(U2) => ScalarType::U16,
            TypeDescriptor::Unsigned(U4) => ScalarType::U32,
            TypeDescriptor::Unsigned(U8) => ScalarType::U64,
            TypeDescriptor::Integer(U1) => ScalarType::I8,
            TypeDescriptor::Integer(U2) => ScalarType::I16,
            TypeDescriptor::Integer(U4) => ScalarType::I32,
            TypeDescriptor::Integer(U8) => ScalarType::I64,
            TypeDescriptor::Float(FloatSize::U4) => ScalarType::F32,
            TypeDescriptor::Float(FloatSize::U8) => ScalarType::F64,
            TypeDescriptor::Boolean => ScalarType::Bool,
            TypeDescriptor::VarLenAscii | TypeDescriptor::VarLenUnicode => ScalarType::String,
            ty => bail!(Unsupported(format!("unsupported data type: {ty:?}"))),
        };
        if let Some(deletions) = self.deletions {
            self.state.set_dtype(deletions, ty);
        }
        Ok(*self.dtype.get_or_init(|| ty))
    }

    fn shape(&self) -> Shape {
        self.dataset.shape().into()
    }

    fn write_block_shape(&self) -> Option<Shape> {
        self.dataset.chunk().map(Into::into)
    }

    fn reshape(&mut self, shape: &Shape) -> Result<()> {
        text::finish_cut(self, shape.as_ref())?;
        self.state.file().reserve(&self.dataset, OBJECT_BYTES)?;
        let _change = self.state.change();
        let is_cut = shape.as_ref().iter().zip(self.dataset.shape());
        let is_cut = is_cut.into_iter().any(|(new, old)| *new < old);
        self.dataset.resize(shape.as_ref())?;
        if is_cut {
            // Before the space is used again
            flush(&self.dataset)?;
        }
        Ok(())
    }

    fn overwrite_scalar<T: BackendData>(&self, value: &T) -> Result<bool> {
        fn overwrite<T: H5Type>(container: &H5Dataset, value: &T) -> Result<bool> {
            /// A write to one page of the system cannot be interrupted.
            const PAGE: u64 = 1 << 12;
            let dataset = &container.dataset;
            let is_same = dataset.is_scalar()
                && dataset.dtype()? == Datatype::from_type::<T>()?
                && dataset
                    .offset()
                    .is_some_and(|x| x % PAGE + size_of::<T>() as u64 <= PAGE);
            if is_same {
                let _change = container.state.change();
                dataset.write_scalar(value)?;
            }
            Ok(is_same)
        }

        match value.as_dyn() {
            DynScalar::U8(x) => overwrite(self, &x),
            DynScalar::U16(x) => overwrite(self, &x),
            DynScalar::U32(x) => overwrite(self, &x),
            DynScalar::U64(x) => overwrite(self, &x),
            DynScalar::I8(x) => overwrite(self, &x),
            DynScalar::I16(x) => overwrite(self, &x),
            DynScalar::I32(x) => overwrite(self, &x),
            DynScalar::I64(x) => overwrite(self, &x),
            DynScalar::F32(x) => overwrite(self, &x),
            DynScalar::F64(x) => overwrite(self, &x),
            DynScalar::Bool(x) => overwrite(self, &x),
            DynScalar::String(_) => Ok(false),
        }
    }

    fn read_array_slice<T, S, D>(&self, selection: &[S]) -> Result<Array<T, D>>
    where
        T: BackendData,
        S: AsRef<SelectInfoElem>,
        D: Dimension,
    {
        // HDF5 hyperslabs can't step backwards, and a point selection needs one coordinate
        // per selected element. So read indexed axes from their lowest to their highest
        // index and pick in memory, and read negative steps forwards and invert the axis.
        let shape = self.shape();
        let bounds = SelectInfoBounds::new(&selection, &shape)?;
        check_memory::<T>(&bounds.out_shape())?;
        if T::DTYPE == ScalarType::String {
            text::finish(&self.dataset, self.state.file())?;
        }
        if bounds.iter().any(|x| match x {
            SelectInfoElemBounds::Index(_) => true,
            SelectInfoElemBounds::Slice(s) => s.step < 0,
        }) {
            #[cfg(unix)]
            if self.dtype()? == T::DTYPE
                && bounds.as_ref()[1..]
                    .iter()
                    .zip(&shape.as_ref()[1..])
                    .all(|(x, n)| x.is_full(*n))
                && let Some(arr) = read_row_ranges(self, &bounds.as_ref()[0].to_ranges())
            {
                return Ok(T::from_dyn_arr(arr)?.into_dimensionality::<D>()?);
            }
            let (mut picks, mut inverted) = (Vec::new(), Vec::new());
            let hyperslab: Vec<SelectInfoElem> = bounds
                .iter()
                .enumerate()
                .map(|(axis, x)| match x {
                    SelectInfoElemBounds::Index(idx) => {
                        let lo = idx.iter().min().copied().unwrap_or(0);
                        let hi = idx.iter().max().map_or(lo, |&max| max + 1);
                        picks.push((axis, idx.iter().map(|&i| i - lo).collect::<Vec<_>>()));
                        SelectInfoElem::from(lo..hi)
                    }
                    &SelectInfoElemBounds::Slice(s) => {
                        // the same elements in ascending order: from the last one up to `end`
                        let start = if s.step >= 0 {
                            s.start
                        } else {
                            inverted.push(axis);
                            if x.is_empty() {
                                s.end
                            } else {
                                x.index(x.len() - 1)
                            }
                        };
                        SelectInfoElem::Slice(ndarray::Slice {
                            start: start.cast_signed(),
                            end: Some(s.end.cast_signed()),
                            step: s.step.abs(),
                        })
                    }
                })
                .collect();
            let mut arr = self.read_array_slice::<T, _, IxDyn>(&hyperslab)?;
            for (axis, pick) in picks {
                arr = arr.select(ndarray::Axis(axis), &pick);
            }
            for axis in inverted {
                arr.invert_axis(ndarray::Axis(axis));
            }
            return Ok(arr.into_dimensionality::<D>()?);
        }
        let rows = selected_rows(&bounds, &shape);
        #[cfg(unix)]
        if T::DTYPE == ScalarType::String
            && rows.as_ref().is_some_and(|x| x.len() == shape[0])
            && let Some(arr) = direct::read_strings::<IxDyn>(&self.dataset, &self.state)
        {
            return T::from_dyn_arr(arr.into())?
                .into_dimensionality::<D>()
                .map_err(Into::into);
        }
        let (select, _) = into_selection(selection, shape)?;

        macro_rules! read_slice_typed {
            ($ty:ty) => {
                read_numeric::<$ty, D>(self, rows, select)?.into_dyn()
            };
        }

        let arr: DynArray = match T::DTYPE {
            ScalarType::I8 => read_slice_typed!(i8).into(),
            ScalarType::I16 => read_slice_typed!(i16).into(),
            ScalarType::I32 => read_slice_typed!(i32).into(),
            ScalarType::I64 => read_slice_typed!(i64).into(),
            ScalarType::U8 => read_slice_typed!(u8).into(),
            ScalarType::U16 => read_slice_typed!(u16).into(),
            ScalarType::U32 => read_slice_typed!(u32).into(),
            ScalarType::U64 => read_slice_typed!(u64).into(),
            ScalarType::F32 => read_slice_typed!(f32).into(),
            ScalarType::F64 => read_slice_typed!(f64).into(),
            ScalarType::Bool => {
                let arr = self.dataset.read_slice::<RawBool, _, D>(select)?;
                arr.into_dyn().mapv(bool::from).into()
            }
            ScalarType::String => {
                let arr = self.dataset.read_slice::<VarLenUnicode, _, D>(select)?;
                to_strings(&arr.into_dyn())?.into()
            }
        };
        T::from_dyn_arr(arr)?
            .into_dimensionality::<D>()
            .map_err(Into::into)
    }

    #[cfg(unix)]
    fn read_ranges_cast<T: BackendData>(&self, ranges: &[Range<usize>]) -> Result<Vec<T>> {
        if T::DTYPE == ScalarType::String {
            text::finish(&self.dataset, self.state.file())?;
        }
        // Other types are converted in blocks
        if (ranges.len() > 1 || self.dtype()? == T::DTYPE)
            && self.shape().ndim() == 1
            && let Some(arr) = read_row_ranges(self, ranges)
        {
            return Ok(T::from_dyn_arr(arr)?.into_raw_vec_and_offset().0);
        }
        read_each_range(self, ranges)
    }

    fn write_array_slice<S, T, D>(&self, data: CowArray<'_, T, D>, selection: &[S]) -> Result<()>
    where
        T: BackendData,
        S: AsRef<SelectInfoElem>,
        D: Dimension,
    {
        match BackendData::into_dyn_arr(data.into_dyn()) {
            DynCowArray::U8(x) => write_numeric(self, &x, selection),
            DynCowArray::U16(x) => write_numeric(self, &x, selection),
            DynCowArray::U32(x) => write_numeric(self, &x, selection),
            DynCowArray::U64(x) => write_numeric(self, &x, selection),
            DynCowArray::I8(x) => write_numeric(self, &x, selection),
            DynCowArray::I16(x) => write_numeric(self, &x, selection),
            DynCowArray::I32(x) => write_numeric(self, &x, selection),
            DynCowArray::I64(x) => write_numeric(self, &x, selection),
            DynCowArray::F32(x) => write_numeric(self, &x, selection),
            DynCowArray::F64(x) => write_numeric(self, &x, selection),
            DynCowArray::Bool(x) => write_array_impl(self, &x, selection, None),
            DynCowArray::String(x) => text::write(self, &x.view(), selection),
        }
    }
}

// Generic `LocationOp` functions

fn file(loc: &Location, state: &FileState) -> Result<H5File> {
    Ok(H5File {
        file: loc.file()?,
        state: state.clone(),
    })
}

fn path(loc: &Location) -> PathBuf {
    loc.name().into()
}

//-----------------------------------------------------------------------------
// Derived implementations
//-----------------------------------------------------------------------------

impl GroupOp<H5> for H5File {
    fn new_hidden_group(&self) -> Result<Option<H5Group>> {
        self.state.reserve(&self.file, OBJECT_BYTES)?;
        let _change = self.state.change();
        let group = draft::hidden_group(&self.file)?;
        Ok(Some(H5Group::new(group, &self.state)))
    }

    fn adopt(&self, hidden: &H5Group, name: &str) -> Result<()> {
        draft::adopt(&self.file, &self.state, &hidden.group, name)
    }

    fn list(&self) -> Result<Vec<String>> {
        list(&self.file)
    }

    fn new_group(&self, name: &str) -> Result<<H5 as Backend>::Group> {
        create_group(&self.file, &self.state, name)
    }

    fn open_group(&self, name: &str) -> Result<<H5 as Backend>::Group, IoError> {
        open_group(&self.file, &self.state, name)
    }

    fn new_empty_dataset<T: BackendData>(
        &self,
        name: &str,
        shape: &Shape,
        config: WriteConfig,
    ) -> Result<<H5 as Backend>::Dataset> {
        new_dataset::<T>(&self.file, &self.state, name, shape, config)
    }

    fn open_dataset(&self, name: &str) -> Result<<H5 as Backend>::Dataset, IoError> {
        open_dataset(&self.file, &self.state, name)
    }

    fn delete(&self, name: &str) -> Result<()> {
        delete(&self.file, &self.state, name)
    }

    fn exists(&self, name: &str) -> Result<bool> {
        exists(&self.file, name)
    }

    fn new_scalar_dataset<D: BackendData>(
        &self,
        name: &str,
        data: &D,
    ) -> Result<<H5 as Backend>::Dataset> {
        create_scalar_data(&self.file, &self.state, name, data)
    }
}

impl GroupOp<H5> for H5Group {
    fn new_hidden_group(&self) -> Result<Option<H5Group>> {
        self.state.reserve(&self.group, OBJECT_BYTES)?;
        let _change = self.state.change();
        let group = draft::hidden_group(&self.group)?;
        Ok(Some(H5Group::new(group, &self.state)))
    }

    fn adopt(&self, hidden: &H5Group, name: &str) -> Result<()> {
        draft::adopt(&self.group, &self.state, &hidden.group, name)
    }

    fn list(&self) -> Result<Vec<String>> {
        list(&self.group)
    }

    fn new_group(&self, name: &str) -> Result<<H5 as Backend>::Group> {
        create_group(&self.group, &self.state, name)
    }

    fn open_group(&self, name: &str) -> Result<<H5 as Backend>::Group, IoError> {
        open_group(&self.group, &self.state, name)
    }

    fn new_empty_dataset<T: BackendData>(
        &self,
        name: &str,
        shape: &Shape,
        config: WriteConfig,
    ) -> Result<<H5 as Backend>::Dataset> {
        new_dataset::<T>(&self.group, &self.state, name, shape, config)
    }

    fn open_dataset(&self, name: &str) -> Result<<H5 as Backend>::Dataset, IoError> {
        // Names may have changed.
        let Some(deletions) = self.state.deletions() else {
            return open_dataset(&self.group, &self.state, name);
        };
        let known = {
            let mut known = self.known.lock().unwrap_or_else(PoisonError::into_inner);
            if known.deletions != deletions {
                known.by_name.clear();
                known.deletions = deletions;
            }
            known.by_name.get(name).cloned()
        };
        if let Some((state, dataset)) = known.as_ref().and_then(|x| Some((x, x.dataset()?))) {
            let state = state.clone();
            return Result::Ok(H5Dataset::new(dataset, state, Some(deletions)));
        }
        let dataset = self.group.dataset(name).map_err(|e| io_error(e, name))?;
        let state = match known {
            Some(state) if !self.state.is_writable() => state,
            _ => self.state.dataset(&dataset),
        };
        let mut known = self.known.lock().unwrap_or_else(PoisonError::into_inner);
        if known.deletions == deletions {
            known.by_name.insert(name.into(), state.clone());
        }
        Result::Ok(H5Dataset::new(dataset, state, Some(deletions)))
    }

    fn delete(&self, name: &str) -> Result<()> {
        delete(&self.group, &self.state, name)
    }

    fn exists(&self, name: &str) -> Result<bool> {
        exists(&self.group, name)
    }

    fn new_scalar_dataset<D: BackendData>(
        &self,
        name: &str,
        data: &D,
    ) -> Result<<H5 as Backend>::Dataset> {
        create_scalar_data(&self.group, &self.state, name, data)
    }
}

impl AttributeOp<H5> for H5Group {
    fn store(&self) -> Result<<H5 as Backend>::Store> {
        file(&self.group, &self.state)
    }

    fn path(&self) -> PathBuf {
        path(&self.group)
    }

    fn new_json_attr(&mut self, name: &str, value: &Value) -> Result<()> {
        self.state.reserve(&self.group, attribute_bytes(value))?;
        let _change = self.state.change();
        write_json_attr(&self.group, name, value)
    }

    fn get_json_attr(&self, name: &str) -> Result<Value> {
        if self.group.attr(name)?.is_scalar() {
            read_scalar_attr(&self.group, name)
        } else {
            read_array_attr(&self.group, name)
        }
    }
}

impl AttributeOp<H5> for H5Dataset {
    fn store(&self) -> Result<<H5 as Backend>::Store> {
        file(&self.dataset, self.state.file())
    }

    fn path(&self) -> PathBuf {
        path(&self.dataset)
    }

    fn new_json_attr(&mut self, name: &str, value: &Value) -> Result<()> {
        let state = self.state.file();
        state.reserve(&self.dataset, attribute_bytes(value))?;
        let _change = state.change();
        write_json_attr(&self.dataset, name, value)
    }

    fn get_json_attr(&self, name: &str) -> Result<Value> {
        if self.dataset.attr(name)?.is_scalar() {
            read_scalar_attr(&self.dataset, name)
        } else {
            read_array_attr(&self.dataset, name)
        }
    }
}

///////////////////////////////////////////////////////////////////////////////
/// Auxiliary functions
///////////////////////////////////////////////////////////////////////////////
fn attribute_bytes(value: &Value) -> u64 {
    let more = |x: &Value| 2 * x.as_str().map_or(0, str::len) + 64;
    let n = value
        .as_array()
        .map_or(more(value), |x| x.iter().map(more).sum());
    OBJECT_BYTES + n as u64
}

fn write_json_attr(loc: &Location, name: &str, value: &Value) -> Result<()> {
    match value {
        Value::Null => Ok(()),
        Value::Bool(b) => write_scalar_attr(loc, name, b),
        Value::Number(n) => {
            if let Some(i) = n.as_u64() {
                write_scalar_attr(loc, name, &i)
            } else if let Some(i) = n.as_i64() {
                write_scalar_attr(loc, name, &i)
            } else if let Some(f) = n.as_f64() {
                write_scalar_attr(loc, name, &f)
            } else {
                bail!("number {n} cannot be converted to u64, i64 or f64")
            }
        }
        Value::String(s) => write_scalar_attr(loc, name, s),
        Value::Array(_) => {
            if let Some(x) = json_to_ndarray(value, Value::as_i64)? {
                write_array_attr(loc, name, &x)
            } else if let Some(x) = json_to_ndarray(value, Value::as_f64)? {
                write_array_attr(loc, name, &x)
            } else if let Some(x) = json_to_ndarray(value, |x| x.as_str().map(str::to_string))? {
                write_array_attr(loc, name, &x)
            } else {
                bail!("array cannot be converted to i64, f64 or string")
            }
        }
        Value::Object(_) => bail!("attributes of object type are not supported"),
    }
}

/// As it is in the file: other programs can write any number.
#[derive(Clone, Copy)]
#[repr(transparent)]
struct RawBool(u8);

// SAFETY: HDF5 stores `bool` as one byte.
unsafe impl H5Type for RawBool {
    fn type_descriptor() -> TypeDescriptor {
        TypeDescriptor::Boolean
    }
}

impl From<RawBool> for bool {
    fn from(x: RawBool) -> Self {
        x.0 != 0
    }
}

/// `VarLenUnicode` is not checked.
fn to_string(x: &VarLenUnicode) -> Result<String> {
    let text = std::str::from_utf8(x.as_bytes()).context("the file has text that is not UTF-8")?;
    Ok(text.to_owned())
}

fn to_strings<D: Dimension>(x: &Array<VarLenUnicode, D>) -> Result<Array<String, D>> {
    let data: Vec<_> = x.iter().map(to_string).try_collect()?;
    Ok(Array::from_shape_vec(x.raw_dim(), data)?)
}

fn to_varlen_unicode<D: Dimension>(x: &ArrayView<String, D>) -> Result<Array<VarLenUnicode, D>> {
    let data: Vec<VarLenUnicode> = x.iter().map(|s| s.parse()).collect::<Result<_, _>>()?;
    Ok(Array::from_shape_vec(x.raw_dim(), data)?)
}

fn read_scalar_attr(loc: &Location, name: &str) -> Result<Value> {
    let attr = loc.attr(name)?;
    let result = match attr.dtype()?.to_descriptor()? {
        TypeDescriptor::VarLenUnicode | TypeDescriptor::VarLenAscii => {
            to_string(&attr.read_scalar::<VarLenUnicode>()?)?.into()
        }
        TypeDescriptor::Boolean => bool::from(attr.read_scalar::<RawBool>()?).into(),
        TypeDescriptor::Unsigned(_) => attr.read_scalar::<u64>()?.into(),
        TypeDescriptor::Integer(_) => attr.read_scalar::<i64>()?.into(),
        TypeDescriptor::Float(_) => attr.read_scalar::<f64>()?.into(),
        v => bail!("Unsupported type {v}"),
    };
    Ok(result)
}

fn read_array_attr(loc: &Location, name: &str) -> Result<Value> {
    let attr = loc.attr(name)?;
    let result = match attr.dtype()?.to_descriptor()? {
        TypeDescriptor::VarLenUnicode | TypeDescriptor::VarLenAscii => {
            let arr = attr.read::<VarLenUnicode, IxDyn>()?;
            ndarray_to_json(&to_strings(&arr)?)
        }
        TypeDescriptor::Boolean => {
            ndarray_to_json(&attr.read::<RawBool, IxDyn>()?.mapv(bool::from))
        }
        TypeDescriptor::Unsigned(_) => ndarray_to_json(&attr.read::<u64, IxDyn>()?),
        TypeDescriptor::Integer(_) => ndarray_to_json(&attr.read::<i64, IxDyn>()?),
        TypeDescriptor::Float(_) => ndarray_to_json(&attr.read::<f64, IxDyn>()?),
        v => bail!("Unsupported type {v}"),
    };
    Ok(result)
}

fn write_array_attr<'a, A, D, Dim>(loc: &Location, name: &str, value: A) -> Result<()>
where
    A: Into<ArrayView<'a, D, Dim>>,
    D: BackendData,
    Dim: Dimension,
{
    let _ = loc.delete_attr(name);
    let value = value.into().into_dyn().into();
    match BackendData::into_dyn_arr(value) {
        DynCowArray::U8(x) => loc.new_attr_builder().with_data(x.view()).create(name)?,
        DynCowArray::U16(x) => loc.new_attr_builder().with_data(x.view()).create(name)?,
        DynCowArray::U32(x) => loc.new_attr_builder().with_data(x.view()).create(name)?,
        DynCowArray::U64(x) => loc.new_attr_builder().with_data(x.view()).create(name)?,
        DynCowArray::I8(x) => loc.new_attr_builder().with_data(x.view()).create(name)?,
        DynCowArray::I16(x) => loc.new_attr_builder().with_data(x.view()).create(name)?,
        DynCowArray::I32(x) => loc.new_attr_builder().with_data(x.view()).create(name)?,
        DynCowArray::I64(x) => loc.new_attr_builder().with_data(x.view()).create(name)?,
        DynCowArray::F32(x) => loc.new_attr_builder().with_data(x.view()).create(name)?,
        DynCowArray::F64(x) => loc.new_attr_builder().with_data(x.view()).create(name)?,
        DynCowArray::Bool(x) => loc.new_attr_builder().with_data(x.view()).create(name)?,
        DynCowArray::String(x) => {
            let data: Array<VarLenUnicode, Dim> =
                to_varlen_unicode(&x.view())?.into_dimensionality()?;
            loc.new_attr_builder().with_data(data.view()).create(name)?
        }
    };
    Ok(())
}

fn write_scalar_attr<D: BackendData>(loc: &Location, name: &str, value: &D) -> Result<()> {
    let _ = loc.delete_attr(name);
    match value.as_dyn() {
        DynScalar::U8(x) => loc.new_attr::<u8>().create(name)?.write_scalar(&x)?,
        DynScalar::U16(x) => loc.new_attr::<u16>().create(name)?.write_scalar(&x)?,
        DynScalar::U32(x) => loc.new_attr::<u32>().create(name)?.write_scalar(&x)?,
        DynScalar::U64(x) => loc.new_attr::<u64>().create(name)?.write_scalar(&x)?,
        DynScalar::I8(x) => loc.new_attr::<i8>().create(name)?.write_scalar(&x)?,
        DynScalar::I16(x) => loc.new_attr::<i16>().create(name)?.write_scalar(&x)?,
        DynScalar::I32(x) => loc.new_attr::<i32>().create(name)?.write_scalar(&x)?,
        DynScalar::I64(x) => loc.new_attr::<i64>().create(name)?.write_scalar(&x)?,
        DynScalar::F32(x) => loc.new_attr::<f32>().create(name)?.write_scalar(&x)?,
        DynScalar::F64(x) => loc.new_attr::<f64>().create(name)?.write_scalar(&x)?,
        DynScalar::Bool(x) => loc.new_attr::<bool>().create(name)?.write_scalar(&x)?,
        DynScalar::String(x) => {
            let value_: VarLenUnicode = x.parse()?;
            loc.new_attr::<VarLenUnicode>()
                .create(name)?
                .write_scalar(&value_)?;
        }
    }
    Ok(())
}

fn into_selection<S, E>(selection: S, shape: Shape) -> Result<(Selection, Shape)>
where
    S: AsRef<[E]>,
    E: AsRef<SelectInfoElem>,
{
    if selection.as_ref().iter().all(|x| x.as_ref().is_full()) {
        return Ok((Selection::All, shape));
    }
    let bounded_selection = SelectInfoBounds::new(&selection, &shape)?;
    let out_shape = bounded_selection.out_shape();
    let selection = if let Some(idx) = bounded_selection.try_into_indices() {
        Selection::from(idx)
    } else {
        let slice: SliceInfo<_, _, _> = bounded_selection.try_into()?;
        Selection::try_from(slice)?
    };
    Ok((selection, out_shape))
}

fn json_to_ndarray<F, T>(json: &Value, f: F) -> Result<Option<ArrayD<T>>>
where
    F: Fn(&Value) -> Option<T>,
{
    // Recursively determine the shape of the JSON array
    fn get_shape(value: &Value) -> Vec<usize> {
        let mut shape = Vec::new();
        let mut current = value;
        while let Value::Array(arr) = current {
            shape.push(arr.len());
            if arr.is_empty() {
                break;
            }
            current = &arr[0];
        }
        shape
    }

    // Recursively flatten the JSON array to a Vec<i32>
    fn flatten_array<F, T>(value: &Value, f: &F) -> Option<Vec<T>>
    where
        F: Fn(&Value) -> Option<T>,
    {
        match value {
            Value::Array(arr) => {
                let mut flattened = Vec::new();
                for item in arr {
                    flattened.extend(flatten_array(item, f)?);
                }
                Some(flattened)
            }
            v => Some(vec![f(v)?]),
        }
    }

    // Get the shape and flatten the JSON
    let shape = get_shape(json);
    if let Some(flattened_data) = flatten_array(json, &f) {
        Ok(Some(ArrayD::from_shape_vec(IxDyn(&shape), flattened_data)?))
    } else {
        Ok(None)
    }
}

fn ndarray_to_json<T: Into<Value> + Clone>(array: &ArrayD<T>) -> Value {
    // Helper function to recursively convert ndarray to nested Vecs
    fn recursive_convert<T: Into<Value> + Clone>(array: &ArrayD<T>) -> Value {
        if array.ndim() == 1 {
            // Base case: 1D array, convert to Vec and serialize
            let vec = array.iter().cloned().collect::<Vec<T>>();
            vec.into()
        } else {
            // Recursive case: split along the first axis and apply recursively
            let nested_vec = array
                .outer_iter()
                .map(|sub_array| recursive_convert(&sub_array.to_owned().into_dyn()))
                .collect::<Vec<Value>>();
            Value::Array(nested_vec)
        }
    }

    recursive_convert(array)
}

/// test module
#[cfg(test)]
mod tests {
    use super::*;
    use anndata::s;
    use ndarray::{Array1, Axis, Ix1, concatenate};
    use ndarray_rand::RandomExt;
    use ndarray_rand::rand_distr::Uniform;
    use std::path::PathBuf;
    use tempfile::tempdir;

    pub fn with_tmp_dir<T, F: FnMut(PathBuf) -> T>(mut func: F) -> T {
        let dir = tempdir().unwrap();
        let path = dir.path().to_path_buf();
        func(path)
    }

    fn with_tmp_path<T, F: Fn(PathBuf) -> T>(func: F) -> T {
        with_tmp_dir(|dir| func(dir.join("temp.h5")))
    }

    #[test]
    fn test_basic() -> Result<()> {
        with_tmp_path(|path| {
            let file = H5::new(path.clone())?;
            let group = file.new_group("group")?;
            let subgroup = group.new_group("subgroup")?;

            assert_eq!(subgroup.path(), PathBuf::from("/group/subgroup"));
            Ok(())
        })
    }

    /// What was known of a deleted dataset is not used for a new one at the same address.
    #[test]
    fn test_reused_addresses() -> Result<()> {
        with_tmp_dir(|dir| {
            let file = H5::new(dir.join("test.h5"))?;
            let old = file.new_group("old")?;
            let new = file.new_group("new")?;
            old.new_scalar_dataset("x", &1_i32)?;
            let address = |x: &H5Dataset| x.dataset.loc_info().unwrap().token;

            let dataset = old.open_dataset("x")?;
            assert_eq!(dataset.dtype()?, ScalarType::I32);
            let old_address = address(&dataset);
            drop(dataset);
            old.delete("x")?;

            // `old` is still open
            let mut n_reused = 0;
            for i in 0..20 {
                let name = i.to_string();
                new.new_scalar_dataset(&name, &1_f32)?;
                let dataset = new.open_dataset(&name)?;
                n_reused += usize::from(address(&dataset) == old_address);
                assert_eq!(dataset.dtype()?, ScalarType::F32);
            }
            assert!(n_reused > 0);
            drop(old);
            Ok(())
        })
    }

    #[test]
    fn test_write_empty() -> Result<()> {
        with_tmp_path(|path| {
            let file = H5::new(&path)?;
            let group = file.new_group("group")?;
            let config = WriteConfig {
                ..Default::default()
            };

            let empty = Array1::<u8>::from_vec(Vec::new());
            let dataset = group.new_array_dataset("test", empty.view().into(), config)?;
            assert_eq!(empty, dataset.read_array::<u8, Ix1>()?);
            Ok(())
        })
    }

    #[test]
    fn test_write_slice() -> Result<()> {
        with_tmp_path(|path| -> Result<()> {
            let file = H5::new(&path)?;
            let config = WriteConfig {
                ..Default::default()
            };

            let mut dataset =
                file.new_empty_dataset::<i32>("test", &[20, 50].as_slice().into(), config)?;
            let arr = Array::random((20, 50), Uniform::new(0, 100).unwrap());

            // Repeatitive writes
            dataset.write_array_slice(arr.view().into(), s![.., ..].as_ref())?;
            dataset.write_array_slice(arr.view().into(), s![.., ..].as_ref())?;

            // Out-of-bounds writes should fail
            assert!(
                dataset
                    .write_array_slice(arr.view().into(), s![20..40, ..].as_ref())
                    .is_err()
            );

            // Reshape and write
            dataset.reshape(&[40, 50].as_slice().into())?;
            dataset.write_array_slice(arr.view().into(), s![20..40, ..].as_ref())?;

            // Read back is OK
            let merged = concatenate(Axis(0), &[arr.view(), arr.view()])?;
            assert_eq!(merged, dataset.read_array::<i32, _>()?);

            // Shrinking is OK
            dataset.reshape(&[20, 50].as_slice().into())?;
            assert_eq!(arr, dataset.read_array::<i32, _>()?);

            Ok(())
        })
    }
}
