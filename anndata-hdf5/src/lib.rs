#[cfg(unix)]
mod direct;
#[cfg_attr(not(unix), allow(dead_code))]
mod state;

use anndata::{
    backend::*,
    data::{
        DynArray, DynCowArray, DynScalar, SelectInfoBounds, SelectInfoElem, SelectInfoElemBounds,
        Shape,
    },
};

use anyhow::{Ok, Result, bail};
use hdf5::{
    File, Group, H5Type, Location, Selection,
    dataset::Dataset,
    types::IntSize::*,
    types::{FloatSize, TypeDescriptor, VarLenUnicode},
};
use ndarray::{Array, ArrayD, ArrayView, CowArray, Dimension, IxDyn, SliceInfo};
use std::collections::HashMap;
use std::ops::{Deref, Range};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use state::{DatasetState, FileState};

///////////////////////////////////////////////////////////////////////////////
// Type definitions
///////////////////////////////////////////////////////////////////////////////

pub struct H5;

/// Derefs to [`hdf5::File`]. For writable files this turns off fast reads, as
/// changes can go unnoticed. Same for [`H5Group`] and [`H5Dataset`].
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
}

impl H5Dataset {
    fn new(dataset: Dataset, file: &FileState) -> Self {
        let state = file.dataset(&dataset);
        Self { dataset, state }
    }
}

impl Deref for H5Dataset {
    type Target = Dataset;

    fn deref(&self) -> &Self::Target {
        self.state.file().expose();
        &self.dataset
    }
}

///////////////////////////////////////////////////////////////////////////////
// Backend implementation
///////////////////////////////////////////////////////////////////////////////

impl Backend for H5 {
    const NAME: &'static str = "hdf5";

    type Store = H5File;
    type Group = H5Group;
    type Dataset = H5Dataset;

    fn new<P: AsRef<Path>>(path: P) -> Result<Self::Store> {
        let file = H5File::new(File::create(path)?);
        // Flush empty files too.
        drop(file.state.change());
        Ok(file)
    }

    /// Opens a file as read-only, file must exist.
    fn open<P: AsRef<Path>>(path: P) -> Result<Self::Store> {
        open(path.as_ref(), File::open(&path)?)
    }

    /// Opens a file as read/write, file must exist.
    fn open_rw<P: AsRef<Path>>(path: P) -> Result<Self::Store> {
        open(path.as_ref(), File::open_rw(&path)?)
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
    Ok(file)
}

impl StoreOp<H5> for H5File {
    fn filename(&self) -> PathBuf {
        self.file.filename().into()
    }

    fn close(self) -> Result<()> {
        Ok(self.file.close()?)
    }
}

// Generic GroupOp implementations

fn list(group: &Group) -> Result<Vec<String>> {
    Ok(group.member_names()?)
}

fn create_group(group: &Group, state: &FileState, name: &str) -> Result<H5Group> {
    let _change = state.change();
    Ok(H5Group::new(group.create_group(name)?, state))
}

fn open_group(group: &Group, state: &FileState, name: &str) -> Result<H5Group> {
    Ok(H5Group::new(group.group(name)?, state))
}

fn new_dataset<T: BackendData>(
    group: &Group,
    state: &FileState,
    name: &str,
    shape: &Shape,
    config: WriteConfig,
) -> Result<H5Dataset> {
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

    builder = if let Some(compression) = config.compression {
        match compression {
            Compression::Gzip(lvl) => builder.deflate(lvl),
            Compression::Zst(lvl) => match dtype {
                ScalarType::String => builder.deflate(3),
                _ => builder.blosc_zstd(lvl, hdf5::filters::BloscShuffle::Byte),
            },
        }
    } else {
        builder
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
    Ok(H5Dataset::new(dataset, state))
}

fn open_dataset(group: &Group, state: &FileState, name: &str) -> Result<H5Dataset> {
    Ok(H5Dataset::new(group.dataset(name)?, state))
}

fn delete(group: &Group, state: &FileState, name: &str) -> Result<()> {
    Ok(state.delete(|| group.unlink(name))?)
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
    let _change = state.change();
    match data.as_dyn() {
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
            dataset.write_scalar(&x.parse::<VarLenUnicode>().unwrap())?;
            Ok(dataset)
        }
    }
    .map(|x| H5Dataset::new(x, state))
}

fn read_numeric<T: H5Type + bytemuck::Pod, D: Dimension>(
    from: &H5Dataset,
) -> hdf5::Result<Array<T, D>> {
    let H5Dataset { dataset, .. } = from;
    #[cfg(unix)]
    if let Some(arr) =
        direct::read(dataset, &from.state).or_else(|| direct::read_large(dataset, Selection::All))
    {
        return hdf5::Result::Ok(arr);
    }
    dataset.read::<T, D>()
}

fn read_numeric_slice<T: H5Type + bytemuck::Pod, D: Dimension>(
    from: &H5Dataset,
    rows: Option<Range<usize>>,
    select: Selection,
    shape: &Shape,
) -> Result<Array<T, D>> {
    let H5Dataset { dataset, .. } = from;
    #[cfg(unix)]
    if let Some(arr) = rows
        .and_then(|x| direct::read_rows(dataset, &from.state, x))
        .or_else(|| direct::read_large(dataset, select.clone()))
    {
        return Ok(arr);
    }
    #[cfg(not(unix))]
    let _ = rows;
    read_slice(dataset, select, shape)
}

fn read_slice<T: H5Type, D: Dimension>(
    dataset: &Dataset,
    select: Selection,
    shape: &Shape,
) -> Result<Array<T, D>> {
    if matches!(select, Selection::Points(_)) {
        Ok(dataset
            .read_slice_1d::<T, _>(select)?
            .into_shape_with_order(shape.as_ref())?
            .into_dimensionality::<D>()?)
    } else {
        Ok(dataset.read_slice::<T, _, D>(select)?)
    }
}

/// The selected rows, if consecutive and complete.
fn selected_rows<S: AsRef<SelectInfoElem>>(selection: &[S], shape: &Shape) -> Option<Range<usize>> {
    let bounds = SelectInfoBounds::new(&selection, shape);
    let (rows, rest) = bounds.as_ref().split_first()?;
    let is_full = |(x, &n): (&SelectInfoElemBounds, &usize)| x.is_full(n);
    match rows {
        SelectInfoElemBounds::Slice(x)
            if x.step == 1
                && x.start <= x.end
                && selection.len() == shape.ndim()
                && rest.iter().zip(&shape.as_ref()[1..]).all(is_full) =>
        {
            Some(x.start..x.end)
        }
        _ => None,
    }
}

fn read_strings<D: Dimension>(from: &H5Dataset) -> hdf5::Result<Array<String, D>> {
    let H5Dataset { dataset, .. } = from;
    #[cfg(unix)]
    if let Some(arr) = direct::read_strings(dataset, &from.state) {
        return hdf5::Result::Ok(arr);
    }
    let arr = dataset.read::<VarLenUnicode, D>()?;
    hdf5::Result::Ok(arr.map(|s| s.as_str().to_owned()))
}

impl DatasetOp<H5> for H5Dataset {
    fn dtype(&self) -> Result<ScalarType> {
        let ty = match self.dataset.dtype()?.to_descriptor()? {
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
            TypeDescriptor::VarLenAscii => ScalarType::String,
            TypeDescriptor::VarLenUnicode => ScalarType::String,
            ty => bail!("Unsupported type: {ty:?}"),
        };
        Ok(ty)
    }

    fn shape(&self) -> Shape {
        self.dataset.shape().into()
    }

    fn reshape(&mut self, shape: &Shape) -> Result<()> {
        let _change = self.state.change();
        Ok(self.dataset.resize(shape.as_ref())?)
    }

    fn read_scalar<T: BackendData>(&self) -> Result<T> {
        let val = match T::DTYPE {
            ScalarType::Bool => self.dataset.read_scalar::<bool>()?.as_dyn(),
            ScalarType::U8 => self.dataset.read_scalar::<u8>()?.as_dyn(),
            ScalarType::U16 => self.dataset.read_scalar::<u16>()?.as_dyn(),
            ScalarType::U32 => self.dataset.read_scalar::<u32>()?.as_dyn(),
            ScalarType::U64 => self.dataset.read_scalar::<u64>()?.as_dyn(),
            ScalarType::I8 => self.dataset.read_scalar::<i8>()?.as_dyn(),
            ScalarType::I16 => self.dataset.read_scalar::<i16>()?.as_dyn(),
            ScalarType::I32 => self.dataset.read_scalar::<i32>()?.as_dyn(),
            ScalarType::I64 => self.dataset.read_scalar::<i64>()?.as_dyn(),
            ScalarType::F32 => self.dataset.read_scalar::<f32>()?.as_dyn(),
            ScalarType::F64 => self.dataset.read_scalar::<f64>()?.as_dyn(),
            ScalarType::String => {
                let s = self.dataset.read_scalar::<VarLenUnicode>()?;
                s.to_string().as_dyn()
            }
        };
        BackendData::from_dyn(val)
    }

    fn read_array<T: BackendData, D>(&self) -> Result<Array<T, D>>
    where
        D: Dimension,
    {
        macro_rules! read_typed {
            ($ty:ty) => {{
                let arr: DynArray = read_numeric::<$ty, D>(self)?.into_dyn().into();
                T::from_dyn_arr(arr)?
                    .into_dimensionality::<D>()
                    .map_err(Into::into)
            }};
        }

        match T::DTYPE {
            ScalarType::I8 => read_typed!(i8),
            ScalarType::I16 => read_typed!(i16),
            ScalarType::I32 => read_typed!(i32),
            ScalarType::I64 => read_typed!(i64),
            ScalarType::U8 => read_typed!(u8),
            ScalarType::U16 => read_typed!(u16),
            ScalarType::U32 => read_typed!(u32),
            ScalarType::U64 => read_typed!(u64),
            ScalarType::F32 => read_typed!(f32),
            ScalarType::F64 => read_typed!(f64),
            ScalarType::Bool => {
                let arr: DynArray = self.dataset.read::<bool, D>()?.into_dyn().into();
                T::from_dyn_arr(arr)?
                    .into_dimensionality::<D>()
                    .map_err(Into::into)
            }
            ScalarType::String => {
                let arr: DynArray = read_strings::<D>(self)?.into_dyn().into();
                T::from_dyn_arr(arr)?
                    .into_dimensionality::<D>()
                    .map_err(Into::into)
            }
        }
    }

    fn read_dyn_array(&self) -> Result<DynArray> {
        match self.dtype()? {
            ScalarType::I8 => Ok(read_numeric::<i8, IxDyn>(self)?.into()),
            ScalarType::I16 => Ok(read_numeric::<i16, IxDyn>(self)?.into()),
            ScalarType::I32 => Ok(read_numeric::<i32, IxDyn>(self)?.into()),
            ScalarType::I64 => Ok(read_numeric::<i64, IxDyn>(self)?.into()),
            ScalarType::U8 => Ok(read_numeric::<u8, IxDyn>(self)?.into()),
            ScalarType::U16 => Ok(read_numeric::<u16, IxDyn>(self)?.into()),
            ScalarType::U32 => Ok(read_numeric::<u32, IxDyn>(self)?.into()),
            ScalarType::U64 => Ok(read_numeric::<u64, IxDyn>(self)?.into()),
            ScalarType::F32 => Ok(read_numeric::<f32, IxDyn>(self)?.into()),
            ScalarType::F64 => Ok(read_numeric::<f64, IxDyn>(self)?.into()),
            ScalarType::Bool => Ok(self.dataset.read::<bool, IxDyn>()?.into()),
            ScalarType::String => Ok(read_strings::<IxDyn>(self)?.into()),
        }
    }

    fn read_array_slice<T, S, D>(&self, selection: &[S]) -> Result<Array<T, D>>
    where
        T: BackendData,
        S: AsRef<SelectInfoElem>,
        D: Dimension,
    {
        let rows = selected_rows(selection, &self.shape());
        let (select, shape) = into_selection(selection, self.shape());

        macro_rules! read_slice_typed {
            ($ty:ty) => {{
                let arr = read_numeric_slice::<$ty, D>(self, rows, select, &shape)?;
                let arr: DynArray = arr.into_dyn().into();
                T::from_dyn_arr(arr)?
                    .into_dimensionality::<D>()
                    .map_err(Into::into)
            }};
        }

        match T::DTYPE {
            ScalarType::I8 => read_slice_typed!(i8),
            ScalarType::I16 => read_slice_typed!(i16),
            ScalarType::I32 => read_slice_typed!(i32),
            ScalarType::I64 => read_slice_typed!(i64),
            ScalarType::U8 => read_slice_typed!(u8),
            ScalarType::U16 => read_slice_typed!(u16),
            ScalarType::U32 => read_slice_typed!(u32),
            ScalarType::U64 => read_slice_typed!(u64),
            ScalarType::F32 => read_slice_typed!(f32),
            ScalarType::F64 => read_slice_typed!(f64),
            ScalarType::Bool => {
                let arr: DynArray = read_slice::<bool, D>(&self.dataset, select, &shape)?
                    .into_dyn()
                    .into();
                T::from_dyn_arr(arr)?
                    .into_dimensionality::<D>()
                    .map_err(Into::into)
            }
            ScalarType::String => {
                let arr = read_slice::<VarLenUnicode, D>(&self.dataset, select, &shape)?;
                let shape_d = arr.raw_dim();
                let vec = arr.into_raw_vec_and_offset().0;
                let strings: Vec<String> = vec.iter().map(|s| s.as_str().to_owned()).collect();
                let arr: DynArray = Array::from_shape_vec(shape_d, strings)
                    .unwrap()
                    .into_dyn()
                    .into();
                T::from_dyn_arr(arr)?
                    .into_dimensionality::<D>()
                    .map_err(Into::into)
            }
        }
    }

    fn write_array_slice<S, T, D>(&self, data: CowArray<'_, T, D>, selection: &[S]) -> Result<()>
    where
        T: BackendData,
        S: AsRef<SelectInfoElem>,
        D: Dimension,
    {
        fn write_array_impl<T, S>(
            container: &H5Dataset,
            arr: CowArray<'_, T, IxDyn>,
            selection: &[S],
        ) -> Result<()>
        where
            T: H5Type + Clone,
            S: AsRef<SelectInfoElem>,
        {
            let (select, _) = into_selection(selection, DatasetOp::shape(container));
            let _change = container.state.change();
            container
                .dataset
                .write_slice(&arr.as_standard_layout(), select)?;
            Ok(())
        }

        match BackendData::into_dyn_arr(data.into_dyn()) {
            DynCowArray::U8(x) => write_array_impl(self, x, selection),
            DynCowArray::U16(x) => write_array_impl(self, x, selection),
            DynCowArray::U32(x) => write_array_impl(self, x, selection),
            DynCowArray::U64(x) => write_array_impl(self, x, selection),
            DynCowArray::I8(x) => write_array_impl(self, x, selection),
            DynCowArray::I16(x) => write_array_impl(self, x, selection),
            DynCowArray::I32(x) => write_array_impl(self, x, selection),
            DynCowArray::I64(x) => write_array_impl(self, x, selection),
            DynCowArray::F32(x) => write_array_impl(self, x, selection),
            DynCowArray::F64(x) => write_array_impl(self, x, selection),
            DynCowArray::Bool(x) => write_array_impl(self, x, selection),
            DynCowArray::String(x) => {
                let data: Array<VarLenUnicode, _> = x.map(|x| x.parse().unwrap());
                write_array_impl(self, data.into(), selection)
            }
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

////////////////////////////////////////////////////////////////////////////////
// Derived implementations
////////////////////////////////////////////////////////////////////////////////

impl GroupOp<H5> for H5File {
    fn list(&self) -> Result<Vec<String>> {
        list(&self.file)
    }

    fn new_group(&self, name: &str) -> Result<<H5 as Backend>::Group> {
        create_group(&self.file, &self.state, name)
    }

    fn open_group(&self, name: &str) -> Result<<H5 as Backend>::Group> {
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

    fn open_dataset(&self, name: &str) -> Result<<H5 as Backend>::Dataset> {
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
    fn list(&self) -> Result<Vec<String>> {
        list(&self.group)
    }

    fn new_group(&self, name: &str) -> Result<<H5 as Backend>::Group> {
        create_group(&self.group, &self.state, name)
    }

    fn open_group(&self, name: &str) -> Result<<H5 as Backend>::Group> {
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

    fn open_dataset(&self, name: &str) -> Result<<H5 as Backend>::Dataset> {
        // Names may have changed.
        let Some(deletions) = self.state.deletions() else {
            return open_dataset(&self.group, &self.state, name);
        };
        let known = {
            let mut known = self.known.lock().unwrap();
            if known.deletions != deletions {
                known.by_name.clear();
                known.deletions = deletions;
            }
            known.by_name.get(name).cloned()
        };
        if let Some((state, dataset)) = known.as_ref().and_then(|x| Some((x, x.dataset()?))) {
            let state = state.clone();
            return Ok(H5Dataset { dataset, state });
        }
        let dataset = self.group.dataset(name)?;
        let state = match known {
            Some(state) if !self.state.is_writable() => state,
            _ => self.state.dataset(&dataset),
        };
        let mut known = self.known.lock().unwrap();
        if known.deletions == deletions {
            known.by_name.insert(name.into(), state.clone());
        }
        Ok(H5Dataset { dataset, state })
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
        let _change = self.state.change();
        match value {
            Value::Null => Ok(()),
            Value::Bool(b) => write_scalar_attr(&self.group, name, *b),
            Value::Number(n) => n
                .as_u64()
                .map(|i| write_scalar_attr(&self.group, name, i))
                .or_else(|| n.as_i64().map(|i| write_scalar_attr(&self.group, name, i)))
                .or_else(|| n.as_f64().map(|i| write_scalar_attr(&self.group, name, i)))
                .expect("number cannot be converted to u64, i64 or f64"),
            Value::String(s) => write_scalar_attr(&self.group, name, s.clone()),
            Value::Array(_) => json_to_ndarray(value, |x| x.as_i64())?
                .map(|x| write_array_attr(&self.group, name, &x))
                .or_else(|| {
                    json_to_ndarray(value, |x| x.as_f64())
                        .unwrap()
                        .map(|x| write_array_attr(&self.group, name, &x))
                })
                .or_else(|| {
                    json_to_ndarray(value, |x| x.as_str().map(|s| s.to_string()))
                        .unwrap()
                        .map(|x| write_array_attr(&self.group, name, &x))
                })
                .expect("array cannot be converted to i64, f64 or string"),
            Value::Object(_) => bail!("attributes of object type are not supported"),
        }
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
        let _change = self.state.file().change();
        match value {
            Value::Null => Ok(()),
            Value::Bool(b) => write_scalar_attr(&self.dataset, name, *b),
            Value::Number(n) => n
                .as_u64()
                .map(|i| write_scalar_attr(&self.dataset, name, i))
                .or_else(|| {
                    n.as_i64()
                        .map(|i| write_scalar_attr(&self.dataset, name, i))
                })
                .or_else(|| {
                    n.as_f64()
                        .map(|i| write_scalar_attr(&self.dataset, name, i))
                })
                .expect("number cannot be converted to u64, i64 or f64"),
            Value::String(s) => write_scalar_attr(&self.dataset, name, s.clone()),
            Value::Array(_) => json_to_ndarray(value, |x| x.as_i64())?
                .map(|x| write_array_attr(&self.dataset, name, &x))
                .or_else(|| {
                    json_to_ndarray(value, |x| x.as_f64())
                        .unwrap()
                        .map(|x| write_array_attr(&self.dataset, name, &x))
                })
                .or_else(|| {
                    json_to_ndarray(value, |x| x.as_str().map(|s| s.to_string()))
                        .unwrap()
                        .map(|x| write_array_attr(&self.dataset, name, &x))
                })
                .expect("array cannot be converted to i64, f64 or string"),
            Value::Object(_) => bail!("attributes of object type are not supported"),
        }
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
fn read_scalar_attr(loc: &Location, name: &str) -> Result<Value> {
    let attr = loc.attr(name)?;
    let result = match attr.dtype()?.to_descriptor()? {
        TypeDescriptor::VarLenUnicode => attr.read_scalar::<VarLenUnicode>()?.to_string().into(),
        TypeDescriptor::VarLenAscii => attr.read_scalar::<VarLenUnicode>()?.to_string().into(),
        TypeDescriptor::Boolean => attr.read_scalar::<bool>()?.into(),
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
            let shape = arr.raw_dim();
            let vec = arr.into_raw_vec_and_offset().0;
            let strings: Vec<String> = vec.iter().map(|s| s.as_str().to_owned()).collect();
            let arr_string = Array::from_shape_vec(shape, strings).unwrap();
            ndarray_to_json(&arr_string)
        }
        TypeDescriptor::Boolean => ndarray_to_json(&attr.read::<bool, IxDyn>()?),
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
    del_attr(loc, name);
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
                x.map(|x| x.parse().unwrap()).into_dimensionality()?;
            loc.new_attr_builder().with_data(data.view()).create(name)?
        }
    };
    Ok(())
}

fn write_scalar_attr<D: BackendData>(loc: &Location, name: &str, value: D) -> Result<()> {
    del_attr(loc, name);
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
            let value_: VarLenUnicode = x.parse().unwrap();
            loc.new_attr::<VarLenUnicode>()
                .create(name)?
                .write_scalar(&value_)?
        }
    };
    Ok(())
}

fn into_selection<S, E>(selection: S, shape: Shape) -> (Selection, Shape)
where
    S: AsRef<[E]>,
    E: AsRef<SelectInfoElem>,
{
    if selection.as_ref().iter().all(|x| x.as_ref().is_full()) {
        (Selection::All, shape)
    } else {
        let bounded_selection = SelectInfoBounds::new(&selection, &shape);
        let out_shape = bounded_selection.out_shape();
        if let Some(idx) = bounded_selection.try_into_indices() {
            (Selection::from(idx), out_shape)
        } else {
            let slice: SliceInfo<_, _, _> = bounded_selection.try_into().unwrap();
            (Selection::try_from(slice).unwrap(), out_shape)
        }
    }
}

fn del_attr(loc: &Location, name: &str) {
    unsafe {
        let c_name = std::ffi::CString::new(name).unwrap().into_raw();
        if hdf5_sys::h5a::H5Aexists(loc.id(), c_name) != 0 {
            hdf5_sys::h5a::H5Adelete(loc.id(), c_name);
        }
    }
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

    /// This crate must not expose HDF5 handles itself, which turns off fast reads.
    #[cfg(unix)]
    #[test]
    fn test_handles_are_not_exposed() -> Result<()> {
        with_tmp_path(|path| -> Result<()> {
            let config = WriteConfig::default;
            let numbers = Array1::from_iter(0..100_000);
            let strings = numbers.map(|x| x.to_string());
            let file = H5::new(&path)?;
            let mut group = file.new_group("a")?;
            group.new_attr("text", "x")?;
            group.new_attr("number", 1)?;
            group.get_attr::<String>("text")?;
            let mut dataset = group.new_array_dataset("x", numbers.view().into(), config())?;
            dataset.new_attr("list", vec![1, 2, 3])?;
            dataset.get_json_attr("list")?;
            dataset.reshape(&[90_000].as_slice().into())?;
            dataset
                .write_array_slice(numbers.view().into(), s![..].as_ref())
                .unwrap_err();
            dataset.write_array_slice(numbers.slice(ndarray::s![..9]).into(), s![..9].as_ref())?;
            group.new_array_dataset("strings", strings.view().into(), config())?;
            file.new_scalar_dataset("scalar", &1)?
                .read_scalar::<i32>()?;
            group.new_scalar_dataset("scalar", &"x".to_string())?;
            for name in ["x", "strings", "scalar"] {
                let dataset = group.open_dataset(name)?;
                file.open_dataset(&dataset.path().to_string_lossy())?;
                assert_eq!(dataset.store()?.filename(), file.filename());
                dataset.shape();
                dataset.dtype()?;
                dataset.read_dyn_array()?;
            }
            file.new_group("b")?.new_group("c")?;
            assert_eq!(
                file.open_group("b")?.open_group("c")?.path(),
                PathBuf::from("/b/c")
            );
            group.store()?.delete("b")?;
            group.delete("strings")?;
            assert!(!group.exists("strings")? && file.exists("a")?);
            assert_eq!((group.list()?.len(), file.list()?.len()), (2, 2));

            assert!(file.state.is_writable() && file.state.deletions().is_some());
            for _ in 0..2 {
                dataset.read_array_slice::<i32, _, Ix1>(s![10..20].as_ref())?;
            }
            assert!(group.open_dataset("x")?.state.dataset().is_some());
            group.member_names()?;
            assert!(file.state.deletions().is_none());
            Ok(())
        })
    }
}
