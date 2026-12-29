use crate::{
    backend::{
        AttributeOp, Backend, DataContainer, DataType, Draft, GroupOp, IoError, add,
        read_containers,
    },
    container::{
        base::{ArrayElem, Elem, Inner, InnerArrayElem, Slot, StackedArrayElem, write_array},
        write_placeholder,
    },
    data::*,
};

use anyhow::{Context, Result, anyhow, bail, ensure};
use itertools::Itertools;
use log::warn;
use parking_lot::{Mutex, MutexGuard, ReentrantMutex, ReentrantMutexGuard};
use smallvec::{SmallVec, smallvec};
use std::{
    collections::{HashMap, HashSet},
    fmt::Display,
    ops::{Deref, DerefMut},
    sync::Arc,
};

pub struct InnerElemCollection<B: Backend> {
    container: B::Group,
    data: HashMap<String, Elem<B>>,
}

impl<B: Backend> std::fmt::Debug for InnerElemCollection<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(self, f)
    }
}

impl<B: Backend> Deref for InnerElemCollection<B> {
    type Target = HashMap<String, Elem<B>>;

    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

impl<B: Backend> DerefMut for InnerElemCollection<B> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.data
    }
}

impl<B: Backend> std::fmt::Display for InnerElemCollection<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let keys = self
            .keys()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        write!(f, "Dict with keys: {keys}")
    }
}

impl<B: Backend> InnerElemCollection<B> {
    pub fn add_data(&mut self, key: &str, data: Data) -> Result<()> {
        match self.get_mut(key) {
            None => {
                data.check::<B>()?;
                let write = |group: &B::Group, name: &str| data.write(group, name);
                let container = add(&self.container, key, write)?;
                self.insert(key.to_string(), container.try_into()?);
            }
            Some(elem) => elem.inner()?.save(data)?,
        }
        Ok(())
    }

    pub fn remove_data(&mut self, key: &str) -> Result<()> {
        if let Some(elem) = self.get(key) {
            elem.clear()?;
            self.remove(key);
        }
        Ok(())
    }
}

impl<B: Backend> ElemCollection<B> {
    /// Copy all elements to a new file. Data frames keep their row names and categories.
    pub(crate) fn copy_to<O: Backend>(&self, to: &ElemCollection<O>) -> Result<()> {
        let elems = self.lock();
        for (name, elem) in elems.iter().flat_map(|x| x.iter()) {
            let elem = elem.inner()?;
            let mut to = to.inner_or_init()?;
            let write = |group: &O::Group, name: &str| copy_elem(&elem.container, group, name);
            let new = add(&to.container, name, write)?;
            to.insert(name.clone(), new.try_into()?);
        }
        Ok(())
    }

    /// The data frames, also those in dictionaries, with the names that lead to them.
    ///
    /// # Errors
    ///
    /// Returns an error if one cannot be read.
    pub fn tables(&self) -> Result<Vec<(Vec<String>, Table)>> {
        fn find<B: Backend>(
            elem: &DataContainer<B>,
            path: &[String],
            found: &mut Vec<(Vec<String>, Table)>,
        ) -> Result<()> {
            match elem.encoding_type()? {
                DataType::DataFrame => found.push((path.to_vec(), Table::read(elem)?)),
                DataType::Mapping => {
                    for (name, x) in read_containers::<B, _>(elem.as_group()?, Ok)? {
                        find(&x, &[path, &[name]].concat(), found)?;
                    }
                }
                _ => {}
            }
            Ok(())
        }
        let mut found = Vec::new();
        for (name, elem) in self.lock().iter().flat_map(|x| x.iter()) {
            find(
                &elem.inner()?.container,
                std::slice::from_ref(name),
                &mut found,
            )?;
        }
        Ok(found)
    }
}

fn copy_elem<B: Backend, O: Backend, G: GroupOp<O>>(
    from: &DataContainer<B>,
    to: &G,
    name: &str,
) -> Result<DataContainer<O>> {
    match from.encoding_type()? {
        DataType::DataFrame => Table::read(from)?.write(to, name),
        DataType::Mapping => {
            O::check_name(name)?;
            let mut group = to.new_group(name)?;
            MAPPING_ENCODING.save(&mut group)?;
            for (name, x) in read_containers::<B, _>(from.as_group()?, Ok)? {
                copy_elem(&x, &group, &name)?;
            }
            Ok(DataContainer::Group(group))
        }
        _ => Data::read(from)?.write(to, name),
    }
}

/// The contents of a [`Collection`]: a group and the elements read from it.
pub trait InnerCollection {
    /// Whether it holds no elements.
    fn is_empty(&self) -> bool;
    /// Drop every element from all its references, without deleting anything.
    fn drop_elems(&self);
    /// Delete the group from the backend.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to delete the group.
    fn delete(&self) -> Result<()>;
}

/// Creates a collection's group in the file, so a missing one is only written on the first `add`.
pub(crate) type Init<T> = Arc<dyn Fn() -> Result<Collection<T>> + Send + Sync>;

/// A group of elements ([`ElemCollection`] or [`AxisArrays`]).
/// It is empty if its group was not created yet, was deleted, or the file was closed.
pub struct Collection<T> {
    slot: Slot<T>,
    /// Shared by all clones, so closing the file stops every one from re-creating the group.
    init: Slot<Init<T>>,
    changes: Changes,
}

/// Held during each change of an [`AnnData`](crate::AnnData).
/// Comes before all other locks, so changes can take these in any order.
pub(crate) type Changes = Arc<ReentrantMutex<()>>;

pub type ElemCollection<B> = Collection<InnerElemCollection<B>>;
pub type AxisArrays<B> = Collection<InnerAxisArrays<B>>;

impl<T: std::fmt::Debug> std::fmt::Debug for Collection<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&self.slot, f)
    }
}

impl<T> Clone for Collection<T> {
    fn clone(&self) -> Self {
        Self {
            slot: self.slot.clone(),
            init: self.init.clone(),
            changes: self.changes.clone(),
        }
    }
}

impl<T: Display> Display for Collection<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.slot.fmt(f)
    }
}

impl<T: InnerCollection> Collection<T> {
    #[must_use]
    pub fn empty() -> Self {
        Self::from_slot(Slot::none())
    }

    fn from_inner(inner: T) -> Self {
        Self::from_slot(Slot::new(inner))
    }

    fn from_slot(slot: Slot<T>) -> Self {
        Self {
            slot,
            init: Slot::none(),
            changes: Changes::default(),
        }
    }

    /// Make the first write create the group with `init` while the collection is empty.
    pub(crate) fn with_init(mut self, init: Init<T>, changes: &Changes) -> Self {
        self.init.insert(init);
        self.changes = changes.clone();
        self
    }

    pub(crate) fn lock_changes(&self) -> ReentrantMutexGuard<'_, ()> {
        self.changes.lock()
    }

    /// Lock the collection for reading. `None` if it is empty.
    pub fn lock(&self) -> MutexGuard<'_, Option<T>> {
        self.slot.lock()
    }

    #[must_use]
    pub fn is_none(&self) -> bool {
        self.slot.is_none()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.lock().as_ref().is_none_or(T::is_empty)
    }

    /// Like [`Slot::inner`], but first creates the group if it is missing.
    pub(crate) fn inner_or_init(&self) -> Result<Inner<'_, T>> {
        let mut slot = self.slot.lock();
        if slot.is_none()
            && let Some(init) = self.init.lock().clone()
        {
            *slot = init()?.slot.extract();
        }
        MutexGuard::try_map(slot, Option::as_mut).map_err(|_| anyhow!("the collection is closed"))
    }

    /// Drop the collection and its elements from all references, without deleting anything,
    /// and stop it from creating its group again (used when closing the file).
    pub fn drop(&self) {
        // First, so no concurrent write re-creates the group after it is gone.
        self.init.drop();
        if let Some(x) = self.slot.extract() {
            x.drop_elems();
        }
    }

    /// Delete the collection from the backend and drop it and its elements.
    /// The next write creates it again.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to delete the group.
    pub fn clear(&self) -> Result<()> {
        let _changes = self.lock_changes();
        let mut slot = self.slot.lock();
        if let Some(x) = slot.as_ref() {
            x.delete()?;
            x.drop_elems();
        }
        *slot = None;
        Ok(())
    }
}

impl<B: Backend> InnerCollection for InnerElemCollection<B> {
    fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
    fn drop_elems(&self) {
        self.data.values().for_each(Slot::drop);
    }
    fn delete(&self) -> Result<()> {
        let g = &self.container;
        g.store()?.delete(&g.path().to_string_lossy())
    }
}

impl<B: Backend> ElemCollection<B> {
    /// Open the collection stored in `container`, reading all its elements.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to read the group or one of its elements.
    pub fn new(container: B::Group) -> Result<Self> {
        let data = read_containers(&container, Elem::try_from)?;
        Ok(Self::from_inner(InnerElemCollection { container, data }))
    }
}

#[derive(Debug, Copy, Clone, PartialEq)]
pub enum Axis {
    Row,       // Can perform row-wise operations.
    RowColumn, // Can perform row-wise and/or column-wise operations.
    Pairwise,  // Operations are carried out on both rows and columns at the same time.
}

impl Axis {
    /// Whether an array can be used with it.
    fn check(self, shape: &Shape) -> Result<()> {
        let n_dims = if self == Axis::Row { 1 } else { 2 };
        ensure!(
            shape.ndim() >= n_dims,
            "expecting an array with at least {n_dims} dimensions, but receive a {shape:?} array"
        );
        ensure!(
            self != Axis::Pairwise || shape[0] == shape[1],
            "expecting a square array, but receive a {shape:?} array"
        );
        Ok(())
    }
}

/// Nullable dimension. None means that the dimension is not set.
/// Dimension can be set only once. Once set, it cannot be changed.
/// Dim is wrapped in Arc<Mutex<>> to allow sharing between multiple `AxisArrays`
/// and other anndata structures.
/// Dim is used to ensure that the shapes of arrays added to `AnnData` are consistent.
#[derive(Debug, Clone)]
pub struct Dim(Arc<Mutex<Option<usize>>>);

impl Dim {
    #[must_use]
    pub fn empty() -> Self {
        Self(Arc::new(Mutex::new(None)))
    }

    #[must_use]
    pub fn new(n: usize) -> Self {
        Self(Arc::new(Mutex::new(Some(n))))
    }

    #[must_use]
    pub fn lock(&self) -> DimLock<'_> {
        DimLock(self.0.lock())
    }

    pub fn try_lock(&self) -> Option<DimLock<'_>> {
        self.0.try_lock().map(DimLock)
    }

    #[must_use]
    pub fn get(&self) -> usize {
        self.lock().get()
    }

    /// Set the dimension to `n`.
    ///
    /// # Errors
    ///
    /// Returns an error if the dimension is already set to a different value.
    pub fn try_set(&self, n: usize) -> Result<()> {
        self.lock().try_set(n)
    }

    /// Whether [`try_set`](Self::try_set) would work.
    pub(crate) fn check(&self, n: usize) -> Result<()> {
        self.lock().check(n)
    }

    pub(crate) fn set(&self, n: usize) {
        self.lock().set(n);
    }
}

impl Display for Dim {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self.lock().0 {
            None => write!(f, "None"),
            Some(n) => write!(f, "{n}"),
        }
    }
}

/// A lock guard for Dim.
pub struct DimLock<'a>(MutexGuard<'a, Option<usize>>);

impl DimLock<'_> {
    pub fn is_empty(&self) -> bool {
        self.0.is_none()
    }

    pub fn get(&self) -> usize {
        self.0.unwrap_or(0)
    }

    pub fn try_set(&mut self, n: usize) -> Result<()> {
        self.check(n)?;
        *self.0 = Some(n);
        Ok(())
    }

    fn check(&self, n: usize) -> Result<()> {
        if let Some(old) = *self.0
            && old != n
        {
            bail!("dimension cannot be changed from {old} to {n}");
        }
        Ok(())
    }

    pub(crate) fn set(&mut self, n: usize) {
        *self.0 = Some(n);
    }
}

pub enum IndexedAxis {
    Obs,
    Var,
}

impl IndexedAxis {
    fn as_str(&self) -> &'static str {
        match self {
            IndexedAxis::Obs => "obs",
            IndexedAxis::Var => "var",
        }
    }
}

pub struct InnerAxisArrays<B: Backend> {
    axis: Axis,
    container: B::Group,
    dim1: Option<Dim>, // If dim1 is None, mutating AxisArrays is not allowed.
    dim2: Option<Dim>, // If dim2 is None, mutating RowColumn AxisArrays is not allowed.
    indexed_axis: Option<IndexedAxis>, // Root dataframe ("obs"/"var") holding the names of the first axis, if needed (obsm/varm, but not obsp/varp)
    data: HashMap<String, ArrayElem<B>>,
}

impl<B: Backend> std::fmt::Debug for InnerAxisArrays<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(self, f)
    }
}

impl<B: Backend> Deref for InnerAxisArrays<B> {
    type Target = HashMap<String, ArrayElem<B>>;

    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

impl<B: Backend> DerefMut for InnerAxisArrays<B> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.data
    }
}

impl<B: Backend> std::fmt::Display for InnerAxisArrays<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let ty = match self.axis {
            Axis::Row => "row",
            Axis::RowColumn => "row/column",
            Axis::Pairwise => "pairwise",
        };
        let keys = self
            .keys()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        write!(f, "AxisArrays ({ty}) with keys: {keys}")
    }
}

impl<B: Backend> InnerAxisArrays<B> {
    /// Return the length of the first dimension.
    pub fn size(&self) -> usize {
        if let Some(dim) = &self.dim1 {
            dim.get()
        } else {
            self.data
                .values()
                .next()
                .map_or(0, |x| x.inner().map_or(0, |x| x.shape()[0]))
        }
    }

    fn dim1(&self) -> Result<&Dim> {
        self.dim1
            .as_ref()
            .context("cannot modify AxisArrays without a first dimension")
    }

    fn dim2(&self) -> Result<&Dim> {
        self.dim2
            .as_ref()
            .context("cannot modify AxisArrays without a second dimension")
    }

    /// Names along the first axis, i.e. the index dataframes stored here must have.
    fn axis_names(&self) -> Result<Option<DataFrameIndex>> {
        let Some(indexed_axis) = &self.indexed_axis else {
            return Ok(None);
        };
        let store = self.container.store()?;
        let obs_or_var = indexed_axis.as_str();
        let index = match DataContainer::<B>::open(&store, obs_or_var) {
            Ok(container) => DataFrameIndex::read(&container)?,
            Err(IoError::NotFound(_)) => return Ok(None),
            Err(e) => return Err(e.into()),
        };
        Ok((!index.is_empty()).then_some(index))
    }

    /// The data frames stored here.
    pub(crate) fn data_frames(&self) -> Result<Vec<Inner<'_, InnerArrayElem<B>>>> {
        let elems = self.data.values().map(Slot::inner);
        elems
            .filter_ok(|x| x.dtype() == DataType::DataFrame)
            .collect()
    }

    /// Write `obs` and `var` placeholders if they are missing. Call after adding an element,
    /// which can be the first with a known size.
    fn write_placeholders(&self, shape: &Shape) -> Result<()> {
        let path = self.container.path();
        let names: &[&str] = match path.file_name().and_then(|x| x.to_str()) {
            Some("obsm" | "obsp") => &["obs"],
            Some("varm" | "varp") => &["var"],
            Some("layers") => &["obs", "var"],
            _ => &[],
        };
        let store = self.container.store()?;
        names
            .iter()
            .zip(shape.as_ref())
            .try_for_each(|(name, n)| write_placeholder::<B>(&store, name, *n))
    }

    /// Without those that were lost in a failed change of a remote store.
    fn find(&self, key: &str) -> Option<&ArrayElem<B>> {
        let is_lost = |x: &ArrayElem<B>| {
            x.lock()
                .as_mut()
                .is_some_and(|x| matches!(x.container(), DataContainer::Null))
        };
        self.get(key).filter(|x| !is_lost(x))
    }

    pub fn add_data<D: Into<ArrayData>>(&mut self, key: &str, data: D) -> Result<()> {
        let data = data.into();
        data.check::<B>()?;
        // Check if the data is compatible with the current size
        let shape = data.shape();
        let is_df = matches!(data, ArrayData::DataFrame(_));
        self.check_shape(&shape)?;

        // A polars dataframe carries no index, so it gets the axis names.
        let index = if is_df { self.axis_names()? } else { None };
        let index = index.as_ref();
        match self.find(key) {
            None => {
                let write = |group: &B::Group, name: &str| write_array(&data, group, name, index);
                let elem = add(&self.container, key, write)?.try_into()?;
                self.insert(key.to_string(), elem);
            }
            Some(elem) => {
                let result = elem.save(data, index);
                if elem.is_none() {
                    self.remove(key);
                }
                result?;
            }
        }
        self.finish_add(&shape)
    }

    /// Whether an array fits.
    fn check_shape(&self, shape: &Shape) -> Result<()> {
        self.axis.check(shape)?;
        self.dim1()?.check(shape[0])?;
        if let Axis::RowColumn = self.axis {
            self.dim2()?.check(shape[1])?;
        }
        Ok(())
    }

    /// Set dimensions that were not known before the new array.
    fn finish_add(&self, shape: &Shape) -> Result<()> {
        self.dim1()?.set(shape[0]);
        if let Axis::RowColumn = self.axis {
            self.dim2()?.set(shape[1]);
        }
        self.write_placeholders(shape)
    }

    pub fn remove_data(&mut self, key: &str) -> Result<()> {
        if let Some(elem) = self.get(key) {
            elem.clear()?;
            self.remove(key);
        }
        Ok(())
    }

    /// Write the selected part of each array to `draft`. Data frames get `index`.
    /// Returns the arrays, and what their `finish_subset` needs after the commit.
    pub(crate) fn stage_subset(
        &self,
        draft: &mut Draft<B>,
        rows: &SelectInfoElem,
        columns: &SelectInfoElem,
        index: Option<&DataFrameIndex>,
    ) -> Result<Vec<StagedArray<'_, B>>> {
        let full = SelectInfoElem::full();
        let mut staged = Vec::new();
        for x in self.data.values() {
            let x = x.inner()?;
            let mut selection: SmallVec<[_; 3]> = smallvec![&full; x.shape().ndim()];
            selection[0] = rows;
            match self.axis {
                Axis::Row => {}
                Axis::RowColumn => selection[1] = columns,
                Axis::Pairwise => selection[1] = rows,
            }
            let cached = x.stage_subset(draft, &selection, index)?;
            staged.push((x, cached));
        }
        Ok(staged)
    }
}

/// An array that is about to be replaced, and its new values if they were in memory.
pub(crate) type StagedArray<'a, B> = (Inner<'a, InnerArrayElem<B>>, Option<ArrayData>);

impl<B: Backend> InnerCollection for InnerAxisArrays<B> {
    fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
    fn drop_elems(&self) {
        self.data.values().for_each(Slot::drop);
    }
    fn delete(&self) -> Result<()> {
        let g = &self.container;
        g.store()?.delete(&g.path().to_string_lossy())
    }
}

impl<B: Backend> AxisArrays<B> {
    /// The names that data frames get here. `None` if there are none, or this axis has no names.
    ///
    /// # Errors
    ///
    /// Returns an error if they cannot be read.
    pub fn axis_names(&self) -> Result<Option<DataFrameIndex>> {
        self.inner_or_init()?.axis_names()
    }

    pub(crate) fn add_from_iter<I, D>(&self, key: &str, data: I) -> Result<()>
    where
        I: Iterator<Item = D>,
        D: ArrayChunk,
    {
        let _changes = self.lock_changes();
        let (parent, old) = {
            let arrays = self.inner_or_init()?;
            let path = arrays.container.path();
            let path = path.to_str().context("non-UTF-8 path")?;
            let store = arrays.container.store()?;
            let parent = store.open_group(path.trim_start_matches('/'))?;
            (parent, arrays.find(key).cloned())
        };
        // `data` can read from here, so nothing else is locked meanwhile
        let write = |group: &B::Group, name: &str| {
            let container = D::write_by_chunk(data, group, name)
                .with_context(|| format!("failed to write data to AxisArrays with key: '{key}'"))?;
            self.inner_or_init()?
                .check_shape(&ArrayData::get_shape(&container)?)?;
            Ok(container)
        };
        let elem = if let Some(elem) = old {
            elem.replace_with(write)?;
            elem
        } else {
            ArrayElem::try_from(add(&parent, key, write)?)?
        };
        let shape = elem.inner()?.shape().clone();
        let mut arrays = self.inner_or_init()?;
        arrays.insert(key.to_string(), elem);
        arrays.finish_add(&shape)
    }

    /// Open the axis arrays stored in `group`.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to read the arrays, or their shapes are inconsistent with each other or with `dim1`/`dim2`.
    pub fn new(
        group: B::Group,
        axis: Axis,
        dim1: Option<&Dim>,
        dim2: Option<&Dim>,
        indexed_axis: Option<IndexedAxis>,
    ) -> Result<Self> {
        let data = read_containers(&group, ArrayElem::try_from)?;

        // Get shapes of arrays
        let shapes = data
            .values()
            .map(|v| anyhow::Ok(v.inner()?.shape().clone()))
            .collect::<Result<Vec<_>>>()?;

        // Check if shapes of arrays conform to axis
        shapes.iter().try_for_each(|x| axis.check(x))?;
        ensure!(
            shapes.iter().map(|x| x[0]).all_equal(),
            "the size of the 1st dimension of arrays must be equal"
        );
        if let Axis::RowColumn = axis {
            ensure!(
                shapes.iter().map(|x| x[1]).all_equal(),
                "the size of the 2nd dimension of arrays must be equal"
            );
        }

        if let Some(s) = shapes.first() {
            if let Some(d) = dim1 {
                d.try_set(s[0])?;
            }
            if let Axis::RowColumn = axis
                && let Some(d) = dim2
            {
                d.try_set(s[1])?;
            }
        }

        let arrays = InnerAxisArrays {
            container: group,
            dim1: dim1.cloned(),
            dim2: dim2.cloned(),
            indexed_axis,
            axis,
            data,
        };
        Ok(Self::from_inner(arrays))
    }
}

/// Stacked axis arrays, providing Read-only access to the data.
pub struct StackedAxisArrays<B: Backend> {
    axis: Axis,
    pub(crate) data: Arc<HashMap<String, StackedArrayElem<B>>>,
}

impl<B: Backend> Clone for StackedAxisArrays<B> {
    fn clone(&self) -> Self {
        Self {
            axis: self.axis,
            data: self.data.clone(),
        }
    }
}

impl<B: Backend> Deref for StackedAxisArrays<B> {
    type Target = HashMap<String, StackedArrayElem<B>>;

    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

impl<B: Backend> std::fmt::Display for StackedAxisArrays<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let ty = match self.axis {
            Axis::Row => "row",
            Axis::RowColumn => "row/column",
            Axis::Pairwise => "pairwise",
        };
        let keys = self
            .data
            .keys()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        write!(f, "Stacked AxisArrays ({ty}) with keys: {keys}")
    }
}

impl<B: Backend> StackedAxisArrays<B> {
    #[must_use]
    pub fn empty(axis: Axis) -> Self {
        Self {
            axis,
            data: Arc::new(HashMap::new()),
        }
    }

    pub(crate) fn new(axis: Axis, arrays: &[AxisArrays<B>]) -> Result<Self> {
        if arrays.iter().any(AxisArrays::is_none) {
            return Ok(Self::empty(axis));
        }

        for x in arrays {
            ensure!(
                x.lock().as_ref().is_some_and(|x| x.axis == axis),
                "Axis mismatch"
            );
        }

        let shared_keys: HashSet<String> = arrays
            .iter()
            .map(|x| {
                x.lock()
                    .as_ref()
                    .map_or_else(HashSet::new, |x| x.keys().cloned().collect())
            })
            .reduce(|a, b| a.intersection(&b).cloned().collect())
            .unwrap_or_default();

        let mut ignore_keys = Vec::new();
        let data = shared_keys
            .into_iter()
            .filter_map(|k| {
                let elems = arrays
                    .iter()
                    .map(|x| x.lock().as_ref()?.get(&k).cloned())
                    .collect::<Option<_>>();
                if let Some(Ok(arr)) = elems.map(StackedArrayElem::new) {
                    Some((k, arr))
                } else {
                    ignore_keys.push(k);
                    None
                }
            })
            .collect::<HashMap<_, _>>();
        if !ignore_keys.is_empty() {
            warn!(
                "Unable to create stacked arrays for these keys: {}",
                ignore_keys.join(",")
            );
        }
        Ok(Self {
            axis,
            data: Arc::new(data),
        })
    }

    #[must_use]
    pub fn contains_key(&self, key: &str) -> bool {
        self.data.contains_key(key)
    }
}
