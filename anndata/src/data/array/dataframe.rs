use std::collections::HashMap;

use crate::backend::{
    AttributeOp, Backend, BackendData, DataContainer, DatasetOp, Draft, GroupOp, ScalarType,
    run_isolated,
};
use crate::data::array::{
    CategoricalArray, DynArray,
    slice::{SelectInfoElem, Shape},
};
use crate::data::data_traits::*;
use crate::data::index::{Index, Interval};
use crate::data::utils::to_usize;

use anyhow::{Context, Result, bail, ensure};
use itertools::Itertools;
use log::warn;
use ndarray::{Array1, Ix1};
use polars::chunked_array::ChunkedArray;
use polars::datatypes::{DataType, PlSmallStr};
use polars::prelude::{Column, DataFrame, IdxSize, Series};

use super::SelectInfoBounds;

impl Element for DataFrame {
    fn data_type(&self) -> crate::backend::DataType {
        crate::backend::DataType::DataFrame
    }

    fn metadata(&self) -> MetaData {
        let mut metadata = HashMap::new();

        let columns: Vec<String> = self
            .get_column_names()
            .into_iter()
            .map(PlSmallStr::to_string)
            .collect();
        metadata.insert("column-order".to_string(), columns.into());

        MetaData::new("dataframe", "0.2.0", Some(metadata))
    }
}

impl Writable for DataFrame {
    fn check<B: Backend>(&self) -> Result<()> {
        self.columns().iter().try_for_each(|x| {
            B::check_column_name(x.name())?;
            check_column(x)
        })
    }

    fn write<B: Backend, G: GroupOp<B>>(
        &self,
        location: &G,
        name: &str,
    ) -> Result<DataContainer<B>> {
        // Python needs an index
        let index = self.height().into();
        write_indexed(self, location, name, &index, &Categories::default())
    }

    /// Keeps the index if it still fits.
    fn stage<B: Backend>(&self, draft: &mut Draft<B>, old: &DataContainer<B>) -> Result<()> {
        let n = self.height();
        let index_name = match old {
            DataContainer::Group(group) => group.get_attr::<String>("_index").ok(),
            _ => None,
        };
        let index_name = match index_name {
            Some(name) if n == 0 || n == index_len(old, &name)? => name,
            _ => {
                let (group, name) = draft.replace(&old.path(), None)?;
                return self.write(group, &name).map(drop);
            }
        };
        let categories = Categories::read(old, self);
        if self.get_column_index(&index_name).is_some() {
            // Now the name of a column
            let index = DataFrameIndex::read(old)?;
            let (group, name) = draft.replace(&old.path(), None)?;
            return write_indexed(self, group, &name, &index, &categories).map(drop);
        }
        let (group, name) = draft.replace(&old.path(), Some(index_name.clone()))?;
        write_columns(self, group, &name, index_name, &categories).map(drop)
    }
}

/// Write the columns, without the index `index_name`.
fn write_columns<B: Backend, G: GroupOp<B>>(
    data: &DataFrame,
    location: &G,
    name: &str,
    index_name: String,
    categories: &Categories,
) -> Result<B::Group> {
    data.check::<B>()?;
    let mut group = location.new_group(name)?;
    let mut metadata = data.metadata();
    metadata.insert("_index", index_name.into());
    metadata.save(&mut group)?;
    for x in data.columns() {
        match categories.encode(x) {
            Some(data) => data.write(&group, x.name())?,
            None => write_column(x, &group, x.name())?,
        };
    }
    Ok(group)
}

/// Categories that the columns of a data frame had before.
///
/// Such columns are read as text. This writes them like they were, with the same order.
#[derive(Default)]
pub(crate) struct Categories {
    /// For each column its categories, and whether they are ordered.
    columns: HashMap<String, (Array1<String>, bool)>,
    /// Python drops the others after a selection of rows.
    only_used: bool,
}

impl Categories {
    /// Those in `old` of the columns with text in `new`. Without columns that cannot be read.
    pub(crate) fn read<B: Backend>(old: &DataContainer<B>, new: &DataFrame) -> Self {
        let read = |name: &str| {
            let container = DataContainer::<B>::open(old.as_group()?, name)?;
            let group = container.as_group()?;
            ensure!(container.encoding_type()? == crate::backend::DataType::Categorical);
            let (categories, _) = DataContainer::<B>::open_values(group, "categories")?;
            ensure!(categories.dtype()? == ScalarType::String);
            let ordered = group.get_attr("ordered").unwrap_or(false);
            anyhow::Ok((categories.read_array()?, ordered))
        };
        let columns = new.columns().iter().filter(|x| text_values(x).is_some());
        let names = columns.map(|x| x.name().to_string());
        Self {
            columns: names
                .filter_map(|x| {
                    let column = read(&x).ok()?;
                    Some((x, column))
                })
                .collect(),
            only_used: false,
        }
    }

    pub(crate) fn only_used(self) -> Self {
        Self {
            only_used: true,
            ..self
        }
    }

    pub(crate) fn encode_all(&self, data: &DataFrame) -> Vec<(String, CategoricalArray)> {
        let columns = data.columns().iter();
        columns
            .filter_map(|x| Some((x.name().to_string(), self.encode(x)?)))
            .collect()
    }

    /// `None` if the column has other values.
    fn encode(&self, column: &Column) -> Option<CategoricalArray> {
        let (categories, ordered) = self.columns.get(column.name().as_str())?;
        let numbers = categories.iter().map(String::as_str).zip(0..);
        let numbers: HashMap<&str, u32> = numbers.collect();
        let mut codes = Vec::with_capacity(column.len());
        for value in text_values(column)? {
            codes.push(match value {
                Some(x) => Some(*numbers.get(x)?),
                None => None,
            });
        }
        let mut categories = categories.clone();
        if self.only_used {
            let mut new_codes = vec![None; categories.len()];
            for x in codes.iter().flatten() {
                new_codes[*x as usize] = Some(0);
            }
            let used: Vec<_> = new_codes.iter().positions(Option::is_some).collect();
            for (new, old) in (0..).zip(&used) {
                new_codes[*old] = Some(new);
            }
            for x in codes.iter_mut().flatten() {
                *x = new_codes[*x as usize]?;
            }
            categories = used.iter().map(|x| categories[*x].clone()).collect();
        }
        Some(CategoricalArray {
            codes: Array1::from(codes).into_dyn(),
            categories,
            ordered: *ordered,
        })
    }
}

fn text_values(column: &Column) -> Option<Box<dyn Iterator<Item = Option<&str>> + '_>> {
    match column.dtype() {
        DataType::String => Some(Box::new(column.str().ok()?.iter())),
        DataType::Categorical(_, _) => Some(Box::new(column.cat32().ok()?.iter_str())),
        _ => None,
    }
}

/// A data frame with what polars has no place for.
pub struct Table {
    pub data: DataFrame,
    pub index: DynArray,
    index_name: String,
    categories: Categories,
}

impl Table {
    pub(crate) fn read<B: Backend>(from: &DataContainer<B>) -> Result<Self> {
        let data = DataFrame::read(from)?;
        let index_name: String = from.get_attr("_index")?;
        let index = match DataContainer::<B>::open(from.as_group()?, &index_name)? {
            x @ DataContainer::Dataset(_) => DynArray::read(&x)?,
            _ => Array1::from(DataFrameIndex::read(from)?.into_vec()).into(),
        };
        Ok(Self {
            categories: Categories::read(from, &data),
            data,
            index,
            index_name,
        })
    }

    pub(crate) fn write<B: Backend, G: GroupOp<B>>(
        &self,
        to: &G,
        name: &str,
    ) -> Result<DataContainer<B>> {
        let index_name = self.index_name.clone();
        let group = write_columns(&self.data, to, name, index_name, &self.categories)?;
        if self.data.get_column_index(&self.index_name).is_none() {
            self.index.write(&group, &self.index_name)?;
        }
        Ok(DataContainer::Group(group))
    }

    /// Codes for the columns that are categories in the file, but were read as text.
    pub fn encode_categories(&self) -> Vec<(String, CategoricalArray)> {
        self.categories.encode_all(&self.data)
    }
}

pub(crate) fn write_indexed<B: Backend, G: GroupOp<B>>(
    data: &DataFrame,
    location: &G,
    name: &str,
    index: &DataFrameIndex,
    categories: &Categories,
) -> Result<DataContainer<B>> {
    let columns = data.get_column_names();
    let index_name = index.name_beside(|x| columns.iter().any(|name| name.as_str() == x));
    let group = write_columns(data, location, name, index_name.clone(), categories)?;
    index.write(&group, &index_name)?;
    Ok(DataContainer::Group(group))
}

impl Readable for DataFrame {
    fn read<B: Backend>(container: &DataContainer<B>) -> Result<Self> {
        use rayon::prelude::*;
        let shape = DataFrame::get_shape(container)?;
        let columns: Vec<String> = container.get_attr("column-order")?;
        let group = container.as_group()?;
        let columns = run_isolated(|| {
            columns
                .into_par_iter()
                .map(|name| {
                    let name_str = name.as_str();
                    let series_container = DataContainer::<B>::open(group, name_str)?;
                    let mut series = read_series::<B>(&series_container)
                        .with_context(|| format!("Failed to read series: {name_str}"))?;
                    series.rename(name_str.into());
                    Ok(series.into())
                })
                .collect::<Result<Vec<_>>>()
        })?;
        Ok(DataFrame::new(shape[0], columns)?)
    }
}

impl HasShape for DataFrame {
    fn shape(&self) -> Shape {
        self.shape().into()
    }
}

impl Selectable for DataFrame {
    /// Panics if `info` selects a column more than once, which [`try_select`](Selectable::try_select) rejects.
    fn select(&self, info: &SelectInfoBounds) -> Self {
        use rayon::prelude::*;
        let (rows, cols) = (&info.as_ref()[0], &info.as_ref()[1]);
        let columns = self.get_column_names();
        let ridx = rows.iter().map(|x| x as IdxSize).collect();
        let ridx = ChunkedArray::from_vec("idx".into(), ridx);
        self.select(cols.iter().map(|i| columns[i].as_str()))
            .and_then(|df| {
                // `DataFrame::take` uses the thread pool of polars, which can deadlock.
                let taken = run_isolated(|| {
                    df.columns()
                        .par_iter()
                        .map(|x| x.take(&ridx))
                        .collect::<Result<_, _>>()
                })?;
                DataFrame::new(ridx.len(), taken)
            })
            .expect("selection was checked against the shape and for duplicate columns")
    }

    fn try_select<S>(&self, info: &[S]) -> Result<Self>
    where
        S: AsRef<SelectInfoElem>,
    {
        let bounds = SelectInfoBounds::new(&info, &HasShape::shape(self))?;
        ensure!(
            bounds.as_ref()[1].iter().all_unique(),
            "cannot select a dataframe column more than once"
        );
        Ok(Selectable::select(self, &bounds))
    }
}

impl Stackable for DataFrame {
    fn vstack<I: Iterator<Item = Self>>(iter: I) -> Result<Self> {
        let mut iter = iter;
        let Some(mut a) = iter.next() else {
            return Ok(Self::empty());
        };
        for b in iter {
            a.vstack_mut(&b)?;
        }
        Ok(a)
    }
}

impl ReadableArray for DataFrame {
    fn get_shape<B: Backend>(container: &DataContainer<B>) -> Result<Shape> {
        let group = container.as_group()?;
        let index: String = group.get_attr("_index")?;
        let nrows = index_len(container, &index)?;
        let columns: Vec<String> = container.get_attr("column-order")?;
        Ok((nrows, columns.len()).into())
    }

    fn read_select<B, S>(container: &DataContainer<B>, info: &[S]) -> Result<Self>
    where
        B: Backend,
        S: AsRef<SelectInfoElem>,
    {
        let columns: Vec<String> = container.get_attr("column-order")?;
        let shape = Self::get_shape(container)?;
        let bounds = SelectInfoBounds::new(&info, &shape)?;
        let indices: Vec<u32> = bounds.as_ref()[0].iter().map(u32::try_from).try_collect()?;
        let columns: Vec<Column> = bounds.as_ref()[1]
            .iter()
            .map(|i| {
                let name = &columns[i];
                let series = DataContainer::<B>::open(container.as_group()?, name)
                    .map_err(anyhow::Error::from)
                    .and_then(|x| read_series::<B>(&x))
                    .with_context(|| format!("Failed to read series: {name}"))?;
                let mut series = series.take_slice(indices.as_slice())?;
                series.rename(name.into());
                anyhow::Ok(series.into())
            })
            .try_collect()?;
        Ok(DataFrame::new_infer_height(columns)?)
    }
}

impl WritableArray for DataFrame {}

#[derive(Debug, Clone)]
pub struct DataFrameIndex {
    pub index_name: String,
    index: Index,
}

impl std::cmp::PartialEq for DataFrameIndex {
    fn eq(&self, other: &Self) -> bool {
        self.index == other.index
    }
}

impl DataFrameIndex {
    #[must_use]
    pub fn empty() -> Self {
        Self {
            index_name: "index".to_string(),
            index: Index::empty(),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.index.len()
    }

    #[must_use]
    pub fn get_index(&self, k: &str) -> Option<usize> {
        self.index.get_index(k)
    }

    #[must_use]
    pub fn into_vec(self) -> Vec<String> {
        self.index.into_vec()
    }

    /// Select entries of the index.
    ///
    /// # Errors
    ///
    /// Returns an error if the selection is out of bounds, or has a zero step.
    pub fn select(&self, select: &SelectInfoElem) -> Result<Self> {
        Ok(Self {
            index_name: self.index_name.clone(),
            index: self.index.select(select)?,
        })
    }

    pub(crate) fn read<B: Backend>(container: &DataContainer<B>) -> Result<Self> {
        let index_name: String = container.get_attr("_index")?;
        let (dataset, mask) = DataContainer::<B>::open_values(container.as_group()?, &index_name)?;
        match dataset
            .get_attr::<String>("index_type")
            .as_ref()
            .map_or("list", |x| x.as_str())
        {
            "list" => {
                let names: Array1<String> = dataset.read_array()?;
                let mut names = names.to_vec();
                if let Some(mask) = mask {
                    let mask: Array1<bool> = mask.read_array()?;
                    ensure!(mask.len() == names.len(), "invalid mask of '{index_name}'");
                    if mask.iter().any(|x| *x) {
                        warn!("Some names in '{index_name}' are missing, they are read as 'nan'");
                    }
                    for (name, _) in names.iter_mut().zip(&mask).filter(|x| *x.1) {
                        "nan".clone_into(name);
                    }
                }
                let mut index: DataFrameIndex = names.into();
                index.index_name = index_name;
                Ok(index)
            }
            "intervals" => {
                let keys: Vec<String> = dataset.get_attr("names")?;
                let values: Vec<Vec<u64>> = dataset.get_attr("intervals")?;
                Ok(keys
                    .into_iter()
                    .zip(values.into_iter().map(|row| Interval {
                        start: to_usize(row[0]),
                        end: to_usize(row[1]),
                        size: to_usize(row[2]),
                        step: to_usize(row[3]),
                    }))
                    .collect())
            }
            "range" => {
                let start: u64 = dataset.get_attr("start")?;
                let end: u64 = dataset.get_attr("end")?;
                Ok((to_usize(start)..to_usize(end)).into())
            }
            x => bail!("Unknown index type: {x}"),
        }
    }

    /// The name to store it with, next to columns.
    fn name_beside(&self, is_column: impl Fn(&str) -> bool) -> String {
        let mut name = self.index_name.clone();
        if is_column(&name) {
            "_index".clone_into(&mut name);
        }
        while is_column(&name) {
            name.push('_');
        }
        name
    }

    /// Write it to `draft`, for the data frame `container`. After the commit, call
    /// [`activate_index`] with the returned name.
    pub(crate) fn stage<B: Backend>(
        &self,
        draft: &mut Draft<B>,
        container: &DataContainer<B>,
    ) -> Result<String> {
        let columns: Vec<String> = container.get_attr("column-order").unwrap_or_default();
        let name = self.name_beside(|x| columns.iter().any(|name| name == x));
        let (group, draft_name) = draft.replace(&container.path().join(&name), None)?;
        self.write(group, &draft_name)?;
        Ok(name)
    }

    fn write<B: Backend, G: GroupOp<B>>(&self, group: &G, name: &str) -> Result<()> {
        let arr: Array1<String> = self.clone().into_iter().collect();
        let mut data = arr.write(group, name)?;
        match &self.index {
            Index::List(_) => {
                data.new_attr("index_type", "list")?;
            }
            Index::Intervals(intervals) => {
                let keys: Vec<String> = intervals.keys().cloned().collect();
                let values: Vec<Vec<u64>> = intervals
                    .values()
                    .map(|x| vec![x.start as u64, x.end as u64, x.size as u64, x.step as u64])
                    .collect();
                if data.new_attr("names", keys).is_err()
                    || data.new_attr("intervals", values).is_err()
                {
                    // fallback to "list"
                    data.new_attr("index_type", "list")?;
                    warn!("Failed to save interval index as attributes, fallback to list index");
                } else {
                    data.new_attr("index_type", "intervals")?;
                }
            }
            Index::Range(range) => {
                data.new_json_attrs(&[
                    ("index_type", "range".into()),
                    ("start", range.start.into()),
                    ("end", range.end.into()),
                ])?;
            }
        }
        Ok(())
    }
}

impl IntoIterator for DataFrameIndex {
    type Item = String;
    type IntoIter = Box<dyn Iterator<Item = String>>;

    fn into_iter(self) -> Self::IntoIter {
        self.index.into_iter()
    }
}

impl<D> From<D> for DataFrameIndex
where
    Index: From<D>,
{
    fn from(data: D) -> Self {
        Self {
            index_name: "index".to_owned(),
            index: data.into(),
        }
    }
}

impl<D> FromIterator<D> for DataFrameIndex
where
    Index: FromIterator<D>,
{
    fn from_iter<T>(iter: T) -> Self
    where
        T: IntoIterator<Item = D>,
    {
        Self {
            index_name: "index".to_owned(),
            index: iter.into_iter().collect(),
        }
    }
}

//-----------------------------------------------------------------------------
// Helper functions
//-----------------------------------------------------------------------------

/// Use the new index `name`, and delete the old one.
pub(crate) fn activate_index<B: Backend>(
    container: &mut DataContainer<B>,
    name: &str,
) -> Result<()> {
    let old = container.get_attr::<String>("_index").ok();
    if old.as_deref() == Some(name) {
        return Ok(());
    }
    container.new_attr("_index", name)?;
    let columns: Vec<String> = container.get_attr("column-order").unwrap_or_default();
    let group = container.as_group()?;
    match old {
        Some(old) if !columns.contains(&old) && group.exists(&old)? => group.delete(&old),
        _ => Ok(()),
    }
}

fn index_len<B: Backend>(container: &DataContainer<B>, name: &str) -> Result<usize> {
    let (index, _) = DataContainer::<B>::open_values(container.as_group()?, name)?;
    let shape = index.shape();
    ensure!(
        shape.ndim() == 1,
        "'{name}' is not a list of names: {shape}"
    );
    Ok(shape[0])
}

/// Whether [`write_column`] supports the type.
fn check_column(series: &Column) -> Result<()> {
    match series.dtype() {
        DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64
        | DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::Float32
        | DataType::Float64
        | DataType::Boolean
        | DataType::String => Ok(()),
        DataType::Categorical(_, _) => Ok(series.cat32().map(|_| ())?),
        other => bail!(
            "column '{}' has an unsupported data type: {other:?}",
            series.name()
        ),
    }
}

pub(crate) fn write_column<B: Backend, G: GroupOp<B>>(
    series: &Column,
    location: &G,
    name: &str,
) -> Result<DataContainer<B>> {
    match series.dtype() {
        DataType::UInt8 => write_series_helper(series.u8()?.iter(), location, name),
        DataType::UInt16 => write_series_helper(series.u16()?.iter(), location, name),
        DataType::UInt32 => write_series_helper(series.u32()?.iter(), location, name),
        DataType::UInt64 => write_series_helper(series.u64()?.iter(), location, name),
        DataType::Int8 => write_series_helper(series.i8()?.iter(), location, name),
        DataType::Int16 => write_series_helper(series.i16()?.iter(), location, name),
        DataType::Int32 => write_series_helper(series.i32()?.iter(), location, name),
        DataType::Int64 => write_series_helper(series.i64()?.iter(), location, name),
        DataType::Float32 => series
            .f32()?
            .iter()
            .map(|x| x.unwrap_or(f32::NAN))
            .collect::<Array1<f32>>()
            .write(location, name),
        DataType::Float64 => series
            .f64()?
            .iter()
            .map(|x| x.unwrap_or(f64::NAN))
            .collect::<Array1<f64>>()
            .write(location, name),
        DataType::Boolean => write_series_helper(series.bool()?.iter(), location, name),
        DataType::String => {
            let series = series.str()?;
            if let Some(str_vec) = series
                .iter()
                .map(|x| x.map(ToString::to_string))
                .collect::<Option<Vec<_>>>()
            {
                Array1::from(str_vec).write(location, name)
            } else {
                series
                    .iter()
                    .collect::<CategoricalArray>()
                    .write(location, name)
            }
        }
        DataType::Categorical(_, _) => series
            .cat32()?
            .iter_str()
            .collect::<CategoricalArray>()
            .write(location, name),
        other => bail!("Unsupported series data type: {other:?}"),
    }
}

fn read_series<B: Backend>(container: &DataContainer<B>) -> Result<Series> {
    let ty = container.encoding_type()?;
    match ty {
        crate::backend::DataType::Categorical => {
            let (categories, _) =
                DataContainer::<B>::open_values(container.as_group()?, "categories")?;
            let s = match categories.dtype()? {
                ScalarType::String => CategoricalArray::read(container)?.try_into()?,
                _ => read_cat_as_series(container)?,
            };
            Ok(s)
        }
        crate::backend::DataType::Array(_) => Ok(DynArray::read(container)?.into()),
        crate::backend::DataType::NullableArray => read_nullable(container),
        _ => bail!("Unsupported data type: {ty:?}"),
    }
}

/// Used to read non-string categorical data into regular arrays. After all, such
/// data should not be stored as categorical data.
fn read_cat_as_series<B: Backend>(container: &DataContainer<B>) -> Result<Series> {
    let group = container.as_group()?;
    let codes: Array1<i32> = group.open_dataset("codes")?.read_array_cast()?;
    let codes = codes.mapv(|x| usize::try_from(x).ok());
    let (categories, _) = DataContainer::<B>::open_values(group, "categories")?;
    let categories = categories.read_dyn_array()?;

    macro_rules! fun {
        ($variant:ident, $value:expr) => {
            codes
                .iter()
                .map(|x| x.and_then(|i| ndarray::ArrayRef::get(&$value, i).cloned()))
                .collect()
        };
    }

    let arr = crate::macros::dyn_map!(categories, DynArray, fun);
    Ok(arr)
}

fn write_series_helper<B, G, I, T>(data: I, location: &G, name: &str) -> Result<DataContainer<B>>
where
    B: Backend,
    G: GroupOp<B>,
    I: IntoIterator<Item = Option<T>>,
    T: BackendData + Default,
{
    let mut has_null = false;
    let (values, mask): (Vec<_>, Vec<_>) = data
        .into_iter()
        .map(|x| {
            if let Some(x) = x {
                (x, false)
            } else {
                has_null = true;
                (T::default(), true)
            }
        })
        .unzip();

    if has_null {
        let mut group = location.new_group(name)?;
        let encoding = match T::DTYPE {
            ScalarType::I8
            | ScalarType::I16
            | ScalarType::I32
            | ScalarType::I64
            | ScalarType::U8
            | ScalarType::U16
            | ScalarType::U32
            | ScalarType::U64 => "nullable-integer",
            ScalarType::Bool => "nullable-boolean",
            ScalarType::String => "nullable-string",
            ScalarType::F32 | ScalarType::F64 => bail!("float types are not supported"),
        };
        MetaData::new(encoding, "0.1.0", None).save(&mut group)?;
        Array1::from(values).write(&group, "values")?;
        Array1::from(mask).write(&group, "mask")?;
        Ok(DataContainer::Group(group))
    } else {
        Array1::from(values).write(location, name)
    }
}

fn read_nullable<B>(container: &DataContainer<B>) -> Result<Series>
where
    B: Backend,
{
    let mask: Array1<bool> = container.as_group()?.open_dataset("mask")?.read_array()?;
    let dataset = container.as_group()?.open_dataset("values")?;

    macro_rules! fun {
        ($variant:ident) => {
            mask.iter()
                .zip(dataset.read_array::<$variant, Ix1>()?.into_iter())
                .map(|(m, v)| if *m { None } else { Some(v) })
                .collect()
        };
    }

    Ok(crate::macros::dyn_match!(dataset.dtype()?, ScalarType, fun))
}
