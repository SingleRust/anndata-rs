use crate::data::utils::to_usize;
use crate::data::{
    ArrayData, CsrNonCanonical, Data, DataFrameIndex, DynArray, DynCsrNonCanonical,
    DynIndSparseMatrix, DynSparseMatrix, Element, SelectInfoElem,
};
use crate::{AnnDataOp, ArrayElemOp, AxisArraysOp, ElemCollectionOp, HasShape, Selectable};
use anyhow::{Context, Result, bail, ensure};
use indexmap::IndexSet;
use itertools::Itertools;
use log::warn;
use mitsein::slice1::Slice1;
use ndarray::{Array2, Ix2};
use polars::chunked_array::builder::CategoricalChunkedBuilder;
use polars::frame::DataFrame;
use polars::functions::concat_df_diagonal;
use polars::prelude::{Categorical32Type, Column, DataType, IdxCa, IdxSize, NamedFrom};
use polars::series::{IntoSeries, Series};
use sprs::{CsMatI, SpIndex};

#[derive(Debug, Clone, Copy)]
pub enum JoinType {
    Inner,
    Outer,
}

/// Concatenate multiple `AnnData` objects into one.
///
/// This function concatenates multiple `AnnData` objects along the observation axis (`obs`),
/// aligning the variable axis (`var`) according to the specified join type (inner or outer).
/// Values of variables that an object doesn't have are 0, also in dense arrays.
/// It also concatenates associated data structures such as `obsm`, `obsp`, `layers`, and shared `uns` elements.
///
/// # Arguments
/// - `adatas`: A non-empty slice of `AnnData` objects to concatenate.
/// - `join`: The type of join to perform on the variables (`var`).
/// - `label`: The column in `obs` for the keys.
/// - `keys`: A key for each `AnnData` object. With a `label` only, these are numbers from 0.
/// - `out`: The output `AnnData` object to store the concatenated result.
///
/// # Errors
///
/// Returns an error if the inputs are empty or inconsistent, or reading from the inputs or writing to `out` fails.
pub fn concat<A: AnnDataOp, O: AnnDataOp, S: ToString>(
    adatas: &[A],
    join: JoinType,
    label: Option<&str>,
    keys: Option<&[S]>,
    out: &O,
) -> Result<()> {
    concat_with(adatas, join, label, keys, out, |_| Ok(false))
}

/// An array that [`concat_with`] puts together from its parts.
#[derive(Debug, Clone, Copy)]
pub enum Field<'a> {
    X,
    Layer(&'a str),
    Obsm(&'a str),
}

/// Like [`concat`], with a shortcut for objects whose arrays are all in memory.
///
/// `stack` is called for arrays with the same columns in all objects. It puts them below each other
/// in `out` and returns `true`, or returns `false` to have them read and written one by one.
///
/// # Errors
///
/// Returns an error for the same reasons as [`concat`], or if `stack` does.
pub fn concat_with<A: AnnDataOp, O: AnnDataOp, S: ToString>(
    adatas: &[A],
    join: JoinType,
    label: Option<&str>,
    keys: Option<&[S]>,
    out: &O,
    stack: impl Fn(Field<'_>) -> Result<bool>,
) -> Result<()> {
    let adatas = Slice1::try_from_slice(adatas)
        .map_err(|_| anyhow::anyhow!("need at least one AnnData object to concatenate"))?;

    let (names, vars) = Vars::new(adatas, join)?;
    out.set_var_names(names.into())?;

    concat_vars(out, adatas, &vars)?;
    concat_obs(join, label, keys, out, adatas)?;
    concat_x(out, adatas, &vars, &stack)?;
    concat_obsm(out, adatas, &stack)?;
    concat_obsp(out, adatas)?;
    concat_layers(out, adatas, &vars, &stack)?;
    merge_uns(out, adatas)?;

    Ok(())
}

/// Where the objects have the joined names of `var`.
struct Vars {
    n_names: usize,
    /// Of the joined names in each different list of names. `None`: the same names in the same order.
    positions: Vec<Option<Vec<Option<usize>>>>,
    /// Which of these lists each object has.
    lists: Vec<usize>,
}

impl Vars {
    /// Also returns the joined names.
    fn new<A: AnnDataOp>(adatas: &Slice1<A>, join: JoinType) -> Result<(Vec<String>, Self)> {
        let mut different: Vec<IndexSet<String>> = Vec::new();
        let mut lists = Vec::new();
        for adata in adatas {
            let names = var_names(adata)?.into_vec();
            let known = different.iter().position(|x| x.iter().eq(&names));
            lists.push(known.unwrap_or(different.len()));
            if known.is_none() {
                let n = names.len();
                let names: IndexSet<_> = names.into_iter().collect();
                ensure!(names.len() == n, "the names in 'var' must be unique");
                different.push(names);
            }
        }
        if different.len() == 1 {
            let names: Vec<_> = different.into_iter().flatten().collect();
            let vars = Self {
                n_names: names.len(),
                positions: vec![None],
                lists,
            };
            return Ok((names, vars));
        }
        let names = different.iter().cloned().reduce(|a, b| match join {
            JoinType::Inner => a.intersection(&b).cloned().collect(),
            JoinType::Outer => a.union(&b).cloned().collect(),
        });
        let names = names.unwrap_or_default();
        let positions = different.iter().map(|x| {
            let is_same = x.iter().eq(&names);
            (!is_same).then(|| names.iter().map(|name| x.get_index_of(name)).collect())
        });
        let vars = Self {
            n_names: names.len(),
            positions: positions.collect(),
            lists,
        };
        Ok((names.into_iter().collect(), vars))
    }

    /// For each object, where it has the names. `None`: the same names in the same order.
    fn positions(&self) -> impl Iterator<Item = Option<&[Option<usize>]>> {
        self.lists.iter().map(|i| self.positions[*i].as_deref())
    }

    fn are_same(&self) -> bool {
        self.positions.iter().all(Option::is_none)
    }
}

/// Without names, rows and columns are numbered, like in Python.
fn numbers_if_empty(names: DataFrameIndex, n: usize) -> DataFrameIndex {
    if names.is_empty() { n.into() } else { names }
}

fn var_names<A: AnnDataOp>(adata: &A) -> Result<DataFrameIndex> {
    Ok(numbers_if_empty(adata.var_names()?, adata.n_vars()?))
}

fn concat_vars<A: AnnDataOp, O: AnnDataOp>(
    out: &O,
    adatas: &mitsein::NonEmpty<[A]>,
    vars: &Vars,
) -> Result<()> {
    let mut tables = adatas
        .iter()
        .zip(vars.positions())
        .map(|(adata, positions)| {
            let var = adata.read_var()?;
            let columns = var.columns().iter();
            let columns = columns.map(|x| align_column(x, positions)).try_collect()?;
            anyhow::Ok(DataFrame::new(vars.n_names, columns)?)
        });
    let first = tables.next().context("no objects")??;
    let var = tables.try_fold(first, |mut a, b| {
        merge_df(&mut a, &b?)?;
        anyhow::Ok(a)
    })?;
    out.set_var(var)
}

fn concat_obs<A: AnnDataOp, O: AnnDataOp, S: ToString>(
    join: JoinType,
    label: Option<&str>,
    keys: Option<&[S]>,
    out: &O,
    adatas: &mitsein::NonEmpty<[A]>,
) -> Result<()> {
    let obs_names = adatas
        .iter()
        .map(|x| anyhow::Ok(numbers_if_empty(x.obs_names()?, x.n_obs()?)))
        .flatten_ok()
        .try_collect()?;
    out.set_obs_names(obs_names)?;
    let mut dfs: Vec<DataFrame> = adatas
        .iter()
        .map(|x| {
            let obs = x.read_obs()?;
            if obs.width() == 0 {
                return Ok(DataFrame::new(x.n_obs()?, vec![])?);
            }
            anyhow::Ok(obs)
        })
        .try_collect()?;
    let keys = match keys {
        Some(keys) => Some(keys.iter().map(ToString::to_string).collect_vec()),
        None => label.map(|_| (0..dfs.len()).map(|i| i.to_string()).collect()),
    };
    if let Some(keys) = keys {
        ensure!(
            keys.len() == dfs.len(),
            "expecting a key for each of the {} objects, but got {}",
            dfs.len(),
            keys.len()
        );
        for (df, key) in dfs.iter_mut().zip(keys) {
            let s = Series::new(label.unwrap_or("label").into(), vec![key; df.height()]);
            df.insert_column(0, s.into())?;
        }
    }
    let names = dfs.iter().map(|x| {
        let names = x.get_column_names_owned();
        names.into_iter().collect::<IndexSet<_>>()
    });
    let names = match join {
        JoinType::Inner => names.reduce(|a, b| a.intersection(&b).cloned().collect()),
        JoinType::Outer => names.reduce(|a, b| a.union(&b).cloned().collect()),
    }
    .unwrap_or_default();
    if names.is_empty() {
        return Ok(());
    }
    for name in &names {
        cast_to_same(&mut dfs, name).with_context(|| format!("cannot join obs['{name}']"))?;
    }
    if let JoinType::Inner = join {
        for df in &mut dfs {
            *df = df.select(names.iter().cloned())?;
        }
    }
    // Not lazy, which uses the thread pool of polars and hangs in forked processes.
    out.set_obs(concat_df_diagonal(&dfs)?)
}

/// The type that holds the values of both. Like in numpy, `f64` for `u64` with signed integers.
fn common_type(a: &DataType, b: &DataType) -> Result<DataType> {
    use DataType::{Boolean, Categorical, Float32, Float64, Int16, Int32, Int64, Null, String};
    let bits = |x: &DataType| match x {
        DataType::Int8 | DataType::UInt8 => 8,
        Int16 | DataType::UInt16 => 16,
        Int32 | DataType::UInt32 | Float32 => 32,
        _ => 64,
    };
    Ok(match (a, b) {
        (a, b) if a == b => a.clone(),
        (Null, x) | (x, Null) => x.clone(),
        (String | Categorical(_, _), String | Categorical(_, _)) => String,
        (Boolean, x) | (x, Boolean) if x.is_primitive_numeric() => x.clone(),
        (a, b) if !a.is_primitive_numeric() || !b.is_primitive_numeric() => {
            bail!("the types {a} and {b} do not fit together")
        }
        (Float32, x) | (x, Float32) if x.is_integer() && bits(x) < 32 => Float32,
        (a, b) if a.is_float() || b.is_float() => Float64,
        (a, b) if a.is_signed_integer() == b.is_signed_integer() => {
            if bits(a) > bits(b) { a } else { b }.clone()
        }
        (a, b) => {
            let (signed, unsigned) = if a.is_signed_integer() {
                (a, b)
            } else {
                (b, a)
            };
            match bits(signed).max(2 * bits(unsigned)) {
                16 => Int16,
                32 => Int32,
                64 => Int64,
                _ => Float64,
            }
        }
    })
}

/// Give the column `name` the same type in all frames that have it.
fn cast_to_same(dfs: &mut [DataFrame], name: &str) -> Result<()> {
    let columns = dfs.iter().filter_map(|x| x.column(name).ok());
    let mut dtypes = columns.map(|x| x.dtype().clone());
    let first = dtypes.next().context("no such column")?;
    let dtype = dtypes.try_fold(first, |a, b| common_type(&a, &b))?;
    for df in dfs {
        if let Some(i) = df.get_column_index(name)
            && df.columns()[i].dtype() != &dtype
        {
            let column = df.columns()[i].cast(&dtype)?;
            df.replace_column(i, column)?;
        }
    }
    Ok(())
}

fn concat_x<A: AnnDataOp, O: AnnDataOp>(
    out: &O,
    adatas: &mitsein::NonEmpty<[A]>,
    vars: &Vars,
    stack: impl Fn(Field<'_>) -> Result<bool>,
) -> Result<()> {
    if adatas
        .iter()
        .map(AnnDataOp::x)
        .process_results(|mut xs| xs.any(|x| x.is_none()))?
    {
        warn!("Some AnnData objects have no X matrix. The concatenated X matrix will be None.");
    } else if !(vars.are_same() && stack(Field::X)?) {
        // the writer gets an iterator that stops at the first error, which is then returned
        let xs = align_vars(adatas, vars, |adata| adata.x()?.read());
        itertools::process_results(xs, |iter| out.set_x_from_iter(iter))??;
    }
    Ok(())
}

fn concat_obsm<A: AnnDataOp, O: AnnDataOp>(
    out: &O,
    adatas: &mitsein::NonEmpty<[A]>,
    stack: impl Fn(Field<'_>) -> Result<bool>,
) -> Result<()> {
    let obsm: Vec<_> = adatas.iter().map(|x| x.obsm()).try_collect()?;
    let common_keys = common_keys(adatas, |x| x.obsm()?.keys())?;
    for key in common_keys {
        let arrs = concat_axis_arrays(&obsm, &key)?;
        if !stack(Field::Obsm(&key))? {
            itertools::process_results(arrs, |arrs| out.obsm()?.add_iter(&key, arrs))??;
        }
    }
    Ok(())
}

/// Concatenate obsp block-diagonally: pairs from different objects stay empty
fn concat_obsp<A: AnnDataOp, O: AnnDataOp>(out: &O, adatas: &mitsein::NonEmpty<[A]>) -> Result<()> {
    let common_keys = common_keys(adatas, |x| x.obsp()?.keys())?;
    let n_obs_total: usize = adatas.iter().map(AnnDataOp::n_obs).sum::<Result<_>>()?;
    for key in common_keys {
        let mut offset = 0;
        let blocks = adatas.iter().map(|adata| {
            let n_obs = adata.n_obs()?;
            let cols: Vec<_> = (0..n_obs_total)
                .map(|i| (offset..offset + n_obs).contains(&i).then(|| i - offset))
                .collect();
            offset += n_obs;
            let arr: ArrayData = adata
                .obsp()?
                .get_item(&key)?
                .with_context(|| format!("obsp[{key:?}] disappeared during concatenation"))?;
            ensure!(
                arr.shape().as_ref() == [n_obs, n_obs],
                "obsp[{key:?}] has shape {}, expected ({n_obs}, {n_obs})",
                arr.shape()
            );
            align_columns(arr, Some(&cols))
        });
        itertools::process_results(blocks, |blocks| out.obsp()?.add_iter(&key, blocks))??;
    }
    Ok(())
}

/// Concat layers, aligned to the joined vars like X
fn concat_layers<A: AnnDataOp, O: AnnDataOp>(
    out: &O,
    adatas: &mitsein::NonEmpty<[A]>,
    vars: &Vars,
    stack: impl Fn(Field<'_>) -> Result<bool>,
) -> Result<()> {
    let common_keys = common_keys(adatas, |x| x.layers()?.keys())?;
    for key in common_keys {
        if !(vars.are_same() && stack(Field::Layer(&key))?) {
            let arrs = align_vars(adatas, vars, |adata| adata.layers()?.get_item(&key));
            itertools::process_results(arrs, |arrs| out.layers()?.add_iter(&key, arrs))??;
        }
    }
    Ok(())
}

/// Add shared uns elements.
fn merge_uns<A: AnnDataOp, O: AnnDataOp>(out: &O, adatas: &mitsein::NonEmpty<[A]>) -> Result<()> {
    let (first, rest) = adatas.split_first();
    let first = first.uns()?;
    let rest: Vec<_> = rest.iter().map(|x| x.uns()).try_collect()?;
    let common_keys = common_keys(adatas, |x| x.uns()?.keys())?;
    for key in common_keys {
        let Some(value) = first.get_item::<Data>(&key)? else {
            continue;
        };
        // stops reading at the first error or mismatch
        let all_equal = itertools::process_results(
            rest.iter().map(|x| x.get_item::<Data>(&key)),
            |mut items| items.all(|v| v.as_ref() == Some(&value)),
        )?;
        if all_equal {
            out.uns()?.add(&key, value)?;
        }
    }
    Ok(())
}

/// Keys present in the collection `keys` returns for each of `adatas`.
fn common_keys<A: AnnDataOp>(
    adatas: &Slice1<A>,
    keys: impl Fn(&A) -> Result<Vec<String>>,
) -> Result<IndexSet<String>> {
    adatas
        .iter1()
        .map(|x| anyhow::Ok(keys(x)?.into_iter().collect::<IndexSet<_>>()))
        .reduce(|a, b| Ok(a?.intersection(&b?).cloned().collect()))
}

fn merge_df(this: &mut DataFrame, other: &DataFrame) -> Result<()> {
    if other.height() == 0 {
        return Ok(());
    }
    ensure!(
        this.height() == other.height(),
        "DataFrames must have the same number of rows"
    );
    for other_s in other.columns() {
        let name = other_s.name();
        if let Some(i) = this.get_column_index(name) {
            let this_s = this.column(name)?;
            if this_s.dtype() == other_s.dtype() && this_s.equals_missing(other_s) {
                continue;
            }
            let new_column = this_s
                .as_materialized_series()
                .iter()
                .zip(other_s.as_materialized_series().iter())
                .map(|(this_v, other_v)| {
                    if other_v.is_null() {
                        this_v.clone()
                    } else {
                        other_v.clone()
                    }
                })
                .collect::<Vec<_>>();
            let dtype = match (this_s.dtype(), other_s.dtype()) {
                (DataType::Categorical(_, _), _) => this_s.dtype().clone(),
                (_, DataType::Categorical(_, _)) => other_s.dtype().clone(),
                (a, b) => {
                    common_type(a, b).with_context(|| format!("cannot join var['{name}']"))?
                }
            };
            let new_column = match &dtype {
                DataType::Categorical(_, _) => {
                    let mut builder: CategoricalChunkedBuilder<Categorical32Type> =
                        CategoricalChunkedBuilder::new(name.clone(), dtype.clone());
                    for x in &new_column {
                        if let Some(x) = x.get_str() {
                            builder.append_str(x)?;
                        } else {
                            builder.append_null();
                        }
                    }
                    builder.finish().into_series()
                }
                _ => Series::from_any_values_and_dtype(name.clone(), &new_column, &dtype, false)?,
            };
            this.replace_column(i, new_column.into())?;
        } else {
            this.insert_column(this.width(), other_s.clone())?;
        }
    }
    Ok(())
}

/// The values at `positions`, or missing ones. `None`: all of them.
fn align_column(column: &Column, positions: Option<&[Option<usize>]>) -> Result<Column> {
    let Some(positions) = positions else {
        return Ok(column.clone());
    };
    let positions = positions
        .iter()
        .map(|x| x.map(IdxSize::try_from).transpose());
    let positions: IdxCa = positions.process_results(|x| x.collect())?;
    Ok(column.take(&positions)?)
}

/// The columns at `positions`, or zeros. `None`: all of them.
fn align_columns(arr: ArrayData, positions: Option<&[Option<usize>]>) -> Result<ArrayData> {
    let arr = match positions {
        Some(positions) => {
            let found = positions.iter().enumerate();
            let found = found.filter_map(|(i, x)| Some((i, (*x)?)));
            let (to, from): (Vec<usize>, Vec<usize>) = found.unzip();
            let is_all = from.iter().copied().eq(0..arr.shape()[1]);
            let arr = if is_all {
                arr
            } else {
                arr.select_axis(1, SelectInfoElem::from(from))?
            };
            if to.len() == positions.len() {
                arr
            } else {
                spread_columns(arr, &to, positions.len())?
            }
        }
        None => arr,
    };
    macro_rules! sort {
        ($variant:ident, $value:expr) => {{
            let (n_rows, n_cols) = ($value.nrows(), $value.ncols());
            let (indptr, mut indices, mut data) = $value.disassemble();
            sort_rows(&indptr, &mut indices, &mut data);
            CsrNonCanonical::from_csr_data(n_rows, n_cols, indptr, indices, data)?.into()
        }};
    }
    Ok(match arr {
        ArrayData::CsrNonCanonical(x) => crate::macros::dyn_map!(x, DynCsrNonCanonical, sort),
        x => x,
    })
}

/// Sort each row by column. Values for the same place stay in their order.
fn sort_rows<N: Clone, T: SpIndex>(indptr: &[u64], indices: &mut [T], data: &mut [N]) {
    let mut row = Vec::new();
    for range in indptr.windows(2) {
        let range = to_usize(range[0])..to_usize(range[1]);
        let (indices, data) = (&mut indices[range.clone()], &mut data[range]);
        if indices.is_sorted_by_key(|x| x.index()) {
            continue;
        }
        row.extend(indices.iter().copied().zip(data.iter().cloned()));
        row.sort_by_key(|(col, _)| col.index());
        for ((i, x), new) in indices.iter_mut().zip(data).zip(row.drain(..)) {
            (*i, *x) = new;
        }
    }
}

/// Move column `i` to `to[i]`, which ascends, of `n_cols` columns.
fn spread_columns(arr: ArrayData, to: &[usize], n_cols: usize) -> Result<ArrayData> {
    macro_rules! fun_array {
        ($variant:ident, $value:expr) => {{
            let source = $value.into_dimensionality::<Ix2>()?;
            let mut out = Array2::default((source.nrows(), n_cols));
            for (mut out, source) in out.rows_mut().into_iter().zip(source.rows()) {
                for (x, i) in source.into_iter().zip(to) {
                    out[*i] = x.clone();
                }
            }
            out.into()
        }};
    }
    macro_rules! fun_csr {
        ($variant:ident, $value:expr) => {{
            let shape = ($value.rows(), n_cols);
            let (indptr, mut indices, data) = $value.into_raw_storage();
            spread_indices(&mut indices, to)?;
            DynSparseMatrix::$variant(CsMatI::new(shape, indptr, indices, data))
        }};
    }
    macro_rules! fun_ind {
        ($variant:ident, $value:expr) => {
            DynIndSparseMatrix::$variant(crate::macros::dyn_map!($value, DynSparseMatrix, fun_csr))
                .into()
        };
    }
    macro_rules! fun_unsorted {
        ($variant:ident, $value:expr) => {{
            let n_rows = $value.nrows();
            let (indptr, mut indices, data) = $value.disassemble();
            spread_indices(&mut indices, to)?;
            CsrNonCanonical::from_csr_data(n_rows, n_cols, indptr, indices, data)?.into()
        }};
    }
    Ok(match arr {
        ArrayData::Array(x) => crate::macros::dyn_map!(x, DynArray, fun_array),
        ArrayData::CsrMatrix(x) => crate::macros::dyn_index_map!(x, DynIndSparseMatrix, fun_ind),
        ArrayData::CsrNonCanonical(x) => {
            crate::macros::dyn_map!(x, DynCsrNonCanonical, fun_unsorted)
        }
        x => bail!(
            "concatenating arrays of type {} is not supported",
            x.data_type()
        ),
    })
}

fn spread_indices<T: SpIndex>(indices: &mut [T], to: &[usize]) -> Result<()> {
    let to = to.iter().map(|x| T::try_from_usize(*x));
    let to: Option<Vec<T>> = to.collect();
    let to = to.context("too many columns for the index type")?;
    for x in indices {
        *x = to[x.index()];
    }
    Ok(())
}

/// Reads one array per object with `get` and gives it the columns of `vars`.
fn align_vars<'a, A: AnnDataOp>(
    adatas: &'a [A],
    vars: &'a Vars,
    get: impl Fn(&A) -> Result<Option<ArrayData>> + 'a,
) -> impl Iterator<Item = Result<ArrayData>> + 'a {
    adatas
        .iter()
        .zip(vars.positions())
        .map(move |(adata, positions)| {
            let arr = get(adata)?.context("array disappeared during concatenation")?;
            ensure!(
                arr.shape().ndim() == 2,
                "concatenating X with more than 2 dimensions is not supported"
            );
            ensure!(
                !matches!(arr, ArrayData::CscMatrix(_) | ArrayData::DataFrame(_)),
                "concatenating X of type {} is not supported",
                arr.data_type()
            );
            align_columns(arr, positions)
        })
}

/// Checks that all arrays under `key` agree on every axis but the first,
/// then returns an iterator reading them one by one.
fn concat_axis_arrays<'a, A: AxisArraysOp>(
    axis_arrays: &'a [A],
    key: &'a str,
) -> Result<impl Iterator<Item = Result<ArrayData>> + 'a> {
    let shapes: Vec<_> = axis_arrays
        .iter()
        .map(|arr| {
            arr.get(key)?
                .and_then(|elem| elem.shape())
                .with_context(|| format!("missing array for key: {key}"))
        })
        .try_collect()?;
    ensure!(
        shapes.iter().map(|s| &s.as_ref()[1..]).all_equal(),
        "dimension mismatch for key {key}: {}",
        shapes.iter().join(", ")
    );
    Ok(axis_arrays.iter().map(move |arr| {
        arr.get_item(key)?
            .with_context(|| format!("missing array for key: {key}"))
    }))
}
