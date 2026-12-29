use crate::data::utils::array_major_minor_index_default;
use crate::data::utils::to_usize;
use crate::data::{
    ArrayData, CsrNonCanonical, Data, DataFrameIndex, DynArray, DynCsrNonCanonical,
    DynIndSparseMatrix, DynSparseMatrix, Element,
};
use crate::{AnnDataOp, ArrayElemOp, AxisArraysOp, ElemCollectionOp, HasShape};
use anyhow::{Context, Result, bail, ensure};
use indexmap::IndexSet;
use itertools::Itertools;
use log::warn;
use mitsein::slice1::Slice1;
use polars::chunked_array::builder::CategoricalChunkedBuilder;
use polars::frame::DataFrame;
use polars::functions::concat_df_diagonal;
use polars::prelude::{AnyValue, Categorical32Type, Column, DataType, NamedFrom};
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
    let adatas = Slice1::try_from_slice(adatas)
        .map_err(|_| anyhow::anyhow!("need at least one AnnData object to concatenate"))?;

    // Concatenate var_names
    let common_vars = adatas.iter1().map(|x| {
        let names = var_names(x)?;
        let n = names.len();
        let names: IndexSet<_> = names.into_iter().collect();
        ensure!(names.len() == n, "the names in 'var' must be unique");
        Ok(names)
    });
    let common_vars: IndexSet<String> = match join {
        JoinType::Inner => common_vars.reduce(|a, b| Ok(a?.intersection(&b?).cloned().collect())),
        JoinType::Outer => common_vars.reduce(|a, b| Ok(a?.union(&b?).cloned().collect())),
    }?;
    out.set_var_names(common_vars.iter().cloned().collect())?;

    concat_vars(out, adatas, &common_vars)?;
    concat_obs(join, label, keys, out, adatas)?;
    concat_x(out, adatas, &common_vars)?;
    concat_obsm(out, adatas)?;
    concat_obsp(out, adatas)?;
    concat_layers(out, adatas, &common_vars)?;
    merge_uns(out, adatas)?;

    Ok(())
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
    common_vars: &IndexSet<String>,
) -> Result<()> {
    let df_var = adatas
        .iter1()
        .map(|adata| {
            let var = adata.read_var()?;
            let var_names = var_names(adata)?;
            // Creating the series
            let columns: Vec<_> = var
                .columns()
                .iter()
                .map(|s| align_series(s, &var_names, common_vars))
                .try_collect()?;
            Ok(DataFrame::new(common_vars.len(), columns)?)
        })
        .reduce(|a, b| {
            let mut a = a?;
            merge_df(&mut a, &b?)?;
            anyhow::Ok(a)
        })?;
    out.set_var(df_var)?;
    Ok(())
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
    common_vars: &IndexSet<String>,
) -> Result<()> {
    if adatas
        .iter()
        .map(AnnDataOp::x)
        .process_results(|mut xs| xs.any(|x| x.is_none()))?
    {
        warn!("Some AnnData objects have no X matrix. The concatenated X matrix will be None.");
    } else {
        // the writer gets an iterator that stops at the first error, which is then returned
        let xs = align_vars(adatas, common_vars, |adata| adata.x()?.read());
        itertools::process_results(xs, |iter| out.set_x_from_iter(iter))??;
    }
    Ok(())
}

fn concat_obsm<A: AnnDataOp, O: AnnDataOp>(out: &O, adatas: &mitsein::NonEmpty<[A]>) -> Result<()> {
    let obsm: Vec<_> = adatas.iter().map(|x| x.obsm()).try_collect()?;
    let common_keys = common_keys(adatas, |x| x.obsm()?.keys())?;
    for key in common_keys {
        let arrs = concat_axis_arrays(&obsm, &key)?;
        itertools::process_results(arrs, |arrs| out.obsm()?.add_iter(&key, arrs))??;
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
            index_array(arr, &(0..n_obs).map(Some).collect::<Vec<_>>(), &cols)
        });
        itertools::process_results(blocks, |blocks| out.obsp()?.add_iter(&key, blocks))??;
    }
    Ok(())
}

/// Concat layers, aligned to the joined vars like X
fn concat_layers<A: AnnDataOp, O: AnnDataOp>(
    out: &O,
    adatas: &mitsein::NonEmpty<[A]>,
    common_vars: &IndexSet<String>,
) -> Result<()> {
    let common_keys = common_keys(adatas, |x| x.layers()?.keys())?;
    for key in common_keys {
        let arrs = align_vars(adatas, common_vars, |adata| adata.layers()?.get_item(&key));
        itertools::process_results(arrs, |arrs| out.layers()?.add_iter(&key, arrs))??;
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

/// Reorganize a column to match the new row names, filling in missing values with `None`.
fn align_series(
    series: &Column,
    row_names: &DataFrameIndex,
    new_row_names: &IndexSet<String>,
) -> Result<Column> {
    let name = series.name();
    let dtype = series.dtype();
    let new_series = if let DataType::Categorical(_, _) = dtype {
        let mut builder: CategoricalChunkedBuilder<Categorical32Type> =
            CategoricalChunkedBuilder::new(name.clone(), dtype.clone());
        for key in new_row_names {
            let item = row_names
                .get_index(key)
                .map(|i| series.get(i))
                .transpose()?;
            if let Some(s) = item.as_ref().and_then(|x| x.get_str()) {
                builder.append_str(s)?;
            } else {
                builder.append_null();
            }
        }
        builder.finish().into_series()
    } else {
        let values: Result<Vec<_>> = new_row_names
            .iter()
            .map(|key| {
                if let Some(i) = row_names.get_index(key) {
                    Ok(series.get(i)?)
                } else {
                    Ok(AnyValue::Null)
                }
            })
            .collect();
        Series::from_any_values_and_dtype(name.clone(), &values?, dtype, false)?
    };
    Ok(new_series.into())
}

fn index_array(
    arr: ArrayData,
    row_indices: &[Option<usize>],
    col_indices: &[Option<usize>],
) -> Result<ArrayData> {
    macro_rules! fun_array {
        ($variant:ident, $value:expr) => {
            array_major_minor_index_default(
                row_indices,
                col_indices,
                &$value
                    .into_dimensionality()
                    .context("concatenating X with more than 2 dimensions is not supported")?,
            )
            .into()
        };
    }

    let shape = (row_indices.len(), col_indices.len());
    macro_rules! fun_csr {
        ($variant:ident, $value:expr) => {{
            let indptr = $value.indptr();
            let indptr = indptr.as_slice().context("invalid sparse matrix")?;
            let source = (indptr, $value.indices(), $value.data());
            let (indptr, indices, data) =
                index_csr(row_indices, col_indices, source, $value.cols())?;
            DynSparseMatrix::$variant(CsMatI::new(shape, indptr, indices, data))
        }};
    }

    macro_rules! fun_unsorted {
        ($variant:ident, $value:expr) => {{
            let (indptr, indices, data) =
                index_csr(row_indices, col_indices, $value.csr_data(), $value.ncols())?;
            CsrNonCanonical::from_csr_data(shape.0, shape.1, indptr, indices, data)?.into()
        }};
    }

    macro_rules! fun_ind {
        ($variant:ident, $value:expr) => {
            DynIndSparseMatrix::$variant(crate::macros::dyn_map!($value, DynSparseMatrix, fun_csr))
                .into()
        };
    }

    Ok(match arr {
        ArrayData::Array(x) => crate::macros::dyn_map!(x, DynArray, fun_array),
        ArrayData::CsrMatrix(x) => crate::macros::dyn_index_map!(x, DynIndSparseMatrix, fun_ind),
        ArrayData::CsrNonCanonical(x) => {
            crate::macros::dyn_map!(x, DynCsrNonCanonical, fun_unsorted)
        }
        x => bail!("concatenating X of type {} is not supported", x.data_type()),
    })
}

fn index_csr<N: Clone, T: SpIndex>(
    row_indices: &[Option<usize>],
    col_indices: &[Option<usize>],
    (matrix_indptr, matrix_indices, matrix_data): (&[u64], &[T], &[N]),
    n_cols: usize,
) -> Result<(Vec<u64>, Vec<T>, Vec<N>)> {
    // Map each source column to its position(s) in the aligned output. Missing
    // output columns have no source entry and therefore remain all-zero.
    let mut col_mapping = vec![Vec::new(); n_cols];
    for (output_col, source_col) in col_indices.iter().enumerate() {
        if let Some(source_col) = source_col {
            col_mapping[*source_col].push(output_col);
        }
    }

    let mut output_indptr = Vec::with_capacity(row_indices.len() + 1);
    let mut output_indices = Vec::new();
    let mut output_data = Vec::new();
    let mut row = Vec::new();
    output_indptr.push(0);

    for source_row in row_indices.iter().copied() {
        if let Some(source_row) = source_row {
            let start = to_usize(matrix_indptr[source_row]);
            let end = to_usize(matrix_indptr[source_row + 1]);
            row.clear();

            for i in start..end {
                for &output_col in &col_mapping[matrix_indices[i].index()] {
                    row.push((output_col, matrix_data[i].clone()));
                }
            }

            // Variable orders may differ between inputs, so restore canonical
            // CSR ordering after remapping the column indices.
            row.sort_by_key(|(col, _)| *col);
            for (col, value) in row.drain(..) {
                let col = T::try_from_usize(col).context("too many columns for the index type")?;
                output_indices.push(col);
                output_data.push(value);
            }
        }
        output_indptr.push(output_indices.len() as u64);
    }

    Ok((output_indptr, output_indices, output_data))
}

/// Reads one array per object with `get` and aligns its columns to `common_vars`.
fn align_vars<'a, A: AnnDataOp>(
    adatas: &'a [A],
    common_vars: &'a IndexSet<String>,
    get: impl Fn(&A) -> Result<Option<ArrayData>> + 'a,
) -> impl Iterator<Item = Result<ArrayData>> + 'a {
    adatas.iter().map(move |adata| {
        let var_names = var_names(adata)?;
        let arr = get(adata)?.context("array disappeared during concatenation")?;
        index_array(
            arr,
            &(0..adata.n_obs()?).map(Some).collect::<Vec<_>>(),
            &common_vars
                .iter()
                .map(|x| var_names.get_index(x))
                .collect::<Vec<_>>(),
        )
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
