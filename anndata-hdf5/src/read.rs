//! Reads of numbers, without `H5Dread` if possible.

use crate::H5Dataset;
#[cfg(unix)]
use crate::direct;
use anndata::data::{SelectInfoBounds, SelectInfoElemBounds, Shape};
#[cfg(unix)]
use anndata::{
    backend::{DatasetOp, ScalarType},
    data::DynArray,
};
use anyhow::Result;
use hdf5::{H5Type, Selection};
#[cfg(unix)]
use ndarray::IxDyn;
use ndarray::{Array, Dimension};
use std::ops::Range;

/// `rows` is set if the selection consists of whole rows.
pub(super) fn read_numeric<T: H5Type + bytemuck::Pod, D: Dimension>(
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
pub(super) fn read_row_ranges(from: &H5Dataset, rows: &[Range<usize>]) -> Option<DynArray> {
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
pub(super) fn selected_rows(bounds: &SelectInfoBounds, shape: &Shape) -> Option<Range<usize>> {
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
