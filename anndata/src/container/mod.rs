pub(crate) mod base;
pub(crate) mod collection;
mod placeholder;

pub(crate) use base::InnerArrayElem;
pub use base::{
    ArrayElem, ChunkedArrayElem, DataFrameElem, Elem, Inner, InnerDataFrameElem, Slot,
    StackedArrayElem, StackedChunkedArrayElem, StackedDataFrame,
};
pub(crate) use placeholder::{
    create_placeholder, is_placeholder, stage_placeholder, write_placeholder,
};

pub(crate) use collection::Changes;
pub use collection::{
    Axis, AxisArrays, Collection, Dim, ElemCollection, InnerCollection, StackedAxisArrays,
};
