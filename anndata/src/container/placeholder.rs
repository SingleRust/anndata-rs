//! Python cannot open files without `obs` and `var`. If one is not set, the file gets a
//! placeholder: a data frame without columns, which this library ignores.

use crate::backend::{
    AttributeOp, Backend, DataContainer, DatasetOp, GroupOp, Value, get_default_write_config,
};
use crate::data::MetaData;

use anyhow::Result;
use ndarray::Array1;
use parking_lot::Mutex;
use std::collections::HashMap;

const MARK: &str = "is_placeholder";
const INDEX: &str = "index";

pub(crate) fn is_placeholder<B: Backend>(container: &DataContainer<B>) -> bool {
    container.get_attr(MARK).unwrap_or(false)
}

/// Write a placeholder with `n` rows, unless there is a real `name`.
pub(crate) fn write_placeholder<B: Backend>(file: &B::Store, name: &str, n: usize) -> Result<()> {
    // Elements can be added in parallel
    static LOCK: Mutex<()> = Mutex::new(());
    let _guard = LOCK.lock();
    if !file.exists(name)? {
        return create_placeholder::<B>(file, name, n);
    }
    let container = DataContainer::<B>::open(file, name)?;
    if !is_placeholder(&container) {
        return Ok(());
    }
    let group = container.as_group()?;
    if group.exists(INDEX)? {
        if group.open_dataset(INDEX)?.shape()[0] == n {
            return Ok(());
        }
        group.delete(INDEX)?;
    }
    write_index::<B>(group, n)
}

/// For files that have no `name` yet.
pub(crate) fn create_placeholder<B: Backend>(file: &B::Store, name: &str, n: usize) -> Result<()> {
    let mut group = file.new_group(name)?;
    let attributes = [
        ("column-order", Value::Array(Vec::new())),
        ("_index", INDEX.into()),
        (MARK, true.into()),
    ];
    MetaData::new("dataframe", "0.2.0", Some(to_map(attributes))).save(&mut group)?;
    write_index::<B>(&group, n)
}

fn write_index<B: Backend>(group: &B::Group, n: usize) -> Result<()> {
    // Integers are small, and Python converts them to text
    let numbers: Array1<i64> = (0_i64..).take(n).collect();
    let config = get_default_write_config();
    let mut index = group.new_array_dataset(INDEX, numbers.into(), config)?;
    // For this library, also older versions
    let attributes = [
        ("index_type", "range".into()),
        ("start", 0.into()),
        ("end", n.into()),
    ];
    MetaData::new("array", "0.2.0", Some(to_map(attributes))).save(&mut index)
}

fn to_map(attributes: [(&str, Value); 3]) -> HashMap<String, Value> {
    attributes.map(|(k, v)| (k.to_owned(), v)).into()
}
