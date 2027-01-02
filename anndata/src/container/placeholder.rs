//! Python cannot open files without `obs` and `var`. If one is not set, the file gets a
//! placeholder: a data frame without columns, which this library ignores.

use crate::backend::{
    AttributeOp, Backend, DataContainer, DatasetOp, Draft, GroupOp, Value, add,
    get_default_write_config,
};
use crate::data::{MetaData, array::activate_index};

use anyhow::Result;
use ndarray::Array1;
use parking_lot::Mutex;
use std::{collections::HashMap, path::Path};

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
        return create_placeholder::<B, _>(file, name, n);
    }
    let mut container = DataContainer::<B>::open(file, name)?;
    if !is_placeholder(&container) {
        return Ok(());
    }
    let old: String = container.get_attr("_index")?;
    let group = container.as_group()?;
    if group.open_dataset(&old)?.shape()[0] == n {
        return Ok(());
    }
    // Next to the old one, which stays valid until then
    let new = if old == INDEX { "_index" } else { INDEX };
    if group.exists(new)? {
        group.delete(new)?;
    }
    add(group, new, |group, name| write_index::<B>(group, name, n))?;
    activate_index(&mut container, new)
}

/// Replace what is at `name`.
pub(crate) fn stage_placeholder<B: Backend>(
    draft: &mut Draft<B>,
    name: &str,
    n: usize,
) -> Result<()> {
    let (group, draft_name) = draft.replace(Path::new(name), None)?;
    create_placeholder::<B, _>(group, &draft_name, n)
}

/// For files that have no `name` yet.
pub(crate) fn create_placeholder<B: Backend, G: GroupOp<B>>(
    location: &G,
    name: &str,
    n: usize,
) -> Result<()> {
    let mut group = location.new_group(name)?;
    let attributes = [
        ("column-order", Value::Array(Vec::new())),
        ("_index", INDEX.into()),
        (MARK, true.into()),
    ];
    MetaData::new("dataframe", "0.2.0", Some(to_map(attributes))).save(&mut group)?;
    write_index::<B>(&group, INDEX, n).map(drop)
}

fn write_index<B: Backend>(group: &B::Group, name: &str, n: usize) -> Result<DataContainer<B>> {
    // Integers are small, and Python converts them to text
    let numbers: Array1<i64> = (0_i64..).take(n).collect();
    let config = get_default_write_config();
    let mut index = group.new_array_dataset(name, numbers.into(), config)?;
    // For this library, also older versions
    let attributes = [
        ("index_type", "range".into()),
        ("start", 0.into()),
        ("end", n.into()),
    ];
    MetaData::new("array", "0.2.0", Some(to_map(attributes))).save(&mut index)?;
    Ok(DataContainer::Dataset(index))
}

fn to_map(attributes: [(&str, Value); 3]) -> HashMap<String, Value> {
    attributes.map(|(k, v)| (k.to_owned(), v)).into()
}
