//! Text as Python writes it with pandas 3: a group with `values` and `mask`.
#![allow(clippy::unwrap_used, reason = "test code")]

use anndata::data::{Data, DataFrameIndex, SelectInfoElem};
use anndata::{
    AnnData, AnnDataOp, AxisArraysOp, Backend, ElemCollectionOp,
    backend::{AttributeOp, DataContainer, DatasetOp, GroupOp, StoreOp},
    data::Writable,
};
use anndata_hdf5::H5;
use anndata_zarr::Zarr;
use ndarray::{Array1, Array2};
use polars::prelude::{DataFrame, DataType, df};
use std::path::Path;

const N: usize = 6;

fn names(prefix: &str, n: usize) -> Vec<String> {
    (0..n).map(|i| format!("{prefix}{i}")).collect()
}

fn table() -> DataFrame {
    let mut table = df!(
        "n" => [1_i64, 2, 3, 4, 5, 6],
        "text" => ["a", "", "ü", "d", "a", "f"],
        "gaps" => ["a", "b", "c", "d", "e", "f"],
        "kind" => ["x", "y", "x", "x", "y", "y"],
    )
    .unwrap();
    let categories = DataType::from_categories(polars::prelude::Categories::global());
    let kind = table.column("kind").unwrap().cast(&categories).unwrap();
    table.with_column(kind).unwrap();
    table
}

/// With the missing values of `convert`.
fn expected() -> DataFrame {
    let mut table = table();
    let gaps = [Some("a"), None, Some("c"), None, Some("e"), Some("f")];
    let gaps = polars::prelude::Column::new("gaps".into(), gaps);
    table.with_column(gaps).unwrap();
    table
}

/// Change the text `name` to the format of pandas 3.
fn convert<B: Backend>(group: &B::Group, name: &str, missing: &[usize]) {
    let mut values: Array1<String> = group.open_dataset(name).unwrap().read_array().unwrap();
    let mut mask = Array1::from_elem(values.len(), false);
    for &i in missing {
        values[i].clear();
        mask[i] = true;
    }
    group.delete(name).unwrap();
    let mut text = group.new_group(name).unwrap();
    text.new_attr("encoding-type", "nullable-string-array")
        .unwrap();
    text.new_attr("encoding-version", "0.1.0").unwrap();
    text.new_attr("na-value", "NaN").unwrap();
    let _: DataContainer<B> = values.write(&text, "values").unwrap();
    let _: DataContainer<B> = mask.write(&text, "mask").unwrap();
}

fn convert_table<B: Backend>(group: &B::Group, missing_names: &[usize]) {
    let index: String = group.get_attr("_index").unwrap();
    convert::<B>(group, &index, missing_names);
    convert::<B>(group, "text", &[]);
    convert::<B>(group, "gaps", &[1, 3]);
    convert::<B>(&group.open_group("kind").unwrap(), "categories", &[]);
}

fn create<B: Backend>(path: &Path, missing_names: &[usize]) -> AnnData<B> {
    let adata = AnnData::<B>::new(path).unwrap();
    adata.set_x(Array2::<f32>::ones((N, 2))).unwrap();
    adata.set_obs_names(names("cell", N).into()).unwrap();
    adata.set_var_names(names("gene", 2).into()).unwrap();
    adata.set_obs(table()).unwrap();
    adata.obsm().unwrap().add("table", table()).unwrap();
    let words = Array1::from(names("word", 3));
    adata.uns().unwrap().add("words", words.clone()).unwrap();
    adata.uns().unwrap().add("gaps", words).unwrap();
    adata.close().unwrap();

    let store = B::open_rw(path).unwrap();
    convert_table::<B>(&store.open_group("obs").unwrap(), missing_names);
    let var = store.open_group("var").unwrap();
    convert::<B>(&var, &var.get_attr::<String>("_index").unwrap(), &[]);
    let obsm = store.open_group("obsm").unwrap();
    convert_table::<B>(&obsm.open_group("table").unwrap(), &[]);
    let uns = store.open_group("uns").unwrap();
    convert::<B>(&uns, "words", &[]);
    convert::<B>(&uns, "gaps", &[1]);
    store.close().unwrap();
    open(path)
}

fn open<B: Backend>(path: &Path) -> AnnData<B> {
    AnnData::open(B::open_rw(path).unwrap()).unwrap()
}

fn check_names<B: Backend>(adata: &AnnData<B>, rows: &[usize]) {
    let expected: Vec<_> = rows.iter().map(|i| format!("cell{i}")).collect();
    assert_eq!(adata.obs_names().unwrap().into_vec(), expected);
    assert_eq!(adata.var_names().unwrap().into_vec(), names("gene", 2));
}

fn rows_of(table: &DataFrame, rows: &[usize]) -> DataFrame {
    use anndata::Selectable;
    table
        .select_axis(0, SelectInfoElem::from(rows.to_vec()))
        .unwrap()
}

fn test_read<B: Backend>(path: &Path) {
    let adata = create::<B>(path, &[]);
    check_names(&adata, &[0, 1, 2, 3, 4, 5]);
    assert_eq!(adata.obs_ix(["cell4", "cell1"]).unwrap(), [4, 1]);
    assert!(adata.read_obs().unwrap().equals_missing(&expected()));

    let obsm = adata.obsm().unwrap();
    let whole: DataFrame = obsm.get_item("table").unwrap().unwrap();
    assert!(whole.equals_missing(&expected()));
    let rows = [3, 0, 5];
    let select = [SelectInfoElem::from(rows.to_vec()), SelectInfoElem::full()];
    let part: DataFrame = obsm.get_item_slice("table", select).unwrap().unwrap();
    assert!(part.equals_missing(&rows_of(&expected(), &rows)));

    let uns = adata.uns().unwrap();
    let words: Data = uns.get_item("words").unwrap().unwrap();
    assert_eq!(words, Array1::from(names("word", 3)).into());
    // No type for it here, so it must not look complete
    assert!(uns.get_item::<Data>("gaps").is_err());
}

fn test_missing_names<B: Backend>(path: &Path) {
    let adata = create::<B>(path, &[2]);
    let found = adata.obs_names().unwrap().into_vec();
    assert_eq!(found, ["cell0", "cell1", "nan", "cell3", "cell4", "cell5"]);
}

fn test_edit<B: Backend>(path: &Path) {
    // Columns change, names stay as they are
    let adata = create::<B>(path, &[]);
    adata.set_obs(table()).unwrap();
    adata.close().unwrap();
    let adata = open::<B>(path);
    check_names(&adata, &[0, 1, 2, 3, 4, 5]);
    assert!(adata.read_obs().unwrap().equals(&table()));

    adata
        .subset([vec![4, 1].into(), SelectInfoElem::full()])
        .unwrap();
    adata.close().unwrap();
    let adata = open::<B>(path);
    check_names(&adata, &[4, 1]);
    assert!(
        adata
            .read_obs()
            .unwrap()
            .equals(&rows_of(&table(), &[4, 1]))
    );
    let obsm: DataFrame = adata.obsm().unwrap().get_item("table").unwrap().unwrap();
    assert!(obsm.equals_missing(&rows_of(&expected(), &[4, 1])));

    let new: DataFrameIndex = names("new", 2).into();
    adata.set_obs_names(new.clone()).unwrap();
    adata.close().unwrap();
    let adata = open::<B>(path);
    assert_eq!(adata.obs_names().unwrap(), new);
    assert_eq!(adata.read_obs().unwrap().shape(), (2, 4));
}

macro_rules! tests {
    ($($name:ident),*) => {
        $(
            #[test]
            fn $name() {
                let dir = tempfile::tempdir().unwrap();
                super::$name::<B>(&dir.path().join("x"));
            }
        )*
    };
}

mod hdf5 {
    use super::*;
    type B = H5;
    tests!(test_read, test_missing_names, test_edit);
}

mod zarr {
    use super::*;
    type B = Zarr;
    tests!(test_read, test_missing_names, test_edit);
}
