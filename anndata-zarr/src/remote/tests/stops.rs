//! Changes that stop after any request: the store must have the old or the new data.

use super::*;
use anndata::backend::{StoreOp, new_draft_name};
use anndata::data::{DataFrameIndex, Readable};
use anndata::{AnnDataOp, AxisArraysOp, Data, ElemCollectionOp};
use anyhow::Result;
use polars::prelude::{Column, DataFrame};
use std::collections::BTreeMap as Map;

type Adata = AnnData<Zarr>;
type Change = fn(&Adata) -> Result<()>;

const N: usize = 6;

fn array(value: i32, columns: usize) -> ArrayData {
    let values = ndarray::Array2::from_elem((N, columns), value);
    ArrayData::from(values)
}

fn table(value: i32, n_columns: usize) -> DataFrame {
    let column = |i| Column::new(format!("c{i}").into(), vec![value; N]);
    DataFrame::new(N, (0..n_columns).map(column).collect()).unwrap()
}

fn names(start: &str) -> DataFrameIndex {
    let names = (0..N).map(|i| format!("{start}{i}"));
    names.collect::<Vec<_>>().into()
}

fn create_example(objects: &Arc<Objects>) {
    let store = open(objects, SMALL);
    zarrs::group::GroupBuilder::new()
        .build(store.inner.clone(), "/")
        .unwrap()
        .store_metadata()
        .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a.zarr");
    let adata = Adata::new(&path).unwrap();
    adata.set_x(array(1, 3)).unwrap();
    adata.set_obs_names(names("old")).unwrap();
    adata.set_obs(table(2, 2)).unwrap();
    adata.obsm().unwrap().add("a", array(3, 2)).unwrap();
    adata.obsm().unwrap().add("b", array(4, 2)).unwrap();
    adata.uns().unwrap().add("number", 5).unwrap();
    adata.close().unwrap();
    upload(&path, objects);
}

/// Values of each element. `Err`: it cannot be read.
fn state(adata: &Adata) -> Result<Map<String, String>> {
    let mut all = Map::new();
    let mut add = |name: String, x: String| all.insert(name, x);
    if let Some(x) = adata.get_x().read::<ArrayData>()? {
        add("X".into(), format!("{x:?}"));
    }
    add("obs".into(), format!("{:?}", adata.read_obs()?));
    add("names".into(), format!("{:?}", adata.obs_names()?));
    for key in adata.obsm()?.keys()? {
        let value: Option<ArrayData> = adata.obsm()?.get_item(&key)?;
        add(format!("obsm/{key}"), format!("{value:?}"));
    }
    for key in adata.uns()?.keys()? {
        let value: Option<Data> = adata.uns()?.get_item(&key)?;
        add(format!("uns/{key}"), format!("{value:?}"));
    }
    Ok(all)
}

/// All objects. Drafts are from another process, which does not run.
fn copy(objects: &Objects) -> Arc<Objects> {
    let new = Objects::default();
    let name = new_draft_name();
    let (start, _) = name.rsplit_once('-').unwrap();
    let dead = start.replace(
        &format!("-{}", std::process::id()),
        &format!("-{}", i32::MAX),
    );
    RUNTIME.block_on(async {
        let files: Vec<_> = objects.data.list(None).collect().await;
        for file in files {
            let path = file.unwrap().location;
            let data = objects.data.get(&path).await.unwrap().bytes().await;
            let path = Path::from(path.as_ref().replace(start, &dead));
            new.data.put(&path, data.unwrap().into()).await.unwrap();
        }
    });
    Arc::new(new)
}

/// As [`Zarr::open`].
fn reopen(objects: &Arc<Objects>, is_writable: bool) -> Result<Adata> {
    let store = open(objects, SMALL);
    let remote = store.remote.clone().unwrap();
    crate::draft::finish_remote(&store, &remote, is_writable)?;
    Adata::open(store)
}

const CHANGES: [(&str, Change); 10] = [
    ("X", |x| x.set_x(array(10, 3))),
    ("obs", |x| x.set_obs(table(20, 3))),
    ("names", |x| x.set_obs_names(names("new"))),
    ("replace", |x| x.obsm()?.add("a", array(30, 1))),
    ("add", |x| x.obsm()?.add("c", array(40, 2))),
    ("add uns", |x| x.uns()?.add("text", "a".to_owned())),
    ("number", |x| x.uns()?.add("number", 50)),
    ("delete", |x| x.obsm()?.remove("b").map(drop)),
    ("clear", Adata::del_obsm),
    ("subset", |x| {
        x.subset([vec![0, 2, 5].into(), (0..2).into()])
    }),
];

#[test]
fn test_stop_everywhere() {
    std::thread::scope(|scope| {
        for change in CHANGES {
            scope.spawn(move || stop_everywhere(change));
        }
    });
}

fn stop_everywhere((name, change): (&str, Change)) {
    let example = Arc::new(Objects::default());
    create_example(&example);
    let old = state(&reopen(&example, false).unwrap()).unwrap();
    let objects = copy(&example);
    change(&reopen(&objects, true).unwrap()).unwrap();
    let new = state(&reopen(&objects, false).unwrap()).unwrap();
    assert_ne!(old, new);
    let n_changes = objects.changes.load(Relaxed);
    assert!(n_changes > 0);

    for is_killed in [true, false] {
        for n in 1..=n_changes {
            let place = format!("{name}, {n} of {n_changes}, {is_killed}");
            let objects = copy(&example);
            let adata = reopen(&objects, true).unwrap();
            objects.fails_once.store(!is_killed, Relaxed);
            objects.fail_from.store(n, Relaxed);
            let result = change(&adata);
            if !is_killed {
                // The same program goes on
                let is_new = state(&adata).is_ok_and(|x| x == new);
                assert!(is_new || result.is_err(), "{place}");
                adata.uns().unwrap().add("later", 1).unwrap();
            }
            drop(adata);
            let objects = copy(&objects);
            check_visible(&objects, &old, &new, &place);

            // Refused, or complete
            let is_known = |mut x: Map<String, String>| {
                x.remove("uns/later");
                assert!(x == old || x == new, "{place}: {x:#?}");
            };
            match reopen(&objects, false) {
                Ok(x) => is_known(state(&x).unwrap()),
                Err(e) => assert!(e.to_string().contains("was interrupted"), "{place}: {e:?}"),
            }
            is_known(state(&reopen(&objects, true).unwrap()).unwrap());
            is_known(state(&reopen(&objects, false).unwrap()).unwrap());
            let files = open(&objects, SMALL)
                .list_dir(&StorePrefix::root())
                .unwrap();
            let is_clean = |x: &StorePrefix| !x.as_str().ends_with(".partial/");
            assert!(files.prefixes().iter().all(is_clean), "{place}");
        }
    }
}

/// Programs that don't know about drafts can miss an element, but not read half of it.
fn check_visible(
    objects: &Arc<Objects>,
    old: &Map<String, String>,
    new: &Map<String, String>,
    place: &str,
) {
    let store = open(&copy(objects), SMALL);
    let read = |name: &str| {
        let container = anndata::backend::DataContainer::<Zarr>::open(&store, name);
        let container = container.ok()?;
        Some(ArrayData::read(&container).map(|x| format!("Some({x:?})")))
    };
    for name in ["obsm/a", "obsm/b", "obsm/c"] {
        // Leftovers must not come back
        if !store.exists("obsm").unwrap() {
            store.new_group("obsm").unwrap();
        }
        if let Some(Ok(x)) = read(name) {
            let is_known = [old, new].iter().any(|y| y.get(name) == Some(&x));
            assert!(is_known, "{place}: {name} is {x}");
        }
    }
}

/// A new store.
#[test]
fn test_hidden_store() {
    let objects = Arc::new(Objects::default());
    let write = |objects: &Arc<Objects>| -> Result<()> {
        let store = open(objects, SMALL);
        let remote = store.remote.clone().unwrap();
        crate::clear_remote(&store, &remote)?;
        zarrs::group::GroupBuilder::new()
            .build(store.inner.clone(), "/")?
            .store_metadata()?;
        store.hide("")?;
        let array = array(7, 2);
        for name in ["X", "Y"] {
            let path = std::path::PathBuf::from(name);
            store.hide(path.to_str().unwrap())?;
            anndata::data::Writable::write(&array, &store.open_group("/")?, name)?;
            store.show(name, true)?;
            assert!(store.exists(name)? && store.list()?.contains(&name.to_owned()));
        }
        store.show("", true)
    };
    write(&objects).unwrap();
    let is_store = |x: &Arc<Objects>| open(x, SMALL).exists("").unwrap();
    assert!(is_store(&objects));
    let n_changes = objects.changes.load(Relaxed);
    for is_new in [true, false] {
        for n in 1..=n_changes {
            let objects = if is_new {
                Arc::default()
            } else {
                copy(&objects)
            };
            objects.fail_from.store(n, Relaxed);
            write(&objects).unwrap_err();
            objects.fail_from.store(0, Relaxed);
            if is_store(&objects) {
                let store = open(&objects, SMALL);
                for name in ["X", "Y"].into_iter().filter(|x| store.exists(x).unwrap()) {
                    let found = store.open_dataset(name).unwrap();
                    let found = found.read_array::<i32, ndarray::Ix2>().unwrap();
                    assert!(found.iter().all(|x| *x == 7), "{is_new} {n}");
                }
            }
            // It can be repeated
            write(&objects).unwrap();
            assert!(is_store(&objects));
        }
    }

    // Not a store, but others are in it
    let others = Arc::new(Objects::default());
    for key in ["a.zarr/zarr.json", "b/c", "d"] {
        set(
            &open(&others, SMALL),
            key,
            &serde_json::json!({"zarr_format": 3, "node_type": "group"}),
        );
    }
    let error = write(&others).unwrap_err().to_string();
    assert!(error.contains("other zarr stores"), "{error}");
    assert_eq!(others.changes.load(Relaxed), 3);
}
