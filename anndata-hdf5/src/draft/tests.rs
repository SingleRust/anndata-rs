use super::*;
use anndata::backend::{AttributeOp, Backend, DatasetOp, GroupOp, StoreOp};

fn write(group: &H5Group, name: &str, value: i32) {
    let x = ndarray::Array1::from_elem(5_000, value);
    let config = anndata::backend::get_default_write_config();
    let mut new = group.new_array_dataset(name, x.into(), config).unwrap();
    new.new_attr("kind", format!("numbers {value}")).unwrap();
}

fn write_text(group: &H5Group, name: &str, value: i32, n: usize) {
    let x = ndarray::Array1::from_shape_fn(n, |i| format!("{value} {i}"));
    let config = anndata::backend::get_default_write_config();
    let mut new = group.new_array_dataset(name, x.into(), config).unwrap();
    new.new_attr("kind", format!("text {value}")).unwrap();
}

fn change(name: &str, target: &str, keep: Option<&str>) -> Replacement {
    Replacement {
        name: name.into(),
        target: target.into(),
        keep: keep.map(Into::into),
    }
}

/// Path and value of each dataset. Fails if one has several values.
fn state(file: &H5File) -> Vec<(String, i32)> {
    fn add(group: &H5Group, path: &str, all: &mut Vec<(String, i32)>) {
        let mut names = group.list().unwrap();
        names.sort();
        for name in names {
            let path = format!("{path}{name}");
            if let Ok(group) = group.open_group(&name) {
                add(&group, &format!("{path}/"), all);
                continue;
            }
            let data = group.open_dataset(&name).unwrap();
            let kind = data.get_attr::<String>("kind").unwrap();
            let value = kind.split(' ').next_back().unwrap().parse().unwrap();
            if kind.starts_with("text") {
                let x = data.read_array::<String, ndarray::Ix1>().unwrap();
                let mut all = x.iter().enumerate();
                assert!(all.all(|(i, x)| *x == format!("{value} {i}")), "{path}");
            } else {
                let x = data.read_array::<i32, ndarray::Ix1>().unwrap();
                assert!(x.iter().all(|x| *x == value), "{path}");
            }
            all.push((path, value));
        }
    }
    let mut all = Vec::new();
    add(&file.open_group("/").unwrap(), "", &mut all);
    all
}

fn commit(file: &H5File, step: i32) {
    try_commit(file, step).unwrap();
}

fn try_commit(file: &H5File, step: i32) -> Result<()> {
    let root = file.open_group("/")?;
    match step {
        // Two at once, one of them new, and a part stays
        0 => {
            let draft = file.new_draft(None)?;
            assert!(draft.side.is_some());
            let new = draft.group().new_group("0").unwrap();
            write(&new, "x", 10);
            write_text(&new, "names", 10, 1_500);
            drop(new);
            write(draft.group(), "1", 10);
            let changes = [change("0", "a", Some("index")), change("1", "new", None)];
            draft.commit(&changes)
        }
        // Its text can share its space with the attributes of others
        1 => {
            let draft = file.new_draft(None)?;
            write_text(draft.group(), "0", 11, 1_000);
            draft.commit(&[change("0", "a/names", None)])
        }
        2 => {
            let draft = file.new_draft(Some("small")).unwrap();
            assert!(draft.side.is_none());
            write_text(draft.group(), "0", 12, 20);
            draft.commit(&[change("0", "small", None)])
        }
        3 => {
            let hidden = file.new_hidden_group().unwrap().unwrap();
            write(&hidden, "added", 13);
            file.adopt(&hidden, "added")
        }
        4 => root.delete("other"),
        _ => {
            let mut group = file.open_group("a").unwrap();
            group.new_attr("text", "x".repeat(10_000))
        }
    }
}

/// Killed at any time, the file has the old or the new state.
#[cfg(unix)]
#[test]
fn test_stop_everywhere() {
    use crate::driver::tests::stop_everywhere;
    use hdf5::file::LibraryVersion::{Earliest, V18, V110};

    let run = |versions: (_, _), steps: &[i32], n_before: i32| {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.h5");
        let file = File::with_options()
            .with_fapl(|x| x.libver_bounds(versions.0, versions.1))
            .create(&path)
            .unwrap();
        let file = H5File::new(file);
        let a = file.new_group("a").unwrap();
        for (name, value) in [("x", 1), ("index", 2)] {
            write(&a, name, value);
        }
        write_text(&a, "names", 3, 1_000);
        let root = file.open_group("/").unwrap();
        write_text(&root, "small", 4, 10);
        write(&root, "other", 5);
        drop((a, root));
        file.close().unwrap();

        let prepare = |file: &H5File| (0..n_before).for_each(|i| commit(file, i % 3));
        let file = H5::open_rw(&path).unwrap();
        prepare(&file);
        let old = state(&file);
        let mut new = Vec::new();
        let (copies, paths) = stop_everywhere(&path, || {
            for step in steps {
                commit(&file, *step);
            }
            new = state(&file);
            file.close().unwrap();
        });
        let mut n_new = 0;
        for path in &paths {
            match H5::open(path) {
                Ok(file) => {
                    let state = state(&file);
                    assert!(state == old || state == new, "{state:?}");
                }
                Err(error) => {
                    let error = error.to_string();
                    assert!(error.contains("was interrupted"), "{error}");
                }
            }
            let file = H5::open_rw(path).unwrap();
            let found = state(&file);
            assert!(found == old || found == new, "{found:?}");
            n_new += usize::from(found == new);
            assert!(!has_mark(&file.file).unwrap());
            // Later changes work
            commit(&file, 2);
            commit(&file, 1);
            file.close().unwrap();
            let file = H5::open(path).unwrap();
            assert_eq!(state(&file).len(), found.len());
        }
        assert!(paths.len() > 1 && n_new > 0 && (n_new < paths.len() || old == new));
        drop(copies);
    };
    for versions in [(Earliest, V18), (V18, V18), (V110, V110)] {
        for step in 0..6 {
            run(versions, &[step], 0);
            // With free space and text from other changes
            run(versions, &[step], 4);
        }
    }
}

/// Killed at any time while an element is deleted and written again: only this one is missing.
#[cfg(unix)]
#[test]
fn test_stop_without_old() {
    use crate::driver::tests::stop_everywhere;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("x.h5");
    let file = H5::new(&path).unwrap();
    let root = file.open_group("/").unwrap();
    for (name, value) in [("a", 1), ("b", 2), ("c", 3)] {
        write(&root, name, value);
    }
    drop(root);
    file.close().unwrap();
    let state_with = |b: Option<i32>| {
        let all = [Some(("a", 1)), b.map(|x| ("b", x)), Some(("c", 3))];
        let all = all.into_iter().flatten();
        all.map(|(name, x)| (name.to_owned(), x))
            .collect::<Vec<_>>()
    };
    let states = [Some(2), None, Some(9)].map(state_with);

    let file = H5::open_rw(&path).unwrap();
    let (copies, paths) = stop_everywhere(&path, || {
        let root = file.open_group("/").unwrap();
        root.delete("b").unwrap();
        let hidden = root.new_hidden_group().unwrap().unwrap();
        write(&hidden, "b", 9);
        root.adopt(&hidden, "b").unwrap();
        drop((root, hidden));
        file.close().unwrap();
    });
    let mut seen = [0; 3];
    for path in &paths {
        let file = H5::open_rw(path).unwrap();
        let found = state(&file);
        let i = states.iter().position(|x| *x == found);
        seen[i.expect("a known state")] += 1;
        commit(&file, 3);
        file.close().unwrap();
        assert_eq!(state(&H5::open(path).unwrap()).len(), found.len() + 1);
    }
    assert!(seen.iter().all(|x| *x > 0), "{seen:?}");
    drop(copies);
}

/// Any change on the disk fails once. Nothing is missing after the next commit.
#[cfg(unix)]
#[test]
fn test_fail_everywhere() {
    use crate::driver::tests::fail_at;

    let find = |state: &[(String, i32)], name: &str| {
        let mut found = state.iter().filter(|x| x.0 == name);
        found.next().map(|x| x.1)
    };
    for (step, name, old, new) in [
        (0, "a/x", Some(1), Some(10)),
        (1, "a/names", Some(3), Some(11)),
        (2, "small", Some(4), Some(12)),
        (3, "added", None, Some(13)),
        (4, "other", Some(5), None),
    ] {
        for later in [1, 2, 3] {
            for n in 0.. {
                let dir = tempfile::tempdir().unwrap();
                let path = dir.path().join("x.h5");
                let file = H5::new(&path).unwrap();
                let a = file.new_group("a").unwrap();
                write(&a, "x", 1);
                write(&a, "index", 2);
                write_text(&a, "names", 3, 1_000);
                let root = file.open_group("/").unwrap();
                write_text(&root, "small", 4, 10);
                write(&root, "other", 5);
                drop((a, root));
                file.close().unwrap();

                let file = H5::open_rw(&path).unwrap();
                let mut result = Ok(());
                let is_failing = fail_at(n, false, || result = try_commit(&file, step));
                let is_ok = result.is_ok();
                assert!(is_ok || is_failing, "{result:?}");
                if later != step && !(later == 1 && step == 0) {
                    commit(&file, later);
                }
                file.close().unwrap();
                let file = H5::open_rw(&path).unwrap();
                let found = state(&file);
                let value = find(&found, name);
                assert!(
                    value == new || (!is_ok && value == old),
                    "{step} {n} {found:?}"
                );
                let expected = match later {
                    1 => ("a/names", 11),
                    2 => ("small", 12),
                    _ => ("added", 13),
                };
                if later != step && !(later == 1 && step == 0) {
                    assert_eq!(find(&found, expected.0), Some(expected.1));
                }
                assert_eq!(find(&found, "a/index"), Some(2));
                assert!(!has_mark(&file.file).unwrap());
                file.close().unwrap();
                assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
                if !is_failing {
                    break;
                }
            }
        }
    }
}

/// Small elements are replaced within the file, single numbers where they are.
#[test]
fn test_small() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("x.h5");
    let file = H5::new(&path).unwrap();
    let old = file.new_scalar_dataset("x", &1_i64).unwrap();
    assert!(!old.overwrite_scalar(&2_i32).unwrap());
    assert!(old.overwrite_scalar(&2_i64).unwrap());
    assert_eq!(old.read_scalar::<i64>().unwrap(), 2);
    let old = file.new_scalar_dataset("text", &"x".to_owned()).unwrap();
    assert!(!old.overwrite_scalar(&"y".to_owned()).unwrap());
    drop(old);
    assert!(is_small(&file.file, "text"));
    file.new_scalar_dataset("long", &"x".repeat(100_000))
        .unwrap();
    assert!(!is_small(&file.file, "long") && !is_small(&file.file, "missing"));
    drop(file.new_group("group").unwrap());
    assert!(!is_small(&file.file, "group"));

    file.close().unwrap();
    let file = H5::open_rw(&path).unwrap();
    for i in 0..100 {
        let draft = file.new_draft(Some("text")).unwrap();
        let new = format!("{i}");
        drop(draft.group().new_scalar_dataset("0", &new).unwrap());
        draft.commit(&[change("0", "text", None)]).unwrap();
        let text = file.open_dataset("text").unwrap();
        assert_eq!(text.read_scalar::<String>().unwrap(), new);
    }
    // The space is used again
    assert!(file.file.size() < 150_000 + 64 * 1024);

    // Nothing is lost if the new element has no place
    let draft = file.new_draft(Some("text")).unwrap();
    drop(draft.group().new_scalar_dataset("0", &1).unwrap());
    assert!(draft.commit(&[change("0", "x/y", None)]).is_err());
    let text = file.open_dataset("text").unwrap();
    assert_eq!(text.read_scalar::<String>().unwrap(), "99");
    drop(text);
    file.close().unwrap();
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
}

/// Files can come from others: no other files are used or deleted.
#[test]
fn test_foreign_marks() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a.h5");
    let other = dir.path().join("b.h5");
    H5::new(&other).unwrap().close().unwrap();
    let names = [
        other.to_str().unwrap(),
        "b.h5",
        "../b.h5",
        "c-1-0.partial",
        "",
    ];
    for name in names {
        let file = H5::new(&path).unwrap();
        set_mark(&file.file, name.as_bytes()).unwrap();
        file.close().unwrap();
        H5::open_rw(&path).unwrap().close().unwrap();
        assert!(other.is_file());
    }
}
