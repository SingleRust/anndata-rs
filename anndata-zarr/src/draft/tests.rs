use super::*;
use anndata::backend::{Backend, GroupOp, StoreOp};

/// Commits stop after each renaming, as if the program was killed.
#[test]
fn test_finish() {
    for step in 0..7 {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.zarr");
        let store = Zarr::new(&path).unwrap();
        for name in ["a", "a/index", "a/old", "b"] {
            store.new_group(name).unwrap();
        }
        let draft = store.new_draft(None).unwrap();
        for name in ["0", "0/new", "1", "1/new"] {
            draft.group().new_group(name).unwrap();
        }
        let change = |name: &str, target: &str, keep: Option<&str>| Replacement {
            name: name.into(),
            target: target.into(),
            keep: keep.map(Into::into),
        };
        let changes = [change("0", "a", Some("index")), change("1", "b", None)];
        let old = path.join(&draft.name);
        let list = Replacement::to_json(&changes).unwrap();
        fs::write(old.join(CHANGES), list).unwrap();
        // Of a process that cannot exist
        let name = draft.name.replace(
            &format!("-{}-", std::process::id()),
            &format!("-{}-", i32::MAX),
        );
        let folder = path.join(name.replace(PARTIAL, COMPLETE));
        fs::rename(old, &folder).unwrap();
        drop(draft);
        let steps = [
            (path.join("a"), folder.join("0.old")),
            (folder.join("0"), path.join("a")),
            (folder.join("0.old/index"), path.join("a/index")),
            (path.join("b"), folder.join("1.old")),
            (folder.join("1"), path.join("b")),
        ];
        for (from, to) in steps.iter().take(step) {
            fs::rename(from, to).unwrap();
        }
        if step == 6 {
            // While it was undone
            fs::rename(path.join("b"), folder.join("1")).unwrap();
        }

        let error = Zarr::open(&path).err().unwrap().to_string();
        assert!(error.contains("was interrupted"), "{error}");
        let store = Zarr::open_rw(&path).unwrap();
        let list = |name: &str| {
            let mut names = store.open_group(name).unwrap().list().unwrap();
            names.sort();
            names
        };
        assert_eq!(list("a"), ["index", "new"]);
        assert_eq!(list("b"), ["new"]);
        let files = fs::read_dir(&path).unwrap().flatten();
        assert!(
            !files
                .into_iter()
                .any(|x| is_draft(x.file_name().to_str().unwrap()))
        );
    }
}
