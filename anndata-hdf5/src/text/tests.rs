use super::super::{H5, H5File};
use super::*;
use anndata::backend::{AttributeOp, Backend, DraftOp, GroupOp, Replacement, StoreOp, WriteConfig};
use ndarray::{Array1, Array2, s};

fn strings(n: usize) -> Array1<String> {
    let one = |i: usize| match i % 5 {
        0 => String::new(),
        1 => "é".repeat(i % 300),
        _ => format!("name {i}"),
    };
    (0..n).map(one).collect()
}

fn n_postponed(file: &H5File) -> usize {
    file.state.postponed().unwrap().len()
}

fn commit(draft: super::super::H5Draft) {
    let change = Replacement {
        name: "0".into(),
        target: "x".into(),
        keep: None,
    };
    draft.commit(&[change]).unwrap();
}

/// Written once by the commit, unless something needs the strings before.
#[test]
fn test_drafts() {
    let dir = tempfile::tempdir().unwrap();
    let all = strings(5_000);
    let config = WriteConfig {
        compression: None,
        block_size: Some(1_000.into()),
    };
    for case in ["commit", "read", "cut", "delete", "few"] {
        let file = H5::new(dir.path().join(format!("{case}.h5"))).unwrap();
        file.new_array_dataset("x", strings(200).into(), config.clone())
            .unwrap();
        let draft = file.new_draft(None).unwrap();
        let group = draft.group().new_group("0").unwrap();
        let aside = H5File {
            file: group.group.file().unwrap(),
            state: group.state.clone(),
        };
        let mut new = group
            .new_empty_dataset::<String>("a", &6_000.into(), config.clone())
            .unwrap();
        for rows in [0..1_700, 1_700..4_990, 4_990..5_000] {
            let part = all.slice(s![rows.clone()]);
            let rows = SelectInfoElem::from(rows);
            new.write_array_slice(part.into(), &[rows]).unwrap();
        }
        assert_eq!(n_postponed(&aside), 3);
        new.reshape(&5_000.into()).unwrap();
        assert_eq!(n_postponed(&aside), 3);
        let mut expected = all.clone();
        match case {
            "read" => {
                let read = new.read_array::<String, ndarray::Ix1>().unwrap();
                assert_eq!(read, all);
                assert_eq!(n_postponed(&aside), 0);
            }
            "cut" => {
                new.reshape(&4_000.into()).unwrap();
                assert_eq!(n_postponed(&aside), 0);
                new.reshape(&5_000.into()).unwrap();
                expected.slice_mut(s![4_000..]).fill(String::new());
            }
            "delete" => {
                drop(new);
                group.delete("a").unwrap();
                expected = strings(300);
                new = group
                    .new_array_dataset("a", expected.view().into(), config.clone())
                    .unwrap();
                assert_eq!(n_postponed(&aside), 1);
            }
            "few" => {
                // Over strings that are not in the dataset yet
                let one = Array1::from_elem(1, "new".to_owned());
                let rows = SelectInfoElem::from(2_000..2_001);
                new.write_array_slice(one.view().into(), &[rows]).unwrap();
                expected[2_000] = "new".to_owned();
            }
            _ => {}
        }
        new.new_attr("key", 1).unwrap();
        drop((new, group, aside));
        commit(draft);
        let new = file.open_dataset("x/a").unwrap();
        let read = new.read_array::<String, ndarray::Ix1>().unwrap();
        assert!(read == expected, "{case}");
        assert_eq!(new.get_attr::<i64>("key").unwrap(), 1);
        assert_eq!(file.file.member_names().unwrap(), ["x"]);
    }
}

#[test]
fn test_shapes_and_errors() {
    let dir = tempfile::tempdir().unwrap();
    let file = H5::new(dir.path().join("x.h5")).unwrap();
    let config = WriteConfig {
        compression: None,
        block_size: Some((7, 3).into()),
    };
    file.new_scalar_dataset("x", &1).unwrap();
    let table: Array2<String> = strings(400).into_shape_with_order((100, 4)).unwrap();
    let draft = file.new_draft(None).unwrap();
    let group = draft.group();
    drop(
        group
            .new_array_dataset("0", table.view().into(), config.clone())
            .unwrap(),
    );
    commit(draft);
    let read = file.open_dataset("x").unwrap();
    let read = read.read_array::<String, ndarray::Ix2>().unwrap();
    assert_eq!(read, table);

    let mut bad = table.clone();
    bad[[50, 1]] = "a\0b".to_owned();
    let draft = file.new_draft(None).unwrap();
    for group in [draft.group(), &file.open_group("/").unwrap()] {
        let result = group.new_array_dataset("bad", bad.view().into(), config.clone());
        assert!(result.err().unwrap().to_string().contains("cannot store"));
    }
}
