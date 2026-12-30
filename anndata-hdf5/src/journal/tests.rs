use super::*;
use crate::driver::tests::stop_everywhere;
use anndata::backend::is_draft_name;
use std::os::unix::fs::PermissionsExt;

fn example(dir: &Path) -> (PathBuf, Places, Journal) {
    let path = dir.join("x.h5");
    let mut old = vec![1; 10 * PAGE];
    old[..8].copy_from_slice(HDF5_SIGNATURE);
    fs::write(&path, old).unwrap();
    let file = File::open(&path).unwrap();
    // One that stays the same, and one after the end
    let pages = [1_u8, 2, 5, 6, 9, 10].map(|x| {
        let value = if x == 6 { 1 } else { x + 10 };
        (x.into(), Box::new([value; PAGE]))
    });
    let length = 9 * PAGE_BYTES + 100;
    let read = |start, buffer: &mut [u8]| read_at(&file, start, buffer);
    let journal = Journal::new(&pages.into(), length, None, read).unwrap();
    assert_eq!(journal.numbers, [0, 1, 2, 5, 9]);
    assert!(journal.is_needed());
    let places = Places {
        paths: [sibling(&path, NAME), dir.join("other")],
        mode: 0o664,
    };
    (path, places, journal)
}

fn open_std(path: &Path) -> File {
    let file = OpenOptions::new().read(true).write(true).open(path);
    file.unwrap()
}

fn assert_finished(path: &Path) {
    let bytes = fs::read(path).unwrap();
    assert!(bytes.starts_with(HDF5_SIGNATURE));
    for (i, page) in (0..9).zip(bytes.chunks(PAGE)) {
        let expected = if [1, 2, 5].contains(&i) { i + 10 } else { 1 };
        assert!(page[8..].iter().all(|x| *x == expected));
    }
    // Not after the end
    assert_eq!(bytes[9 * PAGE + 99..9 * PAGE + 101], [19, 1]);
}

#[test]
fn test_journal_format() {
    let dir = tempfile::tempdir().unwrap();
    let (path, _, journal) = example(dir.path());
    let (pages, end) = journal.to_bytes();
    assert_eq!(pages.as_ptr().addr() % PAGE, 0);
    let bytes = [pages, &end].concat();
    let journal = Journal::parse(&bytes).unwrap();
    assert!(is_draft_name(&journal.owner));
    // Any damage is noticed, and nothing panics
    let ends = bytes.len() - end.len()..bytes.len();
    for n in (0..bytes.len()).step_by(97).chain(ends) {
        assert!(Journal::parse(&bytes[..n]).is_none());
        let mut changed = bytes.clone();
        changed[n] ^= 1;
        assert!(Journal::parse(&changed).is_none(), "{n}");
    }
    assert!(Journal::parse(&[&bytes[..], &[0]].concat()).is_none());
    for sizes in [[u64::MAX; 3], [1 << 52, 1 << 52, 1], [0; 3], [1, 0, 0]] {
        let end: Vec<_> = sizes.iter().flat_map(|x| x.to_le_bytes()).collect();
        let sum = checksum(&[], &end).to_le_bytes();
        let foreign = [&end[..], &sum, SIGNATURE].concat();
        assert!(Journal::parse(&foreign).is_none());
    }

    for is_saved in [false, true] {
        journal.apply(&open_std(&path), &path, is_saved).unwrap();
        assert_finished(&path);
    }
}

/// Only a flush that was started is finished.
#[test]
fn test_finish_journal() {
    // 6: the journal of another flush
    for n_done in 0..=6 {
        let dir = tempfile::tempdir().unwrap();
        let (path, places, journal) = example(dir.path());
        let journal_path = &places.paths[0];
        journal.save(&places, false).unwrap();
        let (copies, paths) = stop_everywhere(&path, || {
            journal.apply(&open_std(&path), &path, true).unwrap();
        });
        // The first, before each neighbor, and the first again
        assert!(paths.len() >= 5);
        if n_done < paths.len() {
            fs::copy(&paths[n_done], &path).unwrap();
        }
        drop(copies);
        let is_foreign = n_done == 6;
        if is_foreign {
            let start = [&UNFINISHED[..], b"1234"].concat();
            open_std(&path).write_all_at(&start, 0).unwrap();
        }
        let before = fs::read(&path).unwrap();
        let is_partial = before.starts_with(&journal.id());

        let file = open_std(&path);
        let result = finish(&file, &path, &places, false, false);
        assert_eq!(result.is_err(), is_partial || is_foreign, "{n_done}");
        if let Err(error) = result {
            let expected = if is_foreign {
                "is gone"
            } else {
                "Open it once"
            };
            assert!(error.to_string().contains(expected), "{error}");
        }
        assert!(journal_path.exists());
        // Another program has it open
        let other = File::open(&path).unwrap();
        let lock = FileLock::new(&other, false).unwrap().unwrap();
        assert!(FileLock::new(&file, true).unwrap().is_none());
        finish(&file, &path, &places, true, false).unwrap();
        assert!(journal_path.exists());
        drop(lock);
        let result = finish(&file, &path, &places, true, false);
        assert_eq!(result.is_err(), is_foreign);
        assert_eq!(journal_path.exists(), is_foreign);
        if is_partial {
            assert_finished(&path);
        } else {
            assert!(fs::read(&path).unwrap() == before);
        }
    }
}

/// Its other name, or a new one.
#[test]
fn test_journal_of_other_name() {
    let dir = tempfile::tempdir().unwrap();
    let (path, places, journal) = example(dir.path());
    journal.save(&places, false).unwrap();
    let file = open_std(&path);
    file.write_all_at(&journal.id(), 0).unwrap();
    let new = dir.path().join("new.h5");
    fs::rename(&path, &new).unwrap();
    let new_places = Places::new(&new, &file.metadata().unwrap());
    finish(&file, &new, &new_places, true, false).unwrap();
    assert_finished(&new);
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
}

#[test]
fn test_journal_places() {
    let dir = tempfile::tempdir().unwrap();
    let (path, mut places, journal) = example(dir.path());
    let usual = places.paths[0].clone();
    places.paths[0] = dir.path().join("missing").join("journal");
    journal.save(&places, false).unwrap();
    let other = places.paths[1].clone();
    let mode = |x: &Path| fs::metadata(x).unwrap().mode() & 0o777;
    assert_eq!(mode(&other), 0o600);
    places.paths[1] = places.paths[0].clone();
    assert!(journal.save(&places, false).is_err());
    // Like the file
    fs::set_permissions(&path, PermissionsExt::from_mode(0o600)).unwrap();
    places = Places::new(&path, &fs::metadata(&path).unwrap());
    assert_eq!(places.paths[0], usual);
    journal.save(&places, false).unwrap();
    assert_eq!(mode(&usual), 0o600);

    // Not through links, and only files
    fs::remove_file(&usual).unwrap();
    std::os::unix::fs::symlink(&other, &usual).unwrap();
    assert!(load(&usual).is_none() && load(&other).is_some());
    fs::remove_file(&usual).unwrap();
    let name = std::ffi::CString::new(usual.to_str().unwrap()).unwrap();
    // SAFETY: valid string.
    assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
    assert!(load(&usual).is_none());
}
