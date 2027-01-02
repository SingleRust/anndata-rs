use super::{space::check_free_space, *};
use crate::journal::{PAGE, PAGE_BYTES, to_usize};
use hdf5::file::LibraryVersion::{Earliest, V18, V110};
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::{
    cell::RefCell,
    fs::{self, OpenOptions},
    os::unix::fs::{FileExt, MetadataExt},
    path::PathBuf,
};

type Write<'a> = Option<(u64, &'a [u8])>;
type Hook = Box<dyn FnMut(&Path, Write) -> io::Result<()>>;

thread_local! {
    static HOOK: RefCell<Option<Hook>> = const { RefCell::new(None) };
}

pub(crate) fn before_change(path: &Path, write: Write) -> io::Result<()> {
    HOOK.with_borrow_mut(|hook| hook.as_mut().map_or(Ok(()), |x| x(path, write)))
}

/// Run `change`, and return copies of the folder of `path` as they would be if the program
/// was killed before or during any change on the disk.
pub(crate) fn stop_everywhere(
    path: &Path,
    change: impl FnOnce(),
) -> (tempfile::TempDir, Vec<PathBuf>) {
    let copies = tempfile::tempdir().unwrap();
    let source = path.parent().unwrap().to_owned();
    let to = copies.path().to_owned();
    let n_copies = std::rc::Rc::new(RefCell::new(0));
    let count = n_copies.clone();
    let hook = move |file: &Path, write: Write| {
        let copy = |written: usize| {
            let mut n = count.borrow_mut();
            let to = to.join(n.to_string());
            *n += 1;
            fs::create_dir(&to).unwrap();
            for x in fs::read_dir(&source).unwrap() {
                let x = x.unwrap();
                fs::copy(x.path(), to.join(x.file_name())).unwrap();
            }
            if written > 0
                && let Some((start, data)) = write
            {
                let file = to.join(file.file_name().unwrap());
                let file = OpenOptions::new().write(true).open(file).unwrap();
                file.write_all_at(&data[..written], start).unwrap();
            }
        };
        copy(0);
        if let Some((start, data)) = write {
            // Writes are only interrupted between pages
            let first = PAGE - to_usize(start % PAGE_BYTES);
            let ends = (first..data.len()).step_by(PAGE).collect::<Vec<_>>();
            let last = ends.len().saturating_sub(1);
            for (i, end) in ends.into_iter().enumerate() {
                if i < 3 || i == last {
                    copy(end);
                }
            }
        }
        Ok(())
    };
    HOOK.set(Some(Box::new(hook)));
    change();
    HOOK.set(None);
    let n = *n_copies.borrow();
    let paths = (0..n).map(|i| {
        let folder = copies.path().join(i.to_string());
        folder.join(path.file_name().unwrap())
    });
    let paths = paths.collect();
    (copies, paths)
}

/// Run `work`, in which change `n` on the disk fails, and all later ones if `is_lasting`.
/// Returns whether there were so many.
pub(crate) fn fail_at(n: usize, is_lasting: bool, work: impl FnOnce()) -> bool {
    let count = std::rc::Rc::new(RefCell::new(0));
    let counter = count.clone();
    let hook = move |_: &Path, _: Write| {
        let mut count = counter.borrow_mut();
        *count += 1;
        let is_failing = *count == n + 1 || (is_lasting && *count > n);
        if is_failing {
            return Err(io::Error::from_raw_os_error(libc::ENOSPC));
        }
        Ok(())
    };
    HOOK.set(Some(Box::new(hook)));
    work();
    HOOK.set(None);
    let count = *count.borrow();
    count > n
}

/// The same changes with this driver and the standard one, reading in between.
#[test]
fn test_same_as_standard() {
    let dir = tempfile::tempdir().unwrap();
    let paths = [dir.path().join("a.h5"), dir.path().join("b.h5")];
    let mut rng = StdRng::seed_from_u64(1);
    let open_both = |mode: &Mode| {
        let standard = match mode {
            Mode::Create => H5File::create(&paths[1]),
            Mode::Read => H5File::open(&paths[1]),
            _ => H5File::open_rw(&paths[1]),
        };
        [open(&paths[0], mode).unwrap(), standard.unwrap()]
    };
    let mut files = open_both(&Mode::Create);
    assert!(is_used_for(&files[0]) && !is_used_for(&files[1]));
    for step in 0..600 {
        let name = format!("{}", rng.gen_range(0..12));
        let kind = rng.gen_range(0..10);
        let n = rng.gen_range(0..[10, 10_000][usize::from(kind < 3)]);
        for file in &files {
            if kind < 7 && file.link_exists(&name) {
                file.unlink(&name).unwrap();
            }
            match kind {
                0..5 => {
                    let data = (0..n).map(|x| x * step).collect::<Vec<i32>>();
                    let new = file.new_dataset_builder().with_data(&data);
                    let new = if kind == 0 { new.deflate(1) } else { new };
                    let new = new.create(name.as_str()).unwrap();
                    let text = "text ".repeat(data.len() % 50);
                    let text = text.parse::<hdf5::types::VarLenUnicode>().unwrap();
                    let text = [text];
                    let attribute = new.new_attr_builder().with_data(&text);
                    attribute.create("attribute").unwrap();
                }
                5 => drop(file.create_group(&name).unwrap()),
                7 => file.flush().unwrap(),
                _ => {}
            }
        }
        if kind == 9 && step % 5 == 0 {
            drop(files);
            files = open_both(&Mode::Write);
        }
        if kind == 8 {
            check_same(&files);
        }
    }
    check_same(&files);
    drop(files);
    check_same(&open_both(&Mode::Read));
    let standard = paths.each_ref().map(|x| H5File::open(x).unwrap());
    check_same(&standard);
    let bytes = paths.map(|x| fs::read(x).unwrap());
    assert_eq!(bytes[0].len(), bytes[1].len());
}

fn check_same(files: &[H5File; 2]) {
    let names = files[0].member_names().unwrap();
    assert_eq!(names, files[1].member_names().unwrap());
    for name in names {
        let read = |file: &H5File| {
            let data = file.dataset(&name).ok()?;
            let attribute = data.attr("attribute").unwrap();
            let attribute = attribute.read_raw::<hdf5::types::VarLenUnicode>().unwrap();
            Some((data.read_raw::<i32>().unwrap(), attribute[0].to_string()))
        };
        assert!(read(&files[0]) == read(&files[1]), "{name}");
    }
}

/// Old and new formats of HDF5, which order their changes differently.
#[test]
fn test_stop_everywhere() {
    for versions in [(Earliest, V18), (V18, V18), (V110, V110)] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.h5");
        let file = H5File::with_options()
            .with_fapl(|x| x.libver_bounds(versions.0, versions.1))
            .create(&path)
            .unwrap();
        let add = |file: &H5File, name: &str, value: i32, n: usize| {
            let data = vec![value; n];
            let new = file.new_dataset_builder().with_data(&data);
            let new = new.create(name).unwrap();
            let text = "long ".repeat(300).parse::<hdf5::types::VarLenUnicode>();
            let text = [text.unwrap()];
            let text = new.new_attr_builder().with_data(&text);
            text.create("text").unwrap();
        };
        for i in 0..5 {
            add(&file, &format!("old {i}"), i, 2_000);
        }
        file.close().unwrap();

        let (copies, paths) = stop_everywhere(&path, || {
            let file = open(&path, &Mode::Write).unwrap();
            for i in 5..40 {
                add(&file, &format!("a longer name {i}"), i, 10);
            }
            file.unlink("old 3").unwrap();
            file.close().unwrap();
        });
        assert!(paths.len() > 10);
        let mut n_new = 0;
        for path in &paths {
            let file = open(path, &Mode::Write).unwrap();
            let mut names = file.member_names().unwrap();
            names.sort();
            let is_new = names.len() == 39;
            n_new += usize::from(is_new);
            assert!(is_new || names.len() == 5, "{names:?}");
            assert_eq!(file.link_exists("old 3"), !is_new);
            for name in &names {
                let data = file.dataset(name).unwrap();
                let i = name.split(' ').next_back().unwrap().parse::<i32>().unwrap();
                assert!(data.read_raw::<i32>().unwrap().iter().all(|x| *x == i));
                let text = data.attr("text").unwrap();
                let text = text.read_raw::<hdf5::types::VarLenUnicode>().unwrap();
                assert_eq!(text[0].len(), 1_500);
            }
            file.close().unwrap();
            assert_eq!(fs::read_dir(path.parent().unwrap()).unwrap().count(), 1);
        }
        assert!(n_new > 0 && n_new < paths.len());
        drop(copies);
    }
}

/// Each change on the disk can fail. The next flush tries it again.
#[test]
fn test_fail_everywhere() {
    let add = |file: &H5File, kind: &str, i: i32, n: usize| {
        let data = vec![i; n];
        let data = file.new_dataset_builder().with_data(&data);
        let data = data.create(format!("{kind} {i}").as_str()).unwrap();
        let text = [kind.parse::<hdf5::types::VarLenUnicode>().unwrap()];
        let data = data.new_attr_builder().with_data(&text);
        data.create("text").unwrap();
    };
    for (is_lasting, start) in [(false, 0), (true, 0), (false, 512), (false, 2048)] {
        for n in 0.. {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("x.h5");
            let file = H5File::with_options()
                .with_fcpl(|x| x.userblock(start))
                .create(&path)
                .unwrap();
            (0..30).for_each(|i| add(&file, "old", i, 3_000));
            file.close().unwrap();

            let file = open(&path, &Mode::Write).unwrap();
            assert!(is_used_for(&file));
            let mut result = Ok(());
            let is_failing = fail_at(n, is_lasting, || {
                // Their space is only used after the flush
                (0..10).for_each(|i| add(&file, "new", i, 500));
                (0..10).for_each(|i| file.unlink(&format!("old {i}")).unwrap());
                result = flush(&file);
            });
            assert!(result.is_ok() || is_failing);
            if is_lasting {
                // Also while it is closed. Then it has the old data, or can be finished
                let mut closed = Ok(());
                let was_ok = result.is_ok();
                fail_at(0, true, || closed = close(file));
                assert!(was_ok || closed.is_err());
            } else {
                flush(&file).unwrap();
                close(file).unwrap();
            }
            let file = open(&path, &Mode::Write).unwrap();
            let names = file.member_names().unwrap();
            let is_new = names.iter().any(|x| x == "new 0");
            assert!(is_new || is_lasting);
            for name in &names {
                let (kind, i) = name.split_once(' ').unwrap();
                let data = file.dataset(name).unwrap();
                let values = data.read_raw::<i32>().unwrap();
                assert!(values.iter().all(|x| x.to_string() == i), "{name}");
                let text = data.attr("text").unwrap().read_raw();
                let text: Vec<hdf5::types::VarLenUnicode> = text.unwrap();
                assert_eq!(text[0].as_str(), kind);
            }
            assert_eq!(names.len(), 30);
            close(file).unwrap();
            H5File::open(&path).unwrap().close().unwrap();
            assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
            if !is_failing {
                assert!(n > 5);
                break;
            }
        }
    }
}

#[test]
fn test_reserve() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a.h5");
    let file = open(&path, &Mode::Create).unwrap();
    file.flush().unwrap();
    let size = fs::metadata(&path).unwrap().len();
    reserve(&file, 1 << 20).unwrap();
    let end = with(&file, |x| x.reserved).unwrap();
    assert!(end > 1 << 20);
    // Enough is left
    reserve(&file, 1 << 10).unwrap();
    assert_eq!(with(&file, |x| x.reserved).unwrap(), end);

    // More than any disk has
    let error = reserve(&file, 1 << 60).unwrap_err();
    assert!(error.to_string().contains("cannot write"), "{error}");
    assert_eq!(with(&file, |x| x.reserved).unwrap(), end);
    with(&file, |x| {
        assert!(check_free_space(&x.file, 1 << 60).is_err());
        assert!(check_free_space(&x.file, size).is_ok());
    });

    // The size stays the same, and the unused space is freed
    assert_eq!(fs::metadata(&path).unwrap().len(), size);
    file.close().unwrap();
    let metadata = fs::metadata(&path).unwrap();
    assert_eq!(metadata.len(), size);
    assert!(metadata.blocks() * 512 < 1 << 16, "{}", metadata.blocks());
    assert!(H5File::open(&path).is_ok());
}
