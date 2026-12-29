//! Changes are prepared as drafts, so the old data stays until they are complete.
//!
//! - Usually a draft is a file next to the real one. On a commit, its data moves into the space of
//!   the old data: written to the same file, each change would make it larger.
//! - What replaces a small element is written to the file itself, to a group without a link. This
//!   is faster, and only the space of the old element is lost.
//!
//! Each flush writes everything or nothing, see [`driver`](crate::driver). A commit of another
//! file needs two of them. If the program is killed in between, the next one that opens the file
//! finishes the commit: [`MARK`] in the file has the name of the draft, which has all new data.

use super::{FileState, H5, H5File, H5Group, OBJECT_BYTES, flush, open_group, text};
#[cfg(unix)]
use super::{driver, journal::in_temp};
use anndata::backend::{
    DraftOp, Replacement, is_draft_name, new_draft_name, remove_abandoned, sibling,
};
use anyhow::{Context, Result, ensure};
use hdf5::{
    File, Group, Location, from_id,
    types::{TypeDescriptor, VarLenUnicode},
};
use hdf5_sys::{
    h5l::H5Lmove,
    h5o::{H5Ocopy, H5Olink, H5Oopen},
    h5p::H5P_DEFAULT,
};
use log::warn;
use std::{
    ffi::CString,
    path::{Path, PathBuf},
};

/// Attribute of the root group during a commit. In the draft: its changes.
const MARK: &str = "anndata-rs-unfinished-change";
/// Elements up to this size are small.
const SMALL_BYTES: u64 = 1 << 16;
const SMALL_STRINGS: usize = 1 << 6;

pub struct H5Draft {
    // Closed before the file is deleted
    group: H5Group,
    /// `None`: the group is in the target.
    side: Option<SideFile>,
    target: H5File,
}

struct SideFile {
    file: H5File,
    path: Remove,
}

/// Deletes the file on drop.
struct Remove {
    path: PathBuf,
    is_needed: bool,
}

impl Drop for Remove {
    fn drop(&mut self) {
        if !self.is_needed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

impl H5Draft {
    pub(super) fn new(target: &H5File) -> Result<Self> {
        target.state.is_first_draft();
        let places = draft_places(target)?;
        for x in &places {
            remove_abandoned(x);
        }
        let name = new_draft_name();
        let mut paths = places.iter().map(|x| sibling(x, &name));
        let path = paths.next().context("no place for drafts")?;
        let (path, file) = match (create(&path), paths.next()) {
            (Ok(file), _) => (path, file),
            // Folders can be read-only
            (Err(error), Some(path)) => {
                let file = create(&path).map_err(|_| error);
                (path, file.context("cannot write next to the file")?)
            }
            (Err(error), None) => return Err(error),
        };
        let path = Remove {
            path,
            is_needed: false,
        };
        let file = H5File::new(file);
        file.state.set_draft();
        Ok(Self {
            group: open_group(&file.file, &file.state, "/")?,
            side: Some(SideFile { file, path }),
            target: target.clone(),
        })
    }

    pub(super) fn new_inside(target: &H5File) -> Result<Self> {
        let state = &target.state;
        if state.is_first_draft() {
            draft_places(target)?
                .iter()
                .for_each(|x| remove_abandoned(x));
        }
        state.reserve(&target.file, OBJECT_BYTES)?;
        let _change = state.change();
        let group = hidden_group(&target.file)?;
        Ok(Self {
            group: H5Group::new(group, state),
            side: None,
            target: target.clone(),
        })
    }
}

/// Paths that drafts are a [`sibling`] of.
fn draft_places(target: &H5File) -> Result<Vec<PathBuf>> {
    let path = PathBuf::from(target.file.filename());
    #[cfg(unix)]
    let in_temp = Some(in_temp(&std::fs::metadata(&path)?));
    #[cfg(not(unix))]
    let in_temp = None;
    Ok([path].into_iter().chain(in_temp).collect())
}

/// A file for a draft.
fn create(path: &Path) -> Result<File> {
    #[cfg(unix)]
    return driver::open(path, &driver::Mode::CreateTemporary);
    #[cfg(not(unix))]
    Ok(File::create_excl(path)?)
}

/// Whether flushes write everything or nothing.
fn is_atomic(file: &File) -> bool {
    #[cfg(unix)]
    return driver::is_used_for(file);
    #[cfg(not(unix))]
    false
}

/// Whether an element can be replaced within the file.
pub(super) fn is_inside(file: &File, path: &str) -> bool {
    is_atomic(file) && is_small(file, path)
}

/// Whether little is lost if the space of this dataset is not used again.
fn is_small(file: &File, path: &str) -> bool {
    let bytes = || -> Result<u64> {
        let dataset = file.dataset(path)?;
        let stored = dataset.storage_size();
        let dtype = dataset.dtype()?.to_descriptor()?;
        let is_text = matches!(
            dtype,
            TypeDescriptor::VarLenUnicode | TypeDescriptor::VarLenAscii
        );
        if !is_text {
            return Ok(stored);
        }
        ensure!(dataset.size() <= SMALL_STRINGS, "many strings");
        // `H5Dvlen_get_buf_size` crashes if there is only one
        let strings = dataset.read_raw::<VarLenUnicode>()?;
        Ok(stored + strings.iter().map(|x| x.len() as u64).sum::<u64>())
    };
    bytes().is_ok_and(|x| x <= SMALL_BYTES)
}

impl DraftOp<H5> for H5Draft {
    fn group(&self) -> &H5Group {
        &self.group
    }

    fn commit(self, changes: &[Replacement]) -> Result<()> {
        for x in changes {
            ensure!(
                self.group.group.link_exists(&x.name),
                "nothing to write to {}",
                x.target
            );
        }
        match self.side {
            Some(side) => side.commit(changes, &self.target),
            None => commit_inside(&self.group.group, changes, &self.target),
        }
    }
}

impl SideFile {
    fn commit(mut self, changes: &[Replacement], target: &H5File) -> Result<()> {
        let (from, to, state) = (&self.file.file, &target.file, &target.state);
        set_mark(from, &Replacement::to_json(changes)?)?;
        flush(from)?;
        let _commit = state.lock_commits();
        repeat_failed(to, state)?;
        state.reserve(to, from.size() + text::copied_bytes(from)?)?;

        let _change = state.change();
        let name = self.path.path.file_name().unwrap_or_default();
        self.path.is_needed = true;
        state.set_failed(Some(self.path.path.clone()));
        set_mark(to, name.to_str().context("non-UTF-8 path")?.as_bytes())?;
        if !is_atomic(to) {
            flush(to)?;
        }
        apply(from, to, state, changes).with_context(|| {
            let path = self.path.path.display();
            format!("the change is incomplete, opening the file again finishes it from {path}")
        })?;
        state.set_failed(None);
        self.path.is_needed = false;
        Ok(())
    }
}

/// `hidden` is a group without a link in the same file.
fn commit_inside(hidden: &Group, changes: &[Replacement], target: &H5File) -> Result<()> {
    let (to, state) = (&target.file, &target.state);
    let _commit = state.lock_commits();
    repeat_failed(to, state)?;
    state.reserve(to, OBJECT_BYTES)?;
    let _change = state.change();
    // Open objects are only deleted when they are closed
    let mut old = Vec::new();
    for x in changes {
        ensure!(x.keep.is_none(), "cannot keep a part of {}", x.target);
        if exists(to, &x.target) {
            old.push(open_object(to, &x.target)?);
            state.delete(|| to.unlink(&x.target))?;
            if let Err(error) = move_link(hidden, &x.name, to, &x.target) {
                add_link(&old[old.len() - 1], to, &x.target)?;
                return Err(error);
            }
        } else {
            move_link(hidden, &x.name, to, &x.target)?;
        }
    }
    flush(to)
}

/// Finish the commit of a killed program.
pub(super) fn finish(file: &File, state: &FileState) -> Result<()> {
    if get_mark(file)?.is_none() {
        return Ok(());
    }
    // Can be a commit of another thread
    let _commit = state.lock_commits();
    let Some(name) = get_mark(file)? else {
        return Ok(());
    };
    finish_marked(file, state, &name)
}

/// Finish a commit of this program that failed. Otherwise the next one would replace its mark, or
/// it would undo a later change when the file is opened.
pub(super) fn finish_failed(location: &Location, state: &FileState) -> Result<()> {
    if state.failed().is_none() {
        return Ok(());
    }
    let _commit = state.lock_commits();
    repeat_failed(&location.file()?, state)
}

/// During another commit.
fn repeat_failed(file: &File, state: &FileState) -> Result<()> {
    let Some(draft) = state.failed() else {
        return Ok(());
    };
    if let Some(name) = get_mark(file)? {
        return finish_marked(file, state, &name);
    }
    // Only the last flush failed
    flush(file)?;
    state.set_failed(None);
    let _ = std::fs::remove_file(draft);
    Ok(())
}

/// `name`: of the draft.
fn finish_marked(file: &File, state: &FileState, name: &[u8]) -> Result<()> {
    let path = PathBuf::from(file.filename());
    let name = String::from_utf8_lossy(name);
    let Some(draft) = find_draft(&path, &name) else {
        warn!(
            "data of {} can be missing: a change was interrupted, and {name} with the new data is \
             gone",
            path.display(),
        );
        state.set_failed(None);
        return Ok(());
    };
    ensure!(
        state.is_writable(),
        "a change of {} was interrupted. Open it once for writing to finish it from {}",
        path.display(),
        draft.display()
    );
    let mut draft = Remove {
        path: draft,
        is_needed: true,
    };
    let finish = || {
        let from = File::open(&draft.path)?;
        let changes = get_mark(&from)?.context("no list of changes")?;
        let bytes = from.size() + text::copied_bytes(&from)?;
        state.reserve(file, bytes)?;
        let _change = state.change();
        let changes = Replacement::from_json(&changes)?;
        apply(&from, file, state, &changes)
    };
    finish().with_context(|| {
        let draft = draft.path.display();
        format!(
            "cannot finish the interrupted change of {} from {draft}",
            path.display()
        )
    })?;
    state.set_failed(None);
    draft.is_needed = false;
    Ok(())
}

/// Files can come from others, so only names of drafts are valid.
fn find_draft(path: &Path, name: &str) -> Option<PathBuf> {
    let is_valid = Path::new(name).file_name()? == name && is_draft_name(name);
    let paths = [path.with_file_name(name), std::env::temp_dir().join(name)];
    paths.into_iter().find(|x| is_valid && x.is_file())
}

/// `to` has a mark. Can be repeated after a flush or an error.
fn apply(from: &File, to: &File, state: &FileState, changes: &[Replacement]) -> Result<()> {
    let kept = |i| format!("{i}.kept");
    let child = |x: &Replacement, name: &str| format!("{}/{name}", x.target);
    for (i, x) in changes.iter().enumerate() {
        if !exists(to, &x.target) {
            continue;
        }
        if let Some(keep) = &x.keep
            && !to.link_exists(&kept(i))
        {
            to.relink(&child(x, keep), &kept(i))?;
        }
        state.delete(|| to.unlink(&x.target))?;
    }
    // Before the space of the old data is used
    flush(to)?;

    let hidden = hidden_group(to)?;
    for x in changes {
        copy(from, &x.name, &hidden)?;
        text::copy(from, &x.name, &hidden, state)?;
    }
    for (i, x) in changes.iter().enumerate() {
        move_link(&hidden, &x.name, to, &x.target)?;
        if let Some(keep) = &x.keep {
            to.relink(&kept(i), &child(x, keep))?;
        }
    }
    to.delete_attr(MARK)?;
    flush(to)
}

/// Move an element that is complete to where readers find it.
pub(super) fn adopt(to: &Group, state: &FileState, hidden: &Group, name: &str) -> Result<()> {
    finish_failed(to, state)?;
    state.reserve(to, OBJECT_BYTES)?;
    let _change = state.change();
    move_link(hidden, name, to, name)?;
    flush(to)
}

fn set_mark(file: &File, value: &[u8]) -> Result<()> {
    if get_mark(file)?.is_some() {
        file.delete_attr(MARK)?;
    }
    file.new_attr_builder().with_data(value).create(MARK)?;
    Ok(())
}

fn has_mark(file: &File) -> Result<bool> {
    let name = CString::new(MARK)?;
    let _guard = hdf5_sys::LOCK.lock();
    // SAFETY: open file, valid string.
    Ok(unsafe { hdf5_sys::h5a::H5Aexists(file.id(), name.as_ptr()) } > 0)
}

fn get_mark(file: &File) -> Result<Option<Vec<u8>>> {
    Ok(if has_mark(file)? {
        Some(file.attr(MARK)?.read_raw()?)
    } else {
        None
    })
}

/// `path` can have several parts.
fn exists(group: &Group, path: &str) -> bool {
    let ends = path.match_indices('/').map(|x| x.0).chain([path.len()]);
    ends.map(|end| &path[..end]).all(|x| group.link_exists(x))
}

/// Without a link, so nothing is left of what stays in it.
pub(super) fn hidden_group(file: &Group) -> Result<Group> {
    let _guard = hdf5_sys::LOCK.lock();
    // SAFETY: open file.
    let id = unsafe { hdf5_sys::h5g::H5Gcreate_anon(file.id(), H5P_DEFAULT, H5P_DEFAULT) };
    // SAFETY: a new id, which nothing else closes.
    Ok(unsafe { from_id(id) }?)
}

/// Compressed data stays as it is.
fn copy(from: &File, name: &str, to: &Group) -> Result<()> {
    let path = CString::new(name)?;
    let _guard = hdf5_sys::LOCK.lock();
    // SAFETY: open file and group, valid string.
    let status = unsafe {
        H5Ocopy(
            from.id(),
            path.as_ptr(),
            to.id(),
            path.as_ptr(),
            H5P_DEFAULT,
            H5P_DEFAULT,
        )
    };
    ensure!(status >= 0, "HDF5 cannot copy the new data");
    Ok(())
}

fn open_object(group: &Group, path: &str) -> Result<Location> {
    let name = CString::new(path)?;
    let _guard = hdf5_sys::LOCK.lock();
    // SAFETY: open group, valid string.
    let id = unsafe { H5Oopen(group.id(), name.as_ptr(), H5P_DEFAULT) };
    ensure!(id >= 0, "HDF5 cannot open {path}");
    // SAFETY: a new id, which nothing else closes.
    Ok(unsafe { from_id(id) }?)
}

fn add_link(object: &Location, to: &Group, path: &str) -> Result<()> {
    let name = CString::new(path)?;
    let _guard = hdf5_sys::LOCK.lock();
    // SAFETY: open object and group, valid string.
    let status = unsafe {
        H5Olink(
            object.id(),
            to.id(),
            name.as_ptr(),
            H5P_DEFAULT,
            H5P_DEFAULT,
        )
    };
    ensure!(status >= 0, "HDF5 cannot add {path}");
    Ok(())
}

fn move_link(from: &Group, name: &str, to: &Group, target: &str) -> Result<()> {
    let (name, path) = (CString::new(name)?, CString::new(target)?);
    let _guard = hdf5_sys::LOCK.lock();
    // SAFETY: open groups, valid strings.
    let status = unsafe {
        H5Lmove(
            from.id(),
            name.as_ptr(),
            to.id(),
            path.as_ptr(),
            H5P_DEFAULT,
            H5P_DEFAULT,
        )
    };
    ensure!(status >= 0, "HDF5 cannot add {target}");
    Ok(())
}

/// Files that are open here or in other programs must stay as they are.
pub(super) fn check_replaceable(path: &Path) -> Result<()> {
    let file = std::fs::OpenOptions::new().write(true).open(path);
    let file = file.with_context(|| format!("cannot replace {}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: open file. Closing it unlocks. HDF5 locks its files like this.
        let status = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        let is_locked =
            || std::io::Error::last_os_error().raw_os_error() == Some(libc::EWOULDBLOCK);
        ensure!(
            status == 0 || !is_locked(),
            "cannot replace {}: the file is open",
            path.display()
        );
    }
    drop(file);
    Ok(())
}
#[cfg(test)]
mod tests {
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
}
