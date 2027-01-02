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
mod tests;
