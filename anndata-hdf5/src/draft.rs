//! Drafts are files next to the real one. On a commit, the data moves into the space of the
//! old data: written to the same file, each change would make it larger.
//!
//! If the program is killed during a commit, the next one that opens the file finishes it:
//! the draft has all new data, and [`MARK`] in the file has its name.

use super::{FileState, H5, H5File, H5Group, OBJECT_BYTES, delete, open_group};
#[cfg(unix)]
use crate::repair::WrongLength;
use anndata::backend::{
    DraftOp, Replacement, is_abandoned, is_draft_name, list_drafts, new_draft_name,
    remove_abandoned, sibling,
};
use anyhow::{Context, Result, ensure};
use hdf5::{File, Group, Location, from_id};
use hdf5_sys::{
    h5ac::{H5AC__CURR_CACHE_CONFIG_VERSION, H5AC_cache_config_t},
    h5c::{H5C_cache_decr_mode, H5C_cache_flash_incr_mode, H5C_cache_incr_mode},
    h5f::{H5Fget_mdc_config, H5Fset_mdc_config},
    h5l::H5Lmove,
    h5o::{
        H5O_NATIVE_INFO_HDR, H5O_hdr_info_t, H5O_native_info_t, H5Ocopy, H5Odecr_refcount,
        H5Oflush, H5Oget_native_info, H5Oincr_refcount, H5Oopen,
    },
    h5p::H5P_DEFAULT,
};
use log::warn;
use std::{
    ffi::CString,
    mem::MaybeUninit,
    path::{Path, PathBuf},
};

/// Attribute of the root group during a commit. In the draft: its changes.
const MARK: &str = "anndata-rs-unfinished-change";

pub struct H5Draft {
    // Closed before the file is deleted
    group: H5Group,
    file: H5File,
    path: Remove,
    target: H5File,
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
        let path = PathBuf::from(target.file.filename());
        remove_abandoned(&path);
        let path = sibling(&path, &new_draft_name());
        debug_assert!(!is_abandoned(&path.to_string_lossy()));
        let (path, file) = match File::create_excl(&path) {
            Ok(file) => (path, file),
            Err(error) => {
                // Folders can be read-only
                let name = path.file_name().unwrap_or_default();
                let path = std::env::temp_dir().join(name);
                let file = File::create_excl(&path).map_err(|_| error);
                (path, file.context("cannot write next to the file")?)
            }
        };
        let path = Remove {
            path,
            is_needed: false,
        };
        let file = H5File::new(file);
        Ok(Self {
            group: open_group(&file.file, &file.state, "/")?,
            file,
            path,
            target: target.clone(),
        })
    }
}

impl DraftOp<H5> for H5Draft {
    fn group(&self) -> &H5Group {
        &self.group
    }

    fn commit(mut self, changes: &[Replacement]) -> Result<()> {
        let (from, to) = (&self.file.file, &self.target.file);
        let state = &self.target.state;
        for x in changes {
            ensure!(
                from.link_exists(&x.name),
                "nothing to write to {}",
                x.target
            );
        }
        set_mark(from, &Replacement::to_json(changes)?)?;
        from.flush()?;
        let _commit = state.lock_commits();
        state.reserve(to, from.size())?;

        let _change = state.change();
        let _metadata = HeldMetadata::new(to)?;
        make_room(to, state)?;
        for x in changes {
            if let Some(keep) = &x.keep
                && exists(to, &x.target)
            {
                make_link_room(&open_object(to, &format!("{}/{keep}", x.target))?)?;
            }
        }
        self.path.is_needed = true;
        let name = self.path.path.file_name().unwrap_or_default();
        set_mark(to, name.to_str().context("non-UTF-8 path")?.as_bytes())?;
        flush(to, state)?;
        apply(from, to, state, changes).with_context(|| {
            let path = self.path.path.display();
            format!("the change is incomplete, opening the file again finishes it from {path}")
        })?;
        self.path.is_needed = false;
        Ok(())
    }
}

/// Killed during a commit, HDF5 may not have written the length of the file.
#[cfg(unix)]
pub(super) fn repair_length(path: &Path) -> Result<()> {
    match WrongLength::find(path) {
        Some(file) if find_interrupted(path).is_some() => Ok(file.repair()?),
        _ => Ok(()),
    }
}

/// The file could not be opened.
pub(super) fn explain(path: &Path, is_writable: bool, error: hdf5::Error) -> anyhow::Error {
    let error = anyhow::Error::from(error);
    let Some(draft) = find_interrupted(path) else {
        return error;
    };
    let (path, draft) = (path.display(), draft.display());
    error.context(if is_writable {
        format!("a change of {path} was interrupted, which damaged it. The new data is in {draft}")
    } else {
        format!(
            "a change of {path} was interrupted. Open it once for writing to finish it from {draft}"
        )
    })
}

/// The draft of an interrupted commit, if the file itself cannot tell.
fn find_interrupted(path: &Path) -> Option<PathBuf> {
    let has_locks = !std::env::var("HDF5_USE_FILE_LOCKING").is_ok_and(|x| x == "FALSE" || x == "0");
    let has_changes = |x: &Path| File::open(x).is_ok_and(|x| matches!(get_mark(&x), Ok(Some(_))));
    let in_temp = std::env::temp_dir().join(path.file_name()?);
    let drafts = list_drafts(path).into_iter().chain(list_drafts(&in_temp));
    drafts
        .filter(|(_, name)| has_locks || is_abandoned(name))
        .map(|x| x.0)
        .find(|x| has_changes(x))
}

/// Finish the commit of a killed program.
pub(super) fn finish(file: &H5File) -> Result<()> {
    if get_mark(&file.file)?.is_none() {
        return Ok(());
    }
    // Can be a commit of another thread
    let _commit = file.state.lock_commits();
    let Some(name) = get_mark(&file.file)? else {
        return Ok(());
    };
    let path = PathBuf::from(file.file.filename());
    let Some(draft) = find_draft(&path, &String::from_utf8_lossy(&name)) else {
        warn!(
            "data of {} can be missing: a change was interrupted, and {} with the new data is gone",
            path.display(),
            String::from_utf8_lossy(&name)
        );
        return Ok(());
    };
    let is_writable = file.state.is_writable();
    ensure!(
        is_writable,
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
        file.state.reserve(&file.file, from.size())?;
        let _change = file.state.change();
        let _metadata = HeldMetadata::new(&file.file)?;
        let changes = Replacement::from_json(&changes)?;
        apply(&from, &file.file, &file.state, &changes)
    };
    finish().with_context(|| {
        let draft = draft.path.display();
        format!(
            "cannot finish the interrupted change of {} from {draft}",
            path.display()
        )
    })?;
    draft.is_needed = false;
    Ok(())
}

/// Files can come from others, so only names of drafts are valid.
fn find_draft(path: &Path, name: &str) -> Option<PathBuf> {
    let is_valid = Path::new(name).file_name()? == name && is_draft_name(name);
    let paths = [path.with_file_name(name), std::env::temp_dir().join(name)];
    paths.into_iter().find(|x| is_valid && x.is_file())
}

/// Can be repeated, wherever it was interrupted.
fn apply(from: &File, to: &File, state: &FileState, changes: &[Replacement]) -> Result<()> {
    let kept = |i| format!("{i}.kept");
    let child = |x: &Replacement, name: &str| format!("{}/{name}", x.target);
    let mut is_new = Vec::new();
    for (i, x) in changes.iter().enumerate() {
        is_new.push(!exists(to, &x.target));
        if is_new[i] {
            continue;
        }
        if let Some(keep) = &x.keep {
            if !to.link_exists(&kept(i)) {
                to.relink(&child(x, keep), &kept(i))?;
            } else if exists(to, &child(x, keep)) {
                // Killed during a flush: two links, but counted as one
                add_owner(&open_object(to, &kept(i))?)?;
            }
        }
        // All before the first copy, for the free space
        delete(to, state, &x.target)?;
    }
    // Before its space is used: readers would get a mix of old and new data
    flush(to, state)?;

    // HDF5 writes links and data in any order, so the links come later
    let hidden = hidden_group(to)?;
    for (x, is_new) in changes.iter().zip(is_new) {
        copy(from, &x.name, &hidden)?;
        make_link_room(&open_object(&hidden, &x.name)?)?;
        if let Some(keep) = &x.keep {
            let group = hidden.group(&x.name)?;
            group.link_soft("needs more space than other links", keep)?;
            group.unlink(keep)?;
        }
        if let (true, Some((parent, _))) = (is_new, x.target.rsplit_once('/')) {
            make_room(&to.group(parent)?, state)?;
        }
    }
    flush(to, state)?;

    let mut parents = Vec::new();
    for (i, x) in changes.iter().enumerate() {
        move_link(&hidden, &x.name, to, &x.target)?;
        if let Some(keep) = &x.keep {
            to.relink(&kept(i), &child(x, keep))?;
            // The link in the root group must be the last to go
            flush_object(&open_object(to, &x.target)?)?;
            parents.extend(x.target.rsplit_once('/').map(|x| x.0));
        }
    }
    for parent in parents {
        flush_object(&open_object(to, parent)?)?;
    }
    flush(to, state)?;
    to.delete_attr(MARK)?;
    flush(to, state)
}

/// A group or dataset.
fn open_object(group: &Group, path: &str) -> Result<Location> {
    let path = CString::new(path)?;
    let _guard = hdf5_sys::LOCK.lock();
    // SAFETY: open group, valid string.
    let id = unsafe { H5Oopen(group.id(), path.as_ptr(), H5P_DEFAULT) };
    // SAFETY: a new id, which nothing else closes.
    Ok(unsafe { from_id(id) }?)
}

fn add_owner(object: &Location) -> Result<()> {
    let _guard = hdf5_sys::LOCK.lock();
    // SAFETY: open object.
    let status = unsafe { H5Oincr_refcount(object.id()) };
    ensure!(status >= 0, "HDF5 cannot change a header");
    Ok(())
}

fn set_mark(file: &File, value: &[u8]) -> Result<()> {
    if get_mark(file)?.is_some() {
        file.delete_attr(MARK)?;
    }
    file.new_attr_builder().with_data(value).create(MARK)?;
    Ok(())
}

fn get_mark(file: &File) -> Result<Option<Vec<u8>>> {
    Ok(if has_attribute(file, MARK)? {
        Some(file.attr(MARK)?.read_raw()?)
    } else {
        None
    })
}

fn has_attribute(object: &Location, name: &str) -> Result<bool> {
    let name = CString::new(name)?;
    let _guard = hdf5_sys::LOCK.lock();
    // SAFETY: open object, valid string.
    Ok(unsafe { hdf5_sys::h5a::H5Aexists(object.id(), name.as_ptr()) } > 0)
}

/// While this exists, HDF5 writes metadata only on a flush. So the file stays readable if the
/// program is killed.
struct HeldMetadata<'a> {
    file: &'a File,
    old: H5AC_cache_config_t,
}

impl<'a> HeldMetadata<'a> {
    fn new(file: &'a File) -> Result<Self> {
        let mut old = H5AC_cache_config_t {
            version: H5AC__CURR_CACHE_CONFIG_VERSION,
            ..Default::default()
        };
        let _guard = hdf5_sys::LOCK.lock();
        // SAFETY: open file, valid pointer.
        let status = unsafe { H5Fget_mdc_config(file.id(), &raw mut old) };
        ensure!(status >= 0, "HDF5 cannot read its cache settings");
        let mut new = H5AC_cache_config_t {
            evictions_enabled: 0,
            set_initial_size: 0,
            incr_mode: H5C_cache_incr_mode::H5C_incr__off,
            flash_incr_mode: H5C_cache_flash_incr_mode::H5C_flash_incr__off,
            decr_mode: H5C_cache_decr_mode::H5C_decr__off,
            ..old
        };
        // SAFETY: as above.
        let status = unsafe { H5Fset_mdc_config(file.id(), &raw mut new) };
        ensure!(status >= 0, "HDF5 cannot change its cache settings");
        Ok(Self { file, old })
    }
}

impl Drop for HeldMetadata<'_> {
    fn drop(&mut self) {
        let _guard = hdf5_sys::LOCK.lock();
        // SAFETY: open file, valid pointer.
        unsafe { H5Fset_mdc_config(self.file.id(), &raw mut self.old) };
    }
}

/// `path` can have several parts.
fn exists(group: &Group, path: &str) -> bool {
    let ends = path.match_indices('/').map(|x| x.0).chain([path.len()]);
    ends.map(|end| &path[..end]).all(|x| group.link_exists(x))
}

/// Move an element that is complete to where readers find it.
pub(super) fn adopt(to: &Group, state: &FileState, hidden: &Group, name: &str) -> Result<()> {
    state.reserve(to, OBJECT_BYTES)?;
    let _change = state.change();
    make_room(to, state)?;
    make_link_room(&open_object(hidden, name)?)?;
    // HDF5 writes links and data in any order, so the link comes later
    flush(&to.file()?, state)?;
    move_link(hidden, name, to, name)
}

/// HDF5 writes the start of a header before the parts at other places that it refers to.
/// Killed in between, the group would be unreadable. So this adds one part, which is large
/// enough for later changes.
pub(super) fn make_room(group: &Group, state: &FileState) -> Result<()> {
    const ROOM: usize = 1 << 10;
    const NAME: &str = "anndata-rs-room";
    if has_attribute(group, NAME)? {
        // The program was killed here
        return Ok(group.delete_attr(NAME)?);
    }
    if free_space(group)? < ROOM as u64 / 4 {
        let room = group.new_attr_builder();
        room.with_data(&[0_u8; ROOM]).create(NAME)?;
        flush(&group.file()?, state)?;
        group.delete_attr(NAME)?;
    }
    Ok(())
}

/// Same for the number of links to the object, which changes when it is moved.
fn make_link_room(object: &Location) -> Result<()> {
    if free_space(object)? < 16 {
        add_owner(object)?;
        let _guard = hdf5_sys::LOCK.lock();
        // SAFETY: open object, which keeps one owner.
        let status = unsafe { H5Odecr_refcount(object.id()) };
        ensure!(status >= 0, "HDF5 cannot change a header");
    }
    Ok(())
}

/// Unused bytes in the header.
fn free_space(object: &Location) -> Result<u64> {
    let _guard = hdf5_sys::LOCK.lock();
    let mut info = MaybeUninit::<H5O_native_info_t>::zeroed();
    // SAFETY: open object, valid pointer.
    let status = unsafe { H5Oget_native_info(object.id(), info.as_mut_ptr(), H5O_NATIVE_INFO_HDR) };
    ensure!(status >= 0, "HDF5 cannot read a header");
    // SAFETY: the first field, which is private in Rust.
    let header = unsafe { info.as_ptr().cast::<H5O_hdr_info_t>().read() };
    Ok(header.space.free)
}

fn flush(file: &File, state: &FileState) -> Result<()> {
    state.extend(file);
    Ok(file.flush()?)
}

/// Write only the metadata of this object.
fn flush_object(object: &Location) -> Result<()> {
    let _guard = hdf5_sys::LOCK.lock();
    // SAFETY: open object.
    let status = unsafe { H5Oflush(object.id()) };
    ensure!(status >= 0, "HDF5 cannot write a header");
    Ok(())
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
    #[cfg(unix)]
    use crate::repair;
    use anndata::backend::{Backend, GroupOp, StoreOp};

    fn write(group: &H5Group, name: &str, value: i32) {
        let x = ndarray::Array1::from_elem(50_000, value);
        let config = anndata::backend::get_default_write_config();
        group.new_array_dataset(name, x.into(), config).unwrap();
    }

    fn read(group: &Group, name: &str) -> Vec<i32> {
        let x = group.dataset(name).unwrap().read_raw::<i32>().unwrap();
        assert_eq!(x.len(), 50_000);
        x.into_iter().take(1).collect()
    }

    /// Commits stop at each step, as if the program was killed.
    #[test]
    fn test_finish() {
        let dir = tempfile::tempdir().unwrap();
        for step in 0..4 {
            let path = dir.path().join(format!("{step}.h5"));
            let file = H5::new(&path).unwrap();
            let group = file.new_group("a").unwrap();
            for (name, value) in [("x", 1), ("index", 2)] {
                write(&group, name, value);
            }
            write(&group, "other", 3);
            drop(group);

            let draft = file.new_draft().unwrap();
            let new = draft.group().new_group("0").unwrap();
            write(&new, "x", 4);
            drop(new);
            write(draft.group(), "1", 5);
            let change = |name: &str, target: &str, keep: Option<&str>| Replacement {
                name: name.into(),
                target: target.into(),
                keep: keep.map(Into::into),
            };
            let changes = [change("0", "a", Some("index")), change("1", "b", None)];
            let from = &draft.file.file;
            set_mark(from, &Replacement::to_json(&changes).unwrap()).unwrap();
            from.flush().unwrap();
            let name = draft.path.path.file_name().unwrap().to_owned();
            set_mark(&file.file, name.to_str().unwrap().as_bytes()).unwrap();
            if step > 0 {
                file.file.relink("a/index", "0.kept").unwrap();
                file.file.unlink("a").unwrap();
            }
            if step > 1 {
                copy(from, "0", &file.file).unwrap();
                file.file.relink("0", "a").unwrap();
            }
            if step > 2 {
                file.file.relink("0.kept", "a/index").unwrap();
                copy(from, "1", &file.file).unwrap();
                file.file.relink("1", "b").unwrap();
            }
            let saved = dir.path().join("saved");
            let draft_path = draft.path.path.clone();
            std::fs::copy(&draft_path, &saved).unwrap();
            drop(draft);
            file.close().unwrap();
            std::fs::rename(&saved, &draft_path).unwrap();
            // HDF5 writes the length last
            #[cfg(unix)]
            repair::add_to_stored_length(&path, [0, 1000, -4, 5000][step]);

            let error = H5::open(&path).err().unwrap().to_string();
            assert!(error.contains("was interrupted"), "{error}");
            H5::open_rw(&path).unwrap().close().unwrap();
            assert!(!draft_path.exists());
            let file = H5::open(&path).unwrap();
            assert_eq!(read(&file.file, "a/x"), [4]);
            assert_eq!(read(&file.file, "a/index"), [2]);
            assert_eq!(read(&file.file, "b"), [5]);
            let mut names = file.file.member_names().unwrap();
            names.sort();
            assert_eq!(names, ["a", "b"]);
            assert!(get_mark(&file.file).unwrap().is_none());
        }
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
