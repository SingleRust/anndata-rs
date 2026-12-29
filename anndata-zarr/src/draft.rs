//! Drafts are folders in the store without metadata, so they are not part of it.
//! - Local, one element: a commit swaps two folders at once.
//! - Local, several elements: it renames folders one by one. If the program is killed during
//!   that, the next one that opens the store finishes it.
//! - Remote: it copies the objects within the remote store, as they can't be renamed.
//!   Finished in the same way.

use super::{
    Zarr, ZarrGroup, ZarrStore, edit::parent, local::METADATA, remote::RemoteStore, str_to_prefix,
};
use anndata::backend::{
    DraftOp, FileLock, Replacement, exchange, is_abandoned, is_from_this_process, new_draft_name,
    rename_if_exists,
};
use anyhow::{Context, Result, bail, ensure};
use std::{
    fs,
    io::{ErrorKind, Result as IoResult},
    path::{Path, PathBuf},
    time::{Duration, Instant, SystemTime},
};
use zarrs::group::GroupBuilder;
use zarrs::storage::{ReadableStorageTraits, StoreKey, WritableStorageTraits};

/// In a draft during a commit. A remote draft is only complete with it.
pub(crate) const CHANGES: &str = "changes.json";
const PARTIAL: &str = ".partial";
const COMPLETE: &str = ".complete";

/// Commits take milliseconds, except remote ones.
const PATIENCE: Duration = Duration::from_secs(1);
/// Where it is not known whether the program still runs.
const LONG: Duration = Duration::from_secs(600);

pub struct ZarrDraft {
    name: String,
    group: ZarrGroup,
    store: ZarrStore,
    /// The only complete data is here.
    is_needed: bool,
}

/// Whether a folder in the store is a draft.
pub(crate) fn is_draft(name: &str) -> bool {
    name.starts_with('.') && (name.ends_with(PARTIAL) || name.ends_with(COMPLETE))
}

/// The name from [`new_draft_name`].
fn unhidden(name: &str) -> String {
    name.trim_start_matches('.').replace(COMPLETE, PARTIAL)
}

impl ZarrDraft {
    pub(crate) fn new(store: &ZarrStore) -> Result<Self> {
        finish_failed(store)?;
        remove_abandoned(store);
        let name = format!(".{}", new_draft_name());
        let path = format!("/{name}");
        store.mark_ready(&name);
        Ok(Self {
            group: ZarrGroup {
                group: GroupBuilder::new().build(store.inner.clone(), &path)?,
                store: store.clone(),
            },
            name,
            store: store.clone(),
            is_needed: false,
        })
    }

    fn commit_local(&mut self, changes: &[Replacement]) -> Result<()> {
        let root = &self.store.path;
        let draft = root.join(&self.name);
        if let [change] = changes
            && swap(&draft, &root.join(&change.target), change)?
        {
            return Ok(());
        }
        let list = draft.join(CHANGES);
        fs::write(&list, Replacement::to_json(changes)?)?;
        // Shows others that this program still runs
        let list = fs::File::open(&list)?;
        let _lock = FileLock::new(&list, true)?;
        // If the program is killed from here on, `finish` continues.
        let name = self.name.replace(PARTIAL, COMPLETE);
        let folder = root.join(&name);
        fs::rename(&draft, &folder)?;
        let mut done = Vec::new();
        let mut result = Ok(());
        for (i, x) in changes.iter().enumerate() {
            result = rename_all(&folder, i, &root.join(&x.target), x, &mut done);
            if result.is_err() {
                break;
            }
        }
        if result.is_err() {
            let undone = done
                .iter()
                .rev()
                .try_for_each(|(from, to)| fs::rename(to, from));
            if let Err(error) = undone {
                self.store.lock_changes().failed = Some(name);
                return Err(error).context("cannot restore the old data");
            }
        }
        fs::rename(&folder, &draft)?;
        Ok(result?)
    }

    fn commit_remote(&mut self, changes: &[Replacement]) -> Result<()> {
        let remote = self.store.remote.clone().context("not a remote store")?;
        let list = StoreKey::new(format!("{}/{CHANGES}", self.name))?;
        remote.set(&list, Replacement::to_json(changes)?.into())?;
        // If the program is killed from here on, `finish_remote` continues.
        self.is_needed = true;
        let result = copy_remote(&remote, &self.name, changes);
        if let Err(error) = result {
            if error.is_undone {
                self.is_needed = false;
                remote.erase(&list)?;
            } else {
                self.store.lock_changes().failed = Some(self.name.clone());
            }
            return Err(error.error);
        }
        // First: what remains must not be used
        remote.erase(&list)?;
        self.is_needed = false;
        Ok(())
    }
}

/// Swap one element. `false`: not possible here.
fn swap(draft: &Path, target: &Path, change: &Replacement) -> Result<bool> {
    let new = draft.join(&change.name);
    if !target.try_exists()? {
        fs::rename(&new, target)?;
        return Ok(true);
    }
    let kept = change.keep.as_ref().map(|x| (target.join(x), new.join(x)));
    let is_ready = kept
        .as_ref()
        .is_none_or(|(from, to)| link(from, to).is_ok());
    if is_ready && exchange(&new, target)? {
        return Ok(true);
    }
    match kept.map_or(Ok(()), |(_, to)| fs::remove_dir_all(to)) {
        Err(error) if error.kind() != ErrorKind::NotFound => Err(error.into()),
        _ => Ok(false),
    }
}

/// The same files, not copies.
fn link(from: &Path, to: &Path) -> IoResult<()> {
    fs::create_dir(to)?;
    for file in fs::read_dir(from)? {
        let file = file?;
        let to = to.join(file.file_name());
        if file.file_type()?.is_dir() {
            link(&file.path(), &to)?;
        } else {
            fs::hard_link(file.path(), to)?;
        }
    }
    Ok(())
}

fn rename_all(
    folder: &Path,
    i: usize,
    target: &Path,
    change: &Replacement,
    done: &mut Vec<(PathBuf, PathBuf)>,
) -> IoResult<()> {
    let old = folder.join(format!("{i}.old"));
    if rename_if_exists(target, &old)? {
        done.push((target.to_owned(), old.clone()));
    }
    let new = folder.join(&change.name);
    fs::rename(&new, target)?;
    done.push((new, target.to_owned()));
    if let Some(keep) = &change.keep {
        let (old, new) = (old.join(keep), target.join(keep));
        fs::rename(&old, &new)?;
        done.push((old, new));
    }
    Ok(())
}

struct CopyError {
    error: anyhow::Error,
    /// The elements are as they were.
    is_undone: bool,
}

/// Can be repeated.
fn copy_remote(
    remote: &RemoteStore,
    draft: &str,
    changes: &[Replacement],
) -> Result<(), CopyError> {
    for (i, x) in changes.iter().enumerate() {
        let from = format!("{draft}/{}/", x.name);
        let keep = x.keep.as_ref().map(|keep| format!("{}/{keep}/", x.target));
        let result = remote.replace(&from, &format!("{}/", x.target), keep.as_deref());
        result.map_err(|(is_undone, error)| {
            let is_undone = is_undone && i == 0;
            let state = if is_undone {
                format!("{} is unchanged", x.target)
            } else {
                format!(
                    "{} is incomplete, the new data is in {from}. \
                     Open the store again for writing to finish it",
                    x.target
                )
            };
            CopyError {
                error: anyhow::Error::from(error).context(state),
                is_undone,
            }
        })?;
    }
    Ok(())
}

impl DraftOp<Zarr> for ZarrDraft {
    fn group(&self) -> &ZarrGroup {
        &self.group
    }

    fn commit(mut self, changes: &[Replacement]) -> Result<()> {
        self.store.check_metadata();
        for x in changes {
            self.store.prepare_change(parent(&x.target))?;
        }
        if self.store.remote.is_some() {
            self.commit_remote(changes)
        } else {
            self.commit_local(changes)
        }
    }
}

impl Drop for ZarrDraft {
    fn drop(&mut self) {
        if !self.is_needed {
            remove(&self.store, &self.name);
        }
    }
}

fn remove(store: &ZarrStore, name: &str) {
    if store.remote.is_none() {
        let _ = fs::remove_dir_all(store.path.join(name));
    } else if let Ok(prefix) = str_to_prefix(name) {
        let _ = store.erase_prefix(&prefix);
    }
}

/// Delete an element at once.
pub(crate) fn delete(store: &ZarrStore, path: &str) -> Result<()> {
    ensure!(
        !store.read_only,
        "cannot delete {path}: the file is open read-only"
    );
    ensure!(!path.is_empty(), "cannot delete the root group");
    finish_failed(store)?;
    store.check_metadata();
    store.prepare_change(parent(path))?;
    let prefix = str_to_prefix(path)?;
    if let Some(remote) = &store.remote {
        return Ok(remote.delete(&prefix)?);
    }
    let name = format!(".{}", new_draft_name());
    let draft = store.path.join(&name);
    fs::create_dir(&draft)?;
    let result = rename_if_exists(&store.path.join(path), &draft.join("old"));
    remove(store, &name);
    result?;
    Ok(())
}

/// Finish a commit that failed in this process.
pub(crate) fn finish_failed(store: &ZarrStore) -> Result<()> {
    let mut changes = store.lock_changes();
    let Some(name) = &changes.failed else {
        return Ok(());
    };
    if let Some(remote) = &store.remote {
        continue_remote(remote, name)?;
    } else {
        let folder = store.path.join(name);
        continue_commit(&store.path, &folder)?;
        fs::remove_dir_all(&folder)?;
    }
    changes.failed = None;
    Ok(())
}

/// Finish the commits of killed programs.
pub(crate) fn finish(store: &Path, is_writable: bool) -> Result<()> {
    for file in fs::read_dir(store)?.flatten() {
        let name = file.file_name();
        let is_complete = |x: &&str| is_draft(x) && x.ends_with(COMPLETE);
        let Some(name) = name.to_str().filter(is_complete) else {
            continue;
        };
        finish_folder(store, &file.path(), &unhidden(name), is_writable)?;
    }
    Ok(())
}

fn finish_folder(store: &Path, folder: &Path, name: &str, is_writable: bool) -> Result<()> {
    let start = Instant::now();
    let path = store.display();
    let list = folder.join(CHANGES);
    let list = loop {
        let file = match fs::File::open(&list) {
            // Done
            Err(_) if !folder.try_exists()? => return Ok(()),
            file => file.with_context(|| format!("cannot read {}", list.display()))?,
        };
        if is_unused(&file, folder, name)? {
            break file;
        }
        ensure!(
            start.elapsed() < PATIENCE,
            "another program is changing {path}, or was interrupted. Try again in a few minutes"
        );
        std::thread::sleep(Duration::from_millis(5));
    };
    ensure!(
        is_writable,
        "a change of {path} was interrupted. Open it once for writing to finish it from {}",
        folder.display()
    );
    let _lock = FileLock::new(&list, true)?;
    // Only one program can rename it
    let ours = store.join(format!(".{}", new_draft_name().replace(PARTIAL, COMPLETE)));
    if !rename_if_exists(folder, &ours)? {
        return Ok(());
    }
    continue_commit(store, &ours).with_context(|| {
        let folder = ours.display();
        format!("cannot finish the interrupted change of {path} from {folder}")
    })?;
    Ok(fs::remove_dir_all(&ours)?)
}

/// Whether the program that started this commit was killed.
fn is_unused(list: &fs::File, folder: &Path, name: &str) -> Result<bool> {
    let Some(lock) = FileLock::new(list, true)? else {
        return Ok(false);
    };
    let is_here = is_abandoned(name) || is_from_this_process(name);
    let is_old = |x: fs::Metadata| x.modified().ok()?.elapsed().ok();
    let age = fs::metadata(folder).ok().and_then(is_old);
    // Network drives can have locks that others don't see
    let limit = if lock.is_held { PATIENCE * 5 } else { LONG };
    Ok(is_abandoned(name) || (lock.is_held && is_here) || age.is_none_or(|x| x > limit))
}

/// Can be repeated, wherever it was interrupted.
fn continue_commit(root: &Path, folder: &Path) -> Result<()> {
    let list = folder.join(CHANGES);
    let changes = Replacement::from_json(&fs::read(&list)?)?;
    for x in &changes {
        let names = [&x.name, &x.target].into_iter().chain(&x.keep);
        for name in names {
            ensure!(is_inside(name), "invalid path");
        }
    }
    let old = |i: usize| folder.join(format!("{i}.old"));
    let mut n_old = 0..changes.len();
    let is_started =
        n_old.any(|i| old(i).exists()) || changes.iter().any(|x| !folder.join(&x.name).exists());
    let start = fs::metadata(&list)?.modified()?;
    if !is_started
        && changes
            .iter()
            .any(|x| is_newer(&root.join(&x.target), start))
    {
        // Python does not know about this commit
        return Ok(());
    }
    for (i, x) in changes.iter().enumerate() {
        let (new, old) = (folder.join(&x.name), old(i));
        let target = root.join(&x.target);
        if new.try_exists()? {
            if !old.try_exists()? {
                rename_if_exists(&target, &old)?;
            } else if target.try_exists()? {
                // Also written by Python
                continue;
            }
            fs::rename(&new, &target)?;
        }
        if let Some(keep) = &x.keep {
            rename_if_exists(&old.join(keep), &target.join(keep))?;
        }
    }
    Ok(())
}

/// Whether an element was written after `time`.
fn is_newer(element: &Path, time: SystemTime) -> bool {
    let changed = |x: &&str| {
        let metadata = fs::metadata(element.join(x));
        metadata.and_then(|x| x.modified()).is_ok_and(|x| x > time)
    };
    super::METADATA.iter().any(changed)
}

/// Stores can come from others.
fn is_inside(path: &str) -> bool {
    let mut parts = Path::new(path).components();
    parts.all(|x| matches!(x, std::path::Component::Normal(_)))
}

/// Finish the commits of killed programs.
pub(crate) fn finish_remote(
    store: &ZarrStore,
    remote: &RemoteStore,
    is_writable: bool,
) -> Result<()> {
    let names = remote.names_in_root()?;
    let (drafts, elements): (Vec<_>, Vec<_>) = names.into_iter().partition(|x| is_draft(x));
    if elements.len() < 100 {
        remote.load_metadata(&elements)?;
    }
    for name in &drafts {
        let list = StoreKey::new(format!("{name}/{CHANGES}"))?;
        let process = unhidden(name);
        let Some(age) = remote.age(&list)? else {
            if is_writable && is_abandoned(&process) {
                remove(store, name);
            }
            continue;
        };
        let path = store.path.display();
        if !is_abandoned(&process) && age < LONG {
            let minutes = LONG.saturating_sub(age).as_secs() / 60 + 1;
            bail!(
                "another program is changing {path}, or was interrupted. \
                 Try again in {minutes} minutes"
            );
        }
        ensure!(
            is_writable,
            "a change of {path} was interrupted. Open it once for writing to finish it from {name}"
        );
        continue_remote(remote, name).with_context(|| {
            format!("cannot finish the interrupted change of {path} from {name}")
        })?;
    }
    Ok(())
}

fn continue_remote(remote: &RemoteStore, name: &str) -> Result<()> {
    let list = StoreKey::new(format!("{name}/{CHANGES}"))?;
    if let Some(changes) = remote.get(&list)? {
        let changes = Replacement::from_json(&changes)?;
        copy_remote(remote, name, &changes).map_err(|x| x.error)?;
        remote.erase(&list)?;
    }
    let _ = remote.erase_prefix(&str_to_prefix(name)?);
    Ok(())
}

/// Once per store.
fn remove_abandoned(store: &ZarrStore) {
    let is_clean = std::mem::replace(&mut store.lock_changes().is_clean, true);
    // Remote: see `finish_remote`
    if is_clean || store.remote.is_some() {
        return;
    }
    for file in fs::read_dir(&store.path).into_iter().flatten().flatten() {
        let name = file.file_name();
        let name = name.to_str().and_then(|x| x.strip_prefix('.'));
        if name.is_some_and(is_abandoned) {
            let _ = fs::remove_dir_all(file.path());
        }
    }
    anndata::backend::remove_abandoned(&store.path.join(METADATA));
}

#[cfg(test)]
mod tests {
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
}
