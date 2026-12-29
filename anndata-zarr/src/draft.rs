//! Drafts are folders in the store without metadata, so they are not part of it.
//! - Local: a commit renames folders. If the program is killed during that, the next one that
//!   opens the store finishes it.
//! - Remote: it copies the objects within the remote store, as they can't be renamed.

use super::{Zarr, ZarrGroup, ZarrStore, edit::parent};
use anndata::backend::{DraftOp, Replacement, is_abandoned, new_draft_name, rename_if_exists};
use anyhow::{Context, Result, ensure};
use std::{fs, path::Path, path::PathBuf, sync::PoisonError, time::Duration};
use zarrs::group::GroupBuilder;
use zarrs::storage::StorePrefix;

/// In a local draft during a commit.
const CHANGES: &str = "changes.json";
const PARTIAL: &str = ".partial";
const COMPLETE: &str = ".complete";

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

impl ZarrDraft {
    pub(crate) fn new(store: &ZarrStore) -> Result<Self> {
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
        fs::write(
            root.join(&self.name).join(CHANGES),
            Replacement::to_json(changes)?,
        )?;
        // If the program is killed from here on, `finish` continues.
        let folder = root.join(self.name.replace(PARTIAL, COMPLETE));
        fs::rename(root.join(&self.name), &folder)?;
        let mut done = Vec::new();
        let mut result = Ok(());
        for (i, x) in changes.iter().enumerate() {
            result = rename_all(&folder, i, &root.join(&x.target), x, &mut done);
            if result.is_err() {
                break;
            }
        }
        if result.is_err() {
            for (from, to) in done.iter().rev() {
                fs::rename(to, from).context("cannot restore the old data")?;
            }
        }
        fs::rename(&folder, root.join(&self.name))?;
        Ok(result?)
    }

    fn commit_remote(&mut self, changes: &[Replacement]) -> Result<()> {
        let remote = self.store.remote.clone().context("not a remote store")?;
        self.is_needed = true;
        for x in changes {
            let from = format!("{}/{}/", self.name, x.name);
            let keep = x.keep.as_ref().map(|keep| format!("{}/{keep}/", x.target));
            remote
                .replace(&from, &format!("{}/", x.target), keep.as_deref())
                .with_context(|| {
                    format!("{} is incomplete, the new data is in {from}", x.target)
                })?;
        }
        self.is_needed = false;
        Ok(())
    }
}

fn rename_all(
    folder: &Path,
    i: usize,
    target: &Path,
    change: &Replacement,
    done: &mut Vec<(PathBuf, PathBuf)>,
) -> std::io::Result<()> {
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

impl DraftOp<Zarr> for ZarrDraft {
    fn group(&self) -> &ZarrGroup {
        &self.group
    }

    fn commit(mut self, changes: &[Replacement]) -> Result<()> {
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
        if self.is_needed {
            return;
        }
        if self.store.remote.is_none() {
            let _ = fs::remove_dir_all(self.store.path.join(&self.name));
        } else if let Ok(prefix) = StorePrefix::new(format!("{}/", self.name)) {
            let _ = self.store.erase_prefix(&prefix);
        }
    }
}

/// Finish the commits of killed programs.
pub(crate) fn finish(store: &Path, is_writable: bool) -> Result<()> {
    for file in fs::read_dir(store)?.flatten() {
        let name = file.file_name();
        let Some(name) = name
            .to_str()
            .filter(|x| is_draft(x) && x.ends_with(COMPLETE))
        else {
            continue;
        };
        let folder = file.path();
        let process = name.trim_start_matches('.').replace(COMPLETE, PARTIAL);
        // Commits take milliseconds
        let is_old = |x: fs::Metadata| x.modified().ok()?.elapsed().ok();
        let is_old = fs::metadata(&folder).ok().and_then(is_old);
        if !is_abandoned(&process) && is_old.is_none_or(|x| x < Duration::from_secs(600)) {
            continue;
        }
        let (store_path, path) = (store.display(), folder.display());
        ensure!(
            is_writable,
            "a change of {store_path} was interrupted. Open it once for writing to finish it from {path}"
        );
        // Only one program can rename it
        let ours = store.join(format!(".{}", new_draft_name().replace(PARTIAL, COMPLETE)));
        if !rename_if_exists(&folder, &ours)? {
            continue;
        }
        continue_commit(store, &ours).with_context(|| {
            let path = ours.display();
            format!("cannot finish the interrupted change of {store_path} from {path}")
        })?;
        fs::remove_dir_all(&ours)?;
    }
    Ok(())
}

/// Can be repeated, wherever it was interrupted.
fn continue_commit(root: &Path, folder: &Path) -> Result<()> {
    let changes = Replacement::from_json(&fs::read(folder.join(CHANGES))?)?;
    for (i, x) in changes.iter().enumerate() {
        ensure!(is_inside(&x.target) && is_inside(&x.name), "invalid path");
        let (new, old) = (folder.join(&x.name), folder.join(format!("{i}.old")));
        let target = root.join(&x.target);
        if new.try_exists()? {
            if !old.try_exists()? {
                rename_if_exists(&target, &old)?;
            }
            fs::rename(&new, &target)?;
        }
        if let Some(keep) = &x.keep {
            ensure!(is_inside(keep), "invalid path");
            rename_if_exists(&old.join(keep), &target.join(keep))?;
        }
    }
    Ok(())
}

/// Stores can come from others.
fn is_inside(path: &str) -> bool {
    let mut parts = Path::new(path).components();
    parts.all(|x| matches!(x, std::path::Component::Normal(_)))
}

/// Once per store. Not for remote ones: drafts there can be needed.
fn remove_abandoned(store: &ZarrStore) {
    let mut changes = store.changes.lock().unwrap_or_else(PoisonError::into_inner);
    if std::mem::replace(&mut changes.is_clean, true) || store.remote.is_some() {
        return;
    }
    for file in fs::read_dir(&store.path).into_iter().flatten().flatten() {
        let name = file.file_name();
        let name = name.to_str().and_then(|x| x.strip_prefix('.'));
        if name.is_some_and(is_abandoned) {
            let _ = fs::remove_dir_all(file.path());
        }
    }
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
