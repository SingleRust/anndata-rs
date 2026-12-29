//! New data is written aside, and replaces the old data once it is complete.

use super::{AttributeOp, Backend, DataContainer, GroupOp, StoreOp};

use anyhow::{Context, Result, ensure};
use std::fs;
use std::io::{ErrorKind, Result as IoResult};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

const PARTIAL: &str = ".partial";

/// Data that readers of the store don't see. Dropped without a commit, nothing of it is left.
pub trait DraftOp<B: Backend + ?Sized> {
    /// Write the data here.
    fn group(&self) -> &B::Group;

    /// Move the data to where it belongs, all or nothing.
    /// No handles to the replaced data may be open.
    ///
    /// # Errors
    ///
    /// Returns an error if there is not enough space, or the backend fails to write.
    fn commit(self, changes: &[Replacement]) -> Result<()>;
}

#[derive(serde::Serialize, serde::Deserialize)]
pub struct Replacement {
    /// Name in [`DraftOp::group`].
    pub name: String,
    /// Path in the store, without `/` at the start. Can be new.
    pub target: String,
    /// A child of the old `target` to keep.
    pub keep: Option<String>,
}

impl Replacement {
    /// Stored with the data during a commit, to finish it if the program is killed.
    ///
    /// # Errors
    ///
    /// Returns an error if JSON cannot store the names.
    pub fn to_json(changes: &[Self]) -> Result<Vec<u8>> {
        Ok(serde_json::to_vec(changes)?)
    }

    /// # Errors
    ///
    /// Returns an error if this is not from [`Self::to_json`].
    pub fn from_json(json: &[u8]) -> Result<Vec<Self>> {
        serde_json::from_slice(json).context("invalid list of changes")
    }
}

/// Changes of one or more elements.
pub struct Draft<B: Backend> {
    store: B::Store,
    aside: Option<B::Draft>,
    changes: Vec<Replacement>,
    /// Of one element.
    is_single: bool,
}

impl<B: Backend> Draft<B> {
    #[must_use]
    pub fn new(store: B::Store) -> Self {
        Self {
            store,
            aside: None,
            changes: Vec::new(),
            is_single: false,
        }
    }

    /// For one call of [`Self::replace`]. Can be faster.
    #[must_use]
    pub fn new_single(store: B::Store) -> Self {
        Self {
            is_single: true,
            ..Self::new(store)
        }
    }

    /// Where to write what replaces `path`, except for the child `keep`.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend cannot write aside.
    pub fn replace(&mut self, path: &Path, keep: Option<String>) -> Result<(&B::Group, String)> {
        let target = path.to_str().context("non-UTF-8 path")?.trim_matches('/');
        ensure!(!target.is_empty(), "cannot overwrite the root group");
        ensure!(
            !self.store.is_read_only(),
            "cannot change {target}: the file is open read-only"
        );
        if self.aside.is_none() {
            let only = self.is_single.then_some(target);
            self.aside = Some(self.store.new_draft(only)?);
        }
        ensure!(
            !self.is_single || self.changes.is_empty(),
            "only one element can be replaced"
        );
        let name = self.changes.len().to_string();
        self.changes.push(Replacement {
            name: name.clone(),
            target: target.to_owned(),
            keep,
        });
        let draft = self.aside.as_ref().context("no draft")?;
        Ok((draft.group(), name))
    }

    /// Replace the data. `containers` are those of the changed elements: they are closed
    /// before, and opened again after it, also after an error.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend fails to write.
    pub fn commit<'a>(
        self,
        containers: impl IntoIterator<Item = &'a mut DataContainer<B>>,
    ) -> Result<()>
    where
        B: 'a,
    {
        let Some(draft) = self.aside else {
            return Ok(());
        };
        let mut closed = Vec::new();
        for container in containers {
            let path = container.path();
            *container = DataContainer::Null;
            closed.push((container, path));
        }
        let mut result = draft.commit(&self.changes);
        for (container, path) in closed {
            let path = path.to_string_lossy();
            match DataContainer::open(&self.store, path.trim_start_matches('/')) {
                Ok(x) => *container = x,
                Err(e) => result = result.and(Err(e.into())),
            }
        }
        result
    }
}

/// Write the new element `name` in `parent`. After an error, nothing of it is left.
pub(crate) fn add<B: Backend>(
    parent: &B::Group,
    name: &str,
    write: impl FnOnce(&B::Group, &str) -> Result<DataContainer<B>>,
) -> Result<DataContainer<B>> {
    let store = parent.store()?;
    if store.commits_by_renaming() {
        let mut draft = Draft::<B>::new(store.clone());
        let path = parent.path().join(name);
        let (group, draft_name) = draft.replace(&path, None)?;
        drop(write(group, &draft_name)?);
        draft.commit([])?;
        return Ok(DataContainer::open(parent, name)?);
    }
    if let Some(hidden) = parent.new_hidden_group()? {
        drop(write(&hidden, name)?);
        parent.adopt(&hidden, name)?;
        return Ok(DataContainer::open(parent, name)?);
    }
    write(parent, name).inspect_err(|_| {
        if parent.exists(name).unwrap_or(true) {
            let _ = parent.delete(name);
        }
    })
}

/// Write a file or a local store with `write`. What is at `path` stays until that is done.
pub(crate) fn write_file<B: Backend>(
    path: &Path,
    write: impl FnOnce(&Path) -> Result<()>,
) -> Result<()> {
    let is_replaceable = fs::metadata(path).is_ok_and(|x| x.is_file() || x.is_dir());
    if !is_replaceable {
        return write(path);
    }
    B::check_replaceable(path)?;
    // Keep links
    let path = &path.canonicalize()?;
    remove_abandoned(path);
    let new = sibling(path, &new_draft_name());
    if fs::File::create_new(&new).is_err() {
        // Only the file itself is writable
        return write(path);
    }
    fs::remove_file(&new)?;
    let result = write(&new).and_then(|()| Ok(replace_file(&new, path)?));
    if result.is_err() {
        let _ = remove(&new);
    }
    result
}

fn replace_file(new: &Path, old: &Path) -> IoResult<()> {
    if !old.is_dir() && !new.is_dir() {
        fs::set_permissions(new, fs::metadata(old)?.permissions())?;
        return fs::rename(new, old);
    }
    let aside = sibling(old, &new_draft_name().replace(PARTIAL, ".old"));
    fs::rename(old, &aside)?;
    if let Err(error) = fs::rename(new, old) {
        fs::rename(&aside, old)?;
        return Err(error);
    }
    remove(&aside)
}

fn remove(path: &Path) -> IoResult<()> {
    if path.is_dir() {
        fs::remove_dir_all(path)
    } else {
        fs::remove_file(path)
    }
}

/// `path`, with `.` and `end` added to its name.
#[must_use]
pub fn sibling(path: &Path, end: &str) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_owned();
    name.push(".");
    name.push(end);
    path.with_file_name(name)
}

/// Unique, and tells which process it is from.
#[must_use]
pub fn new_draft_name() -> String {
    static COUNT: AtomicU64 = AtomicU64::new(0);
    let id = COUNT.fetch_add(1, Relaxed);
    format!("{}-{}-{id}{PARTIAL}", machine(), std::process::id())
}

/// Whether this is from [`new_draft_name`] in a process that was killed.
#[must_use]
pub fn is_abandoned(name: &str) -> bool {
    parse_draft_name(name).is_some_and(|x| x.0 == machine() && !is_running(x.1))
}

/// Whether this is from [`new_draft_name`], or its [`sibling`].
#[must_use]
pub fn is_draft_name(name: &str) -> bool {
    parse_draft_name(name).is_some()
}

/// Machine and process.
fn parse_draft_name(name: &str) -> Option<(&str, i32)> {
    let mut parts = name.strip_suffix(PARTIAL)?.rsplitn(3, '-');
    parts.next()?.parse::<u64>().ok()?;
    let process = parts.next()?.parse().ok()?;
    Some((parts.next()?, process))
}

/// Drafts next to `path`, with their [name](`new_draft_name`).
#[must_use]
pub fn list_drafts(path: &Path) -> Vec<(PathBuf, String)> {
    let parent = path.parent().filter(|x| !x.as_os_str().is_empty());
    let Ok(files) = fs::read_dir(parent.unwrap_or(Path::new("."))) else {
        return Vec::new();
    };
    let start = sibling(path, "");
    let start = start.file_name().unwrap_or_default().to_string_lossy();
    let find = |file: fs::DirEntry| {
        let name = file.file_name();
        let name = name.to_str()?.strip_prefix(&*start)?;
        is_draft_name(name).then(|| (file.path(), name.to_owned()))
    };
    files.flatten().filter_map(find).collect()
}

/// Remove what killed processes left next to `path`.
pub fn remove_abandoned(path: &Path) {
    for (file, name) in list_drafts(path) {
        if is_abandoned(&name) {
            let _ = remove(&file);
        }
    }
}

/// Process numbers are only valid here: containers have their own.
#[cfg(unix)]
fn machine() -> String {
    let mut name = [0_u8; 256];
    // SAFETY: valid buffer. The last byte stays 0.
    unsafe { libc::gethostname(name.as_mut_ptr().cast(), name.len() - 1) };
    let name = name.iter().take_while(|x| **x != 0).map(|x| *x as char);
    let namespace = fs::read_link("/proc/self/ns/pid").unwrap_or_default();
    let namespace = namespace.to_string_lossy();
    name.chain(namespace.chars())
        .filter(char::is_ascii_alphanumeric)
        .collect()
}

#[cfg(not(unix))]
fn machine() -> String {
    String::from("local")
}

#[cfg(unix)]
fn is_running(process: i32) -> bool {
    // SAFETY: signal 0 only checks.
    let status = unsafe { libc::kill(process, 0) };
    status == 0 || std::io::Error::last_os_error().raw_os_error() != Some(libc::ESRCH)
}

#[cfg(not(unix))]
fn is_running(_: i32) -> bool {
    true
}

/// Ignores that `path` does not exist.
///
/// # Errors
///
/// Returns an error if renaming fails for other reasons.
pub fn rename_if_exists(path: &Path, to: &Path) -> IoResult<bool> {
    match fs::rename(path, to) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_abandoned_names() {
        let name = new_draft_name();
        assert!(!is_abandoned(&name) && is_draft_name(&format!("a.h5ad.{name}")));
        assert!(!is_draft_name("a.h5ad") && !is_draft_name("a-b-1.partial"));
        let (start, _) = name.rsplit_once('-').unwrap();
        let (start, _) = start.rsplit_once('-').unwrap();
        // No process has this number
        let dead = format!("{start}-{}-0.partial", i32::MAX);
        assert_eq!(is_abandoned(&dead), cfg!(unix));
        for other in [
            "a.partial",
            "",
            "-1-0.partial",
            &dead.replace(start, "other"),
            &dead.replace(".partial", ".old"),
        ] {
            assert!(!is_abandoned(other), "{other}");
        }

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.h5ad");
        let files = [
            &*format!("a.h5ad.{dead}"),
            &*format!("a.h5ad.{name}"),
            "a.h5ad",
        ];
        let others = [format!("b.h5ad.{dead}"), format!("a.h5ad.b.{dead}")];
        for x in files.into_iter().chain(others.iter().map(String::as_str)) {
            fs::write(dir.path().join(x), "").unwrap();
        }
        remove_abandoned(&path);
        let n_left = fs::read_dir(dir.path()).unwrap().count();
        assert_eq!(n_left, if cfg!(unix) { 4 } else { 5 });
    }
}
