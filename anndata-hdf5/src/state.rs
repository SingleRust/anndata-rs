//! Counts changes to writable files, to know when cached locations are outdated.
//!
//! - HDF5 does not report changes, so only those of this crate are counted.
//! - Nothing is cached once an HDF5 handle was exposed.
//! - Unnoticed: the same process opens the file again with the `hdf5` crate.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst, fence};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError, Weak};

use anndata::backend::ScalarType;
use hdf5::{Dataset, Location, LocationToken};

use crate::text::Text;

#[cfg(unix)]
use crate::{
    direct::Found,
    reserve::{Reserved, reserve},
};

/// By id.
static WRITABLE: Mutex<Vec<(u64, Weak<WritableFile>)>> = Mutex::new(Vec::new());

/// Shared by all handles to a file.
#[derive(Clone)]
pub(crate) struct FileState {
    writable: Option<Arc<WritableFile>>,
}

#[derive(Default)]
struct WritableFile {
    /// Unique within a process.
    id: u64,
    process: u32,
    /// Whether an HDF5 handle was given out.
    is_exposed: AtomicBool,
    changes: Counter,
    /// Deletions, after which names can refer to something else.
    deletions: AtomicU64,
    datasets: Mutex<Vec<(LocationToken, Weak<DatasetState>)>>,
    /// Whether data was written aside.
    has_drafts: AtomicBool,
    /// Held during a commit.
    commits: Mutex<()>,
    /// For drafts: what was not written to its dataset yet.
    postponed: OnceLock<Mutex<Vec<Text>>>,
    /// Dropped after the last handle.
    #[cfg(unix)]
    reserved: Mutex<Option<Reserved>>,
}

/// Shared by all writable handles to a dataset.
pub(crate) struct DatasetState {
    file: FileState,
    /// With the deletion count this is valid for, as addresses are reused.
    dtype: Mutex<Option<(u64, ScalarType)>>,
    changes: Counter,
    #[cfg(unix)]
    pub(crate) found: Mutex<Found>,
}

#[derive(Clone, Copy)]
pub(crate) struct Snapshot<'a> {
    changes: Option<(&'a WritableFile, &'a Counter)>,
    count: u64,
}

#[derive(Default)]
struct Counter {
    started: AtomicU64,
    finished: AtomicU64,
}

/// A change, finished on drop.
#[must_use]
pub(crate) struct Change<'a>([Option<&'a Counter>; 2]);

impl<'a> Change<'a> {
    fn begin(counters: [Option<&'a Counter>; 2]) -> Self {
        for counter in counters.iter().flatten() {
            counter.started.fetch_add(1, SeqCst);
        }
        // The start must be visible before any effect.
        fence(SeqCst);
        Self(counters)
    }
}

impl Drop for Change<'_> {
    fn drop(&mut self) {
        for counter in self.0.iter().flatten() {
            counter.finished.fetch_add(1, SeqCst);
        }
    }
}

impl<'a> Snapshot<'a> {
    /// `None` during a change, or if changes can go unnoticed.
    fn new(file: &'a FileState, changes: &'a Counter) -> Option<Self> {
        let Some(file) = &file.writable else {
            return Some(Self {
                changes: None,
                count: 0,
            });
        };
        if file.is_unsaved_copy() {
            return None;
        }
        // Before `started`, as a change starts first.
        let finished = changes.finished.load(SeqCst);
        let snapshot = Self {
            changes: Some((file, changes)),
            count: finished,
        };
        snapshot.is_current().then_some(snapshot)
    }

    /// Whether data read before this call is valid.
    pub(crate) fn is_current(&self) -> bool {
        self.changes.is_none_or(|(file, changes)| {
            fence(SeqCst);
            changes.started.load(SeqCst) == self.count && !file.is_exposed.load(SeqCst)
        })
    }

    pub(crate) fn count(&self) -> u64 {
        self.count
    }

    /// Write what HDF5 only has in memory.
    pub(crate) fn flush(&self, dataset: &Dataset) -> Option<()> {
        if self.changes.is_none() {
            // Changes to this would go unnoticed.
            return dataset.file().ok()?.is_read_only().then_some(());
        }
        let _guard = hdf5_sys::LOCK.lock();
        // SAFETY: open dataset.
        let status = unsafe { hdf5_sys::h5d::H5Dflush(dataset.id()) };
        (status >= 0).then_some(())
    }
}

impl FileState {
    pub(crate) fn of(location: &Location) -> Self {
        let find = || {
            let id = location.loc_info()?.fileno;
            let known = |files: &[(u64, Weak<WritableFile>)]| {
                files
                    .iter()
                    .filter(|x| x.0 == id)
                    .find_map(|x| x.1.upgrade())
            };
            // First, as closing a file handle can write to the file.
            if let Some(file) = known(&lock(&WRITABLE)) {
                return Ok(Some(file));
            }
            if location.file()?.is_read_only() {
                return Ok(None);
            }
            let mut files = lock(&WRITABLE);
            files.retain(|x| x.1.strong_count() > 0);
            if let Some(file) = known(&files) {
                return Ok(Some(file));
            }
            let file = Arc::new(WritableFile {
                id,
                process: std::process::id(),
                ..Default::default()
            });
            files.push((id, Arc::downgrade(&file)));
            Ok(Some(file))
        };
        let unknown = |_: hdf5::Error| {
            Some(Arc::new(WritableFile {
                process: std::process::id(),
                is_exposed: true.into(),
                ..Default::default()
            }))
        };
        Self {
            writable: find().unwrap_or_else(unknown),
        }
    }

    /// State for an item opened from this file. Differs behind external links.
    pub(crate) fn follow(&self, opened: &Location) -> Self {
        match &self.writable {
            Some(file) if opened.loc_info().is_ok_and(|x| x.fileno == file.id) => self.clone(),
            _ => Self::of(opened),
        }
    }

    pub(crate) fn dataset(&self, dataset: &Dataset) -> Arc<DatasetState> {
        let file = self.follow(dataset);
        let writable = file.writable.clone();
        let new = || {
            Arc::new(DatasetState {
                file,
                dtype: Mutex::default(),
                changes: Counter::default(),
                #[cfg(unix)]
                found: Mutex::default(),
            })
        };
        let Some(writable) = writable else {
            return new();
        };
        let Ok(token) = dataset.loc_info().map(|x| x.token) else {
            // Others would miss changes to it.
            self.expose();
            return new();
        };
        let mut datasets = lock(&writable.datasets);
        datasets.retain(|(_, x)| x.strong_count() > 0);
        let known = datasets.iter().find(|x| x.0 == token);
        // Tokens are reused after deletion, when no state is left.
        if let Some(state) = known.and_then(|x| x.1.upgrade()) {
            return state;
        }
        let state = new();
        datasets.push((token, Arc::downgrade(&state)));
        state
    }

    pub(crate) fn is_writable(&self) -> bool {
        self.writable.is_some()
    }

    pub(crate) fn is_unsaved_copy(&self) -> bool {
        self.writable.as_ref().is_some_and(|x| x.is_unsaved_copy())
    }

    pub(crate) fn is_first_draft(&self) -> bool {
        let file = self.writable.as_ref();
        file.is_some_and(|x| !x.has_drafts.swap(true, SeqCst))
    }

    /// Only for new files.
    pub(crate) fn set_draft(&self) {
        if let Some(file) = &self.writable {
            let _ = file.postponed.set(Mutex::default());
        }
    }

    /// `None`: not a draft.
    pub(crate) fn postponed(&self) -> Option<MutexGuard<'_, Vec<Text>>> {
        Some(lock(self.writable.as_ref()?.postponed.get()?))
    }

    /// Call before giving out an HDF5 handle. Takes no lock.
    pub(crate) fn expose(&self) {
        if let Some(file) = &self.writable
            && !file.is_exposed.swap(true, SeqCst)
        {
            // Handles can outlive all states.
            std::mem::forget(file.clone());
        }
    }

    /// Call before adding `bytes` to the file. After an error nothing may be written.
    #[cfg(unix)]
    pub(crate) fn reserve(&self, location: &Location, bytes: u64) -> anyhow::Result<()> {
        match &self.writable {
            Some(file) => reserve(&mut lock(&file.reserved), location, bytes),
            None => Ok(()),
        }
    }

    #[cfg(not(unix))]
    #[expect(clippy::unnecessary_wraps, reason = "same as on unix")]
    pub(crate) fn reserve(&self, _: &Location, _: u64) -> anyhow::Result<()> {
        Ok(())
    }

    /// Call before HDF5 writes metadata: it writes the new size of the file before the file
    /// has that size. Killed in between, the file would be unreadable.
    #[cfg(unix)]
    pub(crate) fn extend(&self, location: &Location) {
        if let Some(file) = &self.writable
            && let Some(reserved) = &*lock(&file.reserved)
        {
            reserved.extend(location);
        }
    }

    #[cfg(not(unix))]
    pub(crate) fn extend(&self, _: &Location) {}

    /// Call before closing a handle. With the last one HDF5 closes the file, so this writes
    /// all changes in a safe order before.
    pub(crate) fn before_close(&self, location: &Location) {
        if let Some(file) = &self.writable
            && Arc::strong_count(file) == 1
            && file.process == std::process::id()
            && file.changes.started.load(SeqCst) > 0
        {
            self.extend(location);
            // Closing the file tries again and reports errors
            if location.file().and_then(|x| x.flush()).is_ok() {
                #[cfg(unix)]
                if let Some(reserved) = &*lock(&file.reserved) {
                    reserved.trim(location);
                }
            }
        }
    }

    /// Only one commit at a time.
    pub(crate) fn lock_commits(&self) -> Option<MutexGuard<'_, ()>> {
        self.writable.as_ref().map(|x| lock(&x.commits))
    }

    /// Call before any change except to dataset contents.
    pub(crate) fn change(&self) -> Change<'_> {
        Change::begin([self.writable.as_ref().map(|x| &x.changes), None])
    }

    pub(crate) fn delete<R>(&self, delete: impl FnOnce() -> R) -> R {
        let Some(file) = &self.writable else {
            return delete();
        };
        let _change = self.change();
        // HDF5 frees the space only without open handles.
        file.forget_datasets();
        let result = delete();
        // After the deletion, or old names could be looked up.
        file.deletions.fetch_add(1, SeqCst);
        result
    }

    /// Names are valid while this stays the same. `None` if unknown.
    pub(crate) fn deletions(&self) -> Option<u64> {
        match &self.writable {
            Some(file) if file.is_exposed.load(SeqCst) => None,
            Some(file) => Some(file.deletions.load(SeqCst)),
            None => Some(0),
        }
    }
}

impl WritableFile {
    /// Whether this is a fork of a process with unsaved changes. Closing the file
    /// here would write them a second time and damage it.
    fn is_unsaved_copy(&self) -> bool {
        self.process != std::process::id()
            && (self.changes.started.load(SeqCst) > 0 || self.is_exposed.load(SeqCst))
    }

    fn forget_datasets(&self) {
        let datasets: Vec<_> = lock(&self.datasets)
            .iter()
            .filter_map(|x| x.1.upgrade())
            .collect();
        for dataset in datasets {
            dataset.forget();
        }
    }
}

impl DatasetState {
    pub(crate) fn file(&self) -> &FileState {
        &self.file
    }

    pub(crate) fn dtype(&self) -> Option<ScalarType> {
        let (deletions, dtype) = (*lock(&self.dtype))?;
        (self.file.deletions() == Some(deletions)).then_some(dtype)
    }

    /// `deletions`: from before the dataset was opened. A later count could include the deletion
    /// of this dataset.
    pub(crate) fn set_dtype(&self, deletions: u64, dtype: ScalarType) {
        *lock(&self.dtype) = Some((deletions, dtype));
    }

    pub(crate) fn snapshot(&self) -> Option<Snapshot<'_>> {
        Snapshot::new(&self.file, &self.changes)
    }

    pub(crate) fn file_snapshot(&self) -> Option<Snapshot<'_>> {
        let changes = self.file.writable.as_ref().map(|x| &x.changes);
        Snapshot::new(&self.file, changes.unwrap_or(&self.changes))
    }

    pub(crate) fn change(&self) -> Change<'_> {
        let file = self.file.writable.as_ref();
        Change::begin([file.map(|x| &x.changes), file.map(|_| &self.changes)])
    }

    pub(crate) fn dataset(&self) -> Option<Dataset> {
        #[cfg(unix)]
        return lock(&self.found).dataset();
        #[cfg(not(unix))]
        None
    }

    fn forget(&self) {
        #[cfg(unix)]
        std::mem::take(&mut *lock(&self.found));
    }
}

/// Ignores poisoning: values stay valid after a panic.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}
