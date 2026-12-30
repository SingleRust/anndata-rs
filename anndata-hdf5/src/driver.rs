//! A file driver for HDF5 with which a flush writes everything or nothing.
//!
//! HDF5 changes its metadata in place, with many writes in any order. If the program is killed
//! in between, the file can be unreadable. Here:
//!
//! - Array data goes to the file directly. Nothing refers to it before the next flush.
//! - Metadata, also variable-length text, stays in memory until the flush. Then it goes to a
//!   [`journal`](crate::journal), and to the file.
//!
//! So space must not get new data before the flush after which nothing refers to it.
//!
//! HDF5 loses data or crashes if writing fails. So it never gets these errors:
//!
//! - Space on the disk is reserved before.
//! - What cannot be written stays in memory. The next flush tries it again, and fails if this is
//!   still not possible.

mod callbacks;
mod file;
mod space;
mod superblock;

use anyhow::{Context, Result, bail};
use callbacks::driver;
use file::OpenFile;
use hdf5::{File as H5File, Location, from_id};
use hdf5_sys::{
    h5f::{
        H5F_ACC_EXCL, H5F_ACC_RDONLY, H5F_ACC_RDWR, H5F_ACC_TRUNC, H5Fcreate, H5Fget_vfd_handle,
        H5Fopen,
    },
    h5p::{H5P_DEFAULT, H5Pset_driver},
};
use std::{
    ffi::CString,
    io,
    os::unix::ffi::OsStrExt,
    path::Path,
    ptr::{null, null_mut},
    sync::{Mutex, PoisonError},
};

pub(crate) enum Mode {
    Read,
    Write,
    Create,
    /// For drafts: must not exist, and has no journal.
    CreateTemporary,
}

/// Same as in `hdf5`, but with this driver.
pub(crate) fn open(path: &Path, mode: &Mode) -> Result<H5File> {
    let standard = || {
        Ok(match mode {
            Mode::Read => H5File::open(path)?,
            Mode::Write => H5File::open_rw(path)?,
            Mode::Create => H5File::create(path)?,
            Mode::CreateTemporary => H5File::create_excl(path)?,
        })
    };
    let Some(driver) = driver() else {
        return standard();
    };
    let mut options = H5File::with_options();
    let access = options.access_plist().finish()?;
    let creation = options.create_plist().finish()?;
    let name = CString::new(path.as_os_str().as_bytes())?;
    let (name, creation) = (name.as_ptr(), creation.id());

    let _guard = hdf5_sys::LOCK.lock();
    take_error();
    // SAFETY: valid string and property lists.
    let id = unsafe {
        if H5Pset_driver(access.id(), driver, null()) < 0 {
            return standard();
        }
        let access = access.id();
        match mode {
            Mode::Read => H5Fopen(name, H5F_ACC_RDONLY, access),
            Mode::Write => H5Fopen(name, H5F_ACC_RDWR, access),
            Mode::Create => H5Fcreate(name, H5F_ACC_TRUNC, creation, access),
            Mode::CreateTemporary => H5Fcreate(name, H5F_ACC_EXCL, creation, access),
        }
    };
    if id < 0 {
        if let Some(error) = take_error() {
            bail!(error);
        }
        // For its error message, and for files that start with something large
        return standard();
    }
    // SAFETY: a new id, which nothing else closes.
    let file = unsafe { from_id::<H5File>(id) }?;
    if matches!(mode, Mode::CreateTemporary) {
        with(&file, |x| x.is_temporary = true);
    }
    Ok(file)
}

/// Write all changes, or return an error and try it again with the next flush.
pub(crate) fn flush(location: &Location) -> Result<()> {
    let _guard = hdf5_sys::LOCK.lock();
    take_error();
    let result = location.file()?.flush();
    match take_error() {
        Some(error) => bail!(error),
        None => Ok(result?),
    }
}

pub(crate) fn close(file: H5File) -> Result<()> {
    let _guard = hdf5_sys::LOCK.lock();
    take_error();
    let result = file.close();
    match take_error() {
        Some(error) => bail!(error),
        None => Ok(result?),
    }
}

/// Whether flushes of this file write everything or nothing.
pub(crate) fn is_used_for(location: &Location) -> bool {
    with(location, |_| ()).is_some()
}

/// Whether HDF5 wrote metadata that is not in the file yet.
pub(crate) fn has_unwritten(location: &Location) -> bool {
    with(location, |x| !x.pages.is_empty()).unwrap_or(false)
}

/// Make sure that the file can grow by `bytes`. After an error nothing may be written.
pub(crate) fn reserve(location: &Location, bytes: u64) -> Result<()> {
    let result = with(location, |x| {
        let result = x.check().and_then(|()| x.reserve(bytes));
        result.map_err(|e| (e, x.path()))
    });
    if let Some(Err((error, path))) = result {
        let mb = bytes.div_ceil(1 << 20);
        return Err(error).with_context(|| format!("cannot write {mb} MB to {path}"));
    }
    Ok(())
}

/// Files that HDF5 has open: address of the descriptor, which HDF5 gives out, and file id.
static OPEN: Mutex<Vec<(usize, FileId)>> = Mutex::new(Vec::new());

/// Reasons that HDF5 does not know.
static ERROR: Mutex<Option<String>> = Mutex::new(None);

/// Device and number.
type FileId = (u64, u64);

fn take_error() -> Option<String> {
    lock(&ERROR).take()
}

/// Ignores poisoning: values stay valid after a panic.
fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// `None` if the file has another driver.
fn with<R>(location: &Location, work: impl FnOnce(&mut OpenFile) -> R) -> Option<R> {
    let _guard = hdf5_sys::LOCK.lock();
    let file = location.file().ok()?;
    let mut handle = null_mut();
    // SAFETY: open file, valid pointer.
    let status = unsafe { H5Fget_vfd_handle(file.id(), H5P_DEFAULT, &raw mut handle) };
    if status < 0 || !lock(&OPEN).iter().any(|x| x.0 == handle.addr()) {
        return None;
    }
    // SAFETY: from `handle` below, and HDF5 calls nothing else while its lock is held.
    let file = unsafe {
        let start = handle.byte_sub(std::mem::offset_of!(OpenFile, descriptor));
        &mut *start.cast::<OpenFile>()
    };
    Some(work(file))
}

/// Called before each change on the disk, with the position and content of what is written.
#[cfg(not(test))]
#[allow(clippy::unnecessary_wraps, reason = "tests return errors")]
pub(crate) fn before_change(_: &Path, _: Option<(u64, &[u8])>) -> io::Result<()> {
    Ok(())
}

#[cfg(test)]
pub(crate) use tests::before_change;
#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "test code")]
pub(crate) mod tests;
