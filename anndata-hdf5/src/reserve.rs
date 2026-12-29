//! HDF5 can't handle a full disk: the whole file becomes unreadable, and closing it can
//! crash. So space is reserved before HDF5 needs it, and an error leaves the file as it was.
//!
//! - Linux: `fallocate`, exact.
//! - Other systems, and file systems without it: the free space is checked.

use crate::direct::duplicate_handle;
use anyhow::{Context, Result};
use hdf5::Location;
use std::{fs::File, io, os::fd::AsRawFd};

/// For metadata, which HDF5 writes later.
const METADATA: u64 = 1 << 17;

pub(crate) struct Reserved {
    file: File,
    end: u64,
    process: u32,
}

impl Reserved {
    /// Make the file as long as HDF5 will write that it is.
    pub(crate) fn extend(&self, location: &Location) {
        let _guard = hdf5_sys::LOCK.lock();
        if self.process == std::process::id()
            && let Ok(file) = location.file()
            && let Ok(metadata) = self.file.metadata()
            && metadata.len() < file.size()
        {
            let _ = self.file.set_len(file.size());
        }
    }

    /// Call after the last flush, in which HDF5 frees space at the end without cutting the file.
    pub(crate) fn trim(&self, location: &Location) {
        let _guard = hdf5_sys::LOCK.lock();
        if self.process == std::process::id()
            && let Ok(file) = location.file()
            && let Ok(metadata) = self.file.metadata()
            && metadata.len() > file.size()
        {
            let _ = self.file.set_len(file.size());
        }
    }
}

impl Drop for Reserved {
    /// Free what was not used.
    fn drop(&mut self) {
        let _guard = hdf5_sys::LOCK.lock();
        // Forks share the file with their parent, which can still write.
        if self.process == std::process::id()
            && let Ok(metadata) = self.file.metadata()
            && metadata.len() < self.end
        {
            let _ = self.file.set_len(metadata.len());
        }
    }
}

/// Make sure that the file can grow by `bytes`.
pub(crate) fn reserve(
    reserved: &mut Option<Reserved>,
    location: &Location,
    bytes: u64,
) -> Result<()> {
    let _guard = hdf5_sys::LOCK.lock();
    let file = location.file()?;
    let end = file.size().saturating_add(bytes).saturating_add(METADATA);
    let reserved = if let Some(x) = reserved {
        x
    } else {
        let Some(handle) = duplicate_handle(&file) else {
            return Ok(());
        };
        let end = handle.metadata()?.len().min(file.size());
        reserved.insert(Reserved {
            file: handle,
            end,
            process: std::process::id(),
        })
    };
    if reserved.end >= end {
        return Ok(());
    }
    // A bit more, for the next small changes
    let ends = [end.saturating_add(4 * METADATA), end];
    let mut result = Ok(());
    for end in ends {
        result = allocate(&reserved.file, reserved.end, end);
        if result.is_ok() {
            reserved.end = end;
            break;
        }
    }
    result.with_context(|| {
        let mb = bytes.div_ceil(1 << 20);
        format!("no space to write {mb} MB to {}", file.filename())
    })
}

fn allocate(file: &File, start: u64, end: u64) -> io::Result<()> {
    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: valid pointer.
    let status = unsafe { libc::getrlimit(libc::RLIMIT_FSIZE, &raw mut limit) };
    #[allow(clippy::unnecessary_cast, reason = "depends on the system")]
    if status == 0 && limit.rlim_cur != libc::RLIM_INFINITY && end > limit.rlim_cur as u64 {
        return Err(io::Error::from_raw_os_error(libc::EFBIG));
    }

    #[cfg(target_os = "linux")]
    loop {
        let to_offset = |x: u64| libc::off64_t::try_from(x).map_err(io::Error::other);
        let (offset, len) = (to_offset(start)?, to_offset(end - start)?);
        // SAFETY: open file. The size stays, so HDF5 does not notice.
        let status =
            unsafe { libc::fallocate64(file.as_raw_fd(), libc::FALLOC_FL_KEEP_SIZE, offset, len) };
        if status == 0 {
            return Ok(());
        }
        let error = io::Error::last_os_error();
        match error.raw_os_error() {
            Some(libc::EINTR) => {}
            Some(libc::ENOSPC | libc::EDQUOT | libc::EFBIG | libc::EIO) => return Err(error),
            // Not supported
            _ => break,
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = start;

    check_free_space(file, end)
}

fn check_free_space(file: &File, end: u64) -> io::Result<()> {
    let mut info = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    // SAFETY: open file, valid pointer.
    if unsafe { libc::fstatvfs(file.as_raw_fd(), info.as_mut_ptr()) } != 0 {
        return Ok(());
    }
    // SAFETY: filled by the call.
    let info = unsafe { info.assume_init() };
    #[allow(
        clippy::unnecessary_cast,
        clippy::useless_conversion,
        reason = "depends on the system"
    )]
    let (total, free, size) = (
        info.f_blocks as u64,
        info.f_bavail as u64,
        info.f_frsize as u64,
    );
    let needed = end.saturating_sub(file.metadata()?.len());
    // Some file systems don't know
    if total > 0 && free.saturating_mul(size) < needed {
        return Err(io::Error::from_raw_os_error(libc::ENOSPC));
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "test code")]
mod tests {
    use super::*;
    use std::os::unix::fs::MetadataExt;

    #[test]
    fn test_reserve() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.h5");
        let file = hdf5::File::create(&path).unwrap();
        file.flush().unwrap();
        let size = std::fs::metadata(&path).unwrap().len();
        let mut reserved = None;
        reserve(&mut reserved, &file, 1 << 20).unwrap();
        let end = reserved.as_ref().unwrap().end;
        assert!(end > 1 << 20);
        // Enough is left
        reserve(&mut reserved, &file, 1 << 10).unwrap();
        assert_eq!(reserved.as_ref().unwrap().end, end);

        // More than any disk has
        let error = reserve(&mut reserved, &file, 1 << 60).unwrap_err();
        assert!(error.to_string().contains("no space"), "{error}");
        assert_eq!(reserved.as_ref().unwrap().end, end);
        assert!(check_free_space(&reserved.as_ref().unwrap().file, 1 << 60).is_err());
        assert!(check_free_space(&reserved.as_ref().unwrap().file, size).is_ok());

        // The size stays the same, and the unused space is freed
        assert_eq!(std::fs::metadata(&path).unwrap().len(), size);
        drop(file);
        drop(reserved);
        let metadata = std::fs::metadata(&path).unwrap();
        assert_eq!(metadata.len(), size);
        assert!(metadata.blocks() * 512 < 1 << 16, "{}", metadata.blocks());
        assert!(hdf5::File::open(&path).is_ok());
    }
}
