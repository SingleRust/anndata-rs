//! Space on the disk.

use std::{fs::File, io, os::fd::AsRawFd};

/// `false` if the disk has the space now, but it can't be reserved.
pub(super) fn allocate(file: &File, start: u64, end: u64) -> io::Result<bool> {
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
            return Ok(true);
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

    check_free_space(file, end)?;
    Ok(false)
}

pub(super) fn check_free_space(file: &File, end: u64) -> io::Result<()> {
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
