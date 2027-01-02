//! The file, without HDF5.

use crate::state::Snapshot;
use std::{
    fs::File,
    io::ErrorKind,
    mem::MaybeUninit,
    os::fd::{AsRawFd, BorrowedFd},
};

/// File descriptor for one read.
pub(super) struct OpenFile<'a> {
    pub(super) file: File,
    pub(super) snapshot: Snapshot<'a>,
}

impl OpenFile<'_> {
    pub(super) fn size(&self) -> Option<u64> {
        Some(self.file.metadata().ok()?.len())
    }

    /// Fill `out`. Fails if the file changed since the snapshot.
    pub(super) fn read_into(&self, mut offset: u64, mut out: &mut [MaybeUninit<u8>]) -> Option<()> {
        // Some systems refuse more than 2 GiB at once.
        const MAX_BYTES: usize = 1 << 30;
        while !out.is_empty() {
            let n = out.len().min(MAX_BYTES);
            let position = offset.try_into().ok()?;
            let file = self.file.as_raw_fd();
            // SAFETY: the descriptor is open, `out` has room for `n` bytes.
            let n = unsafe { libc::pread(file, out.as_mut_ptr().cast(), n, position) };
            match usize::try_from(n) {
                Ok(0) => return None,
                Ok(n) => {
                    offset += n as u64;
                    out = &mut out[n..];
                }
                Err(_) if std::io::Error::last_os_error().kind() == ErrorKind::Interrupted => {}
                Err(_) => return None,
            }
        }
        self.snapshot.is_current().then_some(())
    }

    pub(super) fn read(&self, offset: u64, size: usize, out: &mut Vec<u8>) -> Option<()> {
        out.clear();
        out.reserve(size);
        self.read_into(offset, &mut out.spare_capacity_mut()[..size])?;
        // SAFETY: fully written.
        unsafe { out.set_len(size) };
        Some(())
    }
}

/// Duplicate HDF5's descriptor: same file even if the path was replaced.
pub(crate) fn duplicate_handle(file: &hdf5::File) -> Option<File> {
    let mut handle = std::ptr::null_mut();
    // SAFETY: open file, sec2 handles are descriptor pointers, caller holds the HDF5 lock.
    unsafe {
        let status = hdf5_sys::h5f::H5Fget_vfd_handle(
            file.id(),
            hdf5_sys::h5p::H5P_DEFAULT,
            &raw mut handle,
        );
        if status < 0 || handle.is_null() {
            return None;
        }
        let fd = BorrowedFd::borrow_raw(*handle.cast::<std::os::fd::RawFd>());
        fd.try_clone_to_owned().ok().map(File::from)
    }
}
