use std::fs::File;
use std::io::Result;

/// Until it is dropped, or the process ends.
pub struct FileLock<'a> {
    file: &'a File,
    /// Not all systems have locks.
    pub is_held: bool,
}

impl<'a> FileLock<'a> {
    /// `None` if another program has the file open.
    ///
    /// # Errors
    ///
    /// Returns an error if the system fails to lock the file.
    #[cfg(unix)]
    pub fn new(file: &'a File, is_exclusive: bool) -> Result<Option<Self>> {
        let kind = if is_exclusive {
            libc::LOCK_EX
        } else {
            libc::LOCK_SH
        };
        let status = flock(file, kind | libc::LOCK_NB);
        let is_held = match status.map_err(|e| (e.raw_os_error(), e)) {
            Ok(()) => true,
            Err((Some(libc::EWOULDBLOCK), _)) => return Ok(None),
            Err((Some(libc::ENOSYS | libc::ENOLCK | libc::ENOTSUP), _)) => false,
            Err((_, error)) => return Err(error),
        };
        Ok(Some(Self { file, is_held }))
    }

    /// # Errors
    ///
    /// None.
    #[cfg(not(unix))]
    pub fn new(file: &'a File, _is_exclusive: bool) -> Result<Option<Self>> {
        let is_held = false;
        Ok(Some(Self { file, is_held }))
    }
}

#[cfg(unix)]
impl Drop for FileLock<'_> {
    fn drop(&mut self) {
        if self.is_held {
            let _ = flock(self.file, libc::LOCK_UN);
        }
    }
}

/// # Errors
///
/// Returns the error of `flock`.
#[cfg(unix)]
pub fn flock(file: &File, operation: i32) -> Result<()> {
    use std::os::fd::AsRawFd;
    // SAFETY: open file.
    if unsafe { libc::flock(file.as_raw_fd(), operation) } == 0 {
        return Ok(());
    }
    Err(std::io::Error::last_os_error())
}
