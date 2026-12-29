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

use crate::journal::{
    HDF5_SIGNATURE, Journal, PAGE, PAGE_BYTES, Places, finish, read_at, to_usize, write_at,
};
use anndata::backend::flock;
use anyhow::{Context, Result, bail};
use hdf5::{File as H5File, Location, from_id};
use hdf5_sys::{
    h5::{H5get_libversion, haddr_t, hbool_t, herr_t},
    h5f::{
        H5F_ACC_CREAT, H5F_ACC_EXCL, H5F_ACC_RDONLY, H5F_ACC_RDWR, H5F_ACC_TRUNC, H5Fcreate,
        H5Fget_vfd_handle, H5Fopen,
    },
    h5fd::{
        H5FD_FEAT_ACCUMULATE_METADATA, H5FD_FEAT_AGGREGATE_METADATA, H5FD_FEAT_AGGREGATE_SMALLDATA,
        H5FD_FEAT_DATA_SIEVE, H5FD_FEAT_DEFAULT_VFD_COMPATIBLE, H5FD_FEAT_POSIX_COMPAT_HANDLE,
        H5FDregister,
    },
    h5i::hid_t,
    h5p::{H5P_DEFAULT, H5Pget_file_locking, H5Pset_driver},
};
use log::{error, warn};
use std::{
    collections::{BTreeMap, btree_map::Entry},
    ffi::{CStr, CString, OsStr, c_char, c_int, c_uint, c_ulong, c_void},
    fs::{File, OpenOptions},
    io::{self, ErrorKind},
    mem::take,
    os::{
        fd::AsRawFd,
        unix::{
            ffi::OsStrExt,
            fs::{MetadataExt, OpenOptionsExt},
        },
    },
    path::{Path, PathBuf},
    ptr::{null, null_mut},
    sync::{Mutex, OnceLock, PoisonError},
};

/// Reserved for metadata, which HDF5 writes later.
const METADATA: u64 = 1 << 17;
/// Array data that is kept in memory after errors.
const MAX_KEPT: usize = 1 << 26;

/// Type of memory.
const RAW: c_int = 3;
const N_TYPES: usize = 7;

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

#[repr(C)]
struct OpenFile {
    /// `H5FD_t`, which HDF5 fills. Has 80 bytes.
    base: [u64; 16],
    descriptor: c_int,
    file: File,
    path: PathBuf,
    places: Places,
    process: u32,
    is_writable: bool,
    is_temporary: bool,
    ignores_locks: bool,
    /// Position of the HDF5 signature.
    start: u64,
    /// Up to where HDF5 uses the file.
    used: u64,
    /// The length for HDF5. The file gets it with the next flush.
    length: u64,
    /// The length on the disk, if nobody else writes.
    written: u64,
    /// Length after the last flush. Nothing refers to what comes later.
    flushed: u64,
    /// Up to where the disk has space for the file.
    reserved: u64,
    /// What is not in the file yet, by page number. Before `flushed`, except after errors.
    pages: BTreeMap<u64, Box<[u8; PAGE]>>,
    /// Array data in `pages`.
    n_kept: usize,
    /// Whether HDF5 wrote all of its changes.
    is_complete: bool,
    /// Owner of the journal, if the file only has a part of it.
    unfinished: Option<String>,
    /// Why changes are lost.
    broken: Option<String>,
}

impl OpenFile {
    fn open(path: &Path, flags: c_uint) -> io::Result<Self> {
        let is_writable = flags & H5F_ACC_RDWR != 0;
        let is_new = flags & (H5F_ACC_TRUNC | H5F_ACC_EXCL) != 0;
        let mut options = OpenOptions::new();
        options.read(true).write(is_writable);
        if flags & H5F_ACC_EXCL != 0 {
            // A draft has data that others may not be allowed to read
            options.create_new(true).mode(0o600);
        } else if flags & H5F_ACC_CREAT != 0 {
            options.create(true).truncate(flags & H5F_ACC_TRUNC != 0);
        } else if is_writable {
            options.truncate(flags & H5F_ACC_TRUNC != 0);
        }
        let file = options.open(path)?;
        let metadata = file.metadata()?;
        let places = Places::new(path, &metadata);
        let mut start = 0;
        if is_new {
            places.remove();
        } else {
            let id = (metadata.dev(), metadata.ino());
            let is_open = lock(&OPEN).iter().any(|x| x.1 == id);
            match finish(&file, path, &places, is_writable, is_open)? {
                Some(x) => start = x,
                None if is_open => {}
                None => return Err(ErrorKind::Unsupported.into()),
            }
        }
        let length = file.metadata()?.len();
        Ok(Self {
            base: [0; 16],
            descriptor: file.as_raw_fd(),
            file,
            path: path.to_owned(),
            places,
            process: std::process::id(),
            is_writable,
            is_temporary: false,
            ignores_locks: false,
            start,
            used: 0,
            length,
            written: length,
            flushed: length,
            reserved: 0,
            pages: BTreeMap::new(),
            n_kept: 0,
            is_complete: false,
            unfinished: None,
            broken: None,
        })
    }

    fn path(&self) -> String {
        self.path.display().to_string()
    }

    /// Forks share the file with their parent, which can still write. They get their own view.
    fn is_fork(&self) -> bool {
        self.process != std::process::id()
    }

    /// Whether changes can be written.
    fn check(&self) -> io::Result<()> {
        if let Some(error) = &self.broken {
            return Err(io::Error::other(format!(
                "earlier changes are lost: {error}. Open the file again"
            )));
        }
        if self.is_fork() {
            return Err(io::Error::other(
                "it was opened before this process was forked",
            ));
        }
        Ok(())
    }

    /// Like the file is without the mark of an unfinished flush.
    fn read_file(&self, start: u64, buffer: &mut [u8]) -> io::Result<()> {
        read_at(&self.file, start, buffer)?;
        if self.unfinished.is_some() {
            for (i, x) in (self.start..).zip(HDF5_SIGNATURE) {
                let i = i.checked_sub(start).map(to_usize);
                if let Some(old) = i.and_then(|i| buffer.get_mut(i)) {
                    *old = *x;
                }
            }
        }
        Ok(())
    }

    fn read(&self, start: u64, buffer: &mut [u8]) -> io::Result<()> {
        if let Some(error) = &self.broken {
            return Err(io::Error::other(error.clone()));
        }
        self.read_file(start, buffer)?;
        for (number, page) in self.pages.range(numbers(start, buffer.len())) {
            let (from, to) = overlap(*number, start, buffer.len());
            buffer[to].copy_from_slice(&page[from]);
        }
        Ok(())
    }

    fn write(&mut self, is_raw: bool, start: u64, data: &[u8]) -> io::Result<()> {
        self.length = self.length.max(start + data.len() as u64);
        let changed = (start == self.start).then(|| without_open_flag(data));
        let data = changed.as_ref().and_then(Option::as_deref).unwrap_or(data);
        if self.is_fork() {
            return self.keep(start, data, true);
        }
        let n_kept = if is_raw || self.is_temporary {
            0
        } else {
            let new = self.flushed.next_multiple_of(PAGE_BYTES);
            data.len().min(to_usize(new.saturating_sub(start)))
        };
        let (kept, direct) = data.split_at(n_kept);
        if !kept.is_empty() {
            self.keep(start, kept, false)?;
        }
        if direct.is_empty() {
            return Ok(());
        }
        let start = start + n_kept as u64;
        if write_at(&self.file, &self.path, start, direct).is_err() {
            return self.keep(start, direct, true);
        }
        self.written = self.written.max(start + direct.len() as u64);
        for (number, page) in self.pages.range_mut(numbers(start, direct.len())) {
            let (to, from) = overlap(*number, start, direct.len());
            page[to].copy_from_slice(&direct[from]);
        }
        Ok(())
    }

    /// Write it with the next flush. `is_extra`: usually it is not kept.
    fn keep(&mut self, start: u64, data: &[u8], is_extra: bool) -> io::Result<()> {
        if is_extra {
            self.n_kept += data.len();
            if self.n_kept > MAX_KEPT {
                return Err(io::Error::other("too much could not be written"));
            }
        }
        for number in numbers(start, data.len()) {
            let (to, from) = overlap(number, start, data.len());
            if !self.pages.contains_key(&number) {
                let mut page = Box::new([0; PAGE]);
                if to.len() < PAGE {
                    self.read_file(number * PAGE_BYTES, &mut *page)?;
                }
                self.pages.insert(number, page);
            }
            if let Entry::Occupied(mut page) = self.pages.entry(number) {
                page.get_mut()[to].copy_from_slice(&data[from]);
            }
        }
        Ok(())
    }

    /// All or nothing, also if the program is killed or this fails.
    fn flush(&mut self) -> io::Result<()> {
        if !self.is_writable || (self.pages.is_empty() && self.is_fork()) {
            return Ok(());
        }
        self.check()?;
        // Never shorter than the metadata says
        if self.written < self.length {
            self.set_len()?;
        }
        if !self.pages.is_empty() || self.unfinished.is_some() {
            let owner = self.unfinished.as_ref();
            let journal = Journal::new(&self.pages, self.length, owner, |start, buffer| {
                self.read_file(start, buffer)
            })?;
            let is_saved = !self.is_temporary && (owner.is_some() || journal.is_needed());
            if is_saved {
                journal.save(&self.places, owner.is_some())?;
                self.unfinished = Some(journal.owner.clone());
            }
            journal.apply(&self.file, &self.path, is_saved)?;
            self.unfinished = None;
            self.pages.clear();
            self.n_kept = 0;
            if is_saved {
                before_change(&self.path, None)?;
                self.places.remove();
            }
        }
        if self.written > self.length {
            // Also frees the reserved space
            self.set_len()?;
            self.reserved = self.reserved.min(self.length);
        }
        if !self.is_temporary {
            self.flushed = self.length;
        }
        Ok(())
    }

    fn set_len(&mut self) -> io::Result<()> {
        before_change(&self.path, None)?;
        self.file.set_len(self.length)?;
        self.written = self.length;
        Ok(())
    }

    fn close(mut self) -> io::Result<()> {
        if !self.is_writable || self.is_fork() {
            return Ok(());
        }
        self.flush()?;
        if self.reserved > self.length {
            self.set_len()?;
        }
        Ok(())
    }

    fn reserve(&mut self, bytes: u64) -> io::Result<()> {
        if self.reserved == 0 {
            self.reserved = self.file.metadata()?.len().min(self.used);
        }
        let end = self.used.max(self.length);
        let end = end.saturating_add(bytes).saturating_add(METADATA);
        if self.reserved >= end {
            return Ok(());
        }
        // A bit more, for the next small changes
        let more = end.saturating_add(4 * METADATA);
        let (end, is_allocated) = match allocate(&self.file, self.reserved, more) {
            Ok(x) => (more, x),
            Err(_) => (end, allocate(&self.file, self.reserved, end)?),
        };
        if is_allocated {
            self.reserved = end;
        }
        Ok(())
    }
}

/// Heaps have the text of several objects, but HDF5 says that they are array data.
fn is_heap(data: &[u8]) -> bool {
    data.starts_with(b"GCOL\x01") && data.len() >= PAGE
}

/// In its latest format, HDF5 marks files that are open for writing. If the program is killed,
/// the mark stays, and HDF5 refuses to open the file. But here it is complete, and has a lock.
fn without_open_flag(superblock: &[u8]) -> Option<Vec<u8>> {
    const FLAGS: usize = 11;
    const IS_OPEN: u8 = 1;
    let (start, sum) = superblock.split_at_checked(44)?;
    let is_open = start.starts_with(HDF5_SIGNATURE)
        && matches!(start[8..10], [3, 8])
        && start[FLAGS] == IS_OPEN
        && sum.starts_with(&hdf5_checksum(start).to_le_bytes());
    is_open.then(|| {
        let mut changed = superblock.to_vec();
        changed[FLAGS] = 0;
        let sum = hdf5_checksum(&changed[..44]);
        changed[44..48].copy_from_slice(&sum.to_le_bytes());
        changed
    })
}

/// `lookup3` by Bob Jenkins, as in HDF5.
fn hdf5_checksum(bytes: &[u8]) -> u32 {
    let n = u32::try_from(bytes.len()).unwrap_or_default();
    let [mut a, mut b, mut c] = [0xdead_beef_u32.wrapping_add(n); 3];
    let mut blocks = bytes.chunks(12).peekable();
    while let Some(block) = blocks.next() {
        let mut words = [0_u32; 3];
        for (i, x) in block.iter().enumerate() {
            words[i / 4] |= u32::from(*x) << (8 * (i % 4));
        }
        a = a.wrapping_add(words[0]);
        b = b.wrapping_add(words[1]);
        c = c.wrapping_add(words[2]);
        if blocks.peek().is_some() {
            for [r1, r2, r3] in [[4, 6, 8], [16, 19, 4]] {
                a = a.wrapping_sub(c) ^ c.rotate_left(r1);
                c = c.wrapping_add(b);
                b = b.wrapping_sub(a) ^ a.rotate_left(r2);
                a = a.wrapping_add(c);
                c = c.wrapping_sub(b) ^ b.rotate_left(r3);
                b = b.wrapping_add(a);
            }
        }
    }
    for [r1, r2, r3] in [[14, 11, 25], [16, 4, 14]] {
        c = (c ^ b).wrapping_sub(b.rotate_left(r1));
        a = (a ^ c).wrapping_sub(c.rotate_left(r2));
        b = (b ^ a).wrapping_sub(a.rotate_left(r3));
    }
    (c ^ b).wrapping_sub(b.rotate_left(24))
}

/// Pages with a part of the data.
fn numbers(start: u64, len: usize) -> std::ops::Range<u64> {
    start / PAGE_BYTES..(start + len as u64).div_ceil(PAGE_BYTES)
}

/// The part of a page and of data from `start` that are the same bytes.
fn overlap(page: u64, start: u64, len: usize) -> (std::ops::Range<usize>, std::ops::Range<usize>) {
    let page = page * PAGE_BYTES;
    let from = page.max(start);
    let to = (page + PAGE_BYTES).min(start + len as u64);
    let part = |origin: u64| to_usize(from - origin)..to_usize(to - origin);
    (part(page), part(start))
}

/// Called before each change on the disk, with the position and content of what is written.
#[cfg(not(test))]
#[allow(clippy::unnecessary_wraps, reason = "tests return errors")]
pub(crate) fn before_change(_: &Path, _: Option<(u64, &[u8])>) -> io::Result<()> {
    Ok(())
}

#[cfg(test)]
pub(crate) use tests::before_change;

/// `false` if the disk has the space now, but it can't be reserved.
fn allocate(file: &File, start: u64, end: u64) -> io::Result<bool> {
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

/// `H5FD_class_t` since HDF5 1.14, which `hdf5_sys` does not have completely.
#[repr(C)]
struct Class {
    version: c_uint,
    value: c_int,
    name: *const c_char,
    max_address: haddr_t,
    close_degree: c_int,
    terminate: Unused,
    superblock: [Unused; 3],
    access_size: usize,
    access: [Unused; 3],
    transfer_size: usize,
    transfer: [Unused; 2],
    open: unsafe extern "C" fn(*const c_char, c_uint, hid_t, haddr_t) -> *mut OpenFile,
    close: unsafe extern "C" fn(*mut OpenFile) -> herr_t,
    compare: unsafe extern "C" fn(*const OpenFile, *const OpenFile) -> c_int,
    query: unsafe extern "C" fn(*const OpenFile, *mut c_ulong) -> herr_t,
    type_map: Unused,
    allocate: Unused,
    free: Unused,
    get_used: unsafe extern "C" fn(*const OpenFile, c_int) -> haddr_t,
    set_used: unsafe extern "C" fn(*mut OpenFile, c_int, haddr_t) -> herr_t,
    get_length: unsafe extern "C" fn(*const OpenFile, c_int) -> haddr_t,
    handle: unsafe extern "C" fn(*mut OpenFile, hid_t, *mut *mut c_void) -> herr_t,
    read: unsafe extern "C" fn(*mut OpenFile, c_int, hid_t, haddr_t, usize, *mut c_void) -> herr_t,
    write:
        unsafe extern "C" fn(*mut OpenFile, c_int, hid_t, haddr_t, usize, *const c_void) -> herr_t,
    several: [Unused; 4],
    flush: unsafe extern "C" fn(*mut OpenFile, hid_t, bool) -> herr_t,
    truncate: unsafe extern "C" fn(*mut OpenFile, hid_t, bool) -> herr_t,
    lock: unsafe extern "C" fn(*mut OpenFile, bool) -> herr_t,
    unlock: unsafe extern "C" fn(*mut OpenFile) -> herr_t,
    delete: Unused,
    control: Unused,
    free_lists: [c_int; N_TYPES],
}

/// A function that HDF5 does not need.
type Unused = *const c_void;

/// `None` for other versions of HDF5.
fn driver() -> Option<hid_t> {
    static DRIVER: OnceLock<Option<hid_t>> = OnceLock::new();
    *DRIVER.get_or_init(|| {
        let _guard = hdf5_sys::LOCK.lock();
        let mut version = [0; 3];
        let [major, minor, patch] = &mut version;
        // SAFETY: valid pointers.
        let status = unsafe { H5get_libversion(major, minor, patch) };
        let is_known = matches!(version, [1, 14, _] | [2, ..]);
        let class = Class {
            // HDF5 refuses it if the layout is different
            version: 1,
            // For drivers that are not registered with the HDF Group
            value: 397,
            name: c"anndata-rs".as_ptr(),
            max_address: i64::MAX as u64,
            close_degree: 1,
            terminate: null(),
            superblock: [null(); 3],
            access_size: 0,
            access: [null(); 3],
            transfer_size: 0,
            transfer: [null(); 2],
            open: open_file,
            close: close_file,
            compare,
            query,
            type_map: null(),
            allocate: null(),
            free: null(),
            get_used,
            set_used,
            get_length,
            handle,
            read,
            write,
            several: [null(); 4],
            flush: flush_file,
            truncate,
            lock: lock_file,
            unlock: unlock_file,
            delete: null(),
            control: null(),
            // As in the standard driver: one for array data and strings, one for the rest
            free_lists: [1, 1, 1, 3, 3, 1, 1],
        };
        // SAFETY: same layout, and HDF5 makes a copy.
        let register = || unsafe { H5FDregister((&raw const class).cast()) };
        let id = (status >= 0 && is_known).then(register).filter(|x| *x >= 0);
        if id.is_none() {
            warn!("HDF5 {version:?} is unknown: files can break if a program is killed");
        }
        id
    })
}

// SAFETY of all below: HDF5 calls them one at a time, with pointers from `open_file`.

unsafe extern "C" fn open_file(
    name: *const c_char,
    flags: c_uint,
    access: hid_t,
    _: haddr_t,
) -> *mut OpenFile {
    let path = Path::new(OsStr::from_bytes(
        unsafe { CStr::from_ptr(name) }.to_bytes(),
    ));
    let result = OpenFile::open(path, flags).and_then(|x| Ok((x.file.metadata()?, x)));
    let has_message = |x: &io::Error| x.get_ref().is_some();
    *lock(&ERROR) = match &result {
        Err(e) if has_message(e) => Some(e.to_string()),
        _ => None,
    };
    let Ok((metadata, mut file)) = result else {
        return null_mut();
    };
    let (mut has_locks, mut ignores_locks): (hbool_t, hbool_t) = (1, 0);
    unsafe { H5Pget_file_locking(access, &raw mut has_locks, &raw mut ignores_locks) };
    file.ignores_locks = match std::env::var("HDF5_USE_FILE_LOCKING").as_deref() {
        Ok("BEST_EFFORT") => true,
        Ok("TRUE" | "1") => false,
        _ => ignores_locks != 0,
    };
    let file = Box::into_raw(Box::new(file));
    let handle = unsafe { &raw const (*file).descriptor };
    lock(&OPEN).push((handle.addr(), (metadata.dev(), metadata.ino())));
    file
}

/// HDF5 can't close a file after an error, and crashes later.
unsafe extern "C" fn close_file(file: *mut OpenFile) -> herr_t {
    let handle = unsafe { &raw const (*file).descriptor }.addr();
    lock(&OPEN).retain(|x| x.0 != handle);
    let file = unsafe { Box::from_raw(file) };
    let path = file.path();
    if let Err(error) = file.close() {
        let error = format!("cannot write the last changes to {path}: {error}");
        error!("{error}");
        *lock(&ERROR) = Some(error);
    }
    0
}

unsafe extern "C" fn compare(a: *const OpenFile, b: *const OpenFile) -> c_int {
    let id = |x: *const OpenFile| {
        let metadata = unsafe { &(*x).file }.metadata();
        metadata.map(|x| (x.dev(), x.ino())).ok()
    };
    id(a).cmp(&id(b)) as c_int
}

unsafe extern "C" fn query(_: *const OpenFile, flags: *mut c_ulong) -> herr_t {
    /// Missing in `hdf5_sys`.
    const SUPPORTS_SWMR: c_uint = 0x1000;
    const NO_HDF5_CALLS: c_uint = 0x2_0000;
    let all = H5FD_FEAT_AGGREGATE_METADATA
        | H5FD_FEAT_ACCUMULATE_METADATA
        | H5FD_FEAT_DATA_SIEVE
        | H5FD_FEAT_AGGREGATE_SMALLDATA
        | H5FD_FEAT_POSIX_COMPAT_HANDLE
        | H5FD_FEAT_DEFAULT_VFD_COMPATIBLE
        | SUPPORTS_SWMR
        | NO_HDF5_CALLS;
    if !flags.is_null() {
        unsafe { *flags = c_ulong::from(all) };
    }
    0
}

unsafe extern "C" fn get_used(file: *const OpenFile, _: c_int) -> haddr_t {
    unsafe { (*file).used }
}

unsafe extern "C" fn set_used(file: *mut OpenFile, _: c_int, used: haddr_t) -> herr_t {
    unsafe { (*file).used = used };
    0
}

unsafe extern "C" fn get_length(file: *const OpenFile, _: c_int) -> haddr_t {
    unsafe { (*file).length }
}

unsafe extern "C" fn handle(file: *mut OpenFile, _: hid_t, out: *mut *mut c_void) -> herr_t {
    unsafe { *out = (&raw mut (*file).descriptor).cast() };
    0
}

unsafe extern "C" fn read(
    file: *mut OpenFile,
    _: c_int,
    _: hid_t,
    start: haddr_t,
    size: usize,
    buffer: *mut c_void,
) -> herr_t {
    if size == 0 {
        return 0;
    }
    let file = unsafe { &*file };
    let buffer = unsafe { std::slice::from_raw_parts_mut(buffer.cast::<u8>(), size) };
    if let Err(error) = file.read(start, buffer) {
        error!("cannot read {}: {error}", file.path());
        return -1;
    }
    0
}

unsafe extern "C" fn write(
    file: *mut OpenFile,
    kind: c_int,
    _: hid_t,
    start: haddr_t,
    size: usize,
    data: *const c_void,
) -> herr_t {
    let file = unsafe { &mut *file };
    if size == 0 || file.broken.is_some() {
        return 0;
    }
    let data = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), size) };
    if let Err(error) = file.write(kind == RAW && !is_heap(data), start, data) {
        file.broken = Some(error.to_string());
    }
    0
}

unsafe extern "C" fn flush_file(file: *mut OpenFile, _: hid_t, is_closing: bool) -> herr_t {
    let file = unsafe { &mut *file };
    // Can be for one object only
    if !take(&mut file.is_complete) {
        return 0;
    }
    match file.flush() {
        // Tried again in `close_file`
        Err(error) if !is_closing => {
            let error = format!("cannot write to {}: {error}", file.path());
            *lock(&ERROR) = Some(error);
            -1
        }
        _ => 0,
    }
}

/// HDF5 calls this before it is done, so the file gets the length later.
unsafe extern "C" fn truncate(file: *mut OpenFile, _: hid_t, _: bool) -> herr_t {
    let file = unsafe { &mut *file };
    file.length = file.used;
    file.is_complete = true;
    0
}

unsafe extern "C" fn lock_file(file: *mut OpenFile, is_exclusive: bool) -> herr_t {
    let kind = if is_exclusive {
        libc::LOCK_EX
    } else {
        libc::LOCK_SH
    };
    change_lock(unsafe { &*file }, kind | libc::LOCK_NB)
}

unsafe extern "C" fn unlock_file(file: *mut OpenFile) -> herr_t {
    change_lock(unsafe { &*file }, libc::LOCK_UN)
}

fn change_lock(file: &OpenFile, operation: c_int) -> herr_t {
    if file.is_fork() {
        // It is the lock of the parent
        return 0;
    }
    match flock(&file.file, operation) {
        Err(e) if !file.ignores_locks || e.raw_os_error() != Some(libc::ENOSYS) => -1,
        _ => 0,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "test code")]
pub(crate) mod tests {
    use super::*;
    use hdf5::file::LibraryVersion::{Earliest, V18, V110};
    use rand::{Rng, SeedableRng, rngs::StdRng};
    use std::fs;
    use std::{
        cell::RefCell,
        os::unix::fs::{FileExt, MetadataExt},
    };

    type Write<'a> = Option<(u64, &'a [u8])>;
    type Hook = Box<dyn FnMut(&Path, Write) -> io::Result<()>>;

    thread_local! {
        static HOOK: RefCell<Option<Hook>> = const { RefCell::new(None) };
    }

    pub(crate) fn before_change(path: &Path, write: Write) -> io::Result<()> {
        HOOK.with_borrow_mut(|hook| hook.as_mut().map_or(Ok(()), |x| x(path, write)))
    }

    /// Run `change`, and return copies of the folder of `path` as they would be if the program
    /// was killed before or during any change on the disk.
    pub(crate) fn stop_everywhere(
        path: &Path,
        change: impl FnOnce(),
    ) -> (tempfile::TempDir, Vec<PathBuf>) {
        let copies = tempfile::tempdir().unwrap();
        let source = path.parent().unwrap().to_owned();
        let to = copies.path().to_owned();
        let n_copies = std::rc::Rc::new(RefCell::new(0));
        let count = n_copies.clone();
        let hook = move |file: &Path, write: Write| {
            let copy = |written: usize| {
                let mut n = count.borrow_mut();
                let to = to.join(n.to_string());
                *n += 1;
                fs::create_dir(&to).unwrap();
                for x in fs::read_dir(&source).unwrap() {
                    let x = x.unwrap();
                    fs::copy(x.path(), to.join(x.file_name())).unwrap();
                }
                if written > 0
                    && let Some((start, data)) = write
                {
                    let file = to.join(file.file_name().unwrap());
                    let file = OpenOptions::new().write(true).open(file).unwrap();
                    file.write_all_at(&data[..written], start).unwrap();
                }
            };
            copy(0);
            if let Some((start, data)) = write {
                // Writes are only interrupted between pages
                let first = PAGE - to_usize(start % PAGE_BYTES);
                let ends = (first..data.len()).step_by(PAGE).collect::<Vec<_>>();
                let last = ends.len().saturating_sub(1);
                for (i, end) in ends.into_iter().enumerate() {
                    if i < 3 || i == last {
                        copy(end);
                    }
                }
            }
            Ok(())
        };
        HOOK.set(Some(Box::new(hook)));
        change();
        HOOK.set(None);
        let n = *n_copies.borrow();
        let paths = (0..n).map(|i| {
            let folder = copies.path().join(i.to_string());
            folder.join(path.file_name().unwrap())
        });
        let paths = paths.collect();
        (copies, paths)
    }

    /// Run `work`, in which change `n` on the disk fails, and all later ones if `is_lasting`.
    /// Returns whether there were so many.
    pub(crate) fn fail_at(n: usize, is_lasting: bool, work: impl FnOnce()) -> bool {
        let count = std::rc::Rc::new(RefCell::new(0));
        let counter = count.clone();
        let hook = move |_: &Path, _: Write| {
            let mut count = counter.borrow_mut();
            *count += 1;
            let is_failing = *count == n + 1 || (is_lasting && *count > n);
            if is_failing {
                return Err(io::Error::from_raw_os_error(libc::ENOSPC));
            }
            Ok(())
        };
        HOOK.set(Some(Box::new(hook)));
        work();
        HOOK.set(None);
        let count = *count.borrow();
        count > n
    }

    /// The same changes with this driver and the standard one, reading in between.
    #[test]
    fn test_same_as_standard() {
        let dir = tempfile::tempdir().unwrap();
        let paths = [dir.path().join("a.h5"), dir.path().join("b.h5")];
        let mut rng = StdRng::seed_from_u64(1);
        let open_both = |mode: &Mode| {
            let standard = match mode {
                Mode::Create => H5File::create(&paths[1]),
                Mode::Read => H5File::open(&paths[1]),
                _ => H5File::open_rw(&paths[1]),
            };
            [open(&paths[0], mode).unwrap(), standard.unwrap()]
        };
        let mut files = open_both(&Mode::Create);
        assert!(is_used_for(&files[0]) && !is_used_for(&files[1]));
        for step in 0..600 {
            let name = format!("{}", rng.gen_range(0..12));
            let kind = rng.gen_range(0..10);
            let n = rng.gen_range(0..[10, 10_000][usize::from(kind < 3)]);
            for file in &files {
                if kind < 7 && file.link_exists(&name) {
                    file.unlink(&name).unwrap();
                }
                match kind {
                    0..5 => {
                        let data = (0..n).map(|x| x * step).collect::<Vec<i32>>();
                        let new = file.new_dataset_builder().with_data(&data);
                        let new = if kind == 0 { new.deflate(1) } else { new };
                        let new = new.create(name.as_str()).unwrap();
                        let text = "text ".repeat(data.len() % 50);
                        let text = text.parse::<hdf5::types::VarLenUnicode>().unwrap();
                        let text = [text];
                        let attribute = new.new_attr_builder().with_data(&text);
                        attribute.create("attribute").unwrap();
                    }
                    5 => drop(file.create_group(&name).unwrap()),
                    7 => file.flush().unwrap(),
                    _ => {}
                }
            }
            if kind == 9 && step % 5 == 0 {
                drop(files);
                files = open_both(&Mode::Write);
            }
            if kind == 8 {
                check_same(&files);
            }
        }
        check_same(&files);
        drop(files);
        check_same(&open_both(&Mode::Read));
        let standard = paths.each_ref().map(|x| H5File::open(x).unwrap());
        check_same(&standard);
        let bytes = paths.map(|x| fs::read(x).unwrap());
        assert_eq!(bytes[0].len(), bytes[1].len());
    }

    fn check_same(files: &[H5File; 2]) {
        let names = files[0].member_names().unwrap();
        assert_eq!(names, files[1].member_names().unwrap());
        for name in names {
            let read = |file: &H5File| {
                let data = file.dataset(&name).ok()?;
                let attribute = data.attr("attribute").unwrap();
                let attribute = attribute.read_raw::<hdf5::types::VarLenUnicode>().unwrap();
                Some((data.read_raw::<i32>().unwrap(), attribute[0].to_string()))
            };
            assert!(read(&files[0]) == read(&files[1]), "{name}");
        }
    }

    /// Old and new formats of HDF5, which order their changes differently.
    #[test]
    fn test_stop_everywhere() {
        for versions in [(Earliest, V18), (V18, V18), (V110, V110)] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("x.h5");
            let file = H5File::with_options()
                .with_fapl(|x| x.libver_bounds(versions.0, versions.1))
                .create(&path)
                .unwrap();
            let add = |file: &H5File, name: &str, value: i32, n: usize| {
                let data = vec![value; n];
                let new = file.new_dataset_builder().with_data(&data);
                let new = new.create(name).unwrap();
                let text = "long ".repeat(300).parse::<hdf5::types::VarLenUnicode>();
                let text = [text.unwrap()];
                let text = new.new_attr_builder().with_data(&text);
                text.create("text").unwrap();
            };
            for i in 0..5 {
                add(&file, &format!("old {i}"), i, 2_000);
            }
            file.close().unwrap();

            let (copies, paths) = stop_everywhere(&path, || {
                let file = open(&path, &Mode::Write).unwrap();
                for i in 5..40 {
                    add(&file, &format!("a longer name {i}"), i, 10);
                }
                file.unlink("old 3").unwrap();
                file.close().unwrap();
            });
            assert!(paths.len() > 10);
            let mut n_new = 0;
            for path in &paths {
                let file = open(path, &Mode::Write).unwrap();
                let mut names = file.member_names().unwrap();
                names.sort();
                let is_new = names.len() == 39;
                n_new += usize::from(is_new);
                assert!(is_new || names.len() == 5, "{names:?}");
                assert_eq!(file.link_exists("old 3"), !is_new);
                for name in &names {
                    let data = file.dataset(name).unwrap();
                    let i = name.split(' ').next_back().unwrap().parse::<i32>().unwrap();
                    assert!(data.read_raw::<i32>().unwrap().iter().all(|x| *x == i));
                    let text = data.attr("text").unwrap();
                    let text = text.read_raw::<hdf5::types::VarLenUnicode>().unwrap();
                    assert_eq!(text[0].len(), 1_500);
                }
                file.close().unwrap();
                assert_eq!(fs::read_dir(path.parent().unwrap()).unwrap().count(), 1);
            }
            assert!(n_new > 0 && n_new < paths.len());
            drop(copies);
        }
    }

    /// Each change on the disk can fail. The next flush tries it again.
    #[test]
    fn test_fail_everywhere() {
        let add = |file: &H5File, kind: &str, i: i32, n: usize| {
            let data = vec![i; n];
            let data = file.new_dataset_builder().with_data(&data);
            let data = data.create(format!("{kind} {i}").as_str()).unwrap();
            let text = [kind.parse::<hdf5::types::VarLenUnicode>().unwrap()];
            let data = data.new_attr_builder().with_data(&text);
            data.create("text").unwrap();
        };
        for (is_lasting, start) in [(false, 0), (true, 0), (false, 512), (false, 2048)] {
            for n in 0.. {
                let dir = tempfile::tempdir().unwrap();
                let path = dir.path().join("x.h5");
                let file = H5File::with_options()
                    .with_fcpl(|x| x.userblock(start))
                    .create(&path)
                    .unwrap();
                (0..30).for_each(|i| add(&file, "old", i, 3_000));
                file.close().unwrap();

                let file = open(&path, &Mode::Write).unwrap();
                assert!(is_used_for(&file));
                let mut result = Ok(());
                let is_failing = fail_at(n, is_lasting, || {
                    // Their space is only used after the flush
                    (0..10).for_each(|i| add(&file, "new", i, 500));
                    (0..10).for_each(|i| file.unlink(&format!("old {i}")).unwrap());
                    result = flush(&file);
                });
                assert!(result.is_ok() || is_failing);
                if is_lasting {
                    // Also while it is closed. Then it has the old data, or can be finished
                    let mut closed = Ok(());
                    let was_ok = result.is_ok();
                    fail_at(0, true, || closed = close(file));
                    assert!(was_ok || closed.is_err());
                } else {
                    flush(&file).unwrap();
                    close(file).unwrap();
                }
                let file = open(&path, &Mode::Write).unwrap();
                let names = file.member_names().unwrap();
                let is_new = names.iter().any(|x| x == "new 0");
                assert!(is_new || is_lasting);
                for name in &names {
                    let (kind, i) = name.split_once(' ').unwrap();
                    let data = file.dataset(name).unwrap();
                    let values = data.read_raw::<i32>().unwrap();
                    assert!(values.iter().all(|x| x.to_string() == i), "{name}");
                    let text = data.attr("text").unwrap().read_raw();
                    let text: Vec<hdf5::types::VarLenUnicode> = text.unwrap();
                    assert_eq!(text[0].as_str(), kind);
                }
                assert_eq!(names.len(), 30);
                close(file).unwrap();
                H5File::open(&path).unwrap().close().unwrap();
                assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
                if !is_failing {
                    assert!(n > 5);
                    break;
                }
            }
        }
    }

    #[test]
    fn test_reserve() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.h5");
        let file = open(&path, &Mode::Create).unwrap();
        file.flush().unwrap();
        let size = fs::metadata(&path).unwrap().len();
        reserve(&file, 1 << 20).unwrap();
        let end = with(&file, |x| x.reserved).unwrap();
        assert!(end > 1 << 20);
        // Enough is left
        reserve(&file, 1 << 10).unwrap();
        assert_eq!(with(&file, |x| x.reserved).unwrap(), end);

        // More than any disk has
        let error = reserve(&file, 1 << 60).unwrap_err();
        assert!(error.to_string().contains("cannot write"), "{error}");
        assert_eq!(with(&file, |x| x.reserved).unwrap(), end);
        with(&file, |x| {
            assert!(check_free_space(&x.file, 1 << 60).is_err());
            assert!(check_free_space(&x.file, size).is_ok());
        });

        // The size stays the same, and the unused space is freed
        assert_eq!(fs::metadata(&path).unwrap().len(), size);
        file.close().unwrap();
        let metadata = fs::metadata(&path).unwrap();
        assert_eq!(metadata.len(), size);
        assert!(metadata.blocks() * 512 < 1 << 16, "{}", metadata.blocks());
        assert!(H5File::open(&path).is_ok());
    }
}
