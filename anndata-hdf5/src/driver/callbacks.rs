//! The functions that HDF5 calls.

use super::{ERROR, OPEN, file::OpenFile, lock};
use crate::journal::PAGE;
use anndata::backend::flock;
use hdf5_sys::{
    h5::{H5get_libversion, haddr_t, hbool_t, herr_t},
    h5fd::{
        H5FD_FEAT_ACCUMULATE_METADATA, H5FD_FEAT_AGGREGATE_METADATA, H5FD_FEAT_AGGREGATE_SMALLDATA,
        H5FD_FEAT_DATA_SIEVE, H5FD_FEAT_DEFAULT_VFD_COMPATIBLE, H5FD_FEAT_POSIX_COMPAT_HANDLE,
        H5FDregister,
    },
    h5i::hid_t,
    h5p::H5Pget_file_locking,
};
use log::{error, warn};
use std::{
    ffi::{CStr, OsStr, c_char, c_int, c_uint, c_ulong, c_void},
    io,
    mem::take,
    os::unix::{ffi::OsStrExt, fs::MetadataExt},
    path::Path,
    ptr::{null, null_mut},
    sync::OnceLock,
};

/// Type of memory.
const RAW: c_int = 3;

const N_TYPES: usize = 7;

/// Heaps have the text of several objects, but HDF5 says that they are array data.
fn is_heap(data: &[u8]) -> bool {
    data.starts_with(b"GCOL\x01") && data.len() >= PAGE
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
pub(super) fn driver() -> Option<hid_t> {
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
