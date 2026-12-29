//! A file driver for HDF5 with which a flush writes everything or nothing.
//!
//! HDF5 changes its metadata in place, with many writes in any order. If the program is killed
//! in between, the file can be unreadable. Here:
//!
//! - Array data goes to the file directly. Nothing refers to it before the next flush.
//! - Metadata, also variable-length text, stays in memory until the flush. Then it goes to a
//!   journal, and to the file.
//! - During this, the file starts with the id of the journal, so no program can read half of a
//!   flush. Opening the file here finishes it.
//!
//! So space must not get new data before the flush after which nothing refers to it.
//!
//! This also reserves space on the disk: HDF5 can't handle a full one.

use anndata::backend::{is_abandoned, new_draft_name, sibling};
use anyhow::{Context, Result, bail, ensure};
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
use libdeflater::crc32;
use log::warn;
use std::{
    collections::BTreeMap,
    ffi::{CStr, CString, OsStr, c_char, c_int, c_uint, c_ulong, c_void},
    fs::{self, File, Metadata, OpenOptions},
    io::{self, ErrorKind, Write},
    os::{
        fd::AsRawFd,
        unix::{
            ffi::OsStrExt,
            fs::{FileExt, MetadataExt, OpenOptionsExt},
        },
    },
    path::{Path, PathBuf},
    ptr::{null, null_mut},
    sync::{Mutex, OnceLock, PoisonError},
};

/// The system does not interrupt a write within a page, if the data is in one page too.
const PAGE: usize = 1 << 12;
const PAGE_BYTES: u64 = PAGE as u64;
/// Reserved for metadata, which HDF5 writes later.
const METADATA: u64 = 1 << 17;

const JOURNAL_NAME: &str = "anndata-journal";
const JOURNAL_SIGNATURE: &[u8] = b"ADJOURN1";
const HDF5_SIGNATURE: &[u8] = b"\x89HDF\r\n\x1a\n";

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
        ensure!(
            !is_unfinished(path),
            "a change of {} was interrupted, and {} is gone, which is needed to finish it",
            path.display(),
            sibling(path, JOURNAL_NAME).display()
        );
        // For its error message
        return standard();
    }
    // SAFETY: a new id, which nothing else closes.
    let file = unsafe { from_id::<H5File>(id) }?;
    if matches!(mode, Mode::CreateTemporary) {
        with(&file, |x| x.is_temporary = true);
    }
    Ok(file)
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
    let result = with(location, |x| x.reserve(bytes).map_err(|e| (e, x.path())));
    if let Some(Err((error, path))) = result {
        let mb = bytes.div_ceil(1 << 20);
        return Err(error).with_context(|| format!("no space to write {mb} MB to {path}"));
    }
    Ok(())
}

/// Addresses of the descriptors in open files, which HDF5 gives out.
static OPEN: Mutex<Vec<usize>> = Mutex::new(Vec::new());
/// Why a file was not opened, if HDF5 cannot tell.
static ERROR: Mutex<Option<String>> = Mutex::new(None);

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
    if status < 0 || !lock(&OPEN).contains(&handle.addr()) {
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
    /// Folders can be read-only, so there are two.
    journals: [PathBuf; 2],
    process: u32,
    is_writable: bool,
    is_temporary: bool,
    ignores_locks: bool,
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
    /// Changed pages before `flushed`, by number.
    pages: BTreeMap<u64, Box<[u8; PAGE]>>,
}

impl OpenFile {
    fn open(path: &Path, flags: c_uint) -> io::Result<Self> {
        let is_writable = flags & H5F_ACC_RDWR != 0;
        let is_new = flags & (H5F_ACC_TRUNC | H5F_ACC_EXCL) != 0;
        let mut options = OpenOptions::new();
        options.read(true).write(is_writable);
        if flags & H5F_ACC_EXCL != 0 {
            options.create_new(true);
        } else if flags & H5F_ACC_CREAT != 0 {
            options.create(true).truncate(flags & H5F_ACC_TRUNC != 0);
        } else if is_writable {
            options.truncate(flags & H5F_ACC_TRUNC != 0);
        }
        let file = options.open(path)?;
        let journals = journal_paths(path, &file.metadata()?);
        for journal in &journals {
            if is_new {
                let _ = fs::remove_file(journal);
            } else {
                finish(&file, path, journal, is_writable)?;
            }
        }
        let length = file.metadata()?.len();
        Ok(Self {
            base: [0; 16],
            descriptor: file.as_raw_fd(),
            file,
            path: path.to_owned(),
            journals,
            process: std::process::id(),
            is_writable,
            is_temporary: false,
            ignores_locks: false,
            used: 0,
            length,
            written: length,
            flushed: length,
            reserved: 0,
            pages: BTreeMap::new(),
        })
    }

    fn path(&self) -> String {
        self.path.display().to_string()
    }

    fn read(&self, start: u64, buffer: &mut [u8]) -> io::Result<()> {
        read_at(&self.file, start, buffer)?;
        let end = start + buffer.len() as u64;
        for (number, page) in self
            .pages
            .range(start / PAGE_BYTES..end.div_ceil(PAGE_BYTES))
        {
            let (from, to) = overlap(*number, start, buffer.len());
            buffer[to].copy_from_slice(&page[from]);
        }
        Ok(())
    }

    fn write(&mut self, is_raw: bool, start: u64, data: &[u8]) -> io::Result<()> {
        let end = start + data.len() as u64;
        self.length = self.length.max(end);
        let changed = (start == 0 && has_locks()).then(|| without_open_flag(data));
        let data = changed.as_ref().and_then(Option::as_deref).unwrap_or(data);
        let is_direct = is_raw || self.is_temporary;
        let n_kept = if is_direct {
            0
        } else {
            let new = self.flushed.next_multiple_of(PAGE_BYTES);
            data.len().min(to_usize(new.saturating_sub(start)))
        };
        let (kept, direct) = data.split_at(n_kept);
        if !direct.is_empty() {
            write_at(&self.file, &self.path, start + n_kept as u64, direct)?;
            self.written = self.written.max(end);
        }
        if is_direct {
            for (number, page) in self
                .pages
                .range_mut(start / PAGE_BYTES..end.div_ceil(PAGE_BYTES))
            {
                let (to, from) = overlap(*number, start, data.len());
                page[to].copy_from_slice(&data[from]);
            }
            return Ok(());
        }
        if kept.is_empty() {
            return Ok(());
        }
        let end = start + n_kept as u64;
        for number in start / PAGE_BYTES..end.div_ceil(PAGE_BYTES) {
            let (to, from) = overlap(number, start, n_kept);
            let page = match self.pages.entry(number) {
                std::collections::btree_map::Entry::Occupied(x) => x.into_mut(),
                std::collections::btree_map::Entry::Vacant(x) => {
                    let mut page = Box::new([0; PAGE]);
                    if to.len() < PAGE {
                        read_at(&self.file, number * PAGE_BYTES, &mut *page)?;
                    }
                    x.insert(page)
                }
            };
            page[to].copy_from_slice(&kept[from]);
        }
        Ok(())
    }

    /// All or nothing, also if the program is killed.
    fn flush(&mut self) -> io::Result<()> {
        if !self.is_writable {
            return Ok(());
        }
        // Never shorter than the metadata says
        if self.written < self.length {
            self.set_len()?;
        }
        if !self.pages.is_empty() {
            let journal = Journal::new(&self.file, &self.pages, self.length)?;
            let path = if journal.can_be_saved() {
                journal.save(&self.journals)
            } else {
                None
            };
            journal.apply(&self.file, &self.path, path.is_some())?;
            if let Some(path) = path {
                before_change(path, None);
                fs::remove_file(path)?;
            }
            self.pages.clear();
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
        before_change(&self.path, None);
        self.file.set_len(self.length)?;
        self.written = self.length;
        Ok(())
    }

    fn close(mut self) -> io::Result<()> {
        // Forks share the file with their parent, which can still write
        if !self.is_writable || self.process != std::process::id() {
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
        let end = match allocate(&self.file, self.reserved, more) {
            Ok(()) => more,
            Err(_) => allocate(&self.file, self.reserved, end).map(|()| end)?,
        };
        self.reserved = end;
        Ok(())
    }
}

/// Heaps have the text of several objects, but HDF5 says that they are array data.
fn is_heap(data: &[u8]) -> bool {
    data.starts_with(b"GCOL\x01") && data.len() >= PAGE
}

fn has_locks() -> bool {
    !std::env::var("HDF5_USE_FILE_LOCKING").is_ok_and(|x| x == "FALSE" || x == "0")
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

/// The part of a page and of data from `start` that are the same bytes.
fn overlap(page: u64, start: u64, len: usize) -> (std::ops::Range<usize>, std::ops::Range<usize>) {
    let page = page * PAGE_BYTES;
    let from = page.max(start);
    let to = (page + PAGE_BYTES).min(start + len as u64);
    let part = |origin: u64| to_usize(from - origin)..to_usize(to - origin);
    (part(page), part(start))
}

fn to_usize(x: u64) -> usize {
    usize::try_from(x).unwrap_or(usize::MAX)
}

fn write_at(file: &File, path: &Path, start: u64, data: &[u8]) -> io::Result<()> {
    before_change(path, Some((start, data)));
    file.write_all_at(data, start)
}

/// Called before each change on the disk, with the position and content of what is written.
#[cfg(not(test))]
fn before_change(_: &Path, _: Option<(u64, &[u8])>) {}

#[cfg(test)]
pub(crate) use tests::before_change;

/// Zeros after the end of the file.
fn read_at(file: &File, mut start: u64, mut buffer: &mut [u8]) -> io::Result<()> {
    while !buffer.is_empty() {
        match file.read_at(buffer, start) {
            Ok(0) => {
                buffer.fill(0);
                break;
            }
            Ok(n) => {
                buffer = &mut buffer[n..];
                start += n as u64;
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
#[repr(C, align(4096))]
struct Page([u8; PAGE]);

/// New content for pages of a file.
///
/// Format, with all numbers little-endian: pages, their numbers, owner, number of pages, length
/// of the owner, length of the file, checksum, signature.
struct Journal {
    /// The first is the start of the file.
    pages: Vec<Page>,
    numbers: Vec<u64>,
    length: u64,
    owner: String,
}

impl Journal {
    fn new(file: &File, pages: &BTreeMap<u64, Box<[u8; PAGE]>>, length: u64) -> io::Result<Self> {
        let mut new = Self {
            pages: Vec::with_capacity(pages.len() + 1),
            numbers: Vec::with_capacity(pages.len() + 1),
            length,
            owner: new_draft_name(),
        };
        let mut old = [0; PAGE];
        for (number, page) in pages {
            let start = number * PAGE_BYTES;
            // HDF5 no longer uses what comes later
            let n_used = to_usize(length.saturating_sub(start)).min(PAGE);
            read_at(file, start, &mut old)?;
            if page[..n_used] == old[..n_used] {
                continue;
            }
            if new.pages.is_empty() && *number > 0 {
                let mut first = Page([0; PAGE]);
                read_at(file, 0, &mut first.0)?;
                new.pages.push(first);
                new.numbers.push(0);
            }
            new.pages.push(Page(**page));
            new.numbers.push(*number);
        }
        Ok(new)
    }

    /// One page is written in one piece, and files can have something before the HDF5 part.
    fn can_be_saved(&self) -> bool {
        self.pages.len() > 1 && self.pages[0].0.starts_with(HDF5_SIGNATURE)
    }

    /// The pages, and what comes after them.
    fn to_bytes(&self) -> (&[u8], Vec<u8>) {
        let mut end = Vec::with_capacity(self.numbers.len() * 8 + 256);
        let sizes = [self.numbers.len() as u64, self.owner.len() as u64];
        end.extend(self.numbers.iter().flat_map(|x| x.to_le_bytes()));
        end.extend(self.owner.as_bytes());
        end.extend(sizes.iter().flat_map(|x| x.to_le_bytes()));
        end.extend(self.length.to_le_bytes());
        let pages = page_bytes(&self.pages);
        end.extend(checksum(pages, &end).to_le_bytes());
        end.extend(JOURNAL_SIGNATURE);
        (pages, end)
    }

    /// `None` if it is incomplete.
    fn parse(bytes: &[u8]) -> Option<Self> {
        let bytes = bytes.strip_suffix(JOURNAL_SIGNATURE)?;
        let (bytes, sum) = bytes.split_last_chunk()?;
        let (rest, length) = bytes.split_last_chunk()?;
        let (rest, owner_len) = rest.split_last_chunk()?;
        let (rest, n_pages) = rest.split_last_chunk()?;
        let n_pages = usize::try_from(u64::from_le_bytes(*n_pages)).ok()?;
        let owner_len = usize::try_from(u64::from_le_bytes(*owner_len)).ok()?;
        let length = u64::from_le_bytes(*length);

        let (pages, end) = bytes.split_at_checked(n_pages.checked_mul(PAGE)?)?;
        if checksum(pages, end) != u32::from_le_bytes(*sum) {
            return None;
        }
        let rest = rest.get(pages.len()..)?;
        let (numbers, owner) = rest.split_at_checked(n_pages.checked_mul(8)?)?;
        let numbers: Vec<_> = numbers.as_chunks().0.iter().collect();
        let numbers: Vec<_> = numbers
            .into_iter()
            .map(|x| u64::from_le_bytes(*x))
            .collect();
        let is_valid = owner.len() == owner_len
            && numbers.first() == Some(&0)
            && numbers.is_sorted_by(|a, b| a < b)
            && numbers.last()?.checked_mul(PAGE_BYTES)? < length;
        is_valid.then_some(Self {
            pages: pages.as_chunks().0.iter().map(|x| Page(*x)).collect(),
            numbers,
            length,
            owner: String::from_utf8(owner.to_vec()).ok()?,
        })
    }

    /// What the file starts with, until all of this is written to it.
    fn id(&self) -> [u8; 8] {
        let hash = crc32(self.owner.as_bytes()).to_le_bytes();
        let [a, b, c, d] = hash;
        [
            UNFINISHED[0],
            UNFINISHED[1],
            UNFINISHED[2],
            UNFINISHED[3],
            a,
            b,
            c,
            d,
        ]
    }

    /// `None` if this is not possible. Then only a program that is killed leaves a broken file.
    fn save<'a>(&self, paths: &'a [PathBuf; 2]) -> Option<&'a Path> {
        let (pages, end) = self.to_bytes();
        for (i, path) in paths.iter().enumerate() {
            let _ = fs::remove_file(path);
            let mut options = OpenOptions::new();
            options.write(true).create_new(true);
            if i > 0 {
                // Others can read the folder
                options.mode(0o600);
            }
            let Ok(mut file) = options.open(path) else {
                continue;
            };
            let mut write = |start: usize, data: &[u8]| {
                before_change(path, Some((start as u64, data)));
                file.write_all(data)
            };
            // The signature comes last
            if write(0, pages).is_ok() && write(pages.len(), &end).is_ok() {
                return Some(path);
            }
            let _ = fs::remove_file(path);
        }
        None
    }

    fn apply(&self, file: &File, path: &Path, is_saved: bool) -> io::Result<()> {
        let Some(first) = self.pages.first() else {
            return Ok(());
        };
        if is_saved {
            let mut unfinished = Page(first.0);
            unfinished.0[..8].copy_from_slice(&self.id());
            write_at(file, path, 0, &unfinished.0[..self.used(0)])?;
        }
        let mut i = usize::from(self.numbers[0] == 0);
        while i < self.numbers.len() {
            // Neighbors in one write
            let start = self.numbers[i];
            let numbers = self.numbers[i..].iter().zip(start..);
            let n = numbers.take_while(|(x, expected)| *x == expected).count();
            let bytes = page_bytes(&self.pages[i..i + n]);
            let last = start + n as u64 - 1;
            let n_used = bytes.len() - PAGE + self.used(last);
            write_at(file, path, start * PAGE_BYTES, &bytes[..n_used])?;
            i += n;
        }
        if self.numbers[0] == 0 {
            write_at(file, path, 0, &first.0[..self.used(0)])?;
        }
        Ok(())
    }

    /// How much of a page is before the end of the file.
    fn used(&self, number: u64) -> usize {
        to_usize(self.length.saturating_sub(number * PAGE_BYTES)).min(PAGE)
    }
}

/// Start of a file during a flush, before the id of the journal.
const UNFINISHED: &[u8; 4] = b"\x89ADJ";

fn is_unfinished(path: &Path) -> bool {
    let mut start = [0; UNFINISHED.len()];
    File::open(path).is_ok_and(|x| x.read_exact_at(&mut start, 0).is_ok()) && start == *UNFINISHED
}

fn page_bytes(pages: &[Page]) -> &[u8] {
    // SAFETY: arrays of bytes without space in between.
    unsafe { std::slice::from_raw_parts(pages.as_ptr().cast(), size_of_val(pages)) }
}

fn checksum(pages: &[u8], end: &[u8]) -> u32 {
    crc32(pages) ^ crc32(end).rotate_left(1)
}

fn journal_paths(path: &Path, metadata: &Metadata) -> [PathBuf; 2] {
    let path = fs::canonicalize(path).unwrap_or_else(|_| path.to_owned());
    let (device, number) = (metadata.dev(), metadata.ino());
    let in_temp = std::env::temp_dir().join(format!("{device}-{number}.{JOURNAL_NAME}"));
    [sibling(&path, JOURNAL_NAME), in_temp]
}

fn load_journal(path: &Path) -> Option<Vec<u8>> {
    let mut options = OpenOptions::new();
    options.read(true).custom_flags(libc::O_NOFOLLOW);
    let mut file = options.open(path).ok()?;
    let mut bytes = Vec::new();
    io::Read::read_to_end(&mut file, &mut bytes).ok()?;
    Some(bytes)
}

/// Finish the flush of a killed program.
fn finish(file: &File, path: &Path, journal: &Path, is_writable: bool) -> io::Result<()> {
    let Some(bytes) = load_journal(journal) else {
        return Ok(());
    };
    // Same lock as HDF5, which fails if a program is still writing
    if !try_lock(file, is_writable)? {
        return Ok(());
    }
    let result = finish_with(file, path, journal, &bytes, is_writable);
    // SAFETY: open file.
    unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_UN) };
    result
}

fn finish_with(
    file: &File,
    path: &Path,
    journal_path: &Path,
    bytes: &[u8],
    is_writable: bool,
) -> io::Result<()> {
    // It could be done by now
    if !journal_path.exists() {
        return Ok(());
    }
    let mut start = [0; 8];
    read_at(file, 0, &mut start)?;
    // Otherwise the flush was not started, or it is complete
    let journal = Journal::parse(bytes).filter(|x| x.id() == start);
    if let Some(journal) = &journal {
        if !has_locks() && !is_abandoned(&journal.owner) {
            return Ok(());
        }
        if !is_writable {
            return Err(io::Error::other(format!(
                "a change of {} was interrupted. Open it once for writing to finish it from {}",
                path.display(),
                journal_path.display()
            )));
        }
        if file.metadata()?.len() < journal.length {
            file.set_len(journal.length)?;
        }
        journal.apply(file, path, true)?;
    }
    if is_writable && (journal.is_some() || !start.starts_with(UNFINISHED)) {
        let _ = fs::remove_file(journal_path);
    }
    Ok(())
}

/// `false` if another program has the file open.
fn try_lock(file: &File, is_exclusive: bool) -> io::Result<bool> {
    let kind = if is_exclusive {
        libc::LOCK_EX
    } else {
        libc::LOCK_SH
    };
    // SAFETY: open file.
    if unsafe { libc::flock(file.as_raw_fd(), kind | libc::LOCK_NB) } == 0 {
        return Ok(true);
    }
    let error = io::Error::last_os_error();
    match error.raw_os_error() {
        Some(libc::EWOULDBLOCK) => Ok(false),
        // Not supported
        Some(libc::ENOSYS | libc::ENOLCK | libc::ENOTSUP) => Ok(true),
        _ => Err(error),
    }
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
            flush,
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

fn status(result: io::Result<()>, what: &str, file: &OpenFile) -> herr_t {
    match result {
        Ok(()) => 0,
        Err(error) => {
            log::error!("cannot {what} {}: {error}", file.path());
            -1
        }
    }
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
    let result = OpenFile::open(path, flags);
    *lock(&ERROR) = match &result {
        Err(e) if e.kind() == ErrorKind::Other => Some(e.to_string()),
        _ => None,
    };
    let Ok(mut file) = result else {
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
    lock(&OPEN).push(unsafe { &raw const (*file).descriptor }.addr());
    file
}

unsafe extern "C" fn close_file(file: *mut OpenFile) -> herr_t {
    let handle = unsafe { &raw const (*file).descriptor }.addr();
    lock(&OPEN).retain(|x| *x != handle);
    let file = unsafe { Box::from_raw(file) };
    let path = file.path();
    match file.close() {
        Ok(()) => 0,
        Err(error) => {
            log::error!("cannot close {path}: {error}");
            -1
        }
    }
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
    status(file.read(start, buffer), "read", file)
}

unsafe extern "C" fn write(
    file: *mut OpenFile,
    kind: c_int,
    _: hid_t,
    start: haddr_t,
    size: usize,
    data: *const c_void,
) -> herr_t {
    if size == 0 {
        return 0;
    }
    let file = unsafe { &mut *file };
    let data = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), size) };
    let result = file.write(kind == RAW && !is_heap(data), start, data);
    status(result, "write to", file)
}

unsafe extern "C" fn flush(file: *mut OpenFile, _: hid_t, _: bool) -> herr_t {
    let file = unsafe { &mut *file };
    let result = file.flush();
    status(result, "write to", file)
}

/// HDF5 calls this before it is done, so the file gets the length later.
unsafe extern "C" fn truncate(file: *mut OpenFile, _: hid_t, _: bool) -> herr_t {
    let file = unsafe { &mut *file };
    file.length = file.used;
    0
}

unsafe extern "C" fn lock_file(file: *mut OpenFile, is_exclusive: bool) -> herr_t {
    let kind = if is_exclusive {
        libc::LOCK_EX
    } else {
        libc::LOCK_SH
    };
    flock(unsafe { &*file }, kind | libc::LOCK_NB)
}

unsafe extern "C" fn unlock_file(file: *mut OpenFile) -> herr_t {
    flock(unsafe { &*file }, libc::LOCK_UN)
}

fn flock(file: &OpenFile, operation: c_int) -> herr_t {
    let result = unsafe { libc::flock(file.descriptor, operation) };
    let is_unsupported = || io::Error::last_os_error().raw_os_error() == Some(libc::ENOSYS);
    if result == 0 || (file.ignores_locks && is_unsupported()) {
        0
    } else {
        -1
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "test code")]
pub(crate) mod tests {
    use super::*;
    use anndata::backend::is_draft_name;
    use hdf5::file::LibraryVersion::{Earliest, V18, V110};
    use rand::{Rng, SeedableRng, rngs::StdRng};
    use std::{cell::RefCell, os::unix::fs::MetadataExt};

    type Write<'a> = Option<(u64, &'a [u8])>;
    type Hook = Box<dyn FnMut(&Path, Write)>;

    thread_local! {
        static HOOK: RefCell<Option<Hook>> = const { RefCell::new(None) };
    }

    pub(crate) fn before_change(path: &Path, write: Write) {
        HOOK.with_borrow_mut(|hook| {
            if let Some(hook) = hook {
                hook(path, write);
            }
        });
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

    fn example(dir: &Path) -> (PathBuf, PathBuf, Journal) {
        let path = dir.join("x.h5");
        let mut old = vec![1; 10 * PAGE];
        old[..8].copy_from_slice(HDF5_SIGNATURE);
        fs::write(&path, old).unwrap();
        let file = File::open(&path).unwrap();
        // One that stays the same, and one after the end
        let pages = [1_u8, 2, 5, 6, 9, 10].map(|x| {
            let value = if x == 6 { 1 } else { x + 10 };
            (x.into(), Box::new([value; PAGE]))
        });
        let length = 9 * PAGE_BYTES + 100;
        let journal = Journal::new(&file, &pages.into(), length).unwrap();
        assert_eq!(journal.numbers, [0, 1, 2, 5, 9]);
        assert!(journal.can_be_saved());
        (path.clone(), sibling(&path, JOURNAL_NAME), journal)
    }

    fn open_std(path: &Path) -> File {
        let file = OpenOptions::new().read(true).write(true).open(path);
        file.unwrap()
    }

    fn assert_finished(path: &Path) {
        let bytes = fs::read(path).unwrap();
        assert!(bytes.starts_with(HDF5_SIGNATURE));
        for (i, page) in (0..9).zip(bytes.chunks(PAGE)) {
            let expected = if [1, 2, 5].contains(&i) { i + 10 } else { 1 };
            assert!(page[8..].iter().all(|x| *x == expected));
        }
        // Not after the end
        assert_eq!(bytes[9 * PAGE + 99..9 * PAGE + 101], [19, 1]);
    }

    #[test]
    fn test_journal_format() {
        let dir = tempfile::tempdir().unwrap();
        let (path, _, journal) = example(dir.path());
        let (pages, end) = journal.to_bytes();
        assert_eq!(pages.as_ptr().addr() % PAGE, 0);
        let bytes = [pages, &end].concat();
        let journal = Journal::parse(&bytes).unwrap();
        assert!(is_draft_name(&journal.owner));
        // Any damage is noticed, and nothing panics
        let ends = bytes.len() - end.len()..bytes.len();
        for n in (0..bytes.len()).step_by(97).chain(ends) {
            assert!(Journal::parse(&bytes[..n]).is_none());
            let mut changed = bytes.clone();
            changed[n] ^= 1;
            assert!(Journal::parse(&changed).is_none(), "{n}");
        }
        assert!(Journal::parse(&[&bytes[..], &[0]].concat()).is_none());
        for sizes in [[u64::MAX; 3], [1 << 52, 1 << 52, 1], [0; 3], [1, 0, 0]] {
            let end: Vec<_> = sizes.iter().flat_map(|x| x.to_le_bytes()).collect();
            let sum = checksum(&[], &end).to_le_bytes();
            let foreign = [&end[..], &sum, JOURNAL_SIGNATURE].concat();
            assert!(Journal::parse(&foreign).is_none());
        }

        for is_saved in [false, true] {
            journal.apply(&open_std(&path), &path, is_saved).unwrap();
            assert_finished(&path);
        }
    }

    /// Only a flush that was started is finished.
    #[test]
    fn test_finish_journal() {
        // 6: the journal of another flush
        for n_done in 0..=6 {
            let dir = tempfile::tempdir().unwrap();
            let (path, journal_path, journal) = example(dir.path());
            journal.save(&[journal_path.clone(), dir.path().join("other")]);
            let (copies, paths) = stop_everywhere(&path, || {
                journal.apply(&open_std(&path), &path, true).unwrap();
            });
            // The first, before each neighbor, and the first again
            assert!(paths.len() >= 5);
            if n_done < paths.len() {
                fs::copy(&paths[n_done], &path).unwrap();
            }
            drop(copies);
            let is_foreign = n_done == 6;
            if is_foreign {
                let start = [&UNFINISHED[..], b"1234"].concat();
                open_std(&path).write_all_at(&start, 0).unwrap();
            }
            let before = fs::read(&path).unwrap();
            let is_partial = before.starts_with(&journal.id());

            let file = open_std(&path);
            let result = finish(&file, &path, &journal_path, false);
            assert_eq!(result.is_err(), is_partial, "{n_done}");
            if let Err(error) = result {
                assert!(error.to_string().contains("was interrupted"));
            }
            assert!(journal_path.exists());
            // Another program has it open
            let other = File::open(&path).unwrap();
            assert!(try_lock(&other, false).unwrap());
            finish(&file, &path, &journal_path, true).unwrap();
            assert!(journal_path.exists());
            drop(other);
            finish(&file, &path, &journal_path, true).unwrap();
            assert_eq!(journal_path.exists(), is_foreign);
            if is_partial {
                assert_finished(&path);
            } else {
                assert!(fs::read(&path).unwrap() == before);
            }
            for mode in [Mode::Read, Mode::Write] {
                let error = open(&path, &mode).unwrap_err().to_string();
                assert_eq!(error.contains("which is needed"), is_foreign, "{error}");
            }
        }
    }

    /// Without a place for the journal, changes still work.
    #[test]
    fn test_journal_places() {
        let dir = tempfile::tempdir().unwrap();
        let (_, path, journal) = example(dir.path());
        let missing = dir.path().join("missing").join("journal");
        let other = dir.path().join("other");
        let paths = [missing.clone(), other.clone()];
        assert_eq!(journal.save(&paths), Some(other.as_path()));
        assert_eq!(fs::metadata(&other).unwrap().mode() & 0o777, 0o600);
        assert_eq!(journal.save(&[missing.clone(), missing]), None);
        // Not through links
        std::os::unix::fs::symlink(&other, &path).unwrap();
        assert!(load_journal(&path).is_none() && load_journal(&other).is_some());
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
        assert!(error.to_string().contains("no space"), "{error}");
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
