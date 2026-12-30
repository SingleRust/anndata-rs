//! An open file, and its metadata that is not written yet.

use super::{OPEN, before_change, lock, space::allocate, superblock::without_open_flag};
use crate::journal::{
    HDF5_SIGNATURE, Journal, PAGE, PAGE_BYTES, Places, finish, read_at, to_usize, write_at,
};
use hdf5_sys::h5f::{H5F_ACC_CREAT, H5F_ACC_EXCL, H5F_ACC_RDWR, H5F_ACC_TRUNC};
use std::{
    collections::{BTreeMap, btree_map::Entry},
    ffi::{c_int, c_uint},
    fs::{File, OpenOptions},
    io::{self, ErrorKind},
    ops::Range,
    os::{
        fd::AsRawFd,
        unix::fs::{MetadataExt, OpenOptionsExt},
    },
    path::{Path, PathBuf},
};

/// Reserved for metadata, which HDF5 writes later.
const METADATA: u64 = 1 << 17;

/// Array data that is kept in memory after errors.
const MAX_KEPT: usize = 1 << 26;

#[repr(C)]
pub(super) struct OpenFile {
    /// `H5FD_t`, which HDF5 fills. Has 80 bytes.
    base: [u64; 16],
    pub(super) descriptor: c_int,
    pub(super) file: File,
    path: PathBuf,
    places: Places,
    process: u32,
    is_writable: bool,
    pub(super) is_temporary: bool,
    pub(super) ignores_locks: bool,
    /// Position of the HDF5 signature.
    start: u64,
    /// Up to where HDF5 uses the file.
    pub(super) used: u64,
    /// The length for HDF5. The file gets it with the next flush.
    pub(super) length: u64,
    /// The length on the disk, if nobody else writes.
    written: u64,
    /// Length after the last flush. Nothing refers to what comes later.
    flushed: u64,
    /// Up to where the disk has space for the file.
    pub(super) reserved: u64,
    /// What is not in the file yet, by page number. Before `flushed`, except after errors.
    pub(super) pages: BTreeMap<u64, Box<[u8; PAGE]>>,
    /// Array data in `pages`.
    n_kept: usize,
    /// Whether HDF5 wrote all of its changes.
    pub(super) is_complete: bool,
    /// Owner of the journal, if the file only has a part of it.
    unfinished: Option<String>,
    /// Why changes are lost.
    pub(super) broken: Option<String>,
}

impl OpenFile {
    pub(super) fn open(path: &Path, flags: c_uint) -> io::Result<Self> {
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

    pub(super) fn path(&self) -> String {
        self.path.display().to_string()
    }

    /// Forks share the file with their parent, which can still write. They get their own view.
    pub(super) fn is_fork(&self) -> bool {
        self.process != std::process::id()
    }

    /// Whether changes can be written.
    pub(super) fn check(&self) -> io::Result<()> {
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

    pub(super) fn read(&self, start: u64, buffer: &mut [u8]) -> io::Result<()> {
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

    pub(super) fn write(&mut self, is_raw: bool, start: u64, data: &[u8]) -> io::Result<()> {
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
    pub(super) fn flush(&mut self) -> io::Result<()> {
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

    pub(super) fn close(mut self) -> io::Result<()> {
        if !self.is_writable || self.is_fork() {
            return Ok(());
        }
        self.flush()?;
        if self.reserved > self.length {
            self.set_len()?;
        }
        Ok(())
    }

    pub(super) fn reserve(&mut self, bytes: u64) -> io::Result<()> {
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

/// Pages with a part of the data.
fn numbers(start: u64, len: usize) -> Range<u64> {
    start / PAGE_BYTES..(start + len as u64).div_ceil(PAGE_BYTES)
}

/// The part of a page and of data from `start` that are the same bytes.
fn overlap(page: u64, start: u64, len: usize) -> (Range<usize>, Range<usize>) {
    let page = page * PAGE_BYTES;
    let from = page.max(start);
    let to = (page + PAGE_BYTES).min(start + len as u64);
    let part = |origin: u64| to_usize(from - origin)..to_usize(to - origin);
    (part(page), part(start))
}
