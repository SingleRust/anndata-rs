//! What a flush of the [driver](crate::driver) writes, so it can be finished if the program is
//! killed.
//!
//! - The journal has the new pages. It is next to the file, or in the folder for temporary files.
//! - While they are written, the file starts with the id of the journal. So no program can read
//!   half of a flush. Opening the file here finishes it.

use crate::driver::before_change;
use anndata::backend::{FileLock, is_abandoned, is_from_this_process, new_draft_name, sibling};
use libdeflater::crc32;
use std::{
    collections::BTreeMap,
    ffi::OsStr,
    fs::{self, File, Metadata, OpenOptions},
    io::{self, ErrorKind, Write},
    os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt},
    path::{Path, PathBuf},
    thread::sleep,
    time::Duration,
};

/// The system does not interrupt a write within a page, if the data is in one page too.
pub(crate) const PAGE: usize = 1 << 12;
pub(crate) const PAGE_BYTES: u64 = PAGE as u64;

const NAME: &str = "anndata-journal";
const SIGNATURE: &[u8] = b"ADJOURN1";
pub(crate) const HDF5_SIGNATURE: &[u8; 8] = b"\x89HDF\r\n\x1a\n";
/// Start of a file during a flush, before the hash of the journal's owner.
const UNFINISHED: &[u8; 4] = b"\x89ADJ";

/// Position of [`HDF5_SIGNATURE`], or of the 8 bytes that replace it during a flush.
/// `None` if it is not in the first page. Files can have something else before it.
pub(crate) fn find_start(page: &[u8]) -> Option<(u64, [u8; 8])> {
    [0, 512, 1024, 2048].into_iter().find_map(|i| {
        let start: [u8; 8] = page.get(i..i + 8)?.try_into().ok()?;
        let is_start = start == *HDF5_SIGNATURE || start.starts_with(UNFINISHED);
        is_start.then_some((i as u64, start))
    })
}

/// Where the journal of a file can be. Folders can be read-only, so there are two places.
pub(crate) struct Places {
    paths: [PathBuf; 2],
    mode: u32,
}

impl Places {
    pub(crate) fn new(path: &Path, metadata: &Metadata) -> Self {
        let path = fs::canonicalize(path).unwrap_or_else(|_| path.to_owned());
        Self {
            paths: [path, in_temp(metadata)].map(|x| sibling(&x, NAME)),
            mode: metadata.mode() & 0o777,
        }
    }

    pub(crate) fn remove(&self) {
        for path in &self.paths {
            let _ = fs::remove_file(path);
        }
    }
}

/// Like the path of a file, if its folder is read-only. Other users can write there too.
pub(crate) fn in_temp(metadata: &Metadata) -> PathBuf {
    let (device, number) = (metadata.dev(), metadata.ino());
    std::env::temp_dir().join(format!("{device}-{number}"))
}

#[derive(Clone, Copy)]
#[repr(C, align(4096))]
struct Page([u8; PAGE]);

/// New content for pages of a file.
///
/// Format, with all numbers little-endian: pages, their numbers, owner, number of pages, length
/// of the owner, length of the file, checksum, signature.
pub(crate) struct Journal {
    /// The first is the start of the file.
    pages: Vec<Page>,
    numbers: Vec<u64>,
    length: u64,
    pub(crate) owner: String,
}

impl Journal {
    /// The `pages` that are different from what `read` gets from the file. `owner`: of the
    /// journal of a flush that failed, which is repeated.
    pub(crate) fn new(
        pages: &BTreeMap<u64, Box<[u8; PAGE]>>,
        length: u64,
        owner: Option<&String>,
        read: impl Fn(u64, &mut [u8]) -> io::Result<()>,
    ) -> io::Result<Self> {
        let mut new = Self {
            pages: Vec::with_capacity(pages.len() + 1),
            numbers: Vec::with_capacity(pages.len() + 1),
            length,
            owner: owner.cloned().unwrap_or_else(new_draft_name),
        };
        let mut old = Page([0; PAGE]);
        read(0, &mut old.0)?;
        let first = pages.get(&0).map_or(old, |x| Page(**x));
        let is_first_changed = first.0 != old.0;
        new.pages.push(first);
        new.numbers.push(0);
        for (number, page) in pages.range(1..) {
            let start = number * PAGE_BYTES;
            // HDF5 no longer uses what comes later
            let n_used = to_usize(length.saturating_sub(start)).min(PAGE);
            read(start, &mut old.0)?;
            if page[..n_used] != old.0[..n_used] {
                new.pages.push(Page(**page));
                new.numbers.push(*number);
            }
        }
        if new.pages.len() == 1 && !is_first_changed && owner.is_none() {
            new.pages.clear();
            new.numbers.clear();
        }
        Ok(new)
    }

    /// One page is written in one piece.
    pub(crate) fn is_needed(&self) -> bool {
        self.pages.len() > 1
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
        end.extend(SIGNATURE);
        (pages, end)
    }

    /// `None` if it is incomplete.
    fn parse(bytes: &[u8]) -> Option<Self> {
        let bytes = bytes.strip_suffix(SIGNATURE)?;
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
        let mut id = [0; 8];
        id[..4].copy_from_slice(UNFINISHED);
        id[4..].copy_from_slice(&crc32(self.owner.as_bytes()).to_le_bytes());
        id
    }

    /// `is_repeated`: the file has a part of the last journal, which is needed until this one
    /// is complete.
    pub(crate) fn save(&self, places: &Places, is_repeated: bool) -> io::Result<()> {
        let mut first_error: Option<io::Error> = None;
        for (i, path) in places.paths.iter().enumerate() {
            let new = if is_repeated {
                sibling(path, "new")
            } else {
                path.clone()
            };
            // Others can read the folder for temporary files
            let mode = if i == 0 { places.mode } else { 0o600 };
            let save = || -> io::Result<()> {
                self.write(&new, mode)?;
                if is_repeated {
                    before_change(path, None)?;
                    fs::rename(&new, path)?;
                    // Would be used first
                    remove_if_exists(&places.paths[1 - i])?;
                }
                Ok(())
            };
            match save() {
                Ok(()) => return Ok(()),
                Err(error) => {
                    let _ = fs::remove_file(&new);
                    first_error.get_or_insert(error);
                }
            }
        }
        let [a, b] = places.paths.each_ref().map(|x| x.display());
        let error = first_error.unwrap_or_else(|| ErrorKind::NotFound.into());
        let kind = error.kind();
        Err(io::Error::new(
            kind,
            format!("cannot save changes to {a} or {b}: {error}"),
        ))
    }

    fn write(&self, path: &Path, mode: u32) -> io::Result<()> {
        let (pages, end) = self.to_bytes();
        remove_if_exists(path)?;
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(mode)
            .open(path)?;
        // The signature comes last
        for (start, data) in [(0, pages), (pages.len(), &end)] {
            before_change(path, Some((start as u64, data)))?;
            file.write_all(data)?;
        }
        Ok(())
    }

    /// Write the pages to the file. If the journal `is_saved`, they can be finished later.
    pub(crate) fn apply(&self, file: &File, path: &Path, is_saved: bool) -> io::Result<()> {
        let Some(first) = self.pages.first() else {
            return Ok(());
        };
        if is_saved {
            let (place, _) = find_start(&first.0)
                .ok_or_else(|| io::Error::other("the file has no HDF5 signature"))?;
            write_at(file, path, place, &self.id())?;
        }
        let mut i = 1;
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
        write_at(file, path, 0, &first.0[..self.used(0)])
    }

    /// How much of a page is before the end of the file.
    fn used(&self, number: u64) -> usize {
        to_usize(self.length.saturating_sub(number * PAGE_BYTES)).min(PAGE)
    }
}

fn page_bytes(pages: &[Page]) -> &[u8] {
    // SAFETY: arrays of bytes without space in between.
    unsafe { std::slice::from_raw_parts(pages.as_ptr().cast(), size_of_val(pages)) }
}

fn checksum(pages: &[u8], end: &[u8]) -> u32 {
    crc32(pages) ^ crc32(end).rotate_left(1)
}

fn remove_if_exists(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Err(error) if error.kind() != ErrorKind::NotFound => Err(error),
        _ => Ok(()),
    }
}

fn load(path: &Path) -> Option<Journal> {
    let mut options = OpenOptions::new();
    let flags = libc::O_NOFOLLOW | libc::O_NONBLOCK;
    let mut file = options.read(true).custom_flags(flags).open(path).ok()?;
    let metadata = file.metadata().ok()?;
    // Everybody can write to the folder for temporary files
    // SAFETY: cannot fail.
    let is_own = metadata.uid() == unsafe { libc::geteuid() };
    let is_in_temp = path.parent() == Some(&std::env::temp_dir());
    if !metadata.is_file() || (is_in_temp && !is_own) {
        return None;
    }
    let mut bytes = Vec::new();
    io::Read::read_to_end(&mut file, &mut bytes).ok()?;
    Journal::parse(&bytes)
}

/// Journals of other names of the file.
fn list(folder: &Path) -> impl Iterator<Item = PathBuf> {
    let files = fs::read_dir(folder).into_iter().flatten().flatten();
    let files = files.map(|x| x.path());
    files.filter(|x| x.extension() == Some(OsStr::new(NAME)))
}

pub(crate) fn has_locks() -> bool {
    !std::env::var("HDF5_USE_FILE_LOCKING").is_ok_and(|x| x == "FALSE" || x == "0")
}

/// Finish the flush of a killed program. Returns the position of the HDF5 signature.
/// `is_open`: whether this process has the file open.
pub(crate) fn finish(
    file: &File,
    path: &Path,
    places: &Places,
    is_writable: bool,
    is_open: bool,
) -> io::Result<Option<u64>> {
    let mut page = [0; PAGE];
    read_at(file, 0, &mut page)?;
    let start = find_start(&page);
    let is_finished = start.is_none_or(|x| x.1 == *HDF5_SIGNATURE);
    let has_journal = || places.paths.iter().any(|x| fs::symlink_metadata(x).is_ok());
    if !is_finished || (is_writable && has_journal()) {
        for i in 0..100 {
            // Same lock as HDF5
            let Some(lock) = FileLock::new(file, is_writable)? else {
                // Another program has it open
                break;
            };
            let is_running = |owner: &str| {
                !(lock.is_held && has_locks())
                    && if is_from_this_process(owner) {
                        is_open
                    } else {
                        !is_abandoned(owner)
                    }
            };
            match finish_with(file, path, places, is_writable, is_running) {
                Err(error) if error.kind() == ErrorKind::WouldBlock && i < 99 => {
                    drop(lock);
                    sleep(Duration::from_millis(10));
                }
                result => {
                    result?;
                    break;
                }
            }
        }
    }
    Ok(start.map(|x| x.0))
}

fn finish_with(
    file: &File,
    path: &Path,
    places: &Places,
    is_writable: bool,
    is_running: impl Fn(&str) -> bool,
) -> io::Result<()> {
    // It could be done by now
    let mut page = [0; PAGE];
    read_at(file, 0, &mut page)?;
    let id = find_start(&page).map(|x| x.1);
    let Some(id) = id.filter(|x| x != HDF5_SIGNATURE) else {
        // The flush was not started, or it is complete
        for path in places.paths.iter().filter(|_| is_writable) {
            if !is_running("") || load(path).is_some_and(|x| !is_running(&x.owner)) {
                let _ = fs::remove_file(path);
            }
        }
        return Ok(());
    };

    let folder = places.paths[0].parent().unwrap_or(Path::new("."));
    let mut paths = places.paths.iter().cloned().chain(list(folder));
    let found = paths.find_map(|x| {
        let journal = load(&x).filter(|x| x.id() == id)?;
        Some((x, journal))
    });
    let name = path.display();
    let Some((journal_path, journal)) = found else {
        let [a, b] = places.paths.each_ref().map(|x| x.display());
        let kind = if is_running("") {
            ErrorKind::WouldBlock
        } else {
            ErrorKind::Other
        };
        return Err(io::Error::new(
            kind,
            format!(
                "a change of {name} was interrupted, and the journal is gone, which is needed to \
                 finish it. It was {a} or {b}, or has the old name of the file"
            ),
        ));
    };
    if is_running(&journal.owner) {
        return Err(io::Error::new(
            ErrorKind::WouldBlock,
            format!("another program is changing {name}"),
        ));
    }
    if !is_writable {
        return Err(io::Error::other(format!(
            "a change of {name} was interrupted. Open it once for writing to finish it from {}",
            journal_path.display()
        )));
    }
    if file.metadata()?.len() < journal.length {
        file.set_len(journal.length)?;
    }
    journal.apply(file, path, true)?;
    let _ = fs::remove_file(journal_path);
    for path in &places.paths {
        let _ = fs::remove_file(path);
        let _ = fs::remove_file(sibling(path, "new"));
    }
    Ok(())
}

pub(crate) fn to_usize(x: u64) -> usize {
    usize::try_from(x).unwrap_or(usize::MAX)
}

pub(crate) fn write_at(file: &File, path: &Path, start: u64, data: &[u8]) -> io::Result<()> {
    before_change(path, Some((start, data)))?;
    file.write_all_at(data, start)
}

/// Zeros after the end of the file.
pub(crate) fn read_at(file: &File, mut start: u64, mut buffer: &mut [u8]) -> io::Result<()> {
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

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "test code")]
mod tests {
    use super::*;
    use crate::driver::tests::stop_everywhere;
    use anndata::backend::is_draft_name;
    use std::os::unix::fs::PermissionsExt;

    fn example(dir: &Path) -> (PathBuf, Places, Journal) {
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
        let read = |start, buffer: &mut [u8]| read_at(&file, start, buffer);
        let journal = Journal::new(&pages.into(), length, None, read).unwrap();
        assert_eq!(journal.numbers, [0, 1, 2, 5, 9]);
        assert!(journal.is_needed());
        let places = Places {
            paths: [sibling(&path, NAME), dir.join("other")],
            mode: 0o664,
        };
        (path, places, journal)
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
            let foreign = [&end[..], &sum, SIGNATURE].concat();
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
            let (path, places, journal) = example(dir.path());
            let journal_path = &places.paths[0];
            journal.save(&places, false).unwrap();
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
            let result = finish(&file, &path, &places, false, false);
            assert_eq!(result.is_err(), is_partial || is_foreign, "{n_done}");
            if let Err(error) = result {
                let expected = if is_foreign {
                    "is gone"
                } else {
                    "Open it once"
                };
                assert!(error.to_string().contains(expected), "{error}");
            }
            assert!(journal_path.exists());
            // Another program has it open
            let other = File::open(&path).unwrap();
            let lock = FileLock::new(&other, false).unwrap().unwrap();
            assert!(FileLock::new(&file, true).unwrap().is_none());
            finish(&file, &path, &places, true, false).unwrap();
            assert!(journal_path.exists());
            drop(lock);
            let result = finish(&file, &path, &places, true, false);
            assert_eq!(result.is_err(), is_foreign);
            assert_eq!(journal_path.exists(), is_foreign);
            if is_partial {
                assert_finished(&path);
            } else {
                assert!(fs::read(&path).unwrap() == before);
            }
        }
    }

    /// Its other name, or a new one.
    #[test]
    fn test_journal_of_other_name() {
        let dir = tempfile::tempdir().unwrap();
        let (path, places, journal) = example(dir.path());
        journal.save(&places, false).unwrap();
        let file = open_std(&path);
        file.write_all_at(&journal.id(), 0).unwrap();
        let new = dir.path().join("new.h5");
        fs::rename(&path, &new).unwrap();
        let new_places = Places::new(&new, &file.metadata().unwrap());
        finish(&file, &new, &new_places, true, false).unwrap();
        assert_finished(&new);
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[test]
    fn test_journal_places() {
        let dir = tempfile::tempdir().unwrap();
        let (path, mut places, journal) = example(dir.path());
        let usual = places.paths[0].clone();
        places.paths[0] = dir.path().join("missing").join("journal");
        journal.save(&places, false).unwrap();
        let other = places.paths[1].clone();
        let mode = |x: &Path| fs::metadata(x).unwrap().mode() & 0o777;
        assert_eq!(mode(&other), 0o600);
        places.paths[1] = places.paths[0].clone();
        assert!(journal.save(&places, false).is_err());
        // Like the file
        fs::set_permissions(&path, PermissionsExt::from_mode(0o600)).unwrap();
        places = Places::new(&path, &fs::metadata(&path).unwrap());
        assert_eq!(places.paths[0], usual);
        journal.save(&places, false).unwrap();
        assert_eq!(mode(&usual), 0o600);

        // Not through links, and only files
        fs::remove_file(&usual).unwrap();
        std::os::unix::fs::symlink(&other, &usual).unwrap();
        assert!(load(&usual).is_none() && load(&other).is_some());
        fs::remove_file(&usual).unwrap();
        let name = std::ffi::CString::new(usual.to_str().unwrap()).unwrap();
        // SAFETY: valid string.
        assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
        assert!(load(&usual).is_none());
    }
}
