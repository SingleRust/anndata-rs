//! The first bytes of a file have its length, which HDF5 writes last. If the program is killed
//! before, the file seems to be cut off, or new data seems to be outside of it.

use std::{
    fs::{File, OpenOptions},
    io::Result,
    os::{fd::AsRawFd, unix::fs::FileExt},
    path::Path,
};

const SIGNATURE: &[u8] = b"\x89HDF\r\n\x1a\n";

/// An open file whose stored length is wrong. Nobody else has it open.
pub(crate) struct WrongLength {
    file: File,
    start: [u8; 48],
    length: u64,
}

impl WrongLength {
    pub(crate) fn find(path: &Path) -> Option<Self> {
        let file = OpenOptions::new().read(true).write(true).open(path).ok()?;
        let mut start = [0; 48];
        file.read_exact_at(&mut start, 0).ok()?;
        let length = file.metadata().ok()?.len();
        if stored_length(&start)? == length {
            return None;
        }
        // Same lock as HDF5
        // SAFETY: open file.
        let is_locked = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if is_locked != 0 {
            return None;
        }
        // It could have changed before
        file.read_exact_at(&mut start, 0).ok()?;
        let length = file.metadata().ok()?.len();
        (stored_length(&start)? != length).then_some(Self {
            file,
            start,
            length,
        })
    }

    pub(crate) fn repair(mut self) -> Result<()> {
        if let Some(stored) = stored_length(&self.start)
            && stored > self.length
        {
            // HDF5 cuts off deleted data before all links to it are gone
            return self.file.set_len(stored);
        }
        set_stored_length(&mut self.start, self.length);
        self.file.write_all_at(&self.start, 0)
    }
}

/// Position of the length, for files with 8-byte addresses.
fn position(start: &[u8; 48]) -> Option<usize> {
    let position = match start[8] {
        0 if start[13] == 8 => 40,
        2 | 3 if start[9] == 8 && checksum(&start[..44]).to_le_bytes() == start[44..] => 28,
        _ => return None,
    };
    start.starts_with(SIGNATURE).then_some(position)
}

fn stored_length(start: &[u8; 48]) -> Option<u64> {
    let bytes = start[position(start)?..].first_chunk()?;
    Some(u64::from_le_bytes(*bytes))
}

fn set_stored_length(start: &mut [u8; 48], length: u64) {
    let Some(position) = position(start) else {
        return;
    };
    start[position..position + 8].copy_from_slice(&length.to_le_bytes());
    if start[8] >= 2 {
        let sum = checksum(&start[..44]);
        start[44..].copy_from_slice(&sum.to_le_bytes());
    }
}

#[cfg(test)]
pub(crate) fn add_to_stored_length(path: &Path, n: i64) {
    let mut start = [0; 48];
    let file = OpenOptions::new().read(true).write(true).open(path);
    let file = file.expect("cannot open");
    file.read_exact_at(&mut start, 0).expect("cannot read");
    let stored = stored_length(&start).expect("unknown version");
    set_stored_length(&mut start, stored.wrapping_add_signed(n));
    file.write_all_at(&start, 0).expect("cannot write");
}

/// `lookup3` by Bob Jenkins, as in HDF5.
fn checksum(bytes: &[u8]) -> u32 {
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

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "test code")]
mod tests {
    use super::*;
    use hdf5::file::LibraryVersion::{Earliest, V18, V110};

    #[test]
    fn test_repair() {
        let dir = tempfile::tempdir().unwrap();
        for (i, versions) in [(Earliest, V18), (V18, V18), (V110, V110)]
            .iter()
            .enumerate()
        {
            let path = dir.path().join(i.to_string());
            let create = || {
                let file = hdf5::File::with_options()
                    .with_fapl(|x| x.libver_bounds(versions.0, versions.1))
                    .create(&path)?;
                file.new_dataset_builder()
                    .with_data(&[1, 2, 3])
                    .create("x")?;
                file.close()
            };
            create().unwrap();
            let read = || hdf5::File::open(&path)?.dataset("x")?.read_raw::<i32>();
            assert_eq!(std::fs::read(&path).unwrap()[8], [0, 2, 3][i]);
            assert!(WrongLength::find(&path).is_none());

            let file = OpenOptions::new().write(true).open(&path).unwrap();
            let length = file.metadata().unwrap().len();
            let stored = || {
                let start = std::fs::read(&path).unwrap();
                stored_length(start.first_chunk().unwrap()).unwrap()
            };
            // Too long, then too short
            for n in [1000, -4] {
                add_to_stored_length(&path, n);
                assert!(read().is_err());

                // SAFETY: open file.
                unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_SH) };
                assert!(WrongLength::find(&path).is_none(), "in use");
                // SAFETY: as above.
                unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_UN) };
                WrongLength::find(&path).unwrap().repair().unwrap();
                assert_eq!(read().unwrap(), [1, 2, 3]);
                assert_eq!(stored(), file.metadata().unwrap().len());
                file.set_len(length).unwrap();
                add_to_stored_length(&path, length.cast_signed() - stored().cast_signed());
            }
            // Damaged in another way, which only newer versions can tell
            add_to_stored_length(&path, 1000);
            file.write_all_at(b"x", 20).unwrap();
            assert_eq!(WrongLength::find(&path).is_none(), i > 0);
        }
    }
}
