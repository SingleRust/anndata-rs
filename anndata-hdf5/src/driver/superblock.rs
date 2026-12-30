//! The mark for files that are open for writing.

use crate::journal::HDF5_SIGNATURE;

/// In its latest format, HDF5 marks files that are open for writing. If the program is killed,
/// the mark stays, and HDF5 refuses to open the file. But here it is complete, and has a lock.
pub(super) fn without_open_flag(superblock: &[u8]) -> Option<Vec<u8>> {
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
