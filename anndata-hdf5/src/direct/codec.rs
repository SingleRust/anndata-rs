//! Decompression of chunks.

use super::output::copy;
use libdeflater::Decompressor;
use std::mem::MaybeUninit;

#[derive(Clone, Copy)]
pub(super) enum Codec {
    Deflate,
    Shuffle(usize),
    Blosc,
}

impl Codec {
    pub(super) fn decode(
        self,
        data: &[u8],
        out: &mut [MaybeUninit<u8>],
        inflate: &mut Option<Decompressor>,
    ) -> Option<()> {
        match self {
            Codec::Deflate => {
                out.fill(MaybeUninit::new(0));
                // SAFETY: just initialised.
                let out = unsafe { &mut *(&raw mut *out as *mut [u8]) };
                let n = inflate
                    .get_or_insert_with(Decompressor::new)
                    .zlib_decompress(data, out)
                    .ok()?;
                (n == out.len()).then_some(())
            }
            Codec::Shuffle(item) => {
                if data.len() != out.len() {
                    return None;
                }
                match item {
                    1 => copy(data, out),
                    2 => unshuffle::<2>(data, out),
                    4 => unshuffle::<4>(data, out),
                    8 => unshuffle::<8>(data, out),
                    16 => unshuffle::<16>(data, out),
                    _ => return None,
                }
                Some(())
            }
            Codec::Blosc => blosc_decompress(data, out),
        }
    }
}

/// Undo HDF5's shuffle, which groups the bytes by their position in an item.
fn unshuffle<const N: usize>(data: &[u8], out: &mut [MaybeUninit<u8>]) {
    let n = data.len() / N;
    let planes: [&[u8]; N] = std::array::from_fn(|i| &data[i * n..(i + 1) * n]);
    for (i, item) in out.as_chunks_mut::<N>().0.iter_mut().enumerate() {
        for (byte, plane) in item.iter_mut().zip(&planes) {
            byte.write(plane[i]);
        }
    }
}

fn blosc_decompress(data: &[u8], out: &mut [MaybeUninit<u8>]) -> Option<()> {
    let mut n = 0;
    // SAFETY: live slices, validated header, writes at most `out.len()` bytes.
    let written = unsafe {
        if blosc_src::blosc_cbuffer_validate(data.as_ptr().cast(), data.len(), &raw mut n) != 0
            || n != out.len()
        {
            return None;
        }
        blosc_src::blosc_decompress_ctx(data.as_ptr().cast(), out.as_mut_ptr().cast(), n, 1)
    };
    (usize::try_from(written) == Ok(n)).then_some(())
}
