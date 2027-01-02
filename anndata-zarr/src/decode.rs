//! Decodes chunks of numbers into memory that is there already.
//!
//! `zarrs` returns new memory for each step of each chunk. Getting it from the system and giving
//! it back can take longer than decoding.

use anndata::backend::ScalarType;
use anyhow::{Context, Result, ensure};
use std::cell::RefCell;
use zarrs::{
    array::{CodecChain, CodecMetadataOptions},
    metadata::v3::MetadataV3,
};
use zstd::bulk::Decompressor;

#[derive(Clone, Copy)]
pub(crate) enum Decoder {
    Raw,
    Blosc,
    Zstd,
}

impl Decoder {
    /// `None`: only `zarrs` can decode this.
    pub(crate) fn new(codecs: &CodecChain, dtype: ScalarType) -> Option<Self> {
        if cfg!(target_endian = "big") || matches!(dtype, ScalarType::Bool | ScalarType::String) {
            return None;
        }
        let codecs = codecs.create_metadatas(&CodecMetadataOptions::default());
        let (bytes, others) = codecs.split_first()?;
        let name = |x: &MetadataV3| x.name().trim_start_matches("numcodecs.").to_owned();
        let order = bytes.configuration().and_then(|x| x.get("endian"));
        let is_little = match order {
            Some(x) => x.as_str() == Some("little"),
            None => matches!(dtype, ScalarType::I8 | ScalarType::U8),
        };
        if name(bytes) != "bytes" || !is_little {
            return None;
        }
        match others {
            [] => Some(Self::Raw),
            [x] if name(x) == "blosc" => Some(Self::Blosc),
            [x] if name(x) == "zstd" => Some(Self::Zstd),
            _ => None,
        }
    }

    /// # Errors
    ///
    /// Returns an error if the data is damaged, or does not fill `out`.
    pub(crate) fn decode(self, data: &[u8], out: &mut [u8]) -> Result<()> {
        thread_local! {
            /// Creating one takes longer than decoding a small chunk.
            static ZSTD: RefCell<Option<Decompressor<'static>>> = const { RefCell::new(None) };
        }
        let len = match self {
            Self::Raw => {
                if data.len() == out.len() {
                    out.copy_from_slice(data);
                }
                data.len()
            }
            Self::Blosc => decode_blosc(data, out)?,
            Self::Zstd => ZSTD.with_borrow_mut(|x| -> Result<usize> {
                if x.is_none() {
                    *x = Some(Decompressor::new()?);
                }
                let zstd = x.as_mut().context("no decompressor")?;
                Ok(zstd.decompress_to_buffer(data, out)?)
            })?,
        };
        ensure!(len == out.len(), "a chunk has the wrong size");
        Ok(())
    }

    /// Decode the items from `start`, without the rest. `false`: not possible.
    ///
    /// # Errors
    ///
    /// Returns an error if the data is damaged, or does not have `size` items.
    pub(crate) fn decode_part<E>(
        self,
        data: &[u8],
        size: usize,
        start: usize,
        out: &mut [E],
    ) -> Result<bool> {
        ensure!(
            start <= size && out.len() <= size - start,
            "a part is out of bounds"
        );
        let bytes = size * size_of::<E>();
        match self {
            Self::Raw => {
                ensure!(data.len() == bytes, "a chunk has the wrong size");
                let start = start * size_of::<E>();
                let out = as_bytes(out);
                out.copy_from_slice(&data[start..start + out.len()]);
                Ok(true)
            }
            Self::Blosc => {
                ensure!(blosc_len(data)? == bytes, "a chunk has the wrong size");
                let (mut item, mut flags) = (0, 0);
                // SAFETY: valid data and pointers.
                unsafe {
                    blosc_src::blosc_cbuffer_metainfo(
                        data.as_ptr().cast(),
                        &raw mut item,
                        &raw mut flags,
                    );
                }
                let (Ok(start), Ok(n)) = (start.try_into(), out.len().try_into()) else {
                    return Ok(false);
                };
                if item != size_of::<E>() {
                    return Ok(false);
                }
                // SAFETY: the data has these items, and `out` has space for them.
                let n = unsafe {
                    blosc_src::blosc_getitem(
                        data.as_ptr().cast(),
                        start,
                        n,
                        out.as_mut_ptr().cast(),
                    )
                };
                let is_valid = usize::try_from(n).is_ok_and(|n| n == size_of_val(out));
                ensure!(is_valid, "a chunk is damaged");
                Ok(true)
            }
            Self::Zstd => Ok(false),
        }
    }
}

/// For numbers, which can have any bytes.
pub(crate) fn as_bytes<E>(data: &mut [E]) -> &mut [u8] {
    // SAFETY: the same memory. `Decoder::new` checks the type.
    unsafe { std::slice::from_raw_parts_mut(data.as_mut_ptr().cast(), size_of_val(data)) }
}

/// Bytes after decoding.
fn blosc_len(data: &[u8]) -> Result<usize> {
    let mut len = 0;
    // SAFETY: reads only `data`, also if that is damaged.
    let status = unsafe {
        blosc_src::blosc_cbuffer_validate(data.as_ptr().cast(), data.len(), &raw mut len)
    };
    ensure!(status == 0, "a chunk is damaged");
    Ok(len)
}

fn decode_blosc(data: &[u8], out: &mut [u8]) -> Result<usize> {
    let len = blosc_len(data)?;
    if len != out.len() || len == 0 {
        return Ok(len);
    }
    // SAFETY: `data` is as long as it says, and `out` as long as the last argument but one.
    let n = unsafe {
        blosc_src::blosc_decompress_ctx(data.as_ptr().cast(), out.as_mut_ptr().cast(), len, 1)
    };
    usize::try_from(n).ok().context("a chunk is damaged")
}
