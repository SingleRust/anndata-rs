//! Variable-length strings, which are in global heap collections.

use super::{file::OpenFile, source::Source};
use crate::state::DatasetState;
use hdf5::{dataset::Dataset, types::TypeDescriptor};
use ndarray::{Array, Dimension, IxDyn};
use std::any::TypeId;

const MIN_STRINGS: usize = 256;

/// Read variable-length strings, each global heap collection once.
pub(crate) fn read_strings<D: Dimension>(
    dataset: &Dataset,
    state: &DatasetState,
) -> Option<Array<String, D>> {
    // Collections are shared by the whole file.
    let snapshot = state.file_snapshot()?;
    let shape = dataset.shape();
    let len = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d))?;
    if len < MIN_STRINGS {
        return None;
    }
    let is_string = matches!(
        dataset.dtype().ok()?.to_descriptor().ok()?,
        TypeDescriptor::VarLenUnicode | TypeDescriptor::VarLenAscii
    );
    let sizes = dataset.file().ok()?.create_plist().ok()?.sizes();
    if !is_string || usize::from(sizes.sizeof_addr) != 8 || usize::from(sizes.sizeof_size) != 8 {
        return None;
    }
    let source = Source::locate(dataset, snapshot, TypeId::of::<HeapRef>(), HeapRef::SIZE)?;
    let file = source.open(snapshot)?;
    let refs: Vec<[u8; HeapRef::SIZE]> = source.read_vec(&file, &[0..shape[0]], len)?;
    let refs: Vec<HeapRef> = refs.iter().map(HeapRef::parse).collect::<Option<_>>()?;

    // By collection, to hold one at a time.
    let mut order: Vec<usize> = (0..len).filter(|&i| refs[i].len > 0).collect();
    order.sort_by_key(|&i| refs[i].collection);
    let mut strings = vec![String::new(); len];
    let mut collection = HeapCollection::default();
    for group in order.chunk_by(|&a, &b| refs[a].collection == refs[b].collection) {
        collection.load(&file, refs[group[0]].collection)?;
        for &i in group {
            collection.string(&refs[i])?.clone_into(&mut strings[i]);
        }
    }
    Array::from_shape_vec(IxDyn(&shape), strings)
        .ok()?
        .into_dimensionality()
        .ok()
}

/// Length and location of a string.
struct HeapRef {
    len: usize,
    collection: u64,
    index: usize,
}

impl HeapRef {
    const SIZE: usize = 16;

    fn parse(bytes: &[u8; Self::SIZE]) -> Option<Self> {
        Some(Self {
            len: u32::from_le_bytes(bytes[..4].try_into().ok()?) as usize,
            collection: u64::from_le_bytes(bytes[4..12].try_into().ok()?),
            index: u32::from_le_bytes(bytes[12..].try_into().ok()?) as usize,
        })
    }
}

/// A global heap collection.
#[derive(Default)]
struct HeapCollection {
    bytes: Vec<u8>,
    /// Position and size by object index.
    objects: Vec<(usize, usize)>,
}

impl HeapCollection {
    /// Header size of a collection and of an object.
    const HEADER: usize = 16;

    fn load(&mut self, file: &OpenFile, offset: u64) -> Option<()> {
        file.read(offset, Self::HEADER, &mut self.bytes)?;
        let header: [u8; Self::HEADER] = self.bytes[..].try_into().ok()?;
        let size = u64::from_le_bytes(header[8..].try_into().ok()?);
        let available = file.size()?.checked_sub(offset)?;
        if &header[..5] != b"GCOL\x01" || size > available {
            return None;
        }
        file.read(offset, usize::try_from(size).ok()?, &mut self.bytes)?;

        self.objects.clear();
        let mut start = Self::HEADER;
        while let Some(header) = self.bytes.get(start..start + Self::HEADER) {
            let index = u16::from_le_bytes(header[..2].try_into().ok()?) as usize;
            let size = u64::from_le_bytes(header[8..].try_into().ok()?);
            // Free space at the end.
            if index == 0 {
                break;
            }
            let size = usize::try_from(size).ok()?;
            if self.objects.len() <= index {
                self.objects.resize(index + 1, (0, 0));
            }
            start += Self::HEADER;
            self.objects[index] = (start, size);
            start = start.checked_add(size.checked_next_multiple_of(8)?)?;
            if start > self.bytes.len() {
                return None;
            }
        }
        Some(())
    }

    fn string(&self, reference: &HeapRef) -> Option<&str> {
        let &(start, size) = self.objects.get(reference.index)?;
        if reference.len > size {
            return None;
        }
        let bytes = &self.bytes[start..start + reference.len];
        // `H5Dread` also stops at the first NUL.
        let end = bytes.iter().position(|&x| x == 0).unwrap_or(bytes.len());
        std::str::from_utf8(&bytes[..end]).ok()
    }
}
