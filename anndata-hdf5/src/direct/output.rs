//! Uninitialised memory that several threads fill.

use std::{marker::PhantomData, mem::MaybeUninit, ops::Range};

/// Uninitialised memory that several threads write to.
pub(super) struct Output<'a> {
    start: *mut MaybeUninit<u8>,
    pub(super) len: usize,
    memory: PhantomData<&'a mut [MaybeUninit<u8>]>,
}

// SAFETY: a mutable slice, only handed out by `part`.
unsafe impl Send for Output<'_> {}

unsafe impl Sync for Output<'_> {}

impl<'a> Output<'a> {
    pub(super) fn new(memory: &'a mut [MaybeUninit<u8>]) -> Self {
        Self {
            start: memory.as_mut_ptr(),
            len: memory.len(),
            memory: PhantomData,
        }
    }

    pub(super) fn sub(&self, range: Range<usize>) -> Output<'_> {
        assert!(range.start <= range.end && range.end <= self.len);
        Output {
            // SAFETY: within the slice.
            start: unsafe { self.start.add(range.start) },
            len: range.len(),
            memory: PhantomData,
        }
    }

    /// # Safety
    /// Parts in use must not overlap.
    #[allow(clippy::mut_from_ref)]
    pub(super) unsafe fn part(&self, range: Range<usize>) -> &mut [MaybeUninit<u8>] {
        assert!(range.start <= range.end && range.end <= self.len);
        // SAFETY: within the slice, the caller rules out overlaps.
        unsafe { std::slice::from_raw_parts_mut(self.start.add(range.start), range.len()) }
    }
}

pub(super) fn copy(from: &[u8], to: &mut [MaybeUninit<u8>]) {
    assert_eq!(from.len(), to.len());
    // SAFETY: same length, `to` is not shared.
    unsafe { std::ptr::copy_nonoverlapping(from.as_ptr(), to.as_mut_ptr().cast(), from.len()) };
}
