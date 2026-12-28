/// Minimum array size for huge pages.
pub const MIN_HUGE_PAGES_BYTES: usize = 4 * 1024 * 1024;

/// Request huge pages for a large array before filling it, as numpy does.
/// Mapping 4 KiB pages takes about as long as copying the data.
pub fn advise_huge_pages<T>(data: &[T]) {
    #[cfg(target_os = "linux")]
    {
        if size_of_val(data) < MIN_HUGE_PAGES_BYTES {
            return;
        }
        // SAFETY: reads a system constant.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let Ok(page) = usize::try_from(page) else {
            return;
        };
        let range = data.as_ptr_range();
        let start = (range.start as usize).next_multiple_of(page);
        let len = (range.end as usize - start) / page * page;
        // SAFETY: pages of a live slice, contents unchanged. May fail.
        unsafe { libc::madvise(start as *mut _, len, libc::MADV_HUGEPAGE) };
    }
    #[cfg(not(target_os = "linux"))]
    let _ = data;
}
