use std::panic::resume_unwind;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicPtr, Ordering};
use std::thread;

use rayon::{ThreadPool, ThreadPoolBuilder};

/// Value with threads, created on first use in each process.
///
/// - Forked processes have no threads, so they get a new one.
/// - No lock, as it could be held during the fork.
pub struct PerProcess<T: 'static>(AtomicPtr<(u32, T)>);

impl<T: Send + Sync> PerProcess<T> {
    #[must_use]
    pub const fn new() -> Self {
        Self(AtomicPtr::new(null_mut()))
    }

    fn get(&self) -> Option<&'static T> {
        // SAFETY: null or from `Box::into_raw` below, never freed.
        let (process, value) = unsafe { self.0.load(Ordering::Acquire).as_ref() }?;
        (*process == std::process::id()).then_some(value)
    }

    pub fn get_or_init(&self, init: impl FnOnce() -> T) -> &'static T {
        if let Some(value) = self.get() {
            return value;
        }
        let old = self.0.load(Ordering::Acquire);
        let new = Box::into_raw(Box::new((std::process::id(), init())));
        let stored = self
            .0
            .compare_exchange(old, new, Ordering::AcqRel, Ordering::Acquire);
        let current = match stored {
            Ok(_) => new,
            Err(current) => {
                // Another thread was faster.
                // SAFETY: `new` was not stored.
                drop(unsafe { Box::from_raw(new) });
                current
            }
        };
        // SAFETY: from `Box::into_raw` above, never freed.
        unsafe { &(*current).1 }
    }
}

impl<T: Send + Sync> Default for PerProcess<T> {
    fn default() -> Self {
        Self::new()
    }
}

/// For work that locks no elements.
static ISOLATED: PerProcess<ThreadPool> = PerProcess::new();
/// For work on several elements.
static ELEMENTS: PerProcess<ThreadPool> = PerProcess::new();

/// Run rayon work in a separate pool and block until done.
///
/// - Use while an element may be locked, e.g. for reads.
/// - In the caller's pool, a waiting thread could run a task that needs a lock
///   it already holds.
/// - `work` must not lock elements.
pub fn run_isolated<R: Send>(work: impl FnOnce() -> R + Send) -> R {
    run_in(&ISOLATED, work)
}

/// Same for work that locks elements, one per task. Reads inside use
/// [`run_isolated`].
pub(crate) fn run_on_elements<R: Send>(work: impl FnOnce() -> R + Send) -> R {
    run_in(&ELEMENTS, work)
}

fn run_in<R: Send>(pool: &PerProcess<ThreadPool>, work: impl FnOnce() -> R + Send) -> R {
    // Nested: the caller already blocks outside the pool.
    if pool
        .get()
        .is_some_and(|pool| pool.current_thread_index().is_some())
    {
        return work();
    }
    let run = || pool.get_or_init(new_pool).install(work);
    if rayon::current_thread_index().is_none() {
        return run();
    }
    // Rayon threads run other tasks during `install`, other threads block.
    thread::scope(|scope| scope.spawn(run).join()).unwrap_or_else(|panic| resume_unwind(panic))
}

fn new_pool() -> ThreadPool {
    ThreadPoolBuilder::new()
        .num_threads(rayon::current_num_threads())
        .build()
        .expect("failed to create a thread pool")
}
