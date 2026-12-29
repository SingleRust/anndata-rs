//! Messages for Python's `logging`.
//! - That runs Python code, which needs the GIL. Often a thread has it and waits for the one
//!   with the message, or for a lock of it.
//! - So messages wait until Python's main thread runs its next step.

use log::{Level, LevelFilter, Log, Metadata, Record};
use pyo3::{PyErr, PyResult, Python, ffi};
use pyo3_log::Caching;
use std::{
    collections::VecDeque,
    ffi::{c_int, c_void},
    sync::{Mutex, MutexGuard, OnceLock, TryLockError},
    thread::sleep,
    time::Duration,
};

/// More are dropped.
const MAX_WAITING: usize = 1000;

static LOGGER: OnceLock<Logger> = OnceLock::new();

struct Logger {
    python: pyo3_log::Logger,
    waiting: Mutex<VecDeque<Message>>,
}

struct Message {
    level: Level,
    target: String,
    file: Option<String>,
    line: Option<u32>,
    text: String,
}

pub(crate) fn init(py: Python<'_>) -> PyResult<()> {
    let python = pyo3_log::Logger::new(py, Caching::Loggers)?.filter(LevelFilter::Warn);
    let waiting = Mutex::default();
    let logger = LOGGER.get_or_init(|| Logger { python, waiting });
    if log::set_logger(logger).is_ok() {
        log::set_max_level(LevelFilter::Warn);
    }
    Ok(())
}

impl Logger {
    /// `None` in a forked process, if a thread that does not exist there had it.
    fn waiting(&self) -> Option<MutexGuard<'_, VecDeque<Message>>> {
        for _ in 0..100 {
            match self.waiting.try_lock() {
                Ok(x) => return Some(x),
                Err(TryLockError::Poisoned(x)) => return Some(x.into_inner()),
                Err(TryLockError::WouldBlock) => sleep(Duration::from_millis(1)),
            }
        }
        None
    }
}

impl Log for Logger {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        self.python.enabled(metadata)
    }

    fn log(&self, record: &Record<'_>) {
        if !self.enabled(record.metadata()) {
            return;
        }
        let Some(mut waiting) = self.waiting() else {
            return;
        };
        if waiting.len() < MAX_WAITING {
            waiting.push_back(Message {
                level: record.level(),
                target: record.target().to_owned(),
                file: record.file().map(str::to_owned),
                line: record.line(),
                text: record.args().to_string(),
            });
        }
        drop(waiting);
        // SAFETY: allowed on any thread, also without the GIL. If its list is full, a later
        // message brings this one along.
        unsafe { ffi::Py_AddPendingCall(Some(emit), std::ptr::null_mut()) };
    }

    fn flush(&self) {}
}

/// On the main thread, with the GIL.
extern "C" fn emit(_: *mut c_void) -> c_int {
    while let Some(logger) = LOGGER.get()
        && let Some(message) = logger.waiting().and_then(|mut x| x.pop_front())
    {
        logger.python.log(
            &Record::builder()
                .level(message.level)
                .target(&message.target)
                .file(message.file.as_deref())
                .line(message.line)
                .args(format_args!("{}", message.text))
                .build(),
        );
        Python::attach(|py| {
            if let Some(error) = PyErr::take(py) {
                error.write_unraisable(py, None);
            }
        });
    }
    0
}
