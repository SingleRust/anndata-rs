//! The runtime for remote stores.

use anndata::backend::PerProcess;
use std::ops::Deref;
use zarrs_storage::storage_adapter::async_to_sync::AsyncToSyncBlockOn;

/// Forked processes have no threads, so they get a new one.
pub(super) struct ProcessRuntime(PerProcess<tokio::runtime::Runtime>);

impl Deref for ProcessRuntime {
    type Target = tokio::runtime::Runtime;

    fn deref(&self) -> &Self::Target {
        self.0.get_or_init(|| {
            tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .expect("Failed to create tokio runtime")
        })
    }
}

pub(super) static RUNTIME: ProcessRuntime = ProcessRuntime(PerProcess::new());

pub(super) struct TokioBlockOn;

impl AsyncToSyncBlockOn for TokioBlockOn {
    fn block_on<F: std::future::Future>(&self, future: F) -> F::Output {
        RUNTIME.block_on(future)
    }
}
