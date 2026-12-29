use anndata::backend::{new_draft_name, sibling};
use std::{
    fs::File,
    io::{ErrorKind, Result as IoResult, Write},
    path::Path,
    process,
    sync::atomic::{AtomicU64, Ordering::Relaxed},
};
use zarrs::filesystem::{FilesystemStore, FilesystemStoreCreateError};
use zarrs::storage::{StoreKey, StorePrefix};
use zarrs_storage::{
    Bytes, ListableStorageTraits, MaybeBytes, MaybeBytesIterator, OffsetBytesIterator,
    ReadableStorageTraits, StorageError, StoreKeys, StoreKeysPrefixes, WritableStorageTraits,
    byte_range::ByteRangeIterator,
};

pub(crate) const METADATA: &str = "zarr.json";

/// A local folder. Writes are different from [`FilesystemStore`]:
/// - They don't wait for the disk, which takes longer than all the rest. Same as in Python.
/// - Files are replaced at once: after a crash of the program, there is the old or the new one.
pub(crate) struct LocalStore(FilesystemStore);

impl LocalStore {
    pub(crate) fn new(path: &Path) -> Result<Self, FilesystemStoreCreateError> {
        FilesystemStore::new(path).map(Self)
    }
}

fn write(path: &Path, data: &[u8]) -> IoResult<()> {
    static COUNT: AtomicU64 = AtomicU64::new(0);
    let new = if path.ends_with(METADATA) {
        // Can be outside a draft: the name tells if it is abandoned
        sibling(path, &new_draft_name())
    } else {
        let id = COUNT.fetch_add(1, Relaxed);
        // Python uses the same ending
        sibling(path, &format!("{}-{id}.partial", process::id()))
    };

    let mut file = match File::create(&new) {
        Err(error) if error.kind() == ErrorKind::NotFound => {
            std::fs::create_dir_all(path.parent().unwrap_or(Path::new("")))?;
            File::create(&new)?
        }
        file => file?,
    };
    let result = file
        .write_all(data)
        .and_then(|()| close(file))
        .and_then(|()| std::fs::rename(&new, path));
    if result.is_err() {
        let _ = std::fs::remove_file(&new);
    }
    result
}

/// Network drives can report failed writes here.
#[cfg(unix)]
fn close(file: File) -> IoResult<()> {
    use std::os::fd::IntoRawFd;
    // SAFETY: the descriptor is open and not used again.
    if unsafe { libc::close(file.into_raw_fd()) } == 0 {
        return Ok(());
    }
    match std::io::Error::last_os_error() {
        error if error.kind() == ErrorKind::Interrupted => Ok(()),
        error => Err(error),
    }
}

#[cfg(not(unix))]
#[expect(clippy::unnecessary_wraps, reason = "same as on unix")]
fn close(file: File) -> IoResult<()> {
    drop(file);
    Ok(())
}

impl WritableStorageTraits for LocalStore {
    fn set(&self, key: &StoreKey, value: Bytes) -> Result<(), StorageError> {
        Ok(write(&self.0.key_to_fspath(key), &value)?)
    }

    fn set_partial_many(
        &self,
        key: &StoreKey,
        offset_values: OffsetBytesIterator,
    ) -> Result<(), StorageError> {
        self.0.set_partial_many(key, offset_values)
    }

    fn erase(&self, key: &StoreKey) -> Result<(), StorageError> {
        self.0.erase(key)
    }

    fn erase_prefix(&self, prefix: &StorePrefix) -> Result<(), StorageError> {
        self.0.erase_prefix(prefix)
    }

    fn supports_set_partial(&self) -> bool {
        self.0.supports_set_partial()
    }
}

impl ReadableStorageTraits for LocalStore {
    fn get(&self, key: &StoreKey) -> Result<MaybeBytes, StorageError> {
        self.0.get(key)
    }

    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<MaybeBytesIterator<'a>, StorageError> {
        self.0.get_partial_many(key, byte_ranges)
    }

    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        self.0.size_key(key)
    }

    fn supports_get_partial(&self) -> bool {
        self.0.supports_get_partial()
    }
}

impl ListableStorageTraits for LocalStore {
    fn list(&self) -> Result<StoreKeys, StorageError> {
        self.0.list()
    }

    fn list_prefix(&self, prefix: &StorePrefix) -> Result<StoreKeys, StorageError> {
        self.0.list_prefix(prefix)
    }

    fn list_dir(&self, prefix: &StorePrefix) -> Result<StoreKeysPrefixes, StorageError> {
        self.0.list_dir(prefix)
    }

    fn size_prefix(&self, prefix: &StorePrefix) -> Result<u64, StorageError> {
        self.0.size_prefix(prefix)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "test code")]
mod tests {
    use super::*;

    #[test]
    fn test_files_are_replaced_at_once() {
        let dir = tempfile::tempdir().unwrap();
        let store = LocalStore::new(dir.path()).unwrap();
        let key = StoreKey::new("a/b/c").unwrap();
        let data = |i: u8| Bytes::from(vec![i; 100_000 + usize::from(i)]);
        store.set(&key, data(0)).unwrap();
        std::thread::scope(|scope| {
            for i in 1..4 {
                let (store, key) = (&store, &key);
                scope.spawn(move || (0..200).for_each(|_| store.set(key, data(i)).unwrap()));
            }
            for _ in 0..400 {
                let found = store.get(&key).unwrap().unwrap();
                assert_eq!(found, data(found[0]));
            }
        });
        // No other files remain
        assert_eq!(store.list().unwrap(), [key]);
    }

    #[test]
    fn test_failed_writes() {
        let dir = tempfile::tempdir().unwrap();
        let store = LocalStore::new(dir.path()).unwrap();
        store
            .set(&StoreKey::new("a/b").unwrap(), Bytes::new())
            .unwrap();
        // A folder is in the way
        assert!(
            store
                .set(&StoreKey::new("a").unwrap(), Bytes::new())
                .is_err()
        );
        assert_eq!(store.list().unwrap().len(), 1);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }
}
