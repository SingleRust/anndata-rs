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
