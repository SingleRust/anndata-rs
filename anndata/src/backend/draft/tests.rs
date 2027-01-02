use super::*;

#[test]
fn test_abandoned_names() {
    let name = new_draft_name();
    assert!(!is_abandoned(&name) && is_draft_name(&format!("a.h5ad.{name}")));
    assert!(!is_draft_name("a.h5ad") && !is_draft_name("a-b-1.partial"));
    let (start, _) = name.rsplit_once('-').unwrap();
    let (start, _) = start.rsplit_once('-').unwrap();
    // No process has this number
    let dead = format!("{start}-{}-0.partial", i32::MAX);
    assert_eq!(is_abandoned(&dead), cfg!(unix));
    for other in [
        "a.partial",
        "",
        "-1-0.partial",
        &dead.replace(start, "other"),
        &dead.replace(".partial", ".new"),
    ] {
        assert!(!is_abandoned(other), "{other}");
    }

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a.h5ad");
    let files = [
        &*format!("a.h5ad.{dead}"),
        &*format!("a.h5ad.{name}"),
        "a.h5ad",
    ];
    let others = [format!("b.h5ad.{dead}"), format!("a.h5ad.b.{dead}")];
    for x in files.into_iter().chain(others.iter().map(String::as_str)) {
        fs::write(dir.path().join(x), "").unwrap();
    }
    remove_abandoned(&path);
    let n_left = || fs::read_dir(dir.path()).unwrap().count();
    assert_eq!(n_left(), if cfg!(unix) { 4 } else { 5 });

    // Can be the only data
    fs::remove_file(&path).unwrap();
    let old = path.with_file_name(format!("a.h5ad.{}", dead.replace(PARTIAL, OLD)));
    fs::write(&old, "").unwrap();
    remove_abandoned(&path);
    assert_eq!(find_old(&path), Some(old));
    fs::write(&path, "").unwrap();
    remove_abandoned(&path);
    assert_eq!(find_old(&path).is_none(), cfg!(unix));
}

#[cfg(target_os = "linux")]
#[test]
fn test_exchange() {
    let dir = tempfile::tempdir().unwrap();
    let (a, b) = (dir.path().join("a"), dir.path().join("b"));
    fs::write(&a, "a").unwrap();
    assert!(exchange(&a, &b).is_err());
    fs::create_dir(&b).unwrap();
    if exchange(&a, &b).unwrap() {
        assert!(a.is_dir());
        assert_eq!(fs::read(&b).unwrap(), b"a");
    }
}

/// Without a place for the new file next to the old one.
#[test]
fn test_write_over() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(new_draft_name().replace(PARTIAL, ".h5ad"));
    fs::write(&path, "the old data").unwrap();
    let error = write_over(&path, |new| {
        fs::write(new, "not")?;
        anyhow::bail!("full")
    });
    assert_eq!(error.unwrap_err().to_string(), "full");
    assert_eq!(fs::read(&path).unwrap(), b"the old data");
    write_over(&path, |new| Ok(fs::write(new, "new")?)).unwrap();
    assert_eq!(fs::read(&path).unwrap(), b"new");
    let name = path.file_name().unwrap().to_str().unwrap();
    for file in fs::read_dir(std::env::temp_dir()).unwrap().flatten() {
        assert!(!file.file_name().to_str().unwrap().starts_with(name));
    }
}
