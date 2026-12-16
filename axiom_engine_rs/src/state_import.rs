use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader};
use std::path::{Path, PathBuf};

use crate::config::StatePaths;
use crate::graph_memory::{EdgeKind, MemoryEdge};
use crate::memory_store::{MemoryRecord, MemoryStore};
use crate::task_board::{TaskBoard, TaskEntry};

#[derive(Eq, Hash, PartialEq)]
enum Key {
    Memory(String, String),
    Edge(String, String, EdgeKind),
}

fn key(line: &str) -> io::Result<Key> {
    if let Ok(record) = serde_json::from_str::<MemoryRecord>(line) {
        return Ok(Key::Memory(record.scope, record.id));
    }
    let edge: MemoryEdge = serde_json::from_str(line)?;
    Ok(Key::Edge(edge.from, edge.to, edge.kind))
}

fn logs(dir: &Path) -> io::Result<Vec<PathBuf>> {
    if !dir.try_exists()? {
        return Ok(Vec::new());
    }
    if !dir.symlink_metadata()?.is_dir() || dir.parent().is_some_and(Path::is_symlink) {
        return Err(io::Error::other(format!(
            "expected a directory without symlinks at {}",
            dir.display()
        )));
    }
    let mut paths = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if entry.file_name().as_encoded_bytes().ends_with(b".jsonl") {
            if !entry.file_type()?.is_file() {
                return Err(io::Error::other(format!(
                    "expected regular file {}",
                    path.display()
                )));
            }
            paths.push(path);
        }
    }
    paths.sort();
    Ok(paths)
}

fn read_rows<T>(dir: &Path, parse: impl Fn(&str) -> io::Result<T>) -> io::Result<Vec<T>> {
    let mut rows = Vec::new();
    for path in logs(dir)? {
        let file = File::open(&path)?;
        for (index, line) in BufReader::new(file).lines().enumerate() {
            let line = line?;
            if !line.trim().is_empty() {
                rows.push(parse(&line).map_err(|e| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("{}:{}: {e}", path.display(), index + 1),
                    )
                })?);
            }
        }
    }
    Ok(rows)
}

fn append_unseen_histories(path: &Path, rows: Vec<(Key, String)>) -> io::Result<usize> {
    let _lock = crate::atomic_write::lock_for_update(path)?;
    let mut snapshot = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == io::ErrorKind::NotFound => Vec::new(),
        Err(e) => return Err(e),
    };
    // Resume a legacy append only where the destination is an exact prefix
    // of that key's source history. A local edit or tombstone wins.
    let mut histories = HashMap::<_, Vec<_>>::new();
    for (id, line) in &rows {
        histories.entry(id).or_default().push(line.as_str());
    }
    let mut seen = HashMap::<Key, usize>::new();
    let mut tail = 0;
    for bytes in snapshot.split_inclusive(|&b| b == b'\n') {
        let parsed = std::str::from_utf8(bytes)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
            .and_then(|line| {
                let line = line.trim_end_matches(['\r', '\n']);
                if line.trim().is_empty() {
                    return Ok(());
                }
                let id = key(line)?;
                if let Some(history) = histories.get(&id) {
                    let n = seen.entry(id).or_default();
                    if history.get(*n) == Some(&line) {
                        *n += 1;
                    } else {
                        *n = history.len();
                    }
                }
                Ok(())
            });
        if let Err(err) = parsed {
            if bytes.ends_with(b"\n") {
                return Err(err);
            }
            tail = bytes.len();
        }
    }
    let mut count = 0;
    let mut batch = Vec::new();
    for (id, line) in rows {
        if let Some(n) = seen.get_mut(&id) {
            if *n > 0 {
                *n -= 1;
                continue;
            }
        }
        batch.extend_from_slice(line.as_bytes());
        batch.push(b'\n');
        count += 1;
    }
    if !batch.starts_with(&snapshot[snapshot.len() - tail..]) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "incomplete destination row differs from source",
        ));
    }
    if count > 0 || (!snapshot.is_empty() && !snapshot.ends_with(b"\n")) {
        snapshot.truncate(snapshot.len() - tail);
        if !snapshot.is_empty() && !snapshot.ends_with(b"\n") {
            snapshot.push(b'\n');
        }
        snapshot.extend_from_slice(&batch);
        crate::atomic_write::write_replacing_or_fail(path, &snapshot)?;
    }
    Ok(count)
}

fn copy_vibe(source: &Path, dest: &Path) -> io::Result<bool> {
    if !source.try_exists()? {
        return Ok(false);
    }
    if !source.symlink_metadata()?.is_file() {
        return Err(io::Error::other("expected a regular master vibe file"));
    }
    let _lock = crate::atomic_write::lock_for_update(dest)?;
    if dest.try_exists()? {
        return Ok(false);
    }
    crate::atomic_write::write_replacing_or_fail(dest, &fs::read(source)?)?;
    Ok(true)
}

pub(crate) fn import(source: &StatePaths, dest: &StatePaths) -> io::Result<()> {
    let tasks: Vec<TaskEntry> =
        read_rows(&source.task_dir, |line| Ok(serde_json::from_str(line)?))?;
    let records = read_rows(&source.memory_dir, |line| Ok((key(line)?, line.to_owned())))?;
    let mut copied = 0;
    if !records.is_empty() {
        let store = MemoryStore::open(&dest.memory_dir)?;
        let mut by_file = BTreeMap::<_, Vec<_>>::new();
        for (id, line) in records {
            let path = match &id {
                Key::Memory(scope, _) => store.scope_path(scope),
                Key::Edge(..) => dest.memory_dir.join("edges.jsonl"),
            };
            by_file.entry(path).or_default().push((id, line));
        }
        for (path, rows) in by_file {
            copied += append_unseen_histories(&path, rows)?;
        }
    }
    let updated = if tasks.is_empty() {
        0
    } else {
        eprintln!(
            "Keep the source queue retired. Point all workers at AXIOM_TASK_DIR={}",
            dest.task_dir.display()
        );
        TaskBoard::open(&dest.task_dir)?.import_tasks(tasks)?
    };
    let vibe = copy_vibe(&source.vibe_path, &dest.vibe_path)?;
    println!("Imported {copied} memory and graph rows. Updated {updated} tasks. Master vibe copied: {vibe}.");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph_memory::EdgeStore;
    use serde_json::json;

    fn paths(root: &Path) -> StatePaths {
        StatePaths {
            memory_dir: root.join("memory"),
            task_dir: root.join("tasks"),
            vibe_path: root.join("vibe.bin"),
        }
    }

    #[test]
    fn first_vibe_is_kept_and_later_imports_skip_it() {
        let tmp = tempfile::tempdir().unwrap();
        let source = tmp.path().join("source");
        let dest = tmp.path().join("user").join("vibe.bin");
        assert!(!copy_vibe(&source, &dest).unwrap());
        fs::write(&source, b"first").unwrap();
        assert!(copy_vibe(&source, &dest).unwrap());
        fs::write(&source, b"second").unwrap();
        assert!(!copy_vibe(&source, &dest).unwrap());
        assert_eq!(fs::read(dest).unwrap(), b"first");
    }

    #[test]
    fn empty_scope_and_channel_use_dot_jsonl() {
        let tmp = tempfile::tempdir().unwrap();
        let source = paths(tmp.path());
        let dest = paths(&tmp.path().join("user"));
        let store = MemoryStore::open(&source.memory_dir).unwrap();
        let record = json!({"id":"a","scope":"","body":"legacy","ts":0,
                            "kind":"decision","embedding":[],"drift_at_ingest":0.0});
        fs::write(store.scope_path(""), format!("{record}\n")).unwrap();
        let board = TaskBoard::open(&source.task_dir).unwrap();
        board.post_task("", "legacy", None, None, 0, None).unwrap();
        import(&source, &dest).unwrap();
        let imported = MemoryStore::open(dest.memory_dir).unwrap();
        assert_eq!(imported.get("a").unwrap().scope, "");
        assert_eq!(
            TaskBoard::open(dest.task_dir)
                .unwrap()
                .list_tasks("", None)
                .len(),
            1
        );
    }

    #[test]
    fn a_directory_is_not_an_empty_destination_log() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("edges.jsonl");
        fs::create_dir(&path).unwrap();
        assert!(append_unseen_histories(&path, Vec::new()).is_err());
    }

    #[test]
    fn imported_count_includes_each_new_event_once() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("edges.jsonl");
        let events = || {
            (1..=3)
                .map(|ts| {
                    let row =
                        json!({"from":"a", "to":"b", "weight":0.5, "kind":"depends_on", "ts":ts})
                            .to_string();
                    (key(&row).unwrap(), row)
                })
                .collect()
        };
        assert_eq!(append_unseen_histories(&path, events()).unwrap(), 3);
        #[cfg(unix)]
        let before = fs::metadata(&path).unwrap();
        assert_eq!(append_unseen_histories(&path, events()).unwrap(), 0);
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            assert_eq!(before.ino(), fs::metadata(&path).unwrap().ino());
        }
        assert_eq!(fs::read_to_string(path).unwrap().lines().count(), 3);
    }

    #[test]
    fn malformed_source_reports_file_and_line_before_copying_any_rows() {
        let tmp = tempfile::tempdir().unwrap();
        let source = paths(tmp.path());
        let dest = paths(&tmp.path().join("user"));
        fs::create_dir_all(&source.memory_dir).unwrap();
        fs::write(source.memory_dir.join("bad.jsonl"), "\n{").unwrap();
        let err = import(&source, &dest).unwrap_err();
        assert!(err.to_string().contains("bad.jsonl:2:"), "{err}");
        assert!(!dest.memory_dir.exists());
    }

    #[test]
    fn retry_finishes_an_interrupted_history_without_replacing_local_edits() {
        let tmp = tempfile::tempdir().unwrap();
        let source = paths(tmp.path());
        let dest = paths(&tmp.path().join("user"));
        let old = MemoryStore::open(&source.memory_dir).unwrap();
        let new = MemoryStore::open(&dest.memory_dir).unwrap();
        let row = json!({"id":"a","scope":"personal","body":"legacy","ts":0,
                         "kind":"decision","embedding":[],"drift_at_ingest":0.0});
        let live = format!("{row}\n");
        let log = old.scope_path("personal");
        fs::write(&log, &live).unwrap();
        old.tombstone("personal", "a").unwrap();
        let history = fs::read(log).unwrap();
        let path = new.scope_path("personal");
        for end in [live.len(), live.len() + 10, history.len() - 1] {
            fs::write(&path, &history[..end]).unwrap();
            import(&source, &dest).unwrap();
            assert!(new.get("a").is_none());
            assert_eq!(fs::read(&path).unwrap(), history);
        }
        let edited = live.replace("legacy", "local");
        fs::write(&path, &edited).unwrap();
        import(&source, &dest).unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), edited);
        let corrupt = format!("{live}broken");
        fs::write(&path, &corrupt).unwrap();
        assert!(import(&source, &dest).is_err());
        assert_eq!(fs::read_to_string(path).unwrap(), corrupt);
    }

    #[test]
    fn retry_preserves_history_and_graph_deletions_in_a_shared_log() {
        let tmp = tempfile::tempdir().unwrap();
        let source = paths(tmp.path());
        let dest = paths(&tmp.path().join("user"));
        let memories = MemoryStore::open(&source.memory_dir).unwrap();
        let edges = EdgeStore::open(&source.memory_dir).unwrap();
        let log = edges.edges_path();
        let record = json!({"id":"a","scope":"edges","body":"legacy","ts":0,
                            "kind":"decision","embedding":[],"drift_at_ingest":0.0});
        fs::write(&log, format!("{record}\n")).unwrap();
        memories.tombstone("edges", "a").unwrap();
        edges
            .append(&MemoryEdge {
                from: "a".into(),
                to: "b".into(),
                kind: EdgeKind::DependsOn,
                weight: 0.5,
                ts: 1,
                tombstone: false,
            })
            .unwrap();
        edges.tombstone("a", "b", EdgeKind::DependsOn).unwrap();
        let expected = fs::read(log).unwrap();
        for _ in 0..2 {
            import(&source, &dest).unwrap();
            let copied = EdgeStore::open(&dest.memory_dir).unwrap();
            assert_eq!(fs::read(copied.edges_path()).unwrap(), expected);
            assert!(copied.load_all().is_empty());
            assert!(MemoryStore::open(&dest.memory_dir)
                .unwrap()
                .get("a")
                .is_none());
        }
    }
}
