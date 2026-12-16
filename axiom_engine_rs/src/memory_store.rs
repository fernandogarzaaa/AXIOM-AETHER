//! Tier-2 lossless memory store: append-only JSONL grouped by sanitized scope.
//! Records carry the exact original text plus an L2-normalized embedding, so
//! recall returns real content (never a neural hallucination).

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use serde::{de::DeserializeOwned, Deserialize, Serialize};

/// What a memory is about. Extensible; serialized lower-case.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum MemoryKind {
    Decision,
    Code,
    Conversation,
    Fix,
}

/// One stored memory.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct MemoryRecord {
    pub id: String,
    pub scope: String,
    pub ts: u64,
    pub kind: MemoryKind,
    pub body: String,
    pub embedding: Vec<f32>,
    pub drift_at_ingest: f32,
    #[serde(default)]
    pub supersedes: Option<String>,
    #[serde(default)]
    pub tombstone: bool,
}

/// Different scopes may share a filename. Each record carries its exact scope.
pub struct MemoryStore {
    root: PathBuf,
}

/// Sanitize a scope into a filesystem-safe filename stem.
fn scope_file_stem(scope: &str) -> String {
    scope
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

pub(crate) fn open_append_locked(path: &Path) -> io::Result<File> {
    let mut file = OpenOptions::new()
        .create(true)
        .read(true)
        .append(true)
        .open(path)?;
    file.lock()?;
    if file.metadata()?.len() > 0 {
        file.seek(SeekFrom::End(-1))?;
        let mut last = [0];
        file.read_exact(&mut last)?;
        if last != *b"\n" {
            file.write_all(b"\n")?;
        }
        file.rewind()?;
    }
    Ok(file)
}

pub(crate) fn append_jsonl(path: &Path, record: &impl Serialize) -> io::Result<()> {
    let mut line =
        serde_json::to_vec(record).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    line.push(b'\n');
    open_append_locked(path)?.write_all(&line)
}

pub(crate) fn read_jsonl<T: DeserializeOwned>(path: &Path) -> impl Iterator<Item = T> {
    let file = File::open(path).and_then(|file| {
        file.lock_shared()?;
        Ok(file)
    });
    file.into_iter()
        .flat_map(|file| BufReader::new(file).lines().map_while(Result::ok))
        .filter_map(|line| serde_json::from_str(&line).ok())
}

impl MemoryStore {
    /// Open (creating the root dir if needed).
    pub fn open(root: impl AsRef<Path>) -> std::io::Result<Self> {
        let root = root.as_ref().to_path_buf();
        fs::create_dir_all(&root)?;
        Ok(Self { root })
    }

    /// The directory this store is rooted at. Sibling stores (e.g. the graph
    /// `EdgeStore`) live in the same directory.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Path to a scope's JSONL file. Public for tests that append raw lines.
    pub fn scope_path(&self, scope: &str) -> PathBuf {
        self.root.join(format!("{}.jsonl", scope_file_stem(scope)))
    }

    /// Append one record to its scope file.
    pub fn append(&self, rec: &MemoryRecord) -> std::io::Result<()> {
        append_jsonl(&self.scope_path(&rec.scope), rec)
    }

    /// Load the live records for a scope: latest-write-wins per id, with any id
    /// whose latest record is a tombstone excluded. A corrupt line is skipped
    /// (fail-open), never fatal.
    pub fn load_scope(&self, scope: &str) -> Vec<MemoryRecord> {
        let path = self.scope_path(scope);
        let mut latest = HashMap::new();
        for rec in read_jsonl::<MemoryRecord>(&path) {
            if rec.scope == scope {
                latest.insert(rec.id.clone(), rec);
            }
        }
        latest.into_values().filter(|r| !r.tombstone).collect()
    }

    /// List the scopes that have a store file on disk (the `<stem>.jsonl`
    /// filenames, sans extension). Note these are the *sanitized* stems, which
    /// equal the original scope for the common `personal` / `project_<name>`
    /// cases. Used to resolve a record id back to its scope (e.g. the `fetch`
    /// MCP alias, which receives only an id).
    pub fn scopes(&self) -> Vec<String> {
        let Ok(entries) = fs::read_dir(&self.root) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for entry in entries.flatten() {
            let name = entry.file_name();
            if let Some(stem) = name.to_str().and_then(|name| name.strip_suffix(".jsonl")) {
                out.push(stem.to_owned());
            }
        }
        out.sort();
        out
    }

    /// Best-effort lookup of a live (non-tombstoned) record by a *bare* id,
    /// scanning scopes in sorted order and returning the first match. Ids embed
    /// their scope (plus timestamp + text) in the hash, so a cross-scope
    /// collision would require identical inputs and is not expected; still,
    /// prefer the scope-qualified path (e.g. the `fetch` MCP alias) when the
    /// scope is known, and treat this as a fallback for legacy bare ids.
    /// `None` if not found.
    pub fn get(&self, id: &str) -> Option<MemoryRecord> {
        for stem in self.scopes() {
            let path = self.root.join(format!("{stem}.jsonl"));
            let mut by_scope = BTreeMap::new();
            for rec in read_jsonl::<MemoryRecord>(&path) {
                if rec.id == id {
                    by_scope.insert(rec.scope.clone(), rec);
                }
            }
            if let Some(rec) = by_scope.into_values().find(|r| !r.tombstone) {
                return Some(rec);
            }
        }
        None
    }

    /// Tombstone an id within a scope by appending a tombstone record.
    pub fn tombstone(&self, scope: &str, id: &str) -> std::io::Result<()> {
        let rec = MemoryRecord {
            id: id.to_string(),
            scope: scope.to_string(),
            ts: now_secs(),
            kind: MemoryKind::Conversation,
            body: String::new(),
            embedding: Vec::new(),
            drift_at_ingest: 0.0,
            supersedes: None,
            tombstone: true,
        };
        self.append(&rec)
    }
}

/// Current unix time in seconds (0 on clock error — never panics).
pub fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Cosine similarity between two equal-length vectors. Returns 0.0 on length
/// mismatch or empty/zero input (defensive — recall must never panic).
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na * nb)
}

/// Rank `records` by cosine similarity of their embedding to `query`, returning
/// up to `k` `(similarity, record)` pairs, highest first. Records with empty
/// embeddings are skipped.
pub fn top_k<'a>(
    query: &[f32],
    records: &'a [MemoryRecord],
    k: usize,
) -> Vec<(f32, &'a MemoryRecord)> {
    let mut scored: Vec<(f32, &MemoryRecord)> = records
        .iter()
        .filter(|r| !r.embedding.is_empty())
        .map(|r| (cosine(query, &r.embedding), r))
        .collect();
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    scored.truncate(k);
    scored
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(id: &str, scope: &str, body: &str, emb: Vec<f32>) -> MemoryRecord {
        MemoryRecord {
            id: id.to_string(),
            scope: scope.to_string(),
            ts: now_secs(),
            kind: MemoryKind::Decision,
            body: body.to_string(),
            embedding: emb,
            drift_at_ingest: 5.0,
            supersedes: None,
            tombstone: false,
        }
    }

    fn temp_root(tag: &str) -> PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!(
            "axiom_mem_test_{tag}_{}_{}",
            now_secs(),
            std::process::id()
        ));
        p
    }

    #[test]
    fn append_then_load_roundtrip() {
        let root = temp_root("roundtrip");
        let store = MemoryStore::open(&root).unwrap();
        store
            .append(&rec("a", "personal", "use 4-space indent", vec![1.0, 0.0]))
            .unwrap();
        let loaded = store.load_scope("personal");
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].body, "use 4-space indent");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn scopes_lists_files_and_get_resolves_id_across_scopes() {
        let root = temp_root("scopes_get");
        let store = MemoryStore::open(&root).unwrap();
        store
            .append(&rec("p1", "personal", "personal note", vec![1.0, 0.0]))
            .unwrap();
        store
            .append(&rec("x1", "project_acme", "acme note", vec![0.0, 1.0]))
            .unwrap();

        let mut scopes = store.scopes();
        scopes.sort();
        assert_eq!(scopes, vec!["personal", "project_acme"]);

        // get() finds a record regardless of which scope it lives in.
        assert_eq!(store.get("p1").unwrap().body, "personal note");
        assert_eq!(store.get("x1").unwrap().body, "acme note");
        assert!(store.get("missing").is_none());

        // A tombstoned record is not returned by get().
        store.tombstone("personal", "p1").unwrap();
        assert!(store.get("p1").is_none());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn latest_write_wins_per_id() {
        let root = temp_root("latest");
        let store = MemoryStore::open(&root).unwrap();
        store
            .append(&rec("x", "personal", "old", vec![1.0]))
            .unwrap();
        store
            .append(&rec("x", "personal", "new", vec![1.0]))
            .unwrap();
        let loaded = store.load_scope("personal");
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].body, "new");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn tombstone_excludes_record() {
        let root = temp_root("tomb");
        let store = MemoryStore::open(&root).unwrap();
        store
            .append(&rec("k", "personal", "secret-ish", vec![1.0]))
            .unwrap();
        store.tombstone("personal", "k").unwrap();
        let loaded = store.load_scope("personal");
        assert!(loaded.is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn scopes_are_isolated() {
        let root = temp_root("iso");
        let store = MemoryStore::open(&root).unwrap();
        store
            .append(&rec("p", "project:aaa", "repo A secret", vec![1.0]))
            .unwrap();
        store
            .append(&rec("q", "project:bbb", "repo B secret", vec![1.0]))
            .unwrap();
        let a = store.load_scope("project:aaa");
        let b = store.load_scope("project:bbb");
        assert_eq!(a.len(), 1);
        assert_eq!(b.len(), 1);
        assert_eq!(a[0].body, "repo A secret");
        assert_eq!(b[0].body, "repo B secret");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn colliding_project_names_keep_records_and_tombstones_separate() {
        let root = temp_root("colliding");
        let store = MemoryStore::open(&root).unwrap();
        let a = "project:client.one";
        let b = "project:client_one";
        store.append(&rec("same", a, "repo A", vec![1.0])).unwrap();
        store.append(&rec("same", b, "repo B", vec![1.0])).unwrap();
        store.append(&rec("other", b, "extra", vec![1.0])).unwrap();

        let loaded = store.load_scope(a);
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].body, "repo A");
        assert_eq!(store.load_scope(b).len(), 2);
        assert!(store.load_scope("project_client_one").is_empty());
        assert_eq!(store.get("other").unwrap().scope, b);

        store.tombstone(a, "same").unwrap();
        let reopened = MemoryStore::open(&root).unwrap();
        assert!(reopened.load_scope(a).is_empty());
        assert_eq!(reopened.load_scope(b).len(), 2);
        assert_eq!(reopened.get("same").unwrap().body, "repo B");
        reopened.tombstone(b, "same").unwrap();
        assert!(reopened.get("same").is_none());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn append_preserves_an_unterminated_last_record() {
        let root = temp_root("unterminated");
        let store = MemoryStore::open(&root).unwrap();
        let prior = rec("a", "personal", "before", vec![1.0]);
        fs::write(
            store.scope_path("personal"),
            serde_json::to_vec(&prior).unwrap(),
        )
        .unwrap();
        store
            .append(&rec("b", "personal", "after", vec![1.0]))
            .unwrap();
        assert_eq!(store.get("a").unwrap().body, "before");
        assert_eq!(store.get("b").unwrap().body, "after");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn corrupt_line_is_skipped() {
        let root = temp_root("corrupt");
        let store = MemoryStore::open(&root).unwrap();
        store
            .append(&rec("good", "personal", "ok", vec![1.0]))
            .unwrap();
        let path = store.scope_path("personal");
        let mut f = OpenOptions::new().append(true).open(path).unwrap();
        f.write_all(b"{ this is not json\n").unwrap();
        let loaded = store.load_scope("personal");
        assert_eq!(loaded.len(), 1);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn cosine_identical_is_one() {
        let v = vec![0.6, 0.8];
        assert!((cosine(&v, &v) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn cosine_orthogonal_is_zero() {
        assert!(cosine(&[1.0, 0.0], &[0.0, 1.0]).abs() < 1e-6);
    }

    #[test]
    fn cosine_length_mismatch_is_zero() {
        assert_eq!(cosine(&[1.0, 0.0], &[1.0]), 0.0);
    }

    #[test]
    fn top_k_ranks_by_similarity() {
        let recs = vec![
            rec("near", "personal", "near", vec![1.0, 0.0]),
            rec("far", "personal", "far", vec![0.0, 1.0]),
            // Unit vector at 45° = (1/√2, 1/√2); use the exact constant so the
            // clippy `approx_constant` correctness lint stays clean.
            rec(
                "mid",
                "personal",
                "mid",
                vec![
                    std::f32::consts::FRAC_1_SQRT_2,
                    std::f32::consts::FRAC_1_SQRT_2,
                ],
            ),
        ];
        let ranked = top_k(&[1.0, 0.0], &recs, 2);
        assert_eq!(ranked.len(), 2);
        assert_eq!(ranked[0].1.id, "near");
        assert_eq!(ranked[1].1.id, "mid");
    }

    #[test]
    fn top_k_skips_empty_embeddings() {
        let recs = vec![rec("e", "personal", "empty", vec![])];
        let ranked = top_k(&[1.0, 0.0], &recs, 5);
        assert!(ranked.is_empty());
    }
}
