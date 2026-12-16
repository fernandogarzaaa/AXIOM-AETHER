//! Lightweight inter-agent task coordination board.
//!
//! Provides a persistent, channel-scoped task queue that multiple agents
//! (Claude, Codex, local scripts) can use to hand work to each other through
//! a shared Axiom instance. Tasks carry an optional Axiom compression digest
//! so the receiver can reconstruct the full context without re-reading it.
//!
//! Storage: one JSONL file per channel under `AXIOM_TASK_DIR`.
//! Writers lock a stable sidecar across MCP processes, including during
//! appends and atomic replacement of a channel snapshot.
//!
//! # Lifecycle
//! ```text
//! axiom_post_task  →  Pending
//! axiom_claim_task →  Claimed   (assigned to one agent)
//! axiom_task_result→  Done | Failed
//! ```

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fs,
    io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::atomic_write::lock_for_update;

/// Lifecycle state of a task.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TaskStatus {
    Pending,
    Claimed,
    Done,
    Failed,
}

impl std::fmt::Display for TaskStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TaskStatus::Pending => write!(f, "pending"),
            TaskStatus::Claimed => write!(f, "claimed"),
            TaskStatus::Done => write!(f, "done"),
            TaskStatus::Failed => write!(f, "failed"),
        }
    }
}

/// A single task entry stored in the board.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct TaskEntry {
    /// Unique task identifier (UUID v4).
    pub task_id: String,
    /// Channel name (namespaced work queue).
    pub channel: String,
    /// Current lifecycle status.
    pub status: TaskStatus,
    /// Human-readable description of the work to be done.
    pub description: String,
    /// Optional Axiom context fingerprint from `axiom_compress_path`.
    /// The claimer can call `axiom_expand` to retrieve dropped symbols.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_digest: Option<String>,
    /// Agent-reported remaining token budget when the task was posted.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub budget_snapshot: Option<usize>,
    /// 0 = normal, 1 = high priority.
    #[serde(default)]
    pub priority: u8,
    /// Identifier of the agent that posted the task.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub posted_by: Option<String>,
    /// Identifier of the agent that claimed the task.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub claimed_by: Option<String>,
    /// Result body written by the claimer on completion/failure.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<String>,
    /// Unix seconds when the task was posted.
    pub posted_at: u64,
    /// Unix seconds when the task was claimed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub claimed_at: Option<u64>,
    /// Unix seconds when the task reached Done or Failed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub done_at: Option<u64>,
}

/// A physical log can contain case variants of a channel on case-insensitive
/// filesystems. Keep their identities separate while preserving queue order.
#[derive(Default)]
struct TaskLog {
    rows: Vec<TaskEntry>,
    positions: HashMap<(String, String), usize>,
    had_duplicates: bool,
}

impl TaskLog {
    fn merge(&mut self, task: TaskEntry) -> bool {
        let key = (task.channel.clone(), task.task_id.clone());
        if let Some(&index) = self.positions.get(&key) {
            self.had_duplicates = true;
            let current = &mut self.rows[index];
            match (&current.status, &task.status) {
                (
                    TaskStatus::Pending,
                    TaskStatus::Claimed | TaskStatus::Done | TaskStatus::Failed,
                )
                | (TaskStatus::Claimed, TaskStatus::Done | TaskStatus::Failed) => *current = task,
                _ => return false,
            }
        } else {
            self.positions.insert(key, self.rows.len());
            self.rows.push(task);
        }
        true
    }

    fn snapshot(path: &Path) -> io::Result<Self> {
        let mut log = Self::default();
        if !path.try_exists()? {
            return Ok(log);
        }
        let _lock = lock_for_update(path)?;
        let file = fs::File::open(path)?;
        for line in BufReader::new(file).lines().map_while(Result::ok) {
            if let Ok(task) = serde_json::from_str(&line) {
                log.merge(task);
            }
        }
        Ok(log)
    }

    fn read(path: &Path) -> io::Result<Self> {
        let mut log = Self::default();
        let file = match fs::File::open(path) {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(log),
            Err(e) => return Err(e),
        };
        for line in BufReader::new(file).lines() {
            let line = line?;
            if !line.trim().is_empty() {
                log.merge(serde_json::from_str(&line)?);
            }
        }
        Ok(log)
    }

    fn replace(&self, path: &Path) -> io::Result<()> {
        let mut snapshot = Vec::new();
        for task in &self.rows {
            serde_json::to_writer(&mut snapshot, task)?;
            snapshot.push(b'\n');
        }
        crate::atomic_write::write_replacing_or_fail(path, &snapshot)
    }
}

/// Persistent inter-agent task board backed by per-channel JSONL files.
pub struct TaskBoard {
    root: PathBuf,
}

impl TaskBoard {
    /// Open the board, creating the storage directory if needed.
    pub fn open(root: impl AsRef<Path>) -> std::io::Result<Self> {
        let root = root.as_ref().to_path_buf();
        fs::create_dir_all(&root)?;
        Ok(Self { root })
    }

    /// Open from the `AXIOM_TASK_DIR` env var (default `checkpoints/tasks/`).
    pub fn from_env() -> std::io::Result<Self> {
        let dir =
            std::env::var("AXIOM_TASK_DIR").unwrap_or_else(|_| "checkpoints/tasks".to_string());
        Self::open(dir)
    }

    fn channel_path(&self, channel: &str) -> PathBuf {
        let stem: String = channel
            .bytes()
            .flat_map(|b| {
                if b.is_ascii_alphanumeric() || b == b'-' || b == b'_' {
                    vec![b as char]
                } else {
                    format!("%{b:02X}").chars().collect::<Vec<_>>()
                }
            })
            .collect();
        self.root.join(format!("{stem}.jsonl"))
    }

    /// Reconcile snapshots, counting unique tasks inserted or advanced.
    /// A retry keeps the destination's owner and result on equal progress.
    pub fn import_tasks(&self, tasks: Vec<TaskEntry>) -> io::Result<usize> {
        let mut channels = BTreeMap::<String, TaskLog>::new();
        for task in tasks {
            channels
                .entry(task.channel.clone())
                .or_default()
                .merge(task);
        }
        let mut changed = 0;
        for (channel, incoming) in channels {
            let path = self.channel_path(&channel);
            let _lock = lock_for_update(&path)?;
            let mut log = TaskLog::read(&path)?;
            let mut dirty = log.had_duplicates;
            for task in incoming.rows {
                // A result from a separate board cannot complete a local claim.
                if log
                    .positions
                    .get(&(task.channel.clone(), task.task_id.clone()))
                    .is_some_and(|&i| log.rows[i].status == TaskStatus::Claimed)
                {
                    continue;
                }
                if log.merge(task) {
                    changed += 1;
                    dirty = true;
                }
            }
            if dirty {
                log.replace(&path)?;
            }
        }
        Ok(changed)
    }

    /// Post a new task to `channel`. Returns the created entry.
    pub fn post_task(
        &self,
        channel: &str,
        description: impl Into<String>,
        context_digest: Option<String>,
        budget_snapshot: Option<usize>,
        priority: u8,
        posted_by: Option<String>,
    ) -> std::io::Result<TaskEntry> {
        let entry = TaskEntry {
            task_id: Uuid::new_v4().to_string(),
            channel: channel.to_string(),
            status: TaskStatus::Pending,
            description: description.into(),
            context_digest,
            budget_snapshot,
            priority,
            posted_by,
            claimed_by: None,
            result: None,
            posted_at: now_secs(),
            claimed_at: None,
            done_at: None,
        };

        let path = self.channel_path(channel);
        let _lock = lock_for_update(&path)?;
        let mut file = fs::OpenOptions::new()
            .create(true)
            .read(true)
            .append(true)
            .open(&path)?;
        if file.metadata()?.len() != 0 {
            file.seek(SeekFrom::End(-1))?;
            let mut last = [0];
            file.read_exact(&mut last)?;
            if last != *b"\n" {
                drop(file);
                let mut log = TaskLog::read(&path)?;
                log.rows.push(entry.clone());
                log.replace(&path)?;
                return Ok(entry);
            }
        }
        let mut line = serde_json::to_vec(&entry)?;
        line.push(b'\n');
        file.write_all(&line)?;
        Ok(entry)
    }

    /// Claim the highest-priority oldest pending task in `channel`.
    /// Returns `None` when no pending tasks exist.
    pub fn claim_task(
        &self,
        channel: &str,
        agent_id: Option<String>,
    ) -> std::io::Result<Option<TaskEntry>> {
        let path = self.channel_path(channel);
        let _lock = lock_for_update(&path)?;
        let mut log = TaskLog::read(&path)?;
        let tasks = &mut log.rows;

        // Find index of best candidate: highest priority first, then oldest
        // (earliest posted_at), then lowest insertion index to break ties.
        let idx = tasks
            .iter()
            .enumerate()
            .filter(|(_, t)| t.channel == channel && t.status == TaskStatus::Pending)
            .min_by(|(ia, a), (ib, b)| {
                // Higher priority wins (descending), then earlier posted_at
                // (ascending), then lower index (ascending) to break ties.
                b.priority
                    .cmp(&a.priority)
                    .then(a.posted_at.cmp(&b.posted_at))
                    .then(ia.cmp(ib))
            });

        let Some((i, _)) = idx else {
            return Ok(None);
        };

        tasks[i].status = TaskStatus::Claimed;
        tasks[i].claimed_by = agent_id;
        tasks[i].claimed_at = Some(now_secs());

        let claimed = tasks[i].clone();
        log.replace(&path)?;
        Ok(Some(claimed))
    }

    /// Record the result of a claimed task.
    /// `success` = true → Done, false → Failed.
    pub fn task_result(
        &self,
        task_id: &str,
        result: impl Into<String>,
        success: bool,
    ) -> std::io::Result<bool> {
        let mut owner = None;
        let needle = serde_json::to_string(task_id)?;
        for path in self.log_paths()? {
            let _lock = lock_for_update(&path)?;
            if !fs::read_to_string(&path)?.contains(&needle) {
                continue;
            }
            for task in TaskLog::read(&path)?.rows {
                if task.task_id != task_id {
                    continue;
                }
                if owner.is_some() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "ambiguous task ID",
                    ));
                }
                owner = Some((path.clone(), task.channel));
            }
        }
        let Some((path, channel)) = owner else {
            return Ok(false);
        };
        let _lock = lock_for_update(&path)?;
        let mut log = TaskLog::read(&path)?;
        let Some(task) = log
            .rows
            .iter_mut()
            .find(|t| t.channel == channel && t.task_id == task_id)
        else {
            return Ok(false);
        };
        if task.status != TaskStatus::Claimed {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "task is not claimed",
            ));
        }

        task.status = if success {
            TaskStatus::Done
        } else {
            TaskStatus::Failed
        };
        task.result = Some(result.into());
        task.done_at = Some(now_secs());

        log.replace(&path)?;
        Ok(true)
    }

    /// List tasks in `channel`, optionally filtered by status string.
    pub fn list_tasks(&self, channel: &str, status_filter: Option<&str>) -> Vec<TaskEntry> {
        TaskLog::snapshot(&self.channel_path(channel))
            .unwrap_or_default()
            .rows
            .into_iter()
            .filter(|t| {
                t.channel == channel && status_filter.is_none_or(|f| t.status.to_string() == f)
            })
            .collect()
    }

    /// Return logical channel names, not their percent-encoded filenames.
    pub fn channels(&self) -> Vec<String> {
        let mut names = BTreeSet::new();
        for path in self.log_paths().unwrap_or_default() {
            if let Ok(log) = TaskLog::snapshot(&path) {
                names.extend(log.rows.into_iter().map(|task| task.channel));
            }
        }
        names.into_iter().collect()
    }

    fn log_paths(&self) -> io::Result<Vec<PathBuf>> {
        let mut paths = Vec::new();
        for entry in fs::read_dir(&self.root)? {
            let path = entry?.path();
            if path
                .file_name()
                .is_some_and(|name| name.as_encoded_bytes().ends_with(b".jsonl"))
            {
                paths.push(path);
            }
        }
        Ok(paths)
    }
}

fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_board_std() -> (TaskBoard, PathBuf) {
        let dir = std::env::temp_dir().join(format!("axiom_task_test_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let board = TaskBoard::open(&dir).unwrap();
        (board, dir)
    }

    #[test]
    fn post_creates_pending_task() {
        let (board, _dir) = tmp_board_std();
        let task = board
            .post_task("test-chan", "do something", None, None, 0, None)
            .unwrap();
        assert_eq!(task.status, TaskStatus::Pending);
        assert!(!task.task_id.is_empty());
    }

    #[test]
    fn claim_returns_oldest_pending() {
        let (board, _dir) = tmp_board_std();
        board
            .post_task("chan", "first", None, None, 0, None)
            .unwrap();
        board
            .post_task("chan", "second", None, None, 0, None)
            .unwrap();
        let claimed = board.claim_task("chan", Some("agent-1".into())).unwrap();
        assert!(claimed.is_some());
        let c = claimed.unwrap();
        assert_eq!(c.status, TaskStatus::Claimed);
        assert_eq!(c.claimed_by.as_deref(), Some("agent-1"));
        assert_eq!(c.description, "first");
    }

    #[test]
    fn claim_returns_none_when_empty() {
        let (board, _dir) = tmp_board_std();
        let r = board.claim_task("empty-chan", None).unwrap();
        assert!(r.is_none());
    }

    #[test]
    fn task_result_marks_done() {
        let (board, _dir) = tmp_board_std();
        let t = board
            .post_task("chan", "work", None, None, 0, None)
            .unwrap();
        board.claim_task("chan", None).unwrap();
        let ok = board.task_result(&t.task_id, "finished!", true).unwrap();
        assert!(ok);
        let tasks = board.list_tasks("chan", Some("done"));
        assert_eq!(tasks.len(), 1);
        assert_eq!(tasks[0].result.as_deref(), Some("finished!"));
    }

    #[test]
    fn high_priority_claimed_first() {
        let (board, _dir) = tmp_board_std();
        board
            .post_task("chan", "normal", None, None, 0, None)
            .unwrap();
        board
            .post_task("chan", "urgent", None, None, 1, Some("codex".into()))
            .unwrap();
        let claimed = board.claim_task("chan", None).unwrap().unwrap();
        assert_eq!(claimed.description, "urgent");
    }

    #[test]
    fn list_tasks_filters_by_status() {
        let (board, _dir) = tmp_board_std();
        board.post_task("ch", "a", None, None, 0, None).unwrap();
        board.post_task("ch", "b", None, None, 0, None).unwrap();
        board.claim_task("ch", None).unwrap();
        let pending = board.list_tasks("ch", Some("pending"));
        let claimed = board.list_tasks("ch", Some("claimed"));
        assert_eq!(pending.len(), 1);
        assert_eq!(claimed.len(), 1);
    }

    #[test]
    fn channels_lists_created_channels() {
        let (board, _dir) = tmp_board_std();
        board.post_task("alpha", "x", None, None, 0, None).unwrap();
        board.post_task("beta", "y", None, None, 0, None).unwrap();
        let mut chans = board.channels();
        chans.sort();
        assert!(chans.contains(&"alpha".to_string()));
        assert!(chans.contains(&"beta".to_string()));
    }

    #[test]
    fn import_preserves_owner_and_terminal_results_on_retry() {
        let (board, dir) = tmp_board_std();
        let pending = board.post_task("work", "job", None, None, 0, None).unwrap();
        let claimed = board
            .claim_task("work", Some("local".into()))
            .unwrap()
            .unwrap();
        let mut other = claimed.clone();
        other.claimed_by = Some("remote".into());
        assert_eq!(board.import_tasks(vec![pending.clone(), other]).unwrap(), 0);
        assert_eq!(
            board.list_tasks("work", None)[0].claimed_by.as_deref(),
            Some("local")
        );
        board.task_result(&pending.task_id, "keep", true).unwrap();
        let mut failed = claimed.clone();
        failed.status = TaskStatus::Failed;
        failed.result = Some("stale".into());
        assert_eq!(
            board.import_tasks(vec![failed, claimed, pending]).unwrap(),
            0
        );
        let reopened = TaskBoard::open(dir).unwrap();
        let tasks = reopened.list_tasks("work", None);
        assert_eq!(tasks.len(), 1);
        assert_eq!(tasks[0].status, TaskStatus::Done);
        assert_eq!(tasks[0].result.as_deref(), Some("keep"));
        assert!(reopened.claim_task("work", None).unwrap().is_none());
    }

    #[test]
    fn retry_cannot_finish_a_claim_from_another_queue() {
        let (legacy, _legacy_dir) = tmp_board_std();
        let (local, _local_dir) = tmp_board_std();
        let task = legacy
            .post_task("work", "job", None, None, 0, None)
            .unwrap();
        local.import_tasks(vec![task.clone()]).unwrap();
        local
            .claim_task("work", Some("local".into()))
            .unwrap()
            .unwrap();
        legacy
            .claim_task("work", Some("other".into()))
            .unwrap()
            .unwrap();
        legacy.task_result(&task.task_id, "remote", true).unwrap();
        assert_eq!(
            local.import_tasks(legacy.list_tasks("work", None)).unwrap(),
            0
        );
        assert!(local.task_result(&task.task_id, "local", true).unwrap());
        let rows = local.list_tasks("work", None);
        assert_eq!(rows[0].result.as_deref(), Some("local"));
        assert_eq!(rows[0].claimed_by.as_deref(), Some("local"));
    }

    #[test]
    fn import_advances_once_and_repairs_old_concatenated_snapshots() {
        let (board, dir) = tmp_board_std();
        let pending = board.post_task("work", "job", None, None, 0, None).unwrap();
        let mut claimed = pending.clone();
        claimed.status = TaskStatus::Claimed;
        let mut failed = claimed.clone();
        failed.status = TaskStatus::Failed;
        let rows = vec![claimed.clone(), failed.clone(), pending.clone()];
        assert_eq!(board.import_tasks(rows.clone()).unwrap(), 1);
        let path = dir.join("work.jsonl");
        let mut file = fs::OpenOptions::new().append(true).open(&path).unwrap();
        writeln!(file, "{}", serde_json::to_string(&pending).unwrap()).unwrap();
        drop(file);
        assert!(board.claim_task("work", None).unwrap().is_none());
        assert_eq!(board.import_tasks(rows).unwrap(), 0);
        assert_eq!(fs::read_to_string(path).unwrap().lines().count(), 1);
        assert_eq!(board.list_tasks("work", None)[0].status, TaskStatus::Failed);
    }

    #[test]
    fn completing_the_second_claim_leaves_the_first_claim_intact() {
        let (board, _) = tmp_board_std();
        for description in ["first", "second"] {
            board
                .post_task("work", description, None, None, 0, None)
                .unwrap();
        }
        let first = board.claim_task("work", None).unwrap().unwrap();
        let second = board.claim_task("work", None).unwrap().unwrap();
        assert!(board
            .task_result(&second.task_id, "finished", true)
            .unwrap());
        let rows = board.list_tasks("work", None);
        assert_eq!(rows[0].task_id, first.task_id);
        assert_eq!(rows[0].status, TaskStatus::Claimed);
        assert!(rows[0].result.is_none());
        assert_eq!(rows[1].task_id, second.task_id);
        assert_eq!(rows[1].result.as_deref(), Some("finished"));
    }

    #[test]
    fn same_id_in_two_channels_cannot_complete_an_arbitrary_task() {
        let (board, _) = tmp_board_std();
        let mut copied = board
            .post_task("Work", "original", None, None, 0, None)
            .unwrap();
        copied.channel = "work".into();
        copied.description = "copy".into();
        let id = copied.task_id.clone();
        assert_eq!(board.import_tasks(vec![copied.clone(), copied]).unwrap(), 1);
        for channel in ["Work", "work"] {
            assert!(board.claim_task(channel, None).unwrap().is_some());
        }
        assert_eq!(
            board
                .task_result(&id, "ambiguous", true)
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
        for channel in ["Work", "work"] {
            assert_eq!(board.list_tasks(channel, Some("claimed")).len(), 1);
        }
    }

    #[test]
    fn encoded_channels_keep_their_own_claims_and_results() {
        let (board, _) = tmp_board_std();
        let upper = "A/100%:🚀";
        let lower = "a/100%:🚀";
        board
            .post_task(upper, "upper", None, None, 1, None)
            .unwrap();
        let posted = board
            .post_task(lower, "lower", None, None, 0, None)
            .unwrap();
        let claimed = board.claim_task(lower, None).unwrap().unwrap();
        assert_eq!(claimed.task_id, posted.task_id);
        assert!(board.task_result(&claimed.task_id, "saved", false).unwrap());
        assert!(board
            .task_result(&claimed.task_id, "overwrite", true)
            .is_err());
        assert_eq!(board.channels(), [upper, lower]);
        assert_eq!(board.list_tasks(upper, None).len(), 1);
        assert_eq!(board.list_tasks(upper, None)[0].status, TaskStatus::Pending);
        assert_eq!(
            board.list_tasks(lower, Some("failed"))[0].result.as_deref(),
            Some("saved")
        );
    }

    #[test]
    fn posts_normalize_valid_unterminated_logs_and_reject_truncated_rows() {
        let (board, dir) = tmp_board_std();
        let entry = board
            .post_task("work", "first", None, None, 0, None)
            .unwrap();
        let path = dir.join("work.jsonl");
        fs::write(&path, serde_json::to_vec(&entry).unwrap()).unwrap();
        board
            .post_task("work", "second", None, None, 0, None)
            .unwrap();
        assert_eq!(board.list_tasks("work", None).len(), 2);

        let mut broken = fs::read(&path).unwrap();
        broken.push(b'{');
        fs::write(&path, &broken).unwrap();
        assert!(board
            .post_task("work", "third", None, None, 0, None)
            .is_err());
        assert_eq!(board.list_tasks("work", None).len(), 2);
        assert_eq!(board.channels(), ["work"]);
        assert!(board.claim_task("work", None).is_err());
        assert!(board.import_tasks(vec![entry]).is_err());
        assert_eq!(fs::read(path).unwrap(), broken);
    }
}
