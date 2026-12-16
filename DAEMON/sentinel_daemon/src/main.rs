#![allow(dead_code)]
#![allow(unused_variables)]
#![allow(unused_imports)]

// ===========================================================================
// sentinel-daemon: Monolithic Distribution
// ===========================================================================

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{broadcast, mpsc, Mutex};
use tokio::time::{interval, sleep};
use tokio_util::sync::CancellationToken;
use tracing::{debug, error, info, warn};
use walkdir::{DirEntry, WalkDir};

#[cfg(feature = "kuzu")]
use kuzu::{Connection, Database, SystemConfig, Value};

// ---------------------------------------------------------------------------
// 1. Shared Types & Config
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct IndexTask {
    pub path: PathBuf,
    pub modified_ts: u64,
    pub snippet: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProgressEvent {
    pub event_type: &'static str,
    pub indexed: u64,
    pub total: u64,
    pub skipped: u64,
    pub state: IndexingState,
    pub done: bool,
    pub current_path: String,
    pub fraction: f32,
    pub eta_seconds: Option<u64>,
    pub throughput_fps: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IndexingState {
    Running,
    Paused,
    Complete,
    Cancelled,
    Error,
}

struct Config {
    watch_paths: Vec<PathBuf>,
    cpu_threshold_pct: f32,
    kuzu_db_path: PathBuf,
    graph_log_path: PathBuf,
    bulk_index_state_path: PathBuf,
    daemon_ipc_address: String,
    embedding_ipc_address: String,
}

#[derive(Serialize, Deserialize)]
struct UserWatchConfig {
    watch_paths: Vec<String>,
}

fn user_watch_config_path(base: &Path) -> PathBuf {
    base.join("config").join("watch_paths.json")
}

fn save_user_watch_paths(paths: &[PathBuf]) {
    let base = if cfg!(windows) {
        dirs::data_local_dir()
            .unwrap_or_else(|| PathBuf::from(r"C:\ProgramData"))
            .join("SentinelAI")
    } else {
        let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
        PathBuf::from(home).join(".sentinel")
    };
    let cfg_path = user_watch_config_path(&base);
    if let Some(parent) = cfg_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let payload = UserWatchConfig {
        watch_paths: paths
            .iter()
            .map(|p| p.to_string_lossy().to_string())
            .collect(),
    };
    if let Ok(json) = serde_json::to_string_pretty(&payload) {
        let _ = fs::write(cfg_path, json);
    }
}

impl Config {
    fn load() -> Self {
        let base = if cfg!(windows) {
            dirs::data_local_dir()
                .unwrap_or_else(|| PathBuf::from(r"C:\ProgramData"))
                .join("SentinelAI")
        } else {
            let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
            PathBuf::from(home).join(".sentinel")
        };

        let _ = fs::create_dir_all(&base);
        let _ = fs::create_dir_all(base.join("state"));
        let _ = fs::create_dir_all(base.join("config"));

        let path_sep = if cfg!(windows) { ';' } else { ':' };
        let default_watch = if cfg!(windows) {
            vec![dirs::desktop_dir()
                .or_else(dirs::home_dir)
                .unwrap_or_else(|| PathBuf::from(r"C:\Users"))]
        } else {
            vec![PathBuf::from("/home/rudra")]
        };

        // 1. Prefer user-writable %LOCALAPPDATA%\SentinelAI\config\watch_paths.json
        let json_watch: Option<Vec<PathBuf>> = fs::read_to_string(user_watch_config_path(&base))
            .ok()
            .and_then(|s| serde_json::from_str::<UserWatchConfig>(&s).ok())
            .map(|u| {
                u.watch_paths
                    .into_iter()
                    .map(|p| p.trim().to_string())
                    .filter(|p| !p.is_empty())
                    .map(PathBuf::from)
                    .collect::<Vec<_>>()
            })
            .filter(|v| !v.is_empty());

        // 2. Fallback to SENTINEL_WATCH_PATHS env var or ProgramData sentinel.env
        let env_watch = std::env::var("SENTINEL_WATCH_PATHS").ok().or_else(|| {
            let env_path = PathBuf::from(r"C:\ProgramData\SentinelAI\config\sentinel.env");
            if let Ok(text) = fs::read_to_string(env_path) {
                for line in text.lines() {
                    if let Some(rest) = line.trim().strip_prefix("SENTINEL_WATCH_PATHS=") {
                        if !rest.trim().is_empty() {
                            return Some(rest.trim().to_string());
                        }
                    }
                }
            }
            None
        });

        let watch_paths = json_watch
            .or_else(|| {
                env_watch
                    .map(|s| {
                        s.split(path_sep)
                            .map(|p| p.trim())
                            .filter(|p| !p.is_empty())
                            .map(PathBuf::from)
                            .collect::<Vec<_>>()
                    })
                    .filter(|v| !v.is_empty())
            })
            .unwrap_or(default_watch);

        Self {
            watch_paths,
            cpu_threshold_pct: std::env::var("SENTINEL_CPU_THRESHOLD")
                .ok()
                .and_then(|s| s.trim().parse().ok())
                .unwrap_or(85.0),
            kuzu_db_path: PathBuf::from(
                std::env::var("SENTINEL_KUZU_PATH")
                    .unwrap_or_else(|_| base.join("graph").to_string_lossy().into()),
            ),
            graph_log_path: base.join("state").join("graph.ndjson"),
            bulk_index_state_path: base.join("state").join("bulk_index.json"),
            daemon_ipc_address: std::env::var("SENTINEL_DAEMON_ADDRESS")
                .map(|s| s.trim().to_string())
                .unwrap_or_else(|_| "127.0.0.1:19410".into()),
            embedding_ipc_address: std::env::var("SENTINEL_EMBEDDING_ADDRESS")
                .map(|s| s.trim().to_string())
                .unwrap_or_else(|_| "127.0.0.1:19411".into()),
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Resource Governor
// ---------------------------------------------------------------------------

pub struct Governor {
    threshold: f32,
    should_yield: Arc<AtomicBool>,
}

impl Governor {
    pub fn new(threshold_pct: f32) -> Self {
        Self {
            threshold: threshold_pct,
            should_yield: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn start(&self) {
        let flag = self.should_yield.clone();
        // Ensure background indexing doesn't stall completely on normal desktop CPU usage
        let threshold = self.threshold.max(75.0);

        tokio::spawn(async move {
            use sysinfo::{CpuRefreshKind, RefreshKind, System};
            let mut sys = System::new_with_specifics(
                RefreshKind::new().with_cpu(CpuRefreshKind::everything()),
            );
            let mut tick = interval(Duration::from_secs(2));
            info!(threshold, "Resource Governor started");

            loop {
                tick.tick().await;
                sys.refresh_cpu_usage();
                let usage = sys.global_cpu_info().cpu_usage();
                let yield_now = usage >= threshold;
                flag.store(yield_now, Ordering::Relaxed);
            }
        });
    }

    pub fn pause_flag(&self) -> Arc<AtomicBool> {
        self.should_yield.clone()
    }
}

// ---------------------------------------------------------------------------
// 3. Directory Filtering & Text Extraction
// ---------------------------------------------------------------------------

const MAX_TEXT_READ_BYTES: u64 = 2 * 1024 * 1024; // 2 MB text read cap
const MAX_SNIPPET_CHARS: usize = 3000;

const IGNORED_DIRS: &[&str] = &[
    "node_modules",
    "venv",
    ".venv",
    "env",
    "__pycache__",
    "target",
    ".git",
    ".hg",
    ".svn",
    ".cache",
    ".next",
    ".nuxt",
    ".turbo",
    "dist",
    "build",
    "out",
    "AppData",
    "$RECYCLE.BIN",
    "System Volume Information",
    ".gemini",
    ".vscode",
    ".idea",
    "site-packages",
    "pkg",
];

fn is_ignored_entry(entry: &DirEntry) -> bool {
    if entry.depth() == 0 {
        return false;
    }
    let name = entry.file_name().to_string_lossy();
    if entry.file_type().is_dir() {
        if name.starts_with('.') {
            return true;
        }
        return IGNORED_DIRS
            .iter()
            .any(|ig| name.eq_ignore_ascii_case(ig));
    }
    // Skip temporary/lock/compiled artifacts
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".pyc")
        || lower.ends_with(".pyo")
        || lower.ends_with(".pdb")
        || lower.ends_with(".dll")
        || lower.ends_with(".exe")
        || lower.ends_with(".rlib")
        || lower.ends_with(".rmeta")
        || lower.ends_with(".d")
        || lower.ends_with(".o")
        || lower.ends_with(".obj")
        || lower.ends_with(".bin")
        || lower.ends_with(".onnx")
        || lower.ends_with(".gguf")
        || lower.ends_with(".lock")
        || lower == "package-lock.json"
}

fn is_text_extension(ext: &str) -> bool {
    matches!(
        ext,
        "txt"
            | "md"
            | "markdown"
            | "rst"
            | "py"
            | "rs"
            | "js"
            | "jsx"
            | "ts"
            | "tsx"
            | "json"
            | "toml"
            | "yaml"
            | "yml"
            | "ini"
            | "cfg"
            | "conf"
            | "env"
            | "ps1"
            | "sh"
            | "bat"
            | "cmd"
            | "html"
            | "htm"
            | "css"
            | "scss"
            | "sql"
            | "csv"
            | "tsv"
            | "xml"
            | "c"
            | "cpp"
            | "h"
            | "hpp"
            | "java"
            | "go"
            | "rb"
            | "php"
            | "log"
            | "tex"
            | "ipynb"
    )
}

pub fn extract_file_snippet_sync(path: &Path) -> String {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    let Ok(meta) = fs::metadata(path) else {
        return String::new();
    };

    if meta.len() == 0 {
        return String::new();
    }

    // DOCX extraction via docx-rs or zip XML fallback
    if ext == "docx" && meta.len() <= 16 * 1024 * 1024 {
        if let Ok(bytes) = fs::read(path) {
            if let Ok(doc) = docx_rs::read_docx(&bytes) {
                let raw = serde_json::to_string(&doc.document).unwrap_or_default();
                // Pull readable text fields out of serialized docx structure
                let mut extracted = String::new();
                for part in raw.split("\"text\":\"") {
                    if let Some(end) = part.find('"') {
                        let piece = &part[..end];
                        if !piece.is_empty() && !piece.starts_with('{') {
                            extracted.push_str(piece);
                            extracted.push(' ');
                            if extracted.len() >= MAX_SNIPPET_CHARS {
                                break;
                            }
                        }
                    }
                }
                if !extracted.trim().is_empty() {
                    return extracted.chars().take(MAX_SNIPPET_CHARS).collect();
                }
            }
        }
    }

    // Spreadsheet extraction via calamine
    if matches!(ext.as_str(), "xlsx" | "xls" | "ods") && meta.len() <= 16 * 1024 * 1024 {
        use calamine::{open_workbook_auto, Reader};
        if let Ok(mut wb) = open_workbook_auto(path) {
            let mut out = String::new();
            let sheet_names = wb.sheet_names().to_owned();
            for sheet in sheet_names.into_iter().take(3) {
                out.push_str(&sheet);
                out.push(' ');
                if let Ok(range) = wb.worksheet_range(&sheet) {
                    for row in range.rows().take(40) {
                        for cell in row.iter().take(15) {
                            let s = cell.to_string();
                            if !s.is_empty() {
                                out.push_str(&s);
                                out.push(' ');
                            }
                        }
                        if out.len() >= MAX_SNIPPET_CHARS {
                            break;
                        }
                    }
                }
                if out.len() >= MAX_SNIPPET_CHARS {
                    break;
                }
            }
            return out.chars().take(MAX_SNIPPET_CHARS).collect();
        }
    }

    // Plain-text / source code files
    if is_text_extension(&ext) && meta.len() <= MAX_TEXT_READ_BYTES {
        use std::io::Read;
        if let Ok(mut f) = fs::File::open(path) {
            let mut buf = vec![0u8; (meta.len() as usize).min(16 * 1024)];
            if let Ok(n) = f.read(&mut buf) {
                buf.truncate(n);
                let s = String::from_utf8_lossy(&buf);
                let cleaned: String = s
                    .chars()
                    .filter(|c| !c.is_control() || *c == '\n' || *c == '\t' || *c == ' ')
                    .take(MAX_SNIPPET_CHARS)
                    .collect();
                return cleaned;
            }
        }
    }

    // Lightweight printable-ASCII extraction for PDFs or other docs
    if ext == "pdf" && meta.len() <= 8 * 1024 * 1024 {
        use std::io::Read;
        if let Ok(mut f) = fs::File::open(path) {
            let mut buf = vec![0u8; (meta.len() as usize).min(64 * 1024)];
            if let Ok(n) = f.read(&mut buf) {
                buf.truncate(n);
                // Extract parenthesized PDF text strings `( ... )` when uncompressed
                let lossy = String::from_utf8_lossy(&buf);
                let mut words = String::new();
                let mut current = String::new();
                for ch in lossy.chars() {
                    if ch.is_ascii_alphanumeric() || ch == ' ' || ch == '-' || ch == '_' {
                        current.push(ch);
                    } else {
                        if current.trim().len() >= 4 {
                            words.push_str(current.trim());
                            words.push(' ');
                        }
                        current.clear();
                    }
                    if words.len() >= MAX_SNIPPET_CHARS {
                        break;
                    }
                }
                return words;
            }
        }
    }

    String::new()
}

fn build_embedding_document(path: &Path, snippet: &str) -> String {
    let filename = path
        .file_name()
        .map(|f| f.to_string_lossy().to_string())
        .unwrap_or_default();
    let parent = path
        .parent()
        .and_then(|p| p.file_name())
        .map(|f| f.to_string_lossy().to_string())
        .unwrap_or_default();
    let ext = path
        .extension()
        .map(|e| e.to_string_lossy().to_string())
        .unwrap_or_default();

    if snippet.trim().is_empty() {
        format!("File: {filename} ({ext}) in folder {parent}. Path: {}", path.display())
    } else {
        let trimmed: String = snippet.chars().take(1500).collect();
        format!(
            "File: {filename} ({ext}) in folder {parent}.\nContent:\n{trimmed}"
        )
    }
}

// ---------------------------------------------------------------------------
// 4. Graph & Lexical Store Backend
// ---------------------------------------------------------------------------

#[derive(Clone, Serialize, Deserialize)]
pub struct FileEntry {
    pub path: String,
    pub ts: u64,
    #[serde(default)]
    pub snippet: String,
}

pub trait GraphBackend: Send + Sync {
    fn upsert_file(&self, path: &Path, ts: u64, snippet: &str);
    fn needs_reindex(&self, path: &Path, ts: u64) -> bool;
    fn prune_outside_roots(&self, roots: &[PathBuf]) -> usize;
    fn query_time_range(
        &self,
        start: Option<u64>,
        end: Option<u64>,
        ext: Option<&str>,
        limit: usize,
    ) -> Vec<PathBuf>;
    fn bm25_search(&self, query: &str, limit: usize) -> Vec<(String, f32)>;
    fn file_count(&self) -> u64;
}

pub struct MockGraphStore {
    records: std::sync::Mutex<HashMap<PathBuf, FileEntry>>,
    log_path: PathBuf,
}

impl MockGraphStore {
    pub fn open(log_path: &Path) -> Result<Self> {
        if let Some(parent) = log_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let mut records = HashMap::new();
        if log_path.exists() {
            use std::io::BufRead;
            if let Ok(f) = fs::File::open(log_path) {
                for line in std::io::BufReader::new(f).lines().flatten() {
                    if let Ok(r) = serde_json::from_str::<FileEntry>(&line) {
                        let p = PathBuf::from(&r.path);
                        if p.exists() {
                            records.insert(p, r);
                        }
                    }
                }
            }
        }
        info!(count = records.len(), path = ?log_path, "GraphStore loaded");
        Ok(Self {
            records: std::sync::Mutex::new(records),
            log_path: log_path.to_path_buf(),
        })
    }

    fn rewrite_log(log_path: &Path, recs: &HashMap<PathBuf, FileEntry>) {
        use std::io::Write;
        if let Ok(f) = fs::File::create(log_path) {
            let mut w = std::io::BufWriter::new(f);
            for entry in recs.values() {
                if let Ok(line) = serde_json::to_string(entry) {
                    let _ = writeln!(w, "{line}");
                }
            }
        }
    }
}

fn tokenize_for_bm25(text: &str) -> Vec<String> {
    text.to_ascii_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|tok| tok.len() >= 2)
        .map(|s| s.to_string())
        .collect()
}

impl GraphBackend for MockGraphStore {
    fn upsert_file(&self, path: &Path, ts: u64, snippet: &str) {
        let path_str = path.to_string_lossy().to_string();
        let entry = FileEntry {
            path: path_str,
            ts,
            snippet: snippet.chars().take(1200).collect(),
        };
        {
            let mut recs = self.records.lock().unwrap();
            recs.insert(path.to_path_buf(), entry.clone());
        }
        use std::io::Write;
        if let Ok(mut f) = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.log_path)
        {
            if let Ok(line) = serde_json::to_string(&entry) {
                let _ = writeln!(f, "{line}");
            }
        }
    }

    fn needs_reindex(&self, path: &Path, ts: u64) -> bool {
        let recs = self.records.lock().unwrap();
        match recs.get(path) {
            None => true,
            Some(existing) => ts > existing.ts,
        }
    }

    fn prune_outside_roots(&self, roots: &[PathBuf]) -> usize {
        if roots.is_empty() {
            return 0;
        }
        let norm_roots: Vec<String> = roots
            .iter()
            .map(|r| {
                let mut s = r.to_string_lossy().replace('/', "\\");
                if cfg!(windows) {
                    s = s.to_ascii_lowercase();
                }
                if !s.ends_with('\\') {
                    s.push('\\');
                }
                s
            })
            .collect();

        let mut recs = self.records.lock().unwrap();
        let before = recs.len();
        recs.retain(|p, _| {
            if !p.exists() {
                return false;
            }
            let mut ps = p.to_string_lossy().replace('/', "\\");
            if cfg!(windows) {
                ps = ps.to_ascii_lowercase();
            }
            norm_roots
                .iter()
                .any(|nr| ps.starts_with(nr) || &ps == nr.trim_end_matches('\\'))
        });
        let removed = before.saturating_sub(recs.len());
        if removed > 0 {
            Self::rewrite_log(&self.log_path, &recs);
        }
        removed
    }

    fn query_time_range(
        &self,
        start: Option<u64>,
        end: Option<u64>,
        ext: Option<&str>,
        limit: usize,
    ) -> Vec<PathBuf> {
        let target_ext = ext.map(|e| e.trim_start_matches('.').to_ascii_lowercase());
        let recs = self.records.lock().unwrap();
        let mut matched: Vec<(&PathBuf, u64)> = recs
            .iter()
            .filter(|(p, entry)| {
                let time_ok =
                    start.map_or(true, |s| entry.ts >= s) && end.map_or(true, |e| entry.ts <= e);
                if !time_ok {
                    return false;
                }
                if let Some(ref want_ext) = target_ext {
                    let file_ext = p
                        .extension()
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    if &file_ext != want_ext {
                        return false;
                    }
                }
                true
            })
            .map(|(p, entry)| (p, entry.ts))
            .collect();

        // Sort most-recent first
        matched.sort_by(|a, b| b.1.cmp(&a.1));
        matched
            .into_iter()
            .take(limit)
            .map(|(p, _)| p.clone())
            .collect()
    }

    fn bm25_search(&self, query: &str, limit: usize) -> Vec<(String, f32)> {
        let q_terms = tokenize_for_bm25(query);
        if q_terms.is_empty() {
            return Vec::new();
        }

        let recs = self.records.lock().unwrap();
        if recs.is_empty() {
            return Vec::new();
        }

        let n_docs = recs.len() as f32;
        // Pre-tokenized docs & document frequency for query terms
        let mut df: HashMap<&str, usize> = HashMap::new();
        let mut docs: Vec<(&str, Vec<String>, Vec<String>, Vec<String>)> =
            Vec::with_capacity(recs.len());
        let mut total_len = 0usize;

        for (path_buf, entry) in recs.iter() {
            let fname = path_buf
                .file_name()
                .map(|f| f.to_string_lossy().to_string())
                .unwrap_or_default();
            let name_toks = tokenize_for_bm25(&fname);
            let path_toks = tokenize_for_bm25(&entry.path);
            let body_toks = tokenize_for_bm25(&entry.snippet);

            total_len += name_toks.len() * 3 + path_toks.len() + body_toks.len();

            for qt in &q_terms {
                let present = name_toks.iter().any(|t| t.contains(qt.as_str()))
                    || path_toks.iter().any(|t| t.contains(qt.as_str()))
                    || body_toks.iter().any(|t| t == qt);
                if present {
                    *df.entry(qt.as_str()).or_insert(0) += 1;
                }
            }
            docs.push((&entry.path, name_toks, path_toks, body_toks));
        }

        let avgdl = (total_len as f32 / n_docs).max(1.0);
        let k1 = 1.5f32;
        let b = 0.75f32;

        let mut scored: Vec<(String, f32)> = Vec::new();
        for (path_str, name_toks, path_toks, body_toks) in docs {
            let dl = (name_toks.len() * 3 + path_toks.len() + body_toks.len()) as f32;
            let mut score = 0.0f32;

            for qt in &q_terms {
                let doc_freq = *df.get(qt.as_str()).unwrap_or(&0) as f32;
                if doc_freq == 0.0 {
                    continue;
                }
                let idf = ((n_docs - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0).ln();

                // Weighted term frequency: filename=4.0, path=1.5, content=1.0
                let name_tf = name_toks
                    .iter()
                    .filter(|t| *t == qt || t.contains(qt.as_str()))
                    .count() as f32
                    * 4.0;
                let path_tf = path_toks
                    .iter()
                    .filter(|t| *t == qt || t.contains(qt.as_str()))
                    .count() as f32
                    * 1.5;
                let body_tf = body_toks.iter().filter(|t| *t == qt).count() as f32;

                let tf = name_tf + path_tf + body_tf;
                if tf > 0.0 {
                    let num = tf * (k1 + 1.0);
                    let denom = tf + k1 * (1.0 - b + b * (dl / avgdl));
                    score += idf * (num / denom);
                }
            }

            if score > 0.0 {
                scored.push((path_str.to_string(), score));
            }
        }

        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(limit);
        scored
    }

    fn file_count(&self) -> u64 {
        self.records.lock().unwrap().len() as u64
    }
}

// ---------------------------------------------------------------------------
// 5. Embedding Forwarder Worker
// ---------------------------------------------------------------------------

async fn run_embedding_forwarder(embedding_addr: String, mut rx: mpsc::UnboundedReceiver<IndexTask>) {
    let mut stream_opt: Option<TcpStream> = None;

    while let Some(task) = rx.recv().await {
        let content = build_embedding_document(&task.path, &task.snippet);
        let payload = serde_json::json!({
            "path": task.path.to_string_lossy().to_string(),
            "timestamp": task.modified_ts,
            "content": content,
        });

        let Ok(bytes) = serde_json::to_vec(&payload) else {
            continue;
        };
        let len_prefix = (bytes.len() as u32).to_le_bytes();

        // Try up to 4 times with reconnect so startup races with embedding engine don't lose tasks
        let mut sent = false;
        for attempt in 0..4 {
            if stream_opt.is_none() {
                match TcpStream::connect(&embedding_addr).await {
                    Ok(s) => {
                        debug!("Connected to embedding engine at {}", embedding_addr);
                        stream_opt = Some(s);
                    }
                    Err(e) => {
                        debug!(
                            "Embedding engine connect attempt {} failed ({}); waiting...",
                            attempt + 1,
                            e
                        );
                        sleep(Duration::from_millis(750 * (attempt + 1))).await;
                        continue;
                    }
                }
            }

            if let Some(ref mut stream) = stream_opt {
                if stream.write_all(&len_prefix).await.is_ok()
                    && stream.write_all(&bytes).await.is_ok()
                {
                    sent = true;
                    break;
                } else {
                    warn!("Lost connection to embedding engine; reconnecting...");
                    stream_opt = None;
                }
            }
        }

        if !sent {
            warn!(
                "Could not forward file to embedding engine after retries: {}",
                task.path.display()
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Bulk Indexer & Coordinator
// ---------------------------------------------------------------------------

pub struct IndexerCoordinator {
    watch_paths: Mutex<Vec<PathBuf>>,
    graph: Arc<dyn GraphBackend>,
    index_tx: mpsc::UnboundedSender<IndexTask>,
    gov: Arc<AtomicBool>,
    progress_tx: broadcast::Sender<ProgressEvent>,
    latest_progress: Arc<Mutex<Option<ProgressEvent>>>,
    bulk_active: Arc<AtomicBool>,
    pass_cancel: Mutex<Option<CancellationToken>>,
}

impl IndexerCoordinator {
    pub fn new(
        watch_paths: Vec<PathBuf>,
        graph: Arc<dyn GraphBackend>,
        index_tx: mpsc::UnboundedSender<IndexTask>,
        gov: Arc<AtomicBool>,
        progress_tx: broadcast::Sender<ProgressEvent>,
        latest_progress: Arc<Mutex<Option<ProgressEvent>>>,
        bulk_active: Arc<AtomicBool>,
    ) -> Self {
        Self {
            watch_paths: Mutex::new(watch_paths),
            graph,
            index_tx,
            gov,
            progress_tx,
            latest_progress,
            bulk_active,
            pass_cancel: Mutex::new(None),
        }
    }

    pub async fn trigger_pass(self: &Arc<Self>, new_paths: Option<Vec<PathBuf>>) {
        // Update paths if supplied
        let paths = {
            let mut guard = self.watch_paths.lock().await;
            if let Some(updated) = new_paths {
                *guard = updated;
            }
            guard.clone()
        };

        // Cancel any in-flight pass
        {
            let mut cancel_guard = self.pass_cancel.lock().await;
            if let Some(old_token) = cancel_guard.take() {
                old_token.cancel();
            }
        }

        let token = CancellationToken::new();
        {
            let mut cancel_guard = self.pass_cancel.lock().await;
            *cancel_guard = Some(token.clone());
        }

        let coord = Arc::clone(self);
        tokio::spawn(async move {
            coord.run_pass(paths, token).await;
        });
    }

    async fn emit_progress(&self, ev: ProgressEvent) {
        {
            let mut guard = self.latest_progress.lock().await;
            *guard = Some(ev.clone());
        }
        let _ = self.progress_tx.send(ev);
    }

    async fn run_pass(&self, watch_paths: Vec<PathBuf>, cancel: CancellationToken) {
        self.bulk_active.store(true, Ordering::Relaxed);
        let pruned = self.graph.prune_outside_roots(&watch_paths);
        if pruned > 0 {
            info!(pruned, "Pruned files outside current watch_paths");
        }

        info!(?watch_paths, "Starting BulkIndexer discovery pass...");

        // Discover candidate files in blocking thread so async runtime stays responsive
        let roots_for_scan = watch_paths.clone();
        let cancel_scan = cancel.clone();
        let discovered: Vec<(PathBuf, u64)> = tokio::task::spawn_blocking(move || {
            let mut files = Vec::new();
            let mut seen = HashSet::new();
            for root in &roots_for_scan {
                if !root.exists() {
                    continue;
                }
                let walker = WalkDir::new(root)
                    .follow_links(false)
                    .into_iter()
                    .filter_entry(|e| !is_ignored_entry(e));

                for entry in walker.filter_map(|e| e.ok()) {
                    if cancel_scan.is_cancelled() {
                        return files;
                    }
                    if entry.file_type().is_file() {
                        let path = entry.into_path();
                        if seen.insert(path.clone()) {
                            let mtime = fs::metadata(&path)
                                .and_then(|m| m.modified())
                                .ok()
                                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                                .map(|d| d.as_secs())
                                .unwrap_or_else(|| {
                                    SystemTime::now()
                                        .duration_since(UNIX_EPOCH)
                                        .unwrap_or_default()
                                        .as_secs()
                                });
                            files.push((path, mtime));
                        }
                    }
                }
            }
            files
        })
        .await
        .unwrap_or_default();

        if cancel.is_cancelled() {
            return;
        }

        let total = discovered.len() as u64;
        let mut processed: u64 = 0;
        let mut skipped: u64 = 0;
        let mut newly_indexed: u64 = 0;
        let start_time = Instant::now();

        self.emit_progress(ProgressEvent {
            event_type: "progress",
            indexed: 0,
            total,
            skipped: 0,
            state: IndexingState::Running,
            done: false,
            current_path: String::new(),
            fraction: if total == 0 { 1.0 } else { 0.0 },
            eta_seconds: None,
            throughput_fps: 0.0,
        })
        .await;

        let mut last_emit = Instant::now();

        for (path, mtime) in discovered {
            if cancel.is_cancelled() {
                self.bulk_active.store(false, Ordering::Relaxed);
                return;
            }

            // Respect CPU governor briefly if threshold exceeded
            while self.gov.load(Ordering::Relaxed) {
                if cancel.is_cancelled() {
                    self.bulk_active.store(false, Ordering::Relaxed);
                    return;
                }
                sleep(Duration::from_millis(250)).await;
            }

            if self.graph.needs_reindex(&path, mtime) {
                let p_clone = path.clone();
                let snippet = tokio::task::spawn_blocking(move || extract_file_snippet_sync(&p_clone))
                    .await
                    .unwrap_or_default();

                self.graph.upsert_file(&path, mtime, &snippet);
                let _ = self.index_tx.send(IndexTask {
                    path: path.clone(),
                    modified_ts: mtime,
                    snippet,
                });
                newly_indexed += 1;
            } else {
                skipped += 1;
            }

            processed += 1;

            if last_emit.elapsed() >= Duration::from_millis(200) || processed == total {
                let elapsed = start_time.elapsed().as_secs_f32().max(0.001);
                let fps = processed as f32 / elapsed;
                let remaining = total.saturating_sub(processed);
                let eta = if fps > 0.1 {
                    Some((remaining as f32 / fps) as u64)
                } else {
                    None
                };
                self.emit_progress(ProgressEvent {
                    event_type: "progress",
                    indexed: processed,
                    total,
                    skipped,
                    state: IndexingState::Running,
                    done: false,
                    current_path: path.to_string_lossy().to_string(),
                    fraction: if total > 0 {
                        processed as f32 / total as f32
                    } else {
                        1.0
                    },
                    eta_seconds: eta,
                    throughput_fps: fps,
                })
                .await;
                last_emit = Instant::now();
            }
        }

        self.bulk_active.store(false, Ordering::Relaxed);
        let elapsed = start_time.elapsed().as_secs_f32().max(0.001);
        info!(
            total,
            newly_indexed,
            skipped,
            graph_total = self.graph.file_count(),
            elapsed_s = elapsed,
            "BulkIndexer complete"
        );

        self.emit_progress(ProgressEvent {
            event_type: "progress",
            indexed: total,
            total,
            skipped,
            state: IndexingState::Complete,
            done: true,
            current_path: String::new(),
            fraction: 1.0,
            eta_seconds: Some(0),
            throughput_fps: total as f32 / elapsed,
        })
        .await;
    }
}

// ---------------------------------------------------------------------------
// 7. IPC Server
// ---------------------------------------------------------------------------

pub struct Server {
    ipc_address: String,
    graph: Arc<dyn GraphBackend>,
    coordinator: Arc<IndexerCoordinator>,
    progress_tx: broadcast::Sender<ProgressEvent>,
    latest_progress: Arc<Mutex<Option<ProgressEvent>>>,
    bulk_active: Arc<AtomicBool>,
    sys: Arc<Mutex<sysinfo::System>>,
}

impl Server {
    pub fn new(
        ipc_address: String,
        graph: Arc<dyn GraphBackend>,
        coordinator: Arc<IndexerCoordinator>,
        progress_tx: broadcast::Sender<ProgressEvent>,
        latest_progress: Arc<Mutex<Option<ProgressEvent>>>,
        bulk_active: Arc<AtomicBool>,
    ) -> Self {
        use sysinfo::{CpuRefreshKind, MemoryRefreshKind, RefreshKind, System};
        let mut sys = System::new_with_specifics(
            RefreshKind::new()
                .with_cpu(CpuRefreshKind::everything())
                .with_memory(MemoryRefreshKind::everything()),
        );
        sys.refresh_cpu_usage();
        sys.refresh_memory();

        Self {
            ipc_address,
            graph,
            coordinator,
            progress_tx,
            latest_progress,
            bulk_active,
            sys: Arc::new(Mutex::new(sys)),
        }
    }

    pub async fn run(&self, cancel: CancellationToken) -> Result<()> {
        let listener = TcpListener::bind(&self.ipc_address).await?;
        info!("IPC listening at {}", self.ipc_address);

        loop {
            tokio::select! {
                _ = cancel.cancelled() => break,
                accept_res = listener.accept() => {
                    if let Ok((stream, _)) = accept_res {
                        let graph = self.graph.clone();
                        let coordinator = self.coordinator.clone();
                        let progress_tx = self.progress_tx.clone();
                        let latest_progress = self.latest_progress.clone();
                        let bulk_active = self.bulk_active.clone();
                        let sys = self.sys.clone();

                        tokio::spawn(async move {
                            handle_client(
                                stream,
                                graph,
                                coordinator,
                                progress_tx,
                                latest_progress,
                                bulk_active,
                                sys,
                            ).await;
                        });
                    }
                }
            }
        }
        Ok(())
    }
}

async fn write_json_frame(stream: &mut TcpStream, val: &serde_json::Value) -> Result<()> {
    let bytes = serde_json::to_vec(val)?;
    let len = (bytes.len() as u32).to_le_bytes();
    stream.write_all(&len).await?;
    stream.write_all(&bytes).await?;
    stream.flush().await?;
    Ok(())
}

async fn handle_client(
    mut stream: TcpStream,
    graph: Arc<dyn GraphBackend>,
    coordinator: Arc<IndexerCoordinator>,
    progress_tx: broadcast::Sender<ProgressEvent>,
    latest_progress: Arc<Mutex<Option<ProgressEvent>>>,
    bulk_active: Arc<AtomicBool>,
    sys: Arc<Mutex<sysinfo::System>>,
) {
    // Support persistent multi-request connections (used by Python DaemonClient!)
    loop {
        let mut len_buf = [0u8; 4];
        if stream.read_exact(&mut len_buf).await.is_err() {
            return;
        }
        let len = u32::from_le_bytes(len_buf) as usize;
        if len == 0 || len > 1024 * 1024 {
            return;
        }
        let mut payload = vec![0u8; len];
        if stream.read_exact(&mut payload).await.is_err() {
            return;
        }

        let Ok(cmd) = serde_json::from_slice::<serde_json::Value>(&payload) else {
            let _ = write_json_frame(
                &mut stream,
                &serde_json::json!({ "ok": false, "error": "invalid json" }),
            )
            .await;
            continue;
        };

        let cmd_type = cmd
            .get("type")
            .or_else(|| cmd.get("op"))
            .and_then(|v| v.as_str())
            .unwrap_or("");

        // Streaming subscription mode
        if cmd_type == "progress_subscribe" || cmd_type == "progress" {
            let mut rx = progress_tx.subscribe();
            if let Some(current) = latest_progress.lock().await.clone() {
                if let Ok(val) = serde_json::to_value(&current) {
                    if write_json_frame(&mut stream, &val).await.is_err() {
                        return;
                    }
                }
            }
            loop {
                match rx.recv().await {
                    Ok(ev) => {
                        if let Ok(val) = serde_json::to_value(&ev) {
                            if write_json_frame(&mut stream, &val).await.is_err() {
                                return;
                            }
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(broadcast::error::RecvError::Closed) => return,
                }
            }
        }

        let response = match cmd_type {
            "status" => {
                let (cpu, mem_mb) = {
                    let mut s = sys.lock().await;
                    s.refresh_cpu_usage();
                    s.refresh_memory();
                    let cpu = s.global_cpu_info().cpu_usage();
                    let mem = s.used_memory() / 1024 / 1024;
                    (cpu, mem)
                };
                let indexed = graph.file_count();
                let is_bulk = bulk_active.load(Ordering::Relaxed);
                serde_json::json!({
                    "ok": true,
                    "running": true,
                    "cpuPercent": cpu.round() as u32,
                    "memMb": mem_mb,
                    "indexedFiles": indexed,
                    "bulkIndexing": is_bulk
                })
            }

            "graph_query" => {
                let start_ts = cmd.get("start_ts").and_then(|v| v.as_u64());
                let end_ts = cmd.get("end_ts").and_then(|v| v.as_u64());
                let ft = cmd.get("file_type_filter").and_then(|v| v.as_str());
                let limit = cmd
                    .get("limit")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(500) as usize;
                let paths: Vec<String> = graph
                    .query_time_range(start_ts, end_ts, ft, limit)
                    .into_iter()
                    .map(|p| p.to_string_lossy().to_string())
                    .collect();
                serde_json::json!({
                    "ok": true,
                    "paths": paths
                })
            }

            "bm25_query" => {
                let query_text = cmd.get("query").and_then(|v| v.as_str()).unwrap_or("");
                let limit = cmd
                    .get("limit")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(20) as usize;
                let hits = graph.bm25_search(query_text, limit);
                let results: Vec<serde_json::Value> = hits
                    .into_iter()
                    .map(|(path, score)| serde_json::json!({ "path": path, "score": score }))
                    .collect();
                serde_json::json!({
                    "ok": true,
                    "results": results
                })
            }

            "set_watch_paths" | "reload_watch_paths" => {
                let new_paths: Option<Vec<PathBuf>> = cmd
                    .get("paths")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_str())
                            .map(|s| PathBuf::from(s.trim()))
                            .filter(|p| !p.as_os_str().is_empty())
                            .collect()
                    });
                if let Some(ref paths_to_save) = new_paths {
                    info!(?paths_to_save, "IPC set_watch_paths received — saving & re-indexing");
                    save_user_watch_paths(paths_to_save);
                }
                coordinator.trigger_pass(new_paths).await;
                serde_json::json!({
                    "ok": true,
                    "reindexing": true,
                    "indexedFiles": graph.file_count()
                })
            }

            "get_watch_paths" => {
                let current: Vec<String> = coordinator
                    .watch_paths
                    .lock()
                    .await
                    .iter()
                    .map(|p| p.to_string_lossy().to_string())
                    .collect();
                serde_json::json!({
                    "ok": true,
                    "paths": current
                })
            }

            _ => serde_json::json!({ "ok": true, "status": "sentinel-daemon monolith" }),
        };

        if write_json_frame(&mut stream, &response).await.is_err() {
            return;
        }
    }
}

// ---------------------------------------------------------------------------
// 8. Main Application Entry Point
// ---------------------------------------------------------------------------

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt::init();
    info!("SentinelAI Daemon monolith started");
    let config = Config::load();

    let graph: Arc<dyn GraphBackend> = Arc::new(MockGraphStore::open(&config.graph_log_path)?);
    info!("Initial graph file count: {}", graph.file_count());

    let (index_tx, index_rx) = mpsc::unbounded_channel::<IndexTask>();
    let (progress_tx, _) = broadcast::channel::<ProgressEvent>(128);
    let latest_progress = Arc::new(Mutex::new(None));
    let bulk_active = Arc::new(AtomicBool::new(false));

    // Spawn embedding forwarder worker so every indexed file is embedded in vector store
    let embed_addr = config.embedding_ipc_address.clone();
    tokio::spawn(async move {
        run_embedding_forwarder(embed_addr, index_rx).await;
    });

    let gov_global = Arc::new(Governor::new(config.cpu_threshold_pct));
    gov_global.start();
    let cancel_global = CancellationToken::new();

    let coordinator = Arc::new(IndexerCoordinator::new(
        config.watch_paths.clone(),
        graph.clone(),
        index_tx,
        gov_global.pause_flag(),
        progress_tx.clone(),
        latest_progress.clone(),
        bulk_active.clone(),
    ));

    // Start initial bulk index pass
    coordinator.trigger_pass(None).await;

    let server = Server::new(
        config.daemon_ipc_address,
        graph,
        coordinator,
        progress_tx,
        latest_progress,
        bulk_active,
    );
    server.run(cancel_global).await
}
