// src/main.rs
// SentinelAI — OS Event Daemon
// Entry point: validates privileges, loads config, starts subsystems.
// Cross-platform: works on Windows and Linux.

mod daemon;
mod graph;
mod governor;
mod ipc;
mod extractor;

use anyhow::{Context, Result};
use tracing::{error, info};
use tracing_subscriber::{EnvFilter, fmt};

#[tokio::main]
async fn main() -> Result<()> {
    // ── Logging ─────────────────────────────────────────────────────────────
    fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .json()
        .init();

    info!(version = env!("CARGO_PKG_VERSION"), "SentinelAI daemon starting");

    // ── Privilege check ──────────────────────────────────────────────────────
    privilege::assert_capable().context("Privilege check failed")?;

    // ── Config ───────────────────────────────────────────────────────────────
    let cfg = config::DaemonConfig::load().context("Failed to load config")?;
    info!(config = ?cfg, "Configuration loaded");

    // ── Graph DB ─────────────────────────────────────────────────────────────
    let graph = graph::GraphStore::open(&cfg.graph_db_path)
        .context("Failed to open graph database")?;
    let graph = std::sync::Arc::new(tokio::sync::Mutex::new(graph));

    // ── Tantivy lexical index ────────────────────────────────────────────────
    let lexical = tantivy_index::LexicalIndex::open_or_create(&cfg.tantivy_index_path)
        .context("Failed to open tantivy index")?;
    let lexical = std::sync::Arc::new(tokio::sync::Mutex::new(lexical));

    // ── Resource Governor ────────────────────────────────────────────────────
    let governor = governor::ResourceGovernor::new(cfg.cpu_threshold_pct);

    // ── IPC server (TCP localhost) ───────────────────────────────────────────
    let ipc_server = ipc::IpcServer::bind(&cfg.ipc_address).await
        .context("Failed to bind IPC server")?;

    // ── Indexing queue ───────────────────────────────────────────────────────
    // Bounded channel between watcher handler → embedding worker
    let (index_tx, index_rx) =
        tokio::sync::mpsc::channel::<daemon::IndexTask>(cfg.index_queue_depth);

    // ── Spawn subsystems ──────────────────────────────────────────────────────
    let graph_c  = graph.clone();
    let lexical_c = lexical.clone();

    // ── Run bulk index ────────────────────────────────────────────────────────
    // Run this in a background task so it doesn't block IPC or the watcher
    let bulk_watch = cfg.watch_paths.clone();
    let bulk_tx = index_tx.clone();
    tokio::spawn(async move {
        run_bulk_index(bulk_watch, bulk_tx).await;
    });


    // 1. Cross-platform filesystem watcher — writes to graph + queues for embedding
    let watcher_handle = tokio::spawn(daemon::watcher::run(
        cfg.watch_paths.clone(),
        graph_c,
        index_tx,
    ));

    // 2. Embedding dispatch worker — reads from queue, respects governor
    let embed_handle = tokio::spawn(daemon::embedder::run(
        index_rx,
        governor,
        lexical_c,
        cfg.embedding_address.clone().into(),
    ));

    // 3. IPC command handler — serves query engine requests
    let graph_c2 = graph.clone();
    let ipc_handle = tokio::spawn(ipc::serve(ipc_server, graph_c2));

    // ── Signal handling (cross-platform) ─────────────────────────────────────
    tokio::select! {
        res = watcher_handle  => { error!("Watcher task exited: {:?}", res); }
        res = embed_handle    => { error!("Embedder task exited: {:?}", res); }
        res = ipc_handle      => { error!("IPC task exited: {:?}", res); }
        _ = shutdown_signal() => {
            info!("Shutdown signal received — exiting cleanly");
        }
    }

    Ok(())
}

/// Cross-platform shutdown signal handler.
/// On all platforms: Ctrl+C.
async fn shutdown_signal() {
    tokio::signal::ctrl_c()
        .await
        .expect("Failed to install Ctrl+C handler");
}

// ── Inline modules for config, privilege, tantivy wrapper ────────────────────

mod config {
    use anyhow::Result;
    use serde::Deserialize;
    use std::path::PathBuf;

    /// Returns the platform-appropriate data directory for SentinelAI.
    fn default_data_dir() -> PathBuf {
        if cfg!(windows) {
            // C:\ProgramData\SentinelAI
            PathBuf::from(std::env::var("PROGRAMDATA")
                .unwrap_or_else(|_| r"C:\ProgramData".to_string()))
                .join("SentinelAI")
        } else {
            PathBuf::from("/var/sentinel")
        }
    }

    /// Returns the platform-appropriate default watch paths.
    fn default_watch_paths() -> Vec<PathBuf> {
        if cfg!(windows) {
            // Watch the current user's home directory
            vec![dirs::home_dir().unwrap_or_else(|| PathBuf::from(r"C:\Users"))]
        } else {
            vec![PathBuf::from("/home")]
        }
    }

    #[derive(Debug, Deserialize, Clone)]
    pub struct DaemonConfig {
        /// Paths to monitor
        pub watch_paths: Vec<PathBuf>,
        /// Path to the Kùzu graph database directory
        pub graph_db_path: PathBuf,
        /// Path to the Tantivy index directory
        pub tantivy_index_path: PathBuf,
        /// TCP address for daemon IPC (e.g. "127.0.0.1:19410")
        pub ipc_address: String,
        /// TCP address for embedding service (e.g. "127.0.0.1:19411")
        pub embedding_address: String,
        /// CPU usage ceiling (0–100) before governor pauses embedding
        pub cpu_threshold_pct: f32,
        /// Depth of the in-memory indexing queue
        pub index_queue_depth: usize,
    }

    impl DaemonConfig {
        pub fn load() -> Result<Self> {
            let data_dir = default_data_dir();

            // Platform-appropriate config file location
            let config_file = if cfg!(windows) {
                data_dir.join("config").join("daemon")
            } else {
                PathBuf::from("/etc/sentinel/daemon")
            };

            let cfg = ::config::Config::builder()
                .add_source(::config::File::with_name(&config_file.to_string_lossy()).required(false))
                .add_source(::config::File::with_name("sentinel-daemon").required(false))
                .add_source(::config::Environment::with_prefix("SENTINEL"))
                .set_default("cpu_threshold_pct", 15.0)?
                .set_default("index_queue_depth", 1024)?
                .set_default("ipc_address", "127.0.0.1:19410")?
                .set_default("embedding_address", "127.0.0.1:19411")?
                .set_default("graph_db_path", data_dir.join("graph").to_string_lossy().as_ref())?
                .set_default("tantivy_index_path", data_dir.join("tantivy").to_string_lossy().as_ref())?
                .set_default("watch_paths", default_watch_paths()
                    .iter()
                    .map(|p| p.to_string_lossy().to_string())
                    .collect::<Vec<_>>())?
                .build()?;
            Ok(cfg.try_deserialize()?)
        }
    }
}

mod privilege {
    use anyhow::Result;

    pub fn assert_capable() -> Result<()> {
        #[cfg(windows)]
        {
            // On Windows, check if we're running as Administrator.
            // A simple heuristic: try to read a protected registry key or
            // check via the process token. For now, we just warn.
            use std::process::Command;
            let output = Command::new("net")
                .args(["session"])
                .output();
            match output {
                Ok(o) if o.status.success() => Ok(()),
                _ => {
                    tracing::warn!(
                        "sentinel-daemon may require Administrator privileges \
                         for full filesystem monitoring. Consider running as Admin."
                    );
                    // Don't fail — the daemon can still work with limited scope
                    Ok(())
                }
            }
        }

        #[cfg(unix)]
        {
            // On Unix, we need root or CAP_SYS_ADMIN for full monitoring.
            let euid = unsafe { libc::geteuid() };
            if euid != 0 {
                tracing::warn!(
                    "sentinel-daemon is not running as root. \
                     Some monitoring capabilities may be limited."
                );
            }
            Ok(())
        }

        #[cfg(not(any(windows, unix)))]
        {
            Ok(())
        }
    }
}

mod tantivy_index {
    use anyhow::Result;
    use std::path::Path;
    use tantivy::{
        doc,
        schema::{Schema, TEXT, STORED, STRING, Value},
        Index, IndexWriter, TantivyDocument,
        query::QueryParser,
        collector::TopDocs,
    };

    pub struct LexicalIndex {
        index:  Index,
        writer: IndexWriter,
        // Schema fields
        pub f_path:    tantivy::schema::Field,
        pub f_name:    tantivy::schema::Field,
        pub f_content: tantivy::schema::Field,
    }

    impl LexicalIndex {
        pub fn open_or_create(path: &Path) -> Result<Self> {
            std::fs::create_dir_all(path)?;

            let mut schema_builder = Schema::builder();
            let f_path    = schema_builder.add_text_field("path",    STRING | STORED);
            let f_name    = schema_builder.add_text_field("name",    TEXT   | STORED);
            let f_content = schema_builder.add_text_field("content", TEXT);
            let schema    = schema_builder.build();

            let index = if path.join("meta.json").exists() {
                Index::open_in_dir(path)?
            } else {
                Index::create_in_dir(path, schema)?
            };

            let writer = index.writer(50_000_000)?; // 50 MB heap
            Ok(Self { index, writer, f_path, f_name, f_content })
        }

        /// Upsert a document. Tantivy doesn't support true upsert — we
        /// delete-by-path then re-add. Safe because we hold the writer lock.
        pub fn upsert(&mut self, path: &str, name: &str, content: &str) -> Result<()> {
            use tantivy::Term;
            let term = Term::from_field_text(self.f_path, path);
            self.writer.delete_term(term);
            self.writer.add_document(doc!(
                self.f_path    => path,
                self.f_name    => name,
                self.f_content => content,
            ))?;
            Ok(())
        }

        pub fn commit(&mut self) -> Result<()> {
            self.writer.commit()?;
            Ok(())
        }

        /// BM25 search — Tier 3 fallback retrieval.
        pub fn search(&self, query_str: &str, limit: usize) -> Result<Vec<String>> {
            let reader  = self.index.reader()?;
            let searcher = reader.searcher();
            let qp = QueryParser::for_index(
                &self.index,
                vec![self.f_name, self.f_content],
            );
            let query   = qp.parse_query(query_str)?;
            let top_docs = searcher.search(&query, &TopDocs::with_limit(limit))?;
            let mut results = Vec::new();
            for (_score, addr) in top_docs {
                let doc: TantivyDocument = searcher.doc(addr)?;
                if let Some(v) = doc.get_first(self.f_path) {
                    if let Some(s) = v.as_str() {
                        results.push(s.to_string());
                    }
                }
            }
            Ok(results)
        }
    }
}

async fn run_bulk_index(watch_paths: Vec<std::path::PathBuf>, tx: tokio::sync::mpsc::Sender<crate::daemon::IndexTask>) {
    use std::time::{SystemTime, UNIX_EPOCH};
    use walkdir::WalkDir;
    tracing::info!("Starting bulk index run on paths: {:?}", watch_paths);
    let mut count = 0;
    tokio::task::spawn_blocking(move || {
        for root in watch_paths {
            for entry in WalkDir::new(root).into_iter().filter_map(|e| e.ok()) {
                if entry.file_type().is_file() {
                    let path = entry.into_path();
                    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
                        let ext = ext.to_lowercase();
                        if ["mp4", "mkv", "mp3", "jpg", "png", "zip", "tar", "gz",
                            "exe", "dll", "so", "o", "a", "pyc", "class", "pdb",
                            "lib", "obj", "msi"].contains(&ext.as_str()) {
                            continue;
                        }
                    }
                    let timestamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs();
                    let task = crate::daemon::IndexTask { path, timestamp };
                    if let Err(e) = tx.blocking_send(task) {
                        tracing::error!("Failed to send bulk index task: {}", e);
                        break;
                    }
                    count += 1;
                }
            }
        }
        tracing::info!("Bulk index complete. Queued {} files.", count);
    }).await.unwrap();
}
