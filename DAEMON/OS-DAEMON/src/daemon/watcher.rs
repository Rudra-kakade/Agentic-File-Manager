// src/daemon/watcher.rs
//
// Cross-platform filesystem watcher using the `notify` crate.
//
// Replaces the Linux-only fanotify implementation.  On Windows this uses
// ReadDirectoryChangesW; on Linux it uses inotify; on macOS, kqueue.
//
// For each file create/modify event it:
//   1. Writes an edge to the Kùzu Knowledge Graph  (CREATED_BY / MODIFIED_BY)
//   2. Sends an IndexTask to the embedding queue
//
// Design notes:
//   • We use notify's `RecommendedWatcher` which picks the best backend per OS.
//   • Events are batched (200 events or 500 ms) to reduce lock contention,
//     identical to the old fanotify implementation.
//   • Debouncing is handled by `notify-debouncer-mini` style logic: we use
//     notify's built-in event coalescing.

use std::{
    path::PathBuf,
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use anyhow::Result;
use notify::{Config, Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use tokio::sync::{mpsc, Mutex};
use tracing::{debug, error, info, warn};

use crate::{
    daemon::IndexTask,
    graph::{EventKind as GEventKind, FileEvent, GraphStore},
};

/// Spawn the filesystem watcher.  Runs forever; returns only on fatal error.
pub async fn run(
    watch_paths: Vec<PathBuf>,
    graph: Arc<Mutex<GraphStore>>,
    index_tx: mpsc::Sender<IndexTask>,
) -> Result<()> {
    // Channel between the notify callback (sync) and our async event processor
    let (ev_tx, mut ev_rx) = mpsc::channel::<FileEvent>(4096);

    // ── Start the native watcher ────────────────────────────────────────────
    let (notify_tx, mut notify_rx) = std::sync::mpsc::channel();

    let mut watcher = RecommendedWatcher::new(
        notify_tx,
        Config::default()
            .with_poll_interval(Duration::from_secs(2)),
    )?;

    for path in &watch_paths {
        if path.exists() {
            match watcher.watch(path, RecursiveMode::Recursive) {
                Ok(()) => info!(path = ?path, "watcher: monitoring path"),
                Err(e) => warn!(path = ?path, "watcher: failed to watch path: {e}"),
            }
        } else {
            warn!(path = ?path, "watcher: path does not exist, skipping");
        }
    }

    // ── Blocking thread: read from notify channel, forward as FileEvents ────
    std::thread::spawn(move || {
        loop {
            match notify_rx.recv() {
                Ok(Ok(event)) => {
                    if let Some(file_event) = convert_event(event) {
                        if ev_tx.blocking_send(file_event).is_err() {
                            break; // receiver dropped
                        }
                    }
                }
                Ok(Err(e)) => {
                    warn!("watcher error: {e}");
                }
                Err(_) => {
                    error!("watcher channel closed");
                    break;
                }
            }
        }
    });

    // ── Async side: consume events, write graph, enqueue embedding ──────────
    let mut batch: Vec<FileEvent> = Vec::with_capacity(200);
    let flush_interval = Duration::from_millis(500);
    let mut interval = tokio::time::interval(flush_interval);

    loop {
        tokio::select! {
            res = ev_rx.recv() => {
                match res {
                    Some(ev) => {
                        batch.push(ev);
                        if batch.len() >= 200 {
                            flush(&mut batch, &graph, &index_tx).await;
                        }
                    }
                    None => {
                        tracing::warn!("watcher event stream closed. Parking task.");
                        if !batch.is_empty() {
                            flush(&mut batch, &graph, &index_tx).await;
                        }
                        std::future::pending::<()>().await;
                    }
                }
            }
            _ = interval.tick() => {
                if !batch.is_empty() {
                    flush(&mut batch, &graph, &index_tx).await;
                }
            }
        }
    }
}

/// Flush a batch of events to the graph and the embedding queue.
async fn flush(
    batch: &mut Vec<FileEvent>,
    graph: &Arc<Mutex<GraphStore>>,
    index_tx: &mpsc::Sender<IndexTask>,
) {
    {
        let mut g = graph.lock().await;
        for ev in batch.iter() {
            if let Err(e) = g.record_event(ev) {
                warn!(path = ?ev.path, "Graph write error: {e:#}");
            }
        }
    }

    for ev in batch.drain(..) {
        let task = IndexTask {
            path:      ev.path.clone(),
            timestamp: ev.timestamp,
        };
        if index_tx.try_send(task).is_err() {
            warn!(path = ?ev.path, "Index queue full — dropping embedding task");
        }
    }
}

/// Convert a `notify::Event` into our internal `FileEvent`, if applicable.
fn convert_event(event: Event) -> Option<FileEvent> {
    let kind = match event.kind {
        EventKind::Create(_) => GEventKind::Created,
        EventKind::Modify(_) => GEventKind::Modified,
        // We only care about creates and modifies
        _ => return None,
    };

    // notify can report multiple paths per event; take the first file
    let path = event.paths.into_iter().next()?;

    // Skip directories — we only index files
    if path.is_dir() {
        return None;
    }

    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();

    Some(FileEvent {
        path,
        kind,
        pid: std::process::id(),
        timestamp: now,
    })
}
