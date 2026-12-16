/**
 * electron-main.js
 * ──────────────────────────────────────────────────────────────────────────
 * Electron main process for SentinelAI.
 *
 * Responsibilities:
 *   - Create the BrowserWindow
 *   - Establish persistent TCP connections to sentinel services
 *   - Bridge renderer ↔ orchestrator IPC via ipcMain
 *   - Register system tray icon + native menu
 *   - Forward OS-level keyboard shortcut (⌘K / Ctrl+K) to focus window
 *
 * Run: electron electron-main.js
 * ──────────────────────────────────────────────────────────────────────────
 */

'use strict';

const { app, BrowserWindow, Tray, Menu, globalShortcut, nativeImage, ipcMain, shell, dialog } = require('electron');
const { exec } = require('child_process');
const path   = require('path');
const net    = require('net');
const os     = require('os');
const fs     = require('fs');

// ── Config (TCP addresses for sentinel services) ───────────────────────
const ORCHESTRATOR_ADDR = { host: '127.0.0.1', port: 19413 };
const VECTORSTORE_ADDR  = { host: '127.0.0.1', port: 19412 };
const EMBEDDING_ADDR    = { host: '127.0.0.1', port: 19411 };
const DAEMON_ADDR       = { host: '127.0.0.1', port: 19410 };
const PRELOAD_PATH      = path.join(__dirname, 'electron-preload.js');
const INDEX_HTML        = path.join(__dirname, 'index.html');
const TRAY_ICON         = path.join(__dirname, 'assets', 'tray-icon.png');
const FRAME_HEADER      = 4; // bytes — LE uint32 length prefix

// ── Service Health State ──────────────────────────────────────────────────
let daemonOnline = false;
let orchestratorOnline = false;
let subscribeBackoff = 3000;        // ms – exponential backoff for subscribe
const MAX_BACKOFF     = 60_000;     // 1 min ceiling

/** Probe whether a TCP port is reachable (connect + immediate close). */
function probePort(addr) {
  return new Promise((resolve) => {
    const sock = net.createConnection(addr);
    sock.setTimeout(1500);
    sock.on('connect', () => { sock.destroy(); resolve(true); });
    sock.on('error',   () => resolve(false));
    sock.on('timeout', () => { sock.destroy(); resolve(false); });
  });
}

// ── Window Reference ──────────────────────────────────────────────────────
let mainWindow = null;
let tray       = null;

// ── App Lifecycle ─────────────────────────────────────────────────────────
app.whenReady().then(() => {
  createWindow();
  createTray();
  registerShortcuts();
});

app.on('window-all-closed', () => {
  // Keep process alive (tray app) — don't quit on window close
});

app.on('activate', () => {
  // macOS dock click — show window if hidden
  if (mainWindow) mainWindow.show();
});

app.on('will-quit', () => {
  globalShortcut.unregisterAll();
});

// ── Window Creation ───────────────────────────────────────────────────────
function createWindow() {
  mainWindow = new BrowserWindow({
    width:           1200,
    height:          720,
    minWidth:        700,
    minHeight:       440,
    backgroundColor: '#0B0C0E',
    titleBarStyle:   'hiddenInset',    // macOS native traffic lights
    frame:           process.platform !== 'darwin', // Windows/Linux: system frame
    show:            false,
    webPreferences: {
      preload:             PRELOAD_PATH,
      contextIsolation:    true,
      nodeIntegration:     false,
      sandbox:             true,
    },
  });

  mainWindow.loadFile(INDEX_HTML);

  mainWindow.once('ready-to-show', () => {
    mainWindow.show();
  });

  mainWindow.on('close', (e) => {
    // Hide instead of quit so indexing continues in background
    e.preventDefault();
    mainWindow.hide();
  });
}

// ── System Tray ───────────────────────────────────────────────────────────
function createTray() {
  const icon = fs.existsSync(TRAY_ICON)
    ? nativeImage.createFromPath(TRAY_ICON).resize({ width: 16, height: 16 })
    : nativeImage.createEmpty();

  tray = new Tray(icon);
  tray.setToolTip('SentinelAI');

  const menu = Menu.buildFromTemplate([
    { label: 'Open SentinelAI', click: showWindow },
    { type: 'separator' },
    {
      label: 'Services',
      submenu: [
        { label: 'sentinel-daemon',       enabled: false },
        { label: 'sentinel-embedding',    enabled: false },
        { label: 'sentinel-vectorstore',  enabled: false },
        { label: 'sentinel-orchestrator', enabled: false },
      ],
    },
    { type: 'separator' },
    { label: 'Quit SentinelAI', role: 'quit' },
  ]);

  tray.setContextMenu(menu);
  tray.on('double-click', showWindow);
}

function showWindow() {
  if (!mainWindow) return;
  mainWindow.show();
  mainWindow.focus();
}

// ── Global Shortcut ───────────────────────────────────────────────────────
function registerShortcuts() {
  // ⌘Space equivalent — summon from anywhere
  globalShortcut.register('CommandOrControl+Shift+Space', showWindow);
}

// ── TCP IPC Bridge ──────────────────────────────────────────────────────
/**
 * Send a length-prefixed JSON frame to a TCP address and await a response.
 * Returns a Buffer with the raw response frame.
 * @param {{ host: string, port: number }} addr
 * @param {Buffer} frameBytes
 * @returns {Promise<Buffer>}
 */
function tcpRPC(addr, frameBytes) {
  return new Promise((resolve, reject) => {
    const client = net.createConnection(addr);
    const chunks = [];

    client.setTimeout(30_000);

    client.on('connect', () => {
      client.write(frameBytes);
    });

    client.on('data', (chunk) => {
      chunks.push(chunk);
      // Check if we have a complete frame
      const buf = Buffer.concat(chunks);
      if (buf.length >= FRAME_HEADER) {
        const len = buf.readUInt32LE(0);
        if (buf.length >= FRAME_HEADER + len) {
          client.destroy();
          resolve(buf);
        }
      }
    });

    client.on('timeout', () => {
      client.destroy(new Error('Socket timeout'));
    });

    client.on('error', reject);
  });
}

/**
 * Subscribe to a streaming TCP connection (for ProgressEvents).
 * Calls onFrame for each complete frame received.
 * Returns a function that closes the socket.
 * @param {{ host: string, port: number }} addr
 * @param {(frame: object) => void} onFrame
 * @returns {() => void}
 */
function tcpSubscribe(addr, onFrame) {
  let stopped = false;
  let activeClient = null;
  let retryTimer = null;

  function connect() {
    if (stopped) return;
    const client = net.createConnection(addr);
    activeClient = client;
    let buf = Buffer.alloc(0);
    let scheduledRetry = false;

    const scheduleReconnect = (reason) => {
      if (stopped || scheduledRetry) return;
      scheduledRetry = true;
      daemonOnline = false;
      console.warn(`[sentinel-bridge] subscribe ${reason} — retrying in ${subscribeBackoff / 1000}s`);
      retryTimer = setTimeout(connect, subscribeBackoff);
      subscribeBackoff = Math.min(subscribeBackoff * 2, MAX_BACKOFF);
    };

    const payload = JSON.stringify({ type: 'progress_subscribe' });
    const header  = Buffer.alloc(4);
    header.writeUInt32LE(Buffer.byteLength(payload, 'utf8'), 0);

    client.on('connect', () => {
      daemonOnline = true;
      subscribeBackoff = 2000;
      client.write(Buffer.concat([header, Buffer.from(payload, 'utf8')]));
    });

    client.on('data', (chunk) => {
      buf = Buffer.concat([buf, chunk]);
      while (buf.length >= FRAME_HEADER) {
        const len = buf.readUInt32LE(0);
        if (buf.length < FRAME_HEADER + len) break;
        const json = buf.slice(FRAME_HEADER, FRAME_HEADER + len).toString('utf8');
        buf = buf.slice(FRAME_HEADER + len);
        try { onFrame(JSON.parse(json)); } catch { /* ignore parse errors */ }
      }
    });

    client.on('error', (err) => scheduleReconnect(`error: ${err.message}`));
    client.on('close', () => scheduleReconnect('closed'));
  }

  connect();

  return () => {
    stopped = true;
    if (retryTimer) clearTimeout(retryTimer);
    if (activeClient) activeClient.destroy();
  };
}

// ── IPC Main Handlers ─────────────────────────────────────────────────────
// These are invoked by the preload's contextBridge.

ipcMain.handle('sentinel:rpc', async (_event, addrJson, frameBytes) => {
  // addrJson is either a string like "127.0.0.1:19413" or an {host, port} object
  let addr;
  if (typeof addrJson === 'string') {
    const [host, portStr] = addrJson.split(':');
    addr = { host, port: parseInt(portStr, 10) };
  } else {
    addr = addrJson;
  }
  const buf = await tcpRPC(addr, Buffer.from(frameBytes));
  // Return as Uint8Array so it can cross the context bridge
  return new Uint8Array(buf);
});

ipcMain.handle('sentinel:status', async () => {
  try {
    const payload = JSON.stringify({ type: 'status' });
    const header  = Buffer.alloc(4);
    header.writeUInt32LE(Buffer.byteLength(payload, 'utf8'), 0);
    const frame = Buffer.concat([header, Buffer.from(payload, 'utf8')]);
    const resp  = await tcpRPC(DAEMON_ADDR, frame);
    const len   = resp.readUInt32LE(0);
    daemonOnline = true;
    return JSON.parse(resp.slice(FRAME_HEADER, FRAME_HEADER + len).toString('utf8'));
  } catch (_err) {
    daemonOnline = false;
    // Return safe offline defaults so the renderer never throws
    return {
      running:      false,
      cpuPercent:   0,
      memMb:        0,
      indexedFiles: 0,
      bulkIndexing: false,
      offline:      true,
    };
  }
});

// Service health check — lightweight port probe, no framing required
ipcMain.handle('sentinel:service_check', async () => {
  const [daemon, embedding, vectorstore, orchestrator] = await Promise.all([
    probePort(DAEMON_ADDR),
    probePort(EMBEDDING_ADDR),
    probePort(VECTORSTORE_ADDR),
    probePort(ORCHESTRATOR_ADDR),
  ]);
  daemonOnline = daemon;
  orchestratorOnline = orchestrator;
  return { daemon, embedding, vectorstore, orchestrator };
});

ipcMain.handle('sentinel:vectorstore_stats', async () => {
  try {
    const payload = JSON.stringify({ op: 'stats' });
    const header  = Buffer.alloc(4);
    header.writeUInt32LE(Buffer.byteLength(payload, 'utf8'), 0);
    const frame = Buffer.concat([header, Buffer.from(payload, 'utf8')]);
    const resp  = await tcpRPC(VECTORSTORE_ADDR, frame);
    const len   = resp.readUInt32LE(0);
    return JSON.parse(resp.slice(FRAME_HEADER, FRAME_HEADER + len).toString('utf8'));
  } catch (_err) {
    return { ok: false, total_vectors: 0, deleted: 0 };
  }
});

// Progress stream: relay from daemon TCP to renderer via WebContents
let progressUnsub = null;
ipcMain.handle('sentinel:subscribe_progress', (_event) => {
  if (progressUnsub) return; // already subscribed, avoid duplicates
  progressUnsub = tcpSubscribe(DAEMON_ADDR, (frame) => {
    if (mainWindow && !mainWindow.isDestroyed()) {
      mainWindow.webContents.send('sentinel:progress', frame);
    }
  });
  // Clean up on window close
  if (mainWindow) {
    mainWindow.once('closed', () => {
      if (progressUnsub) { progressUnsub(); progressUnsub = null; }
    });
  }
});

// ── Native File & Env Handlers ─────────────────────────────────────────────

ipcMain.handle('sentinel:open_path', async (_event, filePath) => {
  try {
    const error = await shell.openPath(filePath);
    if (error) return { ok: false, error };
    return { ok: true };
  } catch (err) {
    return { ok: false, error: err.message };
  }
});

ipcMain.handle('sentinel:trash_path', async (_event, filePath) => {
  try {
    await shell.trashItem(filePath);
    return { ok: true };
  } catch (err) {
    return { ok: false, error: err.message };
  }
});

ipcMain.handle('sentinel:select_folder', async () => {
  if (!mainWindow) return null;
  const result = await dialog.showOpenDialog(mainWindow, {
    properties: ['openDirectory']
  });
  if (result.canceled || result.filePaths.length === 0) return null;
  return result.filePaths[0];
});

const ENV_FILE = 'C:\\ProgramData\\SentinelAI\\config\\sentinel.env';
const USER_CONFIG_DIR = path.join(
  process.env.LOCALAPPDATA || path.join(os.homedir(), 'AppData', 'Local'),
  'SentinelAI',
  'config'
);
const WATCH_PATHS_JSON = path.join(USER_CONFIG_DIR, 'watch_paths.json');

function readWatchPathsFromDisk() {
  // 1. Prefer user-writable %LOCALAPPDATA%\SentinelAI\config\watch_paths.json
  try {
    if (fs.existsSync(WATCH_PATHS_JSON)) {
      const parsed = JSON.parse(fs.readFileSync(WATCH_PATHS_JSON, 'utf8'));
      if (parsed && Array.isArray(parsed.watch_paths)) {
        const cleaned = parsed.watch_paths.map(p => String(p).trim()).filter(Boolean);
        if (cleaned.length > 0) return cleaned;
      }
    }
  } catch (_e) {
    // Fall through to sentinel.env
  }

  // 2. Fallback to initial system config in ProgramData
  try {
    if (fs.existsSync(ENV_FILE)) {
      const content = fs.readFileSync(ENV_FILE, 'utf8');
      for (const rawLine of content.split(/\r?\n/)) {
        const line = rawLine.trim();
        if (line.startsWith('SENTINEL_WATCH_PATHS=')) {
          const pathsStr = line.substring('SENTINEL_WATCH_PATHS='.length).trim();
          return pathsStr.split(';').map(p => p.trim()).filter(Boolean);
        }
      }
    }
  } catch (_e) {
    // Ignore read errors
  }
  return [];
}

ipcMain.handle('sentinel:get_watch_paths', async () => {
  return readWatchPathsFromDisk();
});

ipcMain.handle('sentinel:set_watch_paths', async (_event, paths) => {
  const cleanPaths = (paths || []).map(p => String(p).trim()).filter(Boolean);

  // 1. Always persist to user-writable %LOCALAPPDATA%\SentinelAI\config\watch_paths.json
  //    (C:\ProgramData\SentinelAI\config\sentinel.env is read-only for non-admin users!)
  try {
    fs.mkdirSync(USER_CONFIG_DIR, { recursive: true });
    fs.writeFileSync(
      WATCH_PATHS_JSON,
      JSON.stringify({ watch_paths: cleanPaths }, null, 2),
      'utf8'
    );
  } catch (writeErr) {
    return { ok: false, error: `Cannot save watch paths: ${writeErr.message}` };
  }

  // 2. Best-effort sync to ProgramData sentinel.env if running elevated (ignore EPERM/EACCES)
  try {
    if (fs.existsSync(ENV_FILE)) {
      const existing = fs.readFileSync(ENV_FILE, 'utf8');
      let lines = existing.split(/\r?\n/);
      let found = false;
      lines = lines.map(line => {
        if (line.trim().startsWith('SENTINEL_WATCH_PATHS=')) {
          found = true;
          return `SENTINEL_WATCH_PATHS=${cleanPaths.join(';')}`;
        }
        return line;
      });
      if (!found) {
        lines.push(`SENTINEL_WATCH_PATHS=${cleanPaths.join(';')}`);
      }
      fs.writeFileSync(ENV_FILE, lines.join('\r\n'), 'utf8');
    }
  } catch (_permErr) {
    // Expected when running without Administrator privileges; watch_paths.json is authoritative.
  }

  // 3. Hot-reload watch paths in the running daemon via IPC so indexing starts immediately
  try {
    const payload = JSON.stringify({ type: 'set_watch_paths', paths: cleanPaths });
    const header  = Buffer.alloc(4);
    header.writeUInt32LE(Buffer.byteLength(payload, 'utf8'), 0);
    const frame   = Buffer.concat([header, Buffer.from(payload, 'utf8')]);
    const resp    = await tcpRPC(DAEMON_ADDR, frame);
    const len     = resp.readUInt32LE(0);
    const parsed  = JSON.parse(resp.slice(FRAME_HEADER, FRAME_HEADER + len).toString('utf8'));
    if (parsed && parsed.ok) {
      return { ok: true, hotReloaded: true, indexedFiles: parsed.indexedFiles };
    }
  } catch (_rpcErr) {
    // Fallback: start daemon process if it wasn't running
  }

  return new Promise((resolve) => {
    const daemonExe = path.join(__dirname, '..', '..', 'DAEMON', 'sentinel_daemon', 'target', 'release', 'sentinel_daemon.exe');
    const escapedDaemon = daemonExe.replace(/'/g, "''");
    const joinedPaths = cleanPaths.join(';').replace(/'/g, "''");
    const psCmd = [
      `taskkill /F /IM sentinel_daemon.exe 2>$null`,
      `Start-Sleep -Milliseconds 600`,
      `[System.Environment]::SetEnvironmentVariable('SENTINEL_WATCH_PATHS','${joinedPaths}','Process')`,
      `Start-Process -FilePath '${escapedDaemon}' -WindowStyle Hidden`,
    ].join('; ');
    exec(`powershell -NoProfile -NonInteractive -Command "${psCmd}"`, (err2) => {
      if (err2) resolve({ ok: false, error: err2.message });
      else resolve({ ok: true, restarted: true });
    });
  });
});
