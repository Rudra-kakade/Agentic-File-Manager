/**
 * electron-preload.js
 * ──────────────────────────────────────────────────────────────────────────
 * Runs in the renderer process's isolated world.
 *
 * Exposes window.__sentinelBridge — a minimal, safe surface for the renderer
 * to communicate with the main process (and through it, the TCP services).
 *
 * Only whitelisted channels are exposed. No Node APIs leak into the renderer.
 * ──────────────────────────────────────────────────────────────────────────
 */

'use strict';

const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('__sentinelBridge', {
  /**
   * Send a typed frame to a TCP service and receive a response.
   * @param {string}     address     e.g. '127.0.0.1:19413'
   * @param {Uint8Array} frameBytes  Already-encoded length-prefixed frame
   * @returns {Promise<Uint8Array>}  Raw response frame bytes
   */
  send: (address, frameBytes) =>
    ipcRenderer.invoke('sentinel:rpc', address, frameBytes),

  /**
   * Begin streaming ProgressEvents from the daemon.
   * Calls onFrame for each event; returns an unsubscribe function.
   * @param {string}   address
   * @param {Function} onFrame
   * @returns {() => void}
   */
  subscribe: (socketPath, onFrame) => {
    ipcRenderer.invoke('sentinel:subscribe_progress');
    const handler = (_event, frame) => onFrame(frame);
    ipcRenderer.on('sentinel:progress', handler);
    return () => ipcRenderer.off('sentinel:progress', handler);
  },

  /**
   * Fetch current daemon status (CPU, mem, file count, indexing state).
   * @returns {Promise<import('./sentinel-ipc-client').DaemonStatus>}
   */
  status: () => ipcRenderer.invoke('sentinel:status'),
  
  // Native File Actions
  openPath: (path) => ipcRenderer.invoke('sentinel:open_path', path),
  trashPath: (path) => ipcRenderer.invoke('sentinel:trash_path', path),
  selectFolder: () => ipcRenderer.invoke('sentinel:select_folder'),
  
  // Service Health
  serviceCheck: () => ipcRenderer.invoke('sentinel:service_check'),
  vectorstoreStats: () => ipcRenderer.invoke('sentinel:vectorstore_stats'),
  
  // Env Management
  getWatchPaths: () => ipcRenderer.invoke('sentinel:get_watch_paths'),
  setWatchPaths: (paths) => ipcRenderer.invoke('sentinel:set_watch_paths', paths),
});
