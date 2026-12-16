"""
sentinel-embedding/src/engine.py

SentinelAI Embedding Engine — MiniLM sidecar.

Responsibilities:
  1. Listen on a TCP port for IndexTask messages from the Rust daemon.
  2. Batch incoming tasks and run them through all-MiniLM-L6-v2 (ONNX).
  3. Forward (path, embedding_vector) pairs to the vector store (hnswlib) via
     a TCP connection.
  4. Respect the governor signal: if the daemon signals high CPU, drain the
     current batch then pause until load drops.

Wire protocol (both connections): length-prefixed JSON frames.
  [ 4 bytes LE uint32: payload_len ][ payload_len bytes: UTF-8 JSON ]

Design decisions:
  - ONNX Runtime over PyTorch: ~10× smaller, no CUDA dependency, CPU-optimised.
  - Dynamic batching: accumulate up to BATCH_SIZE tasks or flush after
    BATCH_TIMEOUT_S seconds, whichever comes first. Maximises throughput
    without introducing runaway latency on quiet systems.
  - Asyncio + threading: socket I/O is async; ONNX inference runs in a
    dedicated ThreadPoolExecutor so it never blocks the event loop.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional

import numpy as np

from model import EmbeddingModel
from vector_store_client import VectorStoreClient
from config import EngineConfig

log = logging.getLogger("sentinel.engine")


# ── Data classes ──────────────────────────────────────────────────────────────

class IndexTask:
    __slots__ = ("path", "timestamp", "content")

    def __init__(self, path: str, timestamp: int, content: str) -> None:
        self.path      = path
        self.timestamp = timestamp
        self.content   = content


# ── Engine ────────────────────────────────────────────────────────────────────

class EmbeddingEngine:
    def __init__(self, cfg: EngineConfig) -> None:
        self.cfg   = cfg
        self.model = EmbeddingModel(cfg.model_path)
        self.vs    = VectorStoreClient(cfg.vector_store_address)
        self._executor = ThreadPoolExecutor(
            max_workers=cfg.inference_threads,
            thread_name_prefix="onnx-infer",
        )
        self._queue: asyncio.Queue[IndexTask] = asyncio.Queue(
            maxsize=cfg.queue_depth
        )
        self._shutdown = asyncio.Event()
        self._yielding = False  # set True when governor signals high CPU

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    async def run(self) -> None:
        log.info("Embedding engine starting (model=%s)", self.cfg.model_path)

        # Pre-warm the ONNX session so the first real batch isn't slow
        await asyncio.get_event_loop().run_in_executor(
            self._executor, self.model.warmup
        )
        log.info("Model warmed up — ready")

        await asyncio.gather(
            self._accept_tasks(),
            self._batch_worker(),
            self._governor_monitor(),
        )

    async def shutdown(self) -> None:
        log.info("Shutdown requested")
        self._shutdown.set()

    # ── Task ingestion ────────────────────────────────────────────────────────

    async def _accept_tasks(self) -> None:
        """Accept connections from the Rust daemon and deserialise IndexTasks."""
        host, port = _parse_address(self.cfg.listen_address)

        server = await asyncio.start_server(
            self._handle_connection, host=host, port=port
        )
        log.info("Listening on %s:%d", host, port)

        async with server:
            await self._shutdown.wait()

    async def _handle_connection(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        peer = writer.get_extra_info("peername", "<daemon>")
        log.debug("Connection from %s", peer)
        loop = asyncio.get_running_loop()
        try:
            while True:
                frame = await _read_frame(reader)
                if frame is None:
                    break
                try:
                    data = json.loads(frame)
                except ValueError as e:
                    log.warning("Malformed JSON frame: %s", e)
                    continue

                msg_type = data.get("type") or data.get("op")

                # ── Query-time single-string embedding RPC ────────────────
                if msg_type == "embed":
                    text = str(data.get("text", ""))
                    try:
                        vecs = await loop.run_in_executor(
                            self._executor,
                            self.model.encode,
                            [text if text else " "],
                        )
                        await _write_frame(writer, {
                            "ok": True,
                            "vector": vecs[0].tolist(),
                        })
                    except Exception as e:
                        log.error("Embed RPC failed: %s", e)
                        await _write_frame(writer, {"ok": False, "error": str(e), "vector": []})
                    continue

                if msg_type == "status":
                    await _write_frame(writer, {
                        "ok": True,
                        "queued": self._queue.qsize(),
                        "yielding": self._yielding,
                    })
                    continue

                # ── Daemon indexing task stream ───────────────────────────
                try:
                    task = IndexTask(
                        path      = data["path"],
                        timestamp = int(data.get("timestamp", 0)),
                        content   = data.get("content", ""),
                    )
                except (KeyError, ValueError) as e:
                    log.warning("Malformed task frame: %s", e)
                    continue

                # Use async put so TCP backpressure throttles the sender instead of dropping files
                await self._queue.put(task)
                log.debug("Queued task path=%s", task.path)
                if data.get("ack"):
                    await _write_frame(writer, {"ok": True})
        except (asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError):
            pass
        finally:
            writer.close()

    # ── Batch worker ──────────────────────────────────────────────────────────

    async def _batch_worker(self) -> None:
        """
        Accumulate tasks into batches, run ONNX inference, forward embeddings
        to the vector store.
        """
        loop = asyncio.get_running_loop()
        batch: List[IndexTask] = []

        while not self._shutdown.is_set():
            # ── Governor yield ────────────────────────────────────────────
            if self._yielding:
                log.debug("Governor yield — pausing batch worker")
                await asyncio.sleep(2.0)
                continue

            # ── Wait efficiently for first item when idle (zero CPU spin) ─
            if not batch:
                try:
                    first_task = await asyncio.wait_for(self._queue.get(), timeout=1.0)
                    batch.append(first_task)
                except asyncio.TimeoutError:
                    continue

            deadline = time.monotonic() + self.cfg.batch_timeout_s

            # ── Fill batch up to batch_size or batch_timeout_s ────────────
            while len(batch) < self.cfg.batch_size and not self._shutdown.is_set():
                # Fast-path drain without awaiting
                while len(batch) < self.cfg.batch_size and not self._queue.empty():
                    try:
                        batch.append(self._queue.get_nowait())
                    except asyncio.QueueEmpty:
                        break
                if len(batch) >= self.cfg.batch_size:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    nxt = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                    batch.append(nxt)
                except asyncio.TimeoutError:
                    break

            if batch:
                try:
                    await self._process_batch(batch, loop)
                except Exception as e:
                    log.error("Batch processing error: %s", e)
                batch = []

        # Drain remaining on shutdown
        while not self._queue.empty():
            try:
                batch.append(self._queue.get_nowait())
            except asyncio.QueueEmpty:
                break
        if batch:
            await self._process_batch(batch, loop)

    async def _process_batch(
        self,
        batch: List[IndexTask],
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        texts = [t.content if t.content else t.path for t in batch]
        log.info("Processing batch of %d tasks", len(batch))

        t0 = time.perf_counter()
        embeddings: np.ndarray = await loop.run_in_executor(
            self._executor,
            self.model.encode,
            texts,
        )
        elapsed = time.perf_counter() - t0
        log.info(
            "Inference: %d docs in %.3fs (%.1f docs/s)",
            len(batch), elapsed, len(batch) / max(elapsed, 1e-6),
        )

        # Forward to vector store
        for task, vec in zip(batch, embeddings):
            await self.vs.upsert(task.path, task.timestamp, vec)

        # Persist promptly once queue drains so newly indexed vectors survive restarts
        if self._queue.empty():
            await self.vs.persist()

    # ── Governor monitor ──────────────────────────────────────────────────────

    async def _governor_monitor(self) -> None:
        """
        Read governor signals from the Rust daemon over a dedicated socket.
        Protocol: single-line JSON  {"yield": true|false}
        """
        gov_sock = self.cfg.governor_socket
        if not gov_sock:
            return  # governor integration disabled

        while not self._shutdown.is_set():
            try:
                host, port = _parse_address(str(gov_sock))
                reader, writer = await asyncio.open_connection(host, port)
                async for line in reader:
                    try:
                        msg = json.loads(line.decode())
                        self._yielding = bool(msg.get("yield", False))
                        log.debug("Governor: yielding=%s", self._yielding)
                    except json.JSONDecodeError:
                        pass
                writer.close()
            except (ConnectionRefusedError, FileNotFoundError):
                await asyncio.sleep(5.0)  # daemon not ready yet


# ── Wire protocol helpers ─────────────────────────────────────────────────────

async def _read_frame(reader: asyncio.StreamReader) -> Optional[bytes]:
    """Read one length-prefixed frame.  Returns None on EOF."""
    try:
        header = await reader.readexactly(4)
    except asyncio.IncompleteReadError:
        return None
    length = struct.unpack("<I", header)[0]
    if length == 0 or length > 10 * 1024 * 1024:  # 10 MB max frame
        log.warning("Invalid frame length %d — closing connection", length)
        return None
    return await reader.readexactly(length)


async def _write_frame(writer: asyncio.StreamWriter, obj: dict) -> None:
    """Write one length-prefixed JSON frame."""
    data = json.dumps(obj).encode("utf-8")
    header = struct.pack("<I", len(data))
    writer.write(header + data)
    await writer.drain()


def _parse_address(addr: str) -> tuple:
    """Parse a 'host:port' string into (host, int(port))."""
    host, port_str = addr.rsplit(":", 1)
    return host, int(port_str)


# ── Entry point ───────────────────────────────────────────────────────────────

async def _main() -> None:
    logging.basicConfig(
        level    = os.environ.get("SENTINEL_LOG_LEVEL", "INFO").upper(),
        format   = "%(asctime)s %(name)s %(levelname)s %(message)s",
        stream   = sys.stdout,
    )

    cfg    = EngineConfig.from_env()
    engine = EmbeddingEngine(cfg)

    loop = asyncio.get_running_loop()
    if sys.platform != "win32":
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, lambda: asyncio.create_task(engine.shutdown()))
    # On Windows, Ctrl+C is handled automatically by asyncio.run()

    await engine.run()


def main() -> None:
    asyncio.run(_main())


if __name__ == "__main__":
    main()
