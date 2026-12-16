"""
sentinel-embedding/src/config.py

Configuration for the embedding engine and vector store server.
All values can be overridden via environment variables.
Cross-platform: uses appropriate paths on Windows and Linux.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path


def _env(key: str, default: str) -> str:
    return os.environ.get(f"SENTINEL_{key}", default)


def _is_windows() -> bool:
    return sys.platform == "win32"


def _default_data_dir() -> Path:
    """Return the platform-appropriate data directory."""
    if _is_windows():
        base = os.environ.get("PROGRAMDATA", r"C:\ProgramData")
        return Path(base) / "SentinelAI"
    return Path("/var/sentinel")


@dataclass
class EngineConfig:
    """Configuration for the MiniLM embedding engine process."""

    # Path to directory containing model.onnx + tokenizer.json
    model_path: Path = field(default_factory=lambda: _default_data_dir() / "models" / "minilm")

    # TCP address this engine listens on (daemon connects here)
    listen_address: str = field(default_factory=lambda: _env("EMBEDDING_ADDRESS", "127.0.0.1:19411"))

    # TCP address of the vector store server (engine connects here)
    vector_store_address: str = field(default_factory=lambda: _env("VECTORSTORE_ADDRESS", "127.0.0.1:19412"))

    # Dynamic batching: flush when either limit is reached
    batch_size: int      = 32
    batch_timeout_s: float = 1.0

    # Depth of in-memory task queue
    queue_depth: int = 512

    # Number of threads for ONNX inference
    inference_threads: int = 4

    # Optional TCP address of the governor socket (daemon)
    governor_socket: Optional[str] = field(default_factory=lambda: os.environ.get("SENTINEL_GOVERNOR_ADDRESS"))

    @classmethod
    def from_env(cls) -> "EngineConfig":
        return cls(
            model_path          = Path(_env("MODEL_PATH",           str(_default_data_dir() / "models" / "minilm"))),
            listen_address      = _env("EMBEDDING_ADDRESS",         "127.0.0.1:19411"),
            vector_store_address = _env("VECTORSTORE_ADDRESS",      "127.0.0.1:19412"),
            batch_size          = int(_env("BATCH_SIZE",            "32")),
            batch_timeout_s     = float(_env("BATCH_TIMEOUT_S",     "1.0")),
            queue_depth         = int(_env("QUEUE_DEPTH",           "512")),
            inference_threads   = int(_env("INFERENCE_THREADS",     "4")),
            governor_socket     = os.environ.get("SENTINEL_GOVERNOR_ADDRESS"),
        )


@dataclass
class VectorStoreConfig:
    """Configuration for the hnswlib vector store server process."""

    # Directory where hnsw.bin and meta.json are stored
    index_path: Path = field(default_factory=lambda: _default_data_dir() / "vectorstore")

    # TCP address this server listens on
    listen_address: str = field(default_factory=lambda: _env("VECTORSTORE_ADDRESS", "127.0.0.1:19412"))

    # Maximum number of vectors the index can hold
    # Pre-allocate for 1M+ files; hnswlib requires this at init time.
    max_elements: int = 2_000_000

    # Auto-persist interval in seconds
    persist_interval_s: float = 60.0

    @classmethod
    def from_env(cls) -> "VectorStoreConfig":
        return cls(
            index_path         = Path(_env("VECTORSTORE_PATH",      str(_default_data_dir() / "vectorstore"))),
            listen_address     = _env("VECTORSTORE_ADDRESS",        "127.0.0.1:19412"),
            max_elements       = int(_env("VECTORSTORE_MAX_EL",     "2000000")),
            persist_interval_s = float(_env("VECTORSTORE_PERSIST_S","60.0")),
        )
