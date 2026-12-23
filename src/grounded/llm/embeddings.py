"""
embeddings.py: text to vectors through OpenAI, with an on disk cache.

The cache is one SQLite table keyed by a hash of (model, text). A chunk that has
not changed is never paid for twice, and an interrupted ingest picks up where it
stopped.
"""

from __future__ import annotations

import hashlib
import sqlite3
import time

import numpy as np
from openai import OpenAI

from grounded.config import settings


def _key(text: str) -> str:
    return hashlib.sha256(f"{settings.embedding_model}\n{text}".encode()).hexdigest()


def _open_cache() -> sqlite3.Connection:
    settings.cache_dir.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(settings.cache_dir / "embeddings.db")
    db.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, vector BLOB)")
    return db


def _is_cached(db: sqlite3.Connection, key: str) -> bool:
    return db.execute("SELECT 1 FROM vectors WHERE key = ?", (key,)).fetchone() is not None


def uncached(texts: list[str]) -> list[str]:
    """The distinct texts that would have to be sent to the API."""
    db = _open_cache()
    missing = [t for t in dict.fromkeys(texts) if not _is_cached(db, _key(t))]
    db.close()
    return missing


def embed(texts: list[str]) -> np.ndarray:
    """Return one row per text, in order. Only uncached texts reach the API."""
    missing = uncached(texts)
    db = _open_cache()
    if missing:
        if settings.openai_api_key is None:
            raise RuntimeError("OPENAI_API_KEY is not set")
        client = OpenAI(api_key=settings.openai_api_key.get_secret_value(),
                        max_retries=settings.llm_max_retries)

        size = settings.embedding_batch
        batches = [missing[i:i + size] for i in range(0, len(missing), size)]
        for n, batch in enumerate(batches, 1):
            start = time.monotonic()
            resp = client.embeddings.create(model=settings.embedding_model, input=batch)
            vectors = [row.embedding for row in sorted(resp.data, key=lambda r: r.index)]
            db.executemany(
                "INSERT OR REPLACE INTO vectors VALUES (?, ?)",
                [(_key(t), np.asarray(v, dtype=np.float32).tobytes())
                 for t, v in zip(batch, vectors)],
            )
            db.commit()                  # each batch is safe on disk before the next
            if n < len(batches):
                print(f"  embedded batch {n}/{len(batches)}", flush=True)
                # OpenAI's rate limiter counts about 1 token per 4 characters.
                tokens = sum(len(t) for t in batch) / 4
                pace = 60 * tokens / settings.embedding_tokens_per_minute
                time.sleep(max(0.0, pace - (time.monotonic() - start)))

    rows = [db.execute("SELECT vector FROM vectors WHERE key = ?", (_key(t),)).fetchone()[0]
            for t in texts]
    db.close()
    return np.stack([np.frombuffer(r, dtype=np.float32) for r in rows])
