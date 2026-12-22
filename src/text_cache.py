"""Process-level query text-embedding cache for repeated semantic video search.

Caches L2-normalized CLIP text embeddings keyed by the exact prompt string
(covering full queries, focal-object prompts, spatial reference prompts, and
temporal sub-clause prompts). Does not cache image/frame embeddings or alter
similarity aggregation logic.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


class TextEmbeddingCache:
    """Wraps a text embedder with an exact-prompt in-memory embedding cache."""

    def __init__(self, embedder: Any, enabled: bool = True) -> None:
        self._embedder = embedder
        self.enabled = bool(enabled)
        self._store: dict[str, np.ndarray] = {}
        self.hits = 0
        self.misses = 0

    @property
    def model_name(self) -> str:
        return str(getattr(self._embedder, "model_name", "unknown"))

    @property
    def device_label(self) -> str:
        return str(getattr(self._embedder, "device_label", "unknown"))

    def clear(self) -> None:
        """Clear all cached prompt embeddings and reset hit/miss counters."""
        self._store.clear()
        self.hits = 0
        self.misses = 0

    def stats(self) -> dict[str, Any]:
        """Return cache utilization statistics for benchmark disclosure."""
        total = self.hits + self.misses
        hit_rate = (self.hits / total) if total > 0 else 0.0
        return {
            "enabled": self.enabled,
            "entries": len(self._store),
            "hits": self.hits,
            "misses": self.misses,
            "total_lookups": total,
            "hit_rate": round(hit_rate, 4),
        }

    def encode_texts(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        """Encode ``texts`` reusing exact-prompt cache entries when enabled."""
        if not texts:
            dim = int(getattr(self._embedder, "embedding_dim", 512))
            return np.empty((0, dim), dtype=np.float32)

        if not self.enabled:
            self.misses += len(texts)
            return np.asarray(self._embedder.encode_texts(list(texts), batch_size=batch_size), dtype=np.float32)

        results: list[np.ndarray | None] = [None] * len(texts)
        missing_prompts: list[str] = []
        missing_positions: dict[str, list[int]] = {}

        for pos, raw_prompt in enumerate(texts):
            key = str(raw_prompt)
            cached = self._store.get(key)
            if cached is not None:
                self.hits += 1
                results[pos] = cached
            else:
                self.misses += 1
                if key not in missing_positions:
                    missing_positions[key] = []
                    missing_prompts.append(key)
                missing_positions[key].append(pos)

        if missing_prompts:
            computed = np.asarray(
                self._embedder.encode_texts(missing_prompts, batch_size=batch_size),
                dtype=np.float32,
            )
            for key, vec in zip(missing_prompts, computed):
                # Store immutable contiguous copy so callers cannot corrupt cached entries.
                stored = np.array(vec, dtype=np.float32, copy=True)
                stored.setflags(write=False)
                self._store[key] = stored
                for pos in missing_positions[key]:
                    results[pos] = stored

        return np.vstack([r for r in results if r is not None]).astype(np.float32, copy=False)
