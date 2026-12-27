"""Sentence embeddings with an on-disk cache keyed by text hash.

Every text (comment, parent, reply, title) goes through `Embedder.encode`; texts already
embedded by an earlier run are read from the cache, so re-running the notebook is cheap.
Empty strings map to a zero vector.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache" / "embeddings"
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


def _key(t: str) -> int:
    return int.from_bytes(hashlib.blake2b(t.encode("utf-8", "ignore"), digest_size=8).digest(), "little", signed=True)


class Embedder:
    def __init__(self, model_name: str = DEFAULT_MODEL, max_seq_length: int = 256,
                 batch_size: int = 128, device: str | None = None):
        self.model_name, self.max_seq_length, self.batch_size = model_name, max_seq_length, batch_size
        self.device = device
        self._model = None
        self.dir = CACHE_DIR / model_name.replace("/", "__") / f"len{max_seq_length}"
        self.dir.mkdir(parents=True, exist_ok=True)
        kf, vf = self.dir / "keys.npy", self.dir / "vecs.npy"
        if kf.exists():
            keys, self._vecs = np.load(kf), np.load(vf)
            self._index = {int(k): i for i, k in enumerate(keys)}
        else:
            self._vecs, self._index = None, {}

    @property
    def model(self):
        if self._model is None:
            import torch
            from sentence_transformers import SentenceTransformer
            dev = self.device or ("mps" if torch.backends.mps.is_available()
                                  else "cuda" if torch.cuda.is_available() else "cpu")
            self._model = SentenceTransformer(self.model_name, device=dev)
            self._model.max_seq_length = self.max_seq_length
        return self._model

    @property
    def dim(self) -> int:
        return self._vecs.shape[1] if self._vecs is not None else self.model.get_sentence_embedding_dimension()

    def _save(self):
        keys = np.empty(len(self._index), dtype=np.int64)
        for k, i in self._index.items():
            keys[i] = k
        np.save(self.dir / "keys.npy", keys)
        np.save(self.dir / "vecs.npy", self._vecs)

    def encode(self, texts, show_progress: bool = True, chunk: int = 20_000) -> np.ndarray:
        """Return an (n, dim) float32 array; embeds and caches only texts not seen before."""
        texts = ["" if t is None else str(t) for t in texts]
        keys = [_key(t) for t in texts]
        todo = {}
        for t, k in zip(texts, keys):
            if t and k not in self._index and k not in todo:
                todo[k] = t
        if todo:
            items = list(todo.items())
            for s in range(0, len(items), chunk):  # save after each chunk so a crash loses little
                part = items[s:s + chunk]
                v = self.model.encode([t for _, t in part], batch_size=self.batch_size,
                                      normalize_embeddings=True, convert_to_numpy=True,
                                      show_progress_bar=show_progress).astype(np.float16)
                base = 0 if self._vecs is None else len(self._vecs)
                self._vecs = v if self._vecs is None else np.vstack([self._vecs, v])
                for j, (k, _) in enumerate(part):
                    self._index[k] = base + j
                self._save()
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, (t, k) in enumerate(zip(texts, keys)):
            if t:
                out[i] = self._vecs[self._index[k]]
        return out

    def __len__(self):
        return len(self._index)
