"""Turn the common-schema DataFrame into a dense feature matrix, block by block.

Blocks (any subset can be switched on, which is how the ablations work):
    text      embedding of the comment
    prev      embedding of the parent / previous comment  (+ has_prev flag)
    next      embedding of the first reply / next comment  (+ has_next flag)
    title     embedding of the thread title / headline      (+ has_title flag)
    interact  comment*prev elementwise product and cosine(comment, prev): lets a linear model
              express "this reply relates to / attacks its parent"
    meta      surface statistics, depth, and a one-hot community (subreddit / platform)
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

ALL_BLOCKS = ("text", "prev", "next", "title", "interact", "meta")
COL = {"text": "text", "prev": "prev_text", "next": "next_text", "title": "title"}

_URL = re.compile(r"https?://\S+")
_MENTION = re.compile(r"(?<!\w)@\w+|\bu/\w+")


def surface_stats(texts: pd.Series) -> np.ndarray:
    t = texts.fillna("")
    n = t.str.len().clip(lower=1)
    letters = t.str.count(r"[A-Za-z]").clip(lower=1)
    return np.column_stack([
        np.log1p(t.str.len()), np.log1p(t.str.split().str.len().fillna(0)),
        t.str.count(r"[A-Z]") / letters, t.str.count("!") / n, t.str.count(r"\?") / n,
        t.str.count(_URL.pattern), t.str.count(_MENTION.pattern),
    ]).astype(np.float32)


class FeatureBuilder:
    """Fit on the training frame (for the community one-hot), then transform any frame."""

    def __init__(self, embedder, blocks=ALL_BLOCKS):
        unknown = set(blocks) - set(ALL_BLOCKS)
        if unknown:
            raise ValueError(f"unknown blocks {unknown}")
        self.E, self.blocks = embedder, tuple(blocks)
        self.ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False)
        self.names_: list[str] = []

    def fit(self, df: pd.DataFrame):
        # True if (almost) every training row had a title: a missing title at test time is then out of distribution
        self.fit_has_title_always = bool((df["title"] != "").mean() > 0.99)
        if "meta" in self.blocks:
            self.ohe.fit(df[["community"]])
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        d = self.E.dim
        parts, names = [], []
        need = {"text"} | ({"prev"} if "interact" in self.blocks else set())
        emb = {c: self.E.encode(df[COL[c]], show_progress=False)
               for c in ("text", "prev", "next", "title") if c in self.blocks or c in need}
        for c in ("text", "prev", "next", "title"):
            if c in self.blocks:
                parts.append(emb[c]); names += [f"{c}_e{i}" for i in range(d)]
                if c != "text":
                    parts.append((df[COL[c]] != "").to_numpy(np.float32)[:, None]); names.append(f"has_{c}")
        if "interact" in self.blocks:
            prod = emb["text"] * emb["prev"]
            parts += [prod, prod.sum(1, keepdims=True)]
            names += [f"txp_e{i}" for i in range(d)] + ["cos_text_prev"]
        if "meta" in self.blocks:
            parts += [surface_stats(df["text"]), df[["depth"]].to_numpy(np.float32),
                      self.ohe.transform(df[["community"]]).astype(np.float32)]
            names += ["log_chars", "log_words", "caps_ratio", "excl_rate", "q_rate", "n_urls", "n_mentions",
                      "depth"] + [f"comm={c}" for c in self.ohe.get_feature_names_out()]
        self.names_ = names
        return np.hstack(parts).astype(np.float32)

    def fit_transform(self, df):
        return self.fit(df).transform(df)

    def block_slices(self) -> dict[str, slice]:
        """Column ranges per block, for inspecting coefficients."""
        out, start = {}, 0
        prefixes = {"text": ("text_e",), "prev": ("prev_e", "has_prev"), "next": ("next_e", "has_next"),
                    "title": ("title_e", "has_title"), "interact": ("txp_e", "cos_text_prev")}
        for b in self.blocks:
            if b == "meta":
                n = len(self.names_) - start
            else:
                n = sum(1 for nm in self.names_[start:] if nm.startswith(prefixes[b]))
            out[b] = slice(start, start + n); start += n
        return out
