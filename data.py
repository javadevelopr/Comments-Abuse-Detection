"""Dataset loaders that map every source onto one common schema.

Common columns (one row = one comment/post to classify):
    uid          unique id, prefixed with the source name
    source       'cad', 'reddit_bench', 'gab_bench', 'fox', 'civil', 'ccc', 'hatecheck', 'davidson'
    split        'train' | 'dev' | 'test'
    group        thread / article id (splits never cut through a group)
    text         the comment itself
    prev_text    parent / previous comment ('' if none)
    next_text    first reply / following comment ('' if none)
    title        thread title or article headline ('' if none)
    depth        position in the reply tree (0 = top level), -1 if unknown
    community    subreddit / platform / publication (categorical meta feature)
    label        1 = abusive/toxic/hateful, 0 = not
    soft_label   fraction of annotators saying toxic (NaN where unavailable)
    ctx_dep      1 if the label depends on the previous post (CAD, CCC), else 0 / NaN
"""
from __future__ import annotations

import ast
import hashlib
import html
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "datasets"

COMMON_COLS = ["uid", "source", "split", "group", "text", "prev_text", "next_text", "title",
               "depth", "community", "label", "soft_label", "ctx_dep"]

CAD_ABUSE = ["IdentityDirectedAbuse", "AffiliationDirectedAbuse", "PersonDirectedAbuse", "Slur"]

CIVIL_IDENTITIES = [
    "male", "female", "transgender", "other_gender", "heterosexual", "homosexual_gay_or_lesbian",
    "bisexual", "other_sexual_orientation", "christian", "jewish", "muslim", "hindu", "buddhist",
    "atheist", "other_religion", "black", "white", "asian", "latino", "other_race_or_ethnicity",
    "physical_disability", "intellectual_or_learning_disability", "psychiatric_or_mental_illness",
    "other_disability",
]


# ----------------------------------------------------------------------------- helpers
def _clean(s) -> str:
    if not isinstance(s, str):
        return ""
    s = s.replace("[linebreak]", "\n")
    s = html.unescape(s)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n\s*\n+", "\n", s)
    return s.strip()


def hash_split(keys: pd.Series, dev: float = 0.15, test: float = 0.15, salt: str = "abuse") -> pd.Series:
    """Deterministic group split: the same key always lands in the same split."""
    def f(k):
        h = int(hashlib.md5(f"{salt}:{k}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        return "test" if h < test else ("dev" if h < test + dev else "train")
    return keys.astype(str).map(f)


def _finish(df: pd.DataFrame) -> pd.DataFrame:
    for c in COMMON_COLS:
        if c not in df:
            df[c] = np.nan if c in ("soft_label", "ctx_dep") else ""
    for c in ("text", "prev_text", "next_text", "title", "community", "group"):
        df[c] = df[c].fillna("").astype(str)
    df["depth"] = pd.to_numeric(df["depth"], errors="coerce").fillna(-1).astype(int)
    df["label"] = df["label"].astype(int)
    extra = [c for c in df.columns if c not in COMMON_COLS]
    return df[COMMON_COLS + extra].reset_index(drop=True)


# ----------------------------------------------------------------------------- CAD
def load_cad(path: Path = DATA_DIR / "CAD" / "cad_v1_1.tsv") -> pd.DataFrame:
    """Contextual Abuse Dataset v1.1 (Reddit). One row per entry; entries with several
    annotation rows are abusive if any row is, and context-dependent if any abusive
    row was labelled `PreviousContent`."""
    raw = pd.read_csv(path, sep="\t", quoting=3, dtype=str, keep_default_na=False)
    raw = raw.apply(lambda c: c.str.strip('"'))
    raw["text"] = raw["meta_text"].map(_clean)
    raw["is_abuse"] = raw["annotation_Primary"].isin(CAD_ABUSE)
    raw["is_ctx"] = raw["is_abuse"] & (raw["annotation_Context"] == "PreviousContent")

    ids = set(raw["info_id"])
    pid = raw["info_id.parent"].where(raw["info_id.parent"] != "NA", "")
    raw["pid"] = [p + "-post" if p and p not in ids and p + "-post" in ids else p for p in pid]

    g = raw.groupby("info_id", sort=False)
    ent = g.agg(
        split=("split", "first"), thread=("info_thread.id", "first"), text=("text", "first"),
        pid=("pid", "first"), order=("info_order", "first"), community=("info_subreddit", "first"),
        permalink=("meta_permalink", "first"), created=("meta_created_utc", "first"),
        label=("is_abuse", "max"), ctx_dep=("is_ctx", "max"),
        primary=("annotation_Primary", lambda s: next((x for x in s if x in CAD_ABUSE), s.iloc[0])),
        target=("annotation_Target_top.level.category", lambda s: next((x for x in s if x != "NA"), "")),
    ).reset_index()

    text_of = dict(zip(ent["info_id"], ent["text"]))
    ent["prev_text"] = ent["pid"].map(lambda p: text_of.get(p, ""))
    ent["created"] = pd.to_numeric(ent["created"], errors="coerce")
    first_child = (ent[ent["pid"] != ""].sort_values("created").groupby("pid")["info_id"].first())
    ent["child_id"] = ent["info_id"].map(first_child).fillna("")
    ent["next_text"] = ent["child_id"].map(lambda c: text_of.get(c, ""))
    # title = the slug of the thread's permalink: /r/<sub>/comments/<id>/<slug>/...
    # (only posts carry a permalink, so propagate it to every comment of the thread)
    slug = ent["permalink"].map(
        lambda p: p.split("/")[5].replace("_", " ") if isinstance(p, str) and len(p.split("/")) > 5 else "")
    thread_title = slug[slug != ""].groupby(ent["thread"]).first()
    ent["title"] = ent["thread"].map(thread_title).fillna("")
    ent["depth"] = ent["order"].map(lambda o: 0 if "post" in o else len(o.split(",")) - 1)
    # any reply abusive (for derailment forecasting)
    child_abuse = ent[ent["pid"] != ""].groupby("pid")["label"].max()
    ent["n_children"] = ent["info_id"].map(ent[ent["pid"] != ""].groupby("pid").size()).fillna(0).astype(int)
    ent["any_child_abusive"] = ent["info_id"].map(child_abuse).fillna(0).astype(int)

    ent = ent[ent["split"].isin(["train", "dev", "test"])].copy()
    ent["uid"] = "cad:" + ent["info_id"]
    ent["source"] = "cad"
    ent["group"] = "cad:" + ent["thread"]
    ent["parent_uid"] = np.where(ent["pid"] != "", "cad:" + ent["pid"], "")
    ent["ctx_dep"] = ent["ctx_dep"].astype(float)
    ent = ent[ent["text"] != ""]
    return _finish(ent.drop(columns=["info_id", "thread", "order", "permalink", "created", "pid", "child_id"]))


# ----------------------------------------------------------------------------- intervention benchmark
_LINE = re.compile(r"^(\d+)\.\s?(\t*)(.*)$")


def _parse_numbered(block: str):
    """'1. a\\n2. \\tb\\n' -> [(1, depth 0, 'a'), (2, depth 1, 'b')]; continuation lines are appended."""
    out = []
    for line in str(block).split("\n"):
        m = _LINE.match(line)
        if m and (not out or int(m.group(1)) == out[-1][0] + 1):
            out.append([int(m.group(1)), len(m.group(2)), m.group(3)])
        elif out:
            out[-1][2] += "\n" + line
    return out


def load_intervention_benchmark(which: str = "reddit") -> pd.DataFrame:
    """Qian et al. 2019 Reddit / Gab threads. Each thread lists its posts with tab indentation
    for depth; `hate_speech_idx` lists the 1-based positions of hateful posts. Posts that occur in
    several threads are kept once (hateful if marked in any thread)."""
    raw = pd.read_csv(DATA_DIR / "benchmark_dataset_learning_intervene" / f"{which}.csv")
    rows = []
    for _, r in raw.iterrows():
        ids, texts = _parse_numbered(r["id"]), _parse_numbered(r["text"])
        if len(ids) != len(texts):
            continue
        hate = set(ast.literal_eval(r["hate_speech_idx"])) if isinstance(r["hate_speech_idx"], str) else set()
        stack, recs = [], []
        for (n, d, pid_), (_, _, t) in zip(ids, texts):
            pid_ = pid_.strip()
            stack = stack[:d]
            parent = stack[-1] if stack else ""
            stack.append(pid_)
            recs.append(dict(post_id=pid_, depth=d, parent=parent, text=_clean(t), label=int(n in hate)))
        root = recs[0]["post_id"]
        for i, rec in enumerate(recs):
            nxt = next((x for x in recs[i + 1:] if x["parent"] == rec["post_id"]), None)
            rec.update(root=root, next_text=nxt["text"] if nxt else "")
            rows.append(rec)
    df = pd.DataFrame(rows)
    text_of = dict(zip(df["post_id"], df["text"]))
    df = (df.groupby("post_id", sort=False)
            .agg(text=("text", "first"), depth=("depth", "first"), parent=("parent", "first"),
                 root=("root", "first"), next_text=("next_text", "first"), label=("label", "max"))
            .reset_index())
    df["prev_text"] = df["parent"].map(lambda p: text_of.get(p, ""))
    src = f"{which}_bench"
    df["uid"] = src + ":" + df["post_id"]
    df["parent_uid"] = np.where(df["parent"] != "", src + ":" + df["parent"], "")
    df["source"] = src
    df["group"] = src + ":" + df["root"]
    df["split"] = hash_split(df["group"])
    df["community"] = which
    df = df[~df["text"].isin(["", "[removed]", "[deleted]"])]
    return _finish(df.drop(columns=["post_id", "parent", "root"]))


# ----------------------------------------------------------------------------- Fox News
def load_fox() -> pd.DataFrame:
    """Gao & Huang 2017 Fox News comments: title, article summary ('meta'), previous and
    following comment. Small (1.5k) so used as an out-of-domain test set only."""
    df = pd.read_json(DATA_DIR / "fox_news_user_comments" / "full-comments-u.json", lines=True)
    out = pd.DataFrame({
        "uid": [f"fox:{i}" for i in range(len(df))], "source": "fox", "split": "test",
        "group": "fox:" + df["title"], "text": df["text"].map(_clean),
        "prev_text": df["prev"].map(_clean), "next_text": df["succ"].map(_clean),
        "title": df["title"].map(_clean), "depth": -1, "community": "fox", "label": df["label"],
    })
    return _finish(out)


# ----------------------------------------------------------------------------- Davidson (no context)
def load_davidson() -> pd.DataFrame:
    """Davidson et al. 2017 tweets. class 0 = hate, 1 = offensive, 2 = neither -> abusive = class<2.
    No context; external test only."""
    df = pd.read_csv(DATA_DIR / "hate_speech_and_offensive_davidson" / "labeled_data.csv")
    text = df["tweet"].map(_clean).str.replace(r"@\w+:?", "@user", regex=True).str.replace(r"\bRT\b", "", regex=True)
    out = pd.DataFrame({"uid": "davidson:" + df.index.astype(str), "source": "davidson", "split": "test",
                        "group": "davidson:" + df.index.astype(str), "text": text.str.strip(),
                        "community": "twitter", "label": (df["class"] < 2).astype(int),
                        "hate": (df["class"] == 0).astype(int)})
    return _finish(out)


# ----------------------------------------------------------------------------- HateCheck
def load_hatecheck() -> pd.DataFrame:
    """Röttger et al. 2021 functional tests. Each case belongs to a `functionality`
    (e.g. negated hate, counter-speech quoting hate, profanity that is not hateful)."""
    df = pd.read_csv(DATA_DIR / "hatecheck" / "test_suite_cases.csv")
    out = pd.DataFrame({"uid": "hatecheck:" + df["case_id"].astype(str), "source": "hatecheck",
                        "split": "test", "group": "hatecheck:" + df["case_id"].astype(str),
                        "text": df["test_case"].str.strip(), "community": "hatecheck",
                        "label": (df["label_gold"] == "hateful").astype(int),
                        "functionality": df["functionality"], "target_ident": df["target_ident"].fillna("")})
    return _finish(out)


# ----------------------------------------------------------------------------- Civil Comments
CIVIL_PATH = DATA_DIR / "civil_comments_jigsaw" / "all_data.csv"


def load_civil_raw(path: Path = CIVIL_PATH) -> pd.DataFrame:
    """All ~2M Civil Comments rows (Jigsaw Unintended Bias release, with parent ids)."""
    cols = ["id", "comment_text", "created_date", "publication_id", "parent_id", "article_id",
            "toxicity", "toxicity_annotator_count", "identity_annotator_count",
            "severe_toxicity", "obscene", "threat", "insult", "identity_attack", "sexual_explicit",
            "likes", "disagree"] + CIVIL_IDENTITIES
    pq = path.with_suffix(".parquet")  # converted once: the CSV takes ~1 min to parse, the parquet seconds
    if pq.exists():
        return pd.read_parquet(pq, columns=cols)
    df = pd.read_csv(path, usecols=cols)  # C engine: comments contain quoted newlines
    df["parent_id"] = df["parent_id"].astype("Int64")
    df.to_parquet(pq, index=False)
    return df


def _ccc_ids() -> set:
    p = DATA_DIR / "ccc_context_toxicity" / "CCC.csv"
    return set(pd.read_csv(p, usecols=["id"])["id"]) if p.exists() else set()


def load_civil(raw: pd.DataFrame, n_identity: int = 60_000, n_other: int = 60_000,
               seed: int = 0) -> pd.DataFrame:
    """Sample target comments from Civil Comments and attach parent and first reply.

    Half the sample comes from comments with identity annotations (needed for the bias
    audit), half from the rest. Splits are by article. CCC posts are kept out of train/dev
    because CCC is used as a separate context test set."""
    rng = np.random.default_rng(seed)
    has_ident = raw["identity_annotator_count"] > 0
    idx = np.concatenate([
        rng.choice(np.flatnonzero(has_ident), min(n_identity, has_ident.sum()), replace=False),
        rng.choice(np.flatnonzero(~has_ident), min(n_other, (~has_ident).sum()), replace=False)])
    df = raw.iloc[np.sort(idx)].copy()

    text_of = pd.Series(raw["comment_text"].values, index=raw["id"].values)
    first_child = (raw.loc[raw["parent_id"].notna(), ["id", "parent_id", "created_date"]]
                   .sort_values("created_date").groupby("parent_id")["id"].first())
    df["prev_text"] = df["parent_id"].map(text_of).map(_clean)
    df["next_text"] = df["id"].map(first_child).map(text_of).map(_clean)
    df["text"] = df["comment_text"].map(_clean)
    df["uid"] = "civil:" + df["id"].astype(str)
    df["source"] = "civil"
    df["group"] = "civil:" + df["article_id"].astype(str)
    df["split"] = hash_split(df["group"])
    df.loc[df["id"].isin(_ccc_ids()), "split"] = "ccc_holdout"
    df["community"] = "pub" + df["publication_id"].astype(str)
    df["depth"] = np.where(df["parent_id"].isna(), 0, 1)  # Civil only tells us top-level vs reply
    df["label"] = (df["toxicity"] >= 0.5).astype(int)
    df["soft_label"] = df["toxicity"]
    df["identity_annotated"] = df["identity_annotator_count"] > 0
    df = df[df["text"] != ""]
    return _finish(df.drop(columns=["comment_text", "created_date", "parent_id", "publication_id"]))


def load_civil_derailment(raw: pd.DataFrame, n: int = 60_000, seed: int = 0) -> pd.DataFrame:
    """Derailment forecasting on Civil Comments: one row per comment that received at least one
    reply. `text` is that comment, `prev_text` its own parent; the label says whether ANY reply
    was toxic. The replies themselves are never shown to the model."""
    replies = raw[raw["parent_id"].notna()]
    child_tox = replies.groupby("parent_id")["toxicity"].max()
    has_kids = raw[raw["id"].isin(child_tox.index)]
    df = has_kids.sample(min(n, len(has_kids)), random_state=seed).copy()
    text_of = pd.Series(raw["comment_text"].values, index=raw["id"].values)
    df["text"] = df["comment_text"].map(_clean)
    df["prev_text"] = df["parent_id"].map(text_of).map(_clean)
    df["uid"] = "civil_derail:" + df["id"].astype(str)
    df["source"] = "civil"
    df["group"] = "civil:" + df["article_id"].astype(str)
    df["split"] = hash_split(df["group"])
    df["community"] = "pub" + df["publication_id"].astype(str)
    df["depth"] = np.where(df["parent_id"].isna(), 0, 1)
    df["label"] = (df["id"].map(child_tox) >= 0.5).astype(int)
    df["own_toxicity"] = df["toxicity"]
    df["n_children"] = df["id"].map(replies.groupby("parent_id").size())
    df = df[df["text"] != ""]
    return _finish(df.drop(columns=["comment_text", "created_date", "parent_id", "publication_id"]))


# ----------------------------------------------------------------------------- CCC
def load_ccc() -> pd.DataFrame:
    """Civil Comments in Context (Xenos et al. 2021): ~10k Civil Comments posts re-annotated by
    raters who saw the parent. `label` = in-context majority, `label_oc` = out-of-context majority,
    `ctx_dep` = 1 where the two disagree (the context-sensitive posts)."""
    df = pd.read_csv(DATA_DIR / "ccc_context_toxicity" / "CCC.csv")
    oc = df["tox_codes_oc"].map(lambda s: np.mean(ast.literal_eval(s)))
    ic = df["tox_codes_ic"].map(lambda s: np.mean(ast.literal_eval(s)))
    out = pd.DataFrame({
        "uid": "ccc:" + df["id"].astype(str), "source": "ccc", "split": "test",
        "group": "ccc:" + df["id"].astype(str), "text": df["text"].map(_clean),
        "prev_text": df["parent"].map(_clean), "depth": 1, "community": "ccc",
        "label": (ic >= 0.5).astype(int), "soft_label": ic,
        "label_oc": (oc >= 0.5).astype(int), "soft_label_oc": oc})
    out["ctx_dep"] = (out["label"] != out["label_oc"]).astype(float)
    return _finish(out)


# ----------------------------------------------------------------------------- summary
def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """One row per source/split: size, positive rate and context coverage."""
    g = df.groupby(["source", "split"])
    return pd.DataFrame({
        "n": g.size(), "pos_rate": g["label"].mean().round(3),
        "has_prev": g["prev_text"].apply(lambda s: (s != "").mean()).round(2),
        "has_next": g["next_text"].apply(lambda s: (s != "").mean()).round(2),
        "has_title": g["title"].apply(lambda s: (s != "").mean()).round(2),
        "ctx_dep_rate": g["ctx_dep"].mean().round(3),
    }).reset_index()
