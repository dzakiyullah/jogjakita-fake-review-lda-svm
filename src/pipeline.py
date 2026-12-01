"""Shared, deterministic pipeline for the JogjaKita fake-review study.

Every function here mirrors a step in the original Colab notebook
(notebooks/_original_OLAH_DATA_FIX_v4.ipynb). Where the original code is
ambiguous, the choice made here is documented in the docstring.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_FROZEN = ROOT / "data" / "frozen"
RESULTS = ROOT / "results"
FIG = RESULTS / "figures"
TAB = RESULTS / "tables"
for _d in (RESULTS, FIG, TAB):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 42
LABEL_NAMES = {0: "OR", 1: "CG"}  # verified: label == dominant_topic; topic 0 = OR

# Numbers reported in the manuscript (J.UCS submission). Checked in notebook 05.
PAPER = {
    "n_reviews": 1891,
    "n_OR": 1031,
    "n_CG": 860,
    "cv_accuracy": 0.8853,
    "cv_precision_weighted": 0.8870,
    "cv_recall_weighted": 0.8853,
    "cv_f1_weighted": 0.8852,
    "cm_TN_OR_as_OR": 918,
    "cm_FP_OR_as_CG": 113,
    "cm_FN_CG_as_OR": 104,
    "cm_TP_CG_as_CG": 756,
    "pooled_accuracy": 0.8852,
    "pooled_precision_CG": 0.8700,
    "pooled_recall_CG": 0.8791,
    "pooled_f1_CG": 0.8745,
    "auc": 0.96,
    "CG_negative": 542,
    "CG_positive": 318,
    "OR_negative": 462,
    "OR_positive": 569,
    "chi2": 62.45,
    "phi": 0.18,
    # added in Edit V3 (baselines, robustness, label learnability)
    "f1w_NB": 0.865, "f1w_LR": 0.858, "f1w_RF": 0.843, "f1w_Dummy": 0.385, "f1w_SVM_leakfree": 0.886,
    "p_NB": 0.11, "p_LR": 0.037, "p_RF": 0.006,
    "rep_acc_mean": 0.890, "rep_acc_std": 0.023, "rep_acc_ci_low": 0.852, "rep_acc_ci_high": 0.931,
    "rating_only_acc": 0.642, "majority_share": 0.545,
    "refit_lda_agreement": 0.986, "linear_rule_agreement": 0.958, "linear_rule_auc": 0.992,
    "CG_1star_share": 0.374, "OR_1star_share": 0.196, "OR_5star_share": 0.650,
}


# ------------------------------------------------------------------ integrity
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest() -> pd.DataFrame:
    manifest = json.loads((ROOT / "data" / "MANIFEST.json").read_text())
    rows = []
    for rel, expected in manifest["files"].items():
        p = ROOT / rel
        got = sha256(p) if p.exists() else "MISSING"
        rows.append({"file": rel, "expected": expected[:16], "actual": got[:16], "ok": got == expected})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ loading
def load_raw() -> pd.DataFrame:
    df = pd.read_csv(DATA_RAW / "hasil_scraping_jogjakita.csv")
    df = df.rename(columns={"userName": "Nama", "score": "Rating", "at": "Waktu", "content": "Review"})
    return df[["Nama", "Rating", "Waktu", "Review"]]


def load_frozen_final() -> pd.DataFrame:
    """Final labelled + sentiment dataset used for every number in the paper.

    Source: github.com/mutiarapuspitamaharani/scrapping.jogjakita, commit d12f4ed,
    file hasil_sentimen_lengkap.csv. 17 reviews have an empty `stemming` value
    (only stopwords / non-letters); they are kept as empty strings, exactly as
    TfidfVectorizer received them in the original run.
    """
    df = pd.read_csv(DATA_FROZEN / "hasil_sentimen_lengkap.csv")
    df["stemming"] = df["stemming"].fillna("").astype(str)
    df["label_name"] = df["label"].map(LABEL_NAMES)
    df["sentimen_en"] = df["sentimen"].map({"Positif": "Positive", "Negatif": "Negative"})
    return df


# ------------------------------------------------------------------ preprocessing (original notebook, cells 7-20)
def case_fold(text) -> str:
    t = str(text).lower()
    t = re.sub(r"@[\w]+", "", t)
    t = re.sub(r"[^a-zA-Z]", "  ", t)
    t = re.sub(r"\b[a-zA-Z]\b", "", t)
    t = re.sub(r"\s+", " ", t)
    return t


def tokenize(text: str) -> list[str]:
    text = text.replace("'", "").replace(",", "").replace("]", "").replace("[", "")
    return text.split()


def get_stopwords() -> set[str]:
    """NLTK Indonesian stopwords, as in original cell 17 (no extra words)."""
    import nltk
    try:
        from nltk.corpus import stopwords
        return set(stopwords.words("indonesian"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        from nltk.corpus import stopwords
        return set(stopwords.words("indonesian"))


def remove_stopwords(tokens: list[str], stops: set[str]) -> list[str]:
    return [w for w in tokens if w not in stops]


def make_stemmer():
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    return StemmerFactory().create_stemmer()


def stem(tokens: list[str], stemmer) -> str:
    """Original cell 20 called stemmer.stem(str(list)); Sastrawi strips the
    brackets/quotes, so joining the tokens gives the same output."""
    return stemmer.stem(" ".join(tokens))


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    stops = get_stopwords()
    stemmer = make_stemmer()
    out = df.copy()
    out["case folding"] = out["Review"].apply(case_fold)
    out["tokenizing"] = out["case folding"].apply(tokenize)
    out["stopword"] = out["tokenizing"].apply(lambda t: remove_stopwords(t, stops))
    out["stemming"] = out["stopword"].apply(lambda t: stem(t, stemmer))
    return out


# ------------------------------------------------------------------ LDA labelling (original cell 33)
def lda_labels(docs: pd.Series, seed: int = SEED):
    from sklearn.decomposition import LatentDirichletAllocation
    from sklearn.feature_extraction.text import CountVectorizer

    vec = CountVectorizer()
    dtm = vec.fit_transform(docs.fillna("").astype(str))
    lda = LatentDirichletAllocation(n_components=2, random_state=seed)
    theta = lda.fit_transform(dtm)
    top_words = {
        k: [vec.get_feature_names_out()[i] for i in comp.argsort()[:-11:-1]]
        for k, comp in enumerate(lda.components_)
    }
    return theta, theta.argmax(1), top_words


# ------------------------------------------------------------------ helpers
def save_json(obj, name: str):
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    (RESULTS / name).write_text(json.dumps(obj, indent=2, default=conv))


def load_json(name: str):
    return json.loads((RESULTS / name).read_text())
