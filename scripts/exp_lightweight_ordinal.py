"""Ultra-fast, low-parameter 5-fold CV ordinal experiments on cached BGE + Numeric + fast Word TF-IDF.

Strictly CPU-only, low-RAM (~150 MB), and zero test-set touching (exact 23,189-row parity with Step 5 OOFs).
"""

from __future__ import annotations

import html
import inspect
import json
import os
import re
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, Normalizer, StandardScaler
from sklearn.svm import LinearSVC

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

torch.set_num_threads(4)

RANDOM_SEED = 42
N_SPLITS = 5
CLASS_LABELS = [0, 1, 2]
CLASS_ORDER_5 = ["easy", "medium", "medium_hard", "hard", "very_hard"]
LABEL_TO_ID_5 = {c: i for i, c in enumerate(CLASS_ORDER_5)}
MERGED_MAP = {"easy": 0, "medium": 1, "medium_hard": 1, "hard": 2, "very_hard": 2}

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
RESULTS_DIR = PROJECT_ROOT / "results"

# Exact E1 cleaning + Step 2 domain feature regexes
HTML_TAG_RE = re.compile(r"<[a-zA-Z/][^>]*>")
URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
MD_LINK_RE = re.compile(r"\[([^\]]{1,80})\]\([^)]*\)?")
MD_FENCE_RE = re.compile(r"```[a-zA-Z0-9_+#-]*")
MD_BOLD_RE = re.compile(r"\*\*([^*]+)\*\*|__([^_]+)__")
MD_CODE_RE = re.compile(r"`([^`]+)`")
MD_HEADING_RE = re.compile(r"(?:^|\s)#{1,6}\s*")
IMAGE_TOKEN_RE = re.compile(r"\[IMAGE\]", flags=re.IGNORECASE)
CTRL_ZW_RE = re.compile(r"[\x00-\x1f\x7f\u200b-\u200f\u2028\u2029\ufeff]")
WHITESPACE_RE = re.compile(r"\s+")

UNICODE_REPLACEMENTS = str.maketrans({
    "\u00a0": " ", "≤": "<=", "≥": ">=", "≠": "!=", "×": "*", "·": "*",
    "−": "-", "–": "-", "—": " - ", "‘": "'", "’": "'",
    "“": '"', "”": '"', "«": '"', "»": '"', "…": "...",
    "∑": "sum ", "∏": "prod ", "∞": "infinity",
})
LATEX_CLEAN_RULES = [
    (re.compile(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}"), r"(\1)/(\2)"),
    (re.compile(r"\\(?:text|textrm|textbf|mathrm|mathbf|operatorname)\s*\{([^{}]*)\}"), r"\1"),
    (re.compile(r"\\leq?(?![a-zA-Z])"), "<="),
    (re.compile(r"\\geq?(?![a-zA-Z])"), ">="),
    (re.compile(r"\\neq?(?![a-zA-Z])"), "!="),
    (re.compile(r"\\(?:cdot|times)(?![a-zA-Z])"), "*"),
    (re.compile(r"\\(?:ldots|cdots|dots)(?![a-zA-Z])"), "..."),
    (re.compile(r"\\prime(?![a-zA-Z])"), "'"),
    (re.compile(r"\\sum(?![a-zA-Z])"), "sum"),
    (re.compile(r"\\prod(?![a-zA-Z])"), "prod"),
    (re.compile(r"\\(?:min|max|log|gcd|lcm|sin|cos|tan|sqrt)(?![a-zA-Z])"), lambda m: m.group(0)[1:]),
    (re.compile(r"\\([%_{}&$#])"), r"\1"),
    (re.compile(r"\\(?:left|right|displaystyle|limits|quad|qquad|,|;|!)(?![a-zA-Z])"), " "),
    (re.compile(r"\\[a-zA-Z]+"), " "),
    (re.compile(r"\\\\"), " "),
    (re.compile(r"\\"), " "),
    (re.compile(r"\s*-----[^-]{1,25}-----\s*"), " "),
    (re.compile(r"\s*------\s*"), " "),
]

POW10_EXP_RE = re.compile(r"10\s*(?:\^|\*\*)\s*\{?\s*(\d{1,2})\s*\}?|(?<![a-zA-Z0-9])1[eE]\+?(\d{1,2})\b")
POW10_LIT_RE = re.compile(r"(?<!\d)1((?:,000| 000)+|0{2,})(?!\d)")
MOD_1E9_7_RE = re.compile(r"10\s*(?:\^|\*\*)\s*\{?\s*9\s*\}?\s*\+\s*7|1[,\s]?000[,\s]?000[,\s]?007")
MOD_998_RE = re.compile(r"998[,\s]?244[,\s]?353")
MOD_WORD_RE = re.compile(r"\b(?:modulo|mod)\b", flags=re.IGNORECASE)
LE_RE = re.compile(r"<=|≤|\\leq?(?![a-zA-Z])")
GE_RE = re.compile(r">=|≥|\\geq?(?![a-zA-Z])")
LT_RE = re.compile(r"(?<![<=])<(?![=])")
GT_RE = re.compile(r"(?<![>=])>(?![=])")
CARET_RE = re.compile(r"\^")
PCT_RE = re.compile(r"%")
SUM_RE = re.compile(r"\bsum\b|∑|\\sum(?![a-zA-Z])", flags=re.IGNORECASE)
PROD_RE = re.compile(r"\bprod(?:uct)?\b|∏|\\prod(?![a-zA-Z])", flags=re.IGNORECASE)

NUMERIC_FEATURES = [
    "title_word_count", "desc_word_count", "desc_char_count", "desc_line_count",
    "max_power_of_10", "has_mod_1e9_7", "has_mod_998244353", "mod_word_count",
    "count_le", "count_ge", "count_lt", "count_gt",
    "count_caret", "count_percent", "count_sum", "count_prod",
    "num_samples", "avg_input_chars", "avg_output_chars", "avg_input_lines", "avg_output_lines",
]

_QWK_W = np.array([[0.0, 0.25, 1.0], [0.25, 0.0, 0.25], [1.0, 0.25, 0.0]], dtype=np.float64)
_LR_PARAMS = set(inspect.signature(LogisticRegression.__init__).parameters)


def make_lr(c_val: float = 0.50, max_iter: int = 400) -> LogisticRegression:
    if "alpha" in _LR_PARAMS:
        return LogisticRegression(alpha=1.0 / float(c_val), max_iter=max_iter, random_state=RANDOM_SEED)
    return LogisticRegression(C=float(c_val), max_iter=max_iter, random_state=RANDOM_SEED)


def clean_text_field(text: object) -> str:
    if pd.isna(text):
        return ""
    s = html.unescape(str(text))
    s = CTRL_ZW_RE.sub("", s)
    s = s.translate(UNICODE_REPLACEMENTS)
    s = IMAGE_TOKEN_RE.sub(" ", s)
    s = HTML_TAG_RE.sub(" ", s)
    s = URL_RE.sub(" ", s)
    s = MD_LINK_RE.sub(r"\1", s)
    s = MD_FENCE_RE.sub(" ", s)
    s = MD_BOLD_RE.sub(lambda m: m.group(1) or m.group(2) or "", s)
    s = MD_CODE_RE.sub(r"\1", s)
    s = MD_HEADING_RE.sub(" ", s)
    s = s.replace("**", "").replace("`", "")
    for pat, repl in LATEX_CLEAN_RULES:
        s = pat.sub(repl, s)
    s = s.replace("$$", " ").replace("$", " ")
    s = re.sub(r"\b(modulo|mod)(\d+)", r"\1 \2", s, flags=re.IGNORECASE)
    s = re.sub(r"([.!?])([A-Z][a-z])", r"\1 \2", s)
    s = re.sub(r"([)\]])([A-Za-z]{2,})", r"\1 \2", s)
    s = re.sub(
        r"([a-z]{3,})(The|This|There|These|Each|Every|You|Your|Given|Print|Output|Input|"
        r"Find|For|If|In|On|We|Let|It|Here|Write|Return|Determine|Calculate|Count|Consider|"
        r"Suppose|Constraints|Note|Example|Sample)\b",
        r"\1 \2",
        s,
    )
    return WHITESPACE_RE.sub(" ", s).strip()


def make_dedup_key(series: pd.Series) -> pd.Series:
    return series.fillna("").str.lower().str.replace(r"\s+", " ", regex=True).str.strip()


def extract_max_power_of_10(text: str) -> int:
    best = 0
    for m in POW10_EXP_RE.finditer(text):
        k = int(m.group(1) or m.group(2))
        if k <= 30 and k > best:
            best = k
    for m in POW10_LIT_RE.finditer(text):
        zeros = m.group(1).count("0")
        if zeros <= 30 and zeros > best:
            best = zeros
    return best


def parse_sample_io_features(sample_io_str: object) -> tuple[int, float, float, float, float]:
    if not isinstance(sample_io_str, str) or not sample_io_str.strip():
        return 0, 0.0, 0.0, 0.0, 0.0
    try:
        items = json.loads(sample_io_str)
        if not isinstance(items, list) or len(items) == 0:
            return 0, 0.0, 0.0, 0.0, 0.0
        ic, oc, il, ol = [], [], [], []
        for item in items:
            if not isinstance(item, dict):
                continue
            inp = item.get("input", "")
            out = item.get("output", "")
            if isinstance(inp, list):
                inp = "\n".join(map(str, inp))
            if isinstance(out, list):
                out = "\n".join(map(str, out))
            inp = "" if inp is None else str(inp)
            out = "" if out is None else str(out)
            ic.append(len(inp))
            oc.append(len(out))
            il.append(len(inp.strip().splitlines()) if inp.strip() else 0)
            ol.append(len(out.strip().splitlines()) if out.strip() else 0)
        if not ic:
            return 0, 0.0, 0.0, 0.0, 0.0
        return len(ic), float(np.mean(ic)), float(np.mean(oc)), float(np.mean(il)), float(np.mean(ol))
    except Exception:
        return 0, 0.0, 0.0, 0.0, 0.0


def extract_numeric_df(title_raw_s, desc_raw_s, sample_io_s, index) -> pd.DataFrame:
    recs = []
    for t_raw, d_raw, sio in zip(title_raw_s, desc_raw_s, sample_io_s):
        n_s, a_ic, a_oc, a_il, a_ol = parse_sample_io_features(sio)
        recs.append({
            "title_word_count": len(t_raw.split()),
            "desc_word_count": len(d_raw.split()),
            "desc_char_count": len(d_raw),
            "desc_line_count": d_raw.count("\n") + d_raw.count("\\n") + 1,
            "max_power_of_10": extract_max_power_of_10(d_raw),
            "has_mod_1e9_7": int(bool(MOD_1E9_7_RE.search(d_raw))),
            "has_mod_998244353": int(bool(MOD_998_RE.search(d_raw))),
            "mod_word_count": len(MOD_WORD_RE.findall(d_raw)),
            "count_le": len(LE_RE.findall(d_raw)),
            "count_ge": len(GE_RE.findall(d_raw)),
            "count_lt": len(LT_RE.findall(d_raw)),
            "count_gt": len(GT_RE.findall(d_raw)),
            "count_caret": len(CARET_RE.findall(d_raw)),
            "count_percent": len(PCT_RE.findall(d_raw)),
            "count_sum": len(SUM_RE.findall(d_raw)),
            "count_prod": len(PROD_RE.findall(d_raw)),
            "num_samples": n_s,
            "avg_input_chars": a_ic,
            "avg_output_chars": a_oc,
            "avg_input_lines": a_il,
            "avg_output_lines": a_ol,
        })
    return pd.DataFrame(recs, index=index)[NUMERIC_FEATURES].astype(float)


def load_exact_training_data():
    t0 = time.perf_counter()
    full_df = pd.read_csv(DATA_PROCESSED_DIR / "taco_clean_combined.csv", low_memory=False)
    full_df["problem_class"] = full_df["problem_class"].fillna("").astype(str).str.strip().str.lower()
    full_df = full_df[full_df["problem_class"].isin(LABEL_TO_ID_5)].copy()
    full_df["problem_score"] = full_df["problem_class"].map(LABEL_TO_ID_5).astype(int)
    full_df["title_raw"] = full_df["title"].fillna("").astype(str)
    full_df["description_raw"] = full_df["description"].fillna("").astype(str)
    full_df["title"] = full_df["title_raw"].map(clean_text_field)
    full_df["description"] = full_df["description_raw"].map(clean_text_field)
    full_df["_dedup_key"] = make_dedup_key(full_df["description"])
    full_df["_io_len"] = full_df["sample_io"].fillna("[]").astype(str).map(lambda s: 0 if s.strip() == "[]" else len(s))
    full_df["_title_len"] = full_df["title"].astype(str).str.len()
    full_df = full_df[~((full_df["description"].str.len() < 20) | (full_df["title"].str.len() < 2))].copy()
    full_df = full_df[full_df.groupby("_dedup_key")["problem_score"].transform("nunique") == 1].copy()
    full_df = (
        full_df.sort_values(by=["_io_len", "_title_len"], ascending=[False, False], kind="mergesort")
        .drop_duplicates(subset=["_dedup_key"], keep="first")
        .sort_index()
        .copy()
    )

    train_raw_df = pd.read_csv(DATA_PROCESSED_DIR / "taco_train.csv", low_memory=False)
    prep_keys = set(make_dedup_key(pd.read_csv(DATA_PROCESSED_DIR / "taco_preprocessed.csv", usecols=["description"])["description"]))
    extra_easy_df = full_df[~full_df["_dedup_key"].isin(prep_keys)].copy()
    extra_easy_train_df, _ = train_test_split(extra_easy_df, test_size=0.20, random_state=RANDOM_SEED)

    merged_df = pd.concat(
        [
            train_raw_df[["title", "description", "sample_io", "problem_class", "problem_score"]],
            extra_easy_train_df[["title", "description", "sample_io", "problem_class", "problem_score"]],
        ],
        ignore_index=True,
    )
    merged_df["_dedup_key"] = make_dedup_key(merged_df["description"])
    raw_lookup = full_df.set_index("_dedup_key")[["title_raw", "description_raw"]]
    merged_df["title_raw"] = merged_df["_dedup_key"].map(raw_lookup["title_raw"])
    merged_df["description_raw"] = merged_df["_dedup_key"].map(raw_lookup["description_raw"])
    merged_df["y_3class"] = merged_df["problem_class"].map(MERGED_MAP).astype(int)

    num_df = extract_numeric_df(merged_df["title_raw"], merged_df["description_raw"], merged_df["sample_io"], merged_df.index)
    for col in NUMERIC_FEATURES:
        merged_df[col] = num_df[col]

    y_merged = merged_df["y_3class"].to_numpy()
    step5_npz = np.load(ARTIFACTS_DIR / "step5_oof_probabilities.npz")
    assert len(merged_df) == 23189
    assert np.array_equal(y_merged, step5_npz["y_merged"]), "Parity mismatch vs Step 5 OOF!"

    X_emb = np.load(ARTIFACTS_DIR / "train_bge_head_tail.npy").astype(np.float32)
    assert X_emb.shape == (len(y_merged), 768)
    print(f"Loaded exact 23,189 rows + cached BGE (768d) in {time.perf_counter() - t0:.1f}s (ZERO test-set reads).", flush=True)
    return merged_df, y_merged, X_emb, step5_npz


def predict_ordinal_cutoffs(p1: np.ndarray, p2: np.ndarray, t1: float = 0.50, t2: float = 0.50) -> np.ndarray:
    p2_m = np.minimum(p1, p2)
    return np.where(p2_m >= t2, 2, np.where(p1 >= t1, 1, 0))


def fast_macro_f1_and_qwk(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    cm = np.bincount(y_true * 3 + y_pred, minlength=9).reshape(3, 3).astype(np.float64)
    tp = np.diag(cm)
    row_s = cm.sum(axis=1)
    col_s = cm.sum(axis=0)
    denom = row_s + col_s
    macro_f1 = float(np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1.0), 0.0).mean())
    n = cm.sum()
    expected = np.outer(row_s, col_s) / max(n, 1.0)
    num_w = (_QWK_W * cm).sum()
    den_w = (_QWK_W * expected).sum()
    qwk = float(1.0 - num_w / den_w) if den_w > 0 else 0.0
    return macro_f1, qwk


def tune_cutoffs_fast(p1: np.ndarray, p2: np.ndarray, y_true: np.ndarray, t1_grid: np.ndarray, t2_grid: np.ndarray):
    p2_m = np.minimum(p1, p2)
    best_f1, best_qwk = -1.0, -1.0
    best_t1, best_t2 = 0.50, 0.50
    for t1 in t1_grid:
        ge1 = (p1 >= t1).astype(np.int32)
        for t2 in t2_grid:
            preds = np.where(p2_m >= t2, 2, ge1)
            f1_v, qwk_v = fast_macro_f1_and_qwk(y_true, preds)
            if (f1_v > best_f1 + 1e-12) or (abs(f1_v - best_f1) <= 1e-12 and qwk_v > best_qwk):
                best_f1, best_qwk = f1_v, qwk_v
                best_t1, best_t2 = float(t1), float(t2)
    return best_t1, best_t2, best_f1, best_qwk


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    qwk = float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))
    _, rec, f1c, _ = precision_recall_fscore_support(y_true, y_pred, labels=CLASS_LABELS, average=None, zero_division=0)
    diffs = np.abs(y_true - y_pred)
    return {
        "acc": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "easy_f1": round(float(f1c[0]), 4),
        "med_recall": round(float(rec[1]), 4),
        "med_f1": round(float(f1c[1]), 4),
        "hard_f1": round(float(f1c[2]), 4),
        "qwk": round(qwk, 4),
        "sev_2_pct": round(float((diffs == 2).mean() * 100.0), 2),
    }


def evaluate_nested_cutoffs(p1: np.ndarray, p2: np.ndarray, y: np.ndarray, splits: list) -> tuple[dict, np.ndarray]:
    t1_grid = np.round(np.arange(0.38, 0.641, 0.02), 2)
    t2_grid = np.round(np.arange(0.34, 0.621, 0.02), 2)
    oof_preds = np.empty(len(y), dtype=int)
    for tr_idx, va_idx in splits:
        t1, t2, _, _ = tune_cutoffs_fast(p1[tr_idx], p2[tr_idx], y[tr_idx], t1_grid, t2_grid)
        oof_preds[va_idx] = predict_ordinal_cutoffs(p1[va_idx], p2[va_idx], t1, t2)
    return compute_metrics(y, oof_preds), oof_preds


def fit_platt_calibrated_svm(X_tr, y_tr_bin, X_va, c_val: float, seed: int) -> np.ndarray:
    """Fast single-split Platt sigmoid calibration on LinearSVC (6x faster than cv=3)."""
    idx = np.arange(len(y_tr_bin))
    fit_i, cal_i = train_test_split(idx, test_size=0.15, stratify=y_tr_bin, random_state=seed)
    svm = LinearSVC(C=c_val, dual="auto", max_iter=1500, random_state=seed)
    svm.fit(X_tr[fit_i], y_tr_bin[fit_i])
    cal_scores = svm.decision_function(X_tr[cal_i]).reshape(-1, 1)
    platt = LogisticRegression(max_iter=200, random_state=seed).fit(cal_scores, y_tr_bin[cal_i])
    va_scores = svm.decision_function(X_va).reshape(-1, 1)
    return platt.predict_proba(va_scores)[:, 1]


class ResidualOrdinalMLP(nn.Module):
    """Lightweight residual MLP: linear skip + 2-layer LayerNorm-GELU-Dropout trunk."""

    def __init__(self, in_dim: int, h1: int = 256, h2: int = 64, drop1: float = 0.35, drop2: float = 0.25):
        super().__init__()
        self.skip = nn.Linear(in_dim, 2)
        self.net = nn.Sequential(
            nn.Linear(in_dim, h1),
            nn.LayerNorm(h1),
            nn.GELU(),
            nn.Dropout(drop1),
            nn.Linear(h1, h2),
            nn.LayerNorm(h2),
            nn.GELU(),
            nn.Dropout(drop2),
            nn.Linear(h2, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.skip(x) + self.net(x)


def fit_predict_ordinal_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    h1: int = 256,
    h2: int = 64,
    drop1: float = 0.35,
    drop2: float = 0.25,
    lr: float = 1.5e-3,
    weight_decay: float = 2e-2,
    max_epochs: int = 25,
    patience: int = 4,
    batch_size: int = 256,
    seed: int = 42,
) -> tuple[np.ndarray, int]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    idx_all = np.arange(len(y_tr))
    fit_i, es_i = train_test_split(idx_all, test_size=0.15, stratify=y_tr, random_state=seed)

    y_bin = np.column_stack([(y_tr >= 1).astype(np.float32), (y_tr >= 2).astype(np.float32)])
    ds_fit = TensorDataset(torch.from_numpy(X_tr[fit_i]), torch.from_numpy(y_bin[fit_i]))
    loader = DataLoader(ds_fit, batch_size=batch_size, shuffle=True, drop_last=False)

    X_es_t = torch.from_numpy(X_tr[es_i])
    y_es_t = torch.from_numpy(y_bin[es_i])
    X_va_t = torch.from_numpy(X_va)

    model = ResidualOrdinalMLP(X_tr.shape[1], h1=h1, h2=h2, drop1=drop1, drop2=drop2)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    loss_fn = nn.BCEWithLogitsLoss()

    best_loss = float("inf")
    best_state = None
    no_improve = 0

    for _ in range(max_epochs):
        model.train()
        for xb, yb in loader:
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            es_loss = float(loss_fn(model(X_es_t), y_es_t).item())
        if es_loss < best_loss - 1e-5:
            best_loss = es_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(X_va_t)).numpy().astype(np.float64)
    return probs, n_params


def build_num_pipeline() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scaler", StandardScaler()),
    ])


def main() -> None:
    t_total = time.perf_counter()
    merged_df, y, X_emb, step5_npz = load_exact_training_data()
    splits = list(StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_SEED).split(np.zeros(len(y)), y))

    models_cfg = [
        "M1_tiny_ridge_bge_num",
        "M2_tiny_lr_bge_num",
        "M3_tiny_svm_bge_num",
        "M4_res_mlp_bge_num",
        "M5_word_tfidf_num_svm",
    ]
    oof_p1 = {m: np.empty(len(y), dtype=np.float64) for m in models_cfg}
    oof_p2 = {m: np.empty(len(y), dtype=np.float64) for m in models_cfg}
    fit_time = {m: 0.0 for m in models_cfg}
    n_weights = {}
    feat_time_s = 0.0

    combined_text = (merged_df["title"].fillna("") + " " + merged_df["description"].fillna("")).to_numpy()
    num_raw = merged_df[NUMERIC_FEATURES].to_numpy(dtype=np.float32)

    print("\nRunning 5-Fold CV across 5 lightweight CPU models...", flush=True)
    for k, (tr_idx, va_idx) in enumerate(splits):
        t_fold = time.perf_counter()
        y_tr = y[tr_idx]
        y_tr_ge1 = (y_tr >= 1).astype(int)
        y_tr_ge2 = (y_tr >= 2).astype(int)

        # Shared fold-safe feature prep (fast: no char_wb, no SVD)
        t_fe = time.perf_counter()
        X_tr_num = build_num_pipeline().fit_transform(num_raw[tr_idx]).astype(np.float32)
        num_pipe = build_num_pipeline().fit(num_raw[tr_idx])
        X_tr_num = num_pipe.transform(num_raw[tr_idx]).astype(np.float32)
        X_va_num = num_pipe.transform(num_raw[va_idx]).astype(np.float32)

        bge_norm = Normalizer(norm="l2")
        X_tr_bge = bge_norm.fit_transform(X_emb[tr_idx]).astype(np.float32)
        X_va_bge = bge_norm.transform(X_emb[va_idx]).astype(np.float32)

        dense_scaler = StandardScaler()
        X_tr_bn = dense_scaler.fit_transform(np.hstack([X_tr_bge, X_tr_num])).astype(np.float32)
        X_va_bn = dense_scaler.transform(np.hstack([X_va_bge, X_va_num])).astype(np.float32)
        feat_time_s += time.perf_counter() - t_fe

        # M1: Tiny Ridge (BGE 768 + Num 21 -> 1,580 weights)
        t0 = time.perf_counter()
        r1 = Ridge(alpha=500.0, random_state=RANDOM_SEED).fit(X_tr_bn, y_tr_ge1.astype(np.float32))
        r2 = Ridge(alpha=500.0, random_state=RANDOM_SEED).fit(X_tr_bn, y_tr_ge2.astype(np.float32))
        oof_p1["M1_tiny_ridge_bge_num"][va_idx] = np.clip(r1.predict(X_va_bn), 0.0, 1.0)
        oof_p2["M1_tiny_ridge_bge_num"][va_idx] = np.clip(r2.predict(X_va_bn), 0.0, 1.0)
        fit_time["M1_tiny_ridge_bge_num"] += time.perf_counter() - t0
        n_weights["M1_tiny_ridge_bge_num"] = int(X_tr_bn.shape[1] * 2 + 2)

        # M2: Tiny Logistic Regression (BGE 768 + Num 21 -> 1,580 weights)
        t0 = time.perf_counter()
        lr1 = make_lr(c_val=0.05, max_iter=300).fit(X_tr_bn, y_tr_ge1)
        lr2 = make_lr(c_val=0.05, max_iter=300).fit(X_tr_bn, y_tr_ge2)
        oof_p1["M2_tiny_lr_bge_num"][va_idx] = lr1.predict_proba(X_va_bn)[:, 1]
        oof_p2["M2_tiny_lr_bge_num"][va_idx] = lr2.predict_proba(X_va_bn)[:, 1]
        fit_time["M2_tiny_lr_bge_num"] += time.perf_counter() - t0
        n_weights["M2_tiny_lr_bge_num"] = int(X_tr_bn.shape[1] * 2 + 2)

        # M3: Tiny LinearSVM + Platt Calibration (BGE 768 + Num 21 -> 1,580 weights)
        t0 = time.perf_counter()
        oof_p1["M3_tiny_svm_bge_num"][va_idx] = fit_platt_calibrated_svm(X_tr_bn, y_tr_ge1, X_va_bn, c_val=0.01, seed=RANDOM_SEED + k)
        oof_p2["M3_tiny_svm_bge_num"][va_idx] = fit_platt_calibrated_svm(X_tr_bn, y_tr_ge2, X_va_bn, c_val=0.01, seed=RANDOM_SEED + 10 + k)
        fit_time["M3_tiny_svm_bge_num"] += time.perf_counter() - t0
        n_weights["M3_tiny_svm_bge_num"] = int(X_tr_bn.shape[1] * 2 + 2)

        # M4: Residual Ordinal MLP on BGE + Numeric (~220K weights)
        t0 = time.perf_counter()
        p_m4, w_m4 = fit_predict_ordinal_mlp(
            X_tr_bn, y_tr, X_va_bn, h1=256, h2=64, drop1=0.35, drop2=0.25,
            lr=1.5e-3, weight_decay=2e-2, max_epochs=25, patience=4, seed=RANDOM_SEED + k,
        )
        oof_p1["M4_res_mlp_bge_num"][va_idx] = p_m4[:, 0]
        oof_p2["M4_res_mlp_bge_num"][va_idx] = p_m4[:, 1]
        fit_time["M4_res_mlp_bge_num"] += time.perf_counter() - t0
        n_weights["M4_res_mlp_bge_num"] = int(w_m4)

        # M5: Fast Word-Only TF-IDF (15K) + Numeric -> Modified-Huber Linear SVM (~30K weights)
        t0 = time.perf_counter()
        vec = TfidfVectorizer(max_features=15000, ngram_range=(1, 2), min_df=3, max_df=0.95, sublinear_tf=True)
        X_tr_tf = vec.fit_transform(combined_text[tr_idx])
        X_va_tf = vec.transform(combined_text[va_idx])
        X_tr_sp = sparse.hstack([X_tr_tf, sparse.csr_matrix(X_tr_num * 0.25)], format="csr")
        X_va_sp = sparse.hstack([X_va_tf, sparse.csr_matrix(X_va_num * 0.25)], format="csr")
        sgd1 = SGDClassifier(loss="modified_huber", alpha=2e-4, max_iter=50, random_state=RANDOM_SEED + k).fit(X_tr_sp, y_tr_ge1)
        sgd2 = SGDClassifier(loss="modified_huber", alpha=2e-4, max_iter=50, random_state=RANDOM_SEED + k).fit(X_tr_sp, y_tr_ge2)
        oof_p1["M5_word_tfidf_num_svm"][va_idx] = sgd1.predict_proba(X_va_sp)[:, 1]
        oof_p2["M5_word_tfidf_num_svm"][va_idx] = sgd2.predict_proba(X_va_sp)[:, 1]
        fit_time["M5_word_tfidf_num_svm"] += time.perf_counter() - t0
        n_weights["M5_word_tfidf_num_svm"] = int(X_tr_sp.shape[1] * 2 + 2)

        print(f"  Fold {k}/4 done in {time.perf_counter() - t_fold:.1f}s", flush=True)

    # Evaluate v1 locked ensemble reference
    p1_lr = step5_npz["p1_lr_oof"].astype(np.float64)
    p2_lr = step5_npz["p2_lr_oof"].astype(np.float64)
    p1_lgb = step5_npz["p1_lgb_oof"].astype(np.float64)
    p2_lgb = step5_npz["p2_lgb_oof"].astype(np.float64)
    v1_ens_preds = predict_ordinal_cutoffs(0.70 * p1_lr + 0.30 * p1_lgb, 0.70 * p2_lr + 0.30 * p2_lgb, 0.58, 0.42)
    v1_ens_m = compute_metrics(y, v1_ens_preds)

    summary = {"feature_prep_5fold_s": round(feat_time_s, 2), "v1_locked_ensemble": v1_ens_m, "models": {}}
    print("\n=== 5-Fold OOF Results (Nested-CV Tuned Cutoffs) ===")
    print(f"{'Model':28s} | {'Weights':>10s} | {'5F Time':>7s} | {'Acc':>6s} | {'MacF1':>6s} | {'MedF1':>6s} | {'QWK':>6s} | {'±2%':>5s}")
    print("-" * 98)
    print(
        f"{'v1 Locked (LR+LGBM) [Ref]':28s} | {'~90K+trees':>10s} | {'ref':>7s} | "
        f"{v1_ens_m['acc']:.4f} | {v1_ens_m['macro_f1']:.4f} | {v1_ens_m['med_f1']:.4f} | "
        f"{v1_ens_m['qwk']:.4f} | {v1_ens_m['sev_2_pct']:4.2f}%"
    )

    for m in models_cfg:
        def_m = compute_metrics(y, predict_ordinal_cutoffs(oof_p1[m], oof_p2[m], 0.50, 0.50))
        tun_m, _ = evaluate_nested_cutoffs(oof_p1[m], oof_p2[m], y, splits)
        summary["models"][m] = {
            "weights": n_weights[m],
            "fit_time_5fold_s": round(fit_time[m], 2),
            "default_cutoffs": def_m,
            "nested_cutoffs": tun_m,
        }
        print(
            f"{m:28s} | {n_weights[m]:>10,d} | {fit_time[m]:6.1f}s | "
            f"{tun_m['acc']:.4f} | {tun_m['macro_f1']:.4f} | {tun_m['med_f1']:.4f} | "
            f"{tun_m['qwk']:.4f} | {tun_m['sev_2_pct']:4.2f}%"
        )

    # Strict Nested-CV Ensemble Tests
    t1_grid = np.round(np.arange(0.42, 0.621, 0.02), 2)
    t2_grid = np.round(np.arange(0.36, 0.561, 0.02), 2)

    def nested_blend_3(a1, a2, b1, b2, c1, c2, step=0.05):
        n_steps = int(round(1.0 / step))
        weights = [
            (i / n_steps, j / n_steps, (n_steps - i - j) / n_steps)
            for i in range(n_steps + 1)
            for j in range(n_steps + 1 - i)
        ]
        preds = np.empty(len(y), dtype=int)
        fold_w = []
        for tr_idx, va_idx in splits:
            best_f1, best_qwk, best_cfg = -1.0, -1.0, (1.0, 0.0, 0.0, 0.50, 0.50)
            y_in = y[tr_idx]
            for wa, wb, wc in weights:
                p1_in = wa * a1[tr_idx] + wb * b1[tr_idx] + wc * c1[tr_idx]
                p2_in = wa * a2[tr_idx] + wb * b2[tr_idx] + wc * c2[tr_idx]
                t1, t2, f1_v, qwk_v = tune_cutoffs_fast(p1_in, p2_in, y_in, t1_grid, t2_grid)
                if (f1_v > best_f1 + 1e-12) or (abs(f1_v - best_f1) <= 1e-12 and qwk_v > best_qwk):
                    best_f1, best_qwk = f1_v, qwk_v
                    best_cfg = (wa, wb, wc, t1, t2)
            wa, wb, wc, t1, t2 = best_cfg
            p1_v = wa * a1[va_idx] + wb * b1[va_idx] + wc * c1[va_idx]
            p2_v = wa * a2[va_idx] + wb * b2[va_idx] + wc * c2[va_idx]
            preds[va_idx] = predict_ordinal_cutoffs(p1_v, p2_v, t1, t2)
            fold_w.append({"wa": round(wa, 2), "wb": round(wb, 2), "wc": round(wc, 2), "t1": t1, "t2": t2})
        return compute_metrics(y, preds), fold_w

    ens_fast_m, ens_fast_w = nested_blend_3(
        oof_p1["M4_res_mlp_bge_num"], oof_p2["M4_res_mlp_bge_num"],
        oof_p1["M5_word_tfidf_num_svm"], oof_p2["M5_word_tfidf_num_svm"],
        oof_p1["M2_tiny_lr_bge_num"], oof_p2["M2_tiny_lr_bge_num"],
        step=0.10,
    )
    ens_v1_mlp_m, ens_v1_mlp_w = nested_blend_3(
        p1_lr, p2_lr,
        p1_lgb, p2_lgb,
        oof_p1["M4_res_mlp_bge_num"], oof_p2["M4_res_mlp_bge_num"],
        step=0.05,
    )

    summary["ensembles"] = {
        "fast_only_mlp_wordsvm_lr": {"metrics": ens_fast_m, "fold_params": ens_fast_w},
        "v1_plus_res_mlp_220k": {"metrics": ens_v1_mlp_m, "fold_params": ens_v1_mlp_w},
    }
    summary["total_wall_time_s"] = round(time.perf_counter() - t_total, 2)

    print("\n=== Strict Nested-CV Ensemble Checks ===")
    for label, m, w in [
        ("Pure Fast Ensemble (MLP+WordSVM+LR)", ens_fast_m, ens_fast_w),
        ("v1 (LR+LGBM) + ResMLP (220K)", ens_v1_mlp_m, ens_v1_mlp_w),
    ]:
        delta = (m["macro_f1"] - v1_ens_m["macro_f1"]) * 100.0
        print(
            f"  {label:36s} | Acc={m['acc']:.4f} | MacroF1={m['macro_f1']:.4f} ({delta:+.2f} pp vs v1) | "
            f"MedF1={m['med_f1']:.4f} | QWK={m['qwk']:.4f} | ±2={m['sev_2_pct']:.2f}%"
        )
        print(
            f"    Median weights: ({np.median([x['wa'] for x in w]):.2f}, "
            f"{np.median([x['wb'] for x in w]):.2f}, {np.median([x['wc'] for x in w]):.2f})"
        )

    out_json = RESULTS_DIR / "exp_lightweight_ordinal_results.json"
    out_npz = ARTIFACTS_DIR / "oof_lightweight_ordinal.npz"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    np.savez_compressed(
        out_npz,
        **{f"{m}_p1": oof_p1[m].astype(np.float32) for m in models_cfg},
        **{f"{m}_p2": oof_p2[m].astype(np.float32) for m in models_cfg},
    )
    print(f"\nTotal wall time: {summary['total_wall_time_s']:.1f}s (feature prep: {feat_time_s:.1f}s)")
    print(f"Saved: {out_json} and {out_npz}")


if __name__ == "__main__":
    main()
