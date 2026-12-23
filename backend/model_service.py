"""Unified model inference service for our two final ensembles in ``models/``.

Models served:
- ``logistic_regression`` -> **Logistic Regression Ensemble (LR + LightGBM)**
  Loaded in a warm isolated subprocess (``backend/lr_ensemble_worker.py``) so
  LightGBM and PyTorch never share a macOS process (zero dual-libomp crash).
- ``linear_svm`` -> **Linear SVM Ensemble (Linear SVM + MLP)**
  Loaded in-process via ``Stage3DifficultyPredictor`` from
  ``models/linear_svm_ensemble/``.

Smart Local-First Embedding Strategy (never freezes HTTP requests):
1. Instant O(1) lookup against memory-mapped cached embeddings for all 25,683
   dataset problems (23,189 train + 2,494 test) in ``artifacts/`` (~12 ms).
2. For brand-new custom text, checks locally cached HuggingFace encoders first
   (``local_files_only=True`` unless ``ALLOW_LIVE_HF_DOWNLOAD=1``).
   - If the required encoder(s) are already cached on disk, runs full live
     embedding inference.
   - If the large Qwen/GTE encoders (~4.3 GB) are not cached on disk yet,
     immediately falls back to the local TF-IDF Linear SVM (~5 ms, zero wait)
     instead of blocking the browser on a multi-gigabyte download.
"""

from __future__ import annotations

import atexit
import gc
import html
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.v2_cv_harness import (  # noqa: E402
    ARTIFACTS_DIR,
    DATA_PROCESSED_DIR,
    clean_text_field,
    load_v2_training_data,
    make_dedup_key,
)
from src.v2_features import clean_text_for_tfidf  # noqa: E402
from src.v2_stage3_predictor import Stage3DifficultyPredictor  # noqa: E402

MODELS_DIR = PROJECT_ROOT / "models"
LR_ENSEMBLE_PATH = MODELS_DIR / "logistic_regression_ensemble" / "logistic_regression_ensemble.joblib"
SVM_ENSEMBLE_DIR = MODELS_DIR / "linear_svm_ensemble"
LR_WORKER_SCRIPT = Path(__file__).resolve().parent / "lr_ensemble_worker.py"

# Fast zero-download local fallbacks (used ONLY when custom text is submitted and
# the corresponding HuggingFace encoder weights are not cached locally yet)
FALLBACK_TFIDF_PATH = PROJECT_ROOT / "data" / "features" / "tfidf" / "tfidf_vectorizer.joblib"
FALLBACK_LR_PATH = (
    PROJECT_ROOT
    / "results"
    / "e3_logistic_regression_3class_balanced"
    / "selected_logistic_regression_3class_balanced.joblib"
)
FALLBACK_SVM_PATH = (
    PROJECT_ROOT
    / "results"
    / "e4_svm_3class_balanced"
    / "selected_linear_svm_3class_balanced.joblib"
)

SCORE_TO_CLASS = {0: "easy", 1: "medium", 2: "hard"}
MODEL_LABELS = {
    "logistic_regression": "Logistic Regression Ensemble (LR + LightGBM)",
    "linear_svm": "Linear SVM Ensemble (Linear SVM + MLP)",
}
QWEN_INSTRUCTION = (
    "Instruct: Classify the algorithmic difficulty of this competitive programming problem "
    "as Easy, Medium, or Hard based on its required algorithms, math, and constraints.\nQuery: "
)
_WHITESPACE_RE = re.compile(r"\s+")


def _softmax_probs(scores: np.ndarray) -> np.ndarray:
    arr = np.asarray(scores, dtype=np.float64)
    shifted = arr - np.max(arr)
    exp_s = np.exp(shifted)
    return exp_s / np.sum(exp_s)


class FastLocalFallback:
    """Instant (~5 ms) TF-IDF fallback used only when HF encoder weights aren't cached on disk."""

    def __init__(self) -> None:
        self._vectorizer: Any = joblib.load(FALLBACK_TFIDF_PATH) if FALLBACK_TFIDF_PATH.exists() else None
        self._models: dict[str, Any] = {}
        if FALLBACK_LR_PATH.exists():
            self._models["logistic_regression"] = joblib.load(FALLBACK_LR_PATH)
        if FALLBACK_SVM_PATH.exists():
            self._models["linear_svm"] = joblib.load(FALLBACK_SVM_PATH)

    def predict(self, model_key: str, title: str, description: str) -> dict[str, Any]:
        clf = self._models.get(model_key)
        if self._vectorizer is None or clf is None:
            raise RuntimeError(
                f"HuggingFace encoders for '{model_key}' are not cached locally and no fallback model was found. "
                "Run: python scripts/download_live_encoders.py"
            )
        t_clean = _WHITESPACE_RE.sub(" ", html.unescape(title or "")).strip()
        d_clean = _WHITESPACE_RE.sub(" ", html.unescape(description or "")).strip()
        X = self._vectorizer.transform([f"{t_clean} {d_clean}".strip()])
        score = int(clf.predict(X)[0])
        if hasattr(clf, "predict_proba"):
            probs = np.asarray(clf.predict_proba(X)[0], dtype=np.float64)
        elif hasattr(clf, "decision_function"):
            probs = _softmax_probs(clf.decision_function(X)[0])
        else:
            probs = np.array([1 / 3, 1 / 3, 1 / 3], dtype=np.float64)
        src_tag = "local_svm_fallback" if model_key == "linear_svm" else "local_lr_fallback"
        return {
            "score": score,
            "predicted_class": SCORE_TO_CLASS[score],
            "confidence": round(float(probs[score]), 4),
            "probabilities": {
                "easy": round(float(probs[0]), 4),
                "medium": round(float(probs[1]), 4),
                "hard": round(float(probs[2]), 4),
            },
            "embedding_source": src_tag,
        }


class CachedEmbeddingIndex:
    """Memory-mapped O(1) embedding lookup for all 23,189 train + 2,494 test TACO problems."""

    def __init__(self) -> None:
        self._lookup: dict[str, tuple[str, int]] = {}
        self._arrays: dict[tuple[str, str], np.ndarray] = {}
        self._load_index()

    def _load_index(self) -> None:
        arr_paths = {
            ("train", "bge"): ARTIFACTS_DIR / "train_bge_head_tail.npy",
            ("train", "qwen3"): ARTIFACTS_DIR / "train_qwen3_emb_06b.npy",
            ("train", "gte15b"): ARTIFACTS_DIR / "train_gte_qwen2_15b.npy",
            ("test", "bge"): ARTIFACTS_DIR / "test_bge_head_tail.npy",
            ("test", "qwen3"): ARTIFACTS_DIR / "test_qwen3_emb_06b.npy",
            ("test", "gte15b"): ARTIFACTS_DIR / "test_gte_qwen2_15b.npy",
        }
        for key, path in arr_paths.items():
            if path.exists():
                self._arrays[key] = np.load(path, mmap_mode="r")

        if ("train", "bge") in self._arrays:
            try:
                train_df, _ = load_v2_training_data(load_bge=False, extract_numeric=False)
                for i, (d_clean, d_raw) in enumerate(
                    zip(
                        make_dedup_key(train_df["description"]),
                        make_dedup_key(train_df["description_raw"]),
                    )
                ):
                    if d_clean and d_clean not in self._lookup:
                        self._lookup[d_clean] = ("train", i)
                    if d_raw and d_raw not in self._lookup:
                        self._lookup[d_raw] = ("train", i)
            except Exception:
                pass

        test_csv = DATA_PROCESSED_DIR / "taco_test.csv"
        if test_csv.exists() and ("test", "bge") in self._arrays:
            try:
                test_df = pd.read_csv(test_csv, usecols=["description"], low_memory=False)
                for i, d_key in enumerate(make_dedup_key(test_df["description"])):
                    if d_key and d_key not in self._lookup:
                        self._lookup[d_key] = ("test", i)
            except Exception:
                pass

    @property
    def size(self) -> int:
        return len(self._lookup)

    def get(self, description: str, required: tuple[str, ...]) -> dict[str, np.ndarray] | None:
        raw_key = " ".join((description or "").lower().split())
        hit = self._lookup.get(raw_key)
        if hit is None:
            clean_key = " ".join(clean_text_field(description or "").lower().split())
            hit = self._lookup.get(clean_key)
        if hit is None:
            return None
        split, row_idx = hit
        out: dict[str, np.ndarray] = {}
        for enc_name in required:
            arr = self._arrays.get((split, enc_name))
            if arr is None or row_idx >= len(arr):
                return None
            out[enc_name] = np.asarray(arr[row_idx], dtype=np.float32).reshape(1, -1)
        return out


class LiveTextEncoder:
    """Local-first HuggingFace text encoder for brand-new custom problem statements.

    Uses ``local_files_only=True`` by default so HTTP requests never hang
    downloading multi-gigabyte weights; set ``ALLOW_LIVE_HF_DOWNLOAD=1`` to allow
    on-demand downloads, or run ``python scripts/download_live_encoders.py`` once.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._bge_tok: Any = None
        self._bge_mod: Any = None
        self._keep_large = os.getenv("KEEP_LARGE_ENCODERS", "1") == "1"
        self._local_only = os.getenv("ALLOW_LIVE_HF_DOWNLOAD", "0") != "1"
        self._large_cache: dict[str, tuple[Any, Any]] = {}

    @staticmethod
    def _pick_device() -> tuple[str, Any]:
        import torch

        if torch.backends.mps.is_available():
            return "mps", torch.float16
        if torch.cuda.is_available():
            return "cuda", torch.float16
        return "cpu", torch.float32

    def is_model_cached_locally(self, model_name: str) -> bool:
        """Fast check whether a HuggingFace model snapshot is already complete on disk."""
        try:
            from huggingface_hub import snapshot_download

            snapshot_download(repo_id=model_name, local_files_only=True)
            return True
        except Exception:
            return False

    def all_models_cached_locally(self, model_names: tuple[str, ...]) -> bool:
        """Return True iff every HuggingFace repo in ``model_names`` is cached locally."""
        if not self._local_only:
            return True
        return all(self.is_model_cached_locally(m) for m in model_names)

    def encode_bge(self, title: str, description: str) -> np.ndarray:
        """Encode with BAAI/bge-base-en-v1.5 using exact Head 300 + Tail 200 token truncation."""
        import torch
        import torch.nn.functional as F
        from transformers import AutoModel, AutoTokenizer

        text = f"{clean_text_field(title)}\n{clean_text_field(description)}".strip()
        with self._lock:
            dev, dtype = self._pick_device()
            if self._bge_mod is None:
                self._bge_tok = AutoTokenizer.from_pretrained(
                    "BAAI/bge-base-en-v1.5", local_files_only=self._local_only
                )
                self._bge_mod = (
                    AutoModel.from_pretrained(
                        "BAAI/bge-base-en-v1.5",
                        dtype=dtype,
                        local_files_only=self._local_only,
                    )
                    .to(dev)
                    .eval()
                )
            tok = self._bge_tok
            mod = self._bge_mod
            raw_ids = tok(text, add_special_tokens=False, truncation=False)["input_ids"]
            if len(raw_ids) > 500:
                raw_ids = raw_ids[:300] + raw_ids[-200:]
            ids = [tok.cls_token_id] + raw_ids + [tok.sep_token_id]
            inp = torch.tensor([ids], dtype=torch.long, device=dev)
            msk = torch.ones_like(inp)
            with torch.inference_mode():
                out = mod(input_ids=inp, attention_mask=msk).last_hidden_state[:, 0].float()
                vec = F.normalize(out, p=2, dim=1).cpu().numpy()
            return vec.astype(np.float32)

    def encode_qwen_family(
        self,
        model_name: str,
        title: str,
        description: str,
        trust_remote_code: bool,
    ) -> np.ndarray:
        """Encode with Qwen3-0.6B or gte-Qwen2-1.5B using Head 768 + Tail 256 + EOS last-token pool."""
        import torch
        import torch.nn.functional as F
        from transformers import AutoModel, AutoTokenizer

        t_clean = clean_text_for_tfidf(title)
        d_clean = clean_text_for_tfidf(description)
        prompted = f"{QWEN_INSTRUCTION}{t_clean}\n{d_clean}"

        with self._lock:
            dev, dtype = self._pick_device()
            if self._keep_large and model_name in self._large_cache:
                tok, mod = self._large_cache[model_name]
            else:
                tok = AutoTokenizer.from_pretrained(
                    model_name,
                    trust_remote_code=trust_remote_code,
                    local_files_only=self._local_only,
                )
                tok.padding_side = "left"
                mod = (
                    AutoModel.from_pretrained(
                        model_name,
                        trust_remote_code=trust_remote_code,
                        dtype=dtype,
                        local_files_only=self._local_only,
                    )
                    .to(dev)
                    .eval()
                )
                if self._keep_large:
                    self._large_cache[model_name] = (tok, mod)

            raw_ids = tok(prompted, add_special_tokens=False, truncation=False)["input_ids"]
            if len(raw_ids) > 1023:
                raw_ids = raw_ids[:767] + raw_ids[-256:]
            ids = raw_ids + [tok.eos_token_id]
            inp = torch.tensor([ids], dtype=torch.long, device=dev)
            msk = torch.ones_like(inp)
            with torch.inference_mode():
                out = mod(input_ids=inp, attention_mask=msk).last_hidden_state[:, -1].float()
                vec = F.normalize(out, p=2, dim=1).cpu().numpy()

            if not self._keep_large:
                del mod, tok
                gc.collect()
                if dev == "mps":
                    torch.mps.empty_cache()
                elif dev == "cuda":
                    torch.cuda.empty_cache()
            return vec.astype(np.float32)


class LREnsembleSubprocessClient:
    """Thread-safe warm subprocess client for Logistic Regression Ensemble (LR + LightGBM)."""

    def __init__(self, model_path: Path = LR_ENSEMBLE_PATH) -> None:
        self.model_path = Path(model_path)
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self.config: dict[str, Any] = {}
        atexit.register(self.close)

    @property
    def available(self) -> bool:
        return self.model_path.exists() and LR_WORKER_SCRIPT.exists()

    def _ensure_started(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self._proc = subprocess.Popen(
            [sys.executable, str(LR_WORKER_SCRIPT), str(self.model_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert self._proc.stdout is not None
        ready_line = self._proc.stdout.readline().strip()
        if not ready_line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"LR ensemble worker failed to start: {err}")
        ready = json.loads(ready_line)
        if not ready.get("ready"):
            raise RuntimeError(f"Unexpected LR worker startup response: {ready}")
        self.config = ready.get("config", {})

    def predict(
        self,
        title: str,
        description: str,
        sample_io: str | None,
        bge_embedding: np.ndarray,
    ) -> dict[str, Any]:
        req = {
            "title": title,
            "description": description,
            "sample_io": sample_io or "[]",
            "bge_embedding": np.asarray(bge_embedding, dtype=np.float32).reshape(-1).tolist(),
        }
        with self._lock:
            self._ensure_started()
            assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
            self._proc.stdin.write(json.dumps(req) + "\n")
            self._proc.stdin.flush()
            resp_line = self._proc.stdout.readline().strip()
            if not resp_line:
                err = self._proc.stderr.read() if self._proc.stderr else ""
                self.close()
                raise RuntimeError(f"LR ensemble worker terminated unexpectedly: {err}")
            resp = json.loads(resp_line)
            if not resp.get("ok"):
                raise RuntimeError(resp.get("error", "Unknown LR ensemble worker error"))
            return resp

    def close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3)
            except Exception:
                self._proc.kill()
        self._proc = None


class FinalModelService:
    """Serves both final models from ``models/`` behind a single fast local-first interface."""

    def __init__(self) -> None:
        self.embedding_index = CachedEmbeddingIndex()
        self.live_encoder = LiveTextEncoder()
        self.fallback = FastLocalFallback()
        self.lr_client = LREnsembleSubprocessClient(LR_ENSEMBLE_PATH)
        self.svm_predictor: Stage3DifficultyPredictor | None = None
        if (SVM_ENSEMBLE_DIR / "ensemble_config.json").exists():
            self.svm_predictor = Stage3DifficultyPredictor.load(SVM_ENSEMBLE_DIR)

    def available_models(self) -> list[str]:
        out: list[str] = []
        if self.lr_client.available:
            out.append("logistic_regression")
        if self.svm_predictor is not None:
            out.append("linear_svm")
        return out

    def model_details(self) -> dict[str, dict[str, Any]]:
        bge_cached = self.live_encoder.is_model_cached_locally("BAAI/bge-base-en-v1.5")
        qwen_cached = self.live_encoder.is_model_cached_locally("Qwen/Qwen3-Embedding-0.6B")
        gte_cached = self.live_encoder.is_model_cached_locally("Alibaba-NLP/gte-Qwen2-1.5B-instruct")
        details: dict[str, dict[str, Any]] = {}
        if self.lr_client.available:
            details["logistic_regression"] = {
                "label": MODEL_LABELS["logistic_regression"],
                "core_model": "Logistic Regression",
                "bundle_path": str(LR_ENSEMBLE_PATH.relative_to(PROJECT_ROOT)),
                "required_encoders": ["BAAI/bge-base-en-v1.5"],
                "live_encoders_cached_locally": bge_cached,
                "cv_macro_f1": 0.6739,
                "test_macro_f1": 0.6616,
            }
        if self.svm_predictor is not None:
            details["linear_svm"] = {
                "label": MODEL_LABELS["linear_svm"],
                "core_model": "Linear SVM",
                "bundle_path": str(SVM_ENSEMBLE_DIR.relative_to(PROJECT_ROOT)),
                "required_encoders": [
                    "BAAI/bge-base-en-v1.5",
                    "Qwen/Qwen3-Embedding-0.6B",
                    "Alibaba-NLP/gte-Qwen2-1.5B-instruct",
                ],
                "live_encoders_cached_locally": bge_cached and qwen_cached and gte_cached,
                "cv_macro_f1": 0.6912,
                "test_macro_f1": 0.6716,
                "mlp_framework": self.svm_predictor.config.get("mlp_framework", "tensorflow"),
                "device": str(self.svm_predictor.device),
            }
        return details

    def predict(
        self,
        model_key: str,
        title: str,
        description: str,
        sample_io: str | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()

        if model_key == "logistic_regression":
            if not self.lr_client.available:
                raise RuntimeError("Logistic Regression Ensemble bundle is unavailable.")
            cached = self.embedding_index.get(description, required=("bge",))
            if cached is not None:
                x_bge = cached["bge"]
                emb_source = "cached_dataset"
            else:
                try:
                    x_bge = self.live_encoder.encode_bge(title, description)
                    emb_source = "live_encoder"
                except Exception as exc:
                    print(
                        f"[predict] BGE encoder not cached locally ({type(exc).__name__}); "
                        "using instant local LR fallback. Run `python scripts/download_live_encoders.py` "
                        "to pre-download live encoders.",
                        flush=True,
                    )
                    res = self.fallback.predict("logistic_regression", title, description)
                    print(
                        f"[predict] model=logistic_regression source={res['embedding_source']} "
                        f"pred={res['predicted_class']} ({(time.perf_counter()-t0)*1000:.1f}ms)",
                        flush=True,
                    )
                    return res

            res = self.lr_client.predict(
                title=title,
                description=description,
                sample_io=sample_io,
                bge_embedding=x_bge,
            )
            res["embedding_source"] = emb_source
            print(
                f"[predict] model=logistic_regression source={emb_source} "
                f"pred={res['predicted_class']} ({(time.perf_counter()-t0)*1000:.1f}ms)",
                flush=True,
            )
            return res

        if model_key == "linear_svm":
            if self.svm_predictor is None:
                raise RuntimeError("Linear SVM Ensemble bundle is unavailable.")
            cached = self.embedding_index.get(description, required=("bge", "qwen3", "gte15b"))
            if cached is not None:
                x_bge = cached["bge"]
                x_qwen = cached["qwen3"]
                x_gte = cached["gte15b"]
                emb_source = "cached_dataset"
            else:
                req_encoders = (
                    "BAAI/bge-base-en-v1.5",
                    "Qwen/Qwen3-Embedding-0.6B",
                    "Alibaba-NLP/gte-Qwen2-1.5B-instruct",
                )
                if not self.live_encoder.all_models_cached_locally(req_encoders):
                    print(
                        "[predict] 3-encoder weights not all cached locally; "
                        "using instant local Linear SVM fallback (~5ms). Run "
                        "`python scripts/download_live_encoders.py` once to enable full 3-encoder live custom text.",
                        flush=True,
                    )
                    res = self.fallback.predict("linear_svm", title, description)
                    print(
                        f"[predict] model=linear_svm source={res['embedding_source']} "
                        f"pred={res['predicted_class']} ({(time.perf_counter()-t0)*1000:.1f}ms)",
                        flush=True,
                    )
                    return res
                try:
                    x_bge = self.live_encoder.encode_bge(title, description)
                    x_qwen = self.live_encoder.encode_qwen_family(
                        "Qwen/Qwen3-Embedding-0.6B", title, description, trust_remote_code=False
                    )
                    x_gte = self.live_encoder.encode_qwen_family(
                        "Alibaba-NLP/gte-Qwen2-1.5B-instruct", title, description, trust_remote_code=True
                    )
                    emb_source = "live_encoder"
                except Exception as exc:
                    print(
                        f"[predict] Live 3-encoder inference failed ({type(exc).__name__}); "
                        "using instant local Linear SVM fallback (~5ms).",
                        flush=True,
                    )
                    res = self.fallback.predict("linear_svm", title, description)
                    print(
                        f"[predict] model=linear_svm source={res['embedding_source']} "
                        f"pred={res['predicted_class']} ({(time.perf_counter()-t0)*1000:.1f}ms)",
                        flush=True,
                    )
                    return res

            df_one = pd.DataFrame(
                [
                    {
                        "title_raw": title,
                        "description_raw": description,
                        "sample_io": sample_io or "[]",
                    }
                ]
            )
            out = self.svm_predictor.predict_from_embeddings(
                df_one, X_gte=x_gte, X_qwen=x_qwen, X_bge=x_bge
            )
            score = int(out["y_pred"][0])
            probs = out["probs_3class"][0]
            res = {
                "score": score,
                "predicted_class": SCORE_TO_CLASS[score],
                "confidence": round(float(probs[score]), 4),
                "probabilities": {
                    "easy": round(float(probs[0]), 4),
                    "medium": round(float(probs[1]), 4),
                    "hard": round(float(probs[2]), 4),
                },
                "p1": round(float(out["p1"][0]), 4),
                "p2": round(float(out["p2"][0]), 4),
                "embedding_source": emb_source,
            }
            print(
                f"[predict] model=linear_svm source={emb_source} "
                f"pred={res['predicted_class']} ({(time.perf_counter()-t0)*1000:.1f}ms)",
                flush=True,
            )
            return res

        raise ValueError(f"Unknown model key: {model_key}")
