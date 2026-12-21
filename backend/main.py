from __future__ import annotations

from datetime import datetime, timezone
import html
import json
from pathlib import Path
import re
from typing import Literal
import uuid

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
import joblib
import numpy as np
from pydantic import BaseModel, Field

try:
    from backend.dataset_service import DEFAULT_SAMPLE_LIMIT, DatasetCatalog
except ImportError:
    from dataset_service import DEFAULT_SAMPLE_LIMIT, DatasetCatalog

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRACKED_TASKS_PATH = Path(__file__).resolve().parent / "tracked_tasks.json"
VECTORIZER_PATH = PROJECT_ROOT / "data" / "features" / "tfidf" / "tfidf_vectorizer.joblib"
MODEL_PATHS = {
    "logistic_regression": (
        PROJECT_ROOT
        / "results"
        / "e3_logistic_regression_3class_balanced"
        / "selected_logistic_regression_3class_balanced.joblib"
    ),
    "linear_svm": (
        PROJECT_ROOT
        / "results"
        / "e4_svm_3class_balanced"
        / "selected_linear_svm_3class_balanced.joblib"
    ),
}
MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "linear_svm": "Linear SVM",
}
SCORE_TO_CLASS = {0: "easy", 1: "medium", 2: "hard"}
WHITESPACE_RE = re.compile(r"\s+")

app = FastAPI(
    title="Task Difficulty Prediction API",
    version="1.0.0",
    description="FastAPI backend serving TF-IDF + Logistic Regression / Linear SVM difficulty predictors.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    title: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    model: Literal["logistic_regression", "linear_svm"] = "linear_svm"
    sample_io: str | None = None


class PredictionResponse(BaseModel):
    predicted_class: str
    score: int
    confidence: float
    model: str


def clean_text(text: str) -> str:
    cleaned = html.unescape(text or "")
    return WHITESPACE_RE.sub(" ", cleaned).strip()


def softmax_confidence(scores: np.ndarray) -> float:
    shifted = scores - np.max(scores)
    exp_scores = np.exp(shifted)
    probs = exp_scores / np.sum(exp_scores)
    return float(np.max(probs))


def load_tracked_tasks() -> list[dict]:
    if not TRACKED_TASKS_PATH.exists():
        return []
    try:
        data = json.loads(TRACKED_TASKS_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_tracked_tasks(tasks: list[dict]) -> None:
    TRACKED_TASKS_PATH.write_text(json.dumps(tasks, indent=2), encoding="utf-8")


# Load vectorizer and models at startup
if not VECTORIZER_PATH.exists():
    raise RuntimeError(f"TF-IDF vectorizer not found at {VECTORIZER_PATH}")

vectorizer = joblib.load(VECTORIZER_PATH)
models: dict[str, object] = {}
for key, path in MODEL_PATHS.items():
    if path.exists():
        models[key] = joblib.load(path)

prediction_history: list[dict] = load_tracked_tasks()
dataset_catalog = DatasetCatalog()


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "models": list(models.keys()),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest) -> PredictionResponse:
    model_key = payload.model
    clf = models.get(model_key)
    if clf is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model '{model_key}' is unavailable. Available models: {list(models.keys())}",
        )

    combined_text = f"{clean_text(payload.title)} {clean_text(payload.description)}".strip()
    X = vectorizer.transform([combined_text])
    score = int(clf.predict(X)[0])
    predicted_class = SCORE_TO_CLASS.get(score, "medium")

    if hasattr(clf, "predict_proba"):
        confidence = float(np.max(clf.predict_proba(X)[0]))
    elif hasattr(clf, "decision_function"):
        decision = np.asarray(clf.decision_function(X)[0], dtype=float)
        confidence = softmax_confidence(decision)
    else:
        confidence = 0.0

    confidence = round(confidence, 4)

    prediction_history.insert(
        0,
        {
            "id": str(uuid.uuid4()),
            "title": payload.title.strip(),
            "description": payload.description.strip(),
            "sample_io": payload.sample_io.strip() if payload.sample_io else None,
            "predicted_class": predicted_class,
            "score": score,
            "confidence": confidence,
            "createdAt": datetime.now(timezone.utc).isoformat(),
            "modelName": MODEL_LABELS.get(model_key, model_key),
        },
    )
    # Keep recent 100 entries and persist to backend/tracked_tasks.json
    del prediction_history[100:]
    save_tracked_tasks(prediction_history)

    return PredictionResponse(
        predicted_class=predicted_class,
        score=score,
        confidence=confidence,
        model=model_key,
    )


@app.get("/history")
def get_history() -> list[dict]:
    return prediction_history


@app.get("/dataset-summary")
def get_dataset_summary() -> dict:
    return dataset_catalog.get_summary()


@app.get("/dataset-problems")
def get_dataset_problems(
    search: str = Query(default=""),
    difficulty: str = Query(default="all"),
    limit: int = Query(default=DEFAULT_SAMPLE_LIMIT, ge=1, le=200),
) -> dict:
    return dataset_catalog.search_problems(
        search=search,
        difficulty=difficulty,
        limit=limit,
    )
