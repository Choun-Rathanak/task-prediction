from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Literal
import uuid

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

try:
    from backend.dataset_service import DEFAULT_SAMPLE_LIMIT, DatasetCatalog
    from backend.model_service import MODEL_LABELS, FinalModelService
except ImportError:
    from dataset_service import DEFAULT_SAMPLE_LIMIT, DatasetCatalog
    from model_service import MODEL_LABELS, FinalModelService

ENSEMBLE_TEST_RESULTS_PATH = Path(__file__).resolve().parent.parent / "results" / "final_ensembles_test_results.json"
FINAL_TEST_RESULTS_PATH = (
    Path(__file__).resolve().parent.parent / "results" / "v2_step6b_final_test_results.json"
)

TRACKED_TASKS_PATH = Path(__file__).resolve().parent / "tracked_tasks.json"

app = FastAPI(
    title="Task Difficulty Prediction API",
    version="2.0.0",
    description=(
        "FastAPI backend serving our two final 2-threshold ordinal difficulty ensembles "
        "from models/: Logistic Regression Ensemble (LR + LightGBM) and "
        "Linear SVM Ensemble (Linear SVM + MLP)."
    ),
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
    probabilities: dict[str, float] | None = None
    embedding_source: str | None = None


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


# Initialize final model service (models/logistic_regression_ensemble + models/linear_svm_ensemble)
model_service = FinalModelService()
prediction_history: list[dict] = load_tracked_tasks()
dataset_catalog = DatasetCatalog()


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "models": model_service.available_models(),
        "model_details": model_service.model_details(),
        "cached_dataset_embeddings": model_service.embedding_index.size,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest) -> PredictionResponse:
    model_key = payload.model
    available = model_service.available_models()
    if model_key not in available:
        raise HTTPException(
            status_code=503,
            detail=f"Model '{model_key}' is unavailable. Available models: {available}",
        )

    try:
        result = model_service.predict(
            model_key=model_key,
            title=payload.title.strip(),
            description=payload.description.strip(),
            sample_io=payload.sample_io.strip() if payload.sample_io else None,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Inference failed for '{MODEL_LABELS.get(model_key, model_key)}': "
                f"{type(exc).__name__}: {exc}"
            ),
        ) from exc

    predicted_class = result["predicted_class"]
    score = int(result["score"])
    confidence = round(float(result["confidence"]), 4)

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
        probabilities=result.get("probabilities"),
        embedding_source=result.get("embedding_source"),
    )


@app.get("/history")
def get_history() -> list[dict]:
    return prediction_history


def _cm_stats(cm: list[list[int]]) -> dict:
    n = len(cm)
    total = sum(sum(r) for r in cm)
    correct = sum(cm[i][i] for i in range(n))
    precs, recs, f1s = [], [], []
    for i in range(n):
        tp = cm[i][i]
        col = sum(cm[r][i] for r in range(n))
        row = sum(cm[i])
        p = tp / col if col else 0.0
        r = tp / row if row else 0.0
        precs.append(p)
        recs.append(r)
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    return {
        "accuracy": correct / total,
        "precision": sum(precs) / n,
        "recall": sum(recs) / n,
        "f1": sum(f1s) / n,
        "macroF1": sum(f1s) / n,
    }


@app.get("/metrics")
def get_metrics() -> dict:
    """Held-out test results of the two served ensembles (scripts/eval_final_ensembles_test.py)."""
    if not ENSEMBLE_TEST_RESULTS_PATH.exists():
        raise HTTPException(status_code=404, detail="Ensemble test results file not found.")
    d = json.loads(ENSEMBLE_TEST_RESULTS_PATH.read_text())
    models = []
    for m in d["models"]:
        models.append(
            {
                "model": m["name"],
                "description": m["description"],
                "members": m["members"],
                "accuracy": m["accuracy"],
                "precision": m["macro_precision"],
                "recall": m["macro_recall"],
                "f1": m["macro_f1"],
                "macroF1": m["macro_f1"],
                "confusionMatrix": m["confusion_matrix"],
            }
        )
    return {
        "testRows": d["test_rows"],
        "confusionMatrixLabels": ["easy", "medium", "hard"],
        "models": models,
    }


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
