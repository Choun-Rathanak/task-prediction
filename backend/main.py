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
