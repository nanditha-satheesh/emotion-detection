from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .model import EmotionClassifier

try:
    from .bert_inference import BertEmotionClassifier
    BERT_IMPORT_ERROR = None
except Exception as exc:
    BertEmotionClassifier = None  # type: ignore[assignment]
    BERT_IMPORT_ERROR = str(exc)


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)


class PredictResponse(BaseModel):
    label: str
    probabilities: dict[str, float]


class CompareResponse(BaseModel):
    baseline: PredictResponse
    bert: PredictResponse


app = FastAPI(title="Emotion Detection API", version="1.0.0")
classifier = EmotionClassifier()
model_path = Path("models/emotion_model.joblib")
bert_model_path = Path("models/bert-emotion-goemotions")
bert_classifier = None


@app.on_event("startup")
def load_trained_model() -> None:
    global bert_classifier

    if not model_path.exists():
        pass
    else:
        classifier.load(str(model_path))

    if BertEmotionClassifier is not None and bert_model_path.exists():
        bert_classifier = BertEmotionClassifier(str(bert_model_path))


@app.get("/health")
def health() -> dict[str, str]:
    baseline_status = "model_loaded" if model_path.exists() else "model_missing"
    if BERT_IMPORT_ERROR is not None:
        bert_status = "bert_dependency_missing"
    else:
        bert_status = "model_loaded" if bert_model_path.exists() else "model_missing"
    return {"baseline": baseline_status, "bert": bert_status}


def _predict_baseline(text: str) -> PredictResponse:
    if not model_path.exists():
        raise HTTPException(status_code=400, detail="Baseline model not found. Run `python train.py` first.")

    label = classifier.predict(text)
    probabilities = classifier.predict_proba(text)
    return PredictResponse(label=label, probabilities=probabilities)


def _predict_bert(text: str) -> PredictResponse:
    global bert_classifier

    if BERT_IMPORT_ERROR is not None:
        raise HTTPException(
            status_code=400,
            detail="BERT dependencies missing. Install with `pip install -r requirements-bert.txt`.",
        )

    if not bert_model_path.exists():
        raise HTTPException(status_code=400, detail="BERT model not found. Run `python train_bert.py` first.")

    if bert_classifier is None and BertEmotionClassifier is not None:
        bert_classifier = BertEmotionClassifier(str(bert_model_path))

    label = bert_classifier.predict(text)
    probabilities = bert_classifier.predict_proba(text)
    return PredictResponse(label=label, probabilities=probabilities)


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    return _predict_baseline(payload.text)


@app.post("/predict-bert", response_model=PredictResponse)
def predict_bert(payload: PredictRequest) -> PredictResponse:
    return _predict_bert(payload.text)


@app.post("/predict-compare", response_model=CompareResponse)
def predict_compare(payload: PredictRequest) -> CompareResponse:
    baseline = _predict_baseline(payload.text)
    bert = _predict_bert(payload.text)
    return CompareResponse(baseline=baseline, bert=bert)
