# Emotion Detection from Text (NLP + ML)

Production-style emotion classification project for text messages and reviews.

## Overview
- Detects 4 emotions: `happy`, `sad`, `angry`, `fear`
- Baseline model: TF-IDF + Logistic Regression
- Deep model: DistilBERT fine-tuned on GoEmotions-derived data
- Inference options: CLI, FastAPI, Streamlit UI (baseline vs BERT side-by-side)

## Architecture

```mermaid
flowchart LR
	A[Raw Text] --> B[Preprocessing\nclean + normalize]
	B --> C1[Baseline\nTF-IDF + LogisticRegression]
	A --> C2[BERT\nDistilBERT fine-tuned]
	C1 --> D[Predictions + probabilities]
	C2 --> D
	D --> E1[CLI]
	D --> E2[FastAPI]
	D --> E3[Streamlit]
```

## Project Structure

```text
emotiondetection/
├── data/
│   ├── sample_emotions.csv
│   └── goemotions_4class.csv
├── models/
├── artifacts/
├── src/
│   ├── api.py
│   ├── bert_inference.py
│   ├── model.py
│   └── preprocess.py
├── app_streamlit.py
├── prepare_goemotions.py
├── predict.py
├── predict_bert.py
├── train.py
└── train_bert.py
```

## Quick Start

### 1) Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -r requirements-bert.txt
```

### 2) Prepare dataset (GoEmotions → 4 classes)

```powershell
python prepare_goemotions.py --out data/goemotions_4class.csv --max-per-class 5000
```

### 3) Train baseline model

```powershell
python train.py --data data/goemotions_4class.csv --model-out models/emotion_model.joblib --report-out artifacts/train_report_goemotions.json
```

### 4) Train BERT model

```powershell
python train_bert.py --data data/goemotions_4class.csv --output-dir models/bert-emotion-goemotions --epochs 2 --batch-size 8
```

### 5) Run inference

Baseline CLI:

```powershell
python predict.py "I am very upset with this service"
```

BERT CLI:

```powershell
python predict_bert.py "I am very upset with this service" --model-dir models/bert-emotion-goemotions
```

FastAPI:

```powershell
uvicorn src.api:app --reload
```

Compare endpoint:

```powershell
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/predict-compare" -ContentType "application/json" -Body '{"text":"I am worried and scared about tomorrow"}'
```

Streamlit demo:

```powershell
streamlit run app_streamlit.py
```

## API Endpoints
- `GET /health` → baseline + BERT availability
- `POST /predict` → baseline prediction
- `POST /predict-bert` → BERT prediction
- `POST /predict-compare` → side-by-side baseline + BERT output

## Benchmarks (Current Run)
- Baseline (TF-IDF + Logistic Regression, GoEmotions 4-class): weighted F1 ≈ `0.7935`
- BERT (DistilBERT, 2 epochs, GoEmotions 4-class): validation accuracy ≈ `0.8616`

## Real-World Use Cases
- Mental health signal analysis from journaling/chat text
- Customer feedback emotion mining
- Support-ticket triage by emotional tone

## Next Improvements
- Add confusion matrix + per-class PR metrics artifact export
- Add Dockerfile and one-command deployment
- Add lightweight auth/rate-limit for API production use
