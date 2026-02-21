from __future__ import annotations

from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class BertEmotionClassifier:
    def __init__(self, model_dir: str) -> None:
        model_path = Path(model_dir)
        if not model_path.exists():
            raise FileNotFoundError(f"BERT model directory not found: {model_path}")

        self.tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(model_path))
        self.model.eval()

        self.id2label = {
            int(key): str(value) for key, value in self.model.config.id2label.items()
        }

    def predict_proba(self, text: str) -> dict[str, float]:
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True)
        with torch.no_grad():
            logits = self.model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).squeeze(0)

        probabilities = {
            self.id2label[idx]: float(probs[idx].item())
            for idx in range(probs.shape[0])
        }
        return probabilities

    def predict(self, text: str) -> str:
        probabilities = self.predict_proba(text)
        return max(probabilities, key=probabilities.get)
