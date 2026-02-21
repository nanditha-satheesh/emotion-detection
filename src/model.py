from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .preprocess import TextPreprocessor


@dataclass
class TrainResult:
    weighted_f1: float
    report: str
    train_size: int
    val_size: int
    train_distribution: dict[str, int]
    val_distribution: dict[str, int]


class EmotionClassifier:
    def __init__(self) -> None:
        self.preprocessor = TextPreprocessor()
        self.pipeline = Pipeline(
            steps=[
                (
                    "tfidf",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        min_df=1,
                        max_features=20000,
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                    ),
                ),
            ]
        )

    def train(self, texts: list[str], labels: list[str], test_size: float = 0.2, random_state: int = 42) -> TrainResult:
        normalized = self.preprocessor.batch_normalize(texts)

        x_train, x_test, y_train, y_test = train_test_split(
            normalized,
            labels,
            test_size=test_size,
            random_state=random_state,
            stratify=labels,
        )

        self.pipeline.fit(x_train, y_train)
        y_pred = self.pipeline.predict(x_test)

        weighted_f1 = f1_score(y_test, y_pred, average="weighted")
        report = classification_report(y_test, y_pred)
        train_distribution = {str(label): int(count) for label, count in Counter(y_train).items()}
        val_distribution = {str(label): int(count) for label, count in Counter(y_test).items()}
        return TrainResult(
            weighted_f1=weighted_f1,
            report=report,
            train_size=len(y_train),
            val_size=len(y_test),
            train_distribution=train_distribution,
            val_distribution=val_distribution,
        )

    def predict(self, text: str) -> str:
        normalized = self.preprocessor.normalize(text)
        return str(self.pipeline.predict([normalized])[0])

    def predict_proba(self, text: str) -> dict[str, float]:
        normalized = self.preprocessor.normalize(text)
        probabilities = self.pipeline.predict_proba([normalized])[0]
        classes = self.pipeline.classes_
        return {str(label): float(prob) for label, prob in zip(classes, probabilities)}

    def save(self, path: str) -> None:
        joblib.dump(self.pipeline, path)

    def load(self, path: str) -> None:
        self.pipeline = joblib.load(path)


def load_model(path: str) -> tuple[EmotionClassifier, Any]:
    model = EmotionClassifier()
    model.load(path)
    return model, model.pipeline
