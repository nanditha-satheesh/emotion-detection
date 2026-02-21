import argparse
import json
from pathlib import Path

import pandas as pd

from src.model import EmotionClassifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train emotion classifier")
    parser.add_argument("--data", type=str, default="data/sample_emotions.csv", help="Path to CSV with text,label")
    parser.add_argument("--model-out", type=str, default="models/emotion_model.joblib", help="Path to save model")
    parser.add_argument("--report-out", type=str, default="artifacts/train_report.json", help="Path to save training report JSON")
    parser.add_argument("--test-size", type=float, default=0.2, help="Validation split size")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    data_path = Path(args.data)
    model_path = Path(args.model_out)
    report_path = Path(args.report_out)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)

    classifier = EmotionClassifier()
    result = classifier.train(
        df["text"].tolist(),
        df["label"].tolist(),
        test_size=args.test_size,
        random_state=args.random_state,
    )

    classifier.save(str(model_path))

    report_payload = {
        "data_path": str(data_path),
        "model_path": str(model_path),
        "weighted_f1": result.weighted_f1,
        "train_size": result.train_size,
        "val_size": result.val_size,
        "train_distribution": result.train_distribution,
        "val_distribution": result.val_distribution,
        "classification_report": result.report,
    }
    report_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

    print(f"Model saved to: {model_path}")
    print(f"Report saved to: {report_path}")
    print(f"Weighted F1: {result.weighted_f1:.4f}")
    print(f"Train size: {result.train_size} | Validation size: {result.val_size}")
    print(f"Train distribution: {result.train_distribution}")
    print(f"Validation distribution: {result.val_distribution}")
    print("\nClassification report:")
    print(result.report)


if __name__ == "__main__":
    main()
