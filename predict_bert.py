import argparse
from pathlib import Path

from src.bert_inference import BertEmotionClassifier


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict emotion from text using fine-tuned BERT")
    parser.add_argument("text", type=str, help="Input text")
    parser.add_argument(
        "--model-dir",
        type=str,
        default="models/bert-emotion-goemotions",
        help="Path to fine-tuned BERT model directory",
    )
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    if not model_dir.exists():
        raise FileNotFoundError(
            f"BERT model not found at {model_dir}. Train first with train_bert.py."
        )

    classifier = BertEmotionClassifier(str(model_dir))
    label = classifier.predict(args.text)
    probabilities = classifier.predict_proba(args.text)

    print(f"Predicted emotion (BERT): {label}")
    print("Probabilities:")
    for emotion, score in sorted(probabilities.items(), key=lambda item: item[1], reverse=True):
        print(f"  {emotion}: {score:.4f}")


if __name__ == "__main__":
    main()
