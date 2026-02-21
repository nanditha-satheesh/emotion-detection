import argparse
from pathlib import Path

from src.model import EmotionClassifier


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict emotion from text")
    parser.add_argument("text", type=str, help="Input text")
    args = parser.parse_args()

    model_path = Path("models/emotion_model.joblib")
    if not model_path.exists():
        raise FileNotFoundError("Model not found. Run `python train.py` first.")

    classifier = EmotionClassifier()
    classifier.load(str(model_path))

    label = classifier.predict(args.text)
    probabilities = classifier.predict_proba(args.text)

    print(f"Predicted emotion: {label}")
    print("Probabilities:")
    for emotion, score in sorted(probabilities.items(), key=lambda item: item[1], reverse=True):
        print(f"  {emotion}: {score:.4f}")


if __name__ == "__main__":
    main()
