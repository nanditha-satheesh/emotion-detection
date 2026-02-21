from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable
from urllib.request import urlretrieve

import pandas as pd

BASE_URL = "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data"
SPLITS = ["train.tsv", "dev.tsv", "test.tsv"]
EMOTIONS_FILE = "emotions.txt"

TARGET_MAP: dict[str, str] = {
    "joy": "happy",
    "excitement": "happy",
    "optimism": "happy",
    "gratitude": "happy",
    "love": "happy",
    "amusement": "happy",
    "sadness": "sad",
    "grief": "sad",
    "disappointment": "sad",
    "remorse": "sad",
    "anger": "angry",
    "annoyance": "angry",
    "disapproval": "angry",
    "disgust": "angry",
    "fear": "fear",
    "nervousness": "fear",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare GoEmotions for 4-class emotion detection")
    parser.add_argument("--out", type=str, default="data/goemotions_4class.csv", help="Output CSV path")
    parser.add_argument("--cache-dir", type=str, default="data/goemotions_raw", help="Raw download cache folder")
    parser.add_argument("--max-per-class", type=int, default=5000, help="Maximum samples per class")
    return parser.parse_args()


def download_if_missing(cache_dir: Path, file_name: str) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    destination = cache_dir / file_name
    if destination.exists():
        return destination
    urlretrieve(f"{BASE_URL}/{file_name}", destination)
    return destination


def read_emotions(cache_dir: Path) -> list[str]:
    path = download_if_missing(cache_dir, EMOTIONS_FILE)
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def resolve_label(label_ids: Iterable[int], emotion_names: list[str]) -> str | None:
    mapped = {TARGET_MAP[emotion_names[label_id]] for label_id in label_ids if emotion_names[label_id] in TARGET_MAP}
    if len(mapped) != 1:
        return None
    return mapped.pop()


def parse_label_ids(raw: str) -> list[int]:
    raw = str(raw).strip()
    if not raw:
        return []
    return [int(part) for part in raw.split(",") if part != ""]


def load_split(path: Path, emotion_names: list[str]) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", names=["text", "label_ids", "example_id"], header=None)
    df["label_ids"] = df["label_ids"].apply(parse_label_ids)
    df["label"] = df["label_ids"].apply(lambda ids: resolve_label(ids, emotion_names))
    df = df[df["label"].notna()]
    return df[["text", "label"]]


def balance_classes(df: pd.DataFrame, max_per_class: int) -> pd.DataFrame:
    grouped = []
    for label, group in df.groupby("label"):
        grouped.append(group.sample(n=min(len(group), max_per_class), random_state=42))
    balanced = pd.concat(grouped, axis=0).sample(frac=1.0, random_state=42).reset_index(drop=True)
    return balanced


def main() -> None:
    args = parse_args()

    cache_dir = Path(args.cache_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    emotion_names = read_emotions(cache_dir)

    parts = []
    for split_name in SPLITS:
        split_path = download_if_missing(cache_dir, split_name)
        parts.append(load_split(split_path, emotion_names))

    df = pd.concat(parts, axis=0).drop_duplicates(subset=["text", "label"])
    df = balance_classes(df, args.max_per_class)
    df.to_csv(out_path, index=False)

    print(f"Saved prepared dataset to: {out_path}")
    print("Class distribution:")
    print(df["label"].value_counts())
    print(f"Total samples: {len(df)}")


if __name__ == "__main__":
    main()
