import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

MODEL_NAME = "distilbert-base-uncased"


class EncodedTextDataset(Dataset):
    def __init__(self, encodings: dict[str, list[int]], labels: list[int]) -> None:
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {key: torch.tensor(value[idx]) for key, value in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train BERT emotion classifier")
    parser.add_argument("--data", type=str, default="data/sample_emotions.csv", help="Path to CSV file with columns: text,label")
    parser.add_argument("--output-dir", type=str, default="models/bert-emotion", help="Directory to save the fine-tuned model")
    parser.add_argument("--model-name", type=str, default=MODEL_NAME, help="Hugging Face model name")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Per-device train/eval batch size")
    parser.add_argument("--test-size", type=float, default=0.2, help="Validation split size")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed")
    return parser.parse_args()


def main() -> None:
    args_cli = parse_args()

    data_path = Path(args_cli.data)
    output_dir = Path(args_cli.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)

    labels = sorted(df["label"].unique().tolist())
    label2id = {label: idx for idx, label in enumerate(labels)}
    id2label = {idx: label for label, idx in label2id.items()}

    df["label_id"] = df["label"].map(label2id)
    train_df, val_df = train_test_split(
        df,
        test_size=args_cli.test_size,
        random_state=args_cli.random_state,
        stratify=df["label"],
    )

    tokenizer = AutoTokenizer.from_pretrained(args_cli.model_name)

    train_encodings = tokenizer(train_df["text"].tolist(), truncation=True, padding=True)
    val_encodings = tokenizer(val_df["text"].tolist(), truncation=True, padding=True)

    train_ds = EncodedTextDataset(train_encodings, train_df["label_id"].astype(int).tolist())
    val_ds = EncodedTextDataset(val_encodings, val_df["label_id"].astype(int).tolist())

    model = AutoModelForSequenceClassification.from_pretrained(
        args_cli.model_name,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
    )

    args = TrainingArguments(
        output_dir=str(output_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=args_cli.batch_size,
        per_device_eval_batch_size=args_cli.batch_size,
        num_train_epochs=args_cli.epochs,
        weight_decay=0.01,
        logging_steps=10,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        save_total_limit=1,
        report_to="none",
    )

    def compute_metrics(eval_pred: tuple[np.ndarray, np.ndarray]) -> dict[str, float]:
        logits, labels_true = eval_pred
        predictions = np.argmax(logits, axis=-1)
        accuracy = float((predictions == labels_true).mean())
        return {"accuracy": accuracy}

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    print(f"BERT model saved to: {output_dir}")


if __name__ == "__main__":
    main()
