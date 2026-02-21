import re
import string
from typing import Iterable

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


_nltk_ready = False


def _ensure_nltk_resources() -> None:
    global _nltk_ready
    if _nltk_ready:
        return

    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)
    _nltk_ready = True


class TextPreprocessor:
    def __init__(self) -> None:
        _ensure_nltk_resources()
        self.stop_words = set(stopwords.words("english"))
        self.lemmatizer = WordNetLemmatizer()

    def clean_text(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r"http\S+|www\S+", " ", text)
        text = re.sub(r"<.*?>", " ", text)
        text = text.translate(str.maketrans("", "", string.punctuation))
        text = re.sub(r"\d+", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def normalize(self, text: str) -> str:
        cleaned = self.clean_text(text)
        tokens = cleaned.split()
        tokens = [self.lemmatizer.lemmatize(token) for token in tokens if token not in self.stop_words]
        return " ".join(tokens)

    def batch_normalize(self, texts: Iterable[str]) -> list[str]:
        return [self.normalize(text) for text in texts]
