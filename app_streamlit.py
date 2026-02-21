from pathlib import Path

import streamlit as st

from src.model import EmotionClassifier

try:
    from src.bert_inference import BertEmotionClassifier
    BERT_IMPORT_ERROR = None
except Exception as exc:
    BertEmotionClassifier = None  # type: ignore[assignment]
    BERT_IMPORT_ERROR = str(exc)

st.set_page_config(page_title="Emotion Detection Demo", page_icon="🙂", layout="centered")

st.title("Emotion Detection from Text")
st.write("Enter a message or review to compare baseline (TF-IDF) and BERT predictions.")

model_path = Path("models/emotion_model.joblib")
bert_model_path = Path("models/bert-emotion-goemotions")

if "classifier" not in st.session_state:
    st.session_state.classifier = None
if "bert_classifier" not in st.session_state:
    st.session_state.bert_classifier = None

if not model_path.exists():
    st.error("Model not found. Train first with: python train.py --data data/goemotions_4class.csv --model-out models/emotion_model.joblib")
    st.stop()

if st.session_state.classifier is None:
    classifier = EmotionClassifier()
    classifier.load(str(model_path))
    st.session_state.classifier = classifier

if BERT_IMPORT_ERROR is None and bert_model_path.exists() and st.session_state.bert_classifier is None:
    st.session_state.bert_classifier = BertEmotionClassifier(str(bert_model_path))

text = st.text_area("Input text", height=140, placeholder="Type how you feel...")

if st.button("Compare Predictions", type="primary"):
    if not text.strip():
        st.warning("Please enter some text first.")
    else:
        baseline_classifier = st.session_state.classifier
        baseline_label = baseline_classifier.predict(text)
        baseline_probabilities = baseline_classifier.predict_proba(text)

        left_col, right_col = st.columns(2)

        with left_col:
            st.subheader(f"Baseline: {baseline_label}")
            sorted_baseline = sorted(baseline_probabilities.items(), key=lambda item: item[1], reverse=True)
            for emotion, score in sorted_baseline:
                st.write(f"{emotion}: {score:.3f}")
            st.bar_chart({emotion: score for emotion, score in sorted_baseline})

        with right_col:
            if BERT_IMPORT_ERROR is not None:
                st.subheader("BERT: unavailable")
                st.warning("Install BERT dependencies with: pip install -r requirements-bert.txt")
            elif not bert_model_path.exists():
                st.subheader("BERT: unavailable")
                st.warning("Train BERT first: python train_bert.py --data data/goemotions_4class.csv --output-dir models/bert-emotion-goemotions")
            else:
                bert_classifier = st.session_state.bert_classifier
                bert_label = bert_classifier.predict(text)
                bert_probabilities = bert_classifier.predict_proba(text)

                st.subheader(f"BERT: {bert_label}")
                sorted_bert = sorted(bert_probabilities.items(), key=lambda item: item[1], reverse=True)
                for emotion, score in sorted_bert:
                    st.write(f"{emotion}: {score:.3f}")
                st.bar_chart({emotion: score for emotion, score in sorted_bert})
