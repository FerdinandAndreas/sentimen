import json
from functools import lru_cache
from pathlib import Path

import joblib

from sentiment.preprocessing import LABEL_MAPPING, preprocess_text

ARTIFACTS_DIR = Path(__file__).resolve().parent / "ml_artifacts"
VECTORIZER_PATH = ARTIFACTS_DIR / "tfidf_vectorizer.joblib"
MODEL_PATH = ARTIFACTS_DIR / "sentiment_model.joblib"
SUMMARY_PATH = ARTIFACTS_DIR / "evaluation_summary.json"


@lru_cache(maxsize=1)
def load_artifacts():
    """Load pre-trained TF-IDF vectorizer and Logistic Regression model once."""
    if not VECTORIZER_PATH.exists() or not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model atau vectorizer belum ditemukan. Jalankan `python -m sentiment.train_model` terlebih dahulu."
        )
    vectorizer = joblib.load(VECTORIZER_PATH)
    model = joblib.load(MODEL_PATH)
    return vectorizer, model


@lru_cache(maxsize=1)
def get_evaluation_summary() -> dict:
    """Load saved evaluation metrics produced during model training."""
    if not SUMMARY_PATH.exists():
        raise FileNotFoundError(
            "Ringkasan evaluasi belum ditemukan. Jalankan `python -m sentiment.train_model` terlebih dahulu."
        )
    with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def predict_sentiment(raw_text: str) -> dict:
    """Preprocess Indonesian text and return predicted label and class probabilities."""
    cleaned_text = preprocess_text(raw_text)
    if not cleaned_text:
        raise ValueError(
            "Teks tidak mengandung kata alfabet Bahasa Indonesia yang dapat dianalisis setelah preprocessing."
        )

    vectorizer, model = load_artifacts()
    features = vectorizer.transform([cleaned_text])
    predicted_label = int(model.predict(features)[0])
    probabilities = model.predict_proba(features)[0]

    prob_rows = []
    for idx, cls_id in enumerate(model.classes_):
        cls_int = int(cls_id)
        prob_pct = round(float(probabilities[idx]) * 100, 2)
        prob_rows.append({
            "label_id": cls_int,
            "label_name": LABEL_MAPPING.get(cls_int, str(cls_int)),
            "probability_pct": prob_pct,
            "is_predicted": cls_int == predicted_label,
        })

    return {
        "original_text": raw_text.strip(),
        "cleaned_text": cleaned_text,
        "label_id": predicted_label,
        "label_name": LABEL_MAPPING.get(predicted_label, str(predicted_label)),
        "confidence_pct": round(float(max(probabilities)) * 100, 2),
        "probabilities": prob_rows,
    }
