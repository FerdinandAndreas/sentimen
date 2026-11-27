import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from sentiment.preprocessing import LABEL_MAPPING, preprocess_text

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "dataset.csv"
ARTIFACTS_DIR = Path(__file__).resolve().parent / "ml_artifacts"
VECTORIZER_PATH = ARTIFACTS_DIR / "tfidf_vectorizer.joblib"
MODEL_PATH = ARTIFACTS_DIR / "sentiment_model.joblib"
SUMMARY_PATH = ARTIFACTS_DIR / "evaluation_summary.json"


def train_and_evaluate() -> dict:
    """Train TF-IDF + Logistic Regression on dataset.csv and save artifacts."""
    raw_df = pd.read_csv(DATASET_PATH)
    raw_rows = int(len(raw_df))
    raw_nulls = int(raw_df[["Komentar", "Sentimen"]].isnull().sum().sum())
    raw_exact_duplicates = int(raw_df.duplicated(subset=["Komentar"]).sum())
    raw_distribution = {
        str(int(k)): int(v)
        for k, v in raw_df["Sentimen"].value_counts().sort_index().items()
    }

    df = raw_df.dropna(subset=["Komentar", "Sentimen"]).copy()
    df["Sentimen"] = df["Sentimen"].astype(int)
    df["clean_text"] = df["Komentar"].map(preprocess_text)
    df = df[df["clean_text"].str.len() > 0].drop_duplicates(subset=["clean_text"]).copy()

    unique_rows = int(len(df))
    unique_distribution = {
        str(int(k)): int(v)
        for k, v in df["Sentimen"].value_counts().sort_index().items()
    }

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df["clean_text"].values,
        df["Sentimen"].values,
        test_size=0.2,
        random_state=42,
        stratify=df["Sentimen"].values,
    )

    # Fit TF-IDF 
    vectorizer = TfidfVectorizer(ngram_range=(1, 1), min_df=3, sublinear_tf=False)
    X_train_tfidf = vectorizer.fit_transform(X_train_text)
    X_test_tfidf = vectorizer.transform(X_test_text)

    model = LogisticRegression(
        C=5.0,
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 1), min_df=3, sublinear_tf=False)),
        ("clf", LogisticRegression(C=5.0, class_weight="balanced", max_iter=1000, random_state=42)),
    ])
    cv_macro_f1 = float(cross_val_score(cv_pipeline, X_train_text, y_train, cv=cv, scoring="f1_macro").mean())

    model.fit(X_train_tfidf, y_train)
    y_pred = model.predict(X_test_tfidf)

    accuracy = float(accuracy_score(y_test, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )

    labels = sorted(LABEL_MAPPING.keys())
    report_dict = classification_report(
        y_test,
        y_pred,
        labels=labels,
        target_names=[LABEL_MAPPING[i] for i in labels],
        output_dict=True,
        zero_division=0,
    )
    per_class = []
    for label_id in labels:
        name = LABEL_MAPPING[label_id]
        stats = report_dict[name]
        per_class.append({
            "label_id": label_id,
            "label_name": name,
            "precision": round(float(stats["precision"]), 4),
            "recall": round(float(stats["recall"]), 4),
            "f1_score": round(float(stats["f1-score"]), 4),
            "support": int(stats["support"]),
        })

    cm = confusion_matrix(y_test, y_pred, labels=labels).tolist()

    if not ARTIFACTS_DIR.exists():
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    joblib.dump(model, MODEL_PATH)

    summary = {
        "dataset": {
            "filename": DATASET_PATH.name,
            "raw_rows": raw_rows,
            "raw_nulls": raw_nulls,
            "raw_exact_duplicates": raw_exact_duplicates,
            "unique_clean_rows": unique_rows,
            "train_rows": int(len(X_train_text)),
            "test_rows": int(len(X_test_text)),
            "test_size_ratio": 0.2,
            "stratified_split": True,
            "raw_distribution": raw_distribution,
            "unique_distribution": unique_distribution,
        },
        "label_mapping": {str(k): v for k, v in LABEL_MAPPING.items()},
        "model_config": {
            "vectorizer": "TfidfVectorizer(ngram_range=(1, 1), min_df=3, sublinear_tf=False)",
            "vocabulary_size": int(len(vectorizer.vocabulary_)),
            "classifier": "LogisticRegression(C=5.0, class_weight='balanced', max_iter=1000, random_state=42)",
            "imbalance_handling": "Deduplikasi sebelum split + class_weight='balanced' untuk menjaga recall kelas minoritas (Positif dan Negatif).",
        },
        "metrics": {
            "accuracy": round(accuracy, 4),
            "macro_precision": round(float(macro_p), 4),
            "macro_recall": round(float(macro_r), 4),
            "macro_f1": round(float(macro_f1), 4),
            "weighted_precision": round(float(weighted_p), 4),
            "weighted_recall": round(float(weighted_r), 4),
            "weighted_f1": round(float(weighted_f1), 4),
            "train_cv5_macro_f1": round(cv_macro_f1, 4),
        },
        "per_class": per_class,
        "confusion_matrix": {
            "labels": [LABEL_MAPPING[i] for i in labels],
            "matrix": cm,
        },
    }

    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


if __name__ == "__main__":
    result = train_and_evaluate()
    print(json.dumps(result, indent=2, ensure_ascii=False))
