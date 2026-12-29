"""
Train the separate hotel-review sentiment model.

Input CSV: TripAdvisor Hotel Reviews dataset (columns: Review, Rating).
Rating mapping: 1-2 = Negative, 3 = Neutral, 4-5 = Positive.
The dataset is not copied into this repository; download it separately.
"""

import argparse
import json
import re
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def normalize_review(value):
    value = str(value).lower().strip()
    value = re.sub(r"\s+", " ", value)
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="tripadvisor_hotel_reviews.csv")
    parser.add_argument("--test-size", type=float, default=0.20)
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(
            "Dataset file not found: " + str(data_path) +
            ". Download the TripAdvisor Hotel Reviews CSV and place it in the project root."
        )

    df = pd.read_csv(data_path)
    review_col = next((c for c in df.columns if c.strip().lower() in {"review", "text"}), None)
    rating_col = next((c for c in df.columns if c.strip().lower() in {"rating", "rating_value", "overall"}), None)
    if review_col is None or rating_col is None:
        raise SystemExit(
            "CSV must contain a review text column (Review or text) and a rating column (Rating or overall). "
            "Found columns: " + ", ".join(map(str, df.columns))
        )

    work = df[[review_col, rating_col]].copy()
    work.columns = ["Review", "Rating"]
    work["Review"] = work["Review"].fillna("").astype(str).str.strip()
    work["Rating"] = pd.to_numeric(work["Rating"], errors="coerce")
    work = work[(work["Review"].str.len() >= 8) & work["Rating"].between(1, 5)].copy()

    def label_rating(rating):
        if rating <= 2:
            return "Negative"
        if rating == 3:
            return "Neutral"
        return "Positive"

    work["Sentiment"] = work["Rating"].apply(label_rating)
    work["normalized_review"] = work["Review"].map(normalize_review)

    # Remove duplicate text with contradictory rating-derived sentiment labels.
    label_counts = work.groupby("normalized_review")["Sentiment"].nunique()
    conflicting = set(label_counts[label_counts > 1].index)
    work = work[~work["normalized_review"].isin(conflicting)]
    work = work.drop_duplicates(subset=["normalized_review"]).reset_index(drop=True)

    class_counts = work["Sentiment"].value_counts()
    required = {"Negative", "Neutral", "Positive"}
    if set(class_counts.index) != required or class_counts.min() < 10:
        raise SystemExit(
            "Not enough examples for all three classes after duplicate cleaning. Counts: " +
            json.dumps(class_counts.to_dict())
        )

    X_train, X_test, y_train, y_test = train_test_split(
        work["Review"],
        work["Sentiment"],
        test_size=args.test_size,
        random_state=42,
        stratify=work["Sentiment"]
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.98,
            max_features=120000,
            sublinear_tf=True
        )),
        ("classifier", LogisticRegression(
            C=4.0,
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ))
    ])

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(
        y_test, predictions,
        labels=["Negative", "Neutral", "Positive"],
        output_dict=True,
        zero_division=0
    )
    matrix = confusion_matrix(
        y_test, predictions,
        labels=["Negative", "Neutral", "Positive"]
    )

    metrics = {
        "source_file": data_path.name,
        "rows_after_cleaning": int(len(work)),
        "unique_reviews": int(work["normalized_review"].nunique()),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "class_counts": {k: int(v) for k, v in class_counts.items()},
        "accuracy": float(accuracy),
        "classification_report": report,
        "confusion_matrix_labels": ["Negative", "Neutral", "Positive"],
        "confusion_matrix": matrix.tolist(),
        "label_definition": {
            "Negative": "ratings 1-2",
            "Neutral": "rating 3",
            "Positive": "ratings 4-5"
        },
        "note": "Labels are derived from star ratings; they are not human-annotated text sentiment."
    }

    joblib.dump(pipeline, "sentiment_model.joblib", compress=3)
    Path("sentiment_model_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    print("Sentiment model training complete.")
    print("Rows after duplicate cleaning:", len(work))
    print("Train rows:", len(X_train), "| Test rows:", len(X_test))
    print("Test accuracy:", round(accuracy * 100, 2), "%")
    print(classification_report(y_test, predictions, zero_division=0))
    print("Saved: sentiment_model.joblib")
    print("Saved: sentiment_model_metrics.json")
    print("Review the held-out test metrics before deploying the model.")


if __name__ == "__main__":
    main()
