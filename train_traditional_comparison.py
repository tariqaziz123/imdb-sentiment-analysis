
from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from src.preprocessing import cleanText


# --------------------------------------------------
# 1. Project paths and configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "data" / "IMDB_Dataset.csv"
PREDICTIONS_PATH = BASE_DIR / "logistic_regression_predictions_new.csv"
METRICS_PATH = BASE_DIR / "logistic_regression_metrics_new.csv"

SAMPLE_SIZE = 2000
RANDOM_STATE = 42


# --------------------------------------------------
# 2. Load dataset
# --------------------------------------------------

print("Loading IMDB dataset...")

df = pd.read_csv(DATASET_PATH)

df = df[["review", "sentiment"]].dropna()

df["sentiment"] = df["sentiment"].str.strip().str.lower()

df = df[df["sentiment"].isin(["positive", "negative"])]

# Use the exact same sample as DistilBERT
df = df.sample(
    n=SAMPLE_SIZE,
    random_state=RANDOM_STATE
).reset_index(drop=True)

print("Dataset sample:", df.shape)


# --------------------------------------------------
# 3. Prepare features and labels
# --------------------------------------------------

X = df["review"].astype(str).apply(cleanText)

# Negative = 0, Positive = 1
y = df["sentiment"].map({
    "negative": 0,
    "positive": 1
})

# First split: 70% training, 30% temporary
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=y
)

# Second split: 15% validation, 15% testing
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=y_temp
)

print("\nDataset split:")
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))


# --------------------------------------------------
# 4. TF-IDF vectorization
# --------------------------------------------------

print("\nApplying TF-IDF...")

vectorizer = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2),
    min_df=2
)

# Fit ONLY on training data to prevent data leakage
X_train_tfidf = vectorizer.fit_transform(X_train)

X_val_tfidf = vectorizer.transform(X_val)
X_test_tfidf = vectorizer.transform(X_test)

print("TF-IDF vocabulary size:", len(vectorizer.vocabulary_))


# --------------------------------------------------
# 5. Train Logistic Regression
# --------------------------------------------------

print("\nTraining Logistic Regression...")

model = LogisticRegression(
    max_iter=1000,
    random_state=RANDOM_STATE
)

model.fit(X_train_tfidf, y_train)

print("Training completed!")


# --------------------------------------------------
# 6. Evaluate on the same test set
# --------------------------------------------------

print("\nEvaluating model...")

predictions = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, predictions)
precision = precision_score(
    y_test, predictions, zero_division=0
)
recall = recall_score(
    y_test, predictions, zero_division=0
)
f1 = f1_score(
    y_test, predictions, zero_division=0
)

print("\n" + "=" * 55)
print("LOGISTIC REGRESSION - TEST RESULTS")
print("=" * 55)

print(f"Accuracy:  {accuracy:.4f} ({accuracy:.2%})")
print(f"Precision: {precision:.4f} ({precision:.2%})")
print(f"Recall:    {recall:.4f} ({recall:.2%})")
print(f"F1 Score:  {f1:.4f} ({f1:.2%})")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        target_names=["Negative", "Positive"]
    )
)

print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))


# --------------------------------------------------
# 7. Save predictions
# --------------------------------------------------

results = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": predictions
})

results.to_csv(PREDICTIONS_PATH, index=False)

print("\nPredictions saved to:")
print(PREDICTIONS_PATH)


# --------------------------------------------------
# 8. Save evaluation metrics
# --------------------------------------------------

metrics = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1 Score"],
    "Logistic Regression": [
        accuracy,
        precision,
        recall,
        f1
    ]
})

metrics.to_csv(METRICS_PATH, index=False)

print("\nMetrics saved to:")
print(METRICS_PATH)

print("\nLogistic Regression comparison baseline completed!")
