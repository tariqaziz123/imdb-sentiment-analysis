
import pandas as pd

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Dataset path
DATASET_PATH = BASE_DIR / "IMDB_Dataset.csv"

# Load dataset
print("Loading IMDB dataset...")

df = pd.read_csv(DATASET_PATH)

# Clean dataset
df = df.dropna(subset=["review", "sentiment"])

df["sentiment"] = (
    df["sentiment"]
    .str.lower()
    .map({"negative": 0, "positive": 1})
)

df = df.dropna(subset=["sentiment"])

# Use the same sample and split as DistilBERT
df = df.sample(
    n=min(2000, len(df)),
    random_state=42
)

X = df["review"].astype(str)
y = df["sentiment"].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Convert text into numerical features
print("Converting reviews into TF-IDF features...")

vectorizer = TfidfVectorizer(
    max_features=10000,
    stop_words="english"
)

X_train_tfidf = vectorizer.fit_transform(X_train)

X_test_tfidf = vectorizer.transform(X_test)

# Train Logistic Regression
print("Training Logistic Regression model...")

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model.fit(X_train_tfidf, y_train)

# Predict test reviews
y_pred = model.predict(X_test_tfidf)

# Evaluation
print("\nLogistic Regression Results")

print("Accuracy:",
      accuracy_score(y_test, y_pred))

print("Precision:",
      precision_score(y_test, y_pred, zero_division=0))

print("Recall:",
      recall_score(y_test, y_pred, zero_division=0))

print("F1 Score:",
      f1_score(y_test, y_pred, zero_division=0))

# Save predictions
predictions = pd.DataFrame({
    "Actual": y_test.to_numpy(),
    "Predicted": y_pred
})

output_path = BASE_DIR / "logistic_regression_predictions.csv"

predictions.to_csv(
    output_path,
    index=False
)

print("\nPredictions saved successfully!")
print("File location:", output_path)
