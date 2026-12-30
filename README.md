# IMDB Sentiment Analysis

## Project Overview
This project classifies IMDB movie reviews as Positive or Negative using TF-IDF and Logistic Regression.

## Model Files
- `tfidf_vectorizer.pkl` – Saved TF-IDF vectorizer.
- `logistic_regression.pkl` – Trained Logistic Regression model.
- `label_encoder.pkl` – Saved label encoder.

## Installation

```bash
pip install -r requirements.txt
```

## Loading the Model

```python
import joblib

tfidf = joblib.load("tfidf_vectorizer.pkl")
model = joblib.load("logistic_regression.pkl")
le = joblib.load("label_encoder.pkl")
```

## Preprocessing

The `preprocessing.py` file contains the text cleaning function used before prediction.

## Prediction

The model predicts whether a movie review is Positive or Negative and returns its estimated confidence score.

## Dataset
IMDB Movie Reviews Dataset (50,000 reviews).
