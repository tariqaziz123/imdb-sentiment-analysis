
import joblib
from pathlib import Path

from src.preprocessing import cleanText

# Locate project models folder
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

# Load trained model files
tfidf = joblib.load(MODEL_DIR / "tfidf_vectorizer.pkl")
model = joblib.load(MODEL_DIR / "logistic_regression.pkl")
label_encoder = joblib.load(MODEL_DIR / "label_encoder.pkl")


def predict_logistic_regression(review):
    cleaned_review = cleanText(review)

    review_vector = tfidf.transform([cleaned_review])

    prediction = model.predict(review_vector)
    probabilities = model.predict_proba(review_vector)[0]

    sentiment = label_encoder.inverse_transform(prediction)[0].capitalize()
    confidence = float(max(probabilities))

    return {
        "sentiment": sentiment,
        "confidence": confidence
    }
