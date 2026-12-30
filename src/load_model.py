import joblib

# Load saved TF-IDF vectorizer
tfidf = joblib.load("tfidf_vectorizer.pkl")

# Load trained Logistic Regression model
model = joblib.load("logistic_regression.pkl")

# Load label encoder
le = joblib.load("label_encoder.pkl")

print("Model loaded successfully!")
