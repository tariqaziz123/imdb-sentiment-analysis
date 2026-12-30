
from src.traditional_model import predict_logistic_regression

reviews = [
    "I absolutely loved this movie.",
    "I hated this movie. It was awful.",
    "The acting was good but the story was boring.",
    "This is not a great movie.",
    "I will never watch this movie again."
]

for review in reviews:
    result = predict_logistic_regression(review)

    print("\nReview:", review)
    print("Prediction:", result["sentiment"])
    print("Confidence:", result["confidence"])
