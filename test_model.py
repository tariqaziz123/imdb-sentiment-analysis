
from src.prediction_service import (
    predict_logistic_regression,
    predict_distilbert
)

reviews = [
    "This movie was absolutely fantastic. I loved every minute.",
    "This movie was terrible. The acting was awful and boring.",
    "The movie was okay, but the story was predictable.",
    "I did not enjoy this movie at all."
]

for review in reviews:

    print("\n" + "=" * 70)
    print("Review:", review)

    # Logistic Regression
    try:
        lr_result = predict_logistic_regression(review)

        print("\nLogistic Regression:")
        print("Sentiment:", lr_result["sentiment"])
        print(f"Confidence: {lr_result['confidence']:.2%}")

    except Exception as error:
        print("\nLogistic Regression Error:", error)

    # DistilBERT
    try:
        bert_result = predict_distilbert(review)

        print("\nDistilBERT:")
        print("Sentiment:", bert_result["sentiment"])
        print(f"Confidence: {bert_result['confidence']:.2%}")

    except Exception as error:
        print("\nDistilBERT Error:", error)
