
def predict_logistic_regression(review):
    from .traditional_model import predict_logistic_regression as predict

    return validate_prediction(predict(review))


def predict_distilbert(review):
    from .transformer_model import predict_distilbert as predict

    return validate_prediction(predict(review))


def validate_prediction(result):
    if not isinstance(result, dict):
        raise ValueError("Prediction must be a dictionary.")

    sentiment = result.get("sentiment")
    confidence = result.get("confidence")

    if sentiment not in ["Positive", "Negative"]:
        raise ValueError("Invalid sentiment value.")

    if not isinstance(confidence, (int, float)):
        raise ValueError("Confidence must be numeric.")

    if not 0 <= confidence <= 1:
        raise ValueError("Confidence must be between 0 and 1.")

    return {
        "sentiment": sentiment,
        "confidence": float(confidence)
    }
