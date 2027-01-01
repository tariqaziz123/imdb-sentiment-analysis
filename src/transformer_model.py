
from pathlib import Path
from functools import lru_cache

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


# Project model path
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "distilbert_model"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


@lru_cache(maxsize=1)
def load_distilbert():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"DistilBERT model not found: {MODEL_PATH}"
        )

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_PATH),
        local_files_only=True
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL_PATH),
        local_files_only=True
    )

    model.to(DEVICE)
    model.eval()

    return tokenizer, model


def predict_distilbert(review):

    if not isinstance(review, str) or not review.strip():
        raise ValueError("Please enter a valid review.")

    tokenizer, model = load_distilbert()

    inputs = tokenizer(
        review,
        return_tensors="pt",
        truncation=True,
        max_length=256,
        padding=True
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.inference_mode():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )[0]

    predicted_id = int(torch.argmax(probabilities).item())

    sentiment = model.config.id2label[predicted_id]

    confidence = float(probabilities[predicted_id].item())

    return {
        "sentiment": sentiment,
        "confidence": confidence
    }
