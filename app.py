
import streamlit as st
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# ------------------------------------
# 1. Configuration
# ------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "distilbert_model"

st.set_page_config(
    page_title="IMDB Sentiment Analysis",
    page_icon="🎬",
    layout="centered"
)


# ------------------------------------
# 2. Load trained DistilBERT model
# ------------------------------------

@st.cache_resource
def load_model():

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_PATH)
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL_PATH)
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model.to(device)
    model.eval()

    return tokenizer, model, device


# ------------------------------------
# 3. Predict sentiment
# ------------------------------------

def predict_sentiment(review, tokenizer, model, device):

    inputs = tokenizer(
        review,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )

        prediction = torch.argmax(
            probabilities,
            dim=1
        ).item()

        confidence = probabilities[0][prediction].item()

    sentiment = "Positive" if prediction == 1 else "Negative"

    return sentiment, confidence


# ------------------------------------
# 4. Streamlit UI
# ------------------------------------

st.title("🎬 IMDB Movie Review Sentiment Analysis")

st.write(
    "Enter a movie review below to predict whether "
    "the review is positive or negative."
)

st.divider()

review = st.text_area(
    "Enter your movie review:",
    placeholder="Example: This movie was amazing. "
                "The acting and story were excellent!",
    height=150
)

if st.button("Predict Sentiment", type="primary"):

    if not review.strip():

        st.warning("Please enter a movie review.")

    elif not MODEL_PATH.exists():

        st.error(
            "Trained DistilBERT model not found. "
            "Please run transformer_model.py first."
        )

    else:

        try:

            with st.spinner("Analyzing your review..."):

                tokenizer, model, device = load_model()

                sentiment, confidence = predict_sentiment(
                    review,
                    tokenizer,
                    model,
                    device
                )

            st.subheader("Prediction Result")

            if sentiment == "Positive":

                st.success("😊 Positive Review")

            else:

                st.error("😞 Negative Review")

            st.metric(
                label="Prediction Confidence",
                value=f"{confidence * 100:.2f}%"
            )

            st.progress(confidence)

        except Exception as e:

            st.error(f"Prediction failed: {e}")


st.divider()

st.caption(
    "Powered by Python, Streamlit, PyTorch and DistilBERT"
)

