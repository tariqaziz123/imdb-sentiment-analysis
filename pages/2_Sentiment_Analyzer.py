
import streamlit as st

from src.prediction_service import (
    predict_logistic_regression,
    predict_distilbert
)

st.title("💬 Sentiment Analyzer")

st.write(
    "Analyze movie reviews using two NLP models "
    "and compare their predictions."
)

st.divider()

st.subheader("Enter Your Movie Review")

review = st.text_area(
    "Movie Review",
    placeholder="This movie was absolutely fantastic...",
    height=200
)

col1, col2 = st.columns(2)

col1.metric("Characters", len(review))
col2.metric("Words", len(review.split()))

if st.button(
    "🚀 Analyze Sentiment",
    type="primary",
    use_container_width=True
):

    if not review.strip():
        st.warning("Please enter a movie review.")

    else:
        st.subheader("Prediction Results")

        col1, col2 = st.columns(2)

        # Logistic Regression
        with col1:
            st.markdown("### 🧠 Logistic Regression")

            try:
                result = predict_logistic_regression(review)

                st.success(result["sentiment"])
                st.progress(result["confidence"])
                st.caption(
                    f"Confidence: {result['confidence']:.1%}"
                )

            except (ImportError, ModuleNotFoundError, FileNotFoundError):
                st.warning("Model is not integrated yet.")

            except Exception as e:
                st.error(f"Prediction failed: {e}")

        # DistilBERT
        with col2:
            st.markdown("### 🤖 DistilBERT")

            try:
                result = predict_distilbert(review)

                st.success(result["sentiment"])
                st.progress(result["confidence"])
                st.caption(
                    f"Confidence: {result['confidence']:.1%}"
                )

            except (ImportError, ModuleNotFoundError, FileNotFoundError):
                st.warning("Model is not integrated yet.")

            except Exception as e:
                st.error(f"Prediction failed: {e}")

st.divider()

st.caption(
    "Models: TF-IDF + Logistic Regression | DistilBERT"
)
