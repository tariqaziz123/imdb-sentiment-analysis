
import streamlit as st

st.title("💬 Movie Review Sentiment Analyzer")

st.write(
    "Enter an IMDB movie review below to predict whether "
    "it expresses a positive or negative sentiment."
)

review = st.text_area(
    "Enter your movie review",
    placeholder="This movie was absolutely amazing...",
    height=200
)

if st.button("Analyze Sentiment", type="primary"):
    if not review.strip():
        st.warning("Please enter a movie review first.")
    else:
        st.info("Model integration is coming soon.")

st.divider()

st.caption(
    "Powered by Logistic Regression (TF-IDF) and DistilBERT."
)
