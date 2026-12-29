
import streamlit as st

st.set_page_config(
    page_title="IMDB Sentiment Analyzer",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🎬 IMDB Movie Review Sentiment Analyzer")

st.markdown("""
Welcome to our NLP-based movie review sentiment analysis application.

Analyze movie reviews using two different approaches:
- Traditional Machine Learning (TF-IDF + Logistic Regression)
- Modern NLP (DistilBERT)
""")

st.info("Our application is currently under development.")
