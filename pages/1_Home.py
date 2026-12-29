
import streamlit as st

st.markdown("""
<style>
    .stApp {
        background-color: #0E1117;
    }

    .hero {
        padding: 45px 35px;
        border-radius: 18px;
        background: linear-gradient(120deg, #172554, #312E81);
        margin-bottom: 30px;
    }

    .hero h1 {
        color: white;
        font-size: 42px;
        margin-bottom: 12px;
    }

    .hero p {
        color: #CBD5E1;
        font-size: 17px;
    }

    .section-title {
        font-size: 25px;
        font-weight: 700;
        margin: 25px 0 15px;
    }

    .feature-card {
        background: #1E293B;
        padding: 22px;
        border-radius: 14px;
        min-height: 150px;
        border: 1px solid #334155;
    }

    .feature-card h3 {
        color: #93C5FD;
    }

    .feature-card p {
        color: #CBD5E1;
        font-size: 14px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <h1>🎬 IMDB Sentiment Analyzer</h1>
    <p>
        Understand movie reviews using Natural Language Processing,
        Machine Learning and Transformer-based models.
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="section-title">Project Overview</div>',
            unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Dataset", "IMDB 50K")

with col2:
    st.metric("Sentiment Classes", "2")

with col3:
    st.metric("ML Models", "2")

st.markdown('<div class="section-title">Our Models</div>',
            unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    <div class="feature-card">
        <h3>🧠 Traditional ML</h3>
        <h4>TF-IDF + Logistic Regression</h4>
        <p>
            Uses word importance and statistical learning
            to classify movie reviews.
        </p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="feature-card">
        <h3>🤖 Transformer Model</h3>
        <h4>DistilBERT</h4>
        <p>
            Uses a pretrained language model to understand
            contextual meaning and sentiment.
        </p>
    </div>
    """, unsafe_allow_html=True)

st.markdown('<div class="section-title">What Can You Do?</div>',
            unsafe_allow_html=True)

st.write("""
- **Sentiment Analyzer:** Enter a movie review and predict its sentiment.
- **Dataset Explorer:** Explore review distributions and word frequencies.
- **Model Comparison:** Compare the performance of both NLP models.
""")

st.info("Select a page from the sidebar to explore the application.")
