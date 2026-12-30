
import streamlit as st

st.set_page_config(
    page_title="IMDB Sentiment Analyzer",
    page_icon="🎬",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
.main {
    background-color: #0E1117;
}

.hero {
    padding: 35px;
    border-radius: 18px;
    background: linear-gradient(120deg, #172554, #312E81, #581C87);
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 42px;
    margin-bottom: 10px;
}

.hero p {
    color: #D1D5DB;
    font-size: 17px;
}

.metric-card {
    background: #1E293B;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #334155;
    text-align: center;
}

.metric-card h2 {
    color: #A78BFA;
    font-size: 30px;
    margin-bottom: 5px;
}

.metric-card p {
    color: #CBD5E1;
    margin: 0;
}

.model-card {
    background: #1E293B;
    padding: 24px;
    border-radius: 14px;
    border: 1px solid #334155;
    min-height: 190px;
}

.model-card h3 {
    color: #C4B5FD;
}

.model-card p {
    color: #CBD5E1;
    line-height: 1.6;
}

.section-title {
    color: #F8FAFC;
    font-size: 25px;
    font-weight: 700;
    margin-top: 25px;
}
</style>
""", unsafe_allow_html=True)

# Hero section
st.markdown("""
<div class="hero">
    <h1>🎬 IMDB Sentiment Analyzer</h1>
    <p>
        Understand movie reviews using Natural Language Processing
        and Artificial Intelligence.
    </p>
    <p>
        Explore reviews, analyze sentiment, and compare traditional
        machine learning with transformer-based models.
    </p>
</div>
""", unsafe_allow_html=True)

# Metrics
st.markdown('<div class="section-title">Project Overview</div>',
            unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="metric-card">
        <h2>50K</h2>
        <p>Movie Reviews</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="metric-card">
        <h2>2</h2>
        <p>Sentiment Classes</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="metric-card">
        <h2>2</h2>
        <p>ML Models</p>
    </div>
    """, unsafe_allow_html=True)

# Models
st.markdown('<div class="section-title">Our Models</div>',
            unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    <div class="model-card">
        <h3>🧠 Logistic Regression</h3>
        <p>
            A traditional machine learning classifier using
            TF-IDF vectorization to identify positive and
            negative movie reviews.
        </p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="model-card">
        <h3>🤖 DistilBERT</h3>
        <p>
            A pretrained transformer model that understands
            contextual relationships in text to predict
            movie review sentiment.
        </p>
    </div>
    """, unsafe_allow_html=True)

# Features
st.markdown('<div class="section-title">Explore the Application</div>',
            unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    st.info("💬 **Sentiment Analyzer**\n\nEnter a movie review and predict its sentiment.")

    st.info("📊 **Dataset Explorer**\n\nExplore sentiment distribution and review statistics.")

with col2:
    st.info("📈 **Model Comparison**\n\nCompare performance metrics across both models.")

    st.info("🔬 **NLP Pipeline**\n\nExplore text preprocessing and sentiment classification.")
