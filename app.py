
import streamlit as st

st.set_page_config(
    page_title="IMDB Sentiment Analyzer",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Application navigation
home = st.Page(
    "pages/1_Home.py",
    title="Home",
    icon="🏠",
    default=True
)

sentiment = st.Page(
    "pages/2_Sentiment_Analyzer.py",
    title="Sentiment Analyzer",
    icon="💬"
)

explorer = st.Page(
    "pages/3_Dataset_Explorer.py",
    title="Dataset Explorer",
    icon="📊"
)

comparison = st.Page(
    "pages/4_Model_Comparison.py",
    title="Model Comparison",
    icon="📈"
)

navigation = st.navigation(
    [home, sentiment, explorer, comparison],
    position="sidebar"
)

navigation.run()
