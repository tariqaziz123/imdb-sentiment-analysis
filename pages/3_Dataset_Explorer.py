
import streamlit as st
import pandas as pd
import plotly.express as px
import re
from collections import Counter

st.title("📊 IMDB Dataset Explorer")

st.write("Explore the IMDB dataset through interactive NLP visualizations.")

uploaded_file = st.file_uploader(
    "Upload IMDB Dataset CSV",
    type=["csv"]
)

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "to", "of",
    "and", "in", "it", "this", "that", "for", "on", "with",
    "as", "but", "i", "you", "he", "she", "they", "we", "my",
    "me", "his", "her", "them", "our", "your", "at", "be",
    "have", "has", "had", "not", "very", "so", "if", "from",
    "by", "or", "about", "what", "when", "who", "which",
    "all", "one", "out", "up", "just", "there", "their"
}

def get_frequent_words(texts, top_n=15):
    words = []

    for text in texts:
        cleaned = re.sub(r"[^a-zA-Z\s]", "", str(text).lower())
        words.extend(
            word for word in cleaned.split()
            if word not in STOPWORDS and len(word) > 2
        )

    return Counter(words).most_common(top_n)


if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)

        if not {"review", "sentiment"}.issubset(df.columns):
            st.error("Dataset must contain review and sentiment columns.")

        else:
            df = df.dropna(subset=["review", "sentiment"]).copy()
            df["sentiment"] = df["sentiment"].astype(str).str.lower()
            df["review"] = df["review"].astype(str)
            df["review_length"] = df["review"].str.len()

            st.success("Dataset loaded successfully!")

            # Overview
            st.subheader("📌 Dataset Overview")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Total Reviews", f"{len(df):,}")
            col2.metric(
                "Positive",
                f"{(df['sentiment'] == 'positive').sum():,}"
            )
            col3.metric(
                "Negative",
                f"{(df['sentiment'] == 'negative').sum():,}"
            )
            col4.metric(
                "Average Length",
                f"{df['review_length'].mean():.0f} chars"
            )

            st.divider()

            # Sentiment distribution
            st.subheader("📊 Sentiment Distribution")

            sentiment_counts = (
                df["sentiment"].value_counts()
                .rename_axis("Sentiment")
                .reset_index(name="Count")
            )

            fig = px.pie(
                sentiment_counts,
                names="Sentiment",
                values="Count",
                hole=0.45,
                title="Positive vs Negative Reviews"
            )

            st.plotly_chart(fig, use_container_width=True)

            st.divider()

            # Review length
            st.subheader("📝 Review Length Analysis")

            fig = px.box(
                df,
                x="sentiment",
                y="review_length",
                color="sentiment",
                title="Review Length by Sentiment",
                labels={
                    "sentiment": "Sentiment",
                    "review_length": "Characters"
                }
            )

            st.plotly_chart(fig, use_container_width=True)

            st.divider()

            # Frequent words
            st.subheader("🔤 Most Frequent Words")

            positive_reviews = df.loc[
                df["sentiment"] == "positive", "review"
            ]

            negative_reviews = df.loc[
                df["sentiment"] == "negative", "review"
            ]

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("#### 🟢 Positive Reviews")

                positive_words = get_frequent_words(positive_reviews)

                if positive_words:
                    positive_df = pd.DataFrame(
                        positive_words,
                        columns=["Word", "Frequency"]
                    )

                    fig = px.bar(
                        positive_df,
                        x="Frequency",
                        y="Word",
                        orientation="h",
                        title="Top Positive Review Words"
                    )

                    fig.update_layout(yaxis={"categoryorder": "total ascending"})
                    st.plotly_chart(fig, use_container_width=True)

            with col2:
                st.markdown("#### 🔴 Negative Reviews")

                negative_words = get_frequent_words(negative_reviews)

                if negative_words:
                    negative_df = pd.DataFrame(
                        negative_words,
                        columns=["Word", "Frequency"]
                    )

                    fig = px.bar(
                        negative_df,
                        x="Frequency",
                        y="Word",
                        orientation="h",
                        title="Top Negative Review Words"
                    )

                    fig.update_layout(yaxis={"categoryorder": "total ascending"})
                    st.plotly_chart(fig, use_container_width=True)

            st.divider()

            # Sample reviews
            st.subheader("🎬 Sample Reviews")

            selected_sentiment = st.selectbox(
                "Filter by sentiment",
                ["All", "Positive", "Negative"]
            )

            filtered_df = df.copy()

            if selected_sentiment != "All":
                filtered_df = filtered_df[
                    filtered_df["sentiment"] == selected_sentiment.lower()
                ]

            st.dataframe(
                filtered_df[["review", "sentiment"]].head(10),
                use_container_width=True,
                hide_index=True
            )

    except Exception as e:
        st.error(f"Unable to process dataset: {e}")

else:
    st.info("Upload the IMDB Dataset CSV to explore the data.")
