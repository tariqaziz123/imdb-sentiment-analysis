
import streamlit as st
import pandas as pd
import plotly.express as px

st.title("📊 IMDB Dataset Explorer")

st.write(
    "Explore the IMDB movie review dataset, "
    "sentiment distribution, and review statistics."
)

uploaded_file = st.file_uploader(
    "Upload IMDB Dataset CSV",
    type=["csv"]
)

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)

        required_columns = {"review", "sentiment"}

        if not required_columns.issubset(df.columns):
            st.error(
                "Dataset must contain 'review' and "
                "'sentiment' columns."
            )
        else:
            df["review_length"] = df["review"].fillna("").astype(str).apply(len)

            st.success("Dataset loaded successfully!")

            # Dataset overview
            st.subheader("Dataset Overview")

            col1, col2, col3 = st.columns(3)

            col1.metric("Total Reviews", f"{len(df):,}")
            col2.metric(
                "Positive Reviews",
                f"{(df['sentiment'].str.lower() == 'positive').sum():,}"
            )
            col3.metric(
                "Negative Reviews",
                f"{(df['sentiment'].str.lower() == 'negative').sum():,}"
            )

            st.divider()

            # Sentiment distribution
            st.subheader("Sentiment Distribution")

            sentiment_counts = (
                df["sentiment"].str.capitalize().value_counts()
                .reset_index()
            )
            sentiment_counts.columns = ["Sentiment", "Count"]

            fig = px.pie(
                sentiment_counts,
                names="Sentiment",
                values="Count",
                hole=0.4,
                title="Positive vs Negative Reviews"
            )

            st.plotly_chart(fig, use_container_width=True)

            # Review length analysis
            st.subheader("Review Length Analysis")

            col1, col2 = st.columns(2)

            col1.metric(
                "Average Review Length",
                f"{df['review_length'].mean():.0f} characters"
            )

            col2.metric(
                "Longest Review",
                f"{df['review_length'].max():,} characters"
            )

            fig = px.histogram(
                df,
                x="review_length",
                color="sentiment",
                nbins=40,
                title="Distribution of Review Lengths",
                labels={"review_length": "Review Length (characters)"}
            )

            st.plotly_chart(fig, use_container_width=True)

            # Sample reviews
            st.subheader("Sample Reviews")

            st.dataframe(
                df[["review", "sentiment"]].head(10),
                use_container_width=True
            )

    except Exception as e:
        st.error(f"Unable to read dataset: {e}")

else:
    st.info("Upload the IMDB Dataset CSV file to explore the data.")
