
import streamlit as st

st.title("💬 Sentiment Analyzer")

st.write(
    "Analyze an IMDB movie review using Natural Language Processing."
)

st.markdown("---")

# Review input
st.subheader("Enter Your Movie Review")

review = st.text_area(
    "Review",
    placeholder="Example: This movie was absolutely fantastic. "
                "The acting, story, and direction were amazing!",
    height=200,
    label_visibility="collapsed"
)

# Review statistics
col1, col2 = st.columns(2)

col1.metric("Characters", len(review))
col2.metric("Words", len(review.split()))

st.markdown("---")

if st.button("🚀 Analyze Sentiment", type="primary",
             use_container_width=True):

    if not review.strip():
        st.warning("Please enter a movie review first.")

    else:
        st.success("Review submitted successfully!")

        # Temporary demonstration predictions
        # Replace these with actual model predictions later.

        st.subheader("Prediction Results")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### 🧠 Logistic Regression")

            st.markdown(
                "<h2 style='color:#22C55E;'>Positive</h2>",
                unsafe_allow_html=True
            )

            st.progress(0.88)
            st.caption("Confidence: 88%")

        with col2:
            st.markdown("### 🤖 DistilBERT")

            st.markdown(
                "<h2 style='color:#22C55E;'>Positive</h2>",
                unsafe_allow_html=True
            )

            st.progress(0.94)
            st.caption("Confidence: 94%")

        st.info(
            "These are demonstration predictions, not actual model outputs."
        )

else:
    st.info(
        "Enter a movie review and click Analyze Sentiment to see results."
    )

st.markdown("---")

st.caption(
    "Models: TF-IDF + Logistic Regression | Hugging Face DistilBERT"
)
