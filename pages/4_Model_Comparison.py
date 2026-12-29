
import streamlit as st
import pandas as pd
import plotly.express as px

st.title("📈 Model Comparison")

st.write(
    "Compare traditional machine learning with "
    "a modern transformer-based model."
)

# Temporary demonstration metrics.
# Replace these with actual evaluation results from teammates.

comparison_data = pd.DataFrame({
    "Model": ["Logistic Regression", "DistilBERT"],
    "Accuracy": [0.88, 0.93],
    "Precision": [0.87, 0.93],
    "Recall": [0.89, 0.93],
    "F1 Score": [0.88, 0.93]
})

st.info(
    "These are demonstration values only. "
    "Actual model evaluation metrics will be added later."
)

st.subheader("Performance Metrics")

st.dataframe(
    comparison_data.style.format({
        "Accuracy": "{:.2%}",
        "Precision": "{:.2%}",
        "Recall": "{:.2%}",
        "F1 Score": "{:.2%}"
    }),
    use_container_width=True,
    hide_index=True
)

st.divider()

st.subheader("Model Performance Visualization")

chart_data = comparison_data.melt(
    id_vars="Model",
    var_name="Metric",
    value_name="Score"
)

fig = px.bar(
    chart_data,
    x="Metric",
    y="Score",
    color="Model",
    barmode="group",
    text_auto=".1%",
    title="Performance Comparison"
)

fig.update_layout(yaxis_tickformat=".0%")

st.plotly_chart(fig, use_container_width=True)

st.divider()

st.subheader("Model Insights")

st.markdown("""
- **Logistic Regression:** A traditional machine learning
  approach using TF-IDF features.
- **DistilBERT:** A pretrained transformer model capable
  of understanding contextual meaning.
- **Final conclusion:** Will be updated after comparing
  actual evaluation results.
""")
