
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

st.title("📈 Model Performance Comparison")

st.write(
    "Evaluate and compare traditional machine learning "
    "with transformer-based sentiment classification."
)

st.divider()

# --------------------------------------------------
# MODEL RESULTS
# Replace these demonstration values with actual
# evaluation results provided by Person 1 and Person 2.
# --------------------------------------------------

model_results = {
    "Logistic Regression": {
        "Accuracy": 0.88,
        "Precision": 0.87,
        "Recall": 0.89,
        "F1 Score": 0.88,
        "Confusion Matrix": [[11000, 1500], [1000, 11500]]
    },
    "DistilBERT": {
        "Accuracy": 0.93,
        "Precision": 0.93,
        "Recall": 0.93,
        "F1 Score": 0.93,
        "Confusion Matrix": [[11700, 800], [950, 11550]]
    }
}

st.warning(
    "Demonstration results only — these are not actual model "
    "evaluation scores. Replace them with your team's results."
)

# --------------------------------------------------
# BEST MODEL
# --------------------------------------------------

best_model = max(
    model_results,
    key=lambda model: model_results[model]["Accuracy"]
)

st.subheader("🏆 Best Performing Model")

st.success(
    f"{best_model} currently has the highest demonstration accuracy "
    f"({model_results[best_model]['Accuracy']:.0%})."
)

# --------------------------------------------------
# METRIC CARDS
# --------------------------------------------------

st.subheader("📊 Performance Metrics")

for model_name, metrics in model_results.items():

    st.markdown(f"### {model_name}")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", f"{metrics['Accuracy']:.1%}")
    col2.metric("Precision", f"{metrics['Precision']:.1%}")
    col3.metric("Recall", f"{metrics['Recall']:.1%}")
    col4.metric("F1 Score", f"{metrics['F1 Score']:.1%}")

st.divider()

# --------------------------------------------------
# PERFORMANCE CHART
# --------------------------------------------------

st.subheader("📈 Model Performance Visualization")

comparison_data = []

for model_name, metrics in model_results.items():

    for metric_name in ["Accuracy", "Precision", "Recall", "F1 Score"]:

        comparison_data.append({
            "Model": model_name,
            "Metric": metric_name,
            "Score": metrics[metric_name]
        })

chart_df = pd.DataFrame(comparison_data)

fig = px.bar(
    chart_df,
    x="Metric",
    y="Score",
    color="Model",
    barmode="group",
    text=chart_df["Score"].apply(lambda x: f"{x:.1%}"),
    title="Performance Metrics Comparison"
)

fig.update_layout(
    yaxis=dict(
        tickformat=".0%",
        range=[0, 1]
    ),
    legend_title="Models",
    template="plotly_dark"
)

st.plotly_chart(fig, use_container_width=True)

st.divider()

# --------------------------------------------------
# CONFUSION MATRICES
# --------------------------------------------------

st.subheader("🔍 Confusion Matrix Comparison")

st.caption(
    "Rows represent actual sentiment; columns represent predicted sentiment."
)

col1, col2 = st.columns(2)

for column, model_name in [
    (col1, "Logistic Regression"),
    (col2, "DistilBERT")
]:

    with column:

        st.markdown(f"#### {model_name}")

        matrix = model_results[model_name]["Confusion Matrix"]

        fig = go.Figure(
            data=go.Heatmap(
                z=matrix,
                x=["Predicted Negative", "Predicted Positive"],
                y=["Actual Negative", "Actual Positive"],
                text=matrix,
                texttemplate="%{text}",
                colorscale="Blues",
                showscale=False
            )
        )

        fig.update_layout(
            template="plotly_dark",
            height=350,
            margin=dict(l=10, r=10, t=20, b=10)
        )

        st.plotly_chart(fig, use_container_width=True)

st.divider()

# --------------------------------------------------
# MODEL INSIGHTS
# --------------------------------------------------

st.subheader("🧠 Model Insights")

st.markdown("""
**Logistic Regression**
- Traditional machine learning classifier.
- Uses TF-IDF to convert text into numerical features.
- Lightweight and relatively fast to train and predict.

**DistilBERT**
- Pretrained transformer-based language model.
- Uses contextual information to understand text.
- Can capture relationships between words more effectively.

**Final Conclusion**

The final comparison and conclusion will be updated after
both models have been evaluated on the same test dataset.
""")
