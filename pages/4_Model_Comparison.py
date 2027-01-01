
import streamlit as st
import pandas as pd
import plotly.express as px

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# --------------------------------------------------
# 1. Page configuration
# --------------------------------------------------

st.title("📊 Model Comparison")

st.write(
    "Compare TF-IDF + Logistic Regression and "
    "DistilBERT using the same test dataset."
)

st.divider()


# --------------------------------------------------
# 2. Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DISTILBERT_PATH = BASE_DIR / "distilbert_predictions_new.csv"
LOGISTIC_PATH = BASE_DIR / "logistic_regression_predictions_new.csv"


# --------------------------------------------------
# 3. Load prediction files
# --------------------------------------------------

@st.cache_data
def load_predictions(path):
    return pd.read_csv(path)


try:
    distilbert_df = load_predictions(DISTILBERT_PATH)
    logistic_df = load_predictions(LOGISTIC_PATH)

except FileNotFoundError as error:
    st.error(f"Prediction file not found: {error}")
    st.stop()

except Exception as error:
    st.error(f"Error loading prediction files: {error}")
    st.stop()


# --------------------------------------------------
# 4. Validate prediction data
# --------------------------------------------------

required_columns = {"Actual", "Predicted"}

for name, data in [
    ("DistilBERT", distilbert_df),
    ("Logistic Regression", logistic_df)
]:

    if not required_columns.issubset(data.columns):
        st.error(f"{name} CSV must contain Actual and Predicted columns.")
        st.stop()

    if data.empty or data[list(required_columns)].isnull().any().any():
        st.error(f"{name} CSV contains empty or missing values.")
        st.stop()

    if not data["Actual"].isin([0, 1]).all():
        st.error(f"{name} contains invalid actual labels.")
        st.stop()

    if not data["Predicted"].isin([0, 1]).all():
        st.error(f"{name} contains invalid predicted labels.")
        st.stop()


if not distilbert_df["Actual"].equals(logistic_df["Actual"]):
    st.error(
        "The models do not have identical test labels. "
        "Please check the prediction files."
    )
    st.stop()


if len(distilbert_df) != len(logistic_df):
    st.error("The prediction files have different test sizes.")
    st.stop()


# --------------------------------------------------
# 5. Calculate metrics
# --------------------------------------------------

def calculate_metrics(data):

    actual = data["Actual"]
    predicted = data["Predicted"]

    return {
        "Accuracy": accuracy_score(actual, predicted),
        "Precision": precision_score(
            actual, predicted, zero_division=0
        ),
        "Recall": recall_score(
            actual, predicted, zero_division=0
        ),
        "F1 Score": f1_score(
            actual, predicted, zero_division=0
        )
    }


distilbert_metrics = calculate_metrics(distilbert_df)
logistic_metrics = calculate_metrics(logistic_df)


comparison_df = pd.DataFrame({
    "Logistic Regression": logistic_metrics,
    "DistilBERT": distilbert_metrics
})


# --------------------------------------------------
# 6. Dataset information
# --------------------------------------------------

st.subheader("Test Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Test Reviews", len(distilbert_df))
col2.metric(
    "Negative Reviews",
    int((distilbert_df["Actual"] == 0).sum())
)
col3.metric(
    "Positive Reviews",
    int((distilbert_df["Actual"] == 1).sum())
)

st.success(
    "Both models were evaluated on the same 300 test reviews."
)

st.divider()


# --------------------------------------------------
# 7. Performance metric cards
# --------------------------------------------------

st.subheader("Model Performance")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### 🧠 Logistic Regression")

    st.metric(
        "Accuracy",
        f"{logistic_metrics['Accuracy']:.2%}"
    )

    st.metric(
        "Precision",
        f"{logistic_metrics['Precision']:.2%}"
    )

    st.metric(
        "Recall",
        f"{logistic_metrics['Recall']:.2%}"
    )

    st.metric(
        "F1 Score",
        f"{logistic_metrics['F1 Score']:.2%}"
    )


with col2:
    st.markdown("### 🤖 DistilBERT")

    st.metric(
        "Accuracy",
        f"{distilbert_metrics['Accuracy']:.2%}",
        delta=f"{(distilbert_metrics['Accuracy'] - logistic_metrics['Accuracy']):.2%}"
    )

    st.metric(
        "Precision",
        f"{distilbert_metrics['Precision']:.2%}"
    )

    st.metric(
        "Recall",
        f"{distilbert_metrics['Recall']:.2%}"
    )

    st.metric(
        "F1 Score",
        f"{distilbert_metrics['F1 Score']:.2%}"
    )


st.divider()


# --------------------------------------------------
# 8. Metrics comparison chart
# --------------------------------------------------

st.subheader("Performance Metrics Comparison")

chart_df = comparison_df.reset_index().rename(
    columns={"index": "Metric"}
)

chart_df = chart_df.melt(
    id_vars="Metric",
    var_name="Model",
    value_name="Score"
)

fig = px.bar(
    chart_df,
    x="Metric",
    y="Score",
    color="Model",
    barmode="group",
    text=chart_df["Score"].apply(
        lambda value: f"{value:.1%}"
    ),
    title="Logistic Regression vs DistilBERT",
    range_y=[0, 1]
)

fig.update_traces(textposition="outside")

fig.update_layout(
    yaxis_title="Score",
    xaxis_title="Evaluation Metric",
    legend_title="Model",
    height=450
)

st.plotly_chart(fig, use_container_width=True)


st.divider()


# --------------------------------------------------
# 9. Confusion matrices
# --------------------------------------------------

st.subheader("Confusion Matrix Comparison")

col1, col2 = st.columns(2)

labels = ["Negative", "Positive"]

logistic_cm = confusion_matrix(
    logistic_df["Actual"],
    logistic_df["Predicted"],
    labels=[0, 1]
)

distilbert_cm = confusion_matrix(
    distilbert_df["Actual"],
    distilbert_df["Predicted"],
    labels=[0, 1]
)

with col1:
    st.markdown("### Logistic Regression")

    fig_lr = px.imshow(
        logistic_cm,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Blues",
        labels={
            "x": "Predicted",
            "y": "Actual",
            "color": "Count"
        }
    )

    st.plotly_chart(fig_lr, use_container_width=True)


with col2:
    st.markdown("### DistilBERT")

    fig_bert = px.imshow(
        distilbert_cm,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Greens",
        labels={
            "x": "Predicted",
            "y": "Actual",
            "color": "Count"
        }
    )

    st.plotly_chart(fig_bert, use_container_width=True)


st.caption(
    "Rows represent actual sentiment; columns represent predicted sentiment."
)


st.divider()


# --------------------------------------------------
# 10. Best model and conclusion
# --------------------------------------------------

st.subheader("Model Analysis")

best_model = max(
    comparison_df.columns,
    key=lambda model: comparison_df.loc["Accuracy", model]
)

accuracy_difference = (
    distilbert_metrics["Accuracy"]
    - logistic_metrics["Accuracy"]
)

if best_model == "DistilBERT":
    st.success(
        f"DistilBERT achieved higher accuracy by "
        f"{accuracy_difference:.2%}."
    )
else:
    st.success(
        f"Logistic Regression achieved higher accuracy by "
        f"{abs(accuracy_difference):.2%}."
    )


st.markdown("### Conclusion")

st.write(
    f"""
    Both models were evaluated using the same test dataset of
    {len(distilbert_df)} IMDB movie reviews.

    - **Logistic Regression Accuracy:** {logistic_metrics['Accuracy']:.2%}
    - **DistilBERT Accuracy:** {distilbert_metrics['Accuracy']:.2%}
    - **Best performing model:** {best_model}

    DistilBERT uses contextual language representations from a
    pretrained Transformer model, while Logistic Regression uses
    TF-IDF features and traditional machine learning.

    In this experiment, {best_model} achieved the higher test accuracy.
    """
)


# --------------------------------------------------
# 11. Display detailed metrics
# --------------------------------------------------

with st.expander("View Detailed Metrics Table"):

    display_df = comparison_df.T * 100

    st.dataframe(
        display_df.style.format("{:.2f}%"),
        use_container_width=True
    )


st.caption(
    "IMDB Sentiment Analysis | TF-IDF + Logistic Regression | DistilBERT"
)
