import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Load predictions
distilbert = pd.read_csv("distilbert_predictions.csv")

logistic = pd.read_csv(
    "logistic_regression_predictions.csv"
)

# Calculate metrics
def evaluate_model(actual, predicted):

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


# Evaluate DistilBERT
distilbert_metrics = evaluate_model(
    distilbert["Actual"],
    distilbert["Predicted"]
)

# Evaluate Logistic Regression
logistic_metrics = evaluate_model(
    logistic["Actual"],
    logistic["Predicted"]
)

# Comparison table
comparison = pd.DataFrame({
    "DistilBERT": distilbert_metrics,
    "Logistic Regression": logistic_metrics
})

print("\nModel Performance Comparison")
print(comparison)

# Save comparison
comparison.to_csv(
    "evaluation_results.csv"
)

# Confusion Matrix
cm = confusion_matrix(
    distilbert["Actual"],
    distilbert["Predicted"]
)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Negative", "Positive"],
    yticklabels=["Negative", "Positive"]
)

plt.title("DistilBERT Confusion Matrix")
plt.xlabel("Predicted Sentiment")
plt.ylabel("Actual Sentiment")

plt.savefig("confusion_matrix.png")
plt.savefig("model_comparison.png", dpi=300, bbox_inches="tight")
plt.close()

print("Model comparison graph saved successfully!")


# Model comparison graph
comparison.T.plot(
    kind="bar",
    figsize=(9, 5)
)

plt.title("DistilBERT vs Logistic Regression")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(loc="lower right")

plt.tight_layout()
plt.savefig("model_comparison.png")
plt.show()

print("Model comparison completed!")
