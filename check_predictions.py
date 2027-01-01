
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

distilbert = pd.read_csv(BASE_DIR / "distilbert_predictions.csv")
logistic = pd.read_csv(BASE_DIR / "logistic_regression_predictions.csv")

print("DISTILBERT:", distilbert.shape)
print("LOGISTIC REGRESSION:", logistic.shape)

print("\nRequired columns:")
print("DistilBERT:", set(distilbert.columns) == {"Actual", "Predicted"})
print("Logistic:", set(logistic.columns) == {"Actual", "Predicted"})

print("\nSame number of rows:", len(distilbert) == len(logistic))
print("Same actual labels in same order:",
      distilbert["Actual"].equals(logistic["Actual"]))

print("\nValid label values:")
print("DistilBERT:", set(distilbert["Actual"].unique()) <= {0, 1}
      and set(distilbert["Predicted"].unique()) <= {0, 1})
print("Logistic:", set(logistic["Actual"].unique()) <= {0, 1}
      and set(logistic["Predicted"].unique()) <= {0, 1})

print("\nAccuracy:")
print("DistilBERT:",
      (distilbert["Actual"] == distilbert["Predicted"]).mean())
print("Logistic Regression:",
      (logistic["Actual"] == logistic["Predicted"]).mean())
