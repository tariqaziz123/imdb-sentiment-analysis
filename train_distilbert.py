
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)

from torch.utils.data import Dataset


# --------------------------------------------------
# 1. PROJECT PATHS AND SETTINGS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "data" / "IMDB_Dataset.csv"
MODEL_PATH = BASE_DIR / "models" / "distilbert_model"
OUTPUT_DIR = BASE_DIR / "training_output"

MODEL_NAME = "distilbert-base-uncased"

SAMPLE_SIZE = 2000
MAX_LENGTH = 256
RANDOM_STATE = 42

print("Device:", "CUDA" if torch.cuda.is_available() else "CPU")


# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

print("\nLoading IMDB dataset...")

df = pd.read_csv(DATASET_PATH)

df["label"] = (
    df["sentiment"]
    .str.lower()
    .map({"negative": 0, "positive": 1})
)

df = df.dropna(subset=["review", "label"])

df = df.sample(
    n=min(SAMPLE_SIZE, len(df)),
    random_state=RANDOM_STATE
).reset_index(drop=True)

texts = df["review"].astype(str)
labels = df["label"].astype(int)

print("Sample size:", len(df))


# --------------------------------------------------
# 3. TRAIN / VALIDATION / TEST SPLIT
# --------------------------------------------------

X_train, X_temp, y_train, y_temp = train_test_split(
    texts,
    labels,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=labels
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=y_temp
)

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))


# --------------------------------------------------
# 4. LOAD TOKENIZER
# --------------------------------------------------

print("\nLoading DistilBERT tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


# --------------------------------------------------
# 5. CREATE PYTORCH DATASET
# --------------------------------------------------

class IMDBDataset(Dataset):

    def __init__(self, texts, labels):

        self.encodings = tokenizer(
            texts.tolist(),
            truncation=True,
            max_length=MAX_LENGTH
        )

        self.labels = labels.tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):

        item = {
            key: torch.tensor(value[index])
            for key, value in self.encodings.items()
        }

        item["labels"] = torch.tensor(
            self.labels[index],
            dtype=torch.long
        )

        return item


train_dataset = IMDBDataset(X_train, y_train)
val_dataset = IMDBDataset(X_val, y_val)
test_dataset = IMDBDataset(X_test, y_test)


# --------------------------------------------------
# 6. LOAD DISTILBERT MODEL
# --------------------------------------------------

print("\nLoading DistilBERT model...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    id2label={
        0: "Negative",
        1: "Positive"
    },
    label2id={
        "Negative": 0,
        "Positive": 1
    }
)


# --------------------------------------------------
# 7. TRAINING CONFIGURATION
# --------------------------------------------------

training_args = TrainingArguments(
    output_dir=str(OUTPUT_DIR),

    num_train_epochs=2,

    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,

    learning_rate=2e-5,
    weight_decay=0.01,

    eval_strategy="epoch",
    save_strategy="epoch",

    logging_steps=25,

    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",

    report_to="none",

    fp16=False,

    seed=RANDOM_STATE
)


data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer
)


# --------------------------------------------------
# 8. EVALUATION METRICS
# --------------------------------------------------

def compute_metrics(eval_pred):

    logits, actual = eval_pred

    predictions = np.argmax(logits, axis=1)

    return {
        "accuracy": accuracy_score(actual, predictions),
        "precision": precision_score(
            actual, predictions, zero_division=0
        ),
        "recall": recall_score(
            actual, predictions, zero_division=0
        ),
        "f1": f1_score(
            actual, predictions, zero_division=0
        )
    }


# --------------------------------------------------
# 9. TRAIN MODEL
# --------------------------------------------------

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=data_collator,
    compute_metrics=compute_metrics
)

print("\nStarting DistilBERT training...")

trainer.train()


# --------------------------------------------------
# 10. FINAL TEST EVALUATION
# --------------------------------------------------

print("\nEvaluating on unseen test data...")

predictions = trainer.predict(test_dataset)

predicted_labels = np.argmax(
    predictions.predictions,
    axis=1
)

actual_labels = y_test.to_numpy()

accuracy = accuracy_score(actual_labels, predicted_labels)
precision = precision_score(
    actual_labels, predicted_labels, zero_division=0
)
recall = recall_score(
    actual_labels, predicted_labels, zero_division=0
)
f1 = f1_score(
    actual_labels, predicted_labels, zero_division=0
)

print("\nFINAL TEST RESULTS")
print("------------------")
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))

print("\nClassification Report:")

print(
    classification_report(
        actual_labels,
        predicted_labels,
        target_names=["Negative", "Positive"],
        zero_division=0
    )
)


# --------------------------------------------------
# 11. SAVE TEST PREDICTIONS
# --------------------------------------------------

results = pd.DataFrame({
    "Actual": actual_labels,
    "Predicted": predicted_labels
})

results.to_csv(
    BASE_DIR / "distilbert_predictions_new.csv",
    index=False
)


# --------------------------------------------------
# 12. SAVE CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(
    actual_labels,
    predicted_labels,
    labels=[0, 1]
)

print("\nConfusion Matrix:")
print(cm)


# --------------------------------------------------
# 13. SAVE MODEL AND TOKENIZER
# --------------------------------------------------

MODEL_PATH.mkdir(parents=True, exist_ok=True)

trainer.save_model(str(MODEL_PATH))
tokenizer.save_pretrained(str(MODEL_PATH))

print("\nDistilBERT model saved successfully!")
print("Model location:", MODEL_PATH)
print("Predictions saved:", BASE_DIR / "distilbert_predictions_new.csv")
