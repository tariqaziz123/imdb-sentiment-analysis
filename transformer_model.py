
from pathlib import Path
import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)

from torch.utils.data import Dataset


# ------------------------------------------------
# 1. Project paths
# ------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "IMDB_Dataset.csv"
MODEL_PATH = BASE_DIR / "distilbert_model"
OUTPUT_CSV = BASE_DIR / "distilbert_predictions.csv"


# ------------------------------------------------
# 2. Load IMDB dataset
# ------------------------------------------------

print("Loading IMDB dataset...")

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}"
    )

df = pd.read_csv(DATASET_PATH)

df = df.dropna(subset=["review", "sentiment"])

df["label"] = df["sentiment"].str.lower().map({
    "negative": 0,
    "positive": 1
})

df = df.dropna(subset=["label"])

# Use a smaller dataset for faster training
df = df.sample(
    n=min(2000, len(df)),
    random_state=42
).reset_index(drop=True)

X = df["review"].astype(str)
y = df["label"].astype(int)


# ------------------------------------------------
# 3. Split dataset
# ------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# ------------------------------------------------
# 4. Load pretrained DistilBERT
# ------------------------------------------------

MODEL_NAME = "distilbert-base-uncased"

print("Loading DistilBERT tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


# ------------------------------------------------
# 5. Tokenize reviews
# ------------------------------------------------

class IMDBDataset(Dataset):

    def __init__(self, texts, labels):
        self.encodings = tokenizer(
            texts.tolist(),
            truncation=True,
            max_length=256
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
test_dataset = IMDBDataset(X_test, y_test)


# ------------------------------------------------
# 6. Load classification model
# ------------------------------------------------

print("Loading DistilBERT model...")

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


# ------------------------------------------------
# 7. Training configuration
# ------------------------------------------------

training_args = TrainingArguments(
    output_dir=str(BASE_DIR / "training_output"),
    num_train_epochs=2,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_steps=25,
    report_to="none",
    fp16=torch.cuda.is_available()
)


# ------------------------------------------------
# 8. Train DistilBERT
# ------------------------------------------------

data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    data_collator=data_collator
)

print("Starting DistilBERT training...")

trainer.train()


# ------------------------------------------------
# 9. Predict test reviews
# ------------------------------------------------

print("Generating predictions...")

predictions = trainer.predict(test_dataset)

predicted_labels = predictions.predictions.argmax(axis=1)

actual_labels = y_test.to_numpy()


# ------------------------------------------------
# 10. Save predictions to CSV
# ------------------------------------------------

results = pd.DataFrame({
    "Actual": actual_labels,
    "Predicted": predicted_labels
})

results.to_csv(
    OUTPUT_CSV,
    index=False
)

print("\nPredictions saved successfully!")
print("CSV location:", OUTPUT_CSV)


# ------------------------------------------------
# 11. Display evaluation metrics
# ------------------------------------------------

accuracy = accuracy_score(
    actual_labels,
    predicted_labels
)

print("\nDistilBERT Accuracy:", accuracy)

print("\nClassification Report:")

print(
    classification_report(
        actual_labels,
        predicted_labels,
        target_names=["Negative", "Positive"]
    )
)


# ------------------------------------------------
# 12. Save trained model
# ------------------------------------------------

trainer.save_model(str(MODEL_PATH))
tokenizer.save_pretrained(str(MODEL_PATH))

print("\nModel saved successfully!")
print("Training completed!")
