
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("Transformers imports successful!")

# Test TrainingArguments compatibility
args = TrainingArguments(
    output_dir="test_output",
    eval_strategy="epoch",
    report_to="none"
)

print("TrainingArguments compatibility: OK")
