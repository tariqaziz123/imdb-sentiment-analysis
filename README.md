# 🎬 IMDB Sentiment Analysis

An NLP-based sentiment analysis application that classifies IMDB movie reviews as **Positive** or **Negative** using traditional machine learning and transformer-based deep learning.

This project compares **TF-IDF + Logistic Regression** with **DistilBERT** and provides an interactive Streamlit dashboard for sentiment prediction, dataset exploration, and model evaluation.

## 🚀 Project Overview

The project explores two approaches to Natural Language Processing:

1. **Traditional Machine Learning:** TF-IDF feature extraction with Logistic Regression.
2. **Transformer-Based Deep Learning:** Fine-tuned DistilBERT using Hugging Face Transformers.

Both models are evaluated on the same test dataset to provide a fair performance comparison.

## ✨ Features

- Interactive Streamlit dashboard.
- IMDB dataset exploration and visualization.
- Text preprocessing and cleaning.
- Sentiment prediction using Logistic Regression.
- Sentiment prediction using fine-tuned DistilBERT.
- Prediction confidence scores.
- Model performance comparison.
- Accuracy, precision, recall, and F1-score evaluation.
- Confusion matrix visualization.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| NLP | NLTK |
| Traditional ML | Scikit-learn, TF-IDF, Logistic Regression |
| Deep Learning | PyTorch, Transformers, DistilBERT |
| Visualization | Matplotlib, Seaborn, Plotly |
| Web Application | Streamlit |
| Model Persistence | Joblib |

## 📂 Project Structure

```text
imdb-sentiment-analysis/
│
├── app.py
├── requirements.txt
├── README.md
│
├── pages/
│   ├── 1_Home.py
│   ├── 2_Sentiment_Analyzer.py
│   ├── 3_Dataset_Explorer.py
│   └── 4_Model_Comparison.py
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── traditional_model.py
│   ├── transformer_model.py
│   ├── prediction_service.py
│   └── load_model.py
│
├── notebooks/
│   └── Traditional_ML.ipynb
│
├── models/
│   └── (Generated model files)
│
├── data/
│   └── IMDB_Dataset.csv
│
├── train_distilbert.py
└── train_traditional_comparison.py
```

**Note:** Trained models, datasets, and training outputs are excluded from GitHub. They must be generated locally.

## 📊 Dataset

**IMDB Movie Reviews Dataset**

- Total reviews: 50,000
- Positive reviews: 25,000
- Negative reviews: 25,000
- Features: Review text and sentiment label.

Download the dataset from Kaggle:

https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews

After downloading, place `IMDB_Dataset.csv` inside the `data/` directory.

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/tariqaziz123/imdb-sentiment-analysis.git

cd imdb-sentiment-analysis
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

On Linux/macOS:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the dataset

Download the IMDB dataset and place it at:

```text
data/IMDB_Dataset.csv
```

## 🧠 Model Training

The trained model files are not included in the repository. Run the training scripts to generate them.

### 1. Train Logistic Regression for the application

Run the `Traditional_ML.ipynb` notebook in Jupyter or PyCharm.

This trains the traditional model on the full dataset and generates:

```text
models/
├── tfidf_vectorizer.pkl
├── logistic_regression.pkl
└── label_encoder.pkl
```

### 2. Train DistilBERT

```bash
python train_distilbert.py
```

The script fine-tunes DistilBERT using:

- Model: `distilbert-base-uncased`
- Sample size: 2,000 reviews
- Training set: 1,400 reviews
- Validation set: 300 reviews
- Test set: 300 reviews
- Epochs: 2

The fine-tuned model is saved in:

```text
models/distilbert_model/
```

### 3. Train the comparison baseline

```bash
python train_traditional_comparison.py
```

This trains a separate TF-IDF + Logistic Regression model using the same sample and data split as DistilBERT.

It generates prediction and evaluation files used by the Model Comparison page.

**Important:** The comparison baseline is separate from the full-dataset Logistic Regression model used by the prediction application.

## ▶️ Running the Application

After generating all required model files, run:

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal, usually:

http://localhost:8501

### Application Pages

| Page | Description |
|---|---|
| Home | Project overview and dashboard |
| Sentiment Analyzer | Predict sentiment using both models |
| Dataset Explorer | Explore reviews and sentiment distribution |
| Model Comparison | Compare evaluation metrics and confusion matrices |

## 📈 Model Evaluation

Both comparison models were evaluated using the same 300 test reviews.

### Performance Results

| Metric | Logistic Regression | DistilBERT |
|---|---:|---:|
| Accuracy | 85.33% | 90.33% |
| Precision | 83.12% | 88.74% |
| Recall | 87.67% | 91.78% |
| F1 Score | 85.33% | 90.24% |

### Confusion Matrices

**Logistic Regression**

```text
[[128  26]
 [ 18 128]]
```

**DistilBERT**

```text
[[137  17]
 [ 12 134]]
```

### Results Analysis

DistilBERT achieved 90.33% accuracy, compared with 85.33% for Logistic Regression.

The experiment shows a 5-percentage-point accuracy difference in favor of DistilBERT.

DistilBERT uses contextual representations from a pretrained Transformer model, whereas Logistic Regression relies on TF-IDF text features.

## 📝 Conclusion

This project demonstrates the application of Natural Language Processing for binary sentiment classification of movie reviews.

The experimental results show that DistilBERT outperformed the TF-IDF + Logistic Regression baseline across the reported evaluation metrics on the shared test dataset.

The project also demonstrates how traditional machine learning and modern transformer-based models can be integrated into an interactive Streamlit application.

## 👥 Team Contributions

The project was developed collaboratively with three members:

- **Person 1:** Dataset exploration, text preprocessing, TF-IDF feature extraction, Logistic Regression training, and evaluation.
- **Person 2:** Transformer-based sentiment classification using DistilBERT.
- **Person 3:** Streamlit dashboard development, model integration, testing, documentation, and presentation.

## 📌 Project Status

- [x] Dataset exploration
- [x] Text preprocessing
- [x] TF-IDF feature extraction
- [x] Logistic Regression training
- [x] DistilBERT fine-tuning
- [x] Model integration
- [x] Streamlit dashboard
- [x] Sentiment prediction
- [x] Model performance comparison
- [x] Confusion matrix visualization
- [x] README documentation

---

**Project:** IMDB Sentiment Analysis  
**Domain:** Natural Language Processing (NLP)  
**Framework:** Streamlit