# IMDB Sentiment Analysis

## Project Overview

This project is a Natural Language Processing (NLP) application that classifies IMDB movie reviews into two sentiment categories: **Positive** and **Negative**.

The project explores traditional machine learning and modern transformer-based NLP approaches to understand and compare sentiment classification performance.

## Technologies Used

- Python
- Pandas and NumPy
- NLTK
- Scikit-learn
- TF-IDF
- Logistic Regression
- Hugging Face Transformers (DistilBERT – integration pending)
- Streamlit
- Matplotlib and Seaborn
- Joblib

## Features

- IMDB dataset exploration and visualization
- Text preprocessing and cleaning
- Sentiment classification using Logistic Regression
- Interactive Streamlit dashboard
- Real-time movie review sentiment prediction
- Prediction confidence scores
- Model performance comparison (pending DistilBERT integration)

## Project Structure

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
│   ├── preprocessing.py
│   ├── traditional_model.py
│   ├── transformer_model.py
│   └── prediction_service.py
│
├── notebooks/
│   └── Traditional_ML.ipynb
│
├── models/
│   ├── tfidf_vectorizer.pkl
│   ├── logistic_regression.pkl
│   └── label_encoder.pkl
│
└── data/
```

## Dataset

**IMDB Movie Reviews Dataset**

- Total reviews: 50,000
- Positive reviews: 25,000
- Negative reviews: 25,000

The dataset contains movie reviews labeled as positive or negative.

## Installation

Clone the repository:

```bash
git clone https://github.com/tariqaziz123/imdb-sentiment-analysis
cd imdb-sentiment-analysis
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

The application provides the following pages:

1. Home Dashboard
2. Sentiment Analyzer
3. Dataset Explorer
4. Model Comparison

## Traditional Machine Learning Model

The first classification model uses:

- Text preprocessing
- TF-IDF vectorization
- Logistic Regression

The trained model and supporting files are saved in the `models/` directory.

### Model Files

| File | Description |
|---|---|
| `tfidf_vectorizer.pkl` | Trained TF-IDF vectorizer |
| `logistic_regression.pkl` | Trained Logistic Regression model |
| `label_encoder.pkl` | Sentiment label encoder |

## Prediction

The application accepts a movie review and predicts:

- Positive or Negative sentiment
- Prediction confidence score

## Model Evaluation

The traditional model is evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

Actual evaluation results will be documented after final model integration.

## Project Status

- [x] Dataset exploration
- [x] Text preprocessing
- [x] TF-IDF feature extraction
- [x] Logistic Regression training
- [x] Model evaluation
- [x] Model saving and loading
- [x] Streamlit application
- [x] Logistic Regression integration
- [ ] DistilBERT integration
- [ ] Final model comparison
- [ ] Final project conclusion

## Team Contributions

The project is divided into three responsibilities:

- **Person 1:** Dataset exploration, preprocessing, and traditional machine learning.
- **Person 2:** Transformer-based sentiment classification using DistilBERT.
- **Person 3:** Streamlit UI, model integration, testing, documentation, and presentation.

## Conclusion

This project demonstrates how Natural Language Processing and machine learning can be used to analyze movie review sentiment. It aims to compare traditional machine learning with transformer-based approaches and provide an interactive sentiment analysis application.