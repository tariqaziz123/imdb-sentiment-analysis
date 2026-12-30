# 🎬 IMDB Movie Review Sentiment Analysis

An NLP-based sentiment classification application that analyzes IMDB movie reviews and predicts whether a review expresses positive or negative sentiment.

The project compares traditional Machine Learning with modern Transformer-based NLP models through an interactive Streamlit dashboard.

## 🚀 Project Features

- **Sentiment Analyzer:** Enter a movie review and analyze its sentiment.
- **Dataset Explorer:** Explore sentiment distribution, review lengths, and frequent words.
- **Model Comparison:** Compare model performance using Accuracy, Precision, Recall, F1-score, and Confusion Matrices.
- **Interactive Dashboard:** Visualize NLP analysis through Streamlit and Plotly.

## 🧠 Models

### 1. Logistic Regression
- TF-IDF text vectorization.
- Traditional machine learning classification.
- Lightweight sentiment prediction.

### 2. DistilBERT
- Pretrained Transformer model from Hugging Face.
- Context-aware text classification.
- Deep learning-based sentiment prediction.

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
│   ├── prediction_service.py
│   ├── traditional_model.py
│   └── transformer_model.py
│
├── data/
├── models/
└── notebooks/
```

## 📊 Dataset

**IMDB Movie Reviews Dataset**

- 50,000 movie reviews.
- 25,000 positive reviews.
- 25,000 negative reviews.
- Binary sentiment classification.

Dataset: [Kaggle - IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)

Place the downloaded CSV file inside the `data/` directory or upload it through the Dataset Explorer page.

## 🛠️ Technologies Used

- Python
- Streamlit
- Pandas and NumPy
- Scikit-learn
- NLTK
- Hugging Face Transformers
- PyTorch
- Plotly
- Matplotlib and Seaborn

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/tariqaziz123/imdb-sentiment-analysis.git
cd imdb-sentiment-analysis
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

Windows:
```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📈 Evaluation Metrics

The models will be evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

Actual evaluation results and model comparisons will be added after training and testing are completed.

## 👥 Team Contributions

| Team Member | Responsibility |
|---|---|
| Person 1 | Dataset exploration, preprocessing, TF-IDF and Logistic Regression |
| Person 2 | DistilBERT implementation and evaluation |
| Person 3 | Streamlit UI, application integration and documentation |

## 📌 Project Status

The Streamlit dashboard and initial integration architecture are implemented. Model training, final integration, and evaluation are in progress.

---

**Academic Project:** Natural Language Processing – Understanding Text

**Topic:** Movie Review Sentiment Classification