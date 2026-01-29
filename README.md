# 🎬 IMDB Movie Review Sentiment Analysis

## 📌 Project Overview

This project performs **sentiment analysis** on the IMDB Movie Reviews dataset using **Natural Language Processing (NLP)** and **Machine Learning** techniques. The goal is to classify movie reviews as **positive** or **negative** based on their textual content.


## 🧠 Techniques Used

* Text Cleaning (HTML removal, punctuation removal, lowercasing)
* Tokenization (NLTK)
* Stopword Removal
* Lemmatization
* Feature Extraction using **TF-IDF**
* Machine Learning Models:

  * Logistic Regression
  * Support Vector Machine (SVM)
  * Multinomial Naive Bayes
* Model Evaluation:

  * Accuracy
  * Precision, Recall, F1-score
  * ROC-AUC Curve

---

## 📊 Dataset

* **Source:** IMDB Movie Reviews Dataset
* **Size:** 50,000 reviews
* **Columns:**

  * `review` – text review
  * `sentiment` – positive / negative

---

## 🏗️ Project Structure

```
IMDB-Sentiment-Analysis/
│
├── data/
│   └── IMDB Dataset.csv
├── imdb_sentiment_analysis.py
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

```bash
pip install -r requirements.txt
```

### Required Libraries

* pandas
* numpy
* nltk
* scikit-learn
* matplotlib

---

## 🚀 How to Run

```bash
python imdb_sentiment_analysis.py
```

---

## 📈 Results

| Model               | Accuracy | ROC-AUC |
| ------------------- | -------- | ------- |
| Logistic Regression | ~89%     | ~0.95   |
| SVM                 | ~90%     | ~0.96   |
| Naive Bayes         | ~87%     | ~0.93   |

---

## 🔍 Key Learnings

* Practical NLP preprocessing techniques
* Importance of feature engineering using TF-IDF
* Comparison of multiple ML classifiers
* Evaluating models beyond accuracy using ROC-AUC

---

## 🌟 Future Improvements

* Hyperparameter tuning (GridSearchCV)
* Deep Learning models (LSTM / BERT)
* Deployment using Flask or FastAPI


