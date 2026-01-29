import pandas as pd
import numpy as np
import re
import nltk
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (accuracy_score,classification_report,roc_curve,auc)
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.metrics import precision_recall_curve, average_precision_score
# 2. NLTK Downloads (Run once)

nltk.download("punkt")
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("punkt_tab")

#  Load Dataset
df = pd.read_csv(
    r"C:\Users\madal\Downloads\archive\IMDB Dataset.csv"
)

print(df.head())
print(df.isnull().sum())

# Text Cleaning
# Remove HTML tags
df["clean_text"] = df["review"].apply(
    lambda x: re.sub("<.*?>", "", x)
)

# Remove punctuation & lowercase
df["clean_text"] = df["clean_text"].apply(
    lambda x: re.sub(r"[^a-zA-Z\s]", "", x)
).str.lower()

#  Tokenization

df["tokenized_text"] = df["clean_text"].apply(word_tokenize)

# Stopword Removal

stop_words = set(stopwords.words("english"))

df["filtered_text"] = df["tokenized_text"].apply(
    lambda x: [word for word in x if word not in stop_words]
)

# Lemmatization

lemmatizer = WordNetLemmatizer()

df["filtered_text"] = df["filtered_text"].apply(
    lambda x: [lemmatizer.lemmatize(word) for word in x]
)

#  Features & Labels

X = df["filtered_text"]
y = df["sentiment"]

#Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# TF-IDF Vectorization

tfidf = TfidfVectorizer(
    max_features=5000,
    tokenizer=lambda x: x,
    lowercase=False
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

#  Label Encoding

le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)
y_test_enc = le.transform(y_test)

#  Logistic Regression

lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train_tfidf, y_train_enc)

lr_pred = lr_model.predict(X_test_tfidf)
lr_prob = lr_model.predict_proba(X_test_tfidf)[:, 1]

print("\nLogistic Regression Accuracy:",
      accuracy_score(y_test_enc, lr_pred))
print(classification_report(y_test_enc, lr_pred))


#  Support Vector Machine (SVM)

svm_model = LinearSVC()
svm_model.fit(X_train_tfidf, y_train_enc)

svm_pred = svm_model.predict(X_test_tfidf)

print("\nSVM Accuracy:",
      accuracy_score(y_test_enc, svm_pred))
print(classification_report(y_test_enc, svm_pred))

# Naive Bayes

nb_model = MultinomialNB()
nb_model.fit(X_train_tfidf, y_train_enc)

nb_pred = nb_model.predict(X_test_tfidf)
nb_prob = nb_model.predict_proba(X_test_tfidf)[:, 1]

print("\nNaive Bayes Accuracy:",
      accuracy_score(y_test_enc, nb_pred))
print(classification_report(y_test_enc, nb_pred))
#  ROC-AUC Curves

# Logistic Regression ROC
fpr_lr, tpr_lr, _ = roc_curve(y_test_enc, lr_prob)
auc_lr = auc(fpr_lr, tpr_lr)

# Naive Bayes ROC
fpr_nb, tpr_nb, _ = roc_curve(y_test_enc, nb_prob)
auc_nb = auc(fpr_nb, tpr_nb)

plt.figure()
plt.plot(fpr_lr, tpr_lr,
         label=f"Logistic Regression (AUC = {auc_lr:.2f})")
plt.plot(fpr_nb, tpr_nb,
         label=f"Naive Bayes (AUC = {auc_nb:.2f})")
plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC-AUC Curve – IMDB Sentiment Analysis")
plt.legend(loc="lower right")
plt.show()

#Precision–Recall Curve
precision_lr, recall_lr, _ = precision_recall_curve(y_test_enc, lr_prob)
ap_lr = average_precision_score(y_test_enc, lr_prob)
plt.figure()
plt.plot(recall_lr, precision_lr,
         label=f"Logistic Regression (AP = {ap_lr:.2f})")

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision–Recall Curve – Logistic Regression")
plt.legend()
plt.show()