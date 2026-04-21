"""
WHAT THIS DOES:
-> Load dataset
-> Preprocess text
-> Split (70:30)
-> TF-IDF + Logistic Regression (Pipeline)
-> TF-IDF + Naive Bayes (Pipeline)
-> Compare accuracy
-> Save best model
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import joblib

from preprocessing import clean_text


# FOR CONFUSION MATRIX
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

import matplotlib
matplotlib.use('Agg')

# 1.  reading dataset
df = pd.read_csv("data/raw_dataset.csv")

# 2. Drop missing value rows 
df = df.dropna(subset=["statement", "status"])

# 3. Preprocessing text
df["statement"] = df["statement"].apply(clean_text)

# 4. Removing rows which become empty after cleaning
df = df[df["statement"].str.strip() != ""]

df = df.drop_duplicates(subset=["statement", "status"])

# 5. Train-test  (70:30)
X_train, X_test, y_train, y_test = train_test_split(
    df["statement"],
    df["status"],
    test_size=0.3,
    random_state=42
)

# Training Logistics Regression
"""Using Pipeline as it prevents data leakage and provides cleaner development and deployment"""

log_model = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=5000,
    ngram_range=(1,2), min_df=2,max_df=0.8,sublinear_tf=True)),
    ("clf", LogisticRegression(max_iter=1000,class_weight="balanced"))
    
# class_weight is used to put more focus on minority classes,if the data is imbalanced. for smaller class-> heavier weight,larger class-> lighter weight
])

""" IMPORTANT TO UNDERSTAND
1. ngram_range-> 
An n-gram = a group of n consecutive words. Consider the group as one for vectorisation. 
ngram_range(1,2): Includes both Unigrams + Bigrams. ["I", "am", "not", "happy", "I am", "am not", "not happy"].

2. max_feature=5000 -> 
It is used in vectorizers like TF-IDF or CountVectorizer to limit how many words/features your model uses.
It tells the model to use only the top 5000 most important words from the dataset.
Total unique words can be 10,000+ or even lakhs not all words are useful.
It reduce noise, improve speed, avoid overfitting
"""


log_model.fit(X_train, y_train)
log_pred = log_model.predict(X_test)

log_acc = accuracy_score(y_test, log_pred)
print("\n Logistic Regression Accuracy:", log_acc)
print(classification_report(y_test, log_pred))

# Creating confusion matrix
cm = confusion_matrix(y_test, log_pred)
labels = sorted(df["status"].unique())

# Ploting the matrix
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=labels,
            yticklabels=labels)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Logistic Regression")

plt.savefig("models/confusion_matrix.png")  # saves image
# plt.show()



# Training Naive Bayes
nb_model = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=5000,
    ngram_range=(1,2), min_df=2,max_df=0.8,sublinear_tf=True)),
    ("clf", MultinomialNB())
])

nb_model.fit(X_train, y_train)
nb_pred = nb_model.predict(X_test)

nb_acc = accuracy_score(y_test, nb_pred)
print("\n Naive Bayes Accuracy:", nb_acc)
print(classification_report(y_test, nb_pred))


# Saving the model with better accuracy
if log_acc >= nb_acc:
    best_model = log_model
    best_name = "Logistic Regression"
else:
    best_model = nb_model
    best_name = "Naive Bayes"

joblib.dump(best_model, "models/model.pkl")

print(f"\n Best Model Saved: {best_name}")
print("\nModel Comparison:")
print("Logistic Regression:", log_acc)
print("Naive Bayes:", nb_acc)

"""
MODEL PERFORMANCE:

Logistic Regression Accuracy: 0.9352890422778257
              precision    recall  f1-score   support

     Anxiety       0.99      0.95      0.97       405
  Depression       0.93      0.90      0.91       484
       Happy       0.96      0.96      0.96       518
      Normal       0.93      0.93      0.93       548
    Suicidal       0.86      0.93      0.90       363

    accuracy                           0.94      2318
   macro avg       0.93      0.94      0.93      2318
weighted avg       0.94      0.94      0.94      2318


 Naive Bayes Accuracy: 0.905090595340811
              precision    recall  f1-score   support

     Anxiety       0.97      0.91      0.94       405
  Depression       0.80      0.93      0.86       484
       Happy       0.94      0.96      0.95       518
      Normal       0.97      0.84      0.90       548
    Suicidal       0.87      0.88      0.88       363

    accuracy                           0.91      2318
   macro avg       0.91      0.90      0.90      2318
weighted avg       0.91      0.91      0.91      2318


 Best Model Saved: Logistic Regression

Model Comparison:
Logistic Regression: 0.9352890422778257
Naive Bayes: 0.905090595340811

"""