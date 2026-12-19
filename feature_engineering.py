import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MaxAbsScaler
# Load cleaned dataset
df = pd.read_csv("data/fake_job_postings_cleaned.csv")

print("Feature engineering dataset loaded!")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

print("\nColumn names:")
print(df.columns.tolist())
# --------------------------------------------------
# Create Text Length Features
# --------------------------------------------------

df["title_length"] = df["title"].str.len()

df["description_length"] = df["description"].str.len()

df["requirements_length"] = df["requirements"].str.len()

df["benefits_length"] = df["benefits"].str.len()

df["company_profile_length"] = df["company_profile"].str.len()


print("\nText length features created!")

print(
    df[
        [
            "title_length",
            "description_length",
            "requirements_length",
            "benefits_length",
            "company_profile_length"
        ]
    ].head()
)
# --------------------------------------------------
# Binary Features
# --------------------------------------------------

df["telecommuting_feature"] = df["telecommuting"].astype(int)

df["company_logo_feature"] = df["has_company_logo"].astype(int)

df["questions_feature"] = df["has_questions"].astype(int)


print("\nBinary features created!")

print(
    df[
        [
            "telecommuting_feature",
            "company_logo_feature",
            "questions_feature"
        ]
    ].head()
)
# --------------------------------------------------
# Description Word Count
# --------------------------------------------------

df["description_word_count"] = (
    df["description"].str.split().str.len()
)

print("\nDescription Word Count:")

print(
    df[
        [
            "description",
            "description_word_count"
        ]
    ].head()
)
# --------------------------------------------------
# Word Count Features
# --------------------------------------------------

df["title_word_count"] = (
    df["title"].str.split().str.len()
)

df["requirements_word_count"] = (
    df["requirements"].str.split().str.len()
)

df["benefits_word_count"] = (
    df["benefits"].str.split().str.len()
)

df["company_profile_word_count"] = (
    df["company_profile"].str.split().str.len()
)

print("\nWord Count Features:")

print(
    df[
        [
            "title_word_count",
            "requirements_word_count",
            "benefits_word_count",
            "company_profile_word_count"
        ]
    ].head()
)
# --------------------------------------------------
# Word Count Features
# --------------------------------------------------

df["title_word_count"] = (
    df["title"].str.split().str.len()
)

df["requirements_word_count"] = (
    df["requirements"].str.split().str.len()
)

df["benefits_word_count"] = (
    df["benefits"].str.split().str.len()
)

df["company_profile_word_count"] = (
    df["company_profile"].str.split().str.len()
)

print("\nWord Count Features:")

print(
    df[
        [
            "title_word_count",
            "requirements_word_count",
            "benefits_word_count",
            "company_profile_word_count"
        ]
    ].head()
)
# --------------------------------------------------
# Combine Important Text Columns
# --------------------------------------------------

df["combined_text"] = (
    df["title"].fillna("") + " "
    + df["company_profile"].fillna("") + " "
    + df["description"].fillna("") + " "
    + df["requirements"].fillna("") + " "
    + df["benefits"].fillna("")
)

print("\nCombined text created!")

print(
    df["combined_text"].head(3)
)
# --------------------------------------------------
# Check All Features
# --------------------------------------------------

print("\nFinal Feature Columns:")

print(df.columns.tolist())

print("\nDataset Shape:")
print(df.shape)
print("\nFinal Feature Columns:")
print(df.columns.tolist())

print("\nDataset Shape:")
print(df.shape)
# --------------------------------------------------
# Separate Target Variable
# --------------------------------------------------

y = df["fraudulent"]

print("\nTarget variable created!")

print("Target shape:")
print(y.shape)

print("\nTarget distribution:")
print(y.value_counts())
# --------------------------------------------------
# Create Numeric Feature Matrix
# --------------------------------------------------

numeric_features = [
    "title_length",
    "description_length",
    "requirements_length",
    "benefits_length",
    "company_profile_length",
    "telecommuting_feature",
    "company_logo_feature",
    "questions_feature",
    "description_word_count",
    "title_word_count",
    "requirements_word_count",
    "benefits_word_count",
    "company_profile_word_count"
]
X_numeric = df[numeric_features].fillna(0)
print("\nNaN count in numeric features:")
print(X_numeric.isna().sum())
print("\nNumeric feature matrix created!")

print("Numeric feature shape:")
print(X_numeric.shape)

print("\nNumeric features:")
print(X_numeric.head())
# --------------------------------------------------
# Train/Test Split
# --------------------------------------------------
# Split before TF-IDF so the vectorizer never sees the test posts.
# Some posts appear several times with identical text. Grouping by text keeps
# all copies on the same side, so the model is never tested on a post it has
# already seen. One of 5 folds gives a 20% test set with a similar fake rate.

splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
train_rows, test_rows = next(
    splitter.split(X_numeric, y, groups=df["combined_text"])
)

text_train = df["combined_text"].iloc[train_rows]
text_test = df["combined_text"].iloc[test_rows]
numeric_train = X_numeric.iloc[train_rows]
numeric_test = X_numeric.iloc[test_rows]
y_train = y.iloc[train_rows]
y_test = y.iloc[test_rows]

print("\nTrain/Test split completed!")
print("Test posts also in training:", text_test.isin(set(text_train)).sum())
# --------------------------------------------------
# TF-IDF Vectorization
# --------------------------------------------------

vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words="english"
)

# Learn vocabulary and IDF weights from the training posts only
X_text_train = vectorizer.fit_transform(text_train)
X_text_test = vectorizer.transform(text_test)

print("\nTF-IDF created successfully!")
# --------------------------------------------------
# Combine TF-IDF and Numeric Features
# --------------------------------------------------

X_train = hstack([X_text_train, numeric_train.values], format="csr")
X_test = hstack([X_text_test, numeric_test.values], format="csr")

print("\nFinal feature matrices created!")

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())
# --------------------------------------------------
# Scale Numeric Features
# --------------------------------------------------
# Lengths run into the thousands while TF-IDF values are 0 to 1, so bring the
# numeric columns (the last ones in X) down to 0 to 1 as well. The scaler is
# part of each linear model, so it learns from training posts only and is saved
# inside svm_model.pkl for the API to use. Random Forest does not need scaling.

def with_scaling(classifier):
    numeric_columns = slice(-len(numeric_features), None)
    return make_pipeline(
        ColumnTransformer(
            [("scale_numeric", MaxAbsScaler(), numeric_columns)],
            remainder="passthrough"
        ),
        classifier
    )
# --------------------------------------------------
# Train Logistic Regression Model
# --------------------------------------------------

model = with_scaling(LogisticRegression(
    
    solver="liblinear",
    max_iter=1000,
    class_weight="balanced",
    random_state=42
))

print("\nTraining Logistic Regression model...")

model.fit(X_train, y_train)
print("Solver being used:", model[-1].solver)
print("Model training completed!")
# --------------------------------------------------
# Make Predictions
# --------------------------------------------------

y_pred = model.predict(X_test)

print("\nPredictions completed!")

print("First 20 predictions:")
print(y_pred[:20])
# --------------------------------------------------
# Evaluate Model
# --------------------------------------------------

from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:")
print(accuracy)
# --------------------------------------------------
# Confusion Matrix
# --------------------------------------------------

from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)
# --------------------------------------------------
# Precision, Recall and F1 Score
# --------------------------------------------------

from sklearn.metrics import precision_score, recall_score, f1_score

precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\nPrecision:")
print(precision)

print("\nRecall:")
print(recall)

print("\nF1 Score:")
print(f1)
# --------------------------------------------------
# Train Random Forest Model
# --------------------------------------------------

rf_model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

print("\nTraining Random Forest model...")

rf_model.fit(X_train, y_train)

print("Random Forest training completed!")
# --------------------------------------------------
# Random Forest Predictions
# --------------------------------------------------

rf_pred = rf_model.predict(X_test)

print("\nRandom Forest predictions completed!")

print("First 20 predictions:")
print(rf_pred[:20])
# --------------------------------------------------
# Random Forest Evaluation
# --------------------------------------------------

rf_accuracy = accuracy_score(y_test, rf_pred)

rf_precision = precision_score(y_test, rf_pred)

rf_recall = recall_score(y_test, rf_pred)

rf_f1 = f1_score(y_test, rf_pred)

print("\nRandom Forest Accuracy:")
print(rf_accuracy)

print("\nRandom Forest Precision:")
print(rf_precision)

print("\nRandom Forest Recall:")
print(rf_recall)

print("\nRandom Forest F1 Score:")
print(rf_f1)
# --------------------------------------------------
# Train Linear SVM Model
# --------------------------------------------------

svm_model = with_scaling(LinearSVC(
    class_weight="balanced",
    random_state=42,
    max_iter=2000
))

print("\nTraining Linear SVM model...")

svm_model.fit(X_train, y_train)

print("Linear SVM training completed!")
# --------------------------------------------------
# Linear SVM Predictions
# --------------------------------------------------

svm_pred = svm_model.predict(X_test)

print("\nLinear SVM predictions completed!")

print("First 20 predictions:")
print(svm_pred[:20])
# --------------------------------------------------
# Linear SVM Evaluation
# --------------------------------------------------

svm_accuracy = accuracy_score(y_test, svm_pred)

svm_precision = precision_score(y_test, svm_pred)

svm_recall = recall_score(y_test, svm_pred)

svm_f1 = f1_score(y_test, svm_pred)

print("\nLinear SVM Accuracy:")
print(svm_accuracy)

print("\nLinear SVM Precision:")
print(svm_precision)

print("\nLinear SVM Recall:")
print(svm_recall)

print("\nLinear SVM F1 Score:")
print(svm_f1)
# --------------------------------------------------
# Model Comparison
# --------------------------------------------------

results = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Random Forest",
        "Linear SVM"
    ],
    "Accuracy": [
        accuracy,
        rf_accuracy,
        svm_accuracy
    ],
    "Precision": [
        precision,
        rf_precision,
        svm_precision
    ],
    "Recall": [
        recall,
        rf_recall,
        svm_recall
    ],
    "F1 Score": [
        f1,
        rf_f1,
        svm_f1
    ]
})

print("\nModel Comparison:")
print(results)
# --------------------------------------------------
# Save Final Model and TF-IDF Vectorizer
# --------------------------------------------------

import joblib

joblib.dump(svm_model, "svm_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("\nModel saved successfully!")
print("TF-IDF vectorizer saved successfully!")