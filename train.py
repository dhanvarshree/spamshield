"""
train.py
Trains two classifiers (Multinomial Naive Bayes and Linear SVM) on the
email dataset using TF-IDF features, compares their accuracy, and saves
the best performing model + vectorizer to the model/ folder for the
Flask web app to use.
"""
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


def load_data(path="data/emails.csv"):
    df = pd.read_csv(path)
    df = df.dropna()
    return df["text"], df["label"]


def evaluate(name, model, X_test_vec, y_test):
    preds = model.predict(X_test_vec)
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, pos_label="spam")
    rec = recall_score(y_test, preds, pos_label="spam")
    f1 = f1_score(y_test, preds, pos_label="spam")
    cm = confusion_matrix(y_test, preds, labels=["ham", "spam"])

    print(f"\n--- {name} ---")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print("Confusion Matrix (rows=actual, cols=predicted) [ham, spam]:")
    print(cm)

    return {"name": name, "model": model, "accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def main():
    print("Loading dataset...")
    X, y = load_data()
    print(f"Total emails: {len(X)}  |  spam: {(y == 'spam').sum()}  ham: {(y == 'ham').sum()}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("\nVectorizing text with TF-IDF...")
    vectorizer = TfidfVectorizer(stop_words="english", lowercase=True, max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    print("Training Multinomial Naive Bayes...")
    nb_model = MultinomialNB()
    nb_model.fit(X_train_vec, y_train)
    nb_result = evaluate("Naive Bayes", nb_model, X_test_vec, y_test)

    print("\nTraining Linear SVM...")
    svm_model = LinearSVC()
    svm_model.fit(X_train_vec, y_train)
    svm_result = evaluate("Support Vector Machine (SVM)", svm_model, X_test_vec, y_test)

    # Pick the best model based on F1 score (good balance for spam detection)
    best = max([nb_result, svm_result], key=lambda r: r["f1"])
    print(f"\n=> Best model: {best['name']} (F1 = {best['f1']:.4f}) -- saving this as the production model.")

    joblib.dump(best["model"], "model/spam_model.pkl")
    joblib.dump(vectorizer, "model/vectorizer.pkl")

    # Save a small summary for the web app to display
    summary = {
        "best_model": best["name"],
        "naive_bayes": {k: nb_result[k] for k in ["accuracy", "precision", "recall", "f1"]},
        "svm": {k: svm_result[k] for k in ["accuracy", "precision", "recall", "f1"]},
        "n_train": len(X_train),
        "n_test": len(X_test),
    }
    joblib.dump(summary, "model/summary.pkl")

    print("\nSaved model/spam_model.pkl, model/vectorizer.pkl, model/summary.pkl")


if __name__ == "__main__":
    main()
