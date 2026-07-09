"""
app.py
Flask web application for the Spam Email Classifier.
Loads the trained model (Naive Bayes or SVM, whichever performed
better in train.py) and serves a simple web UI where a user can
paste email text and instantly see whether it's spam or not.
"""
from flask import Flask, render_template, request, jsonify
import joblib
import os

app = Flask(__name__)

MODEL_PATH = "model/spam_model.pkl"
VEC_PATH = "model/vectorizer.pkl"
SUMMARY_PATH = "model/summary.pkl"

model = None
vectorizer = None
summary = None


def load_artifacts():
    global model, vectorizer, summary
    if os.path.exists(MODEL_PATH) and os.path.exists(VEC_PATH):
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VEC_PATH)
    if os.path.exists(SUMMARY_PATH):
        summary = joblib.load(SUMMARY_PATH)


load_artifacts()


@app.route("/")
def home():
    return render_template("index.html", summary=summary)


@app.route("/predict", methods=["POST"])
def predict():
    if model is None or vectorizer is None:
        return jsonify({"error": "Model not trained yet. Run train.py first."}), 500

    data = request.get_json(force=True)
    email_text = (data.get("email_text") or "").strip()

    if not email_text:
        return jsonify({"error": "Please enter some email text."}), 400

    vec = vectorizer.transform([email_text])
    prediction = model.predict(vec)[0]

    # Confidence score: NB has predict_proba, LinearSVC uses decision_function
    confidence = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(vec)[0]
        classes = list(model.classes_)
        confidence = round(float(max(proba)) * 100, 2)
    elif hasattr(model, "decision_function"):
        score = model.decision_function(vec)[0]
        # squash distance-from-margin into a rough 0-100 confidence
        confidence = round(min(99.9, 50 + abs(float(score)) * 15), 2)

    return jsonify({
        "prediction": prediction,
        "is_spam": prediction == "spam",
        "confidence": confidence
    })


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
