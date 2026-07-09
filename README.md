# SpamShield — Spam Email Classifier

A simple end-to-end project that trains a machine learning model
(Naive Bayes and SVM) to detect spam emails, and serves it through a
clean web app so you can paste any email and instantly see if it's
spam.

## Project structure

```
spam_classifier/
├── generate_dataset.py   # creates the training dataset (data/emails.csv)
├── train.py               # trains Naive Bayes + SVM, saves the best model
├── app.py                 # Flask web server
├── requirements.txt
├── data/
│   └── emails.csv         # generated spam/ham email dataset
├── model/                 # saved model files (created after training)
│   ├── spam_model.pkl
│   ├── vectorizer.pkl
│   └── summary.pkl
├── templates/
│   └── index.html         # web page UI
└── static/
    ├── style.css
    └── script.js
```

## How it works

1. **Dataset** – `generate_dataset.py` builds a labeled dataset of
   spam and "ham" (normal) emails.
2. **Feature extraction** – `train.py` converts email text into
   numeric features using **TF-IDF** (Term Frequency–Inverse Document
   Frequency), which highlights words that are distinctive for a
   given email.
3. **Model training** – Two classifiers are trained and compared:
   - **Multinomial Naive Bayes** – a probabilistic model, very
     popular and fast for text classification.
   - **Linear SVM (Support Vector Machine)** – finds the best
     boundary that separates spam from non-spam.
   Whichever scores higher (by F1 score) is saved as the model the
   web app uses.
4. **Web app** – `app.py` (Flask) loads the saved model and serves a
   simple page (`templates/index.html`) where you paste email text
   and get an instant Spam / Not Spam result with a confidence score.

## Running it in VS Code

1. Open the `spam_classifier` folder in VS Code.
2. Open a terminal in VS Code (`Ctrl + \``) and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. (Optional — a dataset is already included) Regenerate the dataset:
   ```bash
   python generate_dataset.py
   ```
4. Train the models (this creates the `model/` files):
   ```bash
   python train.py
   ```
   You'll see accuracy/precision/recall/F1 for both Naive Bayes and
   SVM printed in the terminal.
5. Run the web app:
   ```bash
   python app.py
   ```
6. Open your browser at **http://127.0.0.1:5000** — paste any email
   text and click **Check email**.

## Notes

- The included dataset is synthetically generated for demo purposes.
  For a real-world project, swap `data/emails.csv` with a real
  labeled dataset (for example the classic "SMS Spam Collection" or
  "Enron Spam" datasets) — just keep the same two columns:
  `label` (`spam`/`ham`) and `text`.
- To retrain after changing the dataset, just re-run `train.py`.
- The confidence score for Naive Bayes comes from its predicted
  probability; for SVM (which has no probability by default) it's
  approximated from its decision function distance.
