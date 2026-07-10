# Fake News Detector

A machine learning pipeline that classifies news articles as **real** or **fake** using natural language processing and a TF-IDF + Logistic Regression model, deployed as a Flask API with a simple web interface for testing.

---

## Overview

This project takes raw news article text (headline + body) and predicts whether it's likely real or fake news. It covers the full pipeline: data cleaning, text preprocessing, model training, evaluation, and deployment through a REST API with a basic frontend for manual testing.

---

## Project Structure

```
fake_news_project/
├── fake_news.ipynb                 # Preprocessing + exploration notebook
├── fake_news_preprocessed.csv      # Cleaned dataset after preprocessing
├── train_fake_news_model.py        # Model training script
├── fake_news_model.joblib          # Saved trained model
├── tfidf_vectorizer.joblib         # Saved fitted TF-IDF vectorizer
├── fake_news_api.py                # Flask API for serving predictions
├── fake_news_tester.html           # Simple frontend to test the API
└── README.md
```

---

## How It Works

### 1. Preprocessing
Raw article text goes through several cleaning steps before the model can use it:
- Combining headline + body into one text field
- Lowercasing, removing punctuation/numbers/URLs
- Removing stopwords (common words like "the," "is," "and" that carry little meaning)
- Lemmatization (reducing words to their base form, e.g. "running" → "run")

### 2. Vectorization
Cleaned text is converted into numerical features using **TF-IDF** (Term Frequency–Inverse Document Frequency), which weighs words based on how important/rare they are across the dataset. The vectorizer is fitted only on training data to avoid data leakage into the test set.

### 3. Model
A **Logistic Regression** classifier is trained on the TF-IDF vectors. This was chosen as a fast, strong baseline commonly used for text classification tasks.

### 4. Evaluation
The model is evaluated using accuracy, precision, recall, F1-score, and a confusion matrix — not accuracy alone, since fake news datasets can have class imbalance that makes accuracy misleading on its own.

### 5. Deployment
The trained model and vectorizer are saved with `joblib` and loaded into a Flask API. The API exposes a `/predict` endpoint that accepts raw article text and returns a prediction with a confidence score.

---

## Label Convention

Based on inspection of the dataset's source URLs:
- **`1` = Real** (sources like BBC, Reuters, NYTimes, CNN)
- **`0` = Fake** (sources like beforeitsnews.com, activistpost.com)

This mapping is important — flipping it silently reverses every prediction while still producing seemingly reasonable accuracy metrics, which is a subtle failure mode worth documenting clearly for future reference.

---

## Running Locally

### 1. Set up the environment
```bash
python -m venv venv
venv\Scripts\activate      # Windows
pip install pandas scikit-learn flask flask-cors joblib nltk
```

### 2. Preprocess the data
Run through `fake_news.ipynb` to generate `fake_news_preprocessed.csv`.

### 3. Train the model
```bash
python train_fake_news_model.py
```
This saves `fake_news_model.joblib` and `tfidf_vectorizer.joblib`.

### 4. Run the API
```bash
python fake_news_api.py
```
The API will run at `http://127.0.0.1:5000`.

### 5. Test it
Open `fake_news_tester.html` in your browser (with the API running) to paste in article text and see predictions with confidence scores.

---

## API Reference

### `POST /predict`

**Request body:**
```json
{
  "text": "Your article text here"
}
```

**Response:**
```json
{
  "prediction": "real",
  "confidence": 0.9697,
  "raw_prediction_value": 1
}
```

### `GET /`
Health check endpoint — confirms the API is running.

---

## Known Limitations

- The model is trained on a specific dataset (2016–2017 era news articles) and may not generalize well to modern topics, writing styles, or sources outside that distribution.
- TF-IDF captures word frequency patterns but not deeper contextual meaning — a more advanced approach (e.g. BERT-based embeddings) could improve nuanced cases.
- Class balance and potential source-based bias in the training data (e.g. certain fake sources having a distinctive writing style) should be considered when interpreting high accuracy numbers.

---

## Future Improvements

- Add cross-validation for more robust performance estimates
- Experiment with additional models (Naive Bayes, Random Forest, or embedding-based approaches)
- Deploy the API to Render and the frontend to Vercel for public access
- Add a confidence threshold below which the model flags predictions as "uncertain" rather than forcing a binary label

---

## Author

Built by Omeiza as part of an ongoing series of applied ML projects, with a focus on understanding each stage of the pipeline deeply rather than using pre-built shortcuts.
