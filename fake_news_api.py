from flask import Flask, request, jsonify
import joblib
from flask_cors import CORS

vectorizer = joblib.load('tfidf_vectorizer.joblib')
model = joblib.load('fake_news_model.joblib')

app = Flask(__name__)
CORS(app)

@app.route("/predict", methods = ["POST"])
def predict_news():
    data = request.get_json()
    if data is None or "text" not in data:
        return jsonify({"Error": "Please provide text in the request body"}),404
    article_text = data['text']
    input_text = [article_text]
    input_vector = vectorizer.transform(input_text)
    prediction = model.predict(input_vector)[0]

    probabilities = model.predict_proba(input_vector)[0]
    confidence = max(probabilities)
    
    Label = "Real" if prediction == 1 else "Fake"
    return jsonify({
        "prediction" : Label,
        "confidence" : round(float(confidence), 4),
        "raw prediction": int(prediction)
    })

@app.route("/", methods = ['GET'])
def health_check():
    return jsonify({"Status": "Fake news Detector API is running"})

if __name__ == "__main__":
    app.run(debug=True)
