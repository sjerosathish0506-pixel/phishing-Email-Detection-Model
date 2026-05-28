import os
import pickle
from flask import Flask, request, jsonify, render_template
from dataset import generate_synthetic_data
from model import build_pipeline
import re

app = Flask(__name__)

MODEL_PATH = 'model.pkl'

def get_or_train_model():
    """ Loads model if it exists, otherwise trains a new one and saves it """
    if os.path.exists(MODEL_PATH):
        print("Loading pre-trained model...")
        with open(MODEL_PATH, 'rb') as f:
            return pickle.load(f)
    else:
        print("No pre-trained model found. Training new model...")
        df = generate_synthetic_data(num_samples=3000)
        X = df['text']
        y = df['label']
        
        pipeline = build_pipeline()
        pipeline.fit(X, y)
        
        with open(MODEL_PATH, 'wb') as f:
            pickle.dump(pipeline, f)
            
        print("Model trained and saved successfully.")
        return pipeline

# Train/Load model at startup
model = get_or_train_model()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        if not data or 'text' not in data:
            return jsonify({'error': 'No email text provided.'}), 400
            
        email_text = data['text']
        
        # Predict class
        prediction = int(model.predict([email_text])[0])
        
        # Predict probability
        # RandomForest has predict_proba
        probabilities = model.predict_proba([email_text])[0]
        phishing_prob = float(probabilities[1]) * 100
        
        # Extract features manually for reporting to the UI
        text_lower = email_text.lower()
        url_count = len(re.findall(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', text_lower))
        suspicious_words = ['urgent', 'password', 'verify', 'account', 'bank', 'login', 'update', 'suspended']
        matched_words = [word for word in suspicious_words if word in text_lower]
        keyword_count = sum(text_lower.count(word) for word in suspicious_words)
        
        result = {
            'prediction': 'Phishing' if prediction == 1 else 'Safe',
            'phishing_probability': phishing_prob,
            'url_count': url_count,
            'keyword_count': keyword_count,
            'matched_keywords': matched_words,
            'length': len(email_text)
        }
        
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Running on localhost port 5000
    app.run(host='127.0.0.1', port=5000, debug=True)
