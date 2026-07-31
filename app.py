"""
Fake News Detection Web Application

Flask backend providing real-time AI-powered news analysis, combining
TF-IDF machine learning classification with NLP linguistic feature extraction.
"""

import os
import logging
import pickle
from flask import Flask, render_template, request, jsonify, flash, redirect, url_for
from text_processor import TextProcessor

# Configure logging
logging.basicConfig(level=logging.INFO)

# Initialize Flask application
app = Flask(__name__)
app.secret_key = os.environ.get("SESSION_SECRET", "fake-news-detection-secret-key-2026")

# Initialize text processor
text_processor = TextProcessor()

def load_model():
    """Load the trained machine learning model and TF-IDF vectorizer"""
    try:
        if not os.path.exists('fake_news_model.pkl') or not os.path.exists('tfidf_vectorizer.pkl'):
            logging.warning("Model files not found on disk.")
            return None, None
            
        with open('fake_news_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('tfidf_vectorizer.pkl', 'rb') as f:
            vectorizer = pickle.load(f)
        return model, vectorizer
    except Exception as e:
        logging.error(f"Error loading model artifacts: {str(e)}")
        return None, None

@app.route('/')
def index():
    """Render the main web interface"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Analyze news article text and return classification and diagnostic metrics"""
    try:
        news_text = request.form.get('news_text', '').strip()
        
        # Validate text length and quality
        is_valid, err_msg = text_processor.validate_text(news_text)
        if not is_valid:
            flash(err_msg, 'warning')
            return redirect(url_for('index'))
        
        # Load ML model artifacts
        model, vectorizer = load_model()
        
        # Perform linguistic heuristic analysis
        linguistic_analysis = text_processor.analyze_linguistic_signals(news_text)
        
        if model is None or vectorizer is None:
            # Fallback to pure heuristic analysis if ML model is missing
            is_real = linguistic_analysis['credibility_score'] >= 50
            confidence = max(linguistic_analysis['credibility_score'], linguistic_analysis['sensationalism_score'])
            result = {
                'is_real': is_real,
                'label': 'Authentic News' if is_real else 'Potentially Fake News',
                'confidence': confidence,
                'sensationalism_score': linguistic_analysis['sensationalism_score'],
                'credibility_score': linguistic_analysis['credibility_score'],
                'signals': linguistic_analysis['detected_signals'],
                'class': 'success' if is_real else 'danger',
                'word_count': len(news_text.split()),
                'caps_ratio': linguistic_analysis['caps_ratio']
            }
            return render_template('index.html', result=result, input_text=news_text)

        # Preprocess text for ML model
        processed_text = text_processor.preprocess_text(news_text)
        
        if not processed_text.strip():
            # If all words were stop words or symbols, fallback to raw clean
            processed_text = text_processor.clean_text(news_text)

        # Transform and classify
        text_vector = vectorizer.transform([processed_text])
        prediction = model.predict(text_vector)[0]
        probs = model.predict_proba(text_vector)[0]
        
        # Probabilities: index 0 = Fake, index 1 = Real
        fake_prob = probs[0] * 100
        real_prob = probs[1] * 100
        
        # Calculate hybrid score combining ML output with linguistic signals
        if linguistic_analysis.get('is_absurd_false'):
            is_real = False
            confidence = 95.0
        else:
            sensationalism_penalty = (linguistic_analysis['sensationalism_score'] * 0.3)
            adjusted_real_score = real_prob - sensationalism_penalty + (linguistic_analysis['credibility_score'] * 0.2)
            adjusted_real_score = min(99.0, max(1.0, adjusted_real_score))
            is_real = adjusted_real_score >= 50.0
            confidence = adjusted_real_score if is_real else (100.0 - adjusted_real_score)

        result = {
            'is_real': is_real,
            'label': 'Authentic & Verified News' if is_real else 'Warning: Likely Fake / Misleading',
            'confidence': round(confidence, 1),
            'sensationalism_score': linguistic_analysis['sensationalism_score'],
            'credibility_score': linguistic_analysis['credibility_score'],
            'signals': linguistic_analysis['detected_signals'],
            'class': 'success' if is_real else 'danger',
            'word_count': len(news_text.split()),
            'caps_ratio': linguistic_analysis['caps_ratio'],
            'real_prob': round(real_prob, 1),
            'fake_prob': round(fake_prob, 1)
        }

        return render_template('index.html', result=result, input_text=news_text)
        
    except Exception as e:
        logging.error(f"Prediction error: {str(e)}")
        flash(f'An unexpected error occurred during analysis: {str(e)}', 'danger')
        return redirect(url_for('index'))

@app.route('/health')
def health():
    """Health check endpoint"""
    model, vectorizer = load_model()
    return jsonify({
        'status': 'healthy' if model and vectorizer else 'model_missing',
        'version': '2.0'
    })

if __name__ == '__main__':
    model, vectorizer = load_model()
    if model is None:
        print("Model missing. Training model automatically...")
        from train_model import main as train_main
        train_main()
        
    print("\n" + "="*60)
    print("[START] Fake News Detection App Running on http://localhost:5000")
    print("="*60 + "\n")
    app.run(host='0.0.0.0', port=5000, debug=True)
