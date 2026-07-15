# app/app.py
"""
Flask web application for SMS Phishing Detection.
Uses trained classical ML models with Advanced Stacking Ensemble.
"""

from flask import Flask, render_template, request, jsonify
import pickle
import os
import sys
import numpy as np

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from colab_train.preprocessing import TextPreprocessor

app = Flask(__name__)

# Global variables for loaded models
preprocessor = None
feature_extractor = None
classical_models = {}
ensemble_model = None
use_ensemble = True  # Flag to use ensemble or best single model


def load_models():
    """Load all required models at startup"""
    global preprocessor, feature_extractor, classical_models, ensemble_model, use_ensemble
    
    # Get the base directory (project root)
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    print("Loading models...")
    print(f"Base directory: {base_dir}")
    
    # Load preprocessor
    preprocessor = TextPreprocessor()
    print("✓ Text preprocessor initialized")
    
    # Load feature extractor (TF-IDF vectorizer)
    extractor_path = os.path.join(base_dir, "models", "feature_extractor.pkl")
    if os.path.exists(extractor_path):
        with open(extractor_path, 'rb') as f:
            feature_extractor = pickle.load(f)
        print("✓ Feature extractor loaded")
    else:
        print(f"✗ Feature extractor not found at {extractor_path}")
        return False
    
    # Load classical models
    classical_dir = os.path.join(base_dir, "models", "classical")
    model_files = {
        'Logistic Regression': 'logistic_regression.pkl',
        'Linear SVM': 'linear_svm.pkl',
        'Random Forest': 'random_forest.pkl',
        'XGBoost': 'xgboost.pkl'
    }
    
    for name, filename in model_files.items():
        model_path = os.path.join(classical_dir, filename)
        if os.path.exists(model_path):
            with open(model_path, 'rb') as f:
                classical_models[name] = pickle.load(f)
            print(f"✓ {name} loaded")
        else:
            print(f"⚠ {name} not found at {model_path}")
    
    if not classical_models:
        print("✗ No classical models found!")
        return False
    
    # Try to load advanced stacking ensemble
    ensemble_dir = os.path.join(base_dir, "models", "ensemble", "advanced_stacking")
    meta_model_path = os.path.join(ensemble_dir, "meta_model.pkl")
    
    if os.path.exists(meta_model_path):
        try:
            with open(meta_model_path, 'rb') as f:
                ensemble_model = pickle.load(f)
            print("✓ Advanced Stacking Ensemble meta-model loaded")
            use_ensemble = True
        except Exception as e:
            print(f"⚠ Could not load ensemble: {e}")
            use_ensemble = False
    else:
        print(f"⚠ Ensemble not found, using individual models")
        use_ensemble = False
    
    print(f"\nAll models loaded successfully!")
    print(f"Mode: {'Stacking Ensemble' if use_ensemble else 'Best Single Model'}")
    return True


def predict_message(message: str) -> dict:
    """
    Predict if a message is phishing or legitimate.
    
    Args:
        message: Raw SMS text
        
    Returns:
        Dictionary with prediction and confidence
    """
    # Step 1: Preprocess
    clean_text = preprocessor.clean_text(message)
    
    # Step 2: Extract features
    if hasattr(feature_extractor, 'tfidf_vectorizer'):
        # FeatureExtractor object
        tfidf = feature_extractor.tfidf_vectorizer
    elif isinstance(feature_extractor, dict) and 'tfidf_vectorizer' in feature_extractor:
        # Dict format
        tfidf = feature_extractor['tfidf_vectorizer']
    else:
        # Direct vectorizer
        tfidf = feature_extractor
    
    features = tfidf.transform([clean_text])
    
    # Step 3: Get predictions from all models
    model_predictions = {}
    model_probabilities = {}
    
    for name, model in classical_models.items():
        pred = model.predict(features)[0]
        model_predictions[name] = pred
        
        # Get probability if available
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(features)[0]
            model_probabilities[name] = proba
        else:
            # For models without predict_proba, use decision function
            model_probabilities[name] = np.array([1-pred, pred])
    
    # Step 4: Ensemble prediction or best model
    if use_ensemble and ensemble_model is not None:
        # Create meta-features from base model probabilities
        meta_features = np.array([[prob[1] for prob in model_probabilities.values()]])
        prediction = ensemble_model.predict(meta_features)[0]
        probabilities = ensemble_model.predict_proba(meta_features)[0]
    else:
        # Use voting from all models
        votes = list(model_predictions.values())
        prediction = 1 if sum(votes) > len(votes) / 2 else 0
        
        # Average probabilities
        all_probs = np.array(list(model_probabilities.values()))
        probabilities = all_probs.mean(axis=0)
    
    # Get confidence
    confidence = max(probabilities) * 100
    
    result = {
        'message': message,
        'clean_text': clean_text,
        'prediction': 'Phishing' if prediction == 1 else 'Legitimate',
        'label': int(prediction),
        'confidence': round(confidence, 2),
        'probability_legitimate': round(probabilities[0] * 100, 2),
        'probability_phishing': round(probabilities[1] * 100, 2),
        'base_model_predictions': {
            name: 'Phishing' if pred == 1 else 'Legitimate'
            for name, pred in model_predictions.items()
        }
    }
    
    # Add warning indicators
    warning_words = ['free', 'win', 'prize', 'cash', 'urgent', 'click', 
                     'limited', 'offer', 'congratulations', 'winner',
                     'claim', 'reward', 'selected', 'lucky', 'confirm',
                     'verify', 'account', 'suspended', 'immediately']
    found_warnings = [w for w in warning_words if w in clean_text.lower()]
    result['warning_words'] = found_warnings
    
    return result


@app.route('/')
def home():
    """Render the home page"""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests from form"""
    message = request.form.get('message', '')
    
    if not message.strip():
        return render_template('index.html', error="Please enter a message to analyze.")
    
    result = predict_message(message)
    
    return render_template('index.html', result=result)


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """
    REST API endpoint for predictions.
    
    Request JSON: {"message": "Your SMS text here"}
    Response JSON: {"label": "phishing", "confidence": 98.5, ...}
    """
    data = request.get_json()
    
    if not data or 'message' not in data:
        return jsonify({'error': 'Missing "message" field in request'}), 400
    
    message = data['message']
    
    if not message.strip():
        return jsonify({'error': 'Message cannot be empty'}), 400
    
    result = predict_message(message)
    
    return jsonify(result)


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    models_loaded = bool(preprocessor and feature_extractor and classical_models)
    return jsonify({
        'status': 'healthy' if models_loaded else 'degraded',
        'models_loaded': models_loaded,
        'classical_models': list(classical_models.keys()),
        'ensemble_enabled': use_ensemble
    })


@app.route('/api/models', methods=['GET'])
def list_models():
    """List available models"""
    return jsonify({
        'classical_models': list(classical_models.keys()),
        'ensemble_enabled': use_ensemble,
        'total_models': len(classical_models)
    })


@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500


@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404


# Initialize models when app starts
with app.app_context():
    models_loaded = load_models()
    if not models_loaded:
        print("\n⚠ WARNING: Models not loaded. Train models first using train.py or Colab notebook")


if __name__ == '__main__':
    print("\n" + "="*60)
    print("SMS PHISHING DETECTION APP")
    print("="*60)
    print("Starting Flask server...")
    print("Open http://localhost:5000 in your browser")
    print("="*60 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
