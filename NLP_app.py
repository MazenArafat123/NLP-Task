from flask import Flask, request, jsonify, render_template_string
import joblib
import re
import contractions
import emoji
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import nltk
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
import spacy

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# Initialize stemmer
stemmer = PorterStemmer()

# Load SpaCy small English model
try:
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
except OSError:
    print("Please download the spaCy model first: python -m spacy download en_core_web_sm")
    nlp = None

# Define the same functions used in training
stop_words = set(stopwords.words('english'))
conflict_words = {'a','an','y','d','ve','t','s','re','o','to','so','or','no','m','ma','me','ll','i','a','all','an','at','by'}
stop_words.update(conflict_words)

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = contractions.fix(text)
    text = re.sub(r"http\S+|www\S+|https\S+", '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'@\w+|#\w+', '', text)
    text = emoji.demojize(text, delimiters=(" ", " "))
    text = re.sub(r'[^a-z_\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in stop_words]
    return " ".join(tokens)

def stem_text(text):
    tokens = word_tokenize(text)
    stems = [stemmer.stem(token) for token in tokens]
    return stems

def identity(x):
    return x

# Complete TextPreprocessor class
class TextPreprocessor(BaseEstimator, TransformerMixin):
    """Takes raw text and outputs DataFrame with clean_text + POS features"""
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        # Handle different input types
        if isinstance(X, pd.Series):
            texts = X.tolist()
        elif isinstance(X, pd.DataFrame):
            texts = X.iloc[:, 0].tolist()
        elif isinstance(X, list):
            texts = X
        elif isinstance(X, str):
            texts = [X]
        else:
            texts = list(X)
        
        results = []
        for text in texts:
            # Clean text
            cleaned = clean_text(text)
            
            # Extract POS features
            noun_count = 0
            verb_count = 0
            adj_count = 0
            
            if nlp is not None:
                try:
                    doc = nlp(cleaned)
                    noun_count = sum(1 for token in doc if token.pos_ == "NOUN")
                    verb_count = sum(1 for token in doc if token.pos_ == "VERB")
                    adj_count = sum(1 for token in doc if token.pos_ == "ADJ")
                except Exception as e:
                    print(f"Error in POS tagging: {e}")
            
            results.append({
                'clean_text': cleaned,
                'noun_count': noun_count,
                'verb_count': verb_count,
                'adj_count': adj_count
            })
        
        # Convert to DataFrame
        return pd.DataFrame(results)

app = Flask(__name__)

# Load the pipeline with error handling
try:
    pipeline = joblib.load('twiiter_NLP_model.pkl')
    print("✓ Model loaded successfully!")
except Exception as e:
    print(f"✗ Error loading model: {e}")
    pipeline = None

HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Sentiment Analyzer</title>
    <style>
        body { font-family: Arial; max-width: 600px; margin: 50px auto; padding: 20px; }
        textarea { width: 100%; padding: 10px; font-size: 16px; margin: 10px 0; }
        button { width: 100%; padding: 15px; background: #4CAF50; color: white; border: none; font-size: 18px; cursor: pointer; }
        button:hover { background: #45a049; }
        .result { margin-top: 20px; padding: 20px; border-radius: 5px; font-size: 18px; text-align: center; }
        .positive { background: #d4edda; color: #155724; }
        .negative { background: #f8d7da; color: #721c24; }
        .neutral { background: #e2e3e5; color: #383d41; }
        .error { background: #f8d7da; color: #721c24; }
    </style>
</head>
<body>
    <h1>Tweet Sentiment Analyzer</h1>
    <textarea id="tweet" rows="4" placeholder="Enter a tweet..."></textarea>
    <button onclick="analyze()">Analyze Sentiment</button>
    <div id="result"></div>
    
    <script>
        async function analyze() {
            const tweet = document.getElementById('tweet').value;
            if (!tweet.trim()) {
                alert('Please enter a tweet to analyze');
                return;
            }
            
            const resultDiv = document.getElementById('result');
            resultDiv.className = 'result';
            resultDiv.innerHTML = 'Analyzing...';
            
            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({tweet: tweet})
                });
                
                if (!response.ok) {
                    throw new Error('Server error');
                }
                
                const data = await response.json();
                let sentimentClass = 'positive'; 
                let sentimentText = 'Positive ';

                if (data.sentiment === 'negative') {
                    sentimentClass = 'negative';
                    sentimentText = 'Negative ';

                } else if (data.error) {
                    sentimentClass = 'error';
                    sentimentText = 'Error: ' + data.error;
                }
                
                resultDiv.className = 'result ' + sentimentClass;
                resultDiv.innerHTML = '<h2>' + sentimentText + '</h2>';
                
            } catch (error) {
                resultDiv.className = 'result error';
                resultDiv.innerHTML = '<h2>Error: Could not analyze sentiment</h2>';
            }
        }
        
        // Allow pressing Enter to submit (while holding Shift for new line)
        document.getElementById('tweet').addEventListener('keypress', function(e) {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                analyze();
            }
        });
    </script>
</body>
</html>
"""

@app.route('/')
def home():
    return render_template_string(HTML)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if pipeline is None:
            return jsonify({'error': 'Model not loaded properly'}), 500
        
        data = request.get_json()
        if not data or 'tweet' not in data:
            return jsonify({'error': 'No tweet provided'}), 400
        
        tweet = data['tweet']
        if not tweet.strip():
            return jsonify({'error': 'Empty tweet'}), 400
        
        # Make prediction
        prediction = pipeline.predict([tweet])[0]
        
        return jsonify({'sentiment': prediction})
        
    except Exception as e:
        print(f"Prediction error: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("\n✓ Open: http://127.0.0.1:5000\n")
    app.run(debug=True)