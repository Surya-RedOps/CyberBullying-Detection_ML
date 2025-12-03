#!/usr/bin/env python3
"""
Machine Learning Model for Cyberbullying Detection
Uses Logistic Regression with TF-IDF features
"""

import csv
import json
import pickle
import re
from pathlib import Path
from typing import Dict, Any, List, Tuple
from collections import Counter
import math

class TFIDFVectorizer:
    """Simple TF-IDF vectorizer implementation"""
    
    def __init__(self, max_features=1000, min_df=2):
        self.max_features = max_features
        self.min_df = min_df
        self.vocabulary = {}
        self.idf_values = {}
        
    def _preprocess_text(self, text: str) -> List[str]:
        """Preprocess text into tokens"""
        text = text.lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        return text.split()
    
    def fit(self, texts: List[str]):
        """Fit the vectorizer on training texts"""
        # Count document frequencies
        doc_freq = Counter()
        all_tokens = []
        
        for text in texts:
            tokens = self._preprocess_text(text)
            all_tokens.extend(tokens)
            unique_tokens = set(tokens)
            for token in unique_tokens:
                doc_freq[token] += 1
        
        # Filter by min_df and max_features
        valid_tokens = [token for token, freq in doc_freq.items() if freq >= self.min_df]
        token_freq = Counter(all_tokens)
        most_common = [token for token, _ in token_freq.most_common() if token in valid_tokens]
        
        # Create vocabulary
        self.vocabulary = {token: idx for idx, token in enumerate(most_common[:self.max_features])}
        
        # Calculate IDF values
        n_docs = len(texts)
        for token in self.vocabulary:
            self.idf_values[token] = math.log(n_docs / doc_freq[token])
    
    def transform(self, texts: List[str]) -> List[List[float]]:
        """Transform texts to TF-IDF vectors"""
        vectors = []
        
        for text in texts:
            tokens = self._preprocess_text(text)
            token_counts = Counter(tokens)
            
            # Calculate TF-IDF vector
            vector = [0.0] * len(self.vocabulary)
            total_tokens = len(tokens)
            
            for token, count in token_counts.items():
                if token in self.vocabulary:
                    tf = count / total_tokens if total_tokens > 0 else 0
                    idf = self.idf_values[token]
                    tfidf = tf * idf
                    vector[self.vocabulary[token]] = tfidf
            
            vectors.append(vector)
        
        return vectors

class LogisticRegression:
    """Simple Logistic Regression implementation"""
    
    def __init__(self, learning_rate=0.01, max_iterations=1000):
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.weights = None
        self.bias = 0
    
    def _sigmoid(self, z):
        """Sigmoid activation function"""
        z = max(-500, min(500, z))  # Prevent overflow
        return 1 / (1 + math.exp(-z))
    
    def fit(self, X: List[List[float]], y: List[int]):
        """Train the logistic regression model"""
        n_samples = len(X)
        n_features = len(X[0]) if X else 0
        
        # Initialize weights
        self.weights = [0.0] * n_features
        self.bias = 0.0
        
        # Gradient descent
        for _ in range(self.max_iterations):
            # Forward pass
            predictions = []
            for i in range(n_samples):
                z = sum(X[i][j] * self.weights[j] for j in range(n_features)) + self.bias
                pred = self._sigmoid(z)
                predictions.append(pred)
            
            # Calculate gradients
            dw = [0.0] * n_features
            db = 0.0
            
            for i in range(n_samples):
                error = predictions[i] - y[i]
                db += error
                for j in range(n_features):
                    dw[j] += error * X[i][j]
            
            # Update weights
            for j in range(n_features):
                self.weights[j] -= self.learning_rate * dw[j] / n_samples
            self.bias -= self.learning_rate * db / n_samples
    
    def predict_proba(self, X: List[List[float]]) -> List[float]:
        """Predict probabilities"""
        probabilities = []
        for x in X:
            z = sum(x[j] * self.weights[j] for j in range(len(x))) + self.bias
            prob = self._sigmoid(z)
            probabilities.append(prob)
        return probabilities
    
    def predict(self, X: List[List[float]]) -> List[int]:
        """Make binary predictions"""
        probas = self.predict_proba(X)
        return [1 if p >= 0.5 else 0 for p in probas]

class CyberbullyingMLModel:
    """Complete ML model for cyberbullying detection"""
    
    def __init__(self):
        self.vectorizer = TFIDFVectorizer(max_features=500, min_df=2)
        self.classifier = LogisticRegression(learning_rate=0.1, max_iterations=500)
        self.is_trained = False
    
    def load_data(self, csv_path: str) -> Tuple[List[str], List[int]]:
        """Load data from CSV file"""
        texts = []
        labels = []
        
        with open(csv_path, 'r', encoding='utf-8') as file:
            reader = csv.DictReader(file)
            for row in reader:
                texts.append(row['tweet_text'])
                # Convert cyberbullying types to binary labels
                label = 0 if row['cyberbullying_type'] == 'not_cyberbullying' else 1
                labels.append(label)
        
        return texts, labels
    
    def train(self, csv_path: str):
        """Train the model on data from CSV"""
        print("Loading training data...")
        texts, labels = self.load_data(csv_path)
        
        print(f"Training on {len(texts)} samples...")
        
        # Fit vectorizer and transform texts
        print("Fitting TF-IDF vectorizer...")
        self.vectorizer.fit(texts)
        X = self.vectorizer.transform(texts)
        
        # Train classifier
        print("Training logistic regression...")
        self.classifier.fit(X, labels)
        
        self.is_trained = True
        print("Training completed!")
        
        # Calculate training accuracy
        predictions = self.classifier.predict(X)
        accuracy = sum(1 for i in range(len(labels)) if predictions[i] == labels[i]) / len(labels)
        print(f"Training accuracy: {accuracy:.3f}")
        
        return accuracy
    
    def predict(self, text: str) -> Dict[str, Any]:
        """Predict cyberbullying for a single text"""
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        
        # Transform text
        X = self.vectorizer.transform([text])
        
        # Get prediction and probability
        probability = self.classifier.predict_proba(X)[0]
        prediction = 1 if probability >= 0.5 else 0
        
        # Determine confidence
        confidence_score = abs(probability - 0.5) * 2
        if confidence_score > 0.4:
            confidence = "High"
        elif confidence_score > 0.1:
            confidence = "Medium"
        else:
            confidence = "Low"
        
        # Simple risk factor analysis
        risk_factors = []
        text_lower = text.lower()
        
        toxic_words = ['hate', 'stupid', 'ugly', 'kill', 'die', 'loser', 'idiot', 'worthless', 'fuck', 'shit', 'damn']
        found_toxic = [word for word in toxic_words if word in text_lower]
        if found_toxic:
            risk_factors.append(f"toxic words: {', '.join(found_toxic[:3])}")
        
        if text.count('!') > 2:
            risk_factors.append("excessive exclamation marks")
        
        caps_ratio = sum(1 for c in text if c.isupper()) / len(text) if text else 0
        if caps_ratio > 0.5:
            risk_factors.append("excessive capitalization")
        
        return {
            'text': text,
            'prediction': 'Bullying' if prediction == 1 else 'Not Bullying',
            'probability': probability,
            'confidence': confidence,
            'risk_factors': risk_factors
        }
    
    def save_model(self, model_path: str):
        """Save the trained model"""
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        
        model_data = {
            'vectorizer_vocab': self.vectorizer.vocabulary,
            'vectorizer_idf': self.vectorizer.idf_values,
            'vectorizer_config': {
                'max_features': self.vectorizer.max_features,
                'min_df': self.vectorizer.min_df
            },
            'classifier_weights': self.classifier.weights,
            'classifier_bias': self.classifier.bias,
            'is_trained': self.is_trained
        }
        
        with open(model_path, 'w') as f:
            json.dump(model_data, f, indent=2)
        
        print(f"Model saved to {model_path}")
    
    def load_model(self, model_path: str):
        """Load a trained model"""
        with open(model_path, 'r') as f:
            model_data = json.load(f)
        
        # Restore vectorizer
        self.vectorizer.vocabulary = model_data['vectorizer_vocab']
        self.vectorizer.idf_values = model_data['vectorizer_idf']
        self.vectorizer.max_features = model_data['vectorizer_config']['max_features']
        self.vectorizer.min_df = model_data['vectorizer_config']['min_df']
        
        # Restore classifier
        self.classifier.weights = model_data['classifier_weights']
        self.classifier.bias = model_data['classifier_bias']
        
        self.is_trained = model_data['is_trained']
        print(f"Model loaded from {model_path}")

def main():
    """Main training function"""
    print("🤖 CYBERBULLYING DETECTION - ML MODEL TRAINING")
    print("=" * 50)
    
    # Initialize model
    model = CyberbullyingMLModel()
    
    # Train model
    data_path = "data/raw/cyberbullying_tweets.csv"
    if not Path(data_path).exists():
        print(f"Error: Data file {data_path} not found!")
        return
    
    accuracy = model.train(data_path)
    
    # Save model
    model_path = "models/ml_model.json"
    Path("models").mkdir(exist_ok=True)
    model.save_model(model_path)
    
    # Test predictions
    print("\n🧪 Testing predictions:")
    test_cases = [
        "You are so stupid and ugly",
        "Have a wonderful day!",
        "Kill yourself, nobody likes you",
        "Thanks for helping me with this project"
    ]
    
    for text in test_cases:
        result = model.predict(text)
        print(f"\nText: '{text}'")
        print(f"Prediction: {result['prediction']} (prob: {result['probability']:.3f})")
        print(f"Confidence: {result['confidence']}")
        if result['risk_factors']:
            print(f"Risk factors: {', '.join(result['risk_factors'])}")
    
    print(f"\n✅ Model training completed with {accuracy:.1%} accuracy!")
    print(f"Model saved to: {model_path}")

if __name__ == "__main__":
    main()