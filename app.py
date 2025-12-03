#!/usr/bin/env python3
"""
Web Interface for Cyberbullying Detection
Uses the trained ML model
"""

import json
from pathlib import Path
from typing import Dict, Any
from ml_model import CyberbullyingMLModel

class MLCyberbullyingDetector:
    """ML-based cyberbullying detector"""
    
    def __init__(self):
        self.model = CyberbullyingMLModel()
        self.load_trained_model()
    
    def load_trained_model(self):
        """Load the trained model"""
        model_path = "models/ml_model.json"
        if Path(model_path).exists():
            try:
                self.model.load_model(model_path)
                print("✅ ML model loaded successfully")
            except Exception as e:
                print(f"❌ Error loading model: {e}")
                print("Please run 'python main.py' to train the model first")
                self.model = None
        else:
            print("❌ No trained model found")
            print("Please run 'python main.py' to train the model first")
            self.model = None
    
    def predict(self, text: str) -> Dict[str, Any]:
        """Predict cyberbullying using ML model"""
        if self.model is None or not self.model.is_trained:
            return {
                'text': text,
                'prediction': 'Model Not Available',
                'probability': 0.0,
                'confidence': 'Low',
                'risk_factors': ['Model not trained - run python main.py first']
            }
        
        try:
            return self.model.predict(text)
        except Exception as e:
            return {
                'text': text,
                'prediction': 'Error',
                'probability': 0.0,
                'confidence': 'Low',
                'risk_factors': [f'Prediction error: {str(e)}']
            }

def create_web_interface():
    """Create simple web interface"""
    detector = MLCyberbullyingDetector()
    
    print("🌐 Cyberbullying Detection Interface (ML Model)")
    print("=" * 40)
    
    while True:
        text = input("\nEnter text to analyze (or 'quit' to exit): ")
        if text.lower() == 'quit':
            break
        
        if not text.strip():
            print("Please enter some text to analyze")
            continue
        
        result = detector.predict(text)
        
        print("\nResult:")
        print(f"Text: {text}")
        print(f"Prediction: {result['prediction']} (probability: {result['probability']:.3f})")
        print(f"Confidence: {result['confidence']}")
        
        if result['risk_factors']:
            print(f"Risk Factors: {', '.join(result['risk_factors'])}")
        
        print("-" * 40)

def main():
    """Main function"""
    print("🛡️ CYBERBULLYING DETECTION - ML MODEL INTERFACE")
    print("=" * 50)
    
    create_web_interface()

if __name__ == "__main__":
    main()