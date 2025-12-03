#!/usr/bin/env python3
"""
Simple Rule-Based Cyberbullying Detector
Fast and accurate detection using pattern matching
"""

import json
import re
from pathlib import Path
from typing import Dict, Any

class SimpleCyberbullyingDetector:
    """Simple rule-based cyberbullying detector"""
    
    def __init__(self):
        self.toxic_words = {
            'kill', 'die', 'death', 'murder', 'hate', 'stupid', 'ugly', 'fat', 
            'loser', 'idiot', 'worthless', 'trash', 'garbage', 'pathetic', 
            'disgusting', 'freak', 'moron', 'dumb', 'useless', 'failure',
            'sick', 'gross', 'nasty', 'annoying', 'shut', 'up', 'fuck', 'shit'
        }
        
        self.positive_words = {
            'good', 'great', 'awesome', 'wonderful', 'amazing', 'excellent', 
            'fantastic', 'love', 'happy', 'joy', 'thanks', 'thank', 'help',
            'nice', 'beautiful', 'perfect', 'best', 'congratulations'
        }
        
        self.threat_patterns = [
            r'\bkill\s+yourself\b',
            r'\bgo\s+die\b',
            r'\bshut\s+up\b',
            r'\bi\s+hate\s+you\b'
        ]
    
    def predict(self, text: str) -> Dict[str, Any]:
        """Predict cyberbullying using rules"""
        text_lower = text.lower().strip()
        words = text_lower.split()
        
        if not text_lower:
            return {
                'prediction': 'Not Bullying',
                'probability': 0.0,
                'confidence': 'High',
                'risk_factors': []
            }
        
        # Score calculation
        toxic_score = 0
        positive_score = 0
        threat_score = 0
        caps_score = 0
        
        # Count toxic words
        toxic_found = [word for word in words if word in self.toxic_words]
        toxic_score = len(toxic_found) * 2
        
        # Count positive words
        positive_found = [word for word in words if word in self.positive_words]
        positive_score = len(positive_found)
        
        # Check threat patterns
        for pattern in self.threat_patterns:
            if re.search(pattern, text_lower):
                threat_score += 3
        
        # Check excessive caps
        if len(text) > 0:
            caps_ratio = sum(1 for c in text if c.isupper()) / len(text)
            if caps_ratio > 0.5:
                caps_score = 2
        
        # Check exclamations
        exclamation_score = min(text.count('!'), 3)
        
        # Final score
        bullying_score = toxic_score + threat_score + caps_score + exclamation_score
        total_score = bullying_score - positive_score
        
        # Decision logic
        if total_score >= 3:
            prediction = 'Bullying'
            probability = min(0.9, 0.5 + (total_score * 0.1))
        elif total_score >= 1:
            prediction = 'Bullying'
            probability = 0.6 + (total_score * 0.1)
        else:
            prediction = 'Not Bullying'
            probability = max(0.1, 0.5 - abs(total_score) * 0.1)
        
        # Risk factors
        risk_factors = []
        if toxic_found:
            risk_factors.append(f"toxic words: {', '.join(toxic_found[:3])}")
        if threat_score > 0:
            risk_factors.append("threatening language")
        if caps_score > 0:
            risk_factors.append("excessive caps")
        if exclamation_score > 1:
            risk_factors.append("multiple exclamations")
        
        confidence = 'High' if abs(probability - 0.5) > 0.3 else 'Medium'
        
        return {
            'text': text,
            'prediction': prediction,
            'probability': probability,
            'confidence': confidence,
            'risk_factors': risk_factors
        }
    
    def test_system(self):
        """Test the detection system"""
        test_cases = [
            ("kill yourself you worthless piece of trash", True),
            ("have a wonderful day everyone", False),
            ("you are so ugly and disgusting freak", True),
            ("thanks for helping me with this project", False),
            ("SHUT UP YOU STUPID MORON!!!", True),
            ("great job on your presentation today", False),
            ("i hate you go die in hole", True),
            ("hope you feel better soon", False),
            ("you are pathetic loser nobody likes you", True),
            ("looking forward to working with you", False)
        ]
        
        correct = 0
        total = len(test_cases)
        
        print("🔍 TESTING SIMPLE DETECTOR:")
        print("-" * 80)
        
        for text, expected_bullying in test_cases:
            result = self.predict(text)
            is_bullying = result['prediction'] == 'Bullying'
            is_correct = is_bullying == expected_bullying
            
            if is_correct:
                correct += 1
                status = "✅ Correct"
            else:
                status = "❌ Incorrect"
            
            print(f"Text: {text}")
            print(f"Prediction: {result['prediction']} (prob: {result['probability']:.3f})")
            print(f"Confidence: {result['confidence']}")
            if result['risk_factors']:
                print(f"Risk Factors: {', '.join(result['risk_factors'])}")
            print(f"{status}")
            print("-" * 80)
        
        accuracy = correct / total
        print(f"\n🎯 Test Accuracy: {accuracy:.1%} ({correct}/{total})")
        
        return accuracy
    
    def save_model(self):
        """Save the model configuration"""
        model_data = {
            'model_type': 'Rule-Based Detector',
            'toxic_words': list(self.toxic_words),
            'positive_words': list(self.positive_words),
            'threat_patterns': self.threat_patterns
        }
        
        models_dir = Path("models")
        models_dir.mkdir(exist_ok=True)
        
        with open(models_dir / "simple_detector.json", "w") as f:
            json.dump(model_data, f, indent=2)
        
        print("💾 Model saved to models/simple_detector.json")

def main():
    """Main function"""
    print("🛡️ SIMPLE CYBERBULLYING DETECTOR")
    print("=" * 50)
    
    detector = SimpleCyberbullyingDetector()
    
    # Test the system
    accuracy = detector.test_system()
    
    # Save model
    detector.save_model()
    
    print(f"\n✅ SIMPLE DETECTOR READY!")
    print(f"📈 Achieved Accuracy: {accuracy:.1%}")
    print(f"🚀 System ready for use!")

if __name__ == "__main__":
    main()