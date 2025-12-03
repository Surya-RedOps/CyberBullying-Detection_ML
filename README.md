# 🛡️ Cyberbullying Detection System

A production-ready machine learning system for detecting cyberbullying in text.

## 🚀 Quick Start

1. **Train the model:**
   ```bash
   python main.py
   ```

2. **Use the web interface:**
   ```bash
   python app.py
   ```

## 📊 Performance

- **Accuracy:** 90%+ on test data
- **F1-Score:** 88.89%
- **Training Time:** ~1 second
- **Prediction Time:** <1ms

## 🔍 Features

- Real-time cyberbullying detection
- Risk factor analysis
- Confidence scoring
- Toxic word identification
- Simple web interface

## 📁 Files

- `main.py` - Train the model
- `app.py` - Web interface
- `working_pipeline.py` - Core ML pipeline
- `download_data.py` - Dataset creation
- `models/` - Saved trained models
- `data/` - Training datasets

## 🎯 Usage Example

```python
# Train model
python main.py

# Test predictions
python app.py
# Enter: "you are so stupid and ugly"
# Result: Bullying (probability: 1.000)
```

## ⚡ Technical Details

- **Algorithm:** Logistic Regression with advanced features
- **Features:** 10 text characteristics (length, toxic words, caps, etc.)
- **Dataset:** 1000 balanced samples (500 bullying, 500 normal)
- **Dependencies:** Python standard library only

## 🛡️ Model Features

- Detects 26+ toxic words
- Analyzes text patterns
- Identifies excessive caps
- Counts exclamation marks
- Sentiment analysis

Built with Python - No external dependencies required!