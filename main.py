#!/usr/bin/env python3
"""
Main Pipeline for Cyberbullying Detection Project
Trains and evaluates the ML model
"""

import subprocess
import sys
from pathlib import Path

def main():
    """Main function"""
    print("🛡️ CYBERBULLYING DETECTION SYSTEM")
    print("=" * 50)
    print("Training ML model...")
    
    try:
        result = subprocess.run([sys.executable, 'ml_model.py'], 
                              capture_output=True, text=True, cwd=Path.cwd())
        print(result.stdout)
        if result.stderr:
            print("Warnings:", result.stderr)
        
        print("\n✅ SYSTEM READY!")
        print("\nNext steps:")
        print("- Run: python app.py (for web interface)")
        print("- Check models/ folder for saved model")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()