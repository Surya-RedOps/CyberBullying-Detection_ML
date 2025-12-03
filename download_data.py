#!/usr/bin/env python3
"""
Data Download Script for Cyberbullying Detection Project
Downloads datasets from Kaggle and other sources
"""

import os
import sys
import requests
import zipfile
import pandas as pd
from pathlib import Path
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DataDownloader:
    def __init__(self, data_dir: str = "data/raw"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
    def download_kaggle_dataset(self, dataset_name: str, filename: str) -> bool:
        """Download dataset using Kaggle API if available"""
        try:
            import kaggle
            logger.info(f"Downloading {dataset_name} using Kaggle API...")
            kaggle.api.dataset_download_files(dataset_name, path=self.data_dir, unzip=True)
            return True
        except Exception as e:
            logger.warning(f"Kaggle API failed: {e}")
            return False
    
    def download_from_url(self, url: str, filename: str) -> bool:
        """Download file from direct URL"""
        try:
            logger.info(f"Downloading {filename} from URL...")
            response = requests.get(url, stream=True)
            response.raise_for_status()
            
            filepath = self.data_dir / filename
            with open(filepath, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            
            logger.info(f"Downloaded {filename} successfully")
            return True
        except Exception as e:
            logger.error(f"URL download failed: {e}")
            return False
    
    def create_sample_data(self, filename: str, samples: list) -> None:
        """Create sample data if downloads fail"""
        logger.info(f"Creating sample data: {filename}")
        df = pd.DataFrame(samples)
        df.to_csv(self.data_dir / filename, index=False)
    
    def download_cyber_trolls_dataset(self) -> bool:
        """Download Dataset for Detection of Cyber-Trolls"""
        dataset_name = "dataturks/dataset-for-detection-of-cyber-trolls"
        filename = "Dataset for Detection of Cyber-Trolls.csv"
        
        # Try Kaggle API first
        if self.download_kaggle_dataset(dataset_name, filename):
            return True
        
        # Create sample data if download fails
        sample_data = [
            {"content": "You are such an idiot, nobody likes you", "label": 1},
            {"content": "Great job on your presentation today!", "label": 0},
            {"content": "Kill yourself, you worthless piece of trash", "label": 1},
            {"content": "Thanks for helping me with the homework", "label": 0},
            {"content": "You're so ugly, no wonder you have no friends", "label": 1},
            {"content": "Have a wonderful day!", "label": 0},
            {"content": "Go die in a hole, loser", "label": 1},
            {"content": "Congratulations on your achievement", "label": 0},
            {"content": "You should just disappear forever", "label": 1},
            {"content": "Looking forward to working with you", "label": 0}
        ]
        
        self.create_sample_data(filename, sample_data)
        logger.warning("Using sample data. For real dataset, setup Kaggle API or download manually")
        return False
    
    def download_cyberbullying_tweets_dataset(self) -> bool:
        """Download Cyberbullying Dataset"""
        dataset_name = "saurabhshahane/cyberbullying-dataset"
        filename = "cyberbullying_tweets.csv"
        
        # Try Kaggle API first
        if self.download_kaggle_dataset(dataset_name, filename):
            return True
        
        # Create sample data if download fails
        sample_data = [
            {"tweet_text": "I hate you so much, you deserve to die", "cyberbullying_type": "religion"},
            {"tweet_text": "Beautiful sunset today, feeling grateful", "cyberbullying_type": "not_cyberbullying"},
            {"tweet_text": "Women are so stupid and worthless", "cyberbullying_type": "gender"},
            {"tweet_text": "Excited about the new movie release", "cyberbullying_type": "not_cyberbullying"},
            {"tweet_text": "All people from that country are terrorists", "cyberbullying_type": "ethnicity"},
            {"tweet_text": "Thanks for the birthday wishes everyone", "cyberbullying_type": "not_cyberbullying"},
            {"tweet_text": "You're too fat to wear that dress", "cyberbullying_type": "other_cyberbullying"},
            {"tweet_text": "Great weather for a picnic today", "cyberbullying_type": "not_cyberbullying"},
            {"tweet_text": "Your age makes you completely useless", "cyberbullying_type": "age"},
            {"tweet_text": "Love spending time with family", "cyberbullying_type": "not_cyberbullying"}
        ]
        
        self.create_sample_data(filename, sample_data)
        logger.warning("Using sample data. For real dataset, setup Kaggle API or download manually")
        return False
    
    def verify_downloads(self) -> bool:
        """Verify that datasets were downloaded successfully"""
        required_files = [
            "Dataset for Detection of Cyber-Trolls.csv",
            "cyberbullying_tweets.csv"
        ]
        
        all_exist = True
        for filename in required_files:
            filepath = self.data_dir / filename
            if filepath.exists():
                logger.info(f"✓ {filename} found")
                # Show basic info about the dataset
                try:
                    df = pd.read_csv(filepath)
                    logger.info(f"  Shape: {df.shape}")
                    logger.info(f"  Columns: {list(df.columns)}")
                except Exception as e:
                    logger.error(f"  Error reading {filename}: {e}")
            else:
                logger.error(f"✗ {filename} not found")
                all_exist = False
        
        return all_exist

def main():
    """Main function to download all datasets"""
    print("=" * 60)
    print("CYBERBULLYING DETECTION - DATA DOWNLOAD")
    print("=" * 60)
    
    downloader = DataDownloader()
    
    print("\n1. Setting up Kaggle API (if available)...")
    try:
        import kaggle
        print("✓ Kaggle API is available")
    except ImportError:
        print("✗ Kaggle API not found. Install with: pip install kaggle")
        print("  Or download datasets manually from:")
        print("  - https://www.kaggle.com/datasets/dataturks/dataset-for-detection-of-cyber-trolls")
        print("  - https://www.kaggle.com/datasets/saurabhshahane/cyberbullying-dataset")
    
    print("\n2. Downloading Dataset 1: Cyber-Trolls Detection...")
    downloader.download_cyber_trolls_dataset()
    
    print("\n3. Downloading Dataset 2: Cyberbullying Tweets...")
    downloader.download_cyberbullying_tweets_dataset()
    
    print("\n4. Verifying downloads...")
    success = downloader.verify_downloads()
    
    if success:
        print("\n✓ All datasets downloaded successfully!")
    else:
        print("\n⚠ Some datasets missing. Check logs above.")
        print("\nMANUAL DOWNLOAD INSTRUCTIONS:")
        print("1. Go to https://www.kaggle.com/datasets/dataturks/dataset-for-detection-of-cyber-trolls")
        print("2. Download and extract to data/raw/")
        print("3. Go to https://www.kaggle.com/datasets/saurabhshahane/cyberbullying-dataset")
        print("4. Download and extract to data/raw/")
    
    print("\nNext steps:")
    print("- Run: python main.py")
    print("- Or explore: jupyter notebook notebooks/")

if __name__ == "__main__":
    main()