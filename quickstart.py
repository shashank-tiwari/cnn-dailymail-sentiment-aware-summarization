"""
Quick Start Script for Sentiment-Aware Summarization Project
Run this first to verify your setup!
"""

import sys
import subprocess

def check_package(package_name):
    """Check if a package is installed"""
    try:
        __import__(package_name)
        print(f"{package_name} is installed")
        return True
    except ImportError:
        print(f"{package_name} is NOT installed")
        return False

def main():
    print("=" * 60)
    print("SENTIMENT-AWARE SUMMARIZATION - QUICK START CHECK")
    print("=" * 60)
    print()
    
    # Check Python version
    print(f"Python version: {sys.version}")
    if sys.version_info < (3, 8):
        print("Warning: Python 3.8+ recommended")
    print()
    
    # Check critical packages
    print("Checking critical packages...")
    packages = [
        "torch",
        "transformers",
        "datasets",
        "nltk",
        "spacy",
        "rouge_score",
        "bert_score",
        "nrclex",
        "pandas",
        "numpy",
        "matplotlib",
        "tqdm"
    ]
    
    all_installed = True
    for pkg in packages:
        if not check_package(pkg):
            all_installed = False
    
    print()
    
    if all_installed:
        print("=" * 60)
        print("ALL PACKAGES INSTALLED SUCCESSFULLY!")
        print("=" * 60)
        print()
        print("Next steps:")
        print("1. Download spaCy model: python -m spacy download en_core_web_sm")
        print("2. Download NLTK data: python -c \"import nltk; nltk.download('punkt')\"")
        print("3. Start with: python src/data_preparation/load_dataset.py")
        print()
        print("Full guide: See IMPLEMENTATION_GUIDE.md")
    else:
        print("=" * 60)
        print("SOME PACKAGES MISSING")
        print("=" * 60)
        print()
        print("Please run: pip install -r requirements.txt")
    
    print()
    print("=" * 60)

if __name__ == "__main__":
    main()
