"""
Load and prepare the CNN/Daily Mail dataset.
"""

from datasets import load_dataset
import os
from pathlib import Path

def load_cnn_dailymail(cache_dir="../data/raw"):
    """
    Load CNN/Daily Mail v3.0.0 dataset.
    
    Returns:
        dict: Contains 'train', 'validation', 'test' splits
    """
    print("Loading CNN/Daily Mail dataset...")
    print("This may take 15-30 minutes on first run (downloading ~1.5GB)")
    
    # Create cache directory
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    
    # Load dataset
    dataset = load_dataset(
        "cnn_dailymail",
        "3.0.0",
        cache_dir=cache_dir
    )
    
    print(f"\nDataset loaded successfully!")
    print(f"  Train:      {len(dataset['train']):,} samples")
    print(f"  Validation: {len(dataset['validation']):,} samples")
    print(f"  Test:       {len(dataset['test']):,} samples")
    
    # Show sample
    print("\n" + "="*60)
    print("SAMPLE DOCUMENT:")
    print("="*60)
    sample = dataset['test'][0]
    print(f"Article (first 500 chars):\n{sample['article'][:500]}...\n")
    print(f"Summary:\n{sample['highlights']}\n")
    print("="*60)
    
    return dataset

if __name__ == "__main__":
    # Load dataset
    dataset = load_cnn_dailymail()
    
    print("\nDataset ready for emotion annotation!")
    print("\nNext step: Run emotion_annotator.py")
