"""
Annotate CNN/Daily Mail dataset with emotion labels using NRCLex.
"""

import spacy
from nrclex import NRCLex
from datasets import load_dataset
import pickle
from pathlib import Path
from tqdm import tqdm
import numpy as np

class EmotionAnnotator:
    """Annotate text with emotions using lemmatized NRCLex."""
    
    def __init__(self):
        """Initialize spaCy and NRCLex."""
        print("Loading spaCy model...")
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            print("Downloading spaCy model...")
            import subprocess
            subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
            self.nlp = spacy.load("en_core_web_sm")
        
        print("SpaCy model loaded!")
        
        # Emotions to track (8 Plutchik emotions)
        self.emotions = [
            'fear', 'anger', 'anticipation', 'trust',
            'surprise', 'sadness', 'disgust', 'joy'
        ]
        
        # Sentiments
        self.sentiments = ['negative', 'positive']
    
    def lemmatize_text(self, text):
        """Lemmatize text using spaCy."""
        doc = self.nlp(text.lower())
        return " ".join([token.lemma_ for token in doc if not token.is_punct])
    
    def get_emotions(self, text):
        """
        Extract emotion labels from text.
        
        Returns:
            dict: Emotion frequencies and sentiment scores
        """
        # Lemmatize first (critical for accuracy!)
        lemmatized_text = self.lemmatize_text(text)
        
        # Get NRCLex analysis
        emotion_obj = NRCLex(lemmatized_text)
        
        # Extract emotion frequencies
        emotion_freq = emotion_obj.affect_frequencies
        
        result = {
            'emotion_frequencies': {emotion: emotion_freq.get(emotion, 0.0) 
                                   for emotion in self.emotions},
            'sentiment_scores': {
                'negative': emotion_freq.get('negative', 0.0),
                'positive': emotion_freq.get('positive', 0.0)
            },
            'emotion_words': emotion_obj.affect_dict,  # Words and their emotions
            'total_emotion_words': len(emotion_obj.affect_list)
        }
        
        return result
    
    def calculate_emotion_density(self, text, emotions):
        """Calculate emotion density (ED) = emotion_words / total_words."""
        words = text.split()
        total_words = len(words)
        emotion_words = emotions['total_emotion_words']
        
        return emotion_words / total_words if total_words > 0 else 0.0
    
    def annotate_dataset(self, dataset, split='test', max_samples=None):
        """
        Annotate a dataset split with emotions.
        
        Args:
            dataset: HuggingFace dataset
            split: 'train', 'validation', or 'test'
            max_samples: Limit samples (for testing)
        """
        data = dataset[split]
        if max_samples:
            data = data.select(range(max_samples))
        
        print(f"\nAnnotating {len(data)} {split} samples with emotions...")
        
        annotated_samples = []
        
        for idx in tqdm(range(len(data))):
            sample = data[idx]
            
            # Get emotions for document and summary
            doc_emotions = self.get_emotions(sample['article'])
            sum_emotions = self.get_emotions(sample['highlights'])
            
            # Calculate densities
            doc_density = self.calculate_emotion_density(sample['article'], doc_emotions)
            sum_density = self.calculate_emotion_density(sample['highlights'], sum_emotions)
            
            annotated_samples.append({
                'id': sample['id'],
                'article': sample['article'],
                'summary': sample['highlights'],
                'document_emotions': doc_emotions,
                'summary_emotions': sum_emotions,
                'document_emotion_density': doc_density,
                'summary_emotion_density': sum_density
            })
        
        return annotated_samples

def save_annotations(annotations, output_path):
    """Save annotations to pickle file."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'wb') as f:
        pickle.dump(annotations, f)
    print(f"\nAnnotations saved to {output_path}")

if __name__ == "__main__":
    # Get project root directory
    project_root = Path(__file__).parent.parent.parent
    
    # Load dataset
    print("Loading CNN/Daily Mail dataset...")
    dataset = load_dataset("cnn_dailymail", "3.0.0", cache_dir=str(project_root / "data/raw"))
    
    # Initialize annotator
    annotator = EmotionAnnotator()
    
    # Annotate test set first (for EDA)
    print("\n" + "="*60)
    print("ANNOTATING TEST SET")
    print("="*60)
    test_annotations = annotator.annotate_dataset(
        dataset, 
        split='test',
        max_samples=100  # Start with 100 for testing, remove to process all
    )
    
    # Save
    output_path = project_root / "data/processed/test_emotions.pkl"
    save_annotations(test_annotations, str(output_path))
    
    # Show sample
    sample = test_annotations[0]
    print("\n" + "="*60)
    print("SAMPLE ANNOTATION:")
    print("="*60)
    print(f"Document Emotions: {sample['document_emotions']['emotion_frequencies']}")
    print(f"Summary Emotions:  {sample['summary_emotions']['emotion_frequencies']}")
    print(f"Document ED: {sample['document_emotion_density']:.3f}")
    print(f"Summary ED:  {sample['summary_emotion_density']:.3f}")
    print("="*60)
    
    print("\nTest set annotated! Next step: Run EDA notebook (notebooks/01_eda.ipynb)")
    print("\nTo annotate full dataset, remove max_samples parameter and run again.")
