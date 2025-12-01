"""
Evaluate baseline models (BART-CNN, PEGASUS-CNN) on emotion preservation.
"""

import torch
from transformers import BartForConditionalGeneration, BartTokenizer
from transformers import PegasusForConditionalGeneration, PegasusTokenizer
from datasets import load_dataset
import pickle
from tqdm import tqdm
import numpy as np
from rouge_score import rouge_scorer
from bert_score import score as bert_score
import sys
sys.path.append('..')
from data_preparation.emotion_annotator import EmotionAnnotator

class BaselineEvaluator:
    """Evaluate baseline summarization models."""
    
    def __init__(self, model_name="facebook/bart-large-cnn", device="cuda"):
        """
        Initialize evaluator.
        
        Args:
            model_name: HuggingFace model identifier
            device: 'cuda' or 'cpu'
        """
        self.device = device if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        
        print(f"Loading model: {model_name}...")
        
        if "bart" in model_name.lower():
            self.model = BartForConditionalGeneration.from_pretrained(model_name).to(self.device)
            self.tokenizer = BartTokenizer.from_pretrained(model_name)
        elif "pegasus" in model_name.lower():
            self.model = PegasusForConditionalGeneration.from_pretrained(model_name).to(self.device)
            self.tokenizer = PegasusTokenizer.from_pretrained(model_name)
        else:
            raise ValueError("Unsupported model type")
        
        self.model.eval()
        
        # Initialize emotion annotator
        self.emotion_annotator = EmotionAnnotator()
        
        # Initialize ROUGE scorer
        self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        
        print("Model loaded successfully!")
    
    def generate_summary(self, document, max_length=142, num_beams=4):
        """Generate summary for a document."""
        inputs = self.tokenizer(
            document,
            max_length=1024,
            truncation=True,
            return_tensors="pt"
        ).to(self.device)
        
        with torch.no_grad():
            summary_ids = self.model.generate(
                inputs['input_ids'],
                max_length=max_length,
                num_beams=num_beams,
                length_penalty=2.0,
                early_stopping=True
            )
        
        summary = self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        return summary
    
    def calculate_emotion_coherence(self, doc_emotions, sum_emotions):
        """
        Calculate emotion coherence accuracy.
        
        Emotions match if both have frequency > 0.
        """
        emotions = ['fear', 'anger', 'anticipation', 'trust', 
                   'surprise', 'sadness', 'disgust', 'joy']
        
        matches = 0
        total = 0
        
        for emotion in emotions:
            doc_has = doc_emotions['emotion_frequencies'][emotion] > 0
            sum_has = sum_emotions['emotion_frequencies'][emotion] > 0
            
            if doc_has:  # Only count if emotion present in document
                total += 1
                if sum_has:
                    matches += 1
        
        return matches / total if total > 0 else 0.0
    
    def evaluate_sample(self, document, reference_summary):
        """Evaluate a single sample."""
        # Generate summary
        generated_summary = self.generate_summary(document)
        
        # Get emotions
        doc_emotions = self.emotion_annotator.get_emotions(document)
        gen_emotions = self.emotion_annotator.get_emotions(generated_summary)
        ref_emotions = self.emotion_annotator.get_emotions(reference_summary)
        
        # Calculate emotion coherence
        coherence = self.calculate_emotion_coherence(doc_emotions, gen_emotions)
        
        # Calculate ROUGE
        rouge_scores = self.rouge_scorer.score(reference_summary, generated_summary)
        
        return {
            'generated_summary': generated_summary,
            'emotion_coherence': coherence,
            'rouge1': rouge_scores['rouge1'].fmeasure,
            'rouge2': rouge_scores['rouge2'].fmeasure,
            'rougeL': rouge_scores['rougeL'].fmeasure,
            'document_emotions': doc_emotions,
            'generated_emotions': gen_emotions
        }
    
    def evaluate_dataset(self, dataset, split='test', max_samples=100):
        """Evaluate model on dataset."""
        data = dataset[split]
        if max_samples:
            data = data.select(range(max_samples))
        
        print(f"\nEvaluating on {len(data)} samples...")
        
        results = []
        for idx in tqdm(range(len(data))):
            sample = data[idx]
            result = self.evaluate_sample(sample['article'], sample['highlights'])
            results.append(result)
        
        # Aggregate metrics
        avg_coherence = np.mean([r['emotion_coherence'] for r in results])
        avg_rouge1 = np.mean([r['rouge1'] for r in results])
        avg_rouge2 = np.mean([r['rouge2'] for r in results])
        avg_rougeL = np.mean([r['rougeL'] for r in results])
        
        print("\n" + "="*60)
        print("EVALUATION RESULTS:")
        print("="*60)
        print(f"Emotion Coherence: {avg_coherence*100:.2f}%")
        print(f"ROUGE-1:           {avg_rouge1*100:.2f}")
        print(f"ROUGE-2:           {avg_rouge2*100:.2f}")
        print(f"ROUGE-L:           {avg_rougeL*100:.2f}")
        print("="*60)
        
        return {
            'results': results,
            'metrics': {
                'emotion_coherence': avg_coherence,
                'rouge1': avg_rouge1,
                'rouge2': avg_rouge2,
                'rougeL': avg_rougeL
            }
        }

if __name__ == "__main__":
    # Load dataset
    print("Loading CNN/Daily Mail dataset...")
    dataset = load_dataset("cnn_dailymail", "3.0.0", cache_dir="../../data/raw")
    
    # Evaluate BART-CNN
    print("\n" + "="*60)
    print("EVALUATING BART-LARGE-CNN")
    print("="*60)
    bart_evaluator = BaselineEvaluator("facebook/bart-large-cnn")
    bart_results = bart_evaluator.evaluate_dataset(dataset, split='test', max_samples=100)
    
    # Save results
    with open("../../results/baseline/bart_cnn_results.pkl", "wb") as f:
        pickle.dump(bart_results, f)
    
    print("\nBaseline evaluation complete!")
    print("Expected: ~45% emotion coherence (confirms the problem exists)")
