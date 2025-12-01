"""
Sentiment-Aware BART model with emotion conditioning.
"""

import torch
import torch.nn as nn
from transformers import BartForConditionalGeneration, BartTokenizer

class SentimentAwareBART(nn.Module):
    """BART model with emotion conditioning support."""
    
    def __init__(self, model_name="facebook/bart-large-cnn"):
        """Initialize sentiment-aware BART."""
        super().__init__()
        
        print(f"Loading base model: {model_name}")
        self.model = BartForConditionalGeneration.from_pretrained(model_name)
        self.tokenizer = BartTokenizer.from_pretrained(model_name)
        
        # Add special tokens
        special_tokens = {
            'additional_special_tokens': ['[emotions]', '[summary]']
        }
        num_added = self.tokenizer.add_special_tokens(special_tokens)
        print(f"Added {num_added} special tokens")
        
        # Resize embeddings
        self.model.resize_token_embeddings(len(self.tokenizer))
        print(f"Vocabulary size: {len(self.tokenizer)}")
        
        print("Sentiment-Aware BART initialized!")
    
    def forward(self, input_ids, attention_mask, labels=None):
        """Forward pass."""
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        return outputs
    
    def generate(self, input_ids, attention_mask, max_length=142, num_beams=4):
        """Generate summary with emotion conditioning."""
        outputs = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=max_length,
            num_beams=num_beams,
            length_penalty=2.0,
            early_stopping=True
        )
        return outputs
    
    def generate_with_emotion_control(self, document, target_emotions, max_length=142):
        """
        Generate summary with target emotion control.
        
        Args:
            document: Source document text
            target_emotions: List of target emotion words
            max_length: Maximum summary length
        
        Returns:
            Generated summary string
        """
        # Format emotion chain
        emotion_chain = " | ".join(target_emotions) if target_emotions else ""
        
        # Create emotion-conditioned input
        conditioned_input = f"[emotions] {emotion_chain} [summary] {document}"
        
        # Tokenize
        inputs = self.tokenizer(
            conditioned_input,
            max_length=1024,
            truncation=True,
            return_tensors="pt"
        )
        
        # Generate
        with torch.no_grad():
            summary_ids = self.generate(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                max_length=max_length
            )
        
        # Decode
        summary = self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        return summary
    
    def save_model(self, output_dir):
        """Save model and tokenizer."""
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        print(f"Model saved to {output_dir}")
    
    @classmethod
    def load_model(cls, model_dir):
        """Load trained model."""
        model = cls.__new__(cls)
        super(SentimentAwareBART, model).__init__()
        
        model.model = BartForConditionalGeneration.from_pretrained(model_dir)
        model.tokenizer = BartTokenizer.from_pretrained(model_dir)
        
        print(f"Model loaded from {model_dir}")
        return model

if __name__ == "__main__":
    # Test model initialization
    print("Testing Sentiment-Aware BART...")
    model = SentimentAwareBART()
    
    # Test generation
    test_doc = "The team won the championship after an exciting final match."
    
    print("\n" + "="*60)
    print("TEST GENERATION:")
    print("="*60)
    
    # Neutral
    print("\nNeutral (no emotion control):")
    summary = model.generate_with_emotion_control(test_doc, [])
    print(f"  {summary}")
    
    # Positive
    print("\nPositive emotion control:")
    summary = model.generate_with_emotion_control(test_doc, ["victory", "celebration", "joy"])
    print(f"  {summary}")
    
    # Negative
    print("\nNegative emotion control:")
    summary = model.generate_with_emotion_control(test_doc, ["concern", "worry", "anxiety"])
    print(f"  {summary}")
    
    print("\nModel test complete!")
