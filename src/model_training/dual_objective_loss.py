"""
Dual-Objective Loss: L_total = L_semantic + λ * L_sentiment
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import RobertaTokenizer, RobertaForSequenceClassification

class DualObjectiveLoss(nn.Module):
    """
    Dual-objective loss combining semantic and sentiment losses.
    
    L_semantic: Standard cross-entropy for content accuracy
    L_sentiment: KL divergence between generated and reference sentiment
    """
    
    def __init__(self, lambda_param=1.0, sentiment_model="cardiffnlp/twitter-roberta-base-sentiment"):
        """
        Initialize dual-objective loss.
        
        Args:
            lambda_param: Weight for sentiment loss (λ)
            sentiment_model: Pre-trained sentiment classifier
        """
        super().__init__()
        
        self.lambda_param = lambda_param
        
        # Semantic loss (standard cross-entropy)
        self.semantic_loss = nn.CrossEntropyLoss(ignore_index=-100)
        
        # Load sentiment classifier (frozen)
        print(f"Loading sentiment classifier: {sentiment_model}")
        self.sentiment_tokenizer = RobertaTokenizer.from_pretrained(sentiment_model)
        self.sentiment_classifier = RobertaForSequenceClassification.from_pretrained(sentiment_model)
        
        # Freeze sentiment classifier
        for param in self.sentiment_classifier.parameters():
            param.requires_grad = False
        
        self.sentiment_classifier.eval()
        
        print(f"Dual-Objective Loss initialized (λ={lambda_param})")
    
    def get_sentiment_distribution(self, text, device):
        """
        Get sentiment distribution for text.
        
        Returns:
            torch.Tensor: Softmax probabilities [negative, neutral, positive]
        """
        inputs = self.sentiment_tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True
        ).to(device)
        
        with torch.no_grad():
            outputs = self.sentiment_classifier(**inputs)
            sentiment_probs = F.softmax(outputs.logits, dim=-1)
        
        return sentiment_probs
    
    def compute_semantic_loss(self, logits, labels):
        """
        Compute semantic loss (cross-entropy).
        
        Args:
            logits: Model output logits [batch, seq_len, vocab]
            labels: Target token IDs [batch, seq_len]
        
        Returns:
            torch.Tensor: Semantic loss value
        """
        # Reshape for cross-entropy
        logits_flat = logits.view(-1, logits.size(-1))
        labels_flat = labels.view(-1)
        
        loss = self.semantic_loss(logits_flat, labels_flat)
        return loss
    
    def compute_sentiment_loss(self, generated_text, reference_text, device):
        """
        Compute sentiment loss (KL divergence).
        
        Args:
            generated_text: List of generated summaries
            reference_text: List of reference summaries
            device: torch device
        
        Returns:
            torch.Tensor: Sentiment loss value
        """
        batch_size = len(generated_text)
        total_kl = 0.0
        
        for gen, ref in zip(generated_text, reference_text):
            # Get sentiment distributions
            gen_sentiment = self.get_sentiment_distribution(gen, device)
            ref_sentiment = self.get_sentiment_distribution(ref, device)
            
            # KL divergence: KL(ref || gen)
            kl_div = F.kl_div(
                gen_sentiment.log(),
                ref_sentiment,
                reduction='batchmean'
            )
            
            total_kl += kl_div
        
        avg_kl = total_kl / batch_size
        return avg_kl
    
    def forward(self, logits, labels, generated_text, reference_text, device):
        """
        Compute total loss.
        
        Args:
            logits: Model output logits
            labels: Target labels
            generated_text: Generated summaries (decoded)
            reference_text: Reference summaries
            device: torch device
        
        Returns:
            tuple: (total_loss, semantic_loss, sentiment_loss)
        """
        # Semantic loss
        l_semantic = self.compute_semantic_loss(logits, labels)
        
        # Sentiment loss
        l_sentiment = self.compute_sentiment_loss(generated_text, reference_text, device)
        
        # Total loss
        l_total = l_semantic + self.lambda_param * l_sentiment
        
        return l_total, l_semantic, l_sentiment

if __name__ == "__main__":
    # Test dual-objective loss
    print("Testing Dual-Objective Loss...")
    
    loss_fn = DualObjectiveLoss(lambda_param=1.0)
    
    # Dummy data
    batch_size = 2
    seq_len = 10
    vocab_size = 50000
    
    logits = torch.randn(batch_size, seq_len, vocab_size)
    labels = torch.randint(0, vocab_size, (batch_size, seq_len))
    
    generated = [
        "The team celebrated their amazing victory.",
        "Scientists announced a breakthrough discovery."
    ]
    reference = [
        "The team won the championship.",
        "Researchers made an important finding."
    ]
    
    device = "cpu"
    
    print("\nComputing loss...")
    total_loss, semantic_loss, sentiment_loss = loss_fn(
        logits, labels, generated, reference, device
    )
    
    print(f"\nSemantic Loss:  {semantic_loss.item():.4f}")
    print(f"Sentiment Loss: {sentiment_loss.item():.4f}")
    print(f"Total Loss:     {total_loss.item():.4f}")
    
    print("\nLoss computation successful!")
