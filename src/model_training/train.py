"""
Training script with dual-objective loss.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import get_linear_schedule_with_warmup
from pathlib import Path
import json
from tqdm import tqdm
import pickle
from sentiment_aware_bart import SentimentAwareBART
from dual_objective_loss import DualObjectiveLoss

class EmotionConditionedDataset(Dataset):
    """Dataset with emotion-conditioned inputs."""
    
    def __init__(self, data_path, tokenizer, max_length=1024):
        """
        Load emotion-conditioned dataset.
        
        Args:
            data_path: Path to JSONL file with format:
                       {"input": "[emotions] chain [summary] document", 
                        "target": "reference_summary"}
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = []
        
        print(f"Loading dataset from {data_path}...")
        with open(data_path, 'r', encoding='utf-8') as f:
            for line in f:
                self.samples.append(json.loads(line))
        
        print(f"Loaded {len(self.samples)} samples")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Tokenize input
        inputs = self.tokenizer(
            sample['input'],
            max_length=self.max_length,
            truncation=True,
            padding='max_length',
            return_tensors='pt'
        )
        
        # Tokenize target
        labels = self.tokenizer(
            sample['target'],
            max_length=142,
            truncation=True,
            padding='max_length',
            return_tensors='pt'
        )
        
        return {
            'input_ids': inputs['input_ids'].squeeze(),
            'attention_mask': inputs['attention_mask'].squeeze(),
            'labels': labels['input_ids'].squeeze(),
            'target_text': sample['target']
        }

class Trainer:
    """Trainer with dual-objective loss."""
    
    def __init__(
        self,
        model,
        train_dataset,
        val_dataset,
        lambda_param=1.0,
        batch_size=4,
        learning_rate=3e-5,
        num_epochs=10,
        device='cuda',
        output_dir='../../models/sentiment_aware_bart'
    ):
        """Initialize trainer."""
        self.model = model.to(device)
        self.device = device
        self.num_epochs = num_epochs
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Data loaders
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0
        )
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0
        )
        
        # Loss function
        self.loss_fn = DualObjectiveLoss(lambda_param=lambda_param).to(device)
        
        # Optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate
        )
        
        # Scheduler
        total_steps = len(self.train_loader) * num_epochs
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=int(0.1 * total_steps),
            num_training_steps=total_steps
        )
        
        # Tracking
        self.best_val_loss = float('inf')
        self.training_history = []
        
        print(f"Trainer initialized:")
        print(f"  Device: {device}")
        print(f"  Batch size: {batch_size}")
        print(f"  Learning rate: {learning_rate}")
        print(f"  Lambda: {lambda_param}")
        print(f"  Epochs: {num_epochs}")
        print(f"  Training steps: {total_steps}")
    
    def train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        total_semantic = 0
        total_sentiment = 0
        
        progress_bar = tqdm(self.train_loader, desc="Training")
        
        for batch in progress_bar:
            # Move to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            target_texts = batch['target_text']
            
            # Forward pass
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            # Generate summaries for sentiment loss
            with torch.no_grad():
                generated_ids = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_length=142
                )
                generated_texts = [
                    self.model.tokenizer.decode(ids, skip_special_tokens=True)
                    for ids in generated_ids
                ]
            
            # Calculate loss
            loss, semantic_loss, sentiment_loss = self.loss_fn(
                outputs.logits,
                labels,
                generated_texts,
                target_texts,
                self.device
            )
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            self.scheduler.step()
            
            # Track metrics
            total_loss += loss.item()
            total_semantic += semantic_loss.item()
            total_sentiment += sentiment_loss.item()
            
            # Update progress bar
            progress_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'sem': f'{semantic_loss.item():.4f}',
                'sent': f'{sentiment_loss.item():.4f}'
            })
        
        avg_loss = total_loss / len(self.train_loader)
        avg_semantic = total_semantic / len(self.train_loader)
        avg_sentiment = total_sentiment / len(self.train_loader)
        
        return avg_loss, avg_semantic, avg_sentiment
    
    def validate(self):
        """Validate on validation set."""
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validating"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                target_texts = batch['target_text']
                
                # Forward pass
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                # Generate
                generated_ids = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_length=142
                )
                generated_texts = [
                    self.model.tokenizer.decode(ids, skip_special_tokens=True)
                    for ids in generated_ids
                ]
                
                # Calculate loss
                loss, _, _ = self.loss_fn(
                    outputs.logits,
                    labels,
                    generated_texts,
                    target_texts,
                    self.device
                )
                
                total_loss += loss.item()
        
        avg_loss = total_loss / len(self.val_loader)
        return avg_loss
    
    def train(self):
        """Full training loop."""
        print("\n" + "="*60)
        print("STARTING TRAINING")
        print("="*60)
        
        for epoch in range(self.num_epochs):
            print(f"\nEpoch {epoch + 1}/{self.num_epochs}")
            print("-" * 60)
            
            # Train
            train_loss, train_semantic, train_sentiment = self.train_epoch()
            
            # Validate
            val_loss = self.validate()
            
            # Log
            print(f"\nEpoch {epoch + 1} Results:")
            print(f"  Train Loss: {train_loss:.4f} (Sem: {train_semantic:.4f}, Sent: {train_sentiment:.4f})")
            print(f"  Val Loss:   {val_loss:.4f}")
            
            # Save history
            self.training_history.append({
                'epoch': epoch + 1,
                'train_loss': train_loss,
                'train_semantic': train_semantic,
                'train_sentiment': train_sentiment,
                'val_loss': val_loss
            })
            
            # Save best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                print(f"New best model! Saving...")
                self.save_checkpoint(f"best_model")
            
            # Save checkpoint
            if (epoch + 1) % 2 == 0:
                self.save_checkpoint(f"checkpoint_epoch_{epoch + 1}")
        
        print("\n" + "="*60)
        print("TRAINING COMPLETE!")
        print(f"Best validation loss: {self.best_val_loss:.4f}")
        print("="*60)
        
        # Save training history
        with open(self.output_dir / "training_history.pkl", 'wb') as f:
            pickle.dump(self.training_history, f)
    
    def save_checkpoint(self, name):
        """Save model checkpoint."""
        checkpoint_dir = self.output_dir / name
        self.model.save_model(checkpoint_dir)
        print(f"  Saved to {checkpoint_dir}")

if __name__ == "__main__":
    # NOTE: You need to create the emotion-conditioned dataset first!
    # This script expects data in format:
    # {"input": "[emotions] chain [summary] document", "target": "reference_summary"}
    
    print("Initialize Sentiment-Aware BART training...")
    print("\nIMPORTANT: Make sure you've created the modeling dataset first!")
    print("   Run: python build_modeling_dataset.py (to be created)")
    
    # Example usage (uncomment when dataset ready):
    """
    # Load model
    model = SentimentAwareBART()
    
    # Load datasets
    train_dataset = EmotionConditionedDataset(
        "../../data/modeling/train.jsonl",
        model.tokenizer
    )
    val_dataset = EmotionConditionedDataset(
        "../../data/modeling/val.jsonl",
        model.tokenizer
    )
    
    # Initialize trainer
    trainer = Trainer(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        lambda_param=1.0,  # Adjust for ablation study
        batch_size=4,
        learning_rate=3e-5,
        num_epochs=10,
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )
    
    # Train!
    trainer.train()
    """
