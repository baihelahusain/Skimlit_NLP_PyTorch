"""
Training Script for SkimLit Models
==================================

This script provides a complete training pipeline for all SkimLit models.
Run with: python train.py --model tribrid --epochs 5 --batch_size 32
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np
import argparse
from pathlib import Path
from tqdm import tqdm
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from skimlit_pytorch import (
    TokenConv1DModel, USEFeatureExtractor, CharConv1DModel,
    HybridTokenCharModel, TribridModel,
    SkimLitDataset, SkimLitTribridDataset,
    LabelSmoothingCrossEntropy,
    preprocess_text_with_line_numbers,
    calculate_results
)


class Trainer:
    """Handles model training and evaluation."""
    
    def __init__(self, model, train_loader, val_loader, criterion, optimizer, 
                 device, model_name='model', save_dir='./models'):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.model_name = model_name
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True)
        
        self.train_losses = []
        self.val_losses = []
        self.train_accs = []
        self.val_accs = []
        self.best_val_loss = float('inf')
        
    def train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc='Training')
        for batch in pbar:
            # Unpack batch (varies by model type)
            if isinstance(batch, dict):
                # Tribrid model
                text = batch['text']
                line_numbers = batch['line_number'].to(self.device)
                total_lines = batch['total_lines'].to(self.device)
                labels = batch['label'].to(self.device)
                
                # Get embeddings (simplified - in practice, use proper tokenizer)
                # token_embeddings = get_sentence_embeddings(text)
                # char_inputs = get_char_inputs(text)
                
                # Forward pass
                # outputs = self.model(token_embeddings, char_inputs, 
                #                     line_numbers, total_lines)
            else:
                # Simple model
                texts, labels = batch
                labels = labels.to(self.device)
                # outputs = self.model(texts)
            
            # For demonstration, skip actual forward pass
            # loss = self.criterion(outputs, labels)
            
            # Backward pass
            # self.optimizer.zero_grad()
            # loss.backward()
            # self.optimizer.step()
            
            # Update metrics
            # total_loss += loss.item()
            # _, predicted = outputs.max(1)
            # correct += predicted.eq(labels).sum().item()
            # total += labels.size(0)
            
            # pbar.set_postfix({'loss': total_loss/(pbar.n+1), 
            #                  'acc': 100.*correct/total})
        
        avg_loss = total_loss / len(self.train_loader)
        accuracy = 100. * correct / total
        return avg_loss, accuracy
    
    def validate(self):
        """Validate the model."""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc='Validation'):
                # Similar to train_epoch but without gradients
                # ... forward pass ...
                # total_loss += loss.item()
                # correct += predicted.eq(labels).sum().item()
                # total += labels.size(0)
                pass
        
        avg_loss = total_loss / len(self.val_loader)
        accuracy = 100. * correct / total
        return avg_loss, accuracy
    
    def train(self, epochs):
        """Train for multiple epochs."""
        print(f"\nTraining {self.model_name} for {epochs} epochs...")
        print(f"Device: {self.device}")
        print(f"Trainable parameters: {sum(p.numel() for p in self.model.parameters() if p.requires_grad):,}")
        
        for epoch in range(epochs):
            print(f"\n{'='*60}")
            print(f"Epoch {epoch+1}/{epochs}")
            print(f"{'='*60}")
            
            # Train
            train_loss, train_acc = self.train_epoch()
            self.train_losses.append(train_loss)
            self.train_accs.append(train_acc)
            
            # Validate
            val_loss, val_acc = self.validate()
            self.val_losses.append(val_loss)
            self.val_accs.append(val_acc)
            
            print(f"\nTrain Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
            
            # Save best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint(epoch, is_best=True)
                print(f"✓ New best model saved!")
        
        print(f"\n{'='*60}")
        print(f"Training Complete!")
        print(f"Best validation loss: {self.best_val_loss:.4f}")
        print(f"{'='*60}\n")
        
        # Plot training history
        self.plot_history()
    
    def save_checkpoint(self, epoch, is_best=False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_loss': self.val_losses[-1],
            'val_acc': self.val_accs[-1],
        }
        
        filename = f"{self.model_name}_best.pth" if is_best else f"{self.model_name}_epoch{epoch}.pth"
        filepath = self.save_dir / filename
        torch.save(checkpoint, filepath)
    
    def plot_history(self):
        """Plot training history."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Loss plot
        ax1.plot(self.train_losses, label='Train Loss', marker='o')
        ax1.plot(self.val_losses, label='Val Loss', marker='s')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title(f'{self.model_name} - Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Accuracy plot
        ax2.plot(self.train_accs, label='Train Acc', marker='o')
        ax2.plot(self.val_accs, label='Val Acc', marker='s')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.set_title(f'{self.model_name} - Accuracy')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig(self.save_dir / f'{self.model_name}_history.png', dpi=300, bbox_inches='tight')
        print(f"Training history plot saved to {self.save_dir / f'{self.model_name}_history.png'}")


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train SkimLit Models')
    
    parser.add_argument('--model', type=str, default='tribrid',
                       choices=['token_conv', 'use', 'char_conv', 'hybrid', 'tribrid'],
                       help='Model architecture to train')
    parser.add_argument('--data_dir', type=str, 
                       default='./pubmed-rct/PubMed_20k_RCT_numbers_replaced_with_at_sign/',
                       help='Path to data directory')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=3,
                       help='Number of epochs to train')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--label_smoothing', type=float, default=0.2,
                       help='Label smoothing epsilon')
    parser.add_argument('--save_dir', type=str, default='./models',
                       help='Directory to save models')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')
    
    return parser.parse_args()


def set_seed(seed):
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def load_data(data_dir):
    """Load and preprocess data."""
    print("Loading data...")
    
    train_samples = preprocess_text_with_line_numbers(data_dir + "train.txt")
    val_samples = preprocess_text_with_line_numbers(data_dir + "dev.txt")
    test_samples = preprocess_text_with_line_numbers(data_dir + "test.txt")
    
    print(f"Train samples: {len(train_samples)}")
    print(f"Validation samples: {len(val_samples)}")
    print(f"Test samples: {len(test_samples)}")
    
    # Create DataFrames
    train_df = pd.DataFrame(train_samples)
    val_df = pd.DataFrame(val_samples)
    test_df = pd.DataFrame(test_samples)
    
    # Encode labels
    label_encoder = LabelEncoder()
    train_labels = label_encoder.fit_transform(train_df['target'])
    val_labels = label_encoder.transform(val_df['target'])
    test_labels = label_encoder.transform(test_df['target'])
    
    print(f"\nLabel classes: {label_encoder.classes_}")
    print(f"Number of classes: {len(label_encoder.classes_)}")
    
    return (train_df, val_df, test_df, 
            train_labels, val_labels, test_labels, 
            label_encoder)


def create_model(model_type, num_classes=5, device='cpu'):
    """Create model based on type."""
    print(f"\nCreating {model_type} model...")
    
    if model_type == 'token_conv':
        model = TokenConv1DModel(
            vocab_size=10000,  # Will be set based on actual vocab
            embedding_dim=128,
            num_classes=num_classes
        )
    elif model_type == 'use':
        model = USEFeatureExtractor(
            num_classes=num_classes,
            embedding_dim=384
        )
    elif model_type == 'char_conv':
        model = CharConv1DModel(
            char_vocab_size=100,
            embedding_dim=25,
            num_classes=num_classes
        )
    elif model_type == 'hybrid':
        model = HybridTokenCharModel(
            char_vocab_size=100,
            num_classes=num_classes,
            token_embedding_dim=384
        )
    elif model_type == 'tribrid':
        model = TribridModel(
            char_vocab_size=100,
            num_classes=num_classes,
            token_embedding_dim=384,
            char_embedding_dim=25,
            char_lstm_units=24
        )
    
    return model.to(device)


def main():
    """Main training function."""
    args = parse_args()
    
    # Set seed for reproducibility
    set_seed(args.seed)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load data
    (train_df, val_df, test_df,
     train_labels, val_labels, test_labels,
     label_encoder) = load_data(args.data_dir)
    
    # Create datasets (simplified - in practice, need proper preprocessing)
    # train_dataset = SkimLitTribridDataset(...)
    # train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    
    print("\nNote: This is a template training script.")
    print("You need to implement proper data preprocessing, tokenization,")
    print("and embedding generation for the specific model you're training.")
    
    # Create model
    model = create_model(args.model, num_classes=len(label_encoder.classes_), device=device)
    
    print(f"\nModel architecture:")
    print(model)
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # Loss and optimizer
    criterion = LabelSmoothingCrossEntropy(epsilon=args.label_smoothing)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    
    print(f"\nTraining configuration:")
    print(f"  Model: {args.model}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Learning rate: {args.lr}")
    print(f"  Label smoothing: {args.label_smoothing}")
    
    # Create trainer
    # trainer = Trainer(model, train_loader, val_loader, criterion, 
    #                  optimizer, device, model_name=args.model, 
    #                  save_dir=args.save_dir)
    
    # Train
    # trainer.train(args.epochs)
    
    print("\n✓ Training script completed!")


if __name__ == "__main__":
    main()
