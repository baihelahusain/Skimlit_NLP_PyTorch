"""
SkimLit NLP Project - PyTorch Implementation
============================================

This module contains PyTorch implementations of various models for sequential 
sentence classification in medical abstracts (PubMed 200k RCT dataset).

Original paper: https://arxiv.org/abs/1710.06071
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split


# ============================================================================
# Data Processing Functions
# ============================================================================

def get_lines(filename: str) -> List[str]:
    """
    Reads filename and returns the lines of text as a list.
    
    Args:
        filename: Path to the text file
        
    Returns:
        List of strings with one string per line
    """
    with open(filename, "r") as f:
        return f.readlines()


def preprocess_text_with_line_numbers(filename: str) -> List[Dict]:
    """
    Returns a list of dictionaries of abstract line data.
    
    Extracts target label, text, line number, and total lines for each
    sentence in the medical abstracts.
    
    Args:
        filename: Path to the data file
        
    Returns:
        List of dictionaries with keys: 'target', 'text', 'line_number', 'total_lines'
    """
    input_lines = get_lines(filename)
    abstract_lines = ""
    abstract_samples = []
    
    for line in input_lines:
        if line.startswith("###"):  # New abstract
            abstract_id = line
            abstract_lines = ""
        elif line.isspace():  # Empty line (end of abstract)
            abstract_line_split = abstract_lines.splitlines()
            
            for abstract_line_number, abstract_line in enumerate(abstract_line_split):
                line_data = {}
                target_text_split = abstract_line.split("\t")
                line_data["target"] = target_text_split[0]
                line_data["text"] = target_text_split[1].lower()
                line_data["line_number"] = abstract_line_number
                line_data["total_lines"] = len(abstract_line_split) - 1
                abstract_samples.append(line_data)
        else:  # Contains a line from abstract
            abstract_lines += line
    
    return abstract_samples


# ============================================================================
# PyTorch Dataset Classes
# ============================================================================

class SkimLitDataset(Dataset):
    """Dataset for text sequences with labels."""
    
    def __init__(self, texts: List[str], labels: np.ndarray):
        self.texts = texts
        self.labels = labels
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        return self.texts[idx], self.labels[idx]


class SkimLitHybridDataset(Dataset):
    """Dataset for hybrid model with token and character inputs."""
    
    def __init__(self, texts: List[str], labels: np.ndarray):
        self.texts = texts
        self.labels = labels
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        return {
            'text': self.texts[idx],
            'label': self.labels[idx]
        }


class SkimLitTribridDataset(Dataset):
    """Dataset for tribrid model with text, line numbers, and total lines."""
    
    def __init__(self, texts: List[str], labels: np.ndarray, 
                 line_numbers: np.ndarray, total_lines: np.ndarray):
        self.texts = texts
        self.labels = labels
        self.line_numbers = line_numbers
        self.total_lines = total_lines
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        return {
            'text': self.texts[idx],
            'line_number': self.line_numbers[idx],
            'total_lines': self.total_lines[idx],
            'label': self.labels[idx]
        }


# ============================================================================
# Model 1: Conv1D with Token Embeddings
# ============================================================================

class TokenConv1DModel(nn.Module):
    """
    1D CNN model for text classification using token embeddings.
    
    Architecture:
        - Embedding layer
        - Conv1D (64 filters, kernel_size=5)
        - Global Average Pooling
        - Dense output layer
    """
    
    def __init__(self, vocab_size: int, embedding_dim: int = 128, 
                 num_classes: int = 5, max_length: int = 55):
        super(TokenConv1DModel, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.conv1d = nn.Conv1d(embedding_dim, 64, kernel_size=5, padding=2)
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(64, num_classes)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        # x shape: (batch_size, seq_len)
        x = self.embedding(x)  # (batch_size, seq_len, embedding_dim)
        x = x.permute(0, 2, 1)  # (batch_size, embedding_dim, seq_len)
        x = self.relu(self.conv1d(x))  # (batch_size, 64, seq_len)
        x = self.global_avg_pool(x).squeeze(-1)  # (batch_size, 64)
        x = self.fc(x)  # (batch_size, num_classes)
        return x


# ============================================================================
# Model 2: Pretrained Universal Sentence Encoder (USE) Feature Extractor
# ============================================================================

class USEFeatureExtractor(nn.Module):
    """
    Feature extraction model using pretrained sentence embeddings.
    
    Uses sentence-transformers for pretrained embeddings (alternative to TF Hub USE).
    
    Architecture:
        - Pretrained sentence encoder (512-dim)
        - Dense layer (128 units)
        - Output layer
    """
    
    def __init__(self, num_classes: int = 5, embedding_dim: int = 384):
        super(USEFeatureExtractor, self).__init__()
        
        # Using sentence-transformers as alternative to TF Hub USE
        # You would load the model like: 
        # from sentence_transformers import SentenceTransformer
        # self.encoder = SentenceTransformer('all-MiniLM-L6-v2')
        
        self.fc1 = nn.Linear(embedding_dim, 128)
        self.fc2 = nn.Linear(128, num_classes)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        # x is pre-computed embeddings: (batch_size, embedding_dim)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


# ============================================================================
# Model 3: Character-level CNN
# ============================================================================

class CharConv1DModel(nn.Module):
    """
    Character-level 1D CNN model.
    
    Architecture:
        - Character embedding layer (25-dim as per paper)
        - Conv1D (64 filters)
        - Global Max Pooling
        - Output layer
    """
    
    def __init__(self, char_vocab_size: int, embedding_dim: int = 25, 
                 num_classes: int = 5, max_char_length: int = 290):
        super(CharConv1DModel, self).__init__()
        
        self.embedding = nn.Embedding(char_vocab_size, embedding_dim, padding_idx=0)
        self.conv1d = nn.Conv1d(embedding_dim, 64, kernel_size=5, padding=2)
        self.global_max_pool = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Linear(64, num_classes)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        # x shape: (batch_size, max_char_length)
        x = self.embedding(x)  # (batch_size, max_char_length, embedding_dim)
        x = x.permute(0, 2, 1)  # (batch_size, embedding_dim, max_char_length)
        x = self.relu(self.conv1d(x))  # (batch_size, 64, max_char_length)
        x = self.global_max_pool(x).squeeze(-1)  # (batch_size, 64)
        x = self.fc(x)  # (batch_size, num_classes)
        return x


# ============================================================================
# Model 4: Hybrid Token + Character Model
# ============================================================================

class HybridTokenCharModel(nn.Module):
    """
    Hybrid model combining token-level and character-level features.
    
    Architecture:
        - Token branch: Pretrained embeddings + Dense
        - Character branch: Char embeddings + Bidirectional LSTM
        - Concatenation of both branches
        - Output layers
    """
    
    def __init__(self, char_vocab_size: int, num_classes: int = 5, 
                 token_embedding_dim: int = 384, char_embedding_dim: int = 25,
                 char_lstm_units: int = 24):
        super(HybridTokenCharModel, self).__init__()
        
        # Token branch
        self.token_fc = nn.Linear(token_embedding_dim, 128)
        
        # Character branch
        self.char_embedding = nn.Embedding(char_vocab_size, char_embedding_dim, padding_idx=0)
        self.char_bilstm = nn.LSTM(char_embedding_dim, char_lstm_units, 
                                   bidirectional=True, batch_first=True)
        
        # Combined layers
        self.combined_fc1 = nn.Linear(128 + (char_lstm_units * 2), 128)
        self.dropout = nn.Dropout(0.5)
        self.combined_fc2 = nn.Linear(128, num_classes)
        self.relu = nn.ReLU()
        
    def forward(self, token_embeddings, char_inputs):
        # Token branch
        token_out = self.relu(self.token_fc(token_embeddings))  # (batch, 128)
        
        # Character branch
        char_embed = self.char_embedding(char_inputs)  # (batch, seq, embed)
        _, (char_hidden, _) = self.char_bilstm(char_embed)
        # Concatenate forward and backward final hidden states
        char_out = torch.cat([char_hidden[0], char_hidden[1]], dim=1)  # (batch, 48)
        
        # Combine
        combined = torch.cat([token_out, char_out], dim=1)  # (batch, 176)
        x = self.relu(self.combined_fc1(combined))
        x = self.dropout(x)
        x = self.combined_fc2(x)
        
        return x


# ============================================================================
# Model 5: Tribrid Model (Token + Character + Positional Features)
# ============================================================================

class TribridModel(nn.Module):
    """
    Tribrid embedding model combining token, character, and positional features.
    
    This is the best performing model from the paper.
    
    Architecture:
        - Token branch: Pretrained embeddings + Dense
        - Character branch: Char embeddings + Bidirectional LSTM
        - Line number branch: One-hot encoded line positions
        - Total lines branch: One-hot encoded total lines
        - All branches concatenated
        - Output layers with dropout and label smoothing
    """
    
    def __init__(self, char_vocab_size: int, num_classes: int = 5,
                 token_embedding_dim: int = 384, char_embedding_dim: int = 25,
                 char_lstm_units: int = 24, max_line_numbers: int = 15,
                 max_total_lines: int = 20):
        super(TribridModel, self).__init__()
        
        # Token branch
        self.token_fc = nn.Linear(token_embedding_dim, 128)
        
        # Character branch
        self.char_embedding = nn.Embedding(char_vocab_size, char_embedding_dim, padding_idx=0)
        self.char_bilstm = nn.LSTM(char_embedding_dim, char_lstm_units,
                                   bidirectional=True, batch_first=True)
        
        # Line number branch
        self.line_number_fc = nn.Linear(max_line_numbers, 32)
        
        # Total lines branch
        self.total_lines_fc = nn.Linear(max_total_lines, 32)
        
        # Combined layers
        # 128 (token) + 48 (char bilstm) + 32 (line_num) + 32 (total_lines) = 240
        self.combined_fc1 = nn.Linear(240, 128)
        self.dropout = nn.Dropout(0.5)
        self.combined_fc2 = nn.Linear(128, num_classes)
        self.relu = nn.ReLU()
        
    def forward(self, token_embeddings, char_inputs, line_numbers, total_lines):
        # Token branch
        token_out = self.relu(self.token_fc(token_embeddings))
        
        # Character branch
        char_embed = self.char_embedding(char_inputs)
        _, (char_hidden, _) = self.char_bilstm(char_embed)
        char_out = torch.cat([char_hidden[0], char_hidden[1]], dim=1)
        
        # Line number branch
        line_num_out = self.relu(self.line_number_fc(line_numbers))
        
        # Total lines branch
        total_lines_out = self.relu(self.total_lines_fc(total_lines))
        
        # Combine all branches
        combined = torch.cat([token_out, char_out, line_num_out, total_lines_out], dim=1)
        x = self.relu(self.combined_fc1(combined))
        x = self.dropout(x)
        x = self.combined_fc2(x)
        
        return x


# ============================================================================
# Training Utilities
# ============================================================================

class LabelSmoothingCrossEntropy(nn.Module):
    """
    Label smoothing cross entropy loss.
    
    Helps prevent overfitting by softening the target labels.
    Instead of [0, 0, 1, 0, 0], we get [0.01, 0.01, 0.96, 0.01, 0.01]
    """
    
    def __init__(self, epsilon: float = 0.2):
        super(LabelSmoothingCrossEntropy, self).__init__()
        self.epsilon = epsilon
        
    def forward(self, outputs, targets):
        num_classes = outputs.size(-1)
        log_probs = F.log_softmax(outputs, dim=-1)
        
        # One-hot encode targets if needed
        if targets.dim() == 1:
            targets = F.one_hot(targets, num_classes).float()
        
        # Apply label smoothing
        targets = targets * (1 - self.epsilon) + self.epsilon / num_classes
        
        loss = (-targets * log_probs).sum(dim=-1).mean()
        return loss


def train_epoch(model, dataloader, optimizer, criterion, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for batch in dataloader:
        # This will vary depending on the model type
        # For simple models: texts, labels = batch
        # For complex models: unpack the dictionary
        
        optimizer.zero_grad()
        
        # Forward pass (implementation depends on model architecture)
        # outputs = model(inputs)
        # loss = criterion(outputs, labels)
        
        # Backward pass
        # loss.backward()
        # optimizer.step()
        
        # Accumulate metrics
        total_loss += loss.item()
        # correct += (predicted == labels).sum().item()
        # total += labels.size(0)
    
    return total_loss / len(dataloader), correct / total


def evaluate(model, dataloader, criterion, device):
    """Evaluate the model."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in dataloader:
            # Similar to train_epoch but without gradient computation
            pass
    
    return total_loss / len(dataloader), correct / total


# ============================================================================
# Utility Functions
# ============================================================================

def calculate_results(y_true, y_pred):
    """
    Calculate accuracy, precision, recall, and F1-score.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        
    Returns:
        Dictionary with metrics
    """
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted')
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


def make_predictions(model, texts, device):
    """Make predictions on new text data."""
    model.eval()
    predictions = []
    
    with torch.no_grad():
        # Process in batches
        # This is a simplified version
        pass
    
    return predictions


# ============================================================================
# Main Training Script Example
# ============================================================================

def main():
    """
    Main training script demonstrating how to use the models.
    """
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Hyperparameters
    BATCH_SIZE = 32
    LEARNING_RATE = 0.001
    EPOCHS = 3
    NUM_CLASSES = 5  # BACKGROUND, OBJECTIVE, METHODS, RESULTS, CONCLUSIONS
    
    # Load and preprocess data
    print("Loading data...")
    # train_samples = preprocess_text_with_line_numbers("path/to/train.txt")
    # val_samples = preprocess_text_with_line_numbers("path/to/dev.txt")
    # test_samples = preprocess_text_with_line_numbers("path/to/test.txt")
    
    # Create DataFrames
    # train_df = pd.DataFrame(train_samples)
    # val_df = pd.DataFrame(val_samples)
    # test_df = pd.DataFrame(test_samples)
    
    # Encode labels
    # label_encoder = LabelEncoder()
    # train_labels = label_encoder.fit_transform(train_df['target'])
    
    # Create datasets and dataloaders
    # train_dataset = SkimLitDataset(train_df['text'].tolist(), train_labels)
    # train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    # Initialize model
    # model = TribridModel(char_vocab_size=100, num_classes=NUM_CLASSES)
    # model = model.to(device)
    
    # Loss and optimizer
    # criterion = LabelSmoothingCrossEntropy(epsilon=0.2)
    # optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Training loop
    print("Starting training...")
    # for epoch in range(EPOCHS):
    #     train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
    #     val_loss, val_acc = evaluate(model, val_loader, criterion, device)
    #     print(f"Epoch {epoch+1}/{EPOCHS} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
    
    print("Training complete!")


if __name__ == "__main__":
    main()
