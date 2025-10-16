"""
SUMU Phase 6: RNN/LSTM Sequence Classifier
Contextual bias detection using bidirectional LSTM with attention
"""

import json
import sys
from pathlib import Path
from collections import Counter
from datetime import datetime

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    # Create dummy classes
    class nn:
        class Module:
            pass
    print("WARNING: PyTorch not available. Using fallback mode.", file=sys.stderr)


# ============================================================
# ARCHITECTURE: Embedding → BiLSTM → Attention → Dense → Sigmoid
# ============================================================

if TORCH_AVAILABLE:
    class BiLSTMClassifier(nn.Module):
        """
        Bidirectional LSTM with attention mechanism for bias classification
        """
        def __init__(self, vocab_size, embedding_dim=100, hidden_dim=128, dropout=0.3):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
            self.lstm = nn.LSTM(
                embedding_dim, 
                hidden_dim, 
                num_layers=2,
                batch_first=True,
                bidirectional=True,
                dropout=dropout
            )
            # Attention mechanism
            self.attention = nn.Linear(hidden_dim * 2, 1)
            # Classifier
            self.fc = nn.Linear(hidden_dim * 2, 1)
            self.dropout = nn.Dropout(dropout)
            self.sigmoid = nn.Sigmoid()
            
        def forward(self, x, lengths):
            """
            x: (batch_size, seq_len)
            lengths: actual sequence lengths
            Returns: (batch_size, 1), attention_weights
            """
            # Embedding
            embedded = self.embedding(x)  # (batch, seq_len, embed_dim)
            
            # Pack padded sequences
            packed = nn.utils.rnn.pack_padded_sequence(
                embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            
            # BiLSTM
            lstm_out, _ = self.lstm(packed)
            lstm_out, _ = nn.utils.rnn.pad_packed_sequence(lstm_out, batch_first=True)
            # lstm_out: (batch, seq_len, hidden_dim*2)
            
            # Attention mechanism
            attn_scores = self.attention(lstm_out)  # (batch, seq_len, 1)
            attn_weights = torch.softmax(attn_scores, dim=1)
            
            # Weighted sum
            context = torch.sum(attn_weights * lstm_out, dim=1)  # (batch, hidden_dim*2)
            
            # Classification
            out = self.dropout(context)
            logits = self.fc(out)
            probs = self.sigmoid(logits)
            
            return probs, attn_weights.squeeze(-1)
else:
    # Dummy class for when PyTorch is not available
    class BiLSTMClassifier:
        pass


if TORCH_AVAILABLE:
    class BiasDataset(Dataset):
        """PyTorch dataset for bias detection"""
        def __init__(self, records, vocab, max_len=50):
            self.records = records
            self.vocab = vocab
            self.max_len = max_len
            
        def __len__(self):
            return len(self.records)
        
        def __getitem__(self, idx):
            record = self.records[idx]
            tokens = record.get('tokens', [])[:self.max_len]
            
            # Convert to indices
            indices = [self.vocab.get(tok, 0) for tok in tokens]
            length = len(indices)
            
            # Pad
            if length < self.max_len:
                indices += [0] * (self.max_len - length)
            
            # Label: has bias subtypes = 1, else 0
            label = 1 if record.get('bias_subtype') else 0
            
            return {
                'indices': torch.LongTensor(indices),
                'length': torch.LongTensor([length]),
                'label': torch.FloatTensor([label]),
                'id': record.get('id', 'unknown')
            }
else:
    # Dummy class for when PyTorch is not available
    class BiasDataset:
        pass


# ============================================================
# FALLBACK: Simplified RNN using pure Python (for demo purposes)
# ============================================================

class SimplifiedRNN:
    """
    Fallback implementation when PyTorch is unavailable.
    Provides architecture demonstration and feature extraction.
    NOTE: This is a lightweight heuristic-based classifier, not a trained neural network.
    """
    def __init__(self, vocab_size):
        self.vocab_size = vocab_size
        print("Initialized SimplifiedRNN (fallback mode - heuristic-based)")
    
    def predict(self, tokens, vocab):
        """
        Heuristic bias scoring based on lexical patterns
        Returns bias probability and token-level saliency
        """
        # Load gender lexicon
        lexicon_path = Path(__file__).parent.parent / "data/lexicons/sw_gender_terms.json"
        gender_terms = {}
        if lexicon_path.exists():
            with open(lexicon_path, 'r', encoding='utf-8') as f:
                gender_terms = json.load(f)
        
        # Bias indicators
        stereotypes = {
            'mwanamke', 'wanawake', 'mama', 'msichana',
            'mwanaume', 'wanaume', 'baba', 'mvulana'
        }
        
        prescriptive = {'lazima', 'sharti', 'anapaswa', 'wanapaswa', 'ni', 'hawawezi'}
        limiting = {'tu', 'bila', 'kamwe', 'hawawezi', 'haiwezekani'}
        
        # Score each token
        saliency = []
        bias_score = 0.0
        
        for i, token in enumerate(tokens):
            token_score = 0.0
            
            # Gender term presence
            if token in stereotypes:
                token_score += 0.3
                bias_score += 0.2
            
            # Prescriptive language
            if token in prescriptive:
                token_score += 0.2
                bias_score += 0.15
            
            # Limiting language
            if token in limiting:
                token_score += 0.15
                bias_score += 0.1
            
            # Context: gender + prescriptive
            if i > 0 and tokens[i-1] in stereotypes and token in prescriptive:
                token_score += 0.4
                bias_score += 0.3
            
            saliency.append(token_score)
        
        # Normalize
        prob = min(1.0, bias_score)
        max_sal = max(saliency) if saliency else 1.0
        if max_sal > 0:
            saliency = [s / max_sal for s in saliency]
        
        return prob, saliency


# ============================================================
# TRAINING AND INFERENCE
# ============================================================

def build_vocab(records, min_freq=2):
    """Build vocabulary from tokens"""
    counter = Counter()
    for rec in records:
        counter.update(rec.get('tokens', []))
    
    # Filter by frequency
    vocab = {'<PAD>': 0, '<UNK>': 1}
    idx = 2
    for word, freq in counter.items():
        if freq >= min_freq:
            vocab[word] = idx
            idx += 1
    
    return vocab


def train_model(records, vocab, epochs=10, batch_size=32, learning_rate=0.001):
    """Train the BiLSTM classifier"""
    if not TORCH_AVAILABLE:
        print("PyTorch not available. Skipping training.")
        return None
    
    # Split data
    split_idx = int(0.8 * len(records))
    train_data = records[:split_idx]
    val_data = records[split_idx:]
    
    # Create datasets
    train_dataset = BiasDataset(train_data, vocab)
    val_dataset = BiasDataset(val_data, vocab)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    
    # Model
    model = BiLSTMClassifier(len(vocab))
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    print(f"Training BiLSTM on {len(train_data)} records...")
    
    # Training loop
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        
        for batch in train_loader:
            optimizer.zero_grad()
            
            indices = batch['indices']
            lengths = batch['length'].squeeze()
            labels = batch['label']
            
            # Forward pass
            probs, _ = model(indices, lengths)
            loss = criterion(probs, labels)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(train_loader)
        
        # Validation
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for batch in val_loader:
                indices = batch['indices']
                lengths = batch['length'].squeeze()
                labels = batch['label']
                
                probs, _ = model(indices, lengths)
                predicted = (probs > 0.5).float()
                
                correct += (predicted == labels).sum().item()
                total += labels.size(0)
        
        val_acc = correct / total if total > 0 else 0
        print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f} - Val Acc: {val_acc:.2%}")
    
    return model


def detect(input_path, output_path, language="sw", train_mode=False, epochs=10):
    """
    Run RNN/LSTM bias detection
    """
    print(f"[RNN] Loading preprocessed data from {input_path}...")
    
    # Load data
    records = []
    with open(input_path, 'r', encoding='utf-8') as f:
        for line in f:
            records.append(json.loads(line))
    
    print(f"[RNN] Loaded {len(records)} records")
    
    # Build vocabulary
    vocab = build_vocab(records)
    print(f"[RNN] Vocabulary size: {len(vocab)}")
    
    # Train or use fallback
    model = None
    if train_mode and TORCH_AVAILABLE:
        model = train_model(records, vocab, epochs=epochs)
        
        # Save checkpoint
        checkpoint_dir = Path(__file__).parent.parent / "models/checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = checkpoint_dir / "rnn.pt"
        
        torch.save({
            'model_state': model.state_dict(),
            'vocab': vocab,
            'vocab_size': len(vocab)
        }, checkpoint_path)
        print(f"[RNN] Saved model to {checkpoint_path}")
    
    # Inference
    print("[RNN] Running inference...")
    predictions = []
    
    if TORCH_AVAILABLE and model:
        model.eval()
        with torch.no_grad():
            for record in records:
                tokens = record.get('tokens', [])[:50]
                indices = [vocab.get(tok, 1) for tok in tokens]
                
                # Pad
                length = len(indices)
                if length < 50:
                    indices += [0] * (50 - length)
                
                # Predict
                x = torch.LongTensor([indices])
                lengths = torch.LongTensor([length])
                
                prob, attn = model(x, lengths)
                
                predictions.append({
                    'id': record.get('id'),
                    'text': record.get('biased_text', '')[:100],
                    'bias_probability': float(prob[0][0]),
                    'saliency': attn[0][:length].tolist(),
                    'tokens': tokens
                })
    else:
        # Fallback
        fallback = SimplifiedRNN(len(vocab))
        for record in records:
            tokens = record.get('tokens', [])
            prob, saliency = fallback.predict(tokens, vocab)
            
            predictions.append({
                'id': record.get('id'),
                'text': record.get('biased_text', '')[:100],
                'bias_probability': prob,
                'saliency': saliency,
                'tokens': tokens
            })
    
    # Aggregate statistics
    high_bias = [p for p in predictions if p['bias_probability'] > 0.7]
    medium_bias = [p for p in predictions if 0.4 < p['bias_probability'] <= 0.7]
    low_bias = [p for p in predictions if p['bias_probability'] <= 0.4]
    
    # Output report
    report = {
        'model': 'rnn',
        'mode': 'pytorch' if (TORCH_AVAILABLE and model) else 'fallback',
        'language': language,
        'timestamp': datetime.utcnow().isoformat() + 'Z',
        'vocab_size': len(vocab),
        'total_records': len(records),
        'statistics': {
            'high_bias_count': len(high_bias),
            'medium_bias_count': len(medium_bias),
            'low_bias_count': len(low_bias),
            'mean_probability': sum(p['bias_probability'] for p in predictions) / len(predictions)
        },
        'top_biased_samples': sorted(predictions, key=lambda x: x['bias_probability'], reverse=True)[:20],
        'all_predictions': predictions
    }
    
    # Save
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    print(f"[RNN] High bias: {len(high_bias)}, Medium: {len(medium_bias)}, Low: {low_bias}")
    print(f"[RNN] Report saved to {output_path}")
    
    return report


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='SUMU RNN/LSTM Bias Detection')
    parser.add_argument('--input', required=True, help='Preprocessed JSONL file')
    parser.add_argument('--output', required=True, help='Output JSON report')
    parser.add_argument('--language', default='sw', help='Language code')
    parser.add_argument('--train', action='store_true', help='Train model (requires PyTorch)')
    parser.add_argument('--epochs', type=int, default=10, help='Training epochs')
    
    args = parser.parse_args()
    
    detect(args.input, args.output, args.language, args.train, args.epochs)
