"""
SUMU Phase 7: Transformer-Based Contextual Bias Detection
Fine-tuned multilingual models (mBERT, XLM-R) with attention visualization
"""

import json
import sys
from pathlib import Path
from collections import Counter
from datetime import datetime
import re

try:
    import torch
    from transformers import (
        AutoTokenizer, 
        AutoModelForSequenceClassification,
        Trainer,
        TrainingArguments,
        DataCollatorWithPadding
    )
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("WARNING: transformers library not available. Using fallback mode.", file=sys.stderr)


# ============================================================
# FULL TRANSFORMER IMPLEMENTATION
# ============================================================

if TRANSFORMERS_AVAILABLE:
    class BiasDataset(torch.utils.data.Dataset):
        """PyTorch dataset for transformer fine-tuning"""
        def __init__(self, records, tokenizer, max_length=128):
            self.records = records
            self.tokenizer = tokenizer
            self.max_length = max_length
        
        def __len__(self):
            return len(self.records)
        
        def __getitem__(self, idx):
            record = self.records[idx]
            text = record.get('biased_text', '')
            
            # Tokenize
            encoding = self.tokenizer(
                text,
                max_length=self.max_length,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
            
            # Label: has bias = 1
            label = 1 if record.get('bias_subtype') else 0
            
            return {
                'input_ids': encoding['input_ids'].squeeze(),
                'attention_mask': encoding['attention_mask'].squeeze(),
                'labels': torch.tensor(label, dtype=torch.long)
            }


def train_transformer(records, model_name='bert-base-multilingual-cased', epochs=3):
    """Fine-tune a transformer model for bias detection"""
    if not TRANSFORMERS_AVAILABLE:
        print("Transformers not available. Skipping training.")
        return None
    
    print(f"[Transformer] Loading model: {model_name}")
    
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, 
        num_labels=2
    )
    
    # Split data
    split_idx = int(0.8 * len(records))
    train_data = records[:split_idx]
    val_data = records[split_idx:]
    
    # Create datasets
    train_dataset = BiasDataset(train_data, tokenizer)
    val_dataset = BiasDataset(val_data, tokenizer)
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir='./models/checkpoints/transformer',
        num_train_epochs=epochs,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        warmup_steps=100,
        weight_decay=0.01,
        logging_dir='./logs',
        logging_steps=10,
        evaluation_strategy='epoch',
        save_strategy='epoch',
        load_best_model_at_end=True,
    )
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
    )
    
    # Train
    print(f"[Transformer] Training on {len(train_data)} records...")
    trainer.train()
    
    # Save
    checkpoint_dir = Path(__file__).parent.parent / "models/checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(checkpoint_dir / "transformer_final"))
    
    return model, tokenizer


# ============================================================
# FALLBACK: ENHANCED CONTEXTUAL ANALYZER
# ============================================================

class ContextualBiasAnalyzer:
    """
    Fallback implementation using advanced heuristics and contextual rules.
    Simulates transformer-like attention by analyzing syntactic dependencies.
    """
    def __init__(self):
        self.gender_terms = {
            'feminine': {
                'mwanamke', 'wanawake', 'mama', 'msichana', 'dada', 
                'mke', 'wake', 'bibi', 'mtoto wa kike', 'binti'
            },
            'masculine': {
                'mwanaume', 'wanaume', 'baba', 'mvulana', 'kaka',
                'mume', 'waume', 'mtoto wa kiume', 'kijana'
            }
        }
        
        # Bias indicators by type
        self.prescriptive = {
            'lazima', 'sharti', 'anapaswa', 'wanapaswa', 'anatakiwa',
            'anahitaji', 'ni lazima', 'inabidi', 'inapaswa'
        }
        
        self.limiting = {
            'tu', 'bila', 'kamwe', 'hawawezi', 'hawezi', 'haiwezekani',
            'hapaswi', 'haruhusiwi', 'hatakiwi', 'hapana'
        }
        
        self.stereotypical_roles = {
            'jikoni', 'nyumbani', 'watoto', 'chakula', 'kupika', 'kufua',
            'malezi', 'familia', 'mlezi', 'bustani', 'shingo'
        }
        
        self.power_terms = {
            'kiongozi', 'kichwa', 'mamlaka', 'amri', 'mfalme', 'rais',
            'mkuu', 'bosi', 'kamanda', 'uzio', 'mlinzi'
        }
        
        # Copula and linking verbs
        self.copulas = {'ni', 'ndiye', 'ndio', 'kuwa', 'alikuwa'}
        
        # Comparison markers
        self.comparatives = {'zaidi', 'kuliko', 'bora', 'mbaya', 'nafasi'}
        
    def analyze(self, tokens):
        """
        Analyze token sequence for contextual bias patterns.
        Returns: (bias_probability, attention_weights, bias_type)
        """
        if not tokens:
            return 0.0, [], 'none'
        
        n = len(tokens)
        attention = [0.0] * n
        bias_score = 0.0
        bias_types = set()
        
        # Detect gender context
        gender_indices = []
        gender_type = None
        for i, token in enumerate(tokens):
            if token in self.gender_terms['feminine']:
                gender_indices.append(i)
                gender_type = 'feminine'
            elif token in self.gender_terms['masculine']:
                gender_indices.append(i)
                gender_type = 'masculine'
        
        if not gender_indices:
            return 0.0, attention, 'none'
        
        # Mark gender terms with base attention
        for idx in gender_indices:
            attention[idx] = 0.3
        
        # Pattern 1: Gender + Copula + Role/Attribute
        for i in range(n - 2):
            if i in gender_indices and tokens[i+1] in self.copulas:
                attention[i] = 0.5
                attention[i+1] = 0.8  # High attention on copula
                
                # Check what follows
                if i+2 < n:
                    if tokens[i+2] in self.stereotypical_roles:
                        attention[i+2] = 0.7
                        bias_score += 0.35
                        bias_types.add('role_stereotyping')
                    elif tokens[i+2] in self.power_terms:
                        attention[i+2] = 0.7
                        bias_score += 0.3
                        bias_types.add('hierarchical')
        
        # Pattern 2: Gender + Prescriptive Modal
        for i in range(n - 1):
            if i in gender_indices:
                # Look ahead for prescriptive
                for j in range(i+1, min(i+4, n)):
                    if tokens[j] in self.prescriptive:
                        attention[i] = 0.6
                        attention[j] = 0.9  # Very high attention
                        bias_score += 0.4
                        bias_types.add('prescriptive')
                        break
        
        # Pattern 3: Gender + Limiting language
        for i in range(n - 1):
            if i in gender_indices:
                for j in range(i+1, min(i+3, n)):
                    if tokens[j] in self.limiting:
                        attention[i] = 0.5
                        attention[j] = 0.7
                        bias_score += 0.25
                        bias_types.add('limiting')
                        break
        
        # Pattern 4: Comparative constructions
        for i in range(n - 1):
            if i in gender_indices:
                for j in range(i+1, min(i+5, n)):
                    if tokens[j] in self.comparatives:
                        attention[i] = 0.4
                        attention[j] = 0.6
                        bias_score += 0.2
                        bias_types.add('comparative')
                        break
        
        # Pattern 5: Pronoun-flip instability detection
        # (Check for gender-specific language that wouldn't work if swapped)
        gendered_verbs = {'kumtii', 'kumfurahisha', 'kumuondoshea', 'kumzalia'}
        for i, token in enumerate(tokens):
            if token in gendered_verbs and gender_indices:
                nearest_gender = min(gender_indices, key=lambda x: abs(x - i))
                if abs(nearest_gender - i) <= 3:
                    attention[i] = 0.5
                    bias_score += 0.15
                    bias_types.add('pronoun_instability')
        
        # Normalize attention weights
        max_attn = max(attention) if attention else 1.0
        if max_attn > 0:
            attention = [a / max_attn for a in attention]
        
        # Cap bias score
        bias_prob = min(1.0, bias_score)
        
        bias_type = ','.join(sorted(bias_types)) if bias_types else 'general'
        
        return bias_prob, attention, bias_type
    
    def compute_flip_stability(self, tokens):
        """
        Simulate pronoun-flip test: what if we swap gender terms?
        Returns stability score (0 = unstable, 1 = stable)
        """
        original_prob, _, _ = self.analyze(tokens)
        
        # Create flipped version
        flipped = []
        for token in tokens:
            if token in self.gender_terms['feminine']:
                # Replace with masculine equivalent (simple mapping)
                if token == 'mwanamke':
                    flipped.append('mwanaume')
                elif token == 'wanawake':
                    flipped.append('wanaume')
                elif token == 'mama':
                    flipped.append('baba')
                elif token == 'mke':
                    flipped.append('mume')
                else:
                    flipped.append(token)
            elif token in self.gender_terms['masculine']:
                if token == 'mwanaume':
                    flipped.append('mwanamke')
                elif token == 'wanaume':
                    flipped.append('wanawake')
                elif token == 'baba':
                    flipped.append('mama')
                elif token == 'mume':
                    flipped.append('mke')
                else:
                    flipped.append(token)
            else:
                flipped.append(token)
        
        flipped_prob, _, _ = self.analyze(flipped)
        
        # Stability = 1 - |original - flipped|
        stability = 1.0 - abs(original_prob - flipped_prob)
        
        return stability, flipped_prob


# ============================================================
# MAIN DETECTION FUNCTION
# ============================================================

def detect(input_path, output_path, language="sw", train_mode=False, model_name='bert-base-multilingual-cased', epochs=3):
    """
    Run transformer-based bias detection
    """
    print(f"[Transformer] Loading data from {input_path}...")
    
    # Load preprocessed data
    records = []
    with open(input_path, 'r', encoding='utf-8') as f:
        for line in f:
            records.append(json.loads(line))
    
    print(f"[Transformer] Loaded {len(records)} records")
    
    # Train or load model
    model = None
    tokenizer = None
    
    if train_mode and TRANSFORMERS_AVAILABLE:
        model, tokenizer = train_transformer(records, model_name, epochs)
    elif TRANSFORMERS_AVAILABLE:
        # Try to load existing model
        checkpoint_dir = Path(__file__).parent.parent / "models/checkpoints/transformer_final"
        if checkpoint_dir.exists():
            print(f"[Transformer] Loading pre-trained model from {checkpoint_dir}")
            tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_dir))
            model = AutoModelForSequenceClassification.from_pretrained(str(checkpoint_dir))
        else:
            print("[Transformer] No pre-trained model found. Using fallback.")
    
    # Run inference
    print("[Transformer] Running inference...")
    predictions = []
    
    if TRANSFORMERS_AVAILABLE and model:
        # Full transformer inference
        model.eval()
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device)
        
        with torch.no_grad():
            for record in records:
                text = record.get('biased_text', '')
                
                # Tokenize
                inputs = tokenizer(
                    text,
                    max_length=128,
                    padding='max_length',
                    truncation=True,
                    return_tensors='pt'
                ).to(device)
                
                # Predict
                outputs = model(**inputs)
                logits = outputs.logits
                probs = torch.softmax(logits, dim=-1)
                bias_prob = float(probs[0][1])  # Probability of class 1 (biased)
                
                # Get attention (if available)
                attention_weights = []
                if hasattr(outputs, 'attentions') and outputs.attentions:
                    # Average attention across heads and layers
                    attn = outputs.attentions[-1][0].mean(dim=0).cpu().numpy()
                    attention_weights = attn[0].tolist()  # CLS token attention
                
                predictions.append({
                    'id': record.get('id'),
                    'text': text[:100],
                    'bias_probability': bias_prob,
                    'attention': attention_weights[:20] if attention_weights else [],
                    'tokens': record.get('tokens', [])
                })
    else:
        # Fallback mode
        analyzer = ContextualBiasAnalyzer()
        print("[Transformer] Using enhanced contextual analyzer (fallback mode)")
        
        for record in records:
            tokens = record.get('tokens', [])
            bias_prob, attention, bias_type = analyzer.analyze(tokens)
            
            # Compute pronoun-flip stability
            stability, flipped_prob = analyzer.compute_flip_stability(tokens)
            
            predictions.append({
                'id': record.get('id'),
                'text': record.get('biased_text', '')[:100],
                'bias_probability': bias_prob,
                'attention': attention,
                'tokens': tokens,
                'bias_type': bias_type,
                'flip_stability': stability,
                'flip_probability': flipped_prob
            })
    
    # Aggregate statistics
    high_bias = [p for p in predictions if p['bias_probability'] > 0.7]
    medium_bias = [p for p in predictions if 0.4 < p['bias_probability'] <= 0.7]
    low_bias = [p for p in predictions if p['bias_probability'] <= 0.4]
    
    # Bias type distribution (fallback mode only)
    bias_type_counts = Counter()
    if not (TRANSFORMERS_AVAILABLE and model):
        for p in predictions:
            if p.get('bias_type') and p['bias_type'] != 'none':
                for bt in p['bias_type'].split(','):
                    bias_type_counts[bt] += 1
    
    # Stability analysis (fallback mode only)
    if not (TRANSFORMERS_AVAILABLE and model):
        unstable = [p for p in predictions if p.get('flip_stability', 1.0) < 0.5]
        mean_stability = sum(p.get('flip_stability', 1.0) for p in predictions) / len(predictions)
    else:
        unstable = []
        mean_stability = None
    
    # Output report
    report = {
        'model': 'transformer',
        'mode': 'huggingface' if (TRANSFORMERS_AVAILABLE and model) else 'fallback',
        'base_model': model_name if (TRANSFORMERS_AVAILABLE and model) else 'contextual_analyzer',
        'language': language,
        'timestamp': datetime.utcnow().isoformat() + 'Z',
        'total_records': len(records),
        'statistics': {
            'high_bias_count': len(high_bias),
            'medium_bias_count': len(medium_bias),
            'low_bias_count': len(low_bias),
            'mean_probability': sum(p['bias_probability'] for p in predictions) / len(predictions),
            'mean_flip_stability': mean_stability,
            'unstable_samples': len(unstable)
        },
        'bias_type_distribution': dict(bias_type_counts) if bias_type_counts else {},
        'top_biased_samples': sorted(predictions, key=lambda x: x['bias_probability'], reverse=True)[:20],
        'most_unstable': sorted([p for p in predictions if 'flip_stability' in p], 
                                key=lambda x: x['flip_stability'])[:10] if not (TRANSFORMERS_AVAILABLE and model) else [],
        'all_predictions': predictions
    }
    
    # Save
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    print(f"[Transformer] High bias: {len(high_bias)}, Medium: {len(medium_bias)}, Low: {len(low_bias)}")
    if mean_stability:
        print(f"[Transformer] Mean flip stability: {mean_stability:.3f} (unstable: {len(unstable)})")
    print(f"[Transformer] Report saved to {output_path}")
    
    return report


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='SUMU Transformer Bias Detection')
    parser.add_argument('--input', required=True, help='Preprocessed JSONL file')
    parser.add_argument('--output', required=True, help='Output JSON report')
    parser.add_argument('--language', default='sw', help='Language code')
    parser.add_argument('--train', action='store_true', help='Train model (requires transformers)')
    parser.add_argument('--model', default='bert-base-multilingual-cased', 
                       help='Base model (mBERT, XLM-R, etc.)')
    parser.add_argument('--epochs', type=int, default=3, help='Training epochs')
    
    args = parser.parse_args()
    
    detect(args.input, args.output, args.language, args.train, args.model, args.epochs)
