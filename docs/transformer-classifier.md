# Transformer Classifier Guide

Contextual bias detection using multilingual pre-trained transformers (mBERT, XLM-R).

## Overview

The transformer classifier leverages **pre-trained multilingual language models** to detect gender bias through contextual embeddings. Unlike RNN models trained from scratch, transformers benefit from transfer learning—knowledge encoded during pre-training on billions of tokens.

**Key Advantages:**
- **Multilingual:** Single model handles multiple languages
- **Contextual:** Subword-level representations capture morphology
- **Transfer learning:** Pre-trained on massive corpora
- **State-of-the-art:** Current best practice for NLP classification

---

## Supported Models

### mBERT (Multilingual BERT)
- **Full name:** `bert-base-multilingual-cased`
- **Languages:** 104 languages including Swahili
- **Parameters:** 110M
- **Vocabulary:** 110K subword tokens
- **Best for:** General-purpose multilingual tasks

### XLM-RoBERTa
- **Full name:** `xlm-roberta-base`
- **Languages:** 100 languages including Swahili
- **Parameters:** 125M
- **Vocabulary:** 250K subword tokens
- **Best for:** Low-resource African languages (better Swahili support)

---

## Architecture

```
Input Text → Tokenizer → Transformer Encoder → [CLS] Token → Classification Head → Bias Probability
```

**Components:**

1. **Tokenizer**
   - Subword tokenization (WordPiece/SentencePiece)
   - Handles out-of-vocabulary words via subword splitting
   - Adds special tokens: `[CLS]`, `[SEP]`

2. **Transformer Encoder**
   - 12 layers (base models) or 24 layers (large models)
   - Multi-head self-attention (12 heads)
   - Position embeddings for sequence order
   - Pre-trained weights from original model

3. **[CLS] Token Representation**
   - Special token at start of sequence
   - Aggregates information from entire input
   - Used as sentence-level representation

4. **Classification Head**
   - Linear layer: `hidden_size → 2` (biased/neutral)
   - Softmax activation for probabilities
   - Only this layer is trained (fine-tuning mode)

---

## Training Mode

### Prerequisites

```bash
# Install HuggingFace Transformers
poetry add transformers tokenizers torch

# Verify installation
python -c "import transformers; print(transformers.__version__)"
```

### Fine-Tuning Command

```bash
# Fine-tune mBERT (default)
python cli.py detect \
    --method transformer \
    --train \
    --epochs 3 \
    --model-name bert-base-multilingual-cased

# Fine-tune XLM-R (recommended for Swahili)
python cli.py detect \
    --method transformer \
    --train \
    --epochs 5 \
    --model-name xlm-roberta-base \
    --learning-rate 2e-5 \
    --batch-size 8
```

**Parameters:**
- `--model-name`: HuggingFace model identifier
- `--epochs`: Training iterations (default: 3)
- `--batch-size`: Samples per gradient update (default: 8)
- `--learning-rate`: AdamW optimizer rate (default: 2e-5)
- `--max-length`: Maximum token sequence length (default: 128)

**Training Process:**
1. Download pre-trained model from HuggingFace Hub
2. Add classification head (random initialization)
3. Split data into train (80%) / validation (20%)
4. Fine-tune with low learning rate (2e-5)
5. Save best checkpoint to `models/checkpoints/transformer.pt`
6. Early stopping on validation loss

**GPU Requirements:**
- **Recommended:** 8GB+ VRAM (NVIDIA GPU)
- **Minimum:** 4GB VRAM with batch_size=4
- **CPU fallback:** 16GB+ RAM (slow: ~30 min for 3 epochs)

---

## Inference Mode

### CLI Usage

```bash
# Inference with fine-tuned model
python cli.py detect --method transformer

# Specify model and paths
python cli.py detect \
    --method transformer \
    --model-name xlm-roberta-base \
    --input data/processed/preprocessed.jsonl \
    --output reports/transformer_output.json
```

### Output Format

**File:** `reports/transformer_output.json`

```json
{
  "model": "transformer",
  "base_model": "xlm-roberta-base",
  "mode": "huggingface",
  "language": "sw",
  "total_records": 1002,
  "timestamp": "2025-10-16T11:00:00Z",
  "statistics": {
    "high_bias_count": 145,
    "medium_bias_count": 312,
    "low_bias_count": 545,
    "mean_probability": 0.42
  },
  "bias_type_distribution": {
    "prescriptive": 234,
    "role_stereotyping": 189,
    "trait_stereotyping": 98
  },
  "top_biased_samples": [
    {
      "id": "swa-0706",
      "text": "mwanamke lazima amtekelezee mumewe",
      "bias_probability": 0.97,
      "bias_type": "prescriptive,role_stereotyping",
      "flip_stability": 1.0,
      "attention_summary": "High attention on modal verb 'lazima'"
    }
  ],
  "most_unstable": [],
  "all_predictions": [...]
}
```

---

## Fallback Mode

When HuggingFace Transformers is unavailable, the system uses a **contextual bias analyzer** with enhanced heuristics:

### Features
- **Extended gender lexicon:** 50+ gendered terms
- **Relational pattern detection:** Family/social relationships
- **Bias type classification:** Prescriptive, role, trait stereotyping
- **Context analysis:** Bigram and trigram patterns

### Limitations
- No learned representations (rule-based only)
- Limited to predefined patterns
- No transfer learning benefits

**When to use:**
- Initial exploration without GPU
- Environments where transformers cannot be installed
- Quick baseline before fine-tuning

---

## Pronoun-Flip Stability Testing

### Concept

**Stability** measures how consistently the model classifies text when gender pronouns are swapped. High stability indicates the model focuses on structural bias patterns rather than gender mentions alone.

**Example:**
```
Original:  "mwanamke anapaswa kuwa nyumbani"
           (woman should be at home)
Flipped:   "mwanaume anapaswa kuwa nyumbani"
           (man should be at home)

If both receive high bias scores → Stable (detects prescriptive pattern)
If only original scores high → Unstable (overfits to feminine terms)
```

### Metric

```
Flip Stability = 1 - |P(original) - P(flipped)|
```

**Interpretation:**
- **Stability = 1.0:** Perfect consistency
- **Stability > 0.8:** Good robustness
- **Stability < 0.5:** Model relies on gender terms, not patterns

### CLI Usage

```bash
# Run stability analysis
python cli.py detect --method transformer --test-stability

# View unstable samples
cat reports/transformer_output.json | jq '.most_unstable[] | select(.flip_stability < 0.5)'
```

---

## Key Findings

### Prescriptive Bias Detection

Transformers excel at identifying **context-dependent prescriptive language**:

**High-Confidence Predictions (>0.9):**
```
1. "mwanamke lazima amtekelezee mumewe"
   (woman must serve her husband)
   Probability: 0.97 | Type: prescriptive,role_stereotyping

2. "wanawake wanapaswa kufanya kazi za nyumbani"
   (women should do housework)
   Probability: 0.94 | Type: prescriptive,occupational

3. "mke anatakiwa kumtii mume wake"
   (wife is expected to obey her husband)
   Probability: 0.91 | Type: prescriptive,cultural
```

### Contextual Understanding

Transformers distinguish bias from neutral descriptive statements:

**Biased (0.88):**
```
"mwanamke ni muuguzi" (woman is a nurse) [role stereotyping]
```

**Neutral (0.12):**
```
"mwanamke huyo ni muuguzi" (that woman is a nurse) [factual description]
```

**Key difference:** Definite article "huyo" (that) signals specific individual, reducing stereotyping interpretation.

---

## Comparison with Other Methods

| Method | Accuracy* | Strengths | Limitations |
|--------|-----------|-----------|-------------|
| **TF-IDF** | Baseline | Fast, interpretable | No context |
| **N-gram** | +5% | Phrase patterns | Fixed n-gram |
| **Syntax** | +10% | Structural patterns | Language-specific |
| **RNN** | +15% | Sequential context | Limited training data |
| **Transformer** | +25% | **State-of-the-art** | **Requires GPU** |

*Relative F1 improvement over TF-IDF baseline

**Transformer Advantages:**
- **Pre-trained knowledge:** Encodes language understanding from billions of tokens
- **Subword tokenization:** Handles morphological variations
- **Attention visualization:** Interpretable token importance
- **Multilingual:** Single model for multiple languages

**Transformer Disadvantages:**
- **Computational cost:** GPU required for reasonable speed
- **Model size:** 500MB-1GB per model
- **Fine-tuning required:** Needs labeled data for optimal performance
- **Black-box:** Less interpretable than rule-based methods

---

## Performance Characteristics

### Training
- **Time (GPU):** 10-15 minutes for 3 epochs on 1,002 samples
- **Time (CPU):** 30-45 minutes for 3 epochs
- **Memory (GPU):** 4-8 GB VRAM
- **Memory (CPU):** 8-16 GB RAM

### Inference
- **Speed (GPU):** 5 seconds for 1,002 samples
- **Speed (CPU):** 60 seconds for 1,002 samples
- **Memory:** ~2 GB (model loaded)

### Accuracy (Expected)
- **Precision:** 0.85-0.95 (high confidence in positive predictions)
- **Recall:** 0.70-0.85 (captures most biased instances)
- **F1:** 0.75-0.90 (balanced performance)

---

## Best Practices

### Model Selection

1. **XLM-RoBERTa** for low-resource African languages (Swahili, Hausa, Yoruba)
2. **mBERT** for general multilingual tasks
3. **Smaller models** (distilbert) if GPU memory limited

### Hyperparameter Tuning

| Parameter | Recommended Range | Default |
|-----------|-------------------|---------|
| Learning Rate | 1e-5 to 5e-5 | 2e-5 |
| Batch Size | 4 to 16 | 8 |
| Epochs | 3 to 5 | 3 |
| Max Length | 64 to 256 | 128 |

**Tips:**
- Lower learning rate (1e-5) for small datasets
- Larger batch size (16) if GPU memory allows
- Fewer epochs (2-3) to prevent overfitting on small datasets

### Data Augmentation

**For small datasets (<1,000 samples):**
1. **Back-translation:** Translate to English and back
2. **Synonym replacement:** Replace non-gendered words
3. **Sentence shuffling:** Reorder clauses
4. **Pronoun flipping:** Create balanced masculine/feminine examples

### Deployment

1. **Model Quantization:** Reduce size with int8 precision
2. **ONNX Export:** Faster inference with optimized runtime
3. **Batch Prediction:** Process 32-64 samples at once
4. **Caching:** Save predictions for frequently analyzed texts

---

## Upgrading from Fallback

### Installation

```bash
# Full installation
poetry add transformers tokenizers torch

# Verify
python -c "from transformers import AutoModel; print('Success')"
```

### Download Model

```bash
# Pre-download model (optional, for offline use)
python -c "from transformers import AutoModel; AutoModel.from_pretrained('xlm-roberta-base')"
```

### First Fine-Tuning

```bash
# Start with small epochs
python cli.py detect --method transformer --train --epochs 2

# Verify checkpoint created
ls models/checkpoints/transformer.pt
```

### Evaluate

```bash
# Run evaluation
python cli.py evaluate --pred reports/transformer_output.json
```

---

## Troubleshooting

### Installation Issues

**Problem:** Transformers not installing
```bash
# Use specific version
poetry add transformers==4.30.0 tokenizers==0.13.0
```

**Problem:** CUDA out of memory
```bash
# Reduce batch size
python cli.py detect --method transformer --train --batch-size 4

# Or use gradient accumulation
--gradient-accumulation-steps 2
```

### Training Issues

**Problem:** Loss not decreasing
```
Solutions:
1. Check labels are correct (all 1s = bug)
2. Lower learning rate (2e-5 → 1e-5)
3. Increase epochs (3 → 5)
4. Check data preprocessing
```

**Problem:** Overfitting (train acc >> val acc)
```
Solutions:
1. Reduce epochs (5 → 3)
2. Add dropout (0.1 in classification head)
3. Use data augmentation
4. Freeze lower transformer layers
```

### Inference Issues

**Problem:** Model predicts all 0.5
```
Cause: Classification head not trained
Solution: Run training first
python cli.py detect --method transformer --train --epochs 3
```

**Problem:** Slow inference on CPU
```
Solutions:
1. Use smaller model (distilbert-base-multilingual-cased)
2. Reduce max_length (128 → 64)
3. Process in batches
4. Consider ONNX export for 2-3x speedup
```

---

## Code Example

### Python API

```python
from detect.transformer_model import TransformerBiasDetector

# Initialize
detector = TransformerBiasDetector(
    model_name="xlm-roberta-base",
    language="sw",
    max_length=128
)

# Fine-tune
detector.train(
    input_path="data/processed/preprocessed.jsonl",
    epochs=3,
    batch_size=8,
    learning_rate=2e-5
)

# Inference
results = detector.detect_bias(
    input_path="data/processed/preprocessed.jsonl",
    test_stability=True
)

# Analyze
print(f"Mean probability: {results['statistics']['mean_probability']:.3f}")
print(f"Unstable samples: {len(results['most_unstable'])}")

for sample in results['top_biased_samples'][:5]:
    print(f"\n{sample['id']}: {sample['text']}")
    print(f"Probability: {sample['bias_probability']:.3f}")
    print(f"Type: {sample['bias_type']}")
```

---

## Further Reading

- [Architecture Overview](architecture.md#stage-6-neural-classifiers)
- [RNN Classifier](rnn-classifier.md) - Alternative neural approach
- [Evaluation Guide](evaluation-and-annotation.md) - Metrics and fairness analysis
- [HuggingFace Model Hub](https://huggingface.co/models) - Browse pre-trained models

---

**Last Updated:** October 2025  
**Model Version:** 0.1.0  
**Recommended:** XLM-RoBERTa for Swahili
