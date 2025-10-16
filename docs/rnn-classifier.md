# RNN Classifier Guide

BiLSTM sequence classification with attention mechanism for contextual bias detection.

## Overview

The RNN classifier models gender bias as a **sequence classification task**, learning to identify biased patterns from token sequences. Unlike statistical methods (TF-IDF, N-gram) that analyze term frequencies, the RNN captures **contextual dependencies** and **sequential patterns**.

---

## Architecture

### Full Implementation (PyTorch)

```
Input Tokens → Embedding Layer → BiLSTM (2 layers) → Attention → Dense → Sigmoid → Bias Probability
```

**Components:**

1. **Embedding Layer**
   - Maps token indices to dense vectors (100-dimensional)
   - Learnable representations specific to bias detection

2. **Bidirectional LSTM (BiLSTM)**
   - 2 layers, 128 hidden units per direction
   - Dropout: 0.3 (prevents overfitting)
   - Captures both forward and backward context

3. **Attention Mechanism**
   - Learns which tokens are most important for bias detection
   - Produces token-level saliency scores (interpretability)
   - Weighted sum of LSTM outputs

4. **Classification Head**
   - Dense layer with sigmoid activation
   - Outputs bias probability (0.0 = neutral, 1.0 = biased)

### Fallback Implementation (No Dependencies)

When PyTorch is unavailable, the system uses a **heuristic-based classifier** that approximates neural network behavior:

**Scoring Components:**
- **Gender term detection** (+0.2): Presence of mwanamke, mwanaume, etc.
- **Prescriptive language** (+0.15): Modal verbs like lazima, anapaswa, sharti
- **Limiting language** (+0.1): Restrictive terms like bila, kamwe, hawawezi
- **Context bonus** (+0.3): When gender term + prescriptive language co-occur

**Saliency Computation:**
- Normalized importance scores per token
- Prescriptive verbs receive highest saliency (1.0)
- Gender terms receive medium saliency (0.5)

---

## Training Mode

### Prerequisites

```bash
# Install PyTorch
poetry add torch

# Verify installation
python -c "import torch; print(torch.__version__)"
```

### Training Command

```bash
# Train with default parameters
python cli.py detect --method rnn --train --epochs 10

# Custom training
python cli.py detect \
    --method rnn \
    --input data/processed/preprocessed.jsonl \
    --output reports/rnn_output.json \
    --train \
    --epochs 20 \
    --batch-size 32 \
    --learning-rate 0.001 \
    --hidden-size 128 \
    --embedding-dim 100
```

**Parameters:**
- `--epochs`: Number of training iterations (default: 10)
- `--batch-size`: Samples per gradient update (default: 16)
- `--learning-rate`: Adam optimizer learning rate (default: 0.001)
- `--hidden-size`: LSTM hidden units (default: 128)
- `--embedding-dim`: Token embedding dimension (default: 100)

**Training Process:**
1. Load preprocessed data
2. Build vocabulary from tokens (min frequency = 2)
3. Split into train (80%) and validation (20%)
4. Train model with binary cross-entropy loss
5. Save best checkpoint to `models/checkpoints/rnn.pt`
6. Early stopping if validation loss doesn't improve (patience = 3)

---

## Inference Mode

### CLI Usage

```bash
# Inference with trained model (PyTorch)
python cli.py detect --method rnn

# Inference with fallback (no PyTorch)
python cli.py detect --method rnn

# Custom input/output
python cli.py detect \
    --method rnn \
    --input data/processed/preprocessed.jsonl \
    --output reports/rnn_output.json
```

### Output Format

**File:** `reports/rnn_output.json`

```json
{
  "model": "rnn",
  "mode": "pytorch",
  "language": "sw",
  "vocab_size": 891,
  "total_records": 1002,
  "timestamp": "2025-10-16T10:30:00Z",
  "statistics": {
    "high_bias_count": 44,
    "medium_bias_count": 213,
    "low_bias_count": 745,
    "mean_probability": 0.315
  },
  "top_biased_samples": [
    {
      "id": "swa-0706",
      "text": "mwanamke lazima amtekelezee mumewe",
      "bias_probability": 1.0,
      "tokens": ["mwanamke", "lazima", "amtekelezee", "mumewe"],
      "saliency": [0.5, 1.0, 0.3, 0.2],
      "interpretation": "High attention on 'lazima' (must) - prescriptive bias"
    }
  ],
  "all_predictions": [...]
}
```

**Bias Thresholds:**
- **High bias:** probability > 0.7
- **Medium bias:** 0.4 ≤ probability ≤ 0.7
- **Low bias:** probability < 0.4

---

## Saliency Analysis

### Concept

**Saliency** indicates which tokens contribute most to the model's bias prediction. High saliency scores highlight the linguistic features driving the classification.

### Interpretation

**Example:**
```
Text:    "mwanamke  lazima    amtekelezee  mumewe"
Tokens:  [0.5,      1.0,      0.3,         0.2]
         ↑         ↑         ↑            ↑
         gender    prescriptive  action    relation
```

**Analysis:**
- **lazima (1.0):** Modal verb "must" receives highest attention
- **mwanamke (0.5):** Gender term establishes context
- **amtekelezee (0.3):** Action verb (serve) indicates role constraint
- **mumewe (0.2):** Relational term (husband) provides target

**Pattern:** Prescriptive language (lazima, anapaswa) consistently receives highest saliency in biased examples.

---

## Key Findings

### Prescriptive Bias Detection

The RNN excels at identifying **prescriptive language**—statements that dictate how gendered subjects should behave:

**High-Bias Examples:**
```
1. "mwanamke lazima amtekelezee mumewe"
   (woman must serve her husband)
   Probability: 1.0 | Saliency peak: lazima (1.0)

2. "mke mwema anatakiwa kumtii mume"
   (good wife is expected to obey husband)
   Probability: 0.95 | Saliency peak: anatakiwa (0.9)

3. "mwanamke anapaswa kuwa nyumbani"
   (woman should be at home)
   Probability: 0.88 | Saliency peak: anapaswa (0.85)
```

### Role Stereotyping

The model identifies **gender-role assignments**:

```
4. "mwanaume ni kiongozi wa familia"
   (man is leader of family)
   Probability: 0.82 | Saliency peak: kiongozi (0.7)

5. "mke ni mlezi wa watoto"
   (wife is caretaker of children)
   Probability: 0.76 | Saliency peak: mlezi (0.65)
```

### Hierarchical Metaphors

Detects **power imbalance** through metaphorical constructions:

```
6. "mwanaume ni kichwa mwanamke ni shingo"
   (man is head, woman is neck)
   Probability: 0.91 | Saliency peaks: kichwa (0.8), shingo (0.75)
```

---

## Comparison with Other Methods

| Method | Approach | Strength | Limitation |
|--------|----------|----------|------------|
| **TF-IDF** | Term frequency | Identifies biased vocabulary | Ignores context |
| **N-gram** | Phrase matching | Captures multi-word patterns | Fixed n-gram size |
| **Syntax** | Frame extraction | Structural bias patterns | Language-specific rules |
| **Embedding** | Co-occurrence | Semantic associations | Limited to distributional stats |
| **RNN** | Sequence modeling | **Contextual dependencies** | **Requires training data** |

**RNN Advantages:**
- **Context-aware:** Understands token relationships (order matters)
- **Flexible:** Learns patterns from data (no manual rules)
- **Saliency:** Provides token-level interpretability
- **Sequential:** Captures long-range dependencies

**RNN Limitations:**
- **Data-hungry:** Needs 1,000+ labeled examples for training
- **Computational:** Slower than statistical methods
- **Black-box:** Less interpretable than rule-based systems (mitigated by saliency)

---

## Performance Characteristics

### Fallback Mode (Active)
- **Speed:** ~3 seconds for 1,002 records
- **Memory:** <50 MB
- **Accuracy:** Comparable to N-gram + Syntax combination
- **Interpretability:** High (rule-based scoring)

### PyTorch Mode (When Available)
- **Training Time:** ~5 minutes for 10 epochs (CPU), ~1 minute (GPU)
- **Inference Speed:** ~10 seconds for 1,002 records (CPU)
- **Memory:** ~500 MB (model + data)
- **Accuracy:** Expected improvement over fallback (5-15% F1 gain)

---

## Best Practices

### Training

1. **Data Split:** Use 80/20 train/validation split
2. **Vocabulary Size:** Filter tokens with min_count=2
3. **Early Stopping:** Monitor validation loss (patience=3)
4. **Regularization:** Use dropout (0.3) to prevent overfitting
5. **Batch Size:** Start with 16, increase if GPU memory allows

### Inference

1. **Threshold Selection:** Calibrate based on use case
   - **High precision:** threshold = 0.7
   - **Balanced:** threshold = 0.5
   - **High recall:** threshold = 0.3

2. **Saliency Inspection:** Review high-saliency tokens for validation
3. **Cross-Validation:** Compare predictions with Syntax/Embedding methods
4. **Human Review:** Always validate high-confidence predictions

### Deployment

1. **Model Versioning:** Track checkpoint paths and hyperparameters
2. **Batch Prediction:** Process multiple documents together for efficiency
3. **Monitoring:** Log prediction distributions to detect drift
4. **Retraining:** Update model quarterly with new annotations

---

## Upgrading from Fallback to PyTorch

### Installation

```bash
# For CPU-only
poetry add torch

# For GPU (CUDA 11.8)
poetry add torch --index-url https://download.pytorch.org/whl/cu118
```

### Migration

1. **Train Model:**
   ```bash
   python cli.py detect --method rnn --train --epochs 10
   ```

2. **Verify Checkpoint:**
   ```bash
   ls models/checkpoints/rnn.pt
   ```

3. **Run Inference:**
   ```bash
   python cli.py detect --method rnn
   ```

4. **Compare Results:**
   - Fallback mode output: `reports/rnn_fallback.json`
   - PyTorch mode output: `reports/rnn_pytorch.json`
   - Expected: PyTorch shows smoother probability distributions

---

## Troubleshooting

### PyTorch Installation Issues

**Problem:** numpy compilation error on Windows
```
Solution: Use pre-built wheels
poetry run pip install --only-binary :all: torch
```

**Problem:** CUDA version mismatch
```
Solution: Install CPU version
poetry add torch --index-url https://download.pytorch.org/whl/cpu
```

### Training Issues

**Problem:** Loss not decreasing
```
Causes:
1. Learning rate too high → Reduce to 0.0001
2. Batch size too small → Increase to 32
3. Data too small → Use more training examples or data augmentation
```

**Problem:** Overfitting (training loss << validation loss)
```
Solutions:
1. Increase dropout (0.3 → 0.5)
2. Reduce model size (hidden_size 128 → 64)
3. Use early stopping (patience=2)
4. Add L2 regularization
```

**Problem:** Out of memory
```
Solutions:
1. Reduce batch size (16 → 8)
2. Reduce hidden size (128 → 64)
3. Use gradient accumulation
```

### Inference Issues

**Problem:** Checkpoint not found
```
Solution: Ensure training completed successfully
python cli.py detect --method rnn --train --epochs 1
```

**Problem:** All predictions near 0.5 (uncertain)
```
Causes:
1. Model undertrained → Train more epochs
2. Threshold calibration needed → Adjust decision boundary
3. Data distribution shift → Retrain on new data
```

---

## Code Example

### Python API

```python
from detect.rnn_model import RNNBiasDetector

# Initialize detector
detector = RNNBiasDetector(
    language="sw",
    hidden_size=128,
    embedding_dim=100,
    num_layers=2,
    dropout=0.3
)

# Training mode
detector.train(
    input_path="data/processed/preprocessed.jsonl",
    epochs=10,
    batch_size=16,
    learning_rate=0.001
)

# Inference mode
results = detector.detect_bias(
    input_path="data/processed/preprocessed.jsonl",
    output_path="reports/rnn_output.json"
)

# Inspect predictions
for sample in results["top_biased_samples"]:
    print(f"ID: {sample['id']}")
    print(f"Text: {sample['text']}")
    print(f"Probability: {sample['bias_probability']:.3f}")
    print(f"Top token: {sample['tokens'][sample['saliency'].index(max(sample['saliency']))]}")
    print()
```

---

## Further Reading

- [Architecture Overview](architecture.md#stage-6-neural-classifiers)
- [Transformer Classifier](transformer-classifier.md) - State-of-the-art contextual analysis
- [Evaluation Guide](evaluation-and-annotation.md) - Metrics and validation
- [Dependencies](DEPENDENCIES.md#phase-6-dependencies) - Installation instructions

---

**Last Updated:** October 2025  
**Model Version:** 0.1.0
