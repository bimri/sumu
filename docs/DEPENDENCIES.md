# SUMU Dependencies Guide

**Purpose:** Manage external dependencies with poetry for Phase 5+ implementations  
**Date:** October 16, 2025

## Current Status

### Phases 1-4 ( Complete)
**Dependencies:** Python 3.11+ standard library only
- No external packages required
- Works on any Python 3.11+ installation
- Lightweight and portable

### Phase 5 ( Complete - Lightweight Version)
**Current Implementation:** Co-occurrence PMI (standard library)
**Future Upgrade:** Full word embeddings with gensim

---

## Future Dependencies (Phase 5+ Upgrade)

When ready to upgrade from co-occurrence to full embeddings:

### Setting Up Poetry Environment

```bash
# Initialize poetry (if not done)
cd C:\Users\User\Desktop\sumu
poetry init

# Create virtual environment
poetry install

# Activate virtual environment
poetry shell
```

### Installing Embedding Dependencies

```bash
# Full embedding support
poetry add gensim numpy scipy

# Alternative: FastText
poetry add fasttext

# For visualization
poetry add matplotlib scikit-learn
```

### Known Issues (Windows)

**Problem:** numpy/scipy require C compilers on Windows

**Solutions:**

1. **Use Pre-built Wheels** (Recommended):
   ```bash
   # Install from pre-built binaries
   poetry run pip install --only-binary :all: numpy scipy gensim
   ```

2. **Use Anaconda**:
   ```bash
   # Create conda environment
   conda create -n sumu python=3.11
   conda activate sumu
   conda install gensim numpy scipy
   ```

3. **Install Visual Studio Build Tools**:
   - Download from: https://visualstudio.microsoft.com/downloads/
   - Install "Desktop development with C++"
   - Then run: `poetry add gensim`

---

## Phase 6+ Dependencies (RNN/LSTM, Transformers)

### Deep Learning Setup

#### Option 1: PyTorch
```bash
poetry add torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Or for CUDA (GPU support)
poetry add torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

#### Option 2: TensorFlow
```bash
poetry add tensorflow

# Or for GPU
poetry add tensorflow-gpu
```

### NLP Libraries

```bash
# For syntax analysis enhancement
poetry add spacy
python -m spacy download sw_core_news_sm  # Swahili model if available

# For transformers
poetry add transformers tokenizers datasets

# For evaluation metrics
poetry add scikit-learn scipy
```

---

## Recommended Development Setup

### Full Development Environment

```toml
# pyproject.toml (for reference)
[tool.poetry]
name = "sumu"
version = "0.1.0"
description = "Multilingual Gender-Bias Detection Toolkit"
authors = ["SUMU Team"]
readme = "README.md"
requires-python = ">=3.11"

[tool.poetry.dependencies]
python = "^3.11"
# Lightweight baseline (Phases 1-5)
# No dependencies required

[tool.poetry.group.embeddings.dependencies]
# Optional: Full embedding support
gensim = {version = "^4.3", optional = true}
numpy = {version = "^1.24", optional = true}
scipy = {version = "^1.10", optional = true}

[tool.poetry.group.deep-learning.dependencies]
# Optional: RNN/LSTM/Transformer support
torch = {version = "^2.0", optional = true}
transformers = {version = "^4.30", optional = true}
tokenizers = {version = "^0.13", optional = true}

[tool.poetry.group.dev.dependencies]
pytest = "^7.4"
black = "^23.7"
mypy = "^1.5"

[tool.poetry.extras]
embeddings = ["gensim", "numpy", "scipy"]
deep-learning = ["torch", "transformers", "tokenizers"]
full = ["gensim", "numpy", "scipy", "torch", "transformers", "tokenizers"]
```

### Installing Optional Groups

```bash
# Install baseline only (Phases 1-4)
poetry install

# Install with embeddings
poetry install --extras embeddings

# Install with deep learning
poetry install --extras deep-learning

# Install everything
poetry install --extras full
```

---

## Upgrading Embedding Analyzer

To upgrade from co-occurrence to full Word2Vec/FastText:

### Step 1: Install Dependencies
```bash
poetry add gensim
```

### Step 2: Replace Implementation

In `detect/embedding_model.py`, replace co-occurrence logic with:

```python
from gensim.models import Word2Vec

class EmbeddingAnalyzer:
    def train_embeddings(self, documents):
        """Train Word2Vec model"""
        model = Word2Vec(
            sentences=documents,
            vector_size=100,
            window=5,
            min_count=3,
            workers=4,
            sg=1  # Skip-gram
        )
        return model
    
    def compute_gender_bias_score(self, word, model, seed_pairs):
        """Compute bias using cosine similarity in embedding space"""
        masc_vectors = [model.wv[s] for s in seed_pairs['masculine'] if s in model.wv]
        fem_vectors = [model.wv[s] for s in seed_pairs['feminine'] if s in model.wv]
        
        # Compute gender direction
        gender_direction = np.mean(masc_vectors, axis=0) - np.mean(fem_vectors, axis=0)
        
        # Project word onto gender direction
        if word in model.wv:
            word_vector = model.wv[word]
            bias_score = np.dot(word_vector, gender_direction)
            return bias_score
        return 0.0
```

### Step 3: Update CLI
No CLI changes needed - interface remains the same.

---

## Testing Dependencies

```bash
# Unit testing
poetry add --group dev pytest pytest-cov

# Type checking
poetry add --group dev mypy types-requests

# Code formatting
poetry add --group dev black isort

# Linting
poetry add --group dev flake8 pylint
```

---

## Compute Requirements by Phase

| Phase | CPU | RAM | GPU | Disk Space |
|-------|-----|-----|-----|------------|
| 1-4 (Baseline) | Any | 500 MB | No | 50 MB |
| 5 (Co-occur) | Any | 1 GB | No | 100 MB |
| 5 (Full Embed) | Modern | 2 GB | Optional | 200 MB |
| 6 (RNN/LSTM) | Modern | 4-8 GB | Recommended | 500 MB |
| 7 (Transformer) | High-end | 8-16 GB | Required | 2-5 GB |

---

## Environment Variables

### For GPU Support

```bash
# CUDA configuration (Windows)
set CUDA_VISIBLE_DEVICES=0

# Or (Linux/Mac)
export CUDA_VISIBLE_DEVICES=0
```

### For Memory Management

```python
# In code, for large datasets
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # TensorFlow
torch.set_num_threads(4)  # PyTorch
```

---

## Troubleshooting

### Issue: Poetry fails to resolve dependencies
**Solution:** Update poetry and clear cache
```bash
poetry self update
poetry cache clear --all pypi
```

### Issue: Out of memory during embedding training
**Solution:** Reduce parameters
```python
model = Word2Vec(
    vector_size=50,  # Smaller vectors
    min_count=5,     # Filter vocabulary
    workers=2        # Fewer workers
)
```

### Issue: Slow performance
**Solution:** Enable multiprocessing
```python
from multiprocessing import cpu_count
workers = max(1, cpu_count() - 1)
```

---

## Best Practices

1. **Use Virtual Environments**: Always isolate dependencies
2. **Pin Versions**: Specify exact versions for reproducibility
3. **Test Incrementally**: Add one dependency at a time
4. **Document**: Update this file when adding dependencies
5. **Check Licenses**: Verify compatibility (all recommended packages are permissive)

---

## License Information

| Package | License | Commercial Use |
|---------|---------|----------------|
| gensim | LGPL 2.1 |
| numpy | BSD |
| scipy | BSD |
| torch | BSD-style |
| transformers | Apache 2.0 |

---

## Contact

For dependency issues or questions:
- Check project issues on GitHub
- Consult poetry documentation: https://python-poetry.org/docs/
- Gensim docs: https://radimrehurek.com/gensim/
