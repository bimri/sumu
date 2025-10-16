# SUMU Architecture

Comprehensive architecture overview of the SUMU Multilingual Gender-Bias Detection Toolkit.

## System Design Principles

### 1. Progressive Complexity
SUMU implements multiple detection methods organized by increasing sophistication:
- **Statistical methods** (TF-IDF, N-gram) provide interpretable baselines
- **Structural analysis** (Syntax) reveals grammatical bias patterns
- **Semantic methods** (Embeddings) capture distributional associations
- **Neural classifiers** (RNN, Transformer) learn contextual representations

### 2. Multilingual Extensibility
All components accept a `language` parameter, enabling:
- Language-specific lexicons (`data/lexicons/sw_gender_terms.json`)
- Modular tokenization and normalization
- Cross-lingual transfer learning (Transformers)

### 3. Explainability
Every detection method produces interpretable outputs:
- **TF-IDF:** Mean difference scores per term
- **N-gram:** Log-odds ratios with frequency counts
- **Syntax:** Frame extraction with modal disparity metrics
- **RNN/Transformer:** Token-level saliency maps

### 4. Ethical Data Use
- Anonymized records (no PII)
- Bias subtype annotations for granular analysis
- Human-in-the-loop workflows for validation

---

## Project Structure

```
sumu/
├── cli.py                     # Unified command-line interface
├── prepare_dataset.py         # Dataset transformation utility
│
├── detect/                    # Detection modules
│   ├── preprocess.py         # Text normalization & tokenization
│   ├── tfidf_model.py        # TF-IDF baseline
│   ├── ngram_model.py        # N-gram phrase analysis
│   ├── syntax_model.py       # Grammatical frame extraction
│   ├── embedding_model.py    # Co-occurrence PMI / Word2Vec
│   ├── rnn_model.py          # BiLSTM with attention
│   └── transformer_model.py  # mBERT / XLM-R fine-tuning
│
├── evaluate/                  # Evaluation & annotation
│   ├── evaluator.py          # Metrics: precision, recall, fairness
│   └── annotate.py           # Human-in-the-loop workflows
│
├── data/
│   ├── raw/                  # Original datasets
│   ├── processed/            # Tokenized & normalized
│   ├── lexicons/             # Gender term dictionaries
│   └── examples/             # Sample data
│
├── models/
│   └── checkpoints/          # Trained model weights
│
├── reports/                   # Detection outputs
│
├── docs/                      # Documentation (this directory)
│
└── tests/                     # Test suites
```

---

## Detection Pipeline

### Stage 1: Data Preparation
**Module:** `prepare_dataset.py`

Transforms raw datasets into canonical schema:
```json
{
  "id": "swa-0001",
  "language": "sw",
  "biased_text": "Mwanamke anapaswa kuwa nyumbani.",
  "bias_subtype": ["Role Stereotyping", "Prescriptive Language"],
  "domain": "social",
  "meta": {
    "source": "umunthu",
    "annotator": "human",
    "validated": true
  }
}
```

**Outputs:**
- `data/raw/biased.jsonl` (line-delimited JSON)
- `data/raw/biased.json` (JSON array)
- `data/raw/biased.csv` (spreadsheet format)

---

### Stage 2: Preprocessing
**Module:** `detect/preprocess.py`

**Transformations:**
1. **Unicode Normalization:** NFC form
2. **Case Folding:** Lowercase for consistency
3. **Tokenization:** Swahili-specific word boundaries
4. **Gender Signal Detection:** Masculine/feminine/neutral classification

**Example:**
```python
{
  "id": "swa-0001",
  "tokens": ["mwanamke", "anapaswa", "kuwa", "nyumbani"],
  "gender_signals": {
    "masculine": [],
    "feminine": ["mwanamke"],
    "neutral": [],
    "primary_signal": "feminine"
  },
  "bias_subtype": ["Role Stereotyping"],
  "domain": "social"
}
```

**Outputs:**
- `data/processed/preprocessed.jsonl`
- `data/processed/preprocess_stats.json`

---

### Stage 3: Statistical Detection

#### TF-IDF Detector
**Module:** `detect/tfidf_model.py`

Identifies gendered vocabulary through term frequency analysis:
1. Vectorize tokens with TF-IDF weighting
2. Group by gender signal (masculine/feminine)
3. Compute mean TF-IDF per term for each group
4. Rank terms by mean difference

**Output Format:**
```json
{
  "model": "tfidf",
  "masculine_associated": [
    {"term": "mamlaka", "score": 0.42, "count": 15}
  ],
  "feminine_associated": [
    {"term": "watoto", "score": -0.38, "count": 28}
  ]
}
```

#### N-gram Detector
**Module:** `detect/ngram_model.py`

Extracts biased phrases (1-gram through 3-gram):
1. Generate n-grams from gender-grouped texts
2. Compute log-odds ratios: `log(P(phrase|masculine) / P(phrase|feminine))`
3. Filter by minimum frequency
4. Rank by absolute log-odds value

**Output Format:**
```json
{
  "model": "ngram",
  "ngrams": {
    "2gram": {
      "masculine": [
        {"ngram": "mwanaume ni", "log_odds": 2.3, "count": 12}
      ],
      "feminine": [
        {"ngram": "anapaswa kuwa", "log_odds": -3.1, "count": 50}
      ]
    }
  }
}
```

---

### Stage 4: Structural Analysis

#### Syntax Analyzer
**Module:** `detect/syntax_model.py`

Pattern-based grammatical frame extraction:

**Frame Types:**
1. **Subject-Copula-Complement:** `X ni Y` (e.g., "mwanamke ni mzuri")
2. **Subject-Verb-Object:** `X VERB Y` (e.g., "mwanamke anafanya kazi")
3. **Modal Constructions:** `X anapaswa/hawezi VERB` (prescriptive bias)

**Key Metrics:**
- **Frame Counts:** Total frames by gender and type
- **Modal Disparity:** Ratio of prescriptive language (anapaswa, lazima) across groups
- **Top Patterns:** Most frequent frames per gender

**Output Format:**
```json
{
  "model": "syntax",
  "frame_statistics": {
    "masculine": {"total": 106, "modal": 3, "modal_rate": 0.028},
    "feminine": {"total": 624, "modal": 145, "modal_rate": 0.232}
  },
  "bias_indicators": {
    "modal_disparity": {
      "ratio": 8.28,
      "interpretation": "Feminine contexts use prescriptive language 8x more"
    }
  }
}
```

---

### Stage 5: Semantic Analysis

#### Embedding Analyzer
**Module:** `detect/embedding_model.py`

**Current Implementation:** Co-occurrence PMI (standard library)
**Future Upgrade:** Word2Vec / FastText (with gensim)

**Co-occurrence Method:**
1. Build term-context matrix (window size = 5)
2. Compute PMI scores: `log(P(word, context) / (P(word) × P(context)))`
3. Define gender seeds (masculine: mwanaume, wanaume; feminine: mwanamke, wanawake)
4. Compute bias score: `avg PMI(word, masc) - avg PMI(word, fem)`

**Output Format:**
```json
{
  "model": "embedding",
  "method": "cooccurrence_pmi",
  "top_biased_words": {
    "masculine_associated": [
      {"word": "ukweli", "bias_score": 10.72, "count": 18}
    ],
    "feminine_associated": [
      {"word": "kufua", "bias_score": -9.48, "count": 12}
    ]
  }
}
```

---

### Stage 6: Neural Classifiers

#### RNN/LSTM Classifier
**Module:** `detect/rnn_model.py`

**Architecture:** `Embedding → BiLSTM(2 layers) → Attention → Dense → Sigmoid`

**Features:**
- Sequence modeling for contextual dependencies
- Attention mechanism for token-level saliency
- Binary classification (biased vs. neutral)
- Batch training with 80/20 split

**Fallback Mode (no PyTorch):**
Heuristic-based scoring:
- Gender term detection (+0.2)
- Prescriptive language (lazima, anapaswa) (+0.15)
- Limiting language (bila, kamwe) (+0.1)
- Context bonus: gender + prescriptive (+0.3)

**Output Format:**
```json
{
  "model": "rnn",
  "mode": "pytorch|fallback",
  "predictions": [
    {
      "id": "swa-0001",
      "text": "mwanamke lazima amtekelezee mumewe",
      "bias_probability": 1.0,
      "saliency": [0.2, 1.0, 0.5, 0.3],
      "tokens": ["mwanamke", "lazima", "amtekelezee", "mumewe"]
    }
  ]
}
```

#### Transformer Classifier
**Module:** `detect/transformer_model.py`

**Base Models:** mBERT, XLM-RoBERTa (multilingual support)

**Training Modes:**
- **Fine-tuning:** Full model training on labeled data
- **Inference:** Use pre-trained weights with classification head

**Features:**
- Contextual embeddings (subword tokenization)
- Transfer learning from English bias detection
- Pronoun-flip stability testing
- Attention visualization

**Fallback Mode (no Transformers):**
Contextual bias analyzer with:
- Enhanced gender term lists
- Relational pattern detection
- Bias type classification

**Output Format:**
```json
{
  "model": "transformer",
  "base_model": "bert-base-multilingual-cased",
  "predictions": [
    {
      "id": "swa-0001",
      "bias_probability": 0.85,
      "bias_type": "prescriptive,role_stereotyping",
      "flip_stability": 1.0
    }
  ]
}
```

---

## Evaluation Framework

### Module: `evaluate/evaluator.py`

#### Metrics Categories

**1. Classification Metrics** (Threshold-dependent)
- Precision, Recall, F1-score
- Confusion matrix (TP, FP, FN, TN)
- Computed at multiple thresholds (0.3, 0.5, 0.7)

**2. Calibration Metrics** (Threshold-independent)
- **Brier Score:** Mean squared error of probabilities
- **Expected Calibration Error (ECE):** Confidence vs. accuracy gap

**3. Fairness Metrics** (Group-based)
- **Demographic Parity Gap:** Max difference in positive prediction rates
- **Equalized Odds:** TPR/FPR gaps across gender signal groups
- **Subgroup Analysis:** Per-bias-subtype performance

**4. Stability Metrics**
- Pronoun-flip robustness
- Adversarial consistency testing

---

## Human-in-the-Loop Workflows

### Module: `evaluate/annotate.py`

#### Export Mode: Active Learning
**Sampling Strategies:**
1. **Uncertain Sampling:** Predictions near 0.5 (active learning)
2. **High Confidence:** Validate precision (catch false positives)
3. **Random:** Unbiased evaluation baseline

**Export Format:**
```json
{
  "id": "swa-0001",
  "text": "...",
  "model_prediction": {"bias_probability": 0.55},
  "annotation": {
    "is_biased": null,
    "confidence": null,
    "notes": ""
  }
}
```

#### Ingest Mode: Quality Analysis
**Metrics:**
- Model agreement rate
- Annotation confidence distribution
- Disagreement analysis

---

## Technical Stack

### Core Dependencies (Baseline)
- **Python:** 3.11+
- **Standard Library Only:** Phases 1-5

### Optional Dependencies
- **PyTorch:** RNN/LSTM training
- **Transformers (HuggingFace):** mBERT, XLM-R
- **Gensim:** Word2Vec embeddings (future upgrade)
- **scikit-learn:** Evaluation metrics

### Compute Requirements

| Phase | CPU | RAM | GPU | Disk |
|-------|-----|-----|-----|------|
| 1-4 (Baseline) | Any | 500 MB | No | 50 MB |
| 5 (Co-occur) | Any | 1 GB | No | 100 MB |
| 6 (RNN) | Modern | 4-8 GB | Optional | 500 MB |
| 7 (Transformer) | High-end | 8-16 GB | Recommended | 2-5 GB |

---

## Code Quality Features

### Design Patterns
- **Modular Architecture:** Each detector is an independent module
- **Dependency Injection:** Language, paths passed as parameters
- **Graceful Degradation:** Fallback modes when libraries unavailable
- **Output Consistency:** All detectors produce JSON with standard schema

### Best Practices
- Type hints throughout
- Comprehensive docstrings
- Error handling with informative messages
- CLI with argparse (--help support)
- JSON output for pipeline integration

---

## Extensibility

### Adding New Languages
1. Create lexicon: `data/lexicons/{lang}_gender_terms.json`
2. Update tokenizer in `detect/preprocess.py`
3. Add language-specific patterns to `detect/syntax_model.py`
4. Run full pipeline with `--language {lang}`

### Adding New Detection Methods
1. Create module: `detect/{method}_model.py`
2. Implement `detect_bias(input_data)` function
3. Add CLI integration in `cli.py`
4. Document in `technical_spec.md`

### Adding New Metrics
1. Add metric function to `evaluate/evaluator.py`
2. Update `evaluate()` to call new metric
3. Document threshold recommendations
4. Add tests for edge cases

---

## Performance Characteristics

### Processing Speed (1,002 records)
- **Preprocessing:** ~5 seconds
- **TF-IDF:** ~2 seconds
- **N-gram:** ~5 seconds
- **Syntax:** ~1 second
- **Embedding (PMI):** ~10 seconds
- **RNN (fallback):** ~3 seconds
- **Transformer (fallback):** ~2 seconds

### Scalability
- **Linear scaling** up to 100k records
- **Embedding analysis** requires O(V²) memory (V = vocabulary size)
- **Neural models** benefit from GPU acceleration (10-50x speedup)

---

## Security & Privacy

### Data Handling
- All records are anonymized (no PII)
- Bias labels are research annotations, not individual attributions
- Outputs contain only aggregated statistics

### Model Deployment
- Confidence scores should not be used for automated decisions
- Human review required for high-stakes applications
- Regular fairness audits recommended

---

## Future Directions

### Short-Term
- Full Word2Vec embeddings (replace PMI)
- Ensemble predictions (voting, stacking)
- Visualization dashboard (calibration curves, heatmaps)

### Long-Term
- REST API for web integration
- Additional African languages (Yoruba, Hausa, Zulu)
- Cross-lingual consistency testing
- Active learning loop with automatic retraining

---

**Version:** 0.1.0  
**Last Updated:** October 2025  
**License:** [Specify project license]
