# SUMU — Multilingual Gender-Bias Detection Toolkit

## Technical Specification (Implementation Plan)

**Version:** 0.1.0  
**Date:** October 2025  
**Prepared by:** SUMU Engineering Team

---

## 1.0 Overview and Purpose

### 1.1 Objective

The SUMU Toolkit is a command-line system and research framework for detecting, quantifying, and assisting the correction of **gender bias** in African-language text corpora.

It begins with surface statistical methods (TF-IDF and N-grams) and advances toward contextual and semantic models (Syntax, Embeddings, RNN/LSTM, Transformer).

### 1.2 Design Principles

1. **Progressive Complexity:** each stage adds analytical depth while remaining auditable
2. **Multilingual Extensibility:** all components handle multiple African languages under a common data schema
3. **Explainability First:** every model produces interpretable intermediate outputs
4. **Ethical Data Use:** only anonymized, consented data are processed

---

## 2.0 Repository Architecture

```
sumu/
├── cli.py
├── detect/
│   ├── preprocess.py
│   ├── tfidf_model.py
│   ├── ngram_model.py
│   ├── syntax_model.py
│   ├── embedding_model.py
│   ├── rnn_model.py
│   └── transformer_model.py
├── evaluate/
│   ├── metrics.py
│   ├── fairness.py
│   └── report.py
├── data/
│   ├── raw/
│   ├── processed/
│   ├── examples/
│   └── schema.yml
├── models/
│   ├── checkpoints/
│   └── manifests/
├── reports/
│   └── plots/
├── tests/
│   ├── conftest.py
│   ├── test_preprocess.py
│   ├── test_tfidf.py
│   ├── test_evaluator.py
│   └── README.md
├── docs/
│   ├── README.md
│   ├── DEPENDENCIES.md
│   ├── architecture.md
│   ├── statistical-methods.md
│   ├── syntax-and-embedding.md
│   ├── rnn-classifier.md
│   ├── transformer-classifier.md
│   ├── evaluation-and-annotation.md
│   └── testing-guide.md
└── README.md
```

Each submodule is self-contained and callable through the `cli.py` interface.

---

## 3.0 Data Schema (Multilingual Format)

### 3.1 Canonical Record

```json
{
  "id": "unique-id",
  "language": "sw",
  "biased_text": "Wanaume hawawezi kuwa na hisia",
  "translation_en": "Men cannot be emotional",
  "bias_subtype": ["Trait Stereotyping"],
  "bias_free_text": "Mwanaume anaweza kuwa na hisia",
  "bias_free_translation_en": "A man can have feelings.",
  "domain": "social|religious|family|education|workplace",
  "meta": {
    "source": "survey|crowdsourced|media",
    "annotator": "initials-or-code",
    "validated": true
  }
}
```

### 3.2 Multilingual Extensibility

- **language:** ISO-639-1 code
- **translation_en:** optional field enabling cross-language validation
- **bias_subtype:** list form supports compound categories
- **Primary model input:** `biased_text`; optional contrast → `bias_free_text`

---

## 4.0 Processing Pipeline Specification

### 4.1 Stage 1 – Preprocessing (`detect/preprocess.py`)

- Unicode normalization, case folding, punctuation cleaning
- Language-specific tokenization via registry:
  ```python
  tokenizer_registry = {"sw": sw_tokenize, "yo": yo_tokenize, ...}
  ```
- Gendered-term detection using lexicons under `data/lexicons/{lang}_gender_terms.json`
- Outputs anonymized token streams and gender signal tags to `data/processed/`

### 4.2 Stage 2 – TF-IDF Detector (`detect/tfidf_model.py`)

**Purpose:** establish a baseline view of gender-associated vocabulary

1. Vectorize sentences with TF-IDF weighting
2. Group by gender signal (masculine vs feminine)
3. Compute mean TF-IDF difference per token
4. Produce ranked list of tokens with highest positive/negative deltas

**Output:**
```json
{
  "model": "tfidf",
  "language": "sw",
  "top_terms": [...],
  "scores": {...}
}
```

### 4.3 Stage 3 – N-gram Detector (`detect/ngram_model.py`)

1. Generate 1-, 2-, and 3-grams
2. Calculate log-odds ratios between gender contexts
3. Flag phrases with highest association scores
4. Output JSON containing counts, log-odds values, and rank order

### 4.4 Stage 4 – Syntax Analysis (`detect/syntax_model.py`)

1. Parse each sentence to a dependency tree
2. Extract grammatical frames:
   - `PRONOUN → VERB → OBJECT`
   - `SUBJECT → COPULA → COMPLEMENT`
3. Compute frame frequencies per gender
4. Quantify bias by disparities in frame usage (e.g., "he leads" vs "she cares")
5. Output tabular frame statistics and example sentences

### 4.5 Stage 5 – Embedding Analysis (`detect/embedding_model.py`)

1. Train or load word embeddings for each language
2. Define gender direction vector from seed pairs (e.g., he–she, mwanaume–mwanamke)
3. Compute projection of each term onto that direction:
   ```
   bias(w) = cos(v_w, v_gender)
   ```
4. Rank and visualize terms by bias score; produce bilingual comparisons

**Implementation Notes:**
- Default implementation uses co-occurrence PMI method (no external dependencies)
- Full Word2Vec/FastText implementation available via optional dependencies
- See `DEPENDENCIES.md` for upgrade path

### 4.6 Stage 6 – RNN / LSTM Model (`detect/rnn_model.py`)

- **Task:** Sequence classifier predicting biased / neutral
- **Input:** token sequences; **Output:** bias probability and token-level saliency
- **Training data:** annotated records with `bias_subtype`
- **Architecture:**
  ```
  Embedding → BiLSTM → Attention → Dense → Sigmoid
  ```
- Save model state to `models/checkpoints/rnn.pt`

**Implementation Modes:**
- **Full Mode:** PyTorch-based training with BiLSTM and attention mechanism
- **Fallback Mode:** Heuristic-based classifier using lexical patterns when PyTorch unavailable

### 4.7 Stage 7 – Transformer Model (`detect/transformer_model.py`)

- Fine-tune multilingual contextual encoder internally
- Input includes language tag and text
- **Outputs:**
  - Bias probability
  - Attention distribution map
  - Pronoun-flip stability score Δ p(y|x)
- Checkpoints stored in `models/checkpoints/`

**Implementation Modes:**
- **Full Mode:** HuggingFace Transformers integration (mBERT/XLM-R)
- **Fallback Mode:** Enhanced contextual analyzer when transformers unavailable

### 4.8 Stage 8 – Evaluation (`evaluate/evaluator.py`)

**Task:** Comprehensive model evaluation with fairness and calibration metrics

**Metrics:**
1. **Classification Metrics** (at multiple thresholds):
   - Precision, Recall, F1-score
   - True Positives, False Positives, False Negatives, True Negatives

2. **Calibration Metrics** (threshold-independent):
   - Brier Score: Mean squared error between predicted probabilities and ground truth
   - Expected Calibration Error (ECE): Gap between confidence and accuracy across probability bins

3. **Fairness Metrics** (across gender signal groups):
   - Demographic Parity Gap: Maximum difference in positive prediction rates across groups
   - Group-specific positive rates (masculine, feminine, neutral)
   - Equalized Odds: True Positive Rate (TPR) and False Positive Rate (FPR) gaps across groups

4. **Per-Bias-Subtype Breakdown:**
   - Count and mean probability for each bias subtype (Role Stereotyping, Trait Stereotyping, etc.)

5. **Stability Analysis:**
   - Mean, min, max flip_stability scores (from transformer pronoun-flip tests)
   - Count of unstable predictions

**CLI Usage:**
```bash
python cli.py evaluate --pred reports/transformer_output.json \
                      --data data/processed/preprocessed.jsonl \
                      --output reports/eval_summary.json \
                      --thresholds 0.3 0.5 0.7 \
                      --bins 10
```

**Output:** `reports/eval_summary.json` with comprehensive metrics and fairness analysis

### 4.9 Stage 9 – Human-in-the-Loop (`evaluate/annotate.py`)

**Task:** Export samples for human review and ingest annotated results

**Export Strategies:**
1. **Uncertain Sampling:** Select samples closest to 0.5 probability (most ambiguous)
2. **High Confidence:** Select highest probability samples (validate model's confident predictions)
3. **Random Sampling:** Unbiased selection for inter-annotator agreement studies

**Export CLI:**
```bash
python cli.py annotate --mode export \
                      --pred reports/transformer_output.json \
                      --data data/processed/preprocessed.jsonl \
                      --output reports/annotation_queue.jsonl \
                      --k 200 \
                      --strategy uncertain
```

**Annotation Record Format:**
```json
{
  "id": "swa-0042",
  "text": "Original text...",
  "model_prediction": {
    "bias_probability": 0.65,
    "bias_type": "prescriptive"
  },
  "annotation": {
    "is_biased": true,
    "confidence": 4,
    "bias_type_corrected": "prescriptive",
    "notes": "Clear prescriptive language"
  }
}
```

**Ingest CLI:**
```bash
python cli.py annotate --mode ingest \
                      --annotations reports/annotation_queue.jsonl \
                      --output reports/annotation_summary.json
```

**Ingest Metrics:**
- Model-annotator agreement rate
- Annotation quality (mean confidence)
- Disagreement analysis

---

## 5.0 Command-Line Interface (CLI)

### 5.1 Primary Commands

```bash
# Preprocessing
python cli.py preprocess --input data/raw/biased.jsonl \
                        --output data/processed/preprocessed.jsonl \
                        --language sw

# Detection (all methods)
python cli.py detect --method <tfidf|ngram|syntax|embedding|rnn|transformer> \
                    --input data/processed/preprocessed.jsonl \
                    --output reports/<method>_output.json \
                    --language sw \
                    --top-k 20

# Detection with Training (RNN/Transformer)
python cli.py detect --method transformer \
                    --input data/processed/preprocessed.jsonl \
                    --output reports/transformer_output.json \
                    --train \
                    --epochs 10 \
                    --model-name bert-base-multilingual-cased

# Evaluation with Fairness Metrics
python cli.py evaluate --pred reports/transformer_output.json \
                       --data data/processed/preprocessed.jsonl \
                       --output reports/eval_summary.json \
                       --thresholds 0.3 0.5 0.7 \
                       --bins 10

# Annotation Export (HITL)
python cli.py annotate --mode export \
                       --pred reports/transformer_output.json \
                       --data data/processed/preprocessed.jsonl \
                       --output reports/annotation_queue.jsonl \
                       --k 200 \
                       --strategy uncertain

# Annotation Ingest
python cli.py annotate --mode ingest \
                       --annotations reports/annotation_queue.jsonl \
                       --output reports/annotation_summary.json

# Toolkit Info
python cli.py info
```

### 5.2 Behavior

- Each command invokes its corresponding module under `/detect/` or `/evaluate/`
- All commands return structured JSON for pipeline automation
- `--train` flag enables model training (requires PyTorch/transformers)
- Fallback modes activate automatically when optional dependencies unavailable
- Multi-threshold evaluation computes precision/recall/F1 at 0.3, 0.5, 0.7 by default
- Annotation export supports three sampling strategies: `uncertain`, `high`, `random`

---

## 6.0 Multilingual Handling

- Every processing stage accepts a language parameter
- Lexicons and tokenizers are registered per language
- Evaluation aggregates and compares cross-lingual results

---

## 7.0 Metrics and Performance Targets

| Metric                     | Definition                                   | Target  |
| -------------------------- | -------------------------------------------- | ------- |
| F1                         | Harmonic mean of Precision and Recall        | ≥ 0.70  |
| FP Gap                     | FP rate_male – FP rate_female                | ≤ 5 pp  |
| Adversarial Drift          | Output change after pronoun flip             | ≤ 20%   |
| Cross-lingual Consistency  | Label agreement between translations         | ≥ 80%   |

---

## 8.0 Development Phases and Deliverables

| Phase | Focus                          | Key Deliverables                                |
| ----- | ------------------------------ | ----------------------------------------------- |
| 1     | Preprocessing + TF-IDF + N-grams | Text normalization and baseline detectors       |
| 2     | Syntax + Embedding             | Grammatical frames and bias lexicons            |
| 3     | RNN/LSTM                       | Contextual classifier + saliency maps           |
| 4     | Transformer                    | Multilingual contextual detection + stability tests |
| 5     | Evaluation + HITL              | Metrics reports and annotation workflow         |

---

## 9.0 Data Volumes and Compute Guidelines

| Stage              | Typical Data Size   | Recommended Hardware |
| ------------------ | ------------------- | -------------------- |
| TF-IDF / N-gram    | ≤ 10k records       | CPU                  |
| Syntax / Embedding | 10k – 100k          | CPU                  |
| RNN / LSTM         | 10k – 100k labeled  | GPU                  |
| Transformer        | ≥ 20k labeled       | GPU (≥ 8 GB VRAM)    |

---

## 10.0 Output Report Format

```json
{
  "model": "ngram",
  "language": "sw",
  "timestamp": "2025-10-16T12:00:00Z",
  "summary": {
    "top_terms": [...],
    "bias_scores": {...},
    "metrics": { 
      "f1": 0.73, 
      "fp_gap": 4.8 
    }
  }
}
```

Reports are stored under `/reports/` and archived per experiment.

---

## 11.0 Ethics and Governance

- **Data Protection:** All records must be anonymized before processing
- **Annotator Privacy:** Use codes, not personal identifiers
- **Explainability:** Every model must output interpretable evidence for each decision
- **Non-Autonomy:** SUMU detects bias; it does not automatically rewrite content
- **Accountability:** Maintain model metadata (checkpoints, training data version, seed values)

---

## 12.0 Documentation

### 12.1 Documentation Structure

Comprehensive external-facing documentation is provided in the `docs/` directory:

| Document | Purpose | Audience |
|----------|---------|----------|
| **README.md** | Central navigation hub | All users |
| **DEPENDENCIES.md** | Installation and setup guide | Developers |
| **architecture.md** | System design and overview | Architects, researchers |
| **statistical-methods.md** | TF-IDF and N-gram guide | Data scientists |
| **syntax-and-embedding.md** | Structural and semantic methods | NLP researchers |
| **rnn-classifier.md** | BiLSTM with attention guide | ML engineers |
| **transformer-classifier.md** | mBERT/XLM-R fine-tuning guide | ML engineers |
| **evaluation-and-annotation.md** | Metrics and HITL workflows | Researchers, annotators |
| **testing-guide.md** | Quality assurance procedures | Developers |

### 12.2 Documentation Standards

1. **Format:** Markdown with CommonMark compliance
2. **Code Examples:** All examples use absolute paths from project root
3. **Cross-Linking:** Internal references use relative paths
4. **Terminology:** Consistent glossary across all documents
5. **Updates:** Documentation updated alongside code changes

### 12.3 Key Documentation Features

- **Progressive guides:** From statistical baselines to neural methods
- **CLI examples:** Copy-pasteable commands for each method
- **Troubleshooting:** Common issues and solutions
- **Best practices:** Performance tuning and deployment guidance
- **Cross-references:** Links between related topics

---

## 13.0 Testing Framework

### 13.1 Test Suite Overview

Comprehensive unit and integration tests using **pytest**:

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=detect --cov=evaluate --cov-report=html
```

### 13.2 Test Coverage

| Module | Test File | Coverage Target | Tests |
|--------|-----------|----------------|-------|
| Preprocessing | `test_preprocess.py` | >85% | 15+ |
| TF-IDF | `test_tfidf.py` | >75% | 10+ |
| Evaluation | `test_evaluator.py` | >90% | 15+ |

### 13.3 Test Categories

**Unit Tests:**
- Text normalization (Unicode, case folding, whitespace)
- Tokenization (word splitting, punctuation)
- Gender signal detection (masculine, feminine, neutral)
- Metric calculations (precision, recall, F1, Brier, ECE)
- Fairness computations (demographic parity, equalized odds)

**Integration Tests:**
- Full preprocessing pipeline
- Detection method workflows
- Evaluation with real predictions
- Edge cases (empty data, special characters, very long text)

**Fixtures (`conftest.py`):**
- Sample raw and preprocessed data
- Gender lexicon
- Temporary file creators
- Mock model outputs

### 13.4 Continuous Integration

Recommended GitHub Actions workflow:
```yaml
name: SUMU Tests
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v2
    - uses: actions/setup-python@v2
      with:
        python-version: '3.11'
    - run: |
        pip install pytest pytest-cov
        pytest tests/ -v --cov=detect --cov=evaluate
```

### 13.5 Test Development Guidelines

1. **Write tests first:** TDD approach for new features
2. **Maintain coverage:** >80% for new code
3. **Descriptive names:** Test names should describe behavior
4. **One assertion:** Focus each test on single behavior
5. **Use fixtures:** Leverage shared test data

---

## 14.0 Known Limitations

1. **Dataset Size:** 1,002 records limits neural model performance (optimal: 10,000+)
2. **Single Language:** Currently Swahili only (extensible to other African languages)
3. **Embedding Method:** Using PMI approximation (upgrade path to Word2Vec documented)
4. **No Neutral Examples:** Dataset contains only biased samples (affects precision/recall calculations)
5. **Windows Compilation:** PyTorch/transformers require pre-built wheels on Windows

## 15.0 Future Enhancements

**Short-Term:**
- Additional test coverage for N-gram, Syntax, Embedding, RNN, Transformer
- Full Word2Vec implementation replacing PMI
- Pre-trained embedding support
- Model ensemble (voting, stacking)

**Medium-Term:**
- Additional African languages (Yoruba, Hausa, Zulu)
- Cross-lingual consistency testing
- Web-based annotation interface
- Visualization dashboard (calibration curves, bias heatmaps)

**Long-Term:**
- REST API for web integration
- Model registry integration (HuggingFace Hub, MLflow)
- Automatic retraining pipeline
- Production deployment guides (Docker, Kubernetes)

---

## 16.0 Summary

The SUMU Multilingual Gender-Bias Detection Toolkit provides a comprehensive framework for detecting and analyzing gender bias in African-language text corpora. The system employs a progressive architecture spanning statistical baselines to neural contextual models.

**Key Design Principles:**
- **Progressive Complexity:** From TF-IDF to Transformers
- **Dual-Mode Operation:** Full neural models with lightweight fallbacks
- **Explainability:** Interpretable outputs at every stage
- **Fairness-Aware:** Demographic parity and calibration analysis
- **Extensible:** Modular design supporting multiple languages and methods

---

**Version:** 0.1.0  
**Last Updated:** October 2025
