# Testing Guide

Comprehensive quality assurance procedures for SUMU multilingual gender-bias detection toolkit.

## Overview

This guide covers:
- **Unit Testing:** Individual module validation
- **Integration Testing:** End-to-end pipeline verification
- **Performance Testing:** Speed and memory benchmarks
- **Cross-Method Validation:** Consistency checks across detection methods
- **Edge Cases:** Error handling and boundary conditions

---

## Quick Start

### Run Full Test Suite

```bash
# Test all detection methods
python cli.py detect --method tfidf
python cli.py detect --method ngram
python cli.py detect --method syntax
python cli.py detect --method embedding
python cli.py detect --method rnn
python cli.py detect --method transformer

# Verify outputs
ls -l reports/*.json
```

### Expected Results

All commands should complete without errors and produce valid JSON outputs.

---

## Phase-by-Phase Testing

### Phase 1: Data Preparation

**Module:** `prepare_dataset.py`

**Tests:**
```bash
# Run data transformation
python prepare_dataset.py

# Verify outputs
ls data/raw/biased.jsonl
ls data/raw/biased.json
ls data/raw/biased.csv
ls data/examples/sample.jsonl

# Check record count
wc -l data/raw/biased.jsonl  # Should be 1,002

# Validate JSON
python -m json.tool data/raw/biased.json > /dev/null
```

**Validation Checks:**
- ✓ 1,002 records in biased.jsonl
- ✓ All IDs unique (format: `swa-XXXX`)
- ✓ All required fields present
- ✓ UTF-8 encoding
- ✓ Valid JSON/CSV syntax

---

### Phase 2: Preprocessing

**Module:** `detect/preprocess.py`

**Tests:**
```bash
# Run preprocessing
python cli.py preprocess

# Verify outputs
ls data/processed/preprocessed.jsonl
ls data/processed/preprocess_stats.json

# Check statistics
cat data/processed/preprocess_stats.json | jq '.total_records, .total_tokens'
```

**Expected Stats:**
- Total records: 1,002
- Total tokens: ~8,315
- Gender signals detected: >1,000

**Validation Checks:**
- ✓ All tokens lowercase
- ✓ Gender signals accurate (spot-check 10 samples)
- ✓ No PII leakage
- ✓ Tokens properly separated (no `"kwa,mgomba"`)

---

### Phase 3: Statistical Detection

#### TF-IDF Detector

```bash
# Run detection
python cli.py detect --method tfidf --top-k 20

# Verify output
cat reports/tfidf_output.json | jq '.masculine_associated[0], .feminine_associated[0]'
```

**Validation:**
- ✓ Output file exists
- ✓ `masculine_associated` contains expected terms (mamlaka, mwanaume)
- ✓ `feminine_associated` contains expected terms (watoto, mwanamke)
- ✓ Scores are numeric and ranked

#### N-gram Detector

```bash
# Run detection
python cli.py detect --method ngram --top-k 20

# Verify n-gram types
cat reports/ngram_output.json | jq '.ngrams | keys'
```

**Validation:**
- ✓ Contains 1-gram, 2-gram, 3-gram results
- ✓ Log-odds values are non-zero
- ✓ Top phrases are meaningful
- ✓ Frequency counts match min_count threshold

---

### Phase 4: Syntax Analysis

```bash
# Run syntax detection
python cli.py detect --method syntax --top-k 15

# Check frame statistics
cat reports/syntax_output.json | jq '.frame_statistics'
```

**Expected Results:**
- Masculine frames: ~106
- Feminine frames: ~624
- Modal disparity ratio: ~8x

**Validation:**
- ✓ Frame statistics computed
- ✓ Modal disparity ~8x
- ✓ Top pattern "mwanamke anapaswa kuwa" present
- ✓ Grammatically valid frames

---

### Phase 5: Embedding Analysis

```bash
# Run embedding detection
python cli.py detect --method embedding --top-k 15

# Check vocabulary size
cat reports/embedding_output.json | jq '.parameters.vocab_size'
```

**Expected Results:**
- Vocabulary: ~494 words (min_count=3)
- Processing time: <30 seconds

**Validation:**
- ✓ PMI scores computed
- ✓ Masculine/feminine associations make sense
- ✓ Bias scores = masc_score - fem_score
- ✓ Co-occurrence matrix built

---

### Phase 6: RNN Classifier

```bash
# Run RNN detection (fallback mode)
python cli.py detect --method rnn

# Check prediction distribution
cat reports/rnn_output.json | jq '.statistics'
```

**Expected Results (Fallback):**
- Total records: 1,002
- High bias: ~44 samples (>0.7)
- Mean probability: ~0.3

**Validation:**
- ✓ Bias probabilities in [0.0, 1.0]
- ✓ Saliency scores provided
- ✓ Token-level interpretation available

---

### Phase 7: Transformer Classifier

```bash
# Run transformer detection (fallback mode)
python cli.py detect --method transformer

# Check bias type distribution
cat reports/transformer_output.json | jq '.bias_type_distribution'
```

**Expected Results (Fallback):**
- High/medium/low bias distribution
- Bias types: prescriptive, role_stereotyping, etc.
- Flip stability scores (if enabled)

**Validation:**
- ✓ Predictions generated
- ✓ Bias types classified
- ✓ Stability metrics computed (if applicable)

---

## Cross-Method Validation

### Consistency Tests

**Objective:** Verify that different methods produce consistent results for clear cases.

```bash
# Extract top masculine terms from each method
cat reports/tfidf_output.json | jq '.masculine_associated[0:5] | .[].term'
cat reports/ngram_output.json | jq '.ngrams."1gram".masculine[0:5] | .[].ngram'
cat reports/embedding_output.json | jq '.top_biased_words.masculine_associated[0:5] | .[].word'
```

**Expected:** Common terms like "mwanaume", "mamlaka" appear across methods.

### Quantitative Overlap

**Test:** Measure agreement between methods.

```python
# Python script to compute overlap
import json

# Load outputs
with open('reports/tfidf_output.json') as f:
    tfidf = set([t['term'] for t in json.load(f)['masculine_associated'][:20]])

with open('reports/embedding_output.json') as f:
    embed = set([w['word'] for w in json.load(f)['top_biased_words']['masculine_associated'][:20]])

# Compute Jaccard similarity
overlap = len(tfidf & embed) / len(tfidf | embed)
print(f"TF-IDF ∩ Embedding: {overlap:.2%}")  # Expected: >40%
```

---

## Performance Testing

### Speed Benchmarks

**Objective:** Ensure processing completes in reasonable time.

```bash
# Benchmark each method
time python cli.py detect --method tfidf
time python cli.py detect --method ngram
time python cli.py detect --method syntax
time python cli.py detect --method embedding
time python cli.py detect --method rnn
time python cli.py detect --method transformer
```

**Expected Times (1,002 records):**
| Method | Expected Time |
|--------|---------------|
| TF-IDF | <5 seconds |
| N-gram | <10 seconds |
| Syntax | <3 seconds |
| Embedding | <30 seconds |
| RNN (fallback) | <5 seconds |
| Transformer (fallback) | <5 seconds |

### Memory Profiling

```bash
# Monitor memory usage (Linux/Mac)
/usr/bin/time -v python cli.py detect --method embedding 2>&1 | grep "Maximum resident"

# Windows PowerShell
Measure-Command { python cli.py detect --method embedding }
```

**Expected:** Peak memory < 500 MB for full dataset.

---

## Edge Case Testing

### Empty/Minimal Data

```bash
# Test with single record
head -n 1 data/raw/biased.jsonl > data/test/single.jsonl
python cli.py preprocess --input data/test/single.jsonl --output data/test/single_preprocessed.jsonl
python cli.py detect --method tfidf --input data/test/single_preprocessed.jsonl
```

**Expected:** Graceful handling (warning, not crash).

### Special Characters

```bash
# Create test with special characters
echo '{"id":"test-001","language":"sw","biased_text":"Mwanamke @#$ ni 100% ☺"}' > data/test/special.jsonl
python cli.py preprocess --input data/test/special.jsonl --output data/test/special_preprocessed.jsonl
```

**Expected:** Special chars handled (removed or preserved intentionally).

### Missing Fields

```bash
# Test with missing optional fields
echo '{"id":"test-002","language":"sw","biased_text":"Test text"}' > data/test/minimal.jsonl
python cli.py preprocess --input data/test/minimal.jsonl --output data/test/minimal_preprocessed.jsonl
```

**Expected:** Processing continues with default values.

### Interrupt Handling

```bash
# Start long process and interrupt (Ctrl+C)
python cli.py detect --method embedding &
PID=$!
sleep 2
kill -INT $PID
```

**Expected:** Clean shutdown, no corrupted files.

---

## Integration Testing

### End-to-End Pipeline

**Scenario:** New user runs full workflow.

```bash
# 1. Prepare dataset
python prepare_dataset.py

# 2. Preprocess
python cli.py preprocess

# 3. Run all detection methods
for method in tfidf ngram syntax embedding rnn transformer; do
    python cli.py detect --method $method
done

# 4. Verify all outputs
for method in tfidf ngram syntax embedding rnn transformer; do
    test -f reports/${method}_output.json && echo "$method: ✓" || echo "$method: ✗"
done
```

**Expected:** All methods complete successfully.

### Reproducibility Test

**Objective:** Same inputs produce same outputs.

```bash
# Run twice
python cli.py detect --method tfidf --output reports/run1.json
python cli.py detect --method tfidf --output reports/run2.json

# Compare outputs
diff reports/run1.json reports/run2.json
```

**Expected:** Identical outputs (excluding timestamps).

---

## Evaluation Testing

### Metrics Computation

```bash
# Run evaluation on transformer output
python cli.py evaluate \
    --pred reports/transformer_output.json \
    --data data/processed/preprocessed.jsonl \
    --output reports/eval_test.json \
    --thresholds 0.3 0.5 0.7

# Verify metrics exist
cat reports/eval_test.json | jq '.calibration, .thresholds."0.5".classification'
```

**Validation:**
- ✓ Brier score computed
- ✓ ECE computed
- ✓ Precision/recall/F1 for each threshold
- ✓ Fairness metrics computed

---

## Annotation Testing

### Export Workflow

```bash
# Export uncertain samples
python cli.py annotate --mode export \
    --pred reports/transformer_output.json \
    --data data/processed/preprocessed.jsonl \
    --output data/test/annotation_queue.jsonl \
    --k 50 \
    --strategy uncertain

# Check export format
cat data/test/annotation_queue.jsonl | head -n 1 | jq '.annotation'
```

**Validation:**
- ✓ 50 samples exported
- ✓ Annotation template present
- ✓ Model predictions included

### Ingest Workflow

```bash
# Create mock annotations
cp data/test/annotation_queue.jsonl data/test/annotated.jsonl
# (Manually fill a few annotation fields)

# Ingest
python cli.py annotate --mode ingest \
    --annotations data/test/annotated.jsonl \
    --output data/test/ingest_summary.json

# Check summary
cat data/test/ingest_summary.json | jq '.model_agreement'
```

**Validation:**
- ✓ Agreement rate computed
- ✓ Quality metrics computed
- ✓ Disagreements identified

---

## Automated Test Suite

### Python Unit Tests

**Location:** `tests/test_detect.py` (if implemented)

```python
import pytest
from detect.tfidf_model import TfidfDetector

def test_tfidf_basic():
    detector = TfidfDetector(language="sw")
    results = detector.detect_bias(
        input_path="data/processed/preprocessed.jsonl",
        top_k=10
    )
    assert "masculine_associated" in results
    assert len(results["masculine_associated"]) == 10

def test_preprocessing():
    from detect.preprocess import preprocess_text
    text = "MWANAMKE ni MZURI"
    tokens = preprocess_text(text, language="sw")
    assert tokens == ["mwanamke", "ni", "mzuri"]

# Run tests
# pytest tests/test_detect.py
```

---

## Regression Testing

### Baseline Comparison

**Objective:** Ensure code changes don't break existing functionality.

```bash
# Save current outputs as baseline
mkdir -p baselines/v0.1.0
cp reports/*.json baselines/v0.1.0/

# After code changes, compare
for file in reports/*.json; do
    basename=$(basename $file)
    diff <(jq -S 'del(.timestamp)' baselines/v0.1.0/$basename) \
         <(jq -S 'del(.timestamp)' $file) \
        && echo "$basename: ✓" || echo "$basename: ✗ CHANGED"
done
```

---

## Continuous Integration (CI)

### GitHub Actions Workflow

**File:** `.github/workflows/test.yml`

```yaml
name: SUMU Tests

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    
    steps:
    - uses: actions/checkout@v2
    
    - name: Set up Python
      uses: actions/setup-python@v2
      with:
        python-version: '3.11'
    
    - name: Install dependencies
      run: |
        python -m pip install --upgrade pip
        pip install poetry
        poetry install
    
    - name: Run tests
      run: |
        poetry run python prepare_dataset.py
        poetry run python cli.py preprocess
        poetry run python cli.py detect --method tfidf
        poetry run python cli.py detect --method ngram
        poetry run python cli.py detect --method syntax
        poetry run python cli.py evaluate --pred reports/tfidf_output.json
    
    - name: Upload artifacts
      uses: actions/upload-artifact@v2
      with:
        name: test-reports
        path: reports/
```

---

## Troubleshooting

### Common Issues

**Issue:** Tests fail on Windows with encoding errors
```bash
# Set UTF-8 encoding
set PYTHONIOENCODING=utf-8
python cli.py preprocess
```

**Issue:** JSON validation fails
```bash
# Check for trailing commas or syntax errors
python -m json.tool reports/output.json
```

**Issue:** Performance regression (tests taking too long)
```bash
# Profile slow function
python -m cProfile -s cumtime cli.py detect --method embedding
```

---

## Best Practices

### Before Each Release

1. ✅ Run full test suite on 3 platforms (Linux, macOS, Windows)
2. ✅ Verify all CLI commands in documentation work
3. ✅ Check performance benchmarks (no >20% slowdown)
4. ✅ Test with small (10 records) and large (10,000+ records) datasets
5. ✅ Run fairness audits on all models
6. ✅ Update CHANGELOG with test results

### For Contributors

1. Add tests for new features
2. Run `python cli.py detect --method <your_method>` before committing
3. Check code coverage (aim for >80%)
4. Document any new test procedures in this guide

---

## Test Checklist

Use this checklist before major releases:

```
Data Preparation
[ ] 1,002 records generated
[ ] All formats valid (JSONL, JSON, CSV)
[ ] UTF-8 encoding verified

Preprocessing
[ ] 8,315 tokens processed
[ ] Gender signals detected
[ ] No PII leakage

Detection Methods
[ ] TF-IDF: top-k terms valid
[ ] N-gram: log-odds computed
[ ] Syntax: modal disparity ~8x
[ ] Embedding: PMI scores computed
[ ] RNN: saliency provided
[ ] Transformer: bias types classified

Evaluation
[ ] Precision/recall/F1 computed
[ ] Calibration metrics (Brier, ECE)
[ ] Fairness gaps measured
[ ] Subtype breakdown generated

Annotation
[ ] Export workflow tested
[ ] Ingest workflow tested
[ ] Agreement rate computed

Performance
[ ] All methods < 60 seconds total
[ ] Memory < 500 MB
[ ] No crashes or hangs

Integration
[ ] End-to-end pipeline works
[ ] Reproducible results
[ ] Cross-method consistency

Edge Cases
[ ] Single record handled
[ ] Special characters handled
[ ] Missing fields handled
[ ] Interrupt (Ctrl+C) handled
```

---

## Further Reading

- [Architecture Overview](architecture.md) - System design
- [Evaluation Guide](evaluation-and-annotation.md) - Metrics and validation
- [Dependencies](DEPENDENCIES.md) - Installation requirements

---

**Last Updated:** October 2025  
**Test Suite Version:** 0.1.0
