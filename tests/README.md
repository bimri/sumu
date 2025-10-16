# SUMU Test Suite

Comprehensive unit and integration tests for the SUMU Multilingual Gender-Bias Detection Toolkit.

## Overview

This test suite uses **pytest** to validate functionality across all SUMU modules:
- Preprocessing (tokenization, normalization, gender signal detection)
- Statistical methods (TF-IDF, N-gram)
- Evaluation metrics (precision, recall, fairness, calibration)
- Detection pipeline integration

---

## Installation

### Install pytest

```bash
# Using poetry (recommended)
poetry add --group dev pytest pytest-cov

# Or using pip
pip install pytest pytest-cov
```

---

## Running Tests

### Run All Tests

```bash
# From project root
pytest tests/

# With verbose output
pytest tests/ -v

# With coverage report
pytest tests/ --cov=detect --cov=evaluate --cov-report=html
```

### Run Specific Test Files

```bash
# Test preprocessing only
pytest tests/test_preprocess.py -v

# Test TF-IDF only
pytest tests/test_tfidf.py -v

# Test evaluation metrics only
pytest tests/test_evaluator.py -v
```

### Run Specific Test Classes

```bash
# Test gender signal detection
pytest tests/test_preprocess.py::TestGenderSignalDetection -v

# Test binary classification metrics
pytest tests/test_evaluator.py::TestBinaryMetrics -v
```

### Run Specific Test Functions

```bash
# Test a single function
pytest tests/test_preprocess.py::TestTokenization::test_tokenize_basic -v
```

---

## Test Structure

### Test Files

| File | Coverage | Test Count |
|------|----------|------------|
| `conftest.py` | Shared fixtures and configuration | N/A |
| `test_preprocess.py` | Text normalization, tokenization, gender detection | 15+ tests |
| `test_tfidf.py` | TF-IDF bias detection | 10+ tests |
| `test_evaluator.py` | Evaluation metrics (classification, calibration, fairness) | 15+ tests |

### Fixtures (conftest.py)

**Sample Data:**
- `sample_raw_data` - Raw dataset in canonical format
- `sample_preprocessed_data` - Preprocessed tokens with gender signals
- `sample_predictions` - Model predictions for evaluation
- `gender_lexicon` - Swahili gender term dictionary

**Temporary Files:**
- `temp_data_file` - Temporary JSONL input file
- `temp_preprocessed_file` - Temporary preprocessed JSONL file
- `temp_output_file` - Temporary output JSON file

**Utilities:**
- `project_root` - Path to project root directory
- `mock_model_output` - Mock predictions for annotation testing

---

## Test Categories

### 1. Preprocessing Tests (`test_preprocess.py`)

**Test Classes:**
- `TestTextNormalization` - Unicode, case folding, whitespace
- `TestTokenization` - Word splitting, punctuation handling
- `TestGenderSignalDetection` - Masculine/feminine/neutral detection
- `TestDocumentPreprocessing` - Full document processing
- `TestDatasetPreprocessing` - Batch processing
- `TestEdgeCases` - Special characters, empty text, very long text

**Example:**
```python
def test_normalize_basic(self):
    text = "MWANAMKE Anapaswa KUWA"
    result = normalize_text(text)
    assert result == "mwanamke anapaswa kuwa"
```

### 2. TF-IDF Tests (`test_tfidf.py`)

**Test Classes:**
- `TestTfidfBasic` - Initialization, return types, top-k parameter
- `TestTfidfTermScoring` - Score calculation and ranking
- `TestTfidfGrouping` - Gender-based term grouping
- `TestTfidfOutput` - Output file creation and format
- `TestTfidfEdgeCases` - Empty datasets, single documents

**Example:**
```python
def test_detect_bias_returns_dict(self, temp_preprocessed_file, temp_output_file):
    detector = TfidfDetector(language="sw")
    results = detector.detect_bias(
        input_path=temp_preprocessed_file,
        output_path=temp_output_file,
        top_k=5
    )
    assert isinstance(results, dict)
    assert "masculine_associated" in results
    assert "feminine_associated" in results
```

### 3. Evaluation Tests (`test_evaluator.py`)

**Test Classes:**
- `TestBinaryMetrics` - Precision, recall, F1, confusion matrix
- `TestBrierScore` - Calibration measurement
- `TestExpectedCalibrationError` - ECE with different bin counts
- `TestDemographicParity` - Fairness across groups
- `TestEqualizedOdds` - TPR/FPR equality
- `TestMetricsIntegration` - Full evaluation pipeline

**Example:**
```python
def test_perfect_predictions(self):
    y_true = [1, 1, 0, 0, 1]
    y_pred = [1, 1, 0, 0, 1]
    metrics = binary_classification_metrics(y_true, y_pred)
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
```

---

## Test Coverage

### Current Coverage

Run coverage report:
```bash
pytest tests/ --cov=detect --cov=evaluate --cov-report=term-missing
```

**Target Coverage:**
- **Preprocessing:** >85%
- **Detection Methods:** >75%
- **Evaluation:** >90%

### Generate HTML Coverage Report

```bash
pytest tests/ --cov=detect --cov=evaluate --cov-report=html
open htmlcov/index.html  # View in browser
```

---

## Writing New Tests

### Template for New Test File

```python
"""
Tests for [module_name].
"""

import sys
from pathlib import Path
import pytest

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from [module_path] import [functions_to_test]


class TestBasicFunctionality:
    """Test basic functionality."""
    
    def test_something(self, fixture_name):
        """Test description."""
        # Arrange
        input_data = ...
        
        # Act
        result = function_under_test(input_data)
        
        # Assert
        assert result == expected_value


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
```

### Best Practices

1. **Use Descriptive Names:** Test names should describe what they test
2. **One Assertion Per Test:** Focus each test on a single behavior
3. **Use Fixtures:** Leverage conftest.py fixtures for common setup
4. **Test Edge Cases:** Empty inputs, very large inputs, special characters
5. **Document Tests:** Add docstrings explaining what each test validates

---

## Continuous Integration

### GitHub Actions Example

Create `.github/workflows/test.yml`:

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
        pip install pytest pytest-cov
    
    - name: Run tests
      run: |
        pytest tests/ -v --cov=detect --cov=evaluate
    
    - name: Upload coverage
      uses: codecov/codecov-action@v2
```

---

## Troubleshooting

### Import Errors

**Problem:** `ModuleNotFoundError: No module named 'detect'`

**Solution:** Make sure you're running from project root:
```bash
cd C:\Users\User\Desktop\sumu
pytest tests/
```

### Fixture Not Found

**Problem:** `fixture 'temp_data_file' not found`

**Solution:** Ensure `conftest.py` is in the `tests/` directory.

### Tests Pass Locally But Fail in CI

**Problem:** Different environment or Python version

**Solution:**
1. Check Python version matches (3.11+)
2. Verify all dependencies installed
3. Check file path handling (Windows vs Linux)

---

## Test Data

### Sample Dataset

Tests use minimal sample data (3 records):
- 1 masculine-gendered example
- 2 feminine-gendered examples
- Various bias subtypes (Role Stereotyping, Trait Stereotyping, etc.)

### Adding More Test Data

To add more test data, edit `conftest.py`:

```python
@pytest.fixture
def sample_raw_data() -> List[Dict]:
    return [
        # Add more test records here
    ]
```

---

## Performance Testing

### Benchmark Tests

Add performance markers:

```python
import pytest

@pytest.mark.slow
def test_large_dataset_processing(self):
    """Test processing of large dataset."""
    # Create 10,000 record dataset
    ...

# Run only fast tests
pytest tests/ -m "not slow"

# Run all tests including slow ones
pytest tests/
```

---

## Future Test Additions

### Planned Test Files

- [ ] `test_ngram.py` - N-gram detection tests
- [ ] `test_syntax.py` - Syntax analysis tests
- [ ] `test_embedding.py` - Embedding/PMI tests
- [ ] `test_rnn.py` - RNN classifier tests
- [ ] `test_transformer.py` - Transformer classifier tests
- [ ] `test_annotate.py` - Annotation workflow tests
- [ ] `test_cli.py` - Command-line interface tests
- [ ] `test_integration.py` - End-to-end pipeline tests

---

## Contributing

When adding new functionality to SUMU:

1. **Write tests first** (TDD approach)
2. **Ensure tests pass** before committing
3. **Maintain >80% coverage** for new code
4. **Update this README** if adding new test files

---

## Resources

- [pytest Documentation](https://docs.pytest.org/)
- [pytest-cov Documentation](https://pytest-cov.readthedocs.io/)
- [Testing Best Practices](https://docs.python-guide.org/writing/tests/)

---

**Last Updated:** October 2025  
**pytest Version:** 7.4+  
**Python Version:** 3.11+
