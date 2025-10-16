# SUMU Documentation

Comprehensive documentation for the SUMU Multilingual Gender-Bias Detection Toolkit.

## Documentation Structure

### Core Documentation (Root Directory)

- **[README.md](../README.md)** - Project overview, quick start, and usage examples
- **[technical_spec.md](../technical_spec.md)** - Complete technical specification
- **[STRUCTURE.md](../STRUCTURE.md)** - Project organization and file structure

### Detection Methods

- **[statistical-methods.md](statistical-methods.md)** - TF-IDF and N-gram baseline methods
- **[syntax-and-embedding.md](syntax-and-embedding.md)** - Syntax analysis and embedding-based detection
- **[rnn-classifier.md](rnn-classifier.md)** - BiLSTM sequence classification with attention
- **[transformer-classifier.md](transformer-classifier.md)** - Contextual bias detection with mBERT/XLM-R

### Evaluation & Quality

- **[evaluation-and-annotation.md](evaluation-and-annotation.md)** - Fairness metrics and human-in-the-loop workflows
- **[testing-guide.md](testing-guide.md)** - Testing procedures and quality assurance

### Development

- **[DEPENDENCIES.md](DEPENDENCIES.md)** - Installation, optional dependencies, and fallback modes
- **[architecture.md](architecture.md)** - System architecture and design principles

## Quick Navigation

### Getting Started
1. [Install dependencies](DEPENDENCIES.md#installation)
2. [Run your first detection](../README.md#quick-start)
3. [Understand the results](evaluation-and-annotation.md#metrics)

### Understanding Detection Methods

| Method | Type | Best For | Documentation |
|--------|------|----------|---------------|
| **TF-IDF** | Statistical | Baseline vocabulary analysis | [technical_spec.md](../technical_spec.md#42-stage-2--tf-idf-detector) |
| **N-gram** | Statistical | Phrase-level bias patterns | [technical_spec.md](../technical_spec.md#43-stage-3--n-gram-detector) |
| **Syntax** | Structural | Grammatical frame analysis | [syntax-and-embedding.md](syntax-and-embedding.md#syntax-analysis) |
| **Embedding** | Semantic | Co-occurrence relationships | [syntax-and-embedding.md](syntax-and-embedding.md#embedding-analysis) |
| **RNN** | Contextual | Sequence-level classification | [rnn-classifier.md](rnn-classifier.md) |
| **Transformer** | Contextual | State-of-the-art contextual analysis | [transformer-classifier.md](transformer-classifier.md) |

### Evaluation & Quality Assurance

- **Fairness Metrics:** [Demographic parity and equalized odds](evaluation-and-annotation.md#fairness-metrics)
- **Calibration Analysis:** [Brier score and ECE](evaluation-and-annotation.md#calibration-metrics)
- **Human Annotation:** [Export, annotate, and ingest workflows](evaluation-and-annotation.md#annotation-workflow)
- **Testing:** [Automated test suite](testing-guide.md)

## Documentation Conventions

### Code Examples

All code examples use absolute paths from project root:
```bash
python cli.py detect --method transformer
```

### File References

- **Module paths:** `detect/transformer_model.py`
- **Data paths:** `data/processed/preprocessed.jsonl`
- **Output paths:** `reports/transformer_output.json`

### Terminology

- **Bias Detection:** Identifying gender-stereotyped language patterns
- **Gender Signal:** Linguistic markers indicating gender context (masculine/feminine/neutral)
- **Bias Probability:** Model confidence score (0.0-1.0) that text contains gender bias
- **Fairness Gap:** Difference in model performance across demographic groups

## Contributing to Documentation

When adding new features:
1. Update relevant method documentation
2. Add CLI examples to README.md
3. Update technical_spec.md with specifications
4. Include test cases in testing-guide.md

---

**Version:** 0.1.0  
**Last Updated:** October 2025
