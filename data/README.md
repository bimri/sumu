# SUMU Dataset Directory

## Overview

This directory contains the processed Swahili gender-bias dataset (`umunthu-swa-set`) transformed into the canonical schema defined in `technical_spec.md`.

## Directory Structure

```
data/
├── raw/                    # Processed dataset in multiple formats
│   ├── biased.jsonl       # JSONL format (one record per line)
│   ├── biased.json        # JSON array format
│   └── biased.csv         # CSV format (flattened structure)
├── processed/             # Will contain preprocessed/tokenized data
├── examples/              # Sample records for testing
│   └── sample.jsonl       # First 10 records
├── hitl/                  # Human-in-the-loop annotations
└── README.md              # This file

```

## Dataset Statistics

- **Total Records**: 1,002
- **Language**: Swahili (sw)
- **Source**: Umunthu Swahili Gender Bias Dataset

### Bias Subtype Distribution

| Subtype                          | Count |
|----------------------------------|-------|
| Cultural Stereotype              | 296   |
| Trait Stereotyping               | 247   |
| Religious Stereotype             | 239   |
| Diminutive Language              | 175   |
| Role Stereotyping                | 158   |
| Exclusionary Language            | 104   |
| Unnecessary Gender Specification | 96    |
| Occupational Stereotyping        | 76    |

## Schema

Each record follows this canonical structure:

```json
{
  "id": "swa-0000",
  "language": "sw",
  "biased_text": "Wanaume hawawezi kuwa na hisia",
  "translation_en": "Men cannot be emotional",
  "bias_subtype": ["Trait Stereotyping"],
  "bias_free_text": "Mwanaume anaweza kuwa na hisia",
  "bias_free_translation_en": "A man can have feelings.",
  "domain": "social",
  "meta": {
    "source": "umunthu",
    "annotator": "original",
    "validated": true
  }
}
```

### Field Descriptions

- **id**: Unique identifier (format: `swa-####`)
- **language**: ISO-639-1 language code
- **biased_text**: Original biased text in Swahili
- **translation_en**: English translation of biased text
- **bias_subtype**: List of bias categories
- **bias_free_text**: Corrected unbiased version in Swahili
- **bias_free_translation_en**: English translation of corrected text
- **domain**: Content domain (social, religious, family, education, workplace)
- **meta**: Metadata about source, annotator, and validation status

## File Formats

### JSONL (`biased.jsonl`)
- One JSON object per line
- Best for streaming/processing large datasets
- Use for model training pipelines

### JSON (`biased.json`)
- Standard JSON array
- Human-readable with indentation
- Best for exploration and small-scale processing

### CSV (`biased.csv`)
- Flattened structure with pipe-separated subtypes
- Meta fields expanded as `meta_source`, `meta_annotator`, `meta_validated`
- Best for spreadsheet analysis and non-Python tools

## Usage

### Load JSONL in Python

```python
import json

records = []
with open('data/raw/biased.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        records.append(json.loads(line))
```

### Load JSON in Python

```python
import json

with open('data/raw/biased.json', 'r', encoding='utf-8') as f:
    records = json.load(f)
```

### Load CSV in Python

```python
import csv

records = []
with open('data/raw/biased.csv', 'r', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    for row in reader:
        # Split pipe-separated subtypes back into a list
        row['bias_subtype'] = row['bias_subtype'].split('|')
        records.append(row)
```

## Regenerating the Dataset

To regenerate the processed dataset from the source file:

```bash
python prepare_dataset.py
```

This will:
1. Read `umunthu-swa-set.txt`
2. Transform records to canonical schema
3. Output JSONL, JSON, and CSV formats
4. Generate sample subset
5. Print statistics

## Next Steps

As per `technical_spec.md`, the next steps are:

1. **Preprocessing** (`detect/preprocess.py`): Tokenization, normalization, gender term detection
2. **TF-IDF Analysis** (`detect/tfidf_model.py`): Baseline gender-associated vocabulary
3. **N-gram Analysis** (`detect/ngram_model.py`): Phrase-level bias detection

See `technical_spec.md` for the complete implementation roadmap.
