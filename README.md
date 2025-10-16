# SUMU — Multilingual Gender-Bias Detection Toolkit

**Version:** 0.1.0  
**Language:** Swahili (sw)

## Overview

SUMU is a command-line toolkit and research framework for detecting, quantifying, and analyzing **gender bias** in African-language text corpora. The system employs a progressive complexity approach, starting with surface statistical methods and advancing toward contextual semantic models.

### Features

**Detection Methods:**
- Data preparation and preprocessing
- TF-IDF baseline detector
- N-gram phrase detector
- Syntax/grammatical frame analyzer
- Embedding analysis (PMI-based, lightweight)
- RNN/LSTM sequence classifier (dual-mode: PyTorch + fallback)
- Transformer contextual classifier (dual-mode: HF + fallback)
- Evaluation metrics with fairness analysis
- Human-in-the-loop annotation workflow
- Unified CLI interface

## Quick Start

### 1. Prepare Dataset

Transform the raw Swahili dataset into canonical format:

```bash
python prepare_dataset.py
```

This generates:
- `data/raw/biased.jsonl` — 1,002 annotated records
- `data/raw/biased.json` — Same data as JSON array
- `data/raw/biased.csv` — Flattened CSV format
- `data/examples/sample.jsonl` — 10-record sample

### 2. Preprocess Data

Tokenize and detect gender signals:

```bash
python cli.py preprocess
```

Output: `data/processed/preprocessed.jsonl`

### 3. Run Bias Detection

**TF-IDF Analysis** (word-level bias):

```bash
python cli.py detect --method tfidf
```

**N-gram Analysis** (phrase-level bias):

```bash
python cli.py detect --method ngram
```

**Syntax Analysis** (grammatical patterns):

```bash
python cli.py detect --method syntax
```

**Embedding Analysis** (semantic clustering):

```bash
python cli.py detect --method embedding
```

**RNN/LSTM Sequence Classifier** (contextual + saliency):

```bash
python cli.py detect --method rnn
```

**Transformer (mBERT/XLM-R)** (contextual + flip stability):

```bash
python cli.py detect --method transformer
```

Results saved to `reports/` directory.

## Project Structure

```
sumu/
├── cli.py                      # Main CLI entry point
├── prepare_dataset.py          # Dataset transformation script
├── technical_spec.md           # Full technical specification
├── detect/                     # Detection modules
│   ├── preprocess.py          # Text normalization & tokenization
│   ├── tfidf_model.py         # TF-IDF detector
│   └── ngram_model.py         # N-gram detector
├── data/
│   ├── raw/                   # Processed dataset (JSON/CSV)
│   ├── processed/             # Preprocessed & tokenized
│   ├── examples/              # Sample records
│   ├── lexicons/              # Gender term lexicons
│   │   └── sw_gender_terms.json
│   └── README.md
├── reports/                    # Detection output reports
└── models/                     # Model checkpoints (future)
```

## CLI Usage

### Show Help

```bash
python cli.py --help
python cli.py detect --help
```

### Preprocessing

```bash
python cli.py preprocess \
    --input data/raw/biased.jsonl \
    --output data/processed/preprocessed.jsonl \
    --language sw
```

### Detection

```bash
# TF-IDF baseline
python cli.py detect --method tfidf --top-k 30

# N-gram phrases
python cli.py detect --method ngram --top-k 20 --max-n 3 --min-count 3

# Custom input/output
python cli.py detect \
    --method tfidf \
    --input data/processed/preprocessed.jsonl \
    --output reports/my_analysis.json
```

## Dataset

**Source:** Umunthu Swahili Gender Bias Dataset  
**Records:** 1,002 annotated sentences  
**Language:** Swahili (sw)

### Bias Distribution

| Subtype | Count |
|---------|-------|
| Cultural Stereotype | 296 |
| Trait Stereotyping | 247 |
| Religious Stereotype | 239 |
| Diminutive Language | 175 |
| Role Stereotyping | 158 |
| Exclusionary Language | 104 |
| Unnecessary Gender Specification | 96 |
| Occupational Stereotyping | 76 |

### Schema

Each record contains:

```json
{
  "id": "swa-0000",
  "language": "sw",
  "biased_text": "Original biased text",
  "translation_en": "English translation",
  "bias_subtype": ["Trait Stereotyping"],
  "bias_free_text": "Corrected unbiased text",
  "bias_free_translation_en": "Corrected English",
  "domain": "social",
  "meta": {
    "source": "umunthu",
    "annotator": "original",
    "validated": true
  }
}
```

## Detection Methods

### 1. TF-IDF Detector (`tfidf`)

Identifies gender-associated vocabulary using Term Frequency-Inverse Document Frequency weighting.

**How it works:**
1. Vectorizes sentences with TF-IDF
2. Groups by gender signal (masculine/feminine)
3. Computes mean TF-IDF difference per token
4. Ranks tokens by bias score

**Sample Output:**
```
Masculine-associated: mwanaume, wanaume, familia, mamlaka
Feminine-associated: mwanamke, mke, watoto, nyumba
```

### 2. N-gram Detector (`ngram`)

Detects biased phrases using frequency ratios and log-odds.

**How it works:**
1. Generates 1-grams, 2-grams, 3-grams
2. Calculates log-odds ratios between gender contexts
3. Flags top gender-associated phrases

**Sample Output:**
```
Masculine phrases: "mwanaume ni", "kichwa cha", "waume zao"
Feminine phrases: "mwanamke anapaswa", "mwanamke hawezi"
```

### 3. Syntax Analyzer (`syntax`)

Extracts grammatical frames to identify structural bias patterns.

**How it works:**
1. Extracts Subject-Copula-Complement frames (e.g., "X ni Y")
2. Extracts Subject-Verb-Object patterns
3. Identifies modal constructions (should, cannot, must)
4. Computes frame frequency disparities by gender

**Sample Output:**
```
Feminine modal rate: 23.2% (prescriptive)
Masculine modal rate: 2.8%
Top feminine: "mwanamke anapaswa kuwa" (woman should be) × 50
Top masculine: "mume wake" (her husband) × 18
```

## Example Findings

### Masculine-Associated Terms
- **mwanaume** (man), **wanaume** (men)
- **familia** (family), **mamlaka** (authority)
- **kichwa cha** (head of)

### Feminine-Associated Terms
- **mwanamke** (woman), **wanawake** (women)
- **watoto** (children), **nyumba** (house)
- **anapaswa** (should), **hawezi** (cannot)

### Key Insights
- Masculine terms associate with **authority** and **leadership** roles
- Feminine terms associate with **obligation** and **domestic** contexts
- **Prescriptive bias:** "mwanamke anapaswa" (a woman should) appears 50+ times
- **Modal disparity:** 8x higher use of prescriptive modals with feminine subjects (23% vs 3%)
- **Frame imbalance:** 624 feminine grammatical frames vs 106 masculine (6:1 ratio)

## Design Principles

1. **Progressive Complexity** — Each stage adds analytical depth while remaining auditable
2. **Multilingual Extensibility** — All components support multiple African languages
3. **Explainability First** — Every model produces interpretable outputs
4. **Ethical Data Use** — Only anonymized, consented data

## Performance Targets

| Metric | Target |
|--------|--------|
| F1 Score | ≥ 0.70 |
| False-Positive Gap | ≤ 5 pp |
| Adversarial Drift | ≤ 20% |
| Cross-lingual Consistency | ≥ 80% |

### 4. Embedding Analyzer (`embedding`)

PMI-based co-occurrence analysis detecting gender-associated vocabulary.

**CLI:**
```bash
python cli.py detect --method embedding --window-size 5 --top-k 20
```

### 5. RNN Sequence Classifier (`rnn`)

BiLSTM model with token-level saliency maps (fallback heuristic when PyTorch unavailable).

**CLI:**
```bash
python cli.py detect --method rnn --top-k 15
python cli.py detect --method rnn --train --epochs 10  # Full training mode
```

### 6. Transformer Contextual Analyzer (`transformer`)

mBERT/XLM-R-based contextual bias detection with pronoun-flip stability tests.

**CLI:**
```bash
python cli.py detect --method transformer
python cli.py detect --method transformer --train --model-name bert-base-multilingual-cased
```

## Evaluation & Human-in-the-Loop

### Evaluation Metrics (`evaluate`)

Comprehensive fairness and calibration metrics:
- Classification metrics (Precision, Recall, F1) at multiple thresholds
- Calibration: Brier score, Expected Calibration Error (ECE)
- Fairness: Demographic parity gaps, equalized odds
- Per-bias-subtype breakdowns
- Stability analysis

**CLI:**
```bash
python cli.py evaluate \
    --pred reports/transformer_output.json \
    --data data/processed/preprocessed.jsonl \
    --output reports/eval_summary.json \
    --thresholds 0.3 0.5 0.7
```

**Sample Output:**
```
EVALUATION SUMMARY
============================================================
Model: transformer
Samples: 1002

Calibration:
  Brier Score: 0.0891
  ECE:         0.0823

Threshold 0.5:
  Precision: 1.0000  Recall: 0.0150  F1: 0.0296
  Demographic Parity Gap: 0.0000
  Equalized Odds (TPR gap): 0.0000
```

### Human-in-the-Loop Annotation (`annotate`)

Export samples for human review and ingest annotated results.

**Export Strategies:**
- `uncertain`: Most ambiguous predictions (near 0.5 probability)
- `high`: Highest confidence predictions (validate strong beliefs)
- `random`: Unbiased selection for agreement studies

**Export CLI:**
```bash
python cli.py annotate --mode export \
    --pred reports/transformer_output.json \
    --k 200 \
    --strategy uncertain \
    --output reports/annotation_queue.jsonl
```

**Ingest CLI:**
```bash
python cli.py annotate --mode ingest \
    --annotations reports/annotation_queue.jsonl \
    --output reports/annotation_summary.json
```

**Ingest Output:**
```
ANNOTATION INGESTION SUMMARY
============================================================
Total records: 200
Annotated: 195
Unannotated: 5

Model Agreement:
  Agree: 165
  Disagree: 30
  Agreement Rate: 84.62%

Annotation Quality:
  Mean Confidence: 4.2 / 5.0
```

## Future Development

### Advanced Features
- Multi-model ensemble predictions
- Visualization dashboard (bias heatmaps, calibration curves)
- REST API for integration
- Additional African languages (Yoruba, Hausa, Zulu)

### Production Deployment
- Docker containerization
- CI/CD pipeline
- Model versioning and A/B testing
- Performance optimization at scale

## Technical Specification

For complete implementation details, see [`technical_spec.md`](technical_spec.md).

## Ethics and Governance

- **Data Protection:** All records are anonymized
- **Annotator Privacy:** Only coded identifiers used
- **Explainability:** All models output interpretable evidence
- **Non-Autonomy:** SUMU detects bias but does not automatically correct content
- **Accountability:** Full model metadata and versioning maintained

## Citation

If you use SUMU in your research, please cite:

```bibtex
@software{sumu2025,
  title={SUMU: Multilingual Gender-Bias Detection Toolkit},
  author={SUMU Engineering Team},
  year={2025},
  version={0.1.0},
  url={https://github.com/bimri/sumu}
}
```

## License

Copyright 2025 SUMU Engineering Team

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

## Contact

For questions or collaboration: [`bimri@outlook.com`]

---

**Built with:** Python 3.x (standard library only for baseline implementation)  
**Tested on:** Windows 11, PowerShell 7.5.3
