# SUMU Project Structure

**Last Updated:** October 16, 2025  
**Version:** 0.1.0

## Complete Directory Tree

```
sumu/
├── README.md                      # Main project documentation
├── technical_spec.md              # Complete technical specification
├── STRUCTURE.md                   # This file - project structure guide
├── cli.py                         # Unified command-line interface
├── prepare_dataset.py             # Dataset preparation utilities
├── run_tests.py                   # Test suite runner
├── pyproject.toml                 # Python project configuration
├── umunthu-swa-set.txt           # Raw Swahili dataset source
│
├── docs/                          # Documentation
│   ├── README.md                  # Documentation index
│   ├── DEPENDENCIES.md            # Optional dependencies guide
│   ├── TESTING_CHECKLIST.md       # Testing procedures
│   ├── IMPLEMENTATION_SUMMARY.md  # Overall implementation summary
│   ├── PHASE_4_SUMMARY.md         # Syntax & Embedding (Phase 4)
│   ├── PHASE_5_SUMMARY.md         # Advanced Embeddings (Phase 5)
│   ├── PHASE_6_SUMMARY.md         # RNN/LSTM Classifier (Phase 6)
│   ├── PHASE_7_SUMMARY.md         # Transformer Model (Phase 7)
│   └── PHASE_8_9_SUMMARY.md       # Evaluation & HITL (Phases 8-9)
│
├── data/                          # Datasets and resources
│   ├── README.md                  # Data directory documentation
│   ├── raw/                       # Raw dataset files
│   │   └── biased.jsonl           # Original annotated dataset
│   ├── processed/                 # Preprocessed data
│   │   ├── preprocessed.jsonl     # Tokenized & normalized dataset
│   │   └── preprocess_stats.json  # Preprocessing statistics
│   ├── lexicons/                  # Gender term lexicons
│   │   └── sw_gender_terms.json   # Swahili gender vocabulary
│   ├── examples/                  # Sample records
│   └── hitl/                      # Human-in-the-Loop workflow
│       ├── README.md              # HITL workflow documentation
│       ├── queues/                # Active annotation queues
│       │   └── uncertain_batch_001.jsonl  # Exported uncertain samples
│       ├── completed/             # Completed annotations
│       └── archive/               # Historical annotation batches
│
├── detect/                        # Detection modules
│   ├── preprocess.py              # Text normalization & tokenization
│   ├── tfidf_model.py             # TF-IDF baseline detector
│   ├── ngram_model.py             # N-gram phrase detector
│   ├── syntax_model.py            # Grammatical frame analyzer
│   ├── embedding_model.py         # PMI co-occurrence analyzer
│   ├── rnn_model.py               # BiLSTM sequence classifier
│   └── transformer_model.py       # Transformer contextual analyzer
│
├── evaluate/                      # Evaluation & HITL
│   ├── __init__.py                # Package initialization
│   ├── evaluator.py               # Fairness & calibration metrics
│   └── annotate.py                # Human annotation workflows
│
├── models/                        # Model artifacts
│   ├── checkpoints/               # Trained model checkpoints
│   └── manifests/                 # Model metadata & configs
│
├── reports/                       # Detection outputs
│   ├── tfidf_output.json          # TF-IDF detection results
│   ├── ngram_output.json          # N-gram detection results
│   ├── syntax_output.json         # Syntax analysis results
│   ├── embedding_output.json      # Embedding analysis results
│   ├── rnn_output.json            # RNN detection results
│   ├── transformer_output.json    # Transformer detection results
│   ├── eval_summary.json          # Evaluation metrics report
│   └── plots/                     # Visualization outputs (future)
│
└── tests/                         # Test suite
    ├── test_preprocess.py         # Preprocessing tests
    ├── test_tfidf.py              # TF-IDF tests
    ├── test_ngram.py              # N-gram tests
    ├── test_syntax.py             # Syntax tests
    ├── test_embedding.py          # Embedding tests
    └── test_rnn.py                # RNN tests
```

## Directory Purposes

### Root Level
- **Entry Points:** `cli.py`, `prepare_dataset.py`, `run_tests.py`
- **Core Docs:** `README.md`, `technical_spec.md`
- **Config:** `pyproject.toml` (Poetry configuration)

### `/docs/` - Documentation
- **Purpose:** Detailed implementation documentation
- **Contents:** Phase summaries, dependencies, testing guides
- **Audience:** Developers, researchers, contributors

### `/data/` - Datasets & Resources
- **`/raw/`** - Original dataset (never modified)
- **`/processed/`** - Preprocessed data ready for detection
- **`/lexicons/`** - Language-specific gender term vocabularies
- **`/examples/`** - Sample records for testing
- **`/hitl/`** - Human-in-the-Loop annotation workflow

### `/data/hitl/` - Annotation Workflow
- **`/queues/`** - Active annotation batches (pending review)
- **`/completed/`** - Annotated batches ready for ingestion
- **`/archive/`** - Historical annotation records

### `/detect/` - Detection Modules
- **Purpose:** Bias detection methods (Phases 1-7)
- **Entry:** Import via CLI (`python cli.py detect --method <name>`)
- **Methods:** TF-IDF, N-gram, Syntax, Embedding, RNN, Transformer

### `/evaluate/` - Evaluation & HITL
- **`evaluator.py`** - Metrics (Phase 8)
  - Classification metrics (P/R/F1)
  - Calibration metrics (Brier, ECE)
  - Fairness metrics (demographic parity, equalized odds)
- **`annotate.py`** - HITL workflows (Phase 9)
  - Export annotation queues
  - Ingest completed annotations
  - Quality metrics

### `/models/` - Model Artifacts
- **`/checkpoints/`** - Trained model weights (PyTorch .pt files)
- **`/manifests/`** - Model metadata, hyperparameters, version info

### `/reports/` - Detection Outputs
- **Purpose:** JSON reports from all detection methods
- **Format:** Structured JSON with metadata, predictions, metrics
- **Usage:** Input for evaluation (`python cli.py evaluate`)

### `/tests/` - Test Suite
- **Purpose:** Unit and integration tests
- **Run:** `python run_tests.py`
- **Coverage:** All detection modules, preprocessing, evaluation

## File Naming Conventions

### Detection Reports
- Format: `{method}_output.json`
- Examples: `transformer_output.json`, `rnn_output.json`

### HITL Annotation Files
- **Queues:** `{strategy}_batch_{number}.jsonl`
  - `uncertain_batch_001.jsonl`
  - `high_confidence_batch_002.jsonl`
- **Archive:** `{strategy}_batch_{number}_{date}.jsonl`
  - `uncertain_batch_001_20251016.jsonl`

### Evaluation Reports
- Format: `eval_summary_{identifier}.json`
- Example: `eval_summary.json`, `eval_summary_rnn.json`

## Data Flow

### Detection Pipeline
```
1. Raw Data (data/raw/biased.jsonl)
   ↓
2. Preprocessing (python cli.py preprocess)
   ↓
3. Processed Data (data/processed/preprocessed.jsonl)
   ↓
4. Detection (python cli.py detect --method <name>)
   ↓
5. Detection Report (reports/{method}_output.json)
   ↓
6. Evaluation (python cli.py evaluate)
   ↓
7. Evaluation Report (reports/eval_summary.json)
```

### HITL Annotation Pipeline
```
1. Detection Report (reports/transformer_output.json)
   ↓
2. Export Queue (python cli.py annotate --mode export)
   ↓
3. Annotation Queue (data/hitl/queues/uncertain_batch_001.jsonl)
   ↓
4. Human Annotation (edit JSONL file)
   ↓
5. Completed Batch (data/hitl/completed/uncertain_batch_001.jsonl)
   ↓
6. Ingest Annotations (python cli.py annotate --mode ingest)
   ↓
7. Annotation Summary (reports/annotation_summary_001.json)
   ↓
8. Archive (data/hitl/archive/uncertain_batch_001_20251016.jsonl)
```

## Key Design Principles

1. **Separation of Concerns**
   - `/detect/` - Detection logic
   - `/evaluate/` - Metrics and HITL
   - `/data/` - All data artifacts
   - `/reports/` - All outputs

2. **Documentation Hierarchy**
   - Root: High-level docs (`README.md`, `technical_spec.md`)
   - `/docs/` - Detailed implementation docs

3. **Data Immutability**
   - `/data/raw/` - Never modified
   - `/data/processed/` - Generated from raw
   - All modifications tracked via preprocessing

4. **Clear Workflows**
   - HITL: `queues/` → `completed/` → `archive/`
   - Reports: Method-specific outputs in `/reports/`

5. **Scalability**
   - Modular detection methods (easy to add new)
   - Configurable thresholds and parameters
   - Support for multiple languages

## Quick Navigation

| Task | Location | Command |
|------|----------|---------|
| **Getting Started** | `README.md` | - |
| **Technical Details** | `technical_spec.md` | - |
| **Run Detection** | `cli.py` | `python cli.py detect --method transformer` |
| **Evaluate Model** | `evaluate/evaluator.py` | `python cli.py evaluate` |
| **Annotate Samples** | `evaluate/annotate.py` | `python cli.py annotate` |
| **View Results** | `reports/` | Open JSON files |
| **Implementation Details** | `docs/PHASE_*.md` | - |
| **Setup Dependencies** | `docs/DEPENDENCIES.md` | - |
| **Run Tests** | `tests/` | `python run_tests.py` |

## Maintenance Notes

### Adding New Detection Methods
1. Create `detect/{method}_model.py`
2. Implement `detect_bias()` function
3. Add method to `cli.py` detect command
4. Add tests to `tests/test_{method}.py`
5. Document in `docs/PHASE_X_SUMMARY.md`

### Adding New Languages
1. Add lexicon to `data/lexicons/{lang}_gender_terms.json`
2. Update preprocessing for language-specific tokenization
3. Test all detection methods with new language
4. Update `README.md` and `technical_spec.md`

### Managing HITL Batches
1. Export: Use `--output data/hitl/queues/`
2. Annotate: Edit files in `/queues/`
3. Complete: Move to `/completed/`
4. Ingest: Process with `annotate --mode ingest`
5. Archive: Move to `/archive/` with date suffix

---

**For detailed workflow documentation, see:**
- Detection: `README.md` and `technical_spec.md`
- Evaluation: `docs/PHASE_8_9_SUMMARY.md`
- HITL: `data/hitl/README.md`
- Dependencies: `docs/DEPENDENCIES.md`
