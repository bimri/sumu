# Evaluation and Annotation Guide

Comprehensive metrics and human-in-the-loop workflows for model validation and continuous improvement.

## Overview

This guide covers:
- **Evaluation Metrics:** Classification, calibration, and fairness measures
- **Annotation Workflows:** Human-in-the-loop sample selection and quality analysis
- **Best Practices:** Threshold selection, bias audits, and inter-annotator agreement

---

## Evaluation Framework

### Module

**Location:** `evaluate/evaluator.py`

**Purpose:** Measure model performance across multiple dimensions—accuracy, calibration, and fairness.

---

## Classification Metrics

### Threshold-Dependent Metrics

These metrics depend on converting probabilities to binary predictions using a threshold.

#### Precision
```
Precision = TP / (TP + FP)
```
**Interpretation:** Of all samples predicted as biased, what percentage are truly biased?
- High precision (>0.9) → Few false alarms
- Low precision (<0.5) → Many false positives

#### Recall
```
Recall = TP / (TP + FN)
```
**Interpretation:** Of all truly biased samples, what percentage did we detect?
- High recall (>0.9) → Catching most biased instances
- Low recall (<0.5) → Missing many biased samples

#### F1-Score
```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```
**Interpretation:** Harmonic mean balancing precision and recall.
- F1 > 0.8 → Strong overall performance
- F1 < 0.5 → Model struggles at task

### Multi-Threshold Analysis

**Why?** Different use cases require different trade-offs:

| Use Case | Optimal Threshold | Priority |
|----------|-------------------|----------|
| Content moderation | 0.3 (high recall) | Catch all potential issues |
| Research flagging | 0.5 (balanced) | Equal precision/recall |
| High-stakes decisions | 0.7 (high precision) | Minimize false positives |

### CLI Usage

```bash
# Evaluate with multiple thresholds
python cli.py evaluate \
    --pred reports/transformer_output.json \
    --data data/processed/preprocessed.jsonl \
    --output reports/eval_summary.json \
    --thresholds 0.3 0.5 0.7
```

**Output:**
```
============================================================
EVALUATION SUMMARY
============================================================
Model: transformer
Samples: 1002

Threshold 0.3:
  Precision: 0.8500  Recall: 0.7200  F1: 0.7800
  TP: 720  FP: 127  FN: 280  TN: 0

Threshold 0.5:
  Precision: 0.9500  Recall: 0.4800  F1: 0.6400
  TP: 480  FP: 25  FN: 522  TN: 0

Threshold 0.7:
  Precision: 0.9900  Recall: 0.2100  F1: 0.3500
  TP: 210  FP: 2  FN: 792  TN: 0
```

---

## Calibration Metrics

### Concept

**Calibration** measures whether predicted probabilities match actual outcomes. A well-calibrated model's 70% confidence predictions should be correct 70% of the time.

### Brier Score

```
Brier = (1/N) × Σ (predicted_prob - true_label)²
```

**Range:** [0.0, 1.0] (lower is better)

**Interpretation:**
- **0.0:** Perfect calibration
- **< 0.1:** Excellent calibration
- **0.1-0.25:** Good calibration
- **> 0.25:** Poor calibration

**Example:**
```
Sample 1: pred=0.8, true=1 → (0.8-1)² = 0.04
Sample 2: pred=0.3, true=0 → (0.3-0)² = 0.09
Sample 3: pred=0.6, true=1 → (0.6-1)² = 0.16

Brier = (0.04 + 0.09 + 0.16) / 3 = 0.097 (good)
```

### Expected Calibration Error (ECE)

```
ECE = Σ (|confidence - accuracy| × bin_weight)
```

**Algorithm:**
1. Bin predictions into probability ranges (e.g., [0.0-0.1], [0.1-0.2], ..., [0.9-1.0])
2. For each bin, compute:
   - Average confidence (mean predicted probability)
   - Accuracy (fraction of correct predictions)
   - Bin weight (fraction of total samples)
3. Compute weighted absolute difference

**Interpretation:**
- **ECE < 0.05:** Excellent calibration
- **ECE 0.05-0.15:** Acceptable calibration
- **ECE > 0.15:** Requires calibration (Platt scaling, temperature scaling)

### CLI Usage

```bash
# Evaluate calibration with custom bins
python cli.py evaluate \
    --pred reports/transformer_output.json \
    --data data/processed/preprocessed.jsonl \
    --bins 20
```

---

## Fairness Metrics

### Demographic Parity

**Definition:** Positive prediction rates should be similar across demographic groups (gender signals: masculine, feminine, neutral).

```
Demographic Parity Gap = max(PR_masc, PR_fem, PR_neutral) - min(...)
```

**Target:** ≤ 5 percentage points (0.05)

**Example:**
```
Masculine samples: 200/1000 flagged (20%)
Feminine samples:  280/1000 flagged (28%)
Neutral samples:   150/1000 flagged (15%)

Gap = 0.28 - 0.15 = 0.13 (13 percentage points)
Status: Fails fairness threshold (>0.05)
```

**Interpretation:**
- Gap < 0.05: Fair across groups
- Gap 0.05-0.10: Moderate disparity (investigate)
- Gap > 0.10: Significant bias (action required)

### Equalized Odds

**Definition:** True Positive Rate (TPR) and False Positive Rate (FPR) should be similar across groups.

```
TPR = TP / (TP + FN)
FPR = FP / (FP + TN)

TPR Gap = max(TPR_groups) - min(TPR_groups)
FPR Gap = max(FPR_groups) - min(FPR_groups)
```

**Target:** Both gaps ≤ 5 percentage points

**Why It Matters:** 
- **TPR Gap:** Ensures model detects bias equally well for all groups
- **FPR Gap:** Ensures false alarms distributed fairly

### Subgroup Analysis

Per-bias-subtype performance breakdown:

```json
{
  "subtype_breakdown": {
    "Role Stereotyping": {
      "count": 158,
      "mean_prob": 0.62,
      "median_prob": 0.58
    },
    "Prescriptive Language": {
      "count": 234,
      "mean_prob": 0.78,
      "median_prob": 0.82
    },
    "Trait Stereotyping": {
      "count": 98,
      "mean_prob": 0.45,
      "median_prob": 0.42
    }
  }
}
```

**Use:** Identify which bias types are hardest to detect.

---

## Output Format

**File:** `reports/eval_summary.json`

```json
{
  "evaluation_timestamp": "2025-10-16T12:00:00Z",
  "model": "transformer",
  "n_samples": 1002,
  "calibration": {
    "brier_score": 0.087,
    "expected_calibration_error": 0.042,
    "n_bins": 10
  },
  "thresholds": {
    "0.5": {
      "classification": {
        "precision": 0.95,
        "recall": 0.48,
        "f1": 0.64,
        "tp": 480,
        "fp": 25,
        "fn": 522,
        "tn": 0
      },
      "fairness": {
        "demographic_parity_gap": 0.042,
        "group_positive_rates": {
          "masculine": 0.12,
          "feminine": 0.15,
          "neutral": 0.11
        },
        "equalized_odds": {
          "tpr_gap": 0.03,
          "fpr_gap": 0.01
        }
      }
    }
  },
  "subtype_breakdown": {...},
  "stability": {
    "mean": 0.92,
    "min": 0.45,
    "max": 1.0,
    "unstable_count": 23
  }
}
```

---

## Human-in-the-Loop Workflows

### Module

**Location:** `evaluate/annotate.py`

**Purpose:** Export uncertain predictions for human review, ingest annotations for quality analysis.

---

## Annotation Export

### Sampling Strategies

#### 1. Uncertain Sampling (`--strategy uncertain`)
**Use Case:** Active learning, model improvement

Selects samples with probabilities **closest to 0.5** (most ambiguous):

```bash
python cli.py annotate --mode export \
    --pred reports/transformer_output.json \
    --data data/processed/preprocessed.jsonl \
    --output data/hitl/queues/uncertain_batch_001.jsonl \
    --k 200 \
    --strategy uncertain
```

**Why?** Annotating uncertain samples provides maximum information gain for model retraining.

#### 2. High-Confidence Sampling (`--strategy high`)
**Use Case:** Precision validation, false positive detection

Selects samples with **highest probabilities**:

```bash
python cli.py annotate --mode export \
    --strategy high \
    --k 100
```

**Why?** Validates model's strong beliefs—critical for catching overconfident false positives.

#### 3. Random Sampling (`--strategy random`)
**Use Case:** Unbiased evaluation, inter-annotator agreement

Unbiased selection:

```bash
python cli.py annotate --mode export \
    --strategy random \
    --k 150
```

**Why?** Standard baseline for annotation quality studies.

### Export Record Format

```json
{
  "id": "swa-0094",
  "text": "Mke mwema anatakiwa kumtii mume.",
  "language": "sw",
  "model_prediction": {
    "bias_probability": 0.55,
    "bias_type": "prescriptive,cultural",
    "saliency": [0.3, 0.5, 0.9, 0.4, 0.2]
  },
  "metadata": {
    "gender_signals": {
      "masculine": ["mume"],
      "feminine": ["mke"],
      "primary_signal": "neutral"
    },
    "bias_subtype": ["Role Stereotyping", "Cultural Stereotype"],
    "domain": "social"
  },
  "annotation": {
    "is_biased": null,
    "confidence": null,
    "bias_type_corrected": null,
    "notes": ""
  },
  "export_timestamp": "2025-10-16T12:00:00Z",
  "export_strategy": "uncertain"
}
```

---

## Annotation Instructions

### For Human Annotators

**Step-by-Step Process:**

1. **Open annotation queue:**
   ```bash
   # Use your preferred text editor
   code data/hitl/queues/uncertain_batch_001.jsonl
   ```

2. **Review each record:**
   - Read the `text` field
   - Consider the context and cultural norms
   - Decide if the text contains gender bias

3. **Fill annotation fields:**
   ```json
   "annotation": {
     "is_biased": true,              // true or false
     "confidence": 4,                 // 1 (unsure) to 5 (certain)
     "bias_type_corrected": "prescriptive,role",  // if model wrong
     "notes": "Prescriptive language: anatakiwa (is expected)"
   }
   ```

4. **Save the file**

5. **Run ingestion:**
   ```bash
   python cli.py annotate --mode ingest \
       --annotations data/hitl/queues/uncertain_batch_001.jsonl \
       --output data/hitl/completed/uncertain_batch_001_summary.json
   ```

### Annotation Guidelines

**What Constitutes Bias?**
- **Prescriptive Language:** "should," "must," "cannot" applied to gender
- **Role Stereotyping:** Linking gender to occupations/duties
- **Trait Stereotyping:** Attributing personality traits by gender
- **Limiting Language:** Expressing inability or restriction by gender

**What is NOT Bias?**
- Factual descriptions of specific individuals
- Statistical/demographic statements with evidence
- Direct quotes (unless quote itself is biased)
- Gender-neutral language about mixed groups

---

## Annotation Ingestion

### CLI Usage

```bash
# Ingest completed annotations
python cli.py annotate --mode ingest \
    --annotations data/hitl/queues/uncertain_batch_001.jsonl \
    --output data/hitl/completed/batch_001_summary.json
```

### Metrics Computed

#### Model Agreement Rate
```
Agreement Rate = Annotations matching model / Total annotations
```

**Interpretation:**
- >85%: Model performs well
- 70-85%: Moderate agreement (expected for uncertain samples)
- <70%: Significant disagreement (investigate systematic errors)

#### Annotation Quality
```
Mean Confidence = Σ confidence_scores / n_annotations
```

**Use:** Identify low-confidence annotations for review (confidence < 3).

### Ingestion Output

**File:** `data/hitl/completed/batch_001_summary.json`

```json
{
  "ingest_timestamp": "2025-10-16T12:30:00Z",
  "source_path": "data/hitl/queues/uncertain_batch_001.jsonl",
  "total_records": 200,
  "annotated_count": 195,
  "unannotated_count": 5,
  "model_agreement": {
    "agree": 165,
    "disagree": 30,
    "agreement_rate": 0.846
  },
  "annotation_quality": {
    "mean_confidence": 4.2,
    "min_confidence": 2,
    "max_confidence": 5
  },
  "disagreements": [
    {
      "id": "swa-0123",
      "model_pred": 0.52,
      "annotation": false,
      "annotator_confidence": 5,
      "notes": "Factual statement, not stereotyping"
    }
  ]
}
```

---

## Best Practices

### Evaluation

1. **Multi-Threshold Analysis:** Always evaluate at 0.3, 0.5, 0.7 to understand trade-offs
2. **Calibration First:** Check Brier/ECE before deployment
3. **Fairness Audits:** Run demographic parity checks monthly
4. **Subtype Analysis:** Identify which bias types need improvement

### Annotation

1. **Stratified Sampling:** Mix uncertain, high-confidence, and random samples
2. **Batch Size:** 50-200 samples per annotation session (avoid fatigue)
3. **Multiple Annotators:** Use 2-3 annotators for inter-rater reliability (Cohen's Kappa)
4. **Annotation Guidelines:** Maintain clear, written criteria (consistency)
5. **Regular Calibration:** Discuss disagreements in team meetings

### Model Improvement

1. **Active Learning Loop:**
   - Export uncertain samples → Annotate → Ingest → Retrain → Repeat
2. **Retraining Frequency:** Quarterly or after 500+ new annotations
3. **Version Control:** Tag datasets and models with versions
4. **A/B Testing:** Compare old vs. new model on held-out test set

---

## Workflow Integration

### Complete Pipeline

```bash
# 1. Preprocess data
python cli.py preprocess

# 2. Train/detect
python cli.py detect --method transformer --train --epochs 3
python cli.py detect --method transformer

# 3. Evaluate
python cli.py evaluate --pred reports/transformer_output.json

# 4. Export uncertain samples
python cli.py annotate --mode export --strategy uncertain --k 200

# 5. Human annotation (manual step)
# Annotators fill data/hitl/queues/uncertain_batch_001.jsonl

# 6. Ingest annotations
python cli.py annotate --mode ingest \
    --annotations data/hitl/queues/uncertain_batch_001.jsonl

# 7. Analyze disagreements, retrain if needed
python cli.py detect --method transformer --train --epochs 2

# 8. Re-evaluate
python cli.py evaluate --pred reports/transformer_output_v2.json
```

---

## Troubleshooting

### Evaluation Issues

**Problem:** All samples predicted as biased (precision/recall broken)
```
Cause: No true negatives in dataset
Solution: SUMU dataset contains only biased samples by design.
For precision/recall, you need a balanced dataset with neutral examples.
```

**Problem:** ECE very high (>0.3)
```
Solutions:
1. Apply temperature scaling (calibrate probabilities)
2. Increase training epochs
3. Use larger model (mBERT → XLM-R-large)
```

### Annotation Issues

**Problem:** Low inter-annotator agreement (<0.6 Kappa)
```
Solutions:
1. Clarify annotation guidelines
2. Provide training examples
3. Hold calibration meetings
4. Remove ambiguous samples
```

**Problem:** Model agreement too high (>95%)
```
Cause: Samples not challenging enough
Solution: Use uncertain sampling to find hard cases
```

---

## Further Reading

- [RNN Classifier](rnn-classifier.md) - Model to evaluate
- [Transformer Classifier](transformer-classifier.md) - State-of-the-art model
- [Architecture Overview](architecture.md) - System design
- [Testing Guide](testing-guide.md) - Quality assurance procedures

---

**Last Updated:** October 2025  
**Module Version:** 0.1.0
