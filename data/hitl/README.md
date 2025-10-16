# Human-in-the-Loop (HITL) Annotation Workflow

This directory contains the annotation workflow data for SUMU's human-in-the-loop quality assurance and model improvement pipeline.

## Directory Structure

```
data/hitl/
├── README.md           # This file
├── queues/             # Active annotation queues (pending review)
├── completed/          # Completed annotations (ready for ingestion)
└── archive/            # Historical annotation batches
```

## Workflow

### 1. Export Annotation Queue

Generate a queue of samples for human review:

```bash
# Export uncertain samples (active learning)
python cli.py annotate --mode export \
    --pred reports/transformer_output.json \
    --data data/processed/preprocessed.jsonl \
    --output data/hitl/queues/uncertain_batch_001.jsonl \
    --k 200 \
    --strategy uncertain

# Export high-confidence samples (precision validation)
python cli.py annotate --mode export \
    --output data/hitl/queues/high_confidence_batch_001.jsonl \
    --strategy high \
    --k 100

# Export random samples (inter-annotator agreement)
python cli.py annotate --mode export \
    --output data/hitl/queues/random_batch_001.jsonl \
    --strategy random \
    --k 150
```

**Output location:** `data/hitl/queues/`

### 2. Human Annotation

**Annotators:**
1. Open the queue file from `data/hitl/queues/`
2. Review each record's `text` field
3. Fill the `annotation` object:
   - `is_biased`: `true` or `false`
   - `confidence`: `1` (very unsure) to `5` (very confident)
   - `bias_type_corrected`: (optional) correct label if model was wrong
   - `notes`: (optional) any comments

**Example annotation:**
```json
{
  "annotation": {
    "is_biased": true,
    "confidence": 4,
    "bias_type_corrected": "Role Stereotyping",
    "notes": "Clear prescriptive language: 'should be'"
  }
}
```

4. Save the file and move to `data/hitl/completed/`

### 3. Ingest Annotations

Process completed annotations and generate quality metrics:

```bash
python cli.py annotate --mode ingest \
    --annotations data/hitl/completed/uncertain_batch_001.jsonl \
    --output reports/annotation_summary_001.json
```

**Metrics computed:**
- Model-annotator agreement rate
- Annotation confidence quality
- Disagreement patterns

### 4. Archive

After ingestion, move completed files to `data/hitl/archive/` for record-keeping:

```bash
Move-Item data/hitl/completed/uncertain_batch_001.jsonl data/hitl/archive/
```

## Naming Conventions

### Queue Files
- Format: `{strategy}_batch_{number}.jsonl`
- Examples:
  - `uncertain_batch_001.jsonl`
  - `high_confidence_batch_002.jsonl`
  - `random_batch_001.jsonl`

### Archive Files
- Format: `{strategy}_batch_{number}_{date}.jsonl`
- Examples:
  - `uncertain_batch_001_20251016.jsonl`
  - `high_confidence_batch_002_20251020.jsonl`

## Sampling Strategies

### Uncertain Sampling (`--strategy uncertain`)
- **Purpose:** Active learning, model improvement
- **Selection:** Samples closest to 0.5 probability (most ambiguous)
- **Use case:** Maximize information gain per annotation
- **Batch size:** 100-300 samples

### High Confidence Sampling (`--strategy high`)
- **Purpose:** Precision validation, catch false positives
- **Selection:** Samples with highest bias probabilities
- **Use case:** Verify model's confident predictions
- **Batch size:** 50-150 samples

### Random Sampling (`--strategy random`)
- **Purpose:** Inter-annotator agreement, unbiased evaluation
- **Selection:** Unbiased random selection
- **Use case:** Baseline quality metrics
- **Batch size:** 100-200 samples

## Best Practices

### For Annotators
1. **Consistency:** Use clear criteria for bias classification
2. **Context:** Consider cultural and linguistic nuances
3. **Confidence:** Mark low confidence when uncertain (enables follow-up review)
4. **Notes:** Document reasoning for complex cases

### For Project Managers
1. **Batch Size:** Start with smaller batches (50-100) to calibrate annotators
2. **Multi-Annotator:** Use random sampling for agreement studies (2-3 annotators)
3. **Feedback Loop:** Share ingestion reports with annotators
4. **Quality Control:** Review disagreements (agreement < 80%)

### For Researchers
1. **Track Metrics:** Monitor agreement rates over time
2. **Analyze Patterns:** Study bias subtypes with low agreement
3. **Model Improvement:** Use disagreements to identify model weaknesses
4. **Documentation:** Keep detailed notes on annotation guidelines

## Quality Targets

| Metric | Target |
|--------|--------|
| **Model-Annotator Agreement** | ≥ 80% |
| **Inter-Annotator Agreement** | ≥ 85% (Cohen's Kappa ≥ 0.70) |
| **Mean Confidence** | ≥ 4.0 / 5.0 |
| **Completion Rate** | ≥ 95% (< 5% skipped) |

## Example Workflow

```bash
# Week 1: Export uncertain batch
python cli.py annotate --mode export \
    --output data/hitl/queues/uncertain_batch_001.jsonl \
    --k 200 --strategy uncertain

# Week 1-2: Human annotation (team reviews 200 samples)

# Week 2: Ingest completed batch
python cli.py annotate --mode ingest \
    --annotations data/hitl/completed/uncertain_batch_001.jsonl \
    --output reports/annotation_summary_001.json

# Week 2: Archive
Move-Item data/hitl/completed/uncertain_batch_001.jsonl \
    data/hitl/archive/uncertain_batch_001_20251016.jsonl

# Week 3: Review metrics, adjust guidelines, repeat
```

## Integration with Model Training

**Future Enhancement (Phase 10):**

Once sufficient annotated data is collected:

1. **Combine annotations** from multiple batches
2. **Split into train/val** (80/20)
3. **Retrain models** with corrected labels
4. **Evaluate improvement** using held-out test set
5. **Deploy updated model** and continue annotation loop

---


**Last Updated:** October 16, 2025
