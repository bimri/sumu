# SUMU Model Storage

This directory stores trained model checkpoints and metadata for SUMU's neural detection methods.

## Directory Structure

```
models/
├── README.md              # This file
├── checkpoints/           # Trained model weights
│   ├── rnn.pt            # RNN/LSTM model checkpoint
│   ├── transformer.pt    # Transformer model checkpoint
│   └── *.pt              # Other model checkpoints
└── manifests/            # Model metadata and configuration
    ├── rnn_manifest.json
    ├── transformer_manifest.json
    └── *.json
```

---

## Checkpoints Directory

**Purpose:** Store trained neural network model weights.

**Supported Models:**
- **RNN/LSTM:** BiLSTM with attention (`rnn.pt`)
- **Transformer:** Fine-tuned mBERT or XLM-R (`transformer.pt`)

**File Format:** PyTorch `.pt` files containing:
- Model state dict (weights and biases)
- Optimizer state (for resuming training)
- Training metadata (epoch, loss, accuracy)
- Vocabulary mapping (token → index)

**Example Checkpoint Structure:**
```python
checkpoint = {
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "epoch": 10,
    "loss": 0.123,
    "vocab": {"mwanamke": 0, "mwanaume": 1, ...},
    "config": {
        "hidden_size": 128,
        "num_layers": 2,
        "embedding_dim": 100
    }
}
```

### Creating Checkpoints

**RNN Training:**
```bash
python cli.py detect --method rnn --train --epochs 10
# Saves to: models/checkpoints/rnn.pt
```

**Transformer Training:**
```bash
python cli.py detect --method transformer --train --epochs 3 --model-name xlm-roberta-base
# Saves to: models/checkpoints/transformer.pt
```

### Loading Checkpoints

**Python API:**
```python
import torch

# Load checkpoint
checkpoint = torch.load("models/checkpoints/rnn.pt")

# Restore model
model.load_state_dict(checkpoint["model_state_dict"])

# Resume training (optional)
optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
start_epoch = checkpoint["epoch"]
```

---

## Manifests Directory

**Purpose:** Store model metadata, configuration, and evaluation results.

**Manifest Contents:**
- Model hyperparameters
- Training dataset information
- Evaluation metrics (precision, recall, F1)
- Fairness metrics (demographic parity, equalized odds)
- Timestamp and version info

**Example Manifest (`rnn_manifest.json`):**
```json
{
  "model_name": "rnn",
  "model_type": "BiLSTM",
  "version": "0.1.0",
  "created": "2025-10-16T12:00:00Z",
  "training": {
    "dataset": "data/processed/preprocessed.jsonl",
    "num_samples": 1002,
    "num_epochs": 10,
    "batch_size": 16,
    "learning_rate": 0.001,
    "final_loss": 0.123
  },
  "architecture": {
    "embedding_dim": 100,
    "hidden_size": 128,
    "num_layers": 2,
    "dropout": 0.3,
    "vocab_size": 891
  },
  "evaluation": {
    "precision": 0.85,
    "recall": 0.72,
    "f1": 0.78,
    "brier_score": 0.08,
    "ece": 0.04,
    "demographic_parity_gap": 0.03
  },
  "checkpoint_path": "models/checkpoints/rnn.pt"
}
```

### Creating Manifests

Manifests are automatically generated during training and evaluation:

```bash
# Train model (creates checkpoint)
python cli.py detect --method rnn --train --epochs 10

# Evaluate model (creates/updates manifest)
python cli.py evaluate --pred reports/rnn_output.json --data data/processed/preprocessed.jsonl
```

---

## Model Versioning

### Naming Convention

**Checkpoints:**
- `{model}_{version}.pt` - e.g., `rnn_v0.1.0.pt`, `transformer_v0.2.0.pt`
- Use versioning when experimenting with different hyperparameters

**Manifests:**
- `{model}_manifest_{version}.json` - e.g., `rnn_manifest_v0.1.0.json`

### Version Control

Add to `.gitignore`:
```
# Ignore large model files
models/checkpoints/*.pt

# Keep manifests (metadata only)
!models/manifests/*.json
```

**Rationale:** Model checkpoints are large (>100 MB) and shouldn't be version controlled. Use model registries (e.g., HuggingFace Hub, MLflow) for sharing trained models.

---

## Best Practices

### Storage

1. **Local Development:** Keep checkpoints in `models/checkpoints/`
2. **Production:** Upload to cloud storage (S3, GCS, Azure Blob)
3. **Sharing:** Use HuggingFace Hub or model registries

### Checkpoint Management

1. **Save Frequently:** After each epoch during training
2. **Keep Best Only:** Retain best checkpoint based on validation loss
3. **Track Metrics:** Always save corresponding manifest
4. **Document Changes:** Update manifest when retraining

### Security

1. **No PII:** Ensure models don't memorize sensitive data
2. **Audit Training Data:** Verify bias and fairness before deployment
3. **Version Tracking:** Maintain audit trail of model versions

---

## Model Registry Integration

### HuggingFace Hub

Upload trained models to HuggingFace:

```python
from huggingface_hub import HfApi

api = HfApi()
api.upload_file(
    path_or_fileobj="models/checkpoints/transformer.pt",
    path_in_repo="sumu-transformer-sw-v0.1.0.pt",
    repo_id="your-org/sumu-models",
    repo_type="model"
)
```

### MLflow

Track experiments with MLflow:

```python
import mlflow

mlflow.start_run()
mlflow.log_params({"hidden_size": 128, "epochs": 10})
mlflow.log_metrics({"f1": 0.78, "precision": 0.85})
mlflow.pytorch.log_model(model, "models/rnn")
mlflow.end_run()
```

---

## Disk Space Management

### Typical Model Sizes

| Model | Checkpoint Size | Vocabulary | Notes |
|-------|----------------|------------|-------|
| RNN (BiLSTM) | 5-20 MB | 1K-10K tokens | Depends on hidden size |
| Transformer (mBERT) | 500-700 MB | 110K subwords | Pre-trained base |
| Transformer (XLM-R) | 500-1000 MB | 250K subwords | Better for low-resource |

### Cleanup

Remove old checkpoints:
```bash
# Windows
Remove-Item models\checkpoints\*.pt -Exclude rnn.pt,transformer.pt

# Linux/Mac
find models/checkpoints -name "*.pt" -not -name "rnn.pt" -not -name "transformer.pt" -delete
```

---

## Troubleshooting

### Checkpoint Not Found

**Problem:** `FileNotFoundError: models/checkpoints/rnn.pt`

**Solution:** Train the model first:
```bash
python cli.py detect --method rnn --train --epochs 10
```

### Out of Disk Space

**Problem:** Large checkpoints filling disk

**Solution:**
1. Delete old checkpoints: `Remove-Item models\checkpoints\rnn_v*.pt`
2. Use smaller models: Reduce `hidden_size` or `embedding_dim`
3. Upload to cloud storage

### Version Mismatch

**Problem:** `RuntimeError: Checkpoint was saved with older PyTorch version`

**Solution:**
1. Retrain model with current PyTorch version
2. Or load with `torch.load(..., weights_only=False)`

---

## Future Enhancements

### Planned Features

- [ ] Automatic checkpoint cleanup (keep only best N)
- [ ] Model compression (quantization, pruning)
- [ ] Distributed training support
- [ ] Automatic manifest generation
- [ ] Model comparison dashboard
- [ ] A/B testing infrastructure

---

## Resources

- [PyTorch Save/Load Tutorial](https://pytorch.org/tutorials/beginner/saving_loading_models.html)
- [HuggingFace Model Hub](https://huggingface.co/models)
- [MLflow Tracking](https://mlflow.org/docs/latest/tracking.html)

---

**Last Updated:** October 2025  
**Default Checkpoint Format:** PyTorch `.pt`  
**Recommended Storage:** Local (dev), Cloud (prod)
