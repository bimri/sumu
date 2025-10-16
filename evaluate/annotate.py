#!/usr/bin/env python3
"""
SUMU Annotator - Phase 9: Human-in-the-Loop Workflow
Export samples for human review and ingest annotated results.
"""

import json
import random
from pathlib import Path
from datetime import datetime


def load_jsonl(path):
    """Load JSONL file."""
    with open(path, 'r', encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def load_predictions(path):
    """Load model predictions (JSON report format)."""
    with open(path, 'r', encoding='utf-8') as f:
        report = json.load(f)
    
    # Extract all_predictions or samples
    if 'all_predictions' in report:
        return report['all_predictions']
    elif 'samples' in report:
        return report['samples']
    else:
        raise ValueError(f"Unsupported prediction format in {path}")


def sample_uncertain(predictions, k):
    """
    Sample k most uncertain predictions (closest to 0.5 probability).
    Useful for active learning and finding ambiguous cases.
    """
    # Score by distance from 0.5
    scored = [(abs(p['bias_probability'] - 0.5), p) for p in predictions]
    scored.sort(key=lambda x: x[0])  # Closest to 0.5 first
    return [p for _, p in scored[:k]]


def sample_high_confidence(predictions, k):
    """
    Sample k highest confidence predictions.
    Useful for validating model's strong beliefs.
    """
    sorted_preds = sorted(predictions, key=lambda p: p['bias_probability'], reverse=True)
    return sorted_preds[:k]


def sample_random(predictions, k):
    """
    Sample k random predictions.
    Useful for unbiased evaluation and inter-annotator agreement studies.
    """
    return random.sample(predictions, min(k, len(predictions)))


def export_for_review(pred_path, data_path, out_path, k=200, strategy='uncertain'):
    """
    Export k samples for human annotation based on sampling strategy.
    
    Args:
        pred_path: Path to model predictions JSON
        data_path: Path to dataset JSONL
        out_path: Output JSONL for annotation queue
        k: Number of samples to export
        strategy: 'uncertain', 'high', or 'random'
    
    Returns:
        Path to exported annotation queue
    """
    print(f"Loading predictions from {pred_path}...")
    predictions = load_predictions(pred_path)
    
    print(f"Loading dataset from {data_path}...")
    dataset = load_jsonl(data_path)
    data_map = {sample['id']: sample for sample in dataset}
    
    # Sample based on strategy
    if strategy == 'uncertain':
        sampled = sample_uncertain(predictions, k)
    elif strategy == 'high':
        sampled = sample_high_confidence(predictions, k)
    elif strategy == 'random':
        sampled = sample_random(predictions, k)
    else:
        raise ValueError(f"Unknown sampling strategy: {strategy}")
    
    print(f"Sampled {len(sampled)} predictions using '{strategy}' strategy")
    
    # Build annotation queue
    queue = []
    for pred in sampled:
        sample_id = pred['id']
        if sample_id in data_map:
            data = data_map[sample_id]
            
            # Annotation record
            record = {
                'id': sample_id,
                'text': data.get('original_text', ''),
                'language': data.get('language', 'sw'),
                'model_prediction': {
                    'bias_probability': pred.get('bias_probability', 0.0),
                    'bias_type': pred.get('bias_type', 'unknown')
                },
                'metadata': {
                    'gender_signals': data.get('gender_signals', {}),
                    'bias_subtype': data.get('bias_subtype', []),
                    'domain': data.get('domain', 'unknown')
                },
                'annotation': {
                    'is_biased': None,  # annotator fills: true/false
                    'confidence': None,  # annotator fills: 1-5
                    'bias_type_corrected': None,  # optional correction
                    'notes': ''  # optional free text
                },
                'export_timestamp': datetime.utcnow().isoformat() + 'Z',
                'export_strategy': strategy
            }
            queue.append(record)
    
    # Save queue
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        for record in queue:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
    
    print(f"\n Exported {len(queue)} samples to {out_path}")
    print(f"\nAnnotation instructions:")
    print("  1. Open the file and review each sample")
    print("  2. Fill in the 'annotation' fields:")
    print("     - is_biased: true or false")
    print("     - confidence: 1 (low) to 5 (high)")
    print("     - bias_type_corrected: (optional) correct label if model was wrong")
    print("     - notes: (optional) any comments")
    print("  3. Save the file and use 'annotate --mode ingest' to import")
    
    return out_path


def ingest_annotations(annotations_path, out_path):
    """
    Ingest human annotations and compute agreement metrics.
    
    Args:
        annotations_path: Path to annotated JSONL file
        out_path: Path to save ingestion summary
    
    Returns:
        Path to ingestion summary
    """
    print(f"Loading annotations from {annotations_path}...")
    annotations = load_jsonl(annotations_path)
    
    # Validate and collect statistics
    valid_count = 0
    agreement_count = 0
    disagreement_count = 0
    confidence_scores = []
    
    for record in annotations:
        annotation = record.get('annotation', {})
        
        # Check if annotated
        if annotation.get('is_biased') is None:
            continue
        
        valid_count += 1
        is_biased = annotation['is_biased']
        confidence = annotation.get('confidence', 3)
        confidence_scores.append(confidence)
        
        # Compare with model prediction
        model_prob = record['model_prediction']['bias_probability']
        model_pred = model_prob >= 0.5
        
        if is_biased == model_pred:
            agreement_count += 1
        else:
            disagreement_count += 1
    
    # Compute metrics
    agreement_rate = agreement_count / valid_count if valid_count > 0 else 0.0
    mean_confidence = sum(confidence_scores) / len(confidence_scores) if confidence_scores else 0.0
    
    summary = {
        'ingest_timestamp': datetime.utcnow().isoformat() + 'Z',
        'source_path': annotations_path,
        'total_records': len(annotations),
        'annotated_count': valid_count,
        'unannotated_count': len(annotations) - valid_count,
        'model_agreement': {
            'agree': agreement_count,
            'disagree': disagreement_count,
            'agreement_rate': round(agreement_rate, 4)
        },
        'annotation_quality': {
            'mean_confidence': round(mean_confidence, 2),
            'min_confidence': min(confidence_scores) if confidence_scores else 0,
            'max_confidence': max(confidence_scores) if confidence_scores else 0
        },
        'annotations': annotations
    }
    
    # Save summary
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    
    print("\n" + "="*60)
    print("ANNOTATION INGESTION SUMMARY")
    print("="*60)
    print(f"Total records: {len(annotations)}")
    print(f"Annotated: {valid_count}")
    print(f"Unannotated: {len(annotations) - valid_count}")
    print(f"\nModel Agreement:")
    print(f"  Agree: {agreement_count}")
    print(f"  Disagree: {disagreement_count}")
    print(f"  Agreement Rate: {agreement_rate:.2%}")
    print(f"\nAnnotation Quality:")
    print(f"  Mean Confidence: {mean_confidence:.2f} / 5.0")
    print("="*60)
    
    return out_path


if __name__ == "__main__":
    # Test export
    export_for_review(
        pred_path="reports/transformer_output.json",
        data_path="data/processed/preprocessed.jsonl",
        out_path="reports/annotation_queue.jsonl",
        k=50,
        strategy='uncertain'
    )
