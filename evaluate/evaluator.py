#!/usr/bin/env python3
"""
SUMU Evaluator - Phase 8: Fairness & Calibration Metrics
Evaluates model predictions against ground truth with fairness analysis.
"""

import json
import math
from collections import defaultdict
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
    
    # Extract all_predictions or top_biased_samples
    if 'all_predictions' in report:
        return report['all_predictions'], report.get('model', 'unknown')
    elif 'samples' in report:
        return report['samples'], report.get('model', 'unknown')
    else:
        raise ValueError(f"Unsupported prediction format in {path}")


def binary_metrics(y_true, y_pred):
    """Compute precision, recall, F1."""
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        'precision': round(precision, 4),
        'recall': round(recall, 4),
        'f1': round(f1, 4),
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'tn': tn
    }


def brier_score(y_true, y_prob):
    """Compute Brier score (MSE for probabilities)."""
    return sum((yt - yp) ** 2 for yt, yp in zip(y_true, y_prob)) / len(y_true)


def expected_calibration_error(y_true, y_prob, n_bins=10):
    """
    Compute Expected Calibration Error (ECE).
    Measures gap between confidence and accuracy across probability bins.
    """
    bins = [[] for _ in range(n_bins)]
    for yt, yp in zip(y_true, y_prob):
        bin_idx = min(int(yp * n_bins), n_bins - 1)
        bins[bin_idx].append((yt, yp))
    
    ece = 0.0
    total = len(y_true)
    for bin_samples in bins:
        if not bin_samples:
            continue
        bin_size = len(bin_samples)
        bin_acc = sum(yt for yt, _ in bin_samples) / bin_size
        bin_conf = sum(yp for _, yp in bin_samples) / bin_size
        ece += (bin_size / total) * abs(bin_acc - bin_conf)
    
    return round(ece, 4)


def demographic_parity_gap(y_pred, groups):
    """
    Compute demographic parity gap: max difference in positive rate across groups.
    groups: list of group labels for each sample.
    """
    group_rates = defaultdict(lambda: {'pos': 0, 'total': 0})
    for yp, g in zip(y_pred, groups):
        group_rates[g]['pos'] += yp
        group_rates[g]['total'] += 1
    
    rates = []
    for g, stats in group_rates.items():
        if stats['total'] > 0:
            rates.append((g, stats['pos'] / stats['total']))
    
    if len(rates) < 2:
        return 0.0, {}
    
    max_rate = max(r for _, r in rates)
    min_rate = min(r for _, r in rates)
    gap = max_rate - min_rate
    
    return round(gap, 4), {g: round(r, 4) for g, r in rates}


def equalized_odds_gap(y_true, y_pred, groups):
    """
    Compute equalized odds gap: max difference in TPR and FPR across groups.
    """
    group_stats = defaultdict(lambda: {'tp': 0, 'fp': 0, 'pos': 0, 'neg': 0})
    for yt, yp, g in zip(y_true, y_pred, groups):
        if yt == 1:
            group_stats[g]['pos'] += 1
            if yp == 1:
                group_stats[g]['tp'] += 1
        else:
            group_stats[g]['neg'] += 1
            if yp == 1:
                group_stats[g]['fp'] += 1
    
    tprs = []
    fprs = []
    for g, stats in group_stats.items():
        tpr = stats['tp'] / stats['pos'] if stats['pos'] > 0 else 0.0
        fpr = stats['fp'] / stats['neg'] if stats['neg'] > 0 else 0.0
        tprs.append(tpr)
        fprs.append(fpr)
    
    if len(tprs) < 2:
        return 0.0, 0.0
    
    tpr_gap = max(tprs) - min(tprs)
    fpr_gap = max(fprs) - min(fprs)
    
    return round(tpr_gap, 4), round(fpr_gap, 4)


def evaluate_predictions(pred_path, data_path, out_path, thresholds=None, n_bins=10):
    """
    Main evaluation pipeline:
    1. Load predictions and dataset
    2. Join on ID
    3. Compute classification metrics at multiple thresholds
    4. Compute calibration metrics (Brier, ECE)
    5. Compute fairness metrics (demographic parity, equalized odds)
    6. Per-bias-subtype breakdown
    7. Save comprehensive report
    """
    if thresholds is None:
        thresholds = [0.3, 0.5, 0.7]
    
    print(f"Loading predictions from {pred_path}...")
    predictions, model_name = load_predictions(pred_path)
    
    print(f"Loading dataset from {data_path}...")
    dataset = load_jsonl(data_path)
    
    # Create ID->sample mapping
    data_map = {sample['id']: sample for sample in dataset}
    
    # Join predictions with dataset
    joined = []
    for pred in predictions:
        sample_id = pred['id']
        if sample_id in data_map:
            data = data_map[sample_id]
            joined.append({
                'id': sample_id,
                'text': data.get('original_text', ''),
                'bias_prob': pred.get('bias_probability', 0.0),
                'primary_signal': data.get('gender_signals', {}).get('primary_signal', 'neutral'),
                'bias_subtypes': data.get('bias_subtype', []),
                'flip_stability': pred.get('flip_stability', None)
            })
    
    print(f"Joined {len(joined)} samples")
    
    # Ground truth: all samples are labeled as biased (positive class)
    y_true = [1] * len(joined)
    y_prob = [s['bias_prob'] for s in joined]
    groups = [s['primary_signal'] for s in joined]
    
    # Compute metrics at each threshold
    threshold_results = {}
    for threshold in thresholds:
        y_pred = [1 if p >= threshold else 0 for p in y_prob]
        
        metrics = binary_metrics(y_true, y_pred)
        dp_gap, dp_rates = demographic_parity_gap(y_pred, groups)
        tpr_gap, fpr_gap = equalized_odds_gap(y_true, y_pred, groups)
        
        threshold_results[threshold] = {
            'classification': metrics,
            'fairness': {
                'demographic_parity_gap': dp_gap,
                'group_positive_rates': dp_rates,
                'equalized_odds': {
                    'tpr_gap': tpr_gap,
                    'fpr_gap': fpr_gap
                }
            }
        }
    
    # Calibration metrics (threshold-independent)
    brier = brier_score(y_true, y_prob)
    ece = expected_calibration_error(y_true, y_prob, n_bins=n_bins)
    
    # Per-bias-subtype breakdown
    subtype_stats = defaultdict(lambda: {'count': 0, 'mean_prob': 0.0})
    for sample in joined:
        for subtype in sample['bias_subtypes']:
            subtype_stats[subtype]['count'] += 1
            subtype_stats[subtype]['mean_prob'] += sample['bias_prob']
    
    for subtype in subtype_stats:
        count = subtype_stats[subtype]['count']
        if count > 0:
            subtype_stats[subtype]['mean_prob'] = round(subtype_stats[subtype]['mean_prob'] / count, 4)
    
    # Stability analysis (if available)
    stability_metrics = None
    if any(s['flip_stability'] is not None for s in joined):
        stabilities = [s['flip_stability'] for s in joined if s['flip_stability'] is not None]
        stability_metrics = {
            'mean': round(sum(stabilities) / len(stabilities), 4),
            'min': round(min(stabilities), 4),
            'max': round(max(stabilities), 4),
            'unstable_count': sum(1 for s in stabilities if s < 1.0)
        }
    
    # Build final report
    report = {
        'evaluation_timestamp': datetime.utcnow().isoformat() + 'Z',
        'model': model_name,
        'pred_path': pred_path,
        'data_path': data_path,
        'n_samples': len(joined),
        'calibration': {
            'brier_score': round(brier, 4),
            'expected_calibration_error': ece,
            'n_bins': n_bins
        },
        'thresholds': threshold_results,
        'subtype_breakdown': dict(subtype_stats),
        'stability': stability_metrics
    }
    
    # Save report
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    
    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)
    print(f"Model: {model_name}")
    print(f"Samples: {len(joined)}")
    print(f"\nCalibration:")
    print(f"  Brier Score: {report['calibration']['brier_score']:.4f}")
    print(f"  ECE:         {report['calibration']['expected_calibration_error']:.4f}")
    
    for threshold, result in threshold_results.items():
        print(f"\nThreshold {threshold}:")
        cls = result['classification']
        print(f"  Precision: {cls['precision']:.4f}  Recall: {cls['recall']:.4f}  F1: {cls['f1']:.4f}")
        print(f"  TP: {cls['tp']}  FP: {cls['fp']}  FN: {cls['fn']}  TN: {cls['tn']}")
        print(f"  Demographic Parity Gap: {result['fairness']['demographic_parity_gap']:.4f}")
        print(f"  Equalized Odds (TPR gap): {result['fairness']['equalized_odds']['tpr_gap']:.4f}")
    
    if stability_metrics:
        print(f"\nStability:")
        print(f"  Mean: {stability_metrics['mean']:.4f}  Unstable: {stability_metrics['unstable_count']}")
    
    print("="*60)
    
    return report


if __name__ == "__main__":
    # Test run
    evaluate_predictions(
        pred_path="reports/transformer_output.json",
        data_path="data/processed/preprocessed.jsonl",
        out_path="reports/eval_summary.json"
    )
