"""
SUMU Evaluation Package - Phase 8 & 9
Fairness metrics, calibration analysis, and human annotation workflows.
"""

from .evaluator import evaluate_predictions
from .annotate import export_for_review, ingest_annotations

__all__ = ['evaluate_predictions', 'export_for_review', 'ingest_annotations']
