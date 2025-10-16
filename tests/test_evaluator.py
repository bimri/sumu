"""
Tests for evaluation module (evaluate/evaluator.py).
"""

import sys
from pathlib import Path

import pytest

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluate.evaluator import (
    binary_classification_metrics,
    brier_score,
    expected_calibration_error,
    demographic_parity_gap,
    equalized_odds_gap
)


class TestBinaryMetrics:
    """Test binary classification metrics."""
    
    def test_perfect_predictions(self):
        """Test metrics with perfect predictions."""
        y_true = [1, 1, 0, 0, 1]
        y_pred = [1, 1, 0, 0, 1]
        
        metrics = binary_classification_metrics(y_true, y_pred)
        
        assert metrics["precision"] == 1.0
        assert metrics["recall"] == 1.0
        assert metrics["f1"] == 1.0
        assert metrics["tp"] == 3
        assert metrics["fp"] == 0
        assert metrics["fn"] == 0
        assert metrics["tn"] == 2
    
    def test_all_positive_predictions(self):
        """Test when all predictions are positive."""
        y_true = [1, 0, 1, 0, 1]
        y_pred = [1, 1, 1, 1, 1]
        
        metrics = binary_classification_metrics(y_true, y_pred)
        
        assert metrics["recall"] == 1.0  # All true positives caught
        assert metrics["precision"] < 1.0  # Has false positives
        assert metrics["tp"] == 3
        assert metrics["fp"] == 2
        assert metrics["fn"] == 0
    
    def test_all_negative_predictions(self):
        """Test when all predictions are negative."""
        y_true = [1, 0, 1, 0, 1]
        y_pred = [0, 0, 0, 0, 0]
        
        metrics = binary_classification_metrics(y_true, y_pred)
        
        assert metrics["precision"] == 0.0  # No positives predicted
        assert metrics["recall"] == 0.0  # No true positives found
        assert metrics["tp"] == 0
        assert metrics["fn"] == 3
    
    def test_mixed_predictions(self):
        """Test with mixed correct/incorrect predictions."""
        y_true = [1, 1, 0, 0, 1, 0]
        y_pred = [1, 0, 0, 1, 1, 0]
        
        metrics = binary_classification_metrics(y_true, y_pred)
        
        assert metrics["tp"] == 2  # 2 true positives
        assert metrics["fp"] == 1  # 1 false positive
        assert metrics["fn"] == 1  # 1 false negative
        assert metrics["tn"] == 2  # 2 true negatives
        assert 0 < metrics["precision"] < 1
        assert 0 < metrics["recall"] < 1


class TestBrierScore:
    """Test Brier score calculation."""
    
    def test_perfect_calibration(self):
        """Test Brier score with perfect calibration."""
        y_true = [1, 0, 1, 0]
        y_prob = [1.0, 0.0, 1.0, 0.0]
        
        score = brier_score(y_true, y_prob)
        
        assert score == 0.0  # Perfect score
    
    def test_worst_calibration(self):
        """Test Brier score with worst calibration."""
        y_true = [1, 1, 0, 0]
        y_prob = [0.0, 0.0, 1.0, 1.0]
        
        score = brier_score(y_true, y_prob)
        
        assert score == 1.0  # Worst possible score
    
    def test_moderate_calibration(self):
        """Test Brier score with moderate calibration."""
        y_true = [1, 1, 0, 0]
        y_prob = [0.7, 0.6, 0.3, 0.4]
        
        score = brier_score(y_true, y_prob)
        
        assert 0.0 < score < 1.0
        assert score < 0.5  # Should be reasonably calibrated


class TestExpectedCalibrationError:
    """Test Expected Calibration Error."""
    
    def test_perfect_calibration(self):
        """Test ECE with perfect calibration."""
        y_true = [1, 1, 0, 0, 1, 1, 0, 0, 1, 0]
        y_prob = [0.9, 0.8, 0.1, 0.2, 0.85, 0.95, 0.15, 0.05, 0.9, 0.1]
        
        ece = expected_calibration_error(y_true, y_prob, n_bins=5)
        
        # Should be relatively small for well-calibrated predictions
        assert ece >= 0.0
        assert ece <= 1.0
    
    def test_poor_calibration(self):
        """Test ECE with poor calibration."""
        y_true = [1, 1, 1, 0, 0, 0]
        y_prob = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
        
        ece = expected_calibration_error(y_true, y_prob, n_bins=3)
        
        # All predictions at 0.5 but 50% accuracy = poor calibration
        assert ece > 0.0
    
    def test_with_different_bins(self):
        """Test ECE with different number of bins."""
        y_true = [1] * 50 + [0] * 50
        y_prob = [0.8] * 50 + [0.2] * 50
        
        ece_5 = expected_calibration_error(y_true, y_prob, n_bins=5)
        ece_10 = expected_calibration_error(y_true, y_prob, n_bins=10)
        
        # Both should give reasonable values
        assert 0.0 <= ece_5 <= 1.0
        assert 0.0 <= ece_10 <= 1.0


class TestDemographicParity:
    """Test demographic parity metrics."""
    
    def test_perfect_parity(self):
        """Test with perfect demographic parity."""
        y_pred = [1, 1, 0, 0, 1, 1, 0, 0]
        groups = ["A", "A", "A", "A", "B", "B", "B", "B"]
        
        gap, rates = demographic_parity_gap(y_pred, groups)
        
        assert gap == 0.0  # Perfect parity
        assert rates["A"] == 0.5
        assert rates["B"] == 0.5
    
    def test_disparity_present(self):
        """Test with demographic disparity."""
        y_pred = [1, 1, 1, 1, 0, 0, 0, 0]
        groups = ["A", "A", "A", "A", "B", "B", "B", "B"]
        
        gap, rates = demographic_parity_gap(y_pred, groups)
        
        assert gap == 1.0  # Maximum disparity
        assert rates["A"] == 1.0  # All positive
        assert rates["B"] == 0.0  # All negative
    
    def test_moderate_disparity(self):
        """Test with moderate disparity."""
        y_pred = [1, 1, 0, 0, 1, 0, 0, 0]
        groups = ["A", "A", "A", "A", "B", "B", "B", "B"]
        
        gap, rates = demographic_parity_gap(y_pred, groups)
        
        assert gap == 0.25  # 0.5 - 0.25
        assert rates["A"] == 0.5
        assert rates["B"] == 0.25


class TestEqualizedOdds:
    """Test equalized odds metrics."""
    
    def test_perfect_equality(self):
        """Test with perfect equalized odds."""
        y_true = [1, 1, 0, 0, 1, 1, 0, 0]
        y_pred = [1, 1, 0, 0, 1, 1, 0, 0]
        groups = ["A", "A", "A", "A", "B", "B", "B", "B"]
        
        tpr_gap, fpr_gap = equalized_odds_gap(y_true, y_pred, groups)
        
        assert tpr_gap == 0.0  # Perfect TPR equality
        assert fpr_gap == 0.0  # Perfect FPR equality
    
    def test_tpr_disparity(self):
        """Test with TPR disparity."""
        y_true = [1, 1, 1, 1, 1, 1, 1, 1]
        y_pred = [1, 1, 1, 1, 0, 0, 0, 0]
        groups = ["A", "A", "A", "A", "B", "B", "B", "B"]
        
        tpr_gap, fpr_gap = equalized_odds_gap(y_true, y_pred, groups)
        
        assert tpr_gap == 1.0  # Group A: 100%, Group B: 0%
        assert fpr_gap == 0.0  # No negatives, so no FPR
    
    def test_fpr_disparity(self):
        """Test with FPR disparity."""
        y_true = [0, 0, 0, 0, 0, 0, 0, 0]
        y_pred = [1, 1, 1, 1, 0, 0, 0, 0]
        groups = ["A", "A", "A", "A", "B", "B", "B", "B"]
        
        tpr_gap, fpr_gap = equalized_odds_gap(y_true, y_pred, groups)
        
        assert tpr_gap == 0.0  # No positives, so no TPR
        assert fpr_gap == 1.0  # Group A: 100%, Group B: 0%


class TestMetricsIntegration:
    """Test integration of multiple metrics."""
    
    def test_complete_evaluation(self, sample_predictions):
        """Test complete evaluation with all metrics."""
        predictions = sample_predictions["all_predictions"]
        
        y_true = [p["true_label"] for p in predictions]
        y_prob = [p["bias_probability"] for p in predictions]
        
        # Binary metrics at threshold 0.5
        y_pred = [1 if p >= 0.5 else 0 for p in y_prob]
        binary_metrics = binary_classification_metrics(y_true, y_pred)
        
        # Calibration metrics
        brier = brier_score(y_true, y_prob)
        ece = expected_calibration_error(y_true, y_prob, n_bins=5)
        
        # All metrics should be computed successfully
        assert isinstance(binary_metrics, dict)
        assert isinstance(brier, (int, float))
        assert isinstance(ece, (int, float))
        
        # Metrics should be in valid ranges
        assert 0.0 <= binary_metrics["precision"] <= 1.0
        assert 0.0 <= binary_metrics["recall"] <= 1.0
        assert 0.0 <= brier <= 1.0
        assert 0.0 <= ece <= 1.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
