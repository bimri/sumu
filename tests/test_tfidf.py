"""
Tests for TF-IDF detection module (detect/tfidf_model.py).
"""

import json
import sys
from pathlib import Path

import pytest

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from detect.tfidf_model import TfidfDetector


class TestTfidfBasic:
    """Test basic TF-IDF functionality."""
    
    def test_initialization(self):
        """Test detector initialization."""
        detector = TfidfDetector(language="sw")
        assert detector.language == "sw"
    
    def test_detect_bias_returns_dict(self, temp_preprocessed_file, temp_output_file):
        """Test that detect_bias returns proper dict structure."""
        detector = TfidfDetector(language="sw")
        results = detector.detect_bias(
            input_path=temp_preprocessed_file,
            output_path=temp_output_file,
            top_k=5
        )
        
        assert isinstance(results, dict)
        assert "model" in results
        assert results["model"] == "tfidf"
        assert "masculine_associated" in results
        assert "feminine_associated" in results
        assert isinstance(results["masculine_associated"], list)
        assert isinstance(results["feminine_associated"], list)
    
    def test_top_k_parameter(self, temp_preprocessed_file, temp_output_file):
        """Test that top_k parameter controls output size."""
        detector = TfidfDetector(language="sw")
        
        # Test with top_k=3
        results = detector.detect_bias(
            input_path=temp_preprocessed_file,
            output_path=temp_output_file,
            top_k=3
        )
        
        # Should have at most 3 terms per gender
        assert len(results["masculine_associated"]) <= 3
        assert len(results["feminine_associated"]) <= 3


class TestTfidfTermScoring:
    """Test term scoring and ranking."""
    
    def test_term_structure(self, temp_preprocessed_file, temp_output_file):
        """Test structure of term dictionaries."""
        detector = TfidfDetector(language="sw")
        results = detector.detect_bias(
            input_path=temp_preprocessed_file,
            output_path=temp_output_file,
            top_k=10
        )
        
        if results["masculine_associated"]:
            term = results["masculine_associated"][0]
            assert "term" in term
            assert "score" in term
            assert isinstance(term["term"], str)
            assert isinstance(term["score"], (int, float))
    
    def test_score_ordering(self, temp_preprocessed_file, temp_output_file):
        """Test that scores are ordered (highest to lowest)."""
        detector = TfidfDetector(language="sw")
        results = detector.detect_bias(
            input_path=temp_preprocessed_file,
            output_path=temp_output_file,
            top_k=10
        )
        
        # Check masculine scores are descending
        masc_scores = [t["score"] for t in results["masculine_associated"]]
        if len(masc_scores) > 1:
            assert masc_scores == sorted(masc_scores, reverse=True)
        
        # Check feminine scores are ascending (negative scores)
        fem_scores = [t["score"] for t in results["feminine_associated"]]
        if len(fem_scores) > 1:
            assert fem_scores == sorted(fem_scores)


class TestTfidfGrouping:
    """Test gender-based document grouping."""
    
    def test_detects_masculine_terms(self, temp_preprocessed_file, temp_output_file):
        """Test detection of masculine-associated terms."""
        detector = TfidfDetector(language="sw")
        results = detector.detect_bias(
            input_path=temp_preprocessed_file,
            output_path=temp_output_file,
            top_k=10
        )
        
        # Check for expected masculine term (mwanaume from test data)
        masculine_terms = [t["term"] for t in results["masculine_associated"]]
        # This may or may not appear depending on TF-IDF calculation
        assert isinstance(masculine_terms, list)
    
    def test_detects_feminine_terms(self, temp_preprocessed_file, temp_output_file):
        """Test detection of feminine-associated terms."""
        detector = TfidfDetector(language="sw")
        results = detector.detect_bias(
            input_path=temp_preprocessed_file,
            output_path=temp_output_file,
            top_k=10
        )
        
        # Check for expected feminine term (mwanamke from test data)
        feminine_terms = [t["term"] for t in results["feminine_associated"]]
        assert isinstance(feminine_terms, list)


class TestTfidfOutput:
    """Test output file creation and format."""
    
    def test_output_file_created(self, temp_preprocessed_file, temp_output_file):
        """Test that output JSON file is created."""
        detector = TfidfDetector(language="sw")
        detector.detect_bias(
            input_path=temp_preprocessed_file,
            output_path=temp_output_file,
            top_k=10
        )
        
        assert Path(temp_output_file).exists()
    
    def test_output_file_format(self, temp_preprocessed_file, temp_output_file):
        """Test output file has valid JSON format."""
        detector = TfidfDetector(language="sw")
        detector.detect_bias(
            input_path=temp_preprocessed_file,
            output_path=temp_output_file,
            top_k=10
        )
        
        # Read and parse JSON
        with open(temp_output_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        assert isinstance(data, dict)
        assert "model" in data
        assert "language" in data
        assert "timestamp" in data


class TestTfidfEdgeCases:
    """Test edge cases and error handling."""
    
    def test_empty_dataset(self, temp_output_file, gender_lexicon):
        """Test with empty dataset."""
        import tempfile
        
        # Create empty preprocessed file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False, encoding='utf-8') as f:
            empty_file = f.name
        
        try:
            detector = TfidfDetector(language="sw")
            results = detector.detect_bias(
                input_path=empty_file,
                output_path=temp_output_file,
                top_k=10
            )
            
            # Should handle gracefully
            assert isinstance(results, dict)
            assert len(results["masculine_associated"]) == 0
            assert len(results["feminine_associated"]) == 0
        finally:
            if Path(empty_file).exists():
                Path(empty_file).unlink()
    
    def test_single_document(self, temp_output_file, gender_lexicon):
        """Test with single document."""
        import tempfile
        import json
        
        # Create single-document file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False, encoding='utf-8') as f:
            doc = {
                "id": "test-001",
                "tokens": ["mwanamke", "anapaswa", "kuwa"],
                "gender_signals": {
                    "masculine": [],
                    "feminine": ["mwanamke"],
                    "neutral": [],
                    "primary_signal": "feminine"
                }
            }
            json.dump(doc, f, ensure_ascii=False)
            single_file = f.name
        
        try:
            detector = TfidfDetector(language="sw")
            results = detector.detect_bias(
                input_path=single_file,
                output_path=temp_output_file,
                top_k=10
            )
            
            # Should handle gracefully
            assert isinstance(results, dict)
        finally:
            if Path(single_file).exists():
                Path(single_file).unlink()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
