"""
Tests for preprocessing module (detect/preprocess.py).
"""

import json
import sys
from pathlib import Path

import pytest

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from detect.preprocess import (
    normalize_text,
    tokenize,
    detect_gender_signals,
    preprocess_document,
    preprocess_dataset
)


class TestTextNormalization:
    """Test text normalization functions."""
    
    def test_normalize_basic(self):
        """Test basic normalization."""
        text = "MWANAMKE Anapaswa KUWA"
        result = normalize_text(text)
        assert result == "mwanamke anapaswa kuwa"
    
    def test_normalize_unicode(self):
        """Test Unicode normalization."""
        text = "café"  # Contains é
        result = normalize_text(text)
        assert isinstance(result, str)
        assert len(result) > 0
    
    def test_normalize_whitespace(self):
        """Test whitespace normalization."""
        text = "mwanamke  anapaswa   kuwa"
        result = normalize_text(text)
        assert "  " not in result


class TestTokenization:
    """Test tokenization functions."""
    
    def test_tokenize_basic(self):
        """Test basic tokenization."""
        text = "mwanamke anapaswa kuwa nyumbani"
        tokens = tokenize(text)
        assert tokens == ["mwanamke", "anapaswa", "kuwa", "nyumbani"]
    
    def test_tokenize_punctuation(self):
        """Test tokenization with punctuation."""
        text = "mwanamke, anapaswa kuwa nyumbani."
        tokens = tokenize(text)
        # Should handle punctuation appropriately
        assert "mwanamke" in tokens
        assert "nyumbani" in tokens
    
    def test_tokenize_empty(self):
        """Test tokenization of empty string."""
        text = ""
        tokens = tokenize(text)
        assert tokens == []


class TestGenderSignalDetection:
    """Test gender signal detection."""
    
    def test_detect_masculine_signal(self, gender_lexicon):
        """Test detection of masculine signals."""
        tokens = ["mwanaume", "ni", "kichwa"]
        signals = detect_gender_signals(tokens, gender_lexicon)
        
        assert "mwanaume" in signals["masculine"]
        assert len(signals["feminine"]) == 0
        assert signals["primary_signal"] == "masculine"
    
    def test_detect_feminine_signal(self, gender_lexicon):
        """Test detection of feminine signals."""
        tokens = ["mwanamke", "anapaswa", "kuwa"]
        signals = detect_gender_signals(tokens, gender_lexicon)
        
        assert "mwanamke" in signals["feminine"]
        assert len(signals["masculine"]) == 0
        assert signals["primary_signal"] == "feminine"
    
    def test_detect_mixed_signals(self, gender_lexicon):
        """Test detection when both genders present."""
        tokens = ["mwanaume", "na", "mwanamke"]
        signals = detect_gender_signals(tokens, gender_lexicon)
        
        assert "mwanaume" in signals["masculine"]
        assert "mwanamke" in signals["feminine"]
        assert signals["primary_signal"] == "neutral"
    
    def test_detect_no_signals(self, gender_lexicon):
        """Test when no gender signals present."""
        tokens = ["hakuna", "maneno", "hapa"]
        signals = detect_gender_signals(tokens, gender_lexicon)
        
        assert len(signals["masculine"]) == 0
        assert len(signals["feminine"]) == 0
        assert signals["primary_signal"] == "neutral"


class TestDocumentPreprocessing:
    """Test document-level preprocessing."""
    
    def test_preprocess_document_basic(self, gender_lexicon):
        """Test basic document preprocessing."""
        doc = {
            "id": "test-001",
            "language": "sw",
            "biased_text": "Mwanamke ANAPASWA kuwa nyumbani.",
            "bias_subtype": ["Role Stereotyping"],
            "domain": "social"
        }
        
        result = preprocess_document(doc, gender_lexicon)
        
        assert result["id"] == "test-001"
        assert "tokens" in result
        assert len(result["tokens"]) > 0
        assert all(isinstance(token, str) for token in result["tokens"])
        assert "mwanamke" in result["tokens"]
        assert "anapaswa" in result["tokens"]
        assert "gender_signals" in result
        assert result["gender_signals"]["primary_signal"] == "feminine"
    
    def test_preprocess_document_preserves_fields(self, gender_lexicon):
        """Test that preprocessing preserves required fields."""
        doc = {
            "id": "test-002",
            "language": "sw",
            "biased_text": "Test text",
            "bias_subtype": ["Test Type"],
            "domain": "test"
        }
        
        result = preprocess_document(doc, gender_lexicon)
        
        assert result["bias_subtype"] == ["Test Type"]
        assert result["domain"] == "test"


class TestDatasetPreprocessing:
    """Test full dataset preprocessing."""
    
    def test_preprocess_dataset(self, temp_data_file, temp_output_file, gender_lexicon):
        """Test preprocessing full dataset."""
        stats = preprocess_dataset(
            input_path=temp_data_file,
            output_path=temp_output_file,
            lexicon=gender_lexicon,
            language="sw"
        )
        
        # Check statistics
        assert stats["total_records"] == 3
        assert stats["total_tokens"] > 0
        assert "gender_signal_distribution" in stats
        
        # Check output file created
        assert Path(temp_output_file).exists()
        
        # Check output format
        with open(temp_output_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            assert len(lines) == 3
            
            first_doc = json.loads(lines[0])
            assert "tokens" in first_doc
            assert "gender_signals" in first_doc
    
    def test_preprocess_empty_dataset(self, temp_output_file, gender_lexicon):
        """Test preprocessing empty dataset."""
        # Create empty temp file
        import tempfile
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            empty_file = f.name
        
        try:
            stats = preprocess_dataset(
                input_path=empty_file,
                output_path=temp_output_file,
                lexicon=gender_lexicon,
                language="sw"
            )
            
            assert stats["total_records"] == 0
            assert stats["total_tokens"] == 0
        finally:
            if Path(empty_file).exists():
                Path(empty_file).unlink()


class TestEdgeCases:
    """Test edge cases and error handling."""
    
    def test_special_characters(self, gender_lexicon):
        """Test handling of special characters."""
        text = "Mwanamke @#$ anapaswa ☺ kuwa"
        tokens = tokenize(normalize_text(text))
        
        # Should handle gracefully
        assert isinstance(tokens, list)
        assert "mwanamke" in [t.lower() for t in tokens]
    
    def test_very_long_text(self, gender_lexicon):
        """Test handling of very long text."""
        text = " ".join(["mwanamke"] * 1000)
        tokens = tokenize(normalize_text(text))
        
        assert len(tokens) == 1000
        assert all(t == "mwanamke" for t in tokens)
    
    def test_empty_text(self, gender_lexicon):
        """Test handling of empty text."""
        doc = {
            "id": "test-empty",
            "language": "sw",
            "biased_text": "",
            "bias_subtype": [],
            "domain": "test"
        }
        
        result = preprocess_document(doc, gender_lexicon)
        
        assert result["tokens"] == []
        assert result["gender_signals"]["primary_signal"] == "neutral"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
