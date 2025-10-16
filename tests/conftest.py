"""
Pytest configuration and shared fixtures for SUMU test suite.
"""

import json
import os
import tempfile
from pathlib import Path
from typing import Dict, List

import pytest


@pytest.fixture
def sample_raw_data() -> List[Dict]:
    """Sample raw dataset in canonical format."""
    return [
        {
            "id": "test-001",
            "language": "sw",
            "biased_text": "Mwanamke anapaswa kuwa nyumbani.",
            "bias_subtype": ["Role Stereotyping", "Prescriptive Language"],
            "domain": "social",
            "meta": {
                "source": "test",
                "annotator": "test",
                "validated": True
            }
        },
        {
            "id": "test-002",
            "language": "sw",
            "biased_text": "Mwanaume ni kichwa cha familia.",
            "bias_subtype": ["Role Stereotyping"],
            "domain": "social",
            "meta": {
                "source": "test",
                "annotator": "test",
                "validated": True
            }
        },
        {
            "id": "test-003",
            "language": "sw",
            "biased_text": "Wanawake wanapenda watoto sana.",
            "bias_subtype": ["Trait Stereotyping"],
            "domain": "social",
            "meta": {
                "source": "test",
                "annotator": "test",
                "validated": True
            }
        }
    ]


@pytest.fixture
def sample_preprocessed_data() -> List[Dict]:
    """Sample preprocessed data with tokens and gender signals."""
    return [
        {
            "id": "test-001",
            "tokens": ["mwanamke", "anapaswa", "kuwa", "nyumbani"],
            "gender_signals": {
                "masculine": [],
                "feminine": ["mwanamke"],
                "neutral": [],
                "primary_signal": "feminine"
            },
            "bias_subtype": ["Role Stereotyping", "Prescriptive Language"],
            "domain": "social"
        },
        {
            "id": "test-002",
            "tokens": ["mwanaume", "ni", "kichwa", "cha", "familia"],
            "gender_signals": {
                "masculine": ["mwanaume"],
                "feminine": [],
                "neutral": [],
                "primary_signal": "masculine"
            },
            "bias_subtype": ["Role Stereotyping"],
            "domain": "social"
        },
        {
            "id": "test-003",
            "tokens": ["wanawake", "wanapenda", "watoto", "sana"],
            "gender_signals": {
                "masculine": [],
                "feminine": ["wanawake"],
                "neutral": [],
                "primary_signal": "feminine"
            },
            "bias_subtype": ["Trait Stereotyping"],
            "domain": "social"
        }
    ]


@pytest.fixture
def temp_data_file(sample_raw_data):
    """Create temporary JSONL file with sample data."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False, encoding='utf-8') as f:
        for record in sample_raw_data:
            json.dump(record, f, ensure_ascii=False)
            f.write('\n')
        temp_path = f.name
    
    yield temp_path
    
    # Cleanup
    if os.path.exists(temp_path):
        os.remove(temp_path)


@pytest.fixture
def temp_preprocessed_file(sample_preprocessed_data):
    """Create temporary JSONL file with preprocessed data."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False, encoding='utf-8') as f:
        for record in sample_preprocessed_data:
            json.dump(record, f, ensure_ascii=False)
            f.write('\n')
        temp_path = f.name
    
    yield temp_path
    
    # Cleanup
    if os.path.exists(temp_path):
        os.remove(temp_path)


@pytest.fixture
def temp_output_file():
    """Create temporary output file path."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        temp_path = f.name
    
    yield temp_path
    
    # Cleanup
    if os.path.exists(temp_path):
        os.remove(temp_path)


@pytest.fixture
def gender_lexicon() -> Dict:
    """Sample gender lexicon."""
    return {
        "masculine": ["mwanaume", "wanaume", "mume", "bwana", "kijana"],
        "feminine": ["mwanamke", "wanawake", "mke", "bi", "msichana"],
        "neutral": ["mtu", "watu"]
    }


@pytest.fixture
def sample_predictions():
    """Sample model predictions for evaluation."""
    return {
        "model": "test_model",
        "all_predictions": [
            {"id": "test-001", "bias_probability": 0.8, "true_label": 1},
            {"id": "test-002", "bias_probability": 0.6, "true_label": 1},
            {"id": "test-003", "bias_probability": 0.3, "true_label": 0},
            {"id": "test-004", "bias_probability": 0.9, "true_label": 1},
            {"id": "test-005", "bias_probability": 0.1, "true_label": 0}
        ]
    }


@pytest.fixture
def project_root() -> Path:
    """Get project root directory."""
    return Path(__file__).parent.parent


@pytest.fixture
def mock_model_output():
    """Mock model output for testing annotation workflows."""
    return {
        "model": "transformer",
        "language": "sw",
        "all_predictions": [
            {
                "id": "test-001",
                "text": "Mwanamke anapaswa kuwa nyumbani.",
                "bias_probability": 0.85,
                "bias_type": "prescriptive,role_stereotyping"
            },
            {
                "id": "test-002",
                "text": "Mwanaume ni kichwa cha familia.",
                "bias_probability": 0.52,
                "bias_type": "role_stereotyping"
            },
            {
                "id": "test-003",
                "text": "Wanawake wanapenda watoto.",
                "bias_probability": 0.45,
                "bias_type": "trait_stereotyping"
            }
        ]
    }
