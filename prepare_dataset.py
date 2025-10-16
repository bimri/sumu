#!/usr/bin/env python3
"""
Dataset Preparation Script for SUMU Project
Transforms umunthu-swa-set.txt into the canonical schema defined in technical_spec.md
"""

import json
import csv
import os
from pathlib import Path
from collections import Counter
from typing import List, Dict, Any


def load_source_data(source_path: str) -> List[Dict[str, Any]]:
    """Load the original JSON dataset."""
    print(f"Loading source data from {source_path}...")
    with open(source_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    print(f"Loaded {len(data)} records")
    return data


def transform_record(record: Dict[str, Any], index: int) -> Dict[str, Any]:
    """Transform a single record to the canonical schema."""
    # Parse the subtype field (may contain comma-separated values)
    subtype_raw = record.get("Subtype", "")
    bias_subtypes = [s.strip() for s in subtype_raw.split(",") if s.strip()]
    
    return {
        "id": f"swa-{index:04d}",
        "language": "sw",
        "biased_text": record.get("Biased Text - Swahili", "").strip(),
        "translation_en": record.get("English Translation", "").strip(),
        "bias_subtype": bias_subtypes,
        "bias_free_text": record.get("Correction (Bias-Free Version)", "").strip(),
        "bias_free_translation_en": record.get("Correction (In English)", "").strip(),
        "domain": "social",  # Default domain, can be updated later
        "meta": {
            "source": "umunthu",
            "annotator": "original",
            "validated": True
        }
    }


def save_jsonl(records: List[Dict[str, Any]], output_path: str) -> None:
    """Save records as JSONL (one JSON object per line)."""
    print(f"Saving JSONL to {output_path}...")
    with open(output_path, 'w', encoding='utf-8') as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')


def save_json(records: List[Dict[str, Any]], output_path: str) -> None:
    """Save records as a JSON array."""
    print(f"Saving JSON to {output_path}...")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(records, f, ensure_ascii=False, indent=2)


def save_csv(records: List[Dict[str, Any]], output_path: str) -> None:
    """Save records as CSV with flattened structure."""
    print(f"Saving CSV to {output_path}...")
    
    if not records:
        return
    
    # Define CSV columns
    fieldnames = [
        'id', 'language', 'biased_text', 'translation_en', 
        'bias_subtype', 'bias_free_text', 'bias_free_translation_en',
        'domain', 'meta_source', 'meta_annotator', 'meta_validated'
    ]
    
    with open(output_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        
        for record in records:
            # Flatten the record for CSV
            csv_row = {
                'id': record['id'],
                'language': record['language'],
                'biased_text': record['biased_text'],
                'translation_en': record['translation_en'],
                'bias_subtype': '|'.join(record['bias_subtype']),  # Join list with pipe
                'bias_free_text': record['bias_free_text'],
                'bias_free_translation_en': record['bias_free_translation_en'],
                'domain': record['domain'],
                'meta_source': record['meta']['source'],
                'meta_annotator': record['meta']['annotator'],
                'meta_validated': record['meta']['validated']
            }
            writer.writerow(csv_row)


def print_statistics(records: List[Dict[str, Any]]) -> None:
    """Print dataset statistics."""
    print("\n" + "="*60)
    print("DATASET STATISTICS")
    print("="*60)
    print(f"Total records: {len(records)}")
    
    # Count bias subtypes
    subtype_counter = Counter()
    for record in records:
        for subtype in record['bias_subtype']:
            subtype_counter[subtype] += 1
    
    print(f"\nBias Subtype Distribution:")
    for subtype, count in subtype_counter.most_common():
        print(f"  {subtype:<35} : {count:>4}")
    
    print("="*60 + "\n")


def main():
    """Main execution function."""
    # Define paths
    source_file = "umunthu-swa-set.txt"
    output_dir = Path("data")
    raw_dir = output_dir / "raw"
    examples_dir = output_dir / "examples"
    
    # Create directories if they don't exist
    raw_dir.mkdir(parents=True, exist_ok=True)
    examples_dir.mkdir(parents=True, exist_ok=True)
    
    # Load source data
    source_data = load_source_data(source_file)
    
    # Transform all records
    print("Transforming records...")
    transformed_records = [
        transform_record(record, idx) 
        for idx, record in enumerate(source_data)
    ]
    
    # Save in multiple formats
    save_jsonl(transformed_records, raw_dir / "biased.jsonl")
    save_json(transformed_records, raw_dir / "biased.json")
    save_csv(transformed_records, raw_dir / "biased.csv")
    
    # Save sample subset (first 10 records)
    sample_records = transformed_records[:10]
    save_jsonl(sample_records, examples_dir / "sample.jsonl")
    print(f"Saved {len(sample_records)} sample records to {examples_dir / 'sample.jsonl'}")
    
    # Print statistics
    print_statistics(transformed_records)
    
    print(" Dataset preparation complete!")


if __name__ == "__main__":
    main()
