#!/usr/bin/env python3
"""
SUMU Testing Script
Comprehensive validation of Phases 1-5
"""

import json
import time
from pathlib import Path
from collections import Counter

# Resolve paths relative to this script location
BASE_DIR = Path(__file__).resolve().parent

# Colors for terminal output (Windows compatible)
class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    END = '\033[0m'
    BOLD = '\033[1m'

def print_test(name, passed, details=""):
    status = f"{Colors.GREEN}PASS{Colors.END}" if passed else f"{Colors.RED}FAIL{Colors.END}"
    print(f"[{status}] {name}")
    if details:
        print(f"       {details}")

def print_section(name):
    print(f"\n{Colors.BOLD}{Colors.BLUE}{'='*60}{Colors.END}")
    print(f"{Colors.BOLD}{Colors.BLUE}{name}{Colors.END}")
    print(f"{Colors.BOLD}{Colors.BLUE}{'='*60}{Colors.END}\n")

# Track results
test_results = {"passed": 0, "failed": 0, "issues": []}

def test_phase1():
    """Test Phase 1: Data Preparation"""
    print_section("PHASE 1: DATA PREPARATION")
    
    # Test JSONL file
    jsonl_path = BASE_DIR / "data/raw/biased.jsonl"
    if jsonl_path.exists():
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            passed = len(lines) == 1002
            print_test("JSONL file has 1,002 records", passed, f"Found: {len(lines)}")
            test_results["passed" if passed else "failed"] += 1
    else:
        print_test("JSONL file exists", False)
        test_results["failed"] += 1
        return
    
    # Test JSON file
    json_path = BASE_DIR / "data/raw/biased.json"
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            passed = len(data) == 1002
            print_test("JSON array has 1,002 records", passed, f"Found: {len(data)}")
            test_results["passed" if passed else "failed"] += 1
            
            # Schema validation
            first = data[0]
            has_id = "id" in first and first["id"].startswith("swa-")
            print_test("Records have correct ID format", has_id, f"Example: {first.get('id', 'N/A')}")
            test_results["passed" if has_id else "failed"] += 1
            
            has_lang = first.get("language") == "sw"
            print_test("Language field is 'sw'", has_lang)
            test_results["passed" if has_lang else "failed"] += 1
            
            is_list = isinstance(first.get("bias_subtype"), list)
            print_test("bias_subtype is a list", is_list)
            test_results["passed" if is_list else "failed"] += 1
            
    except Exception as e:
        print_test("JSON file is valid", False, str(e))
        test_results["failed"] += 1
    
    # Test CSV file
    csv_path = BASE_DIR / "data/raw/biased.csv"
    if csv_path.exists():
        import csv
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            passed = len(rows) == 1002
            print_test("CSV file has 1,002 records", passed, f"Found: {len(rows)}")
            test_results["passed" if passed else "failed"] += 1
    else:
        print_test("CSV file exists", False)
        test_results["failed"] += 1

def test_phase2():
    """Test Phase 2: Preprocessing"""
    print_section("PHASE 2: PREPROCESSING")
    
    processed_path = BASE_DIR / "data/processed/preprocessed.jsonl"
    if not processed_path.exists():
        print_test("Preprocessed file exists", False)
        test_results["failed"] += 1
        return
    
    print_test("Preprocessed file exists", True)
    test_results["passed"] += 1
    
    # Load and validate
    records = []
    with open(processed_path, 'r', encoding='utf-8') as f:
        for line in f:
            records.append(json.loads(line))
    
    passed = len(records) == 1002
    print_test("Preprocessed 1,002 records", passed, f"Found: {len(records)}")
    test_results["passed" if passed else "failed"] += 1
    
    # Check token quality
    sample = records[0]
    has_tokens = "tokens" in sample and isinstance(sample["tokens"], list)
    print_test("Records have token lists", has_tokens)
    test_results["passed" if has_tokens else "failed"] += 1
    
    has_signals = "gender_signals" in sample
    print_test("Records have gender signals", has_signals)
    test_results["passed" if has_signals else "failed"] += 1
    
    # Check tokenization quality
    all_lowercase = all(token.islower() for token in sample["tokens"])
    print_test("Tokens are lowercase", all_lowercase, f"Sample: {sample['tokens'][:3]}")
    test_results["passed" if all_lowercase else "failed"] += 1

def test_detectors():
    """Test all detection methods"""
    print_section("PHASE 3-5: DETECTION METHODS")
    
    methods = ["tfidf", "ngram", "syntax", "embedding", "transformer"]
    
    for method in methods:
        report_path = BASE_DIR / f"reports/{method}_output.json"
        if report_path.exists():
            with open(report_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
                has_model = data.get("model") == method or data.get("model") in ["embedding"]
                print_test(f"{method.upper()}: Output file valid", has_model)
                test_results["passed" if has_model else "failed"] += 1
                
                has_lang = data.get("language") == "sw"
                print_test(f"{method.upper()}: Language field correct", has_lang)
                test_results["passed" if has_lang else "failed"] += 1
                
                # Method-specific checks
                if method == "tfidf":
                    has_terms = "top_terms" in data
                    print_test(f"{method.upper()}: Has top_terms", has_terms)
                    test_results["passed" if has_terms else "failed"] += 1
                    
                elif method == "ngram":
                    has_results = "ngram_results" in data
                    print_test(f"{method.upper()}: Has ngram_results", has_results)
                    test_results["passed" if has_results else "failed"] += 1
                    
                elif method == "syntax":
                    has_stats = "frame_statistics" in data
                    print_test(f"{method.upper()}: Has frame_statistics", has_stats)
                    test_results["passed" if has_stats else "failed"] += 1
                    
                    if has_stats:
                        fem_modal = data["frame_statistics"]["feminine"]["by_type"].get("modal", 0)
                        masc_modal = data["frame_statistics"]["masculine"]["by_type"].get("modal", 0)
                        ratio = fem_modal / masc_modal if masc_modal > 0 else 0
                        modal_check = ratio >= 6
                        print_test(f"{method.upper()}: Modal disparity ≥6x", modal_check, f"Ratio: {ratio:.1f}x")
                        test_results["passed" if modal_check else "failed"] += 1
                    
                elif method == "embedding":
                    has_words = "top_biased_words" in data
                    print_test(f"{method.upper()}: Has top_biased_words", has_words)
                    test_results["passed" if has_words else "failed"] += 1
                
                elif method == "transformer":
                    has_stats = "statistics" in data and isinstance(data["statistics"], dict)
                    print_test(f"{method.upper()}: Has statistics", has_stats)
                    test_results["passed" if has_stats else "failed"] += 1
                    has_dist = "bias_type_distribution" in data
                    print_test(f"{method.upper()}: Has bias_type_distribution (fallback)", has_dist)
                    test_results["passed" if has_dist else "failed"] += 1
        else:
            print_test(f"{method.upper()}: Output file exists", False)
            test_results["failed"] += 1

def test_cross_method():
    """Test consistency across methods"""
    print_section("CROSS-METHOD VALIDATION")
    
    # Load all outputs
    outputs = {}
    for method in ["tfidf", "ngram", "syntax", "embedding", "transformer"]:
        path = BASE_DIR / f"reports/{method}_output.json"
        if path.exists():
            with open(path, 'r', encoding='utf-8') as f:
                outputs[method] = json.load(f)
    
    if len(outputs) == 5:
        print_test("All 5 methods produced outputs", True)
        test_results["passed"] += 1
    else:
        print_test("All 5 methods produced outputs", False, f"Found: {len(outputs)}/5")
        test_results["failed"] += 1
    
    # Check for "mwanamke" in feminine categories
    found_in = []
    if "tfidf" in outputs:
        fem_terms = [t["term"] for t in outputs["tfidf"]["top_terms"]["feminine_associated"]]
        if "mwanamke" in fem_terms:
            found_in.append("tfidf")
    
    if "ngram" in outputs:
        for n in ["1", "2", "3"]:
            if n in outputs["ngram"]["ngram_results"]:
                fem_patterns = outputs["ngram"]["ngram_results"][n]["feminine_associated"]
                if any("mwanamke" in p.get("ngram", "") for p in fem_patterns):
                    found_in.append("ngram")
                    break
    
    consistency = len(found_in) >= 2
    print_test("'mwanamke' appears in feminine context", consistency, f"Found in: {', '.join(found_in)}")
    test_results["passed" if consistency else "failed"] += 1

def test_performance():
    """Test performance benchmarks"""
    print_section("PERFORMANCE TESTING")
    
    # Just report stats from existing data
    stats_path = BASE_DIR / "data/processed/preprocess_stats.json"
    if stats_path.exists():
        with open(stats_path, 'r') as f:
            stats = json.load(f)
            print(f"Preprocessing:")
            print(f"  - Total records: {stats['total_records']}")
            print(f"  - Total tokens: {stats['total_tokens']}")
            print(f"  - Gender signals: M={stats['masculine_signal_count']}, F={stats['feminine_signal_count']}")
            test_results["passed"] += 1
    
    # Check report file sizes
    print("\nReport file sizes:")
    for method in ["tfidf", "ngram", "syntax", "embedding", "transformer"]:
        path = BASE_DIR / f"reports/{method}_output.json"
        if path.exists():
            size_kb = path.stat().st_size / 1024
            reasonable = size_kb < 5000  # Less than 5 MB
            print(f"  - {method}_output.json: {size_kb:.1f} KB")
            test_results["passed" if reasonable else "failed"] += 1

def main():
    print(f"\n{Colors.BOLD}SUMU COMPREHENSIVE TESTING{Colors.END}")
    print(f"{Colors.BOLD}Date: 2025-10-16{Colors.END}\n")
    
    # Run all tests
    test_phase1()
    test_phase2()
    test_detectors()
    test_cross_method()
    test_performance()
    
    # Summary
    print_section("TEST SUMMARY")
    total = test_results["passed"] + test_results["failed"]
    pass_rate = (test_results["passed"] / total * 100) if total > 0 else 0
    
    print(f"Total Tests: {total}")
    print(f"{Colors.GREEN}Passed: {test_results['passed']}{Colors.END}")
    print(f"{Colors.RED}Failed: {test_results['failed']}{Colors.END}")
    print(f"Pass Rate: {pass_rate:.1f}%")
    
    if test_results["failed"] == 0:
        print(f"\n{Colors.GREEN}{Colors.BOLD}ALL TESTS PASSED!{Colors.END}")
        print(f"{Colors.GREEN}Ready to proceed to Phase 6 (RNN/LSTM){Colors.END}")
        return 0
    else:
        print(f"\n{Colors.YELLOW}Some tests failed. Review issues before Phase 6.{Colors.END}")
        return 1

if __name__ == "__main__":
    exit(main())
