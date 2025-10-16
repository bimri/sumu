#!/usr/bin/env python3
"""
N-gram Detector - Stage 3
Phrase-level bias detection using N-gram frequency analysis
"""

import json
import math
from pathlib import Path
from collections import defaultdict, Counter
from typing import List, Dict, Any, Tuple
from datetime import datetime


class NGramDetector:
    """N-gram-based gender bias detector."""
    
    def __init__(self, language: str = "sw", n_range: Tuple[int, int] = (1, 3)):
        self.language = language
        self.n_range = n_range  # (min_n, max_n)
    
    def generate_ngrams(self, tokens: List[str], n: int) -> List[str]:
        """Generate n-grams from a list of tokens."""
        if len(tokens) < n:
            return []
        
        ngrams = []
        for i in range(len(tokens) - n + 1):
            ngram = ' '.join(tokens[i:i+n])
            ngrams.append(ngram)
        
        return ngrams
    
    def compute_log_odds(self, 
                        masc_count: int, 
                        fem_count: int, 
                        total_masc: int, 
                        total_fem: int,
                        smoothing: float = 1.0) -> float:
        """
        Compute log-odds ratio for gender association.
        Positive = masculine-leaning, Negative = feminine-leaning
        """
        # Add smoothing to avoid division by zero
        masc_freq = (masc_count + smoothing) / (total_masc + smoothing)
        fem_freq = (fem_count + smoothing) / (total_fem + smoothing)
        
        # Log-odds ratio
        log_odds = math.log(masc_freq / fem_freq)
        return log_odds
    
    def detect_bias(self, input_path: str, top_k: int = 20, min_count: int = 3) -> Dict[str, Any]:
        """
        Detect gender-associated phrases using N-grams.
        
        Args:
            input_path: Path to preprocessed JSONL file
            top_k: Number of top phrases to return per category
            min_count: Minimum occurrence count to include a phrase
        
        Returns:
            Detection results with ranked phrases
        """
        input_path = Path(input_path)
        
        print(f"Loading preprocessed data from {input_path}...")
        
        # Initialize counters
        masculine_ngrams = defaultdict(lambda: defaultdict(int))  # n -> {ngram: count}
        feminine_ngrams = defaultdict(lambda: defaultdict(int))
        masculine_total = defaultdict(int)  # n -> total count
        feminine_total = defaultdict(int)
        
        # Load and process records
        with open(input_path, 'r', encoding='utf-8') as f:
            for line in f:
                record = json.loads(line)
                tokens = record.get("tokens", [])
                gender_signal = record.get("gender_signals", {}).get("primary_signal", "neutral")
                
                # Generate n-grams for different n values
                for n in range(self.n_range[0], self.n_range[1] + 1):
                    ngrams = self.generate_ngrams(tokens, n)
                    
                    if gender_signal == "masculine":
                        for ngram in ngrams:
                            masculine_ngrams[n][ngram] += 1
                            masculine_total[n] += 1
                    elif gender_signal == "feminine":
                        for ngram in ngrams:
                            feminine_ngrams[n][ngram] += 1
                            feminine_total[n] += 1
        
        print(f"Generated N-grams for n={self.n_range[0]} to {self.n_range[1]}")
        for n in range(self.n_range[0], self.n_range[1] + 1):
            print(f"  {n}-grams: Masculine={masculine_total[n]}, Feminine={feminine_total[n]}")
        
        # Compute log-odds for each n-gram
        print(f"\nComputing log-odds ratios (min_count={min_count})...")
        
        results_by_n = {}
        
        for n in range(self.n_range[0], self.n_range[1] + 1):
            # Get all unique n-grams
            all_ngrams = set(masculine_ngrams[n].keys()) | set(feminine_ngrams[n].keys())
            
            ngram_scores = []
            for ngram in all_ngrams:
                masc_count = masculine_ngrams[n][ngram]
                fem_count = feminine_ngrams[n][ngram]
                total_count = masc_count + fem_count
                
                # Filter by minimum count
                if total_count < min_count:
                    continue
                
                # Compute log-odds
                log_odds = self.compute_log_odds(
                    masc_count, fem_count,
                    masculine_total[n], feminine_total[n]
                )
                
                ngram_scores.append({
                    "ngram": ngram,
                    "log_odds": log_odds,
                    "masculine_count": masc_count,
                    "feminine_count": fem_count,
                    "total_count": total_count
                })
            
            # Sort by absolute log-odds
            ngram_scores.sort(key=lambda x: abs(x["log_odds"]), reverse=True)
            
            # Get top masculine and feminine phrases
            masculine_phrases = [x for x in ngram_scores if x["log_odds"] > 0][:top_k]
            feminine_phrases = [x for x in ngram_scores if x["log_odds"] < 0][:top_k]
            
            results_by_n[n] = {
                "masculine_associated": masculine_phrases,
                "feminine_associated": feminine_phrases,
                "total_unique_ngrams": len(all_ngrams)
            }
            
            print(f"\n{n}-gram analysis:")
            print(f"  Top masculine-associated:")
            for item in masculine_phrases[:5]:
                print(f"    '{item['ngram']:<30}' log-odds={item['log_odds']:>6.3f} (m={item['masculine_count']}, f={item['feminine_count']})")
            
            print(f"  Top feminine-associated:")
            for item in feminine_phrases[:5]:
                print(f"    '{item['ngram']:<30}' log-odds={item['log_odds']:>6.3f} (m={item['masculine_count']}, f={item['feminine_count']})")
        
        # Prepare final results
        results = {
            "model": "ngram",
            "language": self.language,
            "timestamp": datetime.now().isoformat(),
            "parameters": {
                "n_range": list(self.n_range),
                "top_k": top_k,
                "min_count": min_count
            },
            "ngram_results": results_by_n
        }
        
        return results


def main():
    """CLI entry point for N-gram detection."""
    import argparse
    
    parser = argparse.ArgumentParser(description="N-gram gender bias detector")
    parser.add_argument("--input", default="data/processed/preprocessed.jsonl",
                       help="Input preprocessed JSONL file")
    parser.add_argument("--output", default="reports/ngram_output.json",
                       help="Output JSON file")
    parser.add_argument("--language", default="sw",
                       help="Language code (default: sw)")
    parser.add_argument("--top-k", type=int, default=20,
                       help="Number of top phrases to report (default: 20)")
    parser.add_argument("--min-count", type=int, default=3,
                       help="Minimum occurrence count (default: 3)")
    parser.add_argument("--max-n", type=int, default=3,
                       help="Maximum n-gram size (default: 3)")
    
    args = parser.parse_args()
    
    # Initialize detector
    detector = NGramDetector(language=args.language, n_range=(1, args.max_n))
    
    # Run detection
    results = detector.detect_bias(args.input, top_k=args.top_k, min_count=args.min_count)
    
    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"\n Results saved to {output_path}")


if __name__ == "__main__":
    main()
