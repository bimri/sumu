#!/usr/bin/env python3
"""
TF-IDF Detector - Stage 2
Baseline detector using TF-IDF to identify gender-associated vocabulary
"""

import json
import math
from pathlib import Path
from collections import defaultdict, Counter
from typing import List, Dict, Any, Tuple
from datetime import datetime


class TFIDFDetector:
    """TF-IDF-based gender bias detector."""
    
    def __init__(self, language: str = "sw"):
        self.language = language
        self.vocabulary = set()
        self.document_frequencies = Counter()
        self.total_documents = 0
    
    def compute_tf(self, tokens: List[str]) -> Dict[str, float]:
        """Compute term frequency for a document."""
        tf = Counter(tokens)
        total_terms = len(tokens)
        
        # Normalize by document length
        return {term: count / total_terms for term, count in tf.items()}
    
    def compute_idf(self, documents: List[List[str]]) -> Dict[str, float]:
        """Compute inverse document frequency across all documents."""
        # Count document occurrences for each term
        for doc_tokens in documents:
            unique_tokens = set(doc_tokens)
            for term in unique_tokens:
                self.document_frequencies[term] += 1
        
        self.total_documents = len(documents)
        
        # Compute IDF
        idf = {}
        for term, doc_count in self.document_frequencies.items():
            idf[term] = math.log(self.total_documents / doc_count)
        
        return idf
    
    def compute_tfidf(self, tokens: List[str], idf: Dict[str, float]) -> Dict[str, float]:
        """Compute TF-IDF scores for a document."""
        tf = self.compute_tf(tokens)
        tfidf = {}
        
        for term, tf_score in tf.items():
            idf_score = idf.get(term, 0)
            tfidf[term] = tf_score * idf_score
        
        return tfidf
    
    def detect_bias(self, input_path: str, top_k: int = 20) -> Dict[str, Any]:
        """
        Detect gender-associated terms using TF-IDF.
        
        Args:
            input_path: Path to preprocessed JSONL file
            top_k: Number of top terms to return
        
        Returns:
            Detection results with ranked terms
        """
        input_path = Path(input_path)
        
        print(f"Loading preprocessed data from {input_path}...")
        
        # Load records and group by gender signal
        masculine_docs = []
        feminine_docs = []
        all_documents = []
        
        with open(input_path, 'r', encoding='utf-8') as f:
            for line in f:
                record = json.loads(line)
                tokens = record.get("tokens", [])
                all_documents.append(tokens)
                
                gender_signal = record.get("gender_signals", {}).get("primary_signal", "neutral")
                
                if gender_signal == "masculine":
                    masculine_docs.append(tokens)
                elif gender_signal == "feminine":
                    feminine_docs.append(tokens)
        
        print(f"Loaded {len(all_documents)} documents")
        print(f"  Masculine context: {len(masculine_docs)}")
        print(f"  Feminine context: {len(feminine_docs)}")
        
        # Compute IDF across all documents
        print("\nComputing TF-IDF vectors...")
        idf = self.compute_idf(all_documents)
        
        # Compute average TF-IDF for each gender group
        masculine_tfidf_sum = defaultdict(float)
        feminine_tfidf_sum = defaultdict(float)
        
        # Masculine group
        for doc_tokens in masculine_docs:
            tfidf = self.compute_tfidf(doc_tokens, idf)
            for term, score in tfidf.items():
                masculine_tfidf_sum[term] += score
        
        # Feminine group
        for doc_tokens in feminine_docs:
            tfidf = self.compute_tfidf(doc_tokens, idf)
            for term, score in tfidf.items():
                feminine_tfidf_sum[term] += score
        
        # Compute mean TF-IDF per group
        masculine_tfidf_mean = {
            term: score / len(masculine_docs) if len(masculine_docs) > 0 else 0
            for term, score in masculine_tfidf_sum.items()
        }
        
        feminine_tfidf_mean = {
            term: score / len(feminine_docs) if len(feminine_docs) > 0 else 0
            for term, score in feminine_tfidf_sum.items()
        }
        
        # Compute bias scores (difference between groups)
        print("\nComputing bias scores...")
        all_terms = set(masculine_tfidf_mean.keys()) | set(feminine_tfidf_mean.keys())
        
        bias_scores = {}
        for term in all_terms:
            masc_score = masculine_tfidf_mean.get(term, 0)
            fem_score = feminine_tfidf_mean.get(term, 0)
            # Positive = masculine-leaning, Negative = feminine-leaning
            bias_scores[term] = masc_score - fem_score
        
        # Sort by absolute bias score
        sorted_terms = sorted(bias_scores.items(), key=lambda x: abs(x[1]), reverse=True)
        
        # Get top masculine and feminine associated terms
        masculine_terms = [(term, score) for term, score in sorted_terms if score > 0][:top_k]
        feminine_terms = [(term, score) for term, score in sorted_terms if score < 0][:top_k]
        
        print(f"\nTop {top_k} masculine-associated terms:")
        for term, score in masculine_terms:
            print(f"  {term:<20} : {score:>8.4f}")
        
        print(f"\nTop {top_k} feminine-associated terms:")
        for term, score in feminine_terms:
            print(f"  {term:<20} : {score:>8.4f}")
        
        # Prepare results
        results = {
            "model": "tfidf",
            "language": self.language,
            "timestamp": datetime.now().isoformat(),
            "parameters": {
                "top_k": top_k,
                "total_documents": len(all_documents),
                "masculine_documents": len(masculine_docs),
                "feminine_documents": len(feminine_docs)
            },
            "top_terms": {
                "masculine_associated": [
                    {"term": term, "score": float(score)} 
                    for term, score in masculine_terms
                ],
                "feminine_associated": [
                    {"term": term, "score": float(abs(score))}  # Use absolute value
                    for term, score in feminine_terms
                ]
            },
            "scores": {term: float(score) for term, score in sorted_terms[:50]}  # Top 50
        }
        
        return results


def main():
    """CLI entry point for TF-IDF detection."""
    import argparse
    
    parser = argparse.ArgumentParser(description="TF-IDF gender bias detector")
    parser.add_argument("--input", default="data/processed/preprocessed.jsonl",
                       help="Input preprocessed JSONL file")
    parser.add_argument("--output", default="reports/tfidf_output.json",
                       help="Output JSON file")
    parser.add_argument("--language", default="sw",
                       help="Language code (default: sw)")
    parser.add_argument("--top-k", type=int, default=20,
                       help="Number of top terms to report (default: 20)")
    
    args = parser.parse_args()
    
    # Initialize detector
    detector = TFIDFDetector(language=args.language)
    
    # Run detection
    results = detector.detect_bias(args.input, top_k=args.top_k)
    
    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"\n Results saved to {output_path}")


if __name__ == "__main__":
    main()
