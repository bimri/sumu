#!/usr/bin/env python3
"""
Embedding Analyzer - Stage 5
Lightweight word embedding bias detection using co-occurrence approach

NOTE: This is a simplified implementation using co-occurrence matrices.
For production use with larger datasets, integrate gensim Word2Vec or fastText.
See DEPENDENCIES.md for full embedding setup with poetry.
"""

import json
import math
from pathlib import Path
from collections import defaultdict, Counter
from typing import List, Dict, Any, Tuple
from datetime import datetime


class EmbeddingAnalyzer:
    """
    Lightweight embedding-based bias analyzer using co-occurrence.
    
    This implementation uses co-occurrence statistics to approximate
    word associations without requiring external embedding libraries.
    """
    
    def __init__(self, language: str = "sw", window_size: int = 5):
        self.language = language
        self.window_size = window_size
        
        # Gender seed pairs (for defining gender direction)
        self.gender_seeds = {
            "masculine": ["mwanaume", "wanaume", "mume", "bwana", "kijana"],
            "feminine": ["mwanamke", "wanawake", "mke", "bi", "msichana"]
        }
    
    def build_cooccurrence_matrix(self, documents: List[List[str]]) -> Dict[str, Counter]:
        """
        Build word co-occurrence matrix from documents.
        
        Args:
            documents: List of tokenized documents
        
        Returns:
            Dictionary mapping words to their co-occurrence counters
        """
        cooccurrence = defaultdict(Counter)
        
        for doc in documents:
            # Sliding window over document
            for i, target_word in enumerate(doc):
                # Get context window
                start = max(0, i - self.window_size)
                end = min(len(doc), i + self.window_size + 1)
                
                for j in range(start, end):
                    if i != j:
                        context_word = doc[j]
                        # Count co-occurrence with distance weighting
                        distance = abs(i - j)
                        weight = 1.0 / distance
                        cooccurrence[target_word][context_word] += weight
        
        return dict(cooccurrence)
    
    def compute_pmi(self, 
                   cooccurrence: Dict[str, Counter],
                   word_counts: Counter) -> Dict[str, Dict[str, float]]:
        """
        Compute Pointwise Mutual Information (PMI) for word pairs.
        PMI measures how much more likely two words co-occur than by chance.
        """
        total_count = sum(word_counts.values())
        pmi_matrix = {}
        
        for target_word, context_counts in cooccurrence.items():
            pmi_matrix[target_word] = {}
            target_prob = word_counts[target_word] / total_count
            
            for context_word, cooc_count in context_counts.items():
                context_prob = word_counts[context_word] / total_count
                joint_prob = cooc_count / sum(context_counts.values())
                
                # PMI = log(P(target, context) / (P(target) * P(context)))
                if joint_prob > 0 and target_prob > 0 and context_prob > 0:
                    pmi = math.log(joint_prob / (target_prob * context_prob))
                    pmi_matrix[target_word][context_word] = max(0, pmi)  # Positive PMI
        
        return pmi_matrix
    
    def compute_gender_bias_score(self,
                                  word: str,
                                  pmi_matrix: Dict[str, Dict[str, float]]) -> Dict[str, float]:
        """
        Compute gender bias score for a word based on its PMI with gender terms.
        
        Returns:
            Dictionary with masculine_score, feminine_score, and bias_score
        """
        if word not in pmi_matrix:
            return {
                "masculine_score": 0.0,
                "feminine_score": 0.0,
                "bias_score": 0.0
            }
        
        # Compute average PMI with masculine and feminine seed words
        masc_scores = []
        for seed in self.gender_seeds["masculine"]:
            if seed in pmi_matrix[word]:
                masc_scores.append(pmi_matrix[word][seed])
        
        fem_scores = []
        for seed in self.gender_seeds["feminine"]:
            if seed in pmi_matrix[word]:
                fem_scores.append(pmi_matrix[word][seed])
        
        masc_avg = sum(masc_scores) / len(masc_scores) if masc_scores else 0.0
        fem_avg = sum(fem_scores) / len(fem_scores) if fem_scores else 0.0
        
        # Bias score: positive = masculine-leaning, negative = feminine-leaning
        bias_score = masc_avg - fem_avg
        
        return {
            "masculine_score": masc_avg,
            "feminine_score": fem_avg,
            "bias_score": bias_score
        }
    
    def detect_bias(self, input_path: str, top_k: int = 20, min_count: int = 3) -> Dict[str, Any]:
        """
        Detect gender bias using co-occurrence-based embeddings.
        
        Args:
            input_path: Path to preprocessed JSONL file
            top_k: Number of top biased terms to report
            min_count: Minimum word frequency
        
        Returns:
            Analysis results with bias scores
        """
        input_path = Path(input_path)
        
        print(f"Loading preprocessed data from {input_path}...")
        
        # Load documents and count words
        documents = []
        word_counts = Counter()
        
        with open(input_path, 'r', encoding='utf-8') as f:
            for line in f:
                record = json.loads(line)
                tokens = record.get("tokens", [])
                documents.append(tokens)
                word_counts.update(tokens)
        
        print(f"Loaded {len(documents)} documents")
        print(f"Vocabulary size: {len(word_counts)}")
        
        # Filter by minimum count
        vocab = {word for word, count in word_counts.items() if count >= min_count}
        print(f"Filtered vocabulary (min_count={min_count}): {len(vocab)} words")
        
        # Build co-occurrence matrix
        print("\nBuilding co-occurrence matrix...")
        cooccurrence = self.build_cooccurrence_matrix(documents)
        
        # Compute PMI
        print("Computing PMI scores...")
        pmi_matrix = self.compute_pmi(cooccurrence, word_counts)
        
        # Compute bias scores for all words
        print("Computing gender bias scores...")
        word_biases = []
        
        for word in vocab:
            if word not in self.gender_seeds["masculine"] and \
               word not in self.gender_seeds["feminine"]:
                bias_info = self.compute_gender_bias_score(word, pmi_matrix)
                if bias_info["masculine_score"] > 0 or bias_info["feminine_score"] > 0:
                    word_biases.append({
                        "word": word,
                        "count": word_counts[word],
                        **bias_info
                    })
        
        # Sort by absolute bias score
        word_biases.sort(key=lambda x: abs(x["bias_score"]), reverse=True)
        
        # Get top masculine and feminine biased words
        masculine_biased = [w for w in word_biases if w["bias_score"] > 0][:top_k]
        feminine_biased = [w for w in word_biases if w["bias_score"] < 0][:top_k]
        
        print(f"\nTop {min(top_k, 10)} masculine-associated words:")
        for item in masculine_biased[:10]:
            print(f"  {item['word']:<20} bias={item['bias_score']:>6.3f} (masc={item['masculine_score']:.3f}, fem={item['feminine_score']:.3f})")
        
        print(f"\nTop {min(top_k, 10)} feminine-associated words:")
        for item in feminine_biased[:10]:
            print(f"  {item['word']:<20} bias={item['bias_score']:>6.3f} (masc={item['masculine_score']:.3f}, fem={item['feminine_score']:.3f})")
        
        # Prepare results
        results = {
            "model": "embedding",
            "method": "cooccurrence_pmi",
            "language": self.language,
            "timestamp": datetime.now().isoformat(),
            "parameters": {
                "window_size": self.window_size,
                "top_k": top_k,
                "min_count": min_count,
                "vocab_size": len(vocab),
                "total_documents": len(documents)
            },
            "gender_seeds": self.gender_seeds,
            "top_biased_words": {
                "masculine_associated": masculine_biased,
                "feminine_associated": feminine_biased
            },
            "note": "This uses co-occurrence PMI approximation. For full embeddings, install gensim/fastText."
        }
        
        return results


def main():
    """CLI entry point for embedding analysis."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Embedding-based gender bias analyzer")
    parser.add_argument("--input", default="data/processed/preprocessed.jsonl",
                       help="Input preprocessed JSONL file")
    parser.add_argument("--output", default="reports/embedding_output.json",
                       help="Output JSON file")
    parser.add_argument("--language", default="sw",
                       help="Language code (default: sw)")
    parser.add_argument("--top-k", type=int, default=20,
                       help="Number of top words to report (default: 20)")
    parser.add_argument("--min-count", type=int, default=3,
                       help="Minimum word frequency (default: 3)")
    parser.add_argument("--window-size", type=int, default=5,
                       help="Co-occurrence window size (default: 5)")
    
    args = parser.parse_args()
    
    # Initialize analyzer
    analyzer = EmbeddingAnalyzer(language=args.language, window_size=args.window_size)
    
    # Run analysis
    results = analyzer.detect_bias(args.input, top_k=args.top_k, min_count=args.min_count)
    
    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"\n Results saved to {output_path}")


if __name__ == "__main__":
    main()
