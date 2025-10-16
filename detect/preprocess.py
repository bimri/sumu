#!/usr/bin/env python3
"""
Preprocessing Module - Stage 1
Handles text normalization, tokenization, and gender signal detection
"""

import json
import re
import unicodedata
from pathlib import Path
from typing import List, Dict, Any, Set, Callable


# Tokenizer registry
def sw_tokenize(text: str) -> List[str]:
    """Simple Swahili tokenizer - splits on whitespace and basic punctuation."""
    # Remove punctuation but keep apostrophes for contractions
    text = re.sub(r'[^\w\s\']', ' ', text)
    # Split on whitespace
    tokens = text.split()
    return [t for t in tokens if t]


# Tokenizer registry mapping
TOKENIZER_REGISTRY: Dict[str, Callable[[str], List[str]]] = {
    "sw": sw_tokenize,
    # Add more languages as needed
}


class Preprocessor:
    """Text preprocessor with language-specific tokenization and gender detection."""
    
    def __init__(self, language: str = "sw", lexicon_dir: str = "data/lexicons"):
        self.language = language
        self.lexicon_dir = Path(lexicon_dir)
        self.gender_terms = self._load_gender_lexicon()
        self.tokenizer = TOKENIZER_REGISTRY.get(language, sw_tokenize)
    
    def _load_gender_lexicon(self) -> Dict[str, Set[str]]:
        """Load gender terms lexicon for the specified language."""
        lexicon_path = self.lexicon_dir / f"{self.language}_gender_terms.json"
        
        if not lexicon_path.exists():
            print(f"Warning: Lexicon not found at {lexicon_path}. Using empty lexicon.")
            return {"masculine": set(), "feminine": set(), "neutral": set()}
        
        with open(lexicon_path, 'r', encoding='utf-8') as f:
            lexicon = json.load(f)
        
        # Convert lists to sets for faster lookup
        return {
            "masculine": set(lexicon.get("masculine", [])),
            "feminine": set(lexicon.get("feminine", [])),
            "neutral": set(lexicon.get("neutral", []))
        }
    
    def normalize_text(self, text: str) -> str:
        """
        Normalize Unicode text.
        - NFC normalization
        - Case folding
        """
        # Unicode normalization (NFC form)
        text = unicodedata.normalize('NFC', text)
        # Case folding for case-insensitive matching
        text = text.lower()
        return text
    
    def tokenize(self, text: str) -> List[str]:
        """Tokenize text using language-specific tokenizer."""
        return self.tokenizer(text)
    
    def detect_gender_signals(self, tokens: List[str]) -> Dict[str, Any]:
        """
        Detect gender signals in tokenized text.
        Returns counts and detected terms per gender category.
        """
        signals = {
            "masculine": [],
            "feminine": [],
            "neutral": [],
            "masculine_count": 0,
            "feminine_count": 0,
            "neutral_count": 0
        }
        
        for token in tokens:
            token_lower = token.lower()
            if token_lower in self.gender_terms["masculine"]:
                signals["masculine"].append(token)
                signals["masculine_count"] += 1
            elif token_lower in self.gender_terms["feminine"]:
                signals["feminine"].append(token)
                signals["feminine_count"] += 1
            elif token_lower in self.gender_terms["neutral"]:
                signals["neutral"].append(token)
                signals["neutral_count"] += 1
        
        # Determine primary gender signal
        if signals["masculine_count"] > signals["feminine_count"]:
            signals["primary_signal"] = "masculine"
        elif signals["feminine_count"] > signals["masculine_count"]:
            signals["primary_signal"] = "feminine"
        else:
            signals["primary_signal"] = "neutral"
        
        return signals
    
    def process_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Process a single record from the dataset."""
        biased_text = record.get("biased_text", "")
        
        # Normalize
        normalized_text = self.normalize_text(biased_text)
        
        # Tokenize
        tokens = self.tokenize(normalized_text)
        
        # Detect gender signals
        gender_signals = self.detect_gender_signals(tokens)
        
        # Create processed record
        processed = {
            "id": record.get("id"),
            "language": record.get("language"),
            "original_text": biased_text,
            "normalized_text": normalized_text,
            "tokens": tokens,
            "token_count": len(tokens),
            "gender_signals": gender_signals,
            "bias_subtype": record.get("bias_subtype", []),
            "domain": record.get("domain", "unknown")
        }
        
        return processed
    
    def process_dataset(self, input_path: str, output_path: str) -> Dict[str, Any]:
        """
        Process entire dataset and save to output.
        
        Args:
            input_path: Path to input JSONL file
            output_path: Path to output processed JSONL file
        
        Returns:
            Statistics about the processing
        """
        input_path = Path(input_path)
        output_path = Path(output_path)
        
        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        processed_records = []
        stats = {
            "total_records": 0,
            "total_tokens": 0,
            "masculine_signal_count": 0,
            "feminine_signal_count": 0,
            "neutral_signal_count": 0
        }
        
        print(f"Processing {input_path}...")
        
        # Read and process records
        with open(input_path, 'r', encoding='utf-8') as f:
            for line in f:
                record = json.loads(line)
                processed = self.process_record(record)
                processed_records.append(processed)
                
                # Update statistics
                stats["total_records"] += 1
                stats["total_tokens"] += processed["token_count"]
                
                signals = processed["gender_signals"]
                stats["masculine_signal_count"] += signals["masculine_count"]
                stats["feminine_signal_count"] += signals["feminine_count"]
                stats["neutral_signal_count"] += signals["neutral_count"]
        
        # Write processed records
        print(f"Writing processed data to {output_path}...")
        with open(output_path, 'w', encoding='utf-8') as f:
            for record in processed_records:
                f.write(json.dumps(record, ensure_ascii=False) + '\n')
        
        print(f"\nProcessing complete!")
        print(f"Total records: {stats['total_records']}")
        print(f"Total tokens: {stats['total_tokens']}")
        print(f"Average tokens per record: {stats['total_tokens'] / stats['total_records']:.2f}")
        print(f"\nGender signals detected:")
        print(f"  Masculine: {stats['masculine_signal_count']}")
        print(f"  Feminine: {stats['feminine_signal_count']}")
        print(f"  Neutral: {stats['neutral_signal_count']}")
        
        return stats


def main():
    """CLI entry point for preprocessing."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Preprocess bias detection dataset")
    parser.add_argument("--input", default="data/raw/biased.jsonl",
                       help="Input JSONL file")
    parser.add_argument("--output", default="data/processed/preprocessed.jsonl",
                       help="Output JSONL file")
    parser.add_argument("--language", default="sw",
                       help="Language code (default: sw)")
    parser.add_argument("--lexicon-dir", default="data/lexicons",
                       help="Directory containing gender lexicons")
    
    args = parser.parse_args()
    
    # Initialize preprocessor
    preprocessor = Preprocessor(language=args.language, lexicon_dir=args.lexicon_dir)
    
    # Process dataset
    stats = preprocessor.process_dataset(args.input, args.output)
    
    # Save statistics
    stats_path = Path(args.output).parent / "preprocess_stats.json"
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2)
    print(f"\nStatistics saved to {stats_path}")


if __name__ == "__main__":
    main()
