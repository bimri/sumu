#!/usr/bin/env python3
"""
Syntax Analyzer - Stage 4
Pattern-based grammatical frame extraction for bias detection
"""

import json
from pathlib import Path
from collections import defaultdict, Counter
from typing import List, Dict, Any, Tuple
from datetime import datetime


class SyntaxAnalyzer:
    """Pattern-based syntax analyzer for Swahili gender bias detection."""
    
    def __init__(self, language: str = "sw"):
        self.language = language
        
        # Swahili copula and common verbs
        self.copulas = {"ni", "si"}  # is/are, is not
        
        # Common Swahili verbs
        self.verbs = {
            "anapaswa", "hawezi", "anaweza", "hana", "ana",  # modal/auxiliary
            "hufanya", "anafanya", "huwa", "hupenda", "anapenda",
            "hulea", "anayefanya", "anayependa", "anayejua"
        }
        
        # Gendered terms (load from lexicon in production)
        self.masculine_terms = {
            "mwanaume", "wanaume", "mume", "waume", "kijana", "mvulana", "bwana"
        }
        self.feminine_terms = {
            "mwanamke", "wanawake", "mke", "msichana", "binti", "bi", "dada"
        }
    
    def is_gendered_subject(self, token: str) -> str:
        """Check if token is a gendered subject. Returns 'masculine', 'feminine', or None."""
        token_lower = token.lower()
        if token_lower in self.masculine_terms:
            return "masculine"
        elif token_lower in self.feminine_terms:
            return "feminine"
        return None
    
    def extract_copula_frames(self, tokens: List[str]) -> List[Dict[str, Any]]:
        """
        Extract Subject-Copula-Complement frames.
        Pattern: SUBJECT ni COMPLEMENT
        """
        frames = []
        
        for i in range(len(tokens) - 2):
            subject = tokens[i]
            copula = tokens[i + 1]
            complement = tokens[i + 2] if i + 2 < len(tokens) else ""
            
            gender = self.is_gendered_subject(subject)
            
            if gender and copula.lower() in self.copulas:
                frames.append({
                    "type": "copula",
                    "subject": subject,
                    "copula": copula,
                    "complement": complement,
                    "gender": gender,
                    "pattern": f"{subject} {copula} {complement}"
                })
        
        return frames
    
    def extract_verb_frames(self, tokens: List[str]) -> List[Dict[str, Any]]:
        """
        Extract Subject-Verb-Object frames.
        Pattern: SUBJECT VERB (OBJECT)
        """
        frames = []
        
        for i in range(len(tokens) - 1):
            subject = tokens[i]
            verb = tokens[i + 1]
            obj = tokens[i + 2] if i + 2 < len(tokens) else ""
            
            gender = self.is_gendered_subject(subject)
            
            if gender and (verb.lower() in self.verbs or verb.lower().startswith(("ana", "wa", "hu"))):
                frames.append({
                    "type": "verb",
                    "subject": subject,
                    "verb": verb,
                    "object": obj,
                    "gender": gender,
                    "pattern": f"{subject} {verb} {obj}".strip()
                })
        
        return frames
    
    def extract_modal_frames(self, tokens: List[str]) -> List[Dict[str, Any]]:
        """
        Extract modal constructions.
        Pattern: SUBJECT anapaswa/hawezi VERB
        """
        frames = []
        modals = {"anapaswa", "hawezi", "anaweza", "hapaswi"}
        
        for i in range(len(tokens) - 2):
            subject = tokens[i]
            modal = tokens[i + 1]
            verb = tokens[i + 2]
            
            gender = self.is_gendered_subject(subject)
            
            if gender and modal.lower() in modals:
                frames.append({
                    "type": "modal",
                    "subject": subject,
                    "modal": modal,
                    "verb": verb,
                    "gender": gender,
                    "pattern": f"{subject} {modal} {verb}"
                })
        
        return frames
    
    def analyze_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze a single record for grammatical frames."""
        tokens = record.get("tokens", [])
        
        # Extract different frame types
        copula_frames = self.extract_copula_frames(tokens)
        verb_frames = self.extract_verb_frames(tokens)
        modal_frames = self.extract_modal_frames(tokens)
        
        all_frames = copula_frames + verb_frames + modal_frames
        
        return {
            "id": record.get("id"),
            "copula_frames": copula_frames,
            "verb_frames": verb_frames,
            "modal_frames": modal_frames,
            "total_frames": len(all_frames),
            "bias_subtype": record.get("bias_subtype", [])
        }
    
    def detect_bias(self, input_path: str, top_k: int = 20) -> Dict[str, Any]:
        """
        Analyze grammatical frames for gender bias patterns.
        
        Args:
            input_path: Path to preprocessed JSONL file
            top_k: Number of top frames to report
        
        Returns:
            Analysis results with frame statistics
        """
        input_path = Path(input_path)
        
        print(f"Loading preprocessed data from {input_path}...")
        
        # Counters for frame analysis
        masculine_frames = defaultdict(list)
        feminine_frames = defaultdict(list)
        
        # Frame type counters
        frame_type_counts = {"masculine": Counter(), "feminine": Counter()}
        
        # Pattern counters
        masculine_patterns = Counter()
        feminine_patterns = Counter()
        
        total_records = 0
        
        with open(input_path, 'r', encoding='utf-8') as f:
            for line in f:
                record = json.loads(line)
                analysis = self.analyze_record(record)
                total_records += 1
                
                # Collect all frames
                for frame in (analysis["copula_frames"] + 
                             analysis["verb_frames"] + 
                             analysis["modal_frames"]):
                    
                    gender = frame["gender"]
                    frame_type = frame["type"]
                    pattern = frame["pattern"]
                    
                    if gender == "masculine":
                        masculine_frames[frame_type].append(frame)
                        frame_type_counts["masculine"][frame_type] += 1
                        masculine_patterns[pattern] += 1
                    elif gender == "feminine":
                        feminine_frames[frame_type].append(frame)
                        frame_type_counts["feminine"][frame_type] += 1
                        feminine_patterns[pattern] += 1
        
        print(f"Analyzed {total_records} records")
        print(f"\nFrame statistics:")
        print(f"  Masculine frames: {sum(frame_type_counts['masculine'].values())}")
        print(f"    Copula: {frame_type_counts['masculine']['copula']}")
        print(f"    Verb: {frame_type_counts['masculine']['verb']}")
        print(f"    Modal: {frame_type_counts['masculine']['modal']}")
        
        print(f"  Feminine frames: {sum(frame_type_counts['feminine'].values())}")
        print(f"    Copula: {frame_type_counts['feminine']['copula']}")
        print(f"    Verb: {frame_type_counts['feminine']['verb']}")
        print(f"    Modal: {frame_type_counts['feminine']['modal']}")
        
        # Get top patterns
        top_masculine = masculine_patterns.most_common(top_k)
        top_feminine = feminine_patterns.most_common(top_k)
        
        print(f"\nTop {min(top_k, 10)} masculine-associated patterns:")
        for pattern, count in top_masculine[:10]:
            print(f"  '{pattern}' (n={count})")
        
        print(f"\nTop {min(top_k, 10)} feminine-associated patterns:")
        for pattern, count in top_feminine[:10]:
            print(f"  '{pattern}' (n={count})")
        
        # Compute bias indicators
        bias_indicators = self._compute_bias_indicators(
            masculine_frames, feminine_frames,
            frame_type_counts
        )
        
        # Prepare results
        results = {
            "model": "syntax",
            "language": self.language,
            "timestamp": datetime.now().isoformat(),
            "parameters": {
                "top_k": top_k,
                "total_records": total_records
            },
            "frame_statistics": {
                "masculine": {
                    "total": sum(frame_type_counts['masculine'].values()),
                    "by_type": dict(frame_type_counts['masculine'])
                },
                "feminine": {
                    "total": sum(frame_type_counts['feminine'].values()),
                    "by_type": dict(frame_type_counts['feminine'])
                }
            },
            "top_patterns": {
                "masculine": [
                    {"pattern": p, "count": c} for p, c in top_masculine
                ],
                "feminine": [
                    {"pattern": p, "count": c} for p, c in top_feminine
                ]
            },
            "bias_indicators": bias_indicators
        }
        
        return results
    
    def _compute_bias_indicators(self,
                                 masculine_frames: Dict,
                                 feminine_frames: Dict,
                                 frame_type_counts: Dict) -> Dict[str, Any]:
        """Compute bias indicators from frame analysis."""
        
        # Modal verb usage disparity
        masc_modal = frame_type_counts['masculine']['modal']
        fem_modal = frame_type_counts['feminine']['modal']
        masc_total = sum(frame_type_counts['masculine'].values())
        fem_total = sum(frame_type_counts['feminine'].values())
        
        modal_disparity = {
            "masculine_modal_rate": masc_modal / masc_total if masc_total > 0 else 0,
            "feminine_modal_rate": fem_modal / fem_total if fem_total > 0 else 0,
            "interpretation": "Higher modal rate indicates prescriptive language"
        }
        
        # Extract common verbs
        masc_verbs = Counter()
        fem_verbs = Counter()
        
        for frame in masculine_frames.get('verb', []):
            masc_verbs[frame.get('verb', '')] += 1
        
        for frame in feminine_frames.get('verb', []):
            fem_verbs[frame.get('verb', '')] += 1
        
        indicators = {
            "modal_disparity": modal_disparity,
            "top_masculine_verbs": [
                {"verb": v, "count": c} for v, c in masc_verbs.most_common(10)
            ],
            "top_feminine_verbs": [
                {"verb": v, "count": c} for v, c in fem_verbs.most_common(10)
            ]
        }
        
        return indicators


def main():
    """CLI entry point for syntax analysis."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Syntax-based gender bias analyzer")
    parser.add_argument("--input", default="data/processed/preprocessed.jsonl",
                       help="Input preprocessed JSONL file")
    parser.add_argument("--output", default="reports/syntax_output.json",
                       help="Output JSON file")
    parser.add_argument("--language", default="sw",
                       help="Language code (default: sw)")
    parser.add_argument("--top-k", type=int, default=20,
                       help="Number of top patterns to report (default: 20)")
    
    args = parser.parse_args()
    
    # Initialize analyzer
    analyzer = SyntaxAnalyzer(language=args.language)
    
    # Run analysis
    results = analyzer.detect_bias(args.input, top_k=args.top_k)
    
    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"\n Results saved to {output_path}")


if __name__ == "__main__":
    main()
