#!/usr/bin/env python3
"""
SUMU CLI - Multilingual Gender-Bias Detection Toolkit
Main command-line interface for all detection operations
"""

import argparse
import sys
from pathlib import Path

# Import detection modules
sys.path.insert(0, str(Path(__file__).parent))
from detect.preprocess import Preprocessor
from detect.tfidf_model import TFIDFDetector
from detect.ngram_model import NGramDetector
from detect.syntax_model import SyntaxAnalyzer
from detect.embedding_model import EmbeddingAnalyzer
from detect import rnn_model
from detect import transformer_model
from evaluate.evaluator import evaluate_predictions
from evaluate.annotate import export_for_review, ingest_annotations


def cmd_preprocess(args):
    """Preprocess raw dataset."""
    print("="*60)
    print("SUMU - Preprocessing")
    print("="*60)
    
    preprocessor = Preprocessor(language=args.language, lexicon_dir=args.lexicon_dir)
    stats = preprocessor.process_dataset(args.input, args.output)
    
    # Save statistics
    stats_path = Path(args.output).parent / "preprocess_stats.json"
    import json
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2)
    print(f"\nStatistics saved to {stats_path}")


def cmd_detect(args):
    """Run bias detection using specified method."""
    print("="*60)
    print(f"SUMU - Detection ({args.method.upper()})")
    print("="*60)
    
    if args.method == "tfidf":
        detector = TFIDFDetector(language=args.language)
        results = detector.detect_bias(args.input, top_k=args.top_k)
        
    elif args.method == "ngram":
        detector = NGramDetector(language=args.language, n_range=(1, args.max_n))
        results = detector.detect_bias(args.input, top_k=args.top_k, min_count=args.min_count)
        
    elif args.method == "syntax":
        analyzer = SyntaxAnalyzer(language=args.language)
        results = analyzer.detect_bias(args.input, top_k=args.top_k)
        
    elif args.method == "embedding":
        analyzer = EmbeddingAnalyzer(language=args.language, window_size=args.window_size)
        results = analyzer.detect_bias(args.input, top_k=args.top_k, min_count=args.min_count)
        
    elif args.method == "rnn":
        results = rnn_model.detect(
            args.input, 
            args.output, 
            language=args.language,
            train_mode=args.train,
            epochs=args.epochs
        )
        print(f"\nRNN detection complete")
        return
        
    elif args.method == "transformer":
        results = transformer_model.detect(
            args.input,
            args.output,
            language=args.language,
            train_mode=args.train,
            model_name=args.model_name,
            epochs=args.epochs
        )
        print(f"\nTransformer detection complete")
        return
        
    else:
        print(f"Error: Detection method '{args.method}' not implemented yet.")
        print("Available methods: tfidf, ngram, syntax, embedding, rnn, transformer")
        sys.exit(1)
    
    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    import json
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"\nResults saved to {output_path}")


def cmd_evaluate(args):
    """Evaluate predictions against dataset and fairness metrics."""
    print("="*60)
    print("SUMU - Evaluation")
    print("="*60)

    report = evaluate_predictions(
        pred_path=args.pred,
        data_path=args.data,
        out_path=args.output,
        thresholds=args.thresholds,
        n_bins=args.bins
    )

    print(f"\nEvaluation saved to {args.output}")


def cmd_annotate(args):
    """Human-in-the-loop annotation workflow (export/ingest)."""
    print("="*60)
    print("SUMU - Annotation")
    print("="*60)

    if args.mode == "export":
        out_path = export_for_review(
            pred_path=args.pred,
            data_path=args.data,
            out_path=args.output,
            k=args.k,
            strategy=args.strategy
        )
        print(f"\nExported review set to {out_path}")
    elif args.mode == "ingest":
        merged_path = ingest_annotations(
            annotations_path=args.annotations,
            out_path=args.output
        )
        print(f"\nIngested annotations to {merged_path}")
    else:
        print("Error: Unknown annotate mode")


def cmd_info(args):
    """Display toolkit information."""
    print("="*60)
    print("SUMU - Multilingual Gender-Bias Detection Toolkit")
    print("="*60)
    print("\nVersion: 0.1.0")
    print("Language: Swahili (sw)")
    print("\nAvailable Commands:")
    print("  preprocess  - Preprocess raw dataset")
    print("  detect      - Run bias detection")
    print("  evaluate    - Evaluate predictions with fairness metrics")
    print("  annotate    - Human-in-the-loop annotation workflow")
    print("  info        - Show this information")
    print("\nDetection Methods:")
    print("  tfidf       - TF-IDF baseline detector")
    print("  ngram       - N-gram phrase detector")
    print("  syntax      - Grammatical frame analyzer")
    print("  embedding   - Co-occurrence bias analyzer")
    print("  rnn         - BiLSTM sequence classifier")
    print("  transformer - mBERT/XLM-R contextual classifier")
    print("\nEvaluation & Workflow:")
    print("  evaluate    - Classification, calibration & fairness metrics")
    print("  annotate    - Export/ingest human annotations")
    print("\nFor detailed help on a command:")
    print("  python cli.py <command> --help")
    print("="*60)


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="SUMU - Multilingual Gender-Bias Detection Toolkit",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Preprocess command
    preprocess_parser = subparsers.add_parser("preprocess", help="Preprocess raw dataset")
    preprocess_parser.add_argument("--input", default="data/raw/biased.jsonl",
                                   help="Input JSONL file")
    preprocess_parser.add_argument("--output", default="data/processed/preprocessed.jsonl",
                                   help="Output preprocessed JSONL file")
    preprocess_parser.add_argument("--language", default="sw",
                                   help="Language code (default: sw)")
    preprocess_parser.add_argument("--lexicon-dir", default="data/lexicons",
                                   help="Directory containing gender lexicons")
    
    # Detect command
    detect_parser = subparsers.add_parser("detect", help="Run bias detection")
    detect_parser.add_argument("--method", required=True,
                              choices=["tfidf", "ngram", "syntax", "embedding", "rnn", "transformer"],
                              help="Detection method to use")
    detect_parser.add_argument("--input", default="data/processed/preprocessed.jsonl",
                              help="Input preprocessed JSONL file")
    detect_parser.add_argument("--output",
                              help="Output JSON file (default: reports/<method>_output.json)")
    detect_parser.add_argument("--language", default="sw",
                              help="Language code (default: sw)")
    detect_parser.add_argument("--top-k", type=int, default=20,
                              help="Number of top terms/phrases to report")
    detect_parser.add_argument("--min-count", type=int, default=3,
                              help="Minimum occurrence count (ngram only)")
    detect_parser.add_argument("--max-n", type=int, default=3,
                              help="Maximum n-gram size (ngram only)")
    detect_parser.add_argument("--window-size", type=int, default=5,
                              help="Co-occurrence window size (embedding only)")
    detect_parser.add_argument("--train", action="store_true",
                              help="Train model (rnn/transformer, requires PyTorch/transformers)")
    detect_parser.add_argument("--epochs", type=int, default=10,
                              help="Training epochs (rnn/transformer)")
    detect_parser.add_argument("--model-name", default="bert-base-multilingual-cased",
                              help="Base transformer model (transformer only)")

    # Evaluate command
    eval_parser = subparsers.add_parser("evaluate", help="Evaluate predictions and fairness metrics")
    eval_parser.add_argument("--pred", default="reports/transformer_output.json", help="Predictions JSON report")
    eval_parser.add_argument("--data", default="data/processed/preprocessed.jsonl", help="Dataset JSONL file")
    eval_parser.add_argument("--output", default="reports/eval_summary.json", help="Output evaluation JSON file")
    eval_parser.add_argument("--thresholds", nargs="*", type=float, default=[0.3, 0.5, 0.7], help="Decision thresholds")
    eval_parser.add_argument("--bins", type=int, default=10, help="Calibration bins for ECE")

    # Annotate command
    ann_parser = subparsers.add_parser("annotate", help="Human-in-the-loop annotation workflow")
    ann_parser.add_argument("--mode", required=True, choices=["export", "ingest"], help="export a review set or ingest annotations")
    ann_parser.add_argument("--pred", default="reports/transformer_output.json", help="Predictions JSON report (export mode)")
    ann_parser.add_argument("--data", default="data/processed/preprocessed.jsonl", help="Dataset JSONL file (export mode)")
    ann_parser.add_argument("--output", default="reports/annotation_queue.jsonl", help="Output path (export/ingest)")
    ann_parser.add_argument("--k", type=int, default=200, help="Number of samples to export (export mode)")
    ann_parser.add_argument("--strategy", choices=["uncertain", "high", "random"], default="uncertain", help="Sampling strategy (export mode)")
    ann_parser.add_argument("--annotations", help="Path to JSONL annotations to ingest (ingest mode)")

    # Info command
    info_parser = subparsers.add_parser("info", help="Show toolkit information")
    
    args = parser.parse_args()
    
    # Set default output based on method
    if args.command == "detect" and not args.output:
        args.output = f"reports/{args.method}_output.json"
    
    # Route to appropriate command handler
    if args.command == "preprocess":
        cmd_preprocess(args)
    elif args.command == "detect":
        cmd_detect(args)
    elif args.command == "evaluate":
        cmd_evaluate(args)
    elif args.command == "annotate":
        cmd_annotate(args)
    elif args.command == "info":
        cmd_info(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
