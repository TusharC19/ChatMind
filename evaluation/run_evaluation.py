import argparse
from ai.evaluation import (
    format_evaluation_report,
    generate_evaluation_charts,
    run_benchmark,
)


def main():
    parser = argparse.ArgumentParser(
        description="Run ChatMind offline/live evaluation benchmark on the synthetic WhatsApp dataset."
    )
    parser.add_argument(
        "--mode",
        choices=["deterministic", "live"],
        default="deterministic",
        help="Evaluation mode: 'deterministic' (0 API calls, default) or 'live' (calls Gemini).",
    )
    parser.add_argument(
        "--vector",
        action="store_true",
        help="Use SentenceTransformer + FAISS embeddings for retrieval benchmark instead of fast lexical fallback.",
    )
    parser.add_argument(
        "--plots",
        action="store_true",
        help="Generate and save PNG confusion matrices and evaluation charts.",
    )
    parser.add_argument(
        "--plots-dir",
        default="evaluation/plots",
        help="Directory to save generated PNG charts when --plots is enabled.",
    )
    args = parser.parse_args()

    report = run_benchmark(mode=args.mode, use_vector_model=args.vector)
    print(format_evaluation_report(report))

    if args.plots:
        paths = generate_evaluation_charts(report, output_dir=args.plots_dir)
        print("\nSaved evaluation charts:")
        print(f"  - Confusion Matrices: {paths['confusion_matrices_path']}")
        print(f"  - Metrics Charts:     {paths['metrics_charts_path']}")


if __name__ == "__main__":
    main()
