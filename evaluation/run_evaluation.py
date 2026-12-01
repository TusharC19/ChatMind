import argparse
from ai.evaluation import format_evaluation_report, run_benchmark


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
    args = parser.parse_args()

    report = run_benchmark(mode=args.mode, use_vector_model=args.vector)
    print(format_evaluation_report(report))


if __name__ == "__main__":
    main()
