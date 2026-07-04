"""Run the recovered Bloomberg pipeline end to end for one query."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from news_pipeline.ingest_bloomberg import DEFAULT_OUTPUT_PATH, build_bloomberg_rows, write_bloomberg_csv
from news_pipeline.preprocess import DEFAULT_BLOOMBERG_PROCESSED_PATH, load_bloomberg_corpus
from news_pipeline.retrieval.bm25_like import build_default_bm25_retriever
from news_pipeline.summarization.summarize import summarize_top_hit


DEFAULT_QUERY = "evergrande debt payment dollar note"
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "ranked_results.json"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the pipeline runner."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?", default=DEFAULT_QUERY, help="Query to rank and summarize.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of retrieval hits to keep.")
    parser.add_argument(
        "--max-summary-sentences",
        type=int,
        default=3,
        help="Maximum number of sentences to keep in the summary.",
    )
    return parser.parse_args()


def ensure_processed_corpus() -> Path:
    """Build the processed Bloomberg CSV if it does not exist yet."""

    processed_path = PROJECT_ROOT / DEFAULT_OUTPUT_PATH
    if processed_path.exists():
        return processed_path

    rows = build_bloomberg_rows()
    return write_bloomberg_csv(rows, DEFAULT_OUTPUT_PATH)


def main() -> None:
    args = parse_args()
    ensure_processed_corpus()

    records = load_bloomberg_corpus(DEFAULT_BLOOMBERG_PROCESSED_PATH)
    records_by_id = {record.doc_id: record for record in records}
    retriever = build_default_bm25_retriever(records)
    hits = retriever.search(args.query, top_k=args.top_k)
    summary = summarize_top_hit(
        records_by_id,
        hits,
        query=args.query,
        max_sentences=args.max_summary_sentences,
    )

    payload = {
        "query": args.query,
        "retrieval_hits": [
            {
                "doc_id": hit.doc_id,
                "title": hit.title,
                "score": round(hit.score, 4),
                "matched_terms": list(hit.matched_terms),
            }
            for hit in hits
        ],
        "summary": {
            "doc_id": summary.doc_id if summary else None,
            "title": summary.title if summary else None,
            "sentences": list(summary.summary_sentences) if summary else [],
            "text": summary.summary_text if summary else "",
        },
    }

    OUTPUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
