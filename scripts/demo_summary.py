"""Generate retrieval-backed summary examples for the Bloomberg corpus."""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from news_pipeline.preprocess import DEFAULT_BLOOMBERG_PROCESSED_PATH, load_bloomberg_corpus
from news_pipeline.retrieval.bm25_like import build_default_bm25_retriever
from news_pipeline.summarization.summarize import summarize_top_hit


QUERIES = [
    "federal reserve stimulus november",
    "tokyo olympics covid safety",
    "evergrande debt payment dollar note",
]
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "summary_examples.md"


def main() -> None:
    records = load_bloomberg_corpus(DEFAULT_BLOOMBERG_PROCESSED_PATH)
    records_by_id = {record.doc_id: record for record in records}
    retriever = build_default_bm25_retriever(records)

    sections = ["# Summary Examples", ""]

    for query in QUERIES:
        hits = retriever.search(query, top_k=5)
        summary = summarize_top_hit(records_by_id, hits, query=query, max_sentences=3)
        if summary is None:
            continue

        sections.extend(
            [
                f"## Query: `{query}`",
                "",
                f"Top document: `{summary.doc_id}`",
                "",
                f"Title: {summary.title}",
                "",
                "### Summary",
                "",
                summary.summary_text,
                "",
            ]
        )

        print(f"Query: {query}")
        print(f"Top document: {summary.doc_id} | {summary.title}")
        print(summary.summary_text)
        print()

    OUTPUT_PATH.write_text("\n".join(sections), encoding="utf-8")


if __name__ == "__main__":
    main()
