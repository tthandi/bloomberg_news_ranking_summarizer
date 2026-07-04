"""Small smoke test for the shared preprocessing pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from news_pipeline.preprocess import (
    DEFAULT_BLOOMBERG_PROCESSED_PATH,
    build_vocabulary,
    corpus_summary,
    load_bloomberg_corpus,
)


def main() -> None:
    records = load_bloomberg_corpus(DEFAULT_BLOOMBERG_PROCESSED_PATH)
    summary = corpus_summary(records)
    top_terms = build_vocabulary(records, limit=10)

    payload = {
        "summary": summary,
        "sample_document": {
            "doc_id": records[0].doc_id,
            "title": records[0].title,
            "source_text_field": records[0].metadata.get("source_text_field", ""),
            "tokens_preview": list(records[0].tokens[:12]),
        },
        "top_terms": top_terms,
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
