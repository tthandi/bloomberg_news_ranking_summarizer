"""Build a canonical processed CSV from the recovered Bloomberg dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from news_pipeline.ingest_bloomberg import (
    DEFAULT_OUTPUT_PATH,
    build_bloomberg_rows,
    default_input_path,
    resolve_input_path,
    write_bloomberg_csv,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the Bloomberg CSV build."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default=str(default_input_path()),
        help="Path to the recovered Bloomberg JSON dataset.",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_PATH),
        help="Path to the processed Bloomberg CSV output.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = resolve_input_path(args.input)
    rows = build_bloomberg_rows(input_path)
    output_path = write_bloomberg_csv(rows, args.output)

    payload = {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "article_count": len(rows),
        "sample_row": rows[0] if rows else {},
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
