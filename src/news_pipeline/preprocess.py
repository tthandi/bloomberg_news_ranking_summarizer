"""Shared corpus loading and preprocessing utilities for the Bloomberg corpus."""

from __future__ import annotations

import csv
import html
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable


DEFAULT_STOPWORDS_PATH = Path("data/stopwords.txt")
DEFAULT_BLOOMBERG_PROCESSED_PATH = Path("data/processed/bloomberg_articles.csv")

TOKEN_PATTERN = re.compile(r"[a-z]+")
WHITESPACE_PATTERN = re.compile(r"\s+")
PUNCTUATION_COMMA_PATTERN = re.compile(r"([.!?])\s*,+")
SPACE_BEFORE_PUNCT_PATTERN = re.compile(r"\s+([,.;:!?])")
MULTI_COMMA_PATTERN = re.compile(r",\s*,+")
NOISE_TOKENS = {"amp", "apos", "gt", "lt", "quot"}
MIN_TOKEN_LENGTH = 2


@dataclass(frozen=True)
class DocumentRecord:
    """Normalized document container shared across project stages."""

    doc_id: str
    title: str
    text: str
    tokens: tuple[str, ...]
    label: str = ""
    metadata: dict[str, str] = field(default_factory=dict)


def project_root() -> Path:
    """Return the repository root for this packaged project."""

    return Path(__file__).resolve().parents[2]


def resolve_project_path(path: str | Path) -> Path:
    """Resolve relative paths against the project root."""

    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return project_root() / candidate


def load_stopwords(path: str | Path = DEFAULT_STOPWORDS_PATH) -> set[str]:
    """Load newline-delimited stopwords from disk."""

    stopwords_path = resolve_project_path(path)
    with stopwords_path.open(encoding="utf-8") as handle:
        return {line.strip().lower() for line in handle if line.strip()}


def normalize_text(text: str) -> str:
    """Normalize escaped line breaks and excess whitespace."""

    cleaned = html.unescape(text)
    cleaned = cleaned.replace("&#39;", "'")
    cleaned = cleaned.replace("#39;", "'")
    cleaned = cleaned.replace("\\n", " ").replace("\\", " ")
    cleaned = PUNCTUATION_COMMA_PATTERN.sub(r"\1 ", cleaned)
    cleaned = MULTI_COMMA_PATTERN.sub(", ", cleaned)
    cleaned = SPACE_BEFORE_PUNCT_PATTERN.sub(r"\1", cleaned)
    cleaned = WHITESPACE_PATTERN.sub(" ", cleaned)
    return cleaned.strip()


def tokenize(text: str) -> list[str]:
    """Lowercase and tokenize text using alphabetic tokens only."""

    return TOKEN_PATTERN.findall(text.lower())


def normalize_tokens(
    text: str,
    *,
    remove_stopwords: bool = True,
    stopwords: set[str] | None = None,
) -> list[str]:
    """Tokenize text with the same cleanup rules used for documents."""

    tokens = tokenize(text)
    tokens = [
        token
        for token in tokens
        if token not in NOISE_TOKENS and len(token) >= MIN_TOKEN_LENGTH
    ]
    if remove_stopwords:
        active_stopwords = stopwords or set()
        tokens = [token for token in tokens if token not in active_stopwords]
    return tokens


def read_structured_csv(
    path: str | Path,
    *,
    doc_id_field: str = "doc_id",
    label_field: str = "label",
    title_field: str = "title",
    text_field: str = "text",
    metadata_fields: Iterable[str] = (),
) -> list[dict[str, str]]:
    """Read a header-based CSV file into the common row structure."""

    csv_path = resolve_project_path(path)
    rows: list[dict[str, str]] = []

    with csv_path.open(newline="", encoding="utf-8", errors="ignore") as handle:
        reader = csv.DictReader(handle)
        for index, row in enumerate(reader):
            if not row:
                continue

            title = normalize_text(row.get(title_field, "") or "")
            text = normalize_text(row.get(text_field, "") or "")
            if not text:
                text = title

            metadata = {
                key: normalize_text(row.get(key, "") or "")
                for key in metadata_fields
                if row.get(key)
            }

            rows.append(
                {
                    "doc_id": (row.get(doc_id_field, "") or str(index)).strip() or str(index),
                    "label": (row.get(label_field, "") or "").strip(),
                    "title": title,
                    "text": text,
                    "metadata": metadata,
                }
            )

    return rows


def preprocess_rows(
    rows: Iterable[dict[str, str]],
    *,
    remove_stopwords: bool = True,
    stopwords: set[str] | None = None,
) -> list[DocumentRecord]:
    """Convert raw rows into normalized document records."""

    active_stopwords = stopwords or set()
    records: list[DocumentRecord] = []

    for row in rows:
        tokens = normalize_tokens(
            row["text"],
            remove_stopwords=remove_stopwords,
            stopwords=active_stopwords,
        )

        records.append(
            DocumentRecord(
                doc_id=row["doc_id"],
                label=row["label"],
                title=row["title"],
                text=row["text"],
                metadata=dict(row.get("metadata", {})),
                tokens=tuple(tokens),
            )
        )

    return records


def load_bloomberg_corpus(
    path: str | Path = DEFAULT_BLOOMBERG_PROCESSED_PATH,
    *,
    remove_stopwords: bool = True,
    stopwords_path: str | Path = DEFAULT_STOPWORDS_PATH,
) -> list[DocumentRecord]:
    """Load the processed Bloomberg corpus into normalized document records."""

    stopwords = load_stopwords(stopwords_path) if remove_stopwords else set()
    rows = read_structured_csv(
        path,
        doc_id_field="doc_id",
        title_field="title",
        text_field="text",
        metadata_fields=(
            "url",
            "author",
            "category",
            "date_created",
            "date_modified",
            "publisher",
            "short_description",
            "source_text_field",
        ),
    )
    return preprocess_rows(rows, remove_stopwords=remove_stopwords, stopwords=stopwords)


def build_vocabulary(
    records: Iterable[DocumentRecord],
    *,
    limit: int = 200,
) -> list[tuple[str, int]]:
    """Return the most common tokens across the corpus."""

    counts: Counter[str] = Counter()
    for record in records:
        counts.update(record.tokens)
    return counts.most_common(limit)


def corpus_summary(records: Iterable[DocumentRecord]) -> dict[str, int | float]:
    """Compute small summary statistics for smoke tests and demos."""

    record_list = list(records)
    doc_count = len(record_list)
    token_count = sum(len(record.tokens) for record in record_list)
    vocabulary_size = len({token for record in record_list for token in record.tokens})
    average_doc_length = (token_count / doc_count) if doc_count else 0.0

    return {
        "documents": doc_count,
        "tokens": token_count,
        "vocabulary_size": vocabulary_size,
        "average_doc_length": round(average_doc_length, 2),
    }
