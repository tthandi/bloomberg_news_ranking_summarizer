"""Ingestion helpers for the recovered Bloomberg news dataset."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from news_pipeline.preprocess import WHITESPACE_PATTERN, normalize_text, project_root


DEFAULT_OUTPUT_PATH = Path("data/processed/bloomberg_articles.csv")
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
ARTIFACT_PATTERN = re.compile(r"\s,\s|,\.|\.," )
SENTENCE_BOUNDARY_PATTERN = re.compile(r"(?<=[.!?])\s+")
ELLIPSIS_PATTERN = re.compile(r"(?:\.\.\.|…)\s+")
COPYRIGHT_PATTERN = re.compile(r"©\s*\d{4}\s+Bloomberg(?:\s+L\.P\.)?\.?", re.IGNORECASE)


def default_input_path() -> Path:
    """Return the best available Bloomberg JSON path."""

    project_candidate = project_root() / "data" / "raw" / "bloomberg_train_set.json"
    if project_candidate.exists():
        return project_candidate

    workspace_candidate = project_root().parent / "bloomberg_train_set.json"
    if workspace_candidate.exists():
        return workspace_candidate

    return project_candidate


def resolve_input_path(path: str | Path | None = None) -> Path:
    """Resolve the requested input path for the Bloomberg dataset."""

    if path is None:
        return default_input_path()

    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return (project_root() / candidate).resolve()


def resolve_output_path(path: str | Path = DEFAULT_OUTPUT_PATH) -> Path:
    """Resolve a processed-output path against the project root."""

    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return project_root() / candidate


def strip_html(text: str) -> str:
    """Remove lightweight HTML markup from scraped text fields."""

    return HTML_TAG_PATTERN.sub(" ", text)


def normalize_sentence_key(sentence: str) -> str:
    """Build a coarse key for sentence-level de-duplication."""

    return re.sub(r"[^a-z0-9]+", " ", sentence.lower()).strip()


def remove_truncated_prefix(text: str) -> str:
    """Drop teaser prefixes when the full article restarts after an ellipsis."""

    match = ELLIPSIS_PATTERN.search(text)
    if not match:
        return text

    prefix = text[: match.start()].strip()
    suffix = text[match.end() :].strip()
    if not prefix or not suffix:
        return text

    prefix_words = normalize_sentence_key(prefix).split()
    suffix_words = normalize_sentence_key(suffix).split()
    if len(prefix_words) < 4 or len(suffix_words) < 8:
        return text

    overlap = min(8, len(prefix_words), len(suffix_words))
    if suffix_words[:overlap] == prefix_words[:overlap]:
        return suffix

    return text


def dedupe_sentences(text: str) -> str:
    """Remove repeated sentences that often appear in scraped Bloomberg HTML."""

    parts = [part.strip() for part in SENTENCE_BOUNDARY_PATTERN.split(text) if part.strip()]
    if not parts:
        return text

    kept: list[str] = []
    seen_keys: set[str] = set()

    for part in parts:
        sentence = COPYRIGHT_PATTERN.sub("", part).strip(" ,")
        if not sentence:
            continue

        key = normalize_sentence_key(sentence)
        if not key or key in seen_keys:
            continue

        kept.append(sentence)
        seen_keys.add(key)

    return " ".join(kept)


def clean_article_text(text: str) -> str:
    """Apply Bloomberg-specific cleanup after HTML stripping."""

    cleaned = normalize_text(strip_html(text))
    cleaned = WHITESPACE_PATTERN.sub(" ", cleaned).strip()
    cleaned = remove_truncated_prefix(cleaned)
    cleaned = dedupe_sentences(cleaned)
    cleaned = WHITESPACE_PATTERN.sub(" ", cleaned).strip()
    return cleaned


def score_text_quality(text: str) -> int:
    """Estimate whether a cleaned text field is suitable for downstream use."""

    penalty = 80 * len(ARTIFACT_PATTERN.findall(text))
    penalty += 40 * text.count(" ,")
    penalty += 20 * text.count(" .")
    return len(text) - penalty


def choose_text_payload(article: dict[str, object]) -> tuple[str, str]:
    """Pick the richest available text field for ranking and summarization."""

    ranked_candidates: list[tuple[int, str, str]] = []

    for field_name in ("description", "raw_description", "short_description", "title"):
        raw_value = article.get(field_name)
        if not raw_value:
            continue

        cleaned = clean_article_text(str(raw_value))
        if cleaned:
            ranked_candidates.append((score_text_quality(cleaned), cleaned, field_name))

    if not ranked_candidates:
        return "", ""

    ranked_candidates.sort(key=lambda item: item[0], reverse=True)
    _, cleaned_text, field_name = ranked_candidates[0]
    return cleaned_text, field_name


def load_bloomberg_articles(path: str | Path | None = None) -> list[dict[str, object]]:
    """Load the recovered Bloomberg dataset from JSON."""

    input_path = resolve_input_path(path)
    with input_path.open(encoding="utf-8", errors="ignore") as handle:
        payload = json.load(handle)

    if not isinstance(payload, list):
        raise ValueError("Expected Bloomberg dataset to be a JSON list of articles.")

    return payload


def build_bloomberg_rows(path: str | Path | None = None) -> list[dict[str, str]]:
    """Convert raw Bloomberg JSON articles into a stable processed row schema."""

    rows: list[dict[str, str]] = []
    for index, article in enumerate(load_bloomberg_articles(path)):
        title = clean_article_text(str(article.get("title", "") or ""))
        text, source_text_field = choose_text_payload(article)
        short_description = clean_article_text(str(article.get("short_description", "") or ""))

        rows.append(
            {
                "doc_id": str(index),
                "url": normalize_text(str(article.get("url", "") or "")),
                "title": title,
                "text": text or title,
                "author": normalize_text(str(article.get("author", "") or "")),
                "category": normalize_text(str(article.get("category", "") or "")),
                "date_created": normalize_text(str(article.get("date_created", "") or "")),
                "date_modified": normalize_text(str(article.get("date_modified", "") or "")),
                "publisher": normalize_text(str(article.get("publisher", "") or "")),
                "short_description": short_description,
                "source_text_field": source_text_field or "title",
            }
        )

    return rows


def write_bloomberg_csv(
    rows: list[dict[str, str]],
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
) -> Path:
    """Write processed Bloomberg rows to a canonical CSV path."""

    destination = resolve_output_path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "doc_id",
        "url",
        "title",
        "text",
        "author",
        "category",
        "date_created",
        "date_modified",
        "publisher",
        "short_description",
        "source_text_field",
    ]

    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return destination
