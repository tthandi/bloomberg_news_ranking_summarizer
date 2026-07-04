"""Sentence splitting utilities for extractive summarization."""

from __future__ import annotations

import re

from news_pipeline.preprocess import WHITESPACE_PATTERN, normalize_text


SENTENCE_BOUNDARY_PATTERN = re.compile(r"(?<=[.!?])\s+(?=[\"“'(A-Z0-9])")
JUNK_PHRASES = ("Read more:", "QuickTake", "(Source: Bloomberg)", "Latest on ")
ABBREVIATIONS = (
    "Jan.",
    "Feb.",
    "Mar.",
    "Apr.",
    "Jun.",
    "Jul.",
    "Aug.",
    "Sep.",
    "Sept.",
    "Oct.",
    "Nov.",
    "Dec.",
    "U.S.",
    "U.K.",
    "a.m.",
    "p.m.",
    "Mr.",
    "Mrs.",
    "Ms.",
    "Dr.",
    "Corp.",
    "Inc.",
    "Ltd.",
    "Plc.",
    "Co.",
    "St.",
    "No.",
)


def protect_abbreviations(text: str) -> str:
    """Replace periods in common abbreviations before sentence splitting."""

    protected = text
    for abbreviation in ABBREVIATIONS:
        protected = protected.replace(abbreviation, abbreviation.replace(".", "<prd>"))
    return protected


def restore_abbreviations(text: str) -> str:
    """Restore protected periods after sentence splitting."""

    return text.replace("<prd>", ".")


def looks_like_heading(sentence: str) -> bool:
    """Filter out short heading-style fragments from scraped content."""

    if any(marker in sentence for marker in (":", ",", " -- ", "“", "\"")):
        return False

    words = sentence.split()
    if not 2 <= len(words) <= 6:
        return False

    capitalized = sum(1 for word in words if word[:1].isupper())
    return capitalized / len(words) >= 0.8


def split_sentences(text: str) -> list[str]:
    """Split article text into lightweight sentence units."""

    normalized = normalize_text(text)
    if not normalized:
        return []

    protected = protect_abbreviations(normalized)
    parts = SENTENCE_BOUNDARY_PATTERN.split(protected)
    sentences = [
        WHITESPACE_PATTERN.sub(" ", restore_abbreviations(part)).strip(" ,")
        for part in parts
    ]
    return [
        sentence
        for sentence in sentences
        if sentence
        and not any(phrase in sentence for phrase in JUNK_PHRASES)
        and not looks_like_heading(sentence)
    ]
