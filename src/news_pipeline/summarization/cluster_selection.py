"""Redundancy control helpers for extractive summaries."""

from __future__ import annotations

from news_pipeline.summarization.sentence_scoring import SentenceCandidate


def jaccard_similarity(left: frozenset[str], right: frozenset[str]) -> float:
    """Compute a simple Jaccard similarity between two token sets."""

    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def select_diverse_sentences(
    candidates: list[SentenceCandidate],
    *,
    max_sentences: int = 3,
    similarity_threshold: float = 0.6,
) -> list[SentenceCandidate]:
    """Greedily select high-scoring sentences while avoiding near-duplicates."""

    selected: list[SentenceCandidate] = []

    for candidate in candidates:
        if any(
            jaccard_similarity(candidate.token_set, existing.token_set) >= similarity_threshold
            for existing in selected
        ):
            continue

        selected.append(candidate)
        if len(selected) >= max_sentences:
            break

    selected.sort(key=lambda candidate: candidate.index)
    return selected
