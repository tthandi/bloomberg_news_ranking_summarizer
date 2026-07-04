"""Query-aware sentence scoring for extractive summaries."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from news_pipeline.preprocess import normalize_tokens

PROMOTIONAL_PHRASES = (
    "reports on",
    "told Bloomberg TV",
    "here is a selection of analyst comments",
)


@dataclass(frozen=True)
class SentenceCandidate:
    """A scored sentence candidate for summary selection."""

    index: int
    text: str
    score: float
    matched_terms: tuple[str, ...]
    token_set: frozenset[str]


def is_summary_candidate(sentence: str, tokens: list[str]) -> bool:
    """Filter out noisy scraped fragments before scoring them."""

    lowered = sentence.lower()
    if len(tokens) < 6 or len(sentence) > 420:
        return False
    if any(phrase.lower() in lowered for phrase in PROMOTIONAL_PHRASES):
        return False
    if sentence.count(":") >= 3:
        return False
    return True


def score_sentences(
    sentences: list[str],
    *,
    query: str = "",
) -> list[SentenceCandidate]:
    """Score sentences using query overlap, token salience, and position."""

    if not sentences:
        return []

    query_terms = normalize_tokens(query, remove_stopwords=False)
    query_counts = Counter(query_terms)
    corpus_counts = Counter()
    sentence_tokens: list[list[str]] = []

    for sentence in sentences:
        tokens = normalize_tokens(sentence)
        sentence_tokens.append(tokens)
        corpus_counts.update(tokens)

    candidates: list[SentenceCandidate] = []
    for index, (sentence, tokens) in enumerate(zip(sentences, sentence_tokens)):
        if not tokens or not is_summary_candidate(sentence, tokens):
            continue

        token_counts = Counter(tokens)
        overlap_terms = [term for term in query_counts if term in token_counts]
        overlap_score = sum(query_counts[term] * token_counts[term] for term in overlap_terms)
        salience_score = sum(corpus_counts[term] for term in token_counts) / len(tokens)
        position_bonus = 1 / (index + 1)
        casing_penalty = 0.75 if sentence[:1].islower() else 0.0
        length_penalty = max(0.0, (len(sentence) - 320) / 120)

        score = (
            (3.0 * overlap_score)
            + salience_score
            + position_bonus
            - casing_penalty
            - length_penalty
        )
        candidates.append(
            SentenceCandidate(
                index=index,
                text=sentence,
                score=score,
                matched_terms=tuple(overlap_terms),
                token_set=frozenset(tokens),
            )
        )

    candidates.sort(key=lambda candidate: (-candidate.score, candidate.index))
    return candidates
