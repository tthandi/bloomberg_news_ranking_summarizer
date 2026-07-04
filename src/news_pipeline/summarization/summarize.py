"""High-level extractive summarization helpers."""

from __future__ import annotations

from dataclasses import dataclass

from news_pipeline.preprocess import DocumentRecord
from news_pipeline.retrieval.common import RetrievalHit
from news_pipeline.summarization.cluster_selection import select_diverse_sentences
from news_pipeline.summarization.sentence_scoring import SentenceCandidate, score_sentences
from news_pipeline.summarization.sentence_splitter import split_sentences


@dataclass(frozen=True)
class SummaryResult:
    """A lightweight summary artifact for one document."""

    doc_id: str
    title: str
    summary_sentences: tuple[str, ...]
    source_sentence_count: int

    @property
    def summary_text(self) -> str:
        """Return the selected summary sentences as one display string."""

        return " ".join(self.summary_sentences)


def summarize_record(
    record: DocumentRecord,
    *,
    query: str = "",
    max_sentences: int = 3,
) -> SummaryResult:
    """Generate an extractive summary for one normalized document."""

    sentences = split_sentences(record.text)
    candidates = score_sentences(sentences, query=query)
    selected = select_diverse_sentences(candidates, max_sentences=max_sentences)

    if not selected and sentences:
        selected = [
            SentenceCandidate(
                index=0,
                text=sentences[0],
                score=0.0,
                matched_terms=(),
                token_set=frozenset(),
            )
        ]

    return SummaryResult(
        doc_id=record.doc_id,
        title=record.title,
        summary_sentences=tuple(candidate.text for candidate in selected),
        source_sentence_count=len(sentences),
    )


def summarize_top_hit(
    records_by_id: dict[str, DocumentRecord],
    hits: list[RetrievalHit],
    *,
    query: str,
    max_sentences: int = 3,
) -> SummaryResult | None:
    """Summarize the highest-ranked retrieval hit if one exists."""

    if not hits:
        return None

    record = records_by_id.get(hits[0].doc_id)
    if record is None:
        return None

    return summarize_record(record, query=query, max_sentences=max_sentences)
