"""BM25-style retrieval model adapted from HW2 ideas."""

from __future__ import annotations

import math
from collections import Counter, defaultdict

from news_pipeline.preprocess import DocumentRecord, normalize_tokens
from news_pipeline.retrieval.common import RetrievalHit


class BM25LikeRetriever:
    """Rank documents with a standard BM25-style scoring function."""

    def __init__(
        self,
        records: list[DocumentRecord],
        *,
        k1: float = 1.4,
        b: float = 0.75,
    ) -> None:
        self.records = records
        self.k1 = k1
        self.b = b
        self.doc_term_counts = [Counter(record.tokens) for record in records]
        self.doc_lengths = [len(record.tokens) for record in records]
        self.average_doc_length = (
            sum(self.doc_lengths) / len(self.doc_lengths) if self.doc_lengths else 0.0
        )
        self.document_frequency = self._build_document_frequency()

    def _build_document_frequency(self) -> dict[str, int]:
        document_frequency: defaultdict[str, int] = defaultdict(int)
        for term_counts in self.doc_term_counts:
            for term in term_counts:
                document_frequency[term] += 1
        return dict(document_frequency)

    def search(self, query: str, *, top_k: int = 5) -> list[RetrievalHit]:
        query_terms = normalize_tokens(query, remove_stopwords=False)
        if not query_terms:
            return []

        query_counts = Counter(query_terms)
        total_docs = len(self.records)
        hits: list[RetrievalHit] = []

        for record, term_counts, doc_length in zip(
            self.records,
            self.doc_term_counts,
            self.doc_lengths,
        ):
            score = 0.0
            matched_terms: list[str] = []

            for term, query_term_count in query_counts.items():
                term_frequency = term_counts.get(term, 0)
                if term_frequency == 0:
                    continue

                matched_terms.append(term)
                document_frequency = self.document_frequency.get(term, 0)
                inverse_document_frequency = math.log(
                    1 + ((total_docs - document_frequency + 0.5) / (document_frequency + 0.5))
                )

                denominator = term_frequency + self.k1 * (
                    1 - self.b + self.b * (doc_length / self.average_doc_length)
                )
                score += query_term_count * (
                    inverse_document_frequency
                    * ((term_frequency * (self.k1 + 1)) / denominator)
                )

            if score == 0.0:
                continue

            hits.append(
                RetrievalHit(
                    doc_id=record.doc_id,
                    title=record.title,
                    score=score,
                    matched_terms=tuple(matched_terms),
                )
            )

        hits.sort(key=lambda hit: (-hit.score, int(hit.doc_id)))
        return hits[:top_k]


def build_default_bm25_retriever(records: list[DocumentRecord]) -> BM25LikeRetriever:
    """Convenience builder for the default BM25-like model."""

    return BM25LikeRetriever(records)
