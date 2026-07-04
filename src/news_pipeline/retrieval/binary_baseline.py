"""Binary overlap retrieval baseline adapted from HW1."""

from __future__ import annotations

from news_pipeline.preprocess import DocumentRecord, normalize_tokens
from news_pipeline.retrieval.common import RetrievalHit


class BinaryOverlapRetriever:
    """Score documents by the number of unique query terms they contain."""

    def __init__(self, records: list[DocumentRecord]) -> None:
        self.records = records
        self.document_term_sets = [set(record.tokens) for record in records]

    def search(self, query: str, *, top_k: int = 5) -> list[RetrievalHit]:
        query_terms = normalize_tokens(query, remove_stopwords=False)
        unique_terms = tuple(dict.fromkeys(query_terms))
        if not unique_terms:
            return []

        hits: list[RetrievalHit] = []
        for record, term_set in zip(self.records, self.document_term_sets):
            matched_terms = tuple(term for term in unique_terms if term in term_set)
            score = float(len(matched_terms))
            if score == 0:
                continue
            hits.append(
                RetrievalHit(
                    doc_id=record.doc_id,
                    title=record.title,
                    score=score,
                    matched_terms=matched_terms,
                )
            )

        hits.sort(key=lambda hit: (-hit.score, int(hit.doc_id)))
        return hits[:top_k]


def build_default_binary_retriever(records: list[DocumentRecord]) -> BinaryOverlapRetriever:
    """Convenience wrapper kept for parity with the BM25-style builder."""

    return BinaryOverlapRetriever(records)
