"""Shared retrieval datatypes and formatting helpers."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievalHit:
    """One ranked retrieval result."""

    doc_id: str
    title: str
    score: float
    matched_terms: tuple[str, ...]


def format_hits(hits: list[RetrievalHit], *, max_title_length: int = 88) -> str:
    """Render retrieval hits as a human-readable multiline string."""

    lines: list[str] = []
    for rank, hit in enumerate(hits, start=1):
        title = hit.title
        if len(title) > max_title_length:
            title = f"{title[: max_title_length - 3]}..."
        matched = ", ".join(hit.matched_terms) if hit.matched_terms else "none"
        lines.append(
            f"{rank:>2}. doc={hit.doc_id} score={hit.score:.4f} matched=[{matched}] title={title}"
        )
    return "\n".join(lines)
