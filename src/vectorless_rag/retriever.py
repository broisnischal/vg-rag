from __future__ import annotations

from dataclasses import dataclass

from .llm import query_expansion_terms
from .page_index import Page, PageIndex


@dataclass(slots=True)
class RetrievalResult:
    pages: list[Page]
    expanded_query: str


def retrieve_with_pageindex(
    index: PageIndex,
    query: str,
    top_k: int = 5,
    max_hops: int = 2,
    expansion_depth: int = 1,
) -> RetrievalResult:
    current_query = query
    selected: dict[str, Page] = {}

    for _ in range(max_hops):
        pages = index.search(current_query, top_k=top_k, expansion_depth=expansion_depth)
        if not pages:
            break
        for page in pages:
            selected[page.page_id] = page

        context = "\n".join(p.text for p in pages if p.text)
        terms = query_expansion_terms(query, context, limit=4)
        if not terms:
            break
        current_query = f"{query} {' '.join(terms)}"

    return RetrievalResult(pages=list(selected.values()), expanded_query=current_query)
