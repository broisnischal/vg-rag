from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

WORD_RE = re.compile(r"[a-zA-Z0-9]{2,}")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "was",
    "with",
}


def tokenize(text: str) -> list[str]:
    return [w.lower() for w in WORD_RE.findall(text)]


def top_keywords(text: str, limit: int = 12) -> list[str]:
    counts = Counter(t for t in tokenize(text) if t not in STOPWORDS)
    return [token for token, _ in counts.most_common(limit)]


@dataclass(slots=True)
class Page:
    page_id: str
    title: str
    text: str
    source: str
    parent_id: str | None = None
    children: list[str] = field(default_factory=list)

    @property
    def keywords(self) -> list[str]:
        return top_keywords(self.text)


class PageIndex:
    def __init__(self) -> None:
        self.pages: dict[str, Page] = {}
        self.inverted: dict[str, set[str]] = defaultdict(set)
        self.df: Counter[str] = Counter()
        self._tf: dict[str, Counter[str]] = {}
        self._neighbors: dict[str, set[str]] = defaultdict(set)

    def add_page(self, page: Page) -> None:
        self.pages[page.page_id] = page
        tokens = tokenize(page.text)
        tf = Counter(tokens)
        self._tf[page.page_id] = tf
        for token in tf:
            self.inverted[token].add(page.page_id)
            self.df[token] += 1

        if page.parent_id:
            self._neighbors[page.parent_id].add(page.page_id)
            self._neighbors[page.page_id].add(page.parent_id)
            parent = self.pages[page.parent_id]
            parent.children.append(page.page_id)

    @classmethod
    def from_documents(cls, docs: list[tuple[str, str]]) -> "PageIndex":
        index = cls()
        for source, text in docs:
            for page in _split_into_pages(source, text):
                index.add_page(page)
        return index

    def search(self, query: str, top_k: int = 5, expansion_depth: int = 1) -> list[Page]:
        q_terms = [t for t in tokenize(query) if t not in STOPWORDS]
        if not q_terms:
            return []

        candidates: set[str] = set()
        for term in q_terms:
            candidates.update(self.inverted.get(term, set()))
        if not candidates:
            return []

        scores: dict[str, float] = {}
        n_docs = max(len(self.pages), 1)
        for page_id in candidates:
            tf = self._tf[page_id]
            score = 0.0
            for term in q_terms:
                term_tf = tf.get(term, 0)
                if term_tf == 0:
                    continue
                idf = math.log((n_docs + 1) / (self.df[term] + 1)) + 1.0
                score += (1.0 + math.log(term_tf)) * idf
            if score > 0.0:
                scores[page_id] = score

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        selected = [page_id for page_id, _ in ranked]

        seen = set(selected)
        frontier = list(selected)
        for _ in range(max(expansion_depth, 0)):
            next_frontier: list[str] = []
            for page_id in frontier:
                for neighbor in self._neighbors.get(page_id, set()):
                    if neighbor not in seen:
                        seen.add(neighbor)
                        next_frontier.append(neighbor)
            frontier = next_frontier

        ordered = selected + [p for p in seen if p not in selected]
        return [self.pages[p] for p in ordered]


def _split_into_pages(source: str, text: str) -> list[Page]:
    sections = _split_markdown_sections(text)
    pages: list[Page] = []
    if not sections:
        return _chunk_fallback(source, text)

    root_id = f"{source}:root"
    pages.append(Page(page_id=root_id, title=source, text="", source=source, parent_id=None))
    for idx, (title, body) in enumerate(sections):
        page_id = f"{source}:section:{idx}"
        pages.append(Page(page_id=page_id, title=title, text=body, source=source, parent_id=root_id))
    return pages


def _split_markdown_sections(text: str) -> list[tuple[str, str]]:
    lines = text.splitlines()
    sections: list[tuple[str, str]] = []
    current_title: str | None = None
    current: list[str] = []

    for line in lines:
        heading = HEADING_RE.match(line.strip())
        if heading:
            if current_title and current:
                sections.append((current_title, "\n".join(current).strip()))
            current_title = heading.group(2).strip()
            current = []
            continue
        if current_title is not None:
            current.append(line)

    if current_title and current:
        sections.append((current_title, "\n".join(current).strip()))
    return [(title, body) for title, body in sections if body]


def _chunk_fallback(source: str, text: str, chunk_size: int = 1200, overlap: int = 200) -> list[Page]:
    clean = " ".join(text.split())
    if not clean:
        return []
    pages: list[Page] = []
    root_id = f"{source}:root"
    pages.append(Page(page_id=root_id, title=source, text="", source=source, parent_id=None))

    start = 0
    idx = 0
    while start < len(clean):
        end = min(start + chunk_size, len(clean))
        chunk = clean[start:end]
        page_id = f"{source}:chunk:{idx}"
        pages.append(
            Page(
                page_id=page_id,
                title=f"{source} chunk {idx + 1}",
                text=chunk,
                source=source,
                parent_id=root_id,
            )
        )
        idx += 1
        if end == len(clean):
            break
        start = max(end - overlap, start + 1)
    return pages
