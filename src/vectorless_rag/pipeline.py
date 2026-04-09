from __future__ import annotations

from pathlib import Path

from .llm import HeuristicLLM, LLMClient, OpenAIChatLLM
from .page_index import Page, PageIndex
from .retriever import retrieve_with_pageindex


class VectorlessRAG:
    def __init__(self, llm: LLMClient | None = None) -> None:
        self._llm = llm or HeuristicLLM()
        self._index = PageIndex()

    def ingest_files(self, paths: list[str]) -> None:
        docs: list[tuple[str, str]] = []
        for path in paths:
            p = Path(path)
            text = p.read_text(encoding="utf-8")
            docs.append((p.name, text))
        self._index = PageIndex.from_documents(docs)

    def retrieve(self, query: str, top_k: int = 5, max_hops: int = 2) -> list[Page]:
        result = retrieve_with_pageindex(self._index, query=query, top_k=top_k, max_hops=max_hops)
        return result.pages

    def answer(self, query: str, top_k: int = 5, max_hops: int = 2) -> str:
        result = retrieve_with_pageindex(self._index, query=query, top_k=top_k, max_hops=max_hops)
        context_blocks = []
        for page in result.pages:
            if not page.text:
                continue
            context_blocks.append(f"[{page.source}::{page.title}]\n{page.text}")
        prompt = (
            "Use only the context below.\n"
            "<question>\n"
            f"{query}\n"
            "</question>\n"
            "<context>\n"
            f"{'\n\n'.join(context_blocks)}\n"
            "</context>\n"
            "If the answer is not present, say so."
        )
        return self._llm.generate(prompt)

    @staticmethod
    def from_openai(model: str = "gpt-4o-mini") -> "VectorlessRAG":
        return VectorlessRAG(llm=OpenAIChatLLM(model=model))
