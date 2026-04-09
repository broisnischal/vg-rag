from __future__ import annotations

import os
import re
from collections import Counter
from dataclasses import dataclass
from typing import Protocol

from .page_index import STOPWORDS, tokenize


class LLMClient(Protocol):
    def generate(self, prompt: str) -> str: ...


@dataclass(slots=True)
class HeuristicLLM:
    max_sentences: int = 4

    def generate(self, prompt: str) -> str:
        query_match = re.search(r"<question>\s*(.*?)\s*</question>", prompt, re.DOTALL)
        query = query_match.group(1).strip() if query_match else ""
        context_match = re.search(r"<context>\s*(.*?)\s*</context>", prompt, re.DOTALL)
        context = context_match.group(1).strip() if context_match else prompt
        sentences = re.split(r"(?<=[.!?])\s+", context)
        q_terms = {t for t in tokenize(query) if t not in STOPWORDS}

        ranked: list[tuple[float, str]] = []
        for sentence in sentences:
            terms = set(tokenize(sentence))
            overlap = len(q_terms & terms)
            ranked.append((overlap, sentence))
        best = [s for _, s in sorted(ranked, key=lambda x: x[0], reverse=True) if s][: self.max_sentences]
        if best:
            return " ".join(best)
        return "I could not find enough relevant context in the indexed pages to answer reliably."


class OpenAIChatLLM:
    def __init__(self, model: str = "gpt-4o-mini", api_key: str | None = None) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is missing.")

    def generate(self, prompt: str) -> str:
        from openai import OpenAI

        client = OpenAI(api_key=self.api_key)
        response = client.chat.completions.create(
            model=self.model,
            temperature=0,
            messages=[
                {"role": "system", "content": "Answer using only provided context."},
                {"role": "user", "content": prompt},
            ],
        )
        return response.choices[0].message.content or ""


def query_expansion_terms(query: str, context: str, limit: int = 5) -> list[str]:
    query_terms = {t for t in tokenize(query) if t not in STOPWORDS}
    counts = Counter(t for t in tokenize(context) if t not in STOPWORDS and t not in query_terms)
    return [word for word, _ in counts.most_common(limit)]
