# Vectorless RAG (PageIndex)

This project implements **vectorless RAG** inspired by the PageIndex flow:
1. Parse documents into indexed pages/sections (no embeddings, no vector DB).
2. Retrieve pages using keyword + TF-IDF style scoring.
3. Expand context via page-neighbor traversal (parent/child links).
4. Run iterative retrieval hops with query expansion.
5. Generate final answer from assembled context.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Optional OpenAI support:

```bash
pip install -e ".[openai]"
export OPENAI_API_KEY=...
```

## CLI usage

```bash
vectorless-rag \
  --docs examples/ai_notes.md \
  --query "What is vectorless RAG?" \
  --top-k 5 \
  --max-hops 2
```

With OpenAI answer generation:

```bash
vectorless-rag \
  --docs examples/ai_notes.md \
  --query "Explain how PageIndex retrieval works" \
  --use-openai \
  --model gpt-4o-mini
```

## Python usage

```python
from vectorless_rag import VectorlessRAG

rag = VectorlessRAG()
rag.ingest_files(["examples/ai_notes.md"])
print(rag.answer("How is this different from embedding-based RAG?"))
```
