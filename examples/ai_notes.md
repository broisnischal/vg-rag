# Vectorless RAG

Vectorless RAG retrieves information without embeddings or vector databases.
It relies on keyword matching, indexed pages, and structured document traversal.

## Why use it?

It is cheaper to run and easier to debug because retrieval is deterministic and transparent.
You can inspect exactly why a page matched.

## PageIndex retrieval

The document is split into pages or sections. An inverted index maps terms to page IDs.
At query time, the system scores candidate pages with lexical relevance.
Then it can expand context using neighboring pages in the page tree.

## Iterative retrieval

The query can be expanded with terms found in top pages.
This helps multi-hop questions that need information spread across sections.
