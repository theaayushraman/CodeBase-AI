"""
retriever/bm25_search.py — Keyword search using BM25.

WHY WE NEED THIS alongside vector search:

  Vector search is great for SEMANTIC queries:
    "how does the app handle user login?" → finds auth code
    even if the word "login" doesn't appear in the function name.

  But vector search is bad for EXACT queries:
    "find the JWT_SECRET variable" → might miss it because
    the embedding of "JWT_SECRET" is close to other security
    concepts, not necessarily the exact token.

  BM25 is the algorithm behind classic search engines (like Elasticsearch).
  It scores documents by how often query terms appear, weighted by
  term rarity across the corpus. It finds EXACT matches very reliably.

  Hybrid = vector + BM25 merged → best of both worlds.
  This is exactly what you built at Cisco for RAG benchmarking.

Class usage:
  bm25 = BM25Index(chunks)           # build index (fast, in-memory)
  results = bm25.search("JWT_SECRET", top_k=20)
"""

import re
from rank_bm25 import BM25Okapi
from config import TOP_K_BM25


def _tokenize(text: str) -> list[str]:
    """
    Split code into tokens for BM25.

    We split on non-alphanumeric chars (spaces, dots, underscores, parens...)
    so "authenticate_user" becomes ["authenticate", "user"],
    which helps match queries like "authenticate user" or "user auth".
    """
    text = text.lower()
    tokens = re.split(r"[^a-z0-9]+", text)
    return [t for t in tokens if len(t) > 1]   # drop single chars like "x"


class BM25Index:
    def __init__(self, chunks: list[dict]):
        """
        Build an in-memory BM25 index from a list of chunk dicts.

        Args:
            chunks: list of dicts with at least {"content": str, ...}
        """
        self.chunks    = chunks
        tokenized_docs = [_tokenize(c["content"]) for c in chunks]
        self.index     = BM25Okapi(tokenized_docs)
        print(f"  BM25 index built over {len(chunks)} chunks")

    def search(self, query: str, top_k: int = TOP_K_BM25) -> list[dict]:
        """
        Find the top_k chunks by keyword relevance.

        Returns same dict format as embedder.search() for easy merging:
          {"content", "file_path", "start_line", "end_line", "language", "score"}
        """
        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        scores = self.index.get_scores(query_tokens)

        # Get top-k indices sorted by score descending
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

        results = []
        for idx in top_indices:
            chunk = self.chunks[idx].copy()
            chunk["score"] = float(scores[idx])
            results.append(chunk)

        return results
