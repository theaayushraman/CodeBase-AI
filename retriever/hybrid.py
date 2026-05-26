"""
retriever/hybrid.py — Merge vector + BM25 results, then rerank.

THE FULL RETRIEVAL PIPELINE IN ONE FILE:

  Step 1 — Vector search    → top 20 semantically similar chunks
  Step 2 — BM25 search      → top 20 keyword-matching chunks
  Step 3 — Reciprocal Rank Fusion (RRF) → merge the two lists into one
  Step 4 — Cross-encoder rerank → re-score top 30 candidates precisely
  Step 5 — Return top 5    → these go into the LLM prompt

WHAT IS RRF?
  We can't simply average scores from two different systems
  (BM25 scores can be 8.3, vector scores are 0.0–1.0 — different scales).

  RRF works on *ranks* instead of scores:
    RRF_score(chunk) = Σ  1 / (60 + rank_in_list)
  where the sum is over each list the chunk appears in.

  A chunk ranked #1 in both lists scores very high.
  A chunk only in one list scores lower.
  Scale-independent, simple, and works well in practice.

WHAT IS CROSS-ENCODER RERANKING?
  Vector search uses a "bi-encoder": query and chunk are embedded
  SEPARATELY, then compared by cosine similarity. Fast but imprecise.

  A cross-encoder sees BOTH query and chunk TOGETHER:
    input: "[query] [SEP] [chunk]" → score

  This is much more accurate because the model can look at
  interactions between query tokens and code tokens.
  Downside: slow — can't run on 10,000 chunks.
  So we run it only on the top 30 candidates from RRF.

Usage:
  retriever = HybridRetriever(embedder, bm25_index)
  chunks = retriever.retrieve("Where is auth handled?", collection_name="my-repo")
"""

import re
import os

from config import TOP_K_RERANK, RERANKER_MODEL


class HybridRetriever:
    def __init__(self, embedder, bm25_index):
        """
        Args:
            embedder:   Embedder instance (from indexer/embedder.py)
            bm25_index: BM25Index instance (from retriever/bm25_search.py)
        """
        self.embedder   = embedder
        self.bm25       = bm25_index
        self.reranker   = None   # lazy-loaded on first use
        print("  HybridRetriever ready")

    # ── Public API ────────────────────────────────────────────────────────────

    def retrieve(self, query: str, collection_name: str) -> list[dict]:
        """
        Full pipeline: vector + BM25 → RRF merge → cross-encoder rerank.

        Returns top TOP_K_RERANK chunks, each with citation metadata.
        """
        return self.retrieve_with_trace(query, collection_name)["reranked"]

    def retrieve_with_trace(self, query: str, collection_name: str) -> dict:
        """
        Run retrieval and return each intermediate stage for demos/debugging.
        """
        # Step 1 & 2: Parallel retrieval
        vector_results = self.embedder.search(query, collection_name)
        bm25_results   = self.bm25.search(query)

        # Step 3: Fuse the two ranked lists
        fused = _reciprocal_rank_fusion(vector_results, bm25_results)

        # Step 4: Rerank the top 30 candidates with cross-encoder
        candidates = fused[:30]
        reranked   = self._rerank(query, candidates)

        # Step 5: Return the best TOP_K_RERANK
        return {
            "vector": vector_results,
            "bm25": bm25_results,
            "fused": fused,
            "reranked": reranked[:TOP_K_RERANK],
        }

    # ── Reranking ─────────────────────────────────────────────────────────────

    def _rerank(self, query: str, candidates: list[dict]) -> list[dict]:
        """Score each candidate by how well it answers the query."""
        if not candidates:
            return []

        # Lazy-load the cross-encoder (takes a few seconds, heavy model)
        if os.getenv("CODEBASEAI_FORCE_LEXICAL_RERANKER") == "1":
            print("  Using lexical reranker for demo/offline mode")
            return _lexical_rerank(query, candidates)

        if self.reranker is None:
            try:
                from sentence_transformers import CrossEncoder
                print(f"  Loading reranker: {RERANKER_MODEL}")
                self.reranker = CrossEncoder(RERANKER_MODEL)
            except Exception as e:
                print(f"  Reranker unavailable ({e}), using lexical fallback.")
                return _lexical_rerank(query, candidates)

        pairs  = [[query, c["content"]] for c in candidates]
        scores = self.reranker.predict(pairs)

        for chunk, score in zip(candidates, scores):
            chunk["rerank_score"] = float(score)

        return sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)


# ── Reciprocal Rank Fusion ────────────────────────────────────────────────────

def _reciprocal_rank_fusion(
    list_a: list[dict],
    list_b: list[dict],
    k: int = 60
) -> list[dict]:
    """
    Merge two ranked lists into one using RRF.

    We use chunk_id as the deduplication key.
    Chunks appearing in both lists get a bonus.
    """
    scores = {}    # chunk_id → rrf_score
    chunks = {}    # chunk_id → chunk dict (to reconstruct after scoring)

    for rank, chunk in enumerate(list_a):
        cid = _chunk_id(chunk)
        scores[cid] = scores.get(cid, 0) + 1 / (k + rank + 1)
        chunks[cid] = chunk

    for rank, chunk in enumerate(list_b):
        cid = _chunk_id(chunk)
        scores[cid] = scores.get(cid, 0) + 1 / (k + rank + 1)
        chunks[cid] = chunk

    # Sort by fused score descending
    sorted_ids = sorted(scores, key=lambda cid: scores[cid], reverse=True)

    result = []
    for cid in sorted_ids:
        c = chunks[cid].copy()
        c["rrf_score"] = scores[cid]
        result.append(c)

    return result


def _chunk_id(chunk: dict) -> str:
    """Stable ID for deduplication: file + start line."""
    return f"{chunk['file_path']}:{chunk['start_line']}"


def _lexical_rerank(query: str, candidates: list[dict]) -> list[dict]:
    """Offline reranker based on query-token overlap and fused rank score."""
    query_terms = set(_tokenize(query))
    if not query_terms:
        return candidates

    reranked = []
    for chunk in candidates:
        chunk_terms = set(_tokenize(chunk["content"] + " " + chunk["file_path"]))
        overlap = len(query_terms & chunk_terms) / len(query_terms)
        scored = chunk.copy()
        scored["rerank_score"] = overlap + scored.get("rrf_score", 0.0)
        scored["rerank_method"] = "lexical-fallback"
        reranked.append(scored)

    return sorted(reranked, key=lambda c: c["rerank_score"], reverse=True)


def _tokenize(text: str) -> list[str]:
    return [token for token in re.split(r"[^a-zA-Z0-9]+", text.lower()) if len(token) > 1]
