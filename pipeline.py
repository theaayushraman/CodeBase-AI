"""
pipeline.py — The glue. Connects every module together.

Two modes:

  INDEX mode (run once per repo):
    1. Load repo files         ← loader.py
    2. Chunk each file         ← chunker.py
    3. Embed + store in ChromaDB ← embedder.py
    4. Build BM25 index        ← bm25_search.py
    5. Save BM25 index to disk (pickle)

  QUERY mode (run per question):
    1. Load BM25 index from disk
    2. Load ChromaDB collection
    3. Hybrid retrieval (vector + BM25 + rerank) ← hybrid.py
    4. Build LLM prompt        ← prompt_builder.py
    5. Call LLM                ← llm.py
    6. Print answer with citations

CLI Usage:
  python pipeline.py --index --repo https://github.com/user/repo
  python pipeline.py --query "Where is JWT authentication handled?"
  python pipeline.py --query "How does the payment flow work?" --repo myrepo
"""

import argparse
import pickle
from pathlib import Path

from indexer.loader      import load_repo
from indexer.chunker     import chunk_file
from indexer.embedder    import Embedder
from retriever.bm25_search import BM25Index
from retriever.hybrid    import HybridRetriever
from generator.prompt_builder import build_prompt
from generator.llm       import generate_answer
from config              import REPOS_DIR

BM25_CACHE_DIR = "./bm25_cache"


class CodebaseQA:
    """High-level API. Use this in app.py."""

    def __init__(self):
        self.embedder    = Embedder()
        self._bm25_cache = {}   # collection_name → BM25Index
        self.last_index_summary = None

    # ── Indexing ──────────────────────────────────────────────────────────────

    def index(self, repo_source: str) -> str:
        """
        Clone + chunk + embed a repo.

        Args:
            repo_source: GitHub URL or local path

        Returns:
            collection_name (use this for queries)
        """
        print(f"\n[1/4] Loading repo: {repo_source}")
        repo_name, files = load_repo(repo_source)
        collection_name  = _safe_name(repo_name)

        print(f"\n[2/4] Chunking {len(files)} files...")
        all_chunks = []
        for f in files:
            all_chunks.extend(chunk_file(f))
        print(f"  → {len(all_chunks)} chunks total")

        if not all_chunks:
            raise ValueError(
                "No supported code files were found. Check SUPPORTED_EXTENSIONS in config.py."
            )

        print(f"\n[3/4] Embedding and storing in ChromaDB...")
        self.embedder.index_chunks(all_chunks, collection_name)

        print(f"\n[4/4] Building BM25 keyword index...")
        bm25 = BM25Index(all_chunks)
        self._save_bm25(bm25, collection_name)
        self._bm25_cache[collection_name] = bm25
        self.last_index_summary = {
            "repo_name": repo_name,
            "collection_name": collection_name,
            "file_count": len(files),
            "chunk_count": len(all_chunks),
            "embedding_backend": getattr(self.embedder, "embedding_backend", "unknown"),
        }

        print(f"\n✓ Indexed '{repo_name}' as collection '{collection_name}'")
        return collection_name

    # ── Querying ──────────────────────────────────────────────────────────────

    def query(self, question: str, collection_name: str) -> dict:
        """
        Answer a natural language question about the indexed repo.

        Returns:
            {
              "answer": "Authentication is handled in ...",
              "chunks": [{"file_path", "start_line", "end_line", ...}, ...]
            }
        """
        bm25 = self._load_bm25(collection_name)
        retriever = HybridRetriever(self.embedder, bm25)

        print("  Retrieving relevant chunks...")
        chunks = retriever.retrieve(question, collection_name)

        print(f"  Retrieved {len(chunks)} chunks. Calling LLM...")
        messages = build_prompt(question, chunks)
        answer   = generate_answer(messages)

        return {"answer": answer, "chunks": chunks}

    def query_with_trace(self, question: str, collection_name: str) -> dict:
        """
        Answer a question and include vector/BM25/RRF/rerank stages.
        """
        bm25 = self._load_bm25(collection_name)
        retriever = HybridRetriever(self.embedder, bm25)

        print("  Retrieving relevant chunks with trace...")
        trace = retriever.retrieve_with_trace(question, collection_name)
        chunks = trace["reranked"]

        print(f"  Retrieved {len(chunks)} chunks. Calling LLM...")
        messages = build_prompt(question, chunks)
        answer = generate_answer(messages)

        return {"answer": answer, "chunks": chunks, "trace": trace, "messages": messages}

    def list_repos(self) -> list[str]:
        return self.embedder.list_collections()

    def get_indexed_chunks(self, collection_name: str, limit: int = 50) -> list[dict]:
        """
        Return stored chunks for UI/demo inspection.
        """
        bm25 = self._load_bm25(collection_name)
        return bm25.chunks[:limit]

    # ── BM25 persistence ──────────────────────────────────────────────────────

    def _save_bm25(self, bm25: BM25Index, name: str):
        Path(BM25_CACHE_DIR).mkdir(exist_ok=True)
        path = Path(BM25_CACHE_DIR) / f"{name}.pkl"
        with open(path, "wb") as f:
            pickle.dump(bm25, f)

    def _load_bm25(self, name: str) -> BM25Index:
        if name in self._bm25_cache:
            return self._bm25_cache[name]
        path = Path(BM25_CACHE_DIR) / f"{name}.pkl"
        if not path.exists():
            raise FileNotFoundError(
                f"BM25 index for '{name}' not found. Run --index first."
            )
        with open(path, "rb") as f:
            bm25 = pickle.load(f)
        self._bm25_cache[name] = bm25
        return bm25


def _safe_name(name: str) -> str:
    """ChromaDB collection names must be alphanumeric + hyphens."""
    import re
    return re.sub(r"[^a-zA-Z0-9\-]", "-", name).lower()[:63]


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Codebase Q&A Bot")
    parser.add_argument("--index", action="store_true", help="Index a repo")
    parser.add_argument("--query", type=str,            help="Ask a question")
    parser.add_argument("--repo",  type=str,            help="Repo URL or local path (or collection name for --query)")
    parser.add_argument("--list",  action="store_true", help="List indexed repos")
    args = parser.parse_args()

    qa = CodebaseQA()

    if args.list:
        repos = qa.list_repos()
        print("Indexed repos:", repos if repos else "(none)")

    elif args.index:
        if not args.repo:
            print("Error: --index requires --repo <url or path>")
            return
        qa.index(args.repo)

    elif args.query:
        repos = qa.list_repos()
        if not repos:
            print("No repos indexed yet. Run: python pipeline.py --index --repo <url>")
            return

        # Use --repo as collection name if given, else pick the first
        collection = _safe_name(args.repo) if args.repo else repos[0]
        if collection not in repos:
            print(f"Collection '{collection}' not found. Available: {repos}")
            return

        result = qa.query(args.query, collection)

        print("\n" + "=" * 60)
        print("ANSWER")
        print("=" * 60)
        print(result["answer"])
        print("\nSOURCES:")
        for c in result["chunks"]:
            print(f"  • {c['file_path']} (lines {c['start_line']}–{c['end_line']})")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
