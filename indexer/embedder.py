"""
indexer/embedder.py — Convert chunks to vectors and store in ChromaDB.

What embeddings are:
  A sentence like "def authenticate(user, password)" gets converted into
  a list of 384 numbers, e.g. [0.21, -0.04, 0.87, ...].
  Similar code → similar numbers → close together in vector space.

  So when someone asks "how does login work?", its embedding will be
  close to "def authenticate" even though the words don't match.
  That's the core superpower of semantic search.

What ChromaDB is:
  A vector database that stores:
    - The embedding (384 numbers)
    - The original text (so we can show it to the user)
    - Metadata (file path, language, line numbers)

  It lives on disk at CHROMA_DB_DIR so you only embed once.
  Each repo gets its own "collection" (like a table).

Usage:
  embedder = Embedder()
  embedder.index_chunks(chunks, collection_name="my-repo")
  results = embedder.search("where is authentication?", collection_name="my-repo")
"""

import chromadb
from chromadb.config import Settings
from tqdm import tqdm
import hashlib
import math
import os
import re

from config import CHROMA_DB_DIR, EMBEDDING_MODEL, TOP_K_VECTOR

# Batch size for embedding (larger = faster but more RAM)
EMBED_BATCH = 64


class Embedder:
    def __init__(self):
        print(f"  Loading embedding model: {EMBEDDING_MODEL}")
        if os.getenv("CODEBASEAI_FORCE_LOCAL_EMBEDDINGS") == "1":
            print("  Using local hashing embeddings for demo/offline mode")
            self.model = _LocalHashEmbeddingModel()
            self.embedding_backend = "local-hash"
        else:
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(EMBEDDING_MODEL)
                self.embedding_backend = "sentence-transformers"
            except Exception as e:
                print(f"  Embedding model unavailable ({e})")
                print("  Using local hashing embeddings for demo/offline mode")
                self.model = _LocalHashEmbeddingModel()
                self.embedding_backend = "local-hash"
        self.client = chromadb.PersistentClient(
            path=CHROMA_DB_DIR,
            settings=Settings(anonymized_telemetry=False),
        )

    # ── Indexing ──────────────────────────────────────────────────────────────

    def index_chunks(self, chunks: list[dict], collection_name: str):
        """
        Embed all chunks and store them in ChromaDB.

        ChromaDB stores 4 things per chunk:
          ids        → unique string ID (chunk_id)
          documents  → the raw text (shown in answers)
          embeddings → the vector (used for search)
          metadatas  → file_path, language, start_line, end_line, chunk_type
        """
        collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}  # cosine similarity for code
        )

        # Process in batches so large repos don't OOM
        for i in tqdm(range(0, len(chunks), EMBED_BATCH), desc="  Embedding chunks"):
            batch = chunks[i : i + EMBED_BATCH]

            texts      = [c["content"]  for c in batch]
            ids        = [c["chunk_id"] for c in batch]
            metadatas  = [
                {
                    "file_path":  c["file_path"],
                    "language":   c["language"],
                    "start_line": c["start_line"],
                    "end_line":   c["end_line"],
                    "chunk_type": c["chunk_type"],
                }
                for c in batch
            ]

            embeddings = _to_list(self.model.encode(texts, show_progress_bar=False))

            # upsert = insert or update (safe to re-run)
            collection.upsert(
                ids=ids,
                documents=texts,
                embeddings=embeddings,
                metadatas=metadatas,
            )

        count = collection.count()
        print(f"  ChromaDB now has {count} chunks in collection '{collection_name}'")

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def search(self, query: str, collection_name: str, top_k: int = TOP_K_VECTOR) -> list[dict]:
        """
        Semantic search: find the top_k chunks most similar to the query.

        Returns:
          List of result dicts:
          {
            "content":    "def authenticate(user, password): ...",
            "file_path":  "src/auth.py",
            "start_line": 42,
            "end_line":   58,
            "language":   "python",
            "score":      0.87,        # cosine similarity (higher = better)
          }
        """
        collection = self.client.get_collection(collection_name)

        query_embedding = _to_list(self.model.encode([query]))

        results = collection.query(
            query_embeddings=query_embedding,
            n_results=min(top_k, collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        # Unpack ChromaDB's nested list format
        chunks = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            chunks.append({
                "content":    doc,
                "file_path":  meta["file_path"],
                "start_line": meta["start_line"],
                "end_line":   meta["end_line"],
                "language":   meta["language"],
                "chunk_type": meta.get("chunk_type", "unknown"),
                "score":      1 - dist,   # ChromaDB returns distance; convert to similarity
            })

        return chunks

    def list_collections(self) -> list[str]:
        return [c.name for c in self.client.list_collections()]

    def collection_exists(self, name: str) -> bool:
        return name in self.list_collections()


def _to_list(vectors):
    return vectors.tolist() if hasattr(vectors, "tolist") else vectors


class _LocalHashEmbeddingModel:
    """Small deterministic embedding fallback for offline demos and tests."""

    def __init__(self, dimensions: int = 256):
        self.dimensions = dimensions

    def encode(self, texts, show_progress_bar: bool = False):
        return [self._encode_one(text) for text in texts]

    def _encode_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in _tokenize(text):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[bucket] += sign

        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return vector
        return [value / norm for value in vector]


def _tokenize(text: str) -> list[str]:
    return [token for token in re.split(r"[^a-zA-Z0-9]+", text.lower()) if token]
