"""
config.py — Central place for all settings.
Change values here; nothing else needs touching.
"""

import os
from dotenv import load_dotenv

load_dotenv()  # reads from a .env file if present

# ── API Keys ──────────────────────────────────────────────
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "your-key-here")
OPENAI_API_KEY    = os.getenv("OPENAI_API_KEY", "")      # optional fallback

# ── LLM settings ──────────────────────────────────────────

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq")
LLM_MODEL    = os.getenv("LLM_MODEL", "llama-3.1-8b-instant")
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "700"))
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# ── Embedding settings ─────────────────────────────────────
# Free, runs locally — no API key needed
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ── Chunking settings ──────────────────────────────────────
# If Tree-sitter parse fails, fall back to splitting every N lines
FALLBACK_CHUNK_LINES = 40
CHUNK_OVERLAP_LINES  = 5       # overlap so context isn't lost at boundaries

# ── Retrieval settings ─────────────────────────────────────
TOP_K_VECTOR   = 20    # candidates from vector search
TOP_K_BM25     = 20    # candidates from BM25 keyword search
TOP_K_RERANK   = 5     # final chunks sent to LLM after reranking

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# ── Storage ────────────────────────────────────────────────
CHROMA_DB_DIR  = "./chroma_store"   # where ChromaDB persists on disk
REPOS_DIR      = "./repos"          # where cloned repos live

# ── File filters ───────────────────────────────────────────
# Only index files with these extensions
SUPPORTED_EXTENSIONS = {
    ".py", ".js", ".ts", ".tsx", ".jsx",
    ".java", ".go", ".rs", ".cpp", ".c",
    ".cs", ".rb", ".php", ".swift", ".kt",
    ".html", ".css"
}

# Skip these folders entirely (they add noise, not signal)
SKIP_DIRS = {
    "node_modules", ".git", "__pycache__", ".venv",
    "venv", "dist", "build", ".next", "vendor"
}
