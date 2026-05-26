"""
test_setup.py — Run this before anything else.
Tests each component independently so you know exactly what's broken.

Run with:
  python test_setup.py
"""

import sys
import argparse
import os
from pathlib import Path

Path(".cache/huggingface").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(Path(".cache/huggingface").resolve()))

def header(title):
    print(f"\n{'='*50}")
    print(f"  {title}")
    print(f"{'='*50}")

def ok(msg):    print(f"  ✅ {msg}")
def fail(msg):  print(f"  ❌ {msg}")
def info(msg):  print(f"  ℹ  {msg}")


parser = argparse.ArgumentParser(description="Validate local and network setup.")
parser.add_argument(
    "--with-network",
    action="store_true",
    help="Run tests that require internet/API access (embedding download + Groq call).",
)
args = parser.parse_args()

# ─────────────────────────────────────────────────────
# TEST 1: Imports
# ─────────────────────────────────────────────────────
header("TEST 1: Package imports")

packages = {
    "chromadb":              "chromadb",
    "sentence_transformers": "sentence-transformers",
    "rank_bm25":             "rank-bm25",
    "groq":                  "groq",
    "git":                   "gitpython",
    "streamlit":             "streamlit",
    "tqdm":                  "tqdm",
}

all_ok = True
for module, pip_name in packages.items():
    try:
        __import__(module)
        ok(module)
    except ImportError:
        fail(f"{module}  →  fix: pip install {pip_name}")
        all_ok = False

if not all_ok:
    print("\n  Run: pip install -r requirements.txt  then re-run this script.")
    sys.exit(1)

# ─────────────────────────────────────────────────────
# TEST 2: Config / API key
# ─────────────────────────────────────────────────────
header("TEST 2: Config & API key")

try:
    import config
    ok("config.py loaded")

    if config.LLM_PROVIDER == "groq":
        if config.GROQ_API_KEY in ("your-groq-key-here", "", None) and args.with_network:
            fail("GROQ_API_KEY not set in .env/config.py")
            sys.exit(1)
        if config.GROQ_API_KEY:
            ok(f"GROQ_API_KEY found (ends with ...{config.GROQ_API_KEY[-4:]})")
        else:
            info("GROQ_API_KEY not set; okay for offline setup test")
    elif config.LLM_PROVIDER == "anthropic":
        if config.ANTHROPIC_API_KEY in ("your-key-here", "", None):
            fail("ANTHROPIC_API_KEY not set in config.py/.env")
            sys.exit(1)
        ok(f"ANTHROPIC_API_KEY found (ends with ...{config.ANTHROPIC_API_KEY[-4:]})")
    elif config.LLM_PROVIDER == "openai":
        if config.OPENAI_API_KEY in ("", None):
            fail("OPENAI_API_KEY not set in config.py/.env")
            sys.exit(1)
        ok(f"OPENAI_API_KEY found (ends with ...{config.OPENAI_API_KEY[-4:]})")
    else:
        fail(f"Unknown LLM_PROVIDER in config.py: {config.LLM_PROVIDER}")
        sys.exit(1)

    info(f"LLM model : {config.LLM_MODEL}")
    info(f"Embed model: {config.EMBEDDING_MODEL}")
except Exception as e:
    fail(f"config.py error: {e}")
    sys.exit(1)

# ─────────────────────────────────────────────────────
# TEST 3: Embedding model
# ─────────────────────────────────────────────────────
header("TEST 3: Embedding model (downloads ~90MB on first run)")

model = None
if args.with_network:
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(config.EMBEDDING_MODEL)
        vec = model.encode(["def authenticate(user, password): pass"])
        ok(f"Embedding works — vector size: {len(vec[0])}")
    except Exception as e:
        fail(f"Embedding failed: {e}")
        sys.exit(1)
else:
    info("Skipped (network disabled). Re-run with: python test_setup.py --with-network")

# ─────────────────────────────────────────────────────
# TEST 4: ChromaDB
# ─────────────────────────────────────────────────────
header("TEST 4: ChromaDB (local vector store)")

if not args.with_network:
    info("Skipped (network disabled). Re-run with: python test_setup.py --with-network")
else:
    try:
        import chromadb, shutil
        TEST_DIR = "./chroma_test_tmp"
        client = chromadb.PersistentClient(path=TEST_DIR)
        col = client.get_or_create_collection("test")
        col.upsert(
            ids=["1"],
            documents=["def login(user): pass"],
            embeddings=model.encode(["def login(user): pass"]).tolist(),
            metadatas=[{"file_path": "auth.py", "start_line": 1, "end_line": 2,
                        "language": "python", "chunk_type": "function"}],
        )
        results = col.query(
            query_embeddings=model.encode(["authentication function"]).tolist(),
            n_results=1,
        )
        assert results["documents"][0][0] == "def login(user): pass"
        ok("ChromaDB insert + query works")
        shutil.rmtree(TEST_DIR)   # cleanup
    except Exception as e:
        fail(f"ChromaDB failed: {e}")

# ─────────────────────────────────────────────────────
# TEST 5: BM25
# ─────────────────────────────────────────────────────
header("TEST 5: BM25 keyword search")

try:
    from retriever.bm25_search import BM25Index
    dummy_chunks = [
        {"content": "def authenticate(user, password): pass",
         "file_path": "auth.py", "start_line": 1, "end_line": 1,
         "language": "python", "chunk_type": "function"},
        {"content": "def render_homepage(): return template",
         "file_path": "views.py", "start_line": 10, "end_line": 10,
         "language": "python", "chunk_type": "function"},
    ]
    idx = BM25Index(dummy_chunks)
    results = idx.search("authenticate password")
    assert results[0]["file_path"] == "auth.py", "Wrong result returned"
    ok(f"BM25 returned correct chunk: {results[0]['file_path']}")
except Exception as e:
    fail(f"BM25 failed: {e}")

# ─────────────────────────────────────────────────────
# TEST 6: Groq API
# ─────────────────────────────────────────────────────
header("TEST 6: Groq API (real network call)")

if args.with_network:
    try:
        from groq import Groq
        client = Groq(api_key=config.GROQ_API_KEY)
        resp = client.chat.completions.create(
            model=config.LLM_MODEL,
            max_tokens=30,
            messages=[{"role": "user", "content": "Reply with exactly: GROQ_OK"}],
        )
        reply = resp.choices[0].message.content.strip()
        ok(f"Groq responded: '{reply}'")
    except Exception as e:
        fail(f"Groq API call failed: {e}")
        info("Check your GROQ_API_KEY and that 'groq' is installed")
else:
    info("Skipped (network disabled). Re-run with: python test_setup.py --with-network")

# ─────────────────────────────────────────────────────
# TEST 7: Chunker on real code
# ─────────────────────────────────────────────────────
header("TEST 7: Chunker on sample Python code")

try:
    from indexer.chunker import chunk_file
    sample = {
        "path": "sample.py",
        "language": "python",
        "content": """\
def add(a, b):
    return a + b

class Calculator:
    def multiply(self, a, b):
        return a * b

    def divide(self, a, b):
        if b == 0:
            raise ValueError("Cannot divide by zero")
        return a / b
""",
    }
    chunks = chunk_file(sample)
    ok(f"Chunker produced {len(chunks)} chunks from sample code")
    for c in chunks:
        info(f"  chunk: {c['chunk_id']}  ({c['chunk_type']})")
except Exception as e:
    fail(f"Chunker failed: {e}")

# ─────────────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────────────
print(f"\n{'='*50}")
print("  All tests done. Fix any ❌ above before running the bot.")
print(f"{'='*50}\n")
