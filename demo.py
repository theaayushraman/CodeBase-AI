"""
End-to-end demo for Codebase AI.

Run:
  python3 demo.py

The demo creates a tiny local Git repo, chunks it, indexes it in ChromaDB,
runs vector search + BM25 + RRF + reranking, builds the LLM prompt, and prints
a local demo answer with citations. It is designed to work without network
access or API keys.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import textwrap
from pathlib import Path

os.environ.setdefault("CODEBASEAI_FORCE_LOCAL_EMBEDDINGS", "1")
os.environ.setdefault("CODEBASEAI_FORCE_LEXICAL_RERANKER", "1")

from generator.prompt_builder import build_prompt
from indexer.chunker import chunk_file
from indexer.embedder import Embedder
from indexer.loader import load_repo
from pipeline import _safe_name
from retriever.bm25_search import BM25Index
from retriever.hybrid import HybridRetriever


DEMO_ROOT = Path("demo_workspace")
DEMO_REPO = DEMO_ROOT / "taskflow_service"
QUESTION = "How does login verify password and create access token?"


FILES = {
    "src/auth.py": """
        import hashlib
        import secrets
        from dataclasses import dataclass


        @dataclass
        class User:
            id: int
            email: str
            password_hash: str


        def hash_password(password: str, salt: str) -> str:
            digest = hashlib.sha256(f"{salt}:{password}".encode("utf-8")).hexdigest()
            return f"{salt}${digest}"


        def verify_password(password: str, stored_hash: str) -> bool:
            salt, expected = stored_hash.split("$", 1)
            candidate = hashlib.sha256(f"{salt}:{password}".encode("utf-8")).hexdigest()
            return secrets.compare_digest(candidate, expected)


        def create_access_token(user: User, token_store) -> str:
            token = secrets.token_urlsafe(32)
            token_store.save(token=token, user_id=user.id, scopes=["tasks:read", "tasks:write"])
            return token
    """,
    "src/api.py": """
        from src.auth import create_access_token, verify_password


        def login(request, user_repository, token_store):
            user = user_repository.find_by_email(request.json["email"])
            if user is None:
                return {"status": 401, "body": {"error": "invalid credentials"}}

            if not verify_password(request.json["password"], user.password_hash):
                return {"status": 401, "body": {"error": "invalid credentials"}}

            token = create_access_token(user, token_store)
            return {"status": 200, "body": {"access_token": token, "token_type": "bearer"}}


        def require_user(request, token_store):
            auth_header = request.headers.get("Authorization", "")
            scheme, _, token = auth_header.partition(" ")
            if scheme.lower() != "bearer" or not token_store.exists(token):
                return None
            return token_store.user_for_token(token)
    """,
    "src/tasks.py": """
        def list_tasks(current_user, task_repository):
            return task_repository.find_for_user(current_user.id)


        def create_task(current_user, task_repository, title: str):
            task = {"owner_id": current_user.id, "title": title, "completed": False}
            return task_repository.insert(task)
    """,
    "src/tokens.py": """
        class InMemoryTokenStore:
            def __init__(self):
                self._tokens = {}

            def save(self, token: str, user_id: int, scopes: list[str]):
                self._tokens[token] = {"user_id": user_id, "scopes": scopes}

            def exists(self, token: str) -> bool:
                return token in self._tokens

            def user_for_token(self, token: str):
                return self._tokens[token]["user_id"]
    """,
    "README.md": """
        # Taskflow Service

        Small task API used as the Codebase AI retrieval demo.
    """,
}


def main():
    _section("1. Create sample Git repo")
    repo_path = _ensure_demo_repo()
    print(f"Repo: {repo_path.resolve()}")

    _section("2. Load repo files")
    repo_name, files = load_repo(str(repo_path))
    print(f"Repo name: {repo_name}")
    print(f"Loaded files: {[file['path'] for file in files]}")

    _section("3. Chunk files")
    chunks = []
    for file in files:
        chunks.extend(chunk_file(file))
    _print_chunks(chunks)

    _section("4. Embed chunks and store in ChromaDB")
    collection_name = _safe_name(f"{repo_name}-demo")
    embedder = Embedder()
    _delete_collection_if_exists(embedder, collection_name)
    embedder.index_chunks(chunks, collection_name)
    print(f"Embedding backend: {embedder.embedding_backend}")
    print(f"Collection: {collection_name}")

    _section("5. Build BM25 index")
    bm25 = BM25Index(chunks)

    _section("6. Retrieve, fuse, and rerank")
    retriever = HybridRetriever(embedder, bm25)
    trace = retriever.retrieve_with_trace(QUESTION, collection_name)
    print(f"Question: {QUESTION}")
    _print_ranked("Vector search", trace["vector"], "score")
    _print_ranked("BM25 search", trace["bm25"], "score")
    _print_ranked("RRF fused", trace["fused"], "rrf_score")
    _print_ranked("Reranked", trace["reranked"], "rerank_score")

    _section("7. Build final prompt")
    messages = build_prompt(QUESTION, trace["reranked"])
    prompt = messages[0]["content"]
    print(prompt[:1800])
    if len(prompt) > 1800:
        print("\n... prompt truncated for display ...")

    _section("8. Demo answer")
    print(_local_demo_answer(trace["reranked"]))


def _ensure_demo_repo() -> Path:
    if DEMO_REPO.exists():
        shutil.rmtree(DEMO_REPO)
    DEMO_REPO.mkdir(parents=True)

    for relative_path, content in FILES.items():
        destination = DEMO_REPO / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(textwrap.dedent(content).strip() + "\n", encoding="utf-8")

    _run_git(["init"], DEMO_REPO)
    _run_git(["config", "user.email", "demo@example.com"], DEMO_REPO)
    _run_git(["config", "user.name", "Codebase AI Demo"], DEMO_REPO)
    _run_git(["add", "."], DEMO_REPO)
    _run_git(["commit", "-m", "Create taskflow demo service"], DEMO_REPO)
    return DEMO_REPO


def _run_git(args: list[str], cwd: Path):
    try:
        subprocess.run(
            ["git", *args],
            cwd=cwd,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except FileNotFoundError:
        pass


def _delete_collection_if_exists(embedder: Embedder, collection_name: str):
    try:
        embedder.client.delete_collection(collection_name)
    except Exception:
        pass


def _print_chunks(chunks: list[dict]):
    print(f"Chunks: {len(chunks)}")
    for chunk in chunks:
        print(
            f"- {chunk['chunk_id']} | {chunk['chunk_type']} | "
            f"{chunk['file_path']}:{chunk['start_line']}-{chunk['end_line']}"
        )


def _print_ranked(title: str, rows: list[dict], score_key: str):
    print(f"\n{title}")
    for index, row in enumerate(rows[:5], 1):
        score = row.get(score_key, 0.0)
        method = f" ({row['rerank_method']})" if row.get("rerank_method") else ""
        print(
            f"{index}. {row['file_path']}:{row['start_line']}-{row['end_line']} "
            f"{score_key}={score:.4f}{method}"
        )


def _local_demo_answer(chunks: list[dict]) -> str:
    citations = [
        f"{chunk['file_path']} (lines {chunk['start_line']}-{chunk['end_line']})"
        for chunk in chunks[:3]
    ]
    return "\n".join(
        [
            "Authentication is handled by the login flow in src/api.py.",
            "It looks up the user by email, rejects missing users, verifies the password with verify_password, then creates a bearer access token with create_access_token.",
            "The token is saved with read/write task scopes, and later requests are authorized by reading the Authorization header in require_user.",
            "",
            "Citations:",
            *[f"- {citation}" for citation in citations],
        ]
    )


def _section(title: str):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


if __name__ == "__main__":
    main()
