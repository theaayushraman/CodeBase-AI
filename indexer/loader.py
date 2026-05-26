"""
indexer/loader.py — Clone a GitHub repo and walk its files.

What this does:
  1. Accepts a GitHub URL or a local folder path
  2. Clones into ./repos/<repo-name>/ if it's a URL
  3. Walks every file, filtering by extension and skipping noise dirs
  4. Returns a list of dicts: {path, language, content}

Why it matters:
  This is the data ingestion layer. Garbage in = garbage out.
  Filtering properly here means the vector DB only holds useful code.
"""

import os
from pathlib import Path
from git import Repo
from tqdm import tqdm

from config import SUPPORTED_EXTENSIONS, SKIP_DIRS, REPOS_DIR

# Map file extension → language label (used as metadata in ChromaDB)
EXT_TO_LANG = {
    ".py": "python",      ".js": "javascript",  ".ts": "typescript",
    ".tsx": "tsx",        ".jsx": "jsx",         ".java": "java",
    ".go": "go",          ".rs": "rust",         ".cpp": "cpp",
    ".c": "c",            ".cs": "csharp",       ".rb": "ruby",
    ".php": "php",        ".swift": "swift",     ".kt": "kotlin",
    ".html": "html",      ".css": "css",
}


def load_repo(source: str) -> tuple[str, list[dict]]:
    """
    Main entry point.

    Args:
        source: GitHub URL (https://...) or local directory path

    Returns:
        (repo_name, files)
        files = [{"path": "src/auth.py", "language": "python", "content": "..."}, ...]
    """
    if source.startswith("http"):
        repo_path, repo_name = _clone_repo(source)
    else:
        repo_path = Path(source).resolve()
        repo_name = repo_path.name

    files = _walk_files(repo_path)
    print(f"  Loaded {len(files)} files from '{repo_name}'")
    return repo_name, files


def _clone_repo(url: str) -> tuple[Path, str]:
    """Clone the GitHub repo locally (skips if already cloned)."""
    repo_name = url.rstrip("/").split("/")[-1].replace(".git", "")
    dest = Path(REPOS_DIR) / repo_name

    if dest.exists():
        print(f"  Repo already cloned at {dest}, skipping clone.")
    else:
        print(f"  Cloning {url} → {dest} ...")
        dest.mkdir(parents=True, exist_ok=True)
        Repo.clone_from(url, dest)

    return dest, repo_name


def _walk_files(repo_path: Path) -> list[dict]:
    """
    Walk every file in the repo.
    Skip SKIP_DIRS, skip unsupported extensions, skip huge files (>200KB).
    """
    files = []

    for root, dirs, filenames in os.walk(repo_path):
        # Mutate dirs in-place so os.walk skips them entirely
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]

        for fname in tqdm(filenames, desc=f"  Scanning {Path(root).name}", leave=False):
            ext = Path(fname).suffix.lower()
            if ext not in SUPPORTED_EXTENSIONS:
                continue

            full_path = Path(root) / fname
            if full_path.stat().st_size > 200_000:   # skip minified / generated files
                continue

            try:
                content = full_path.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue

            # Store path relative to repo root (cleaner in citations)
            rel_path = str(full_path.relative_to(repo_path))

            files.append({
                "path":     rel_path,
                "language": EXT_TO_LANG.get(ext, "unknown"),
                "content":  content,
            })

    return files
