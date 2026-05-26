"""
indexer/chunker.py — Split code files into meaningful chunks.

WHY THIS IS THE MOST IMPORTANT FILE IN THE PROJECT:
  Naive approach: split every 1000 characters → terrible results.
  Why? Because "def authenticate" might be at char 999 and the actual
  logic is in the next chunk. The LLM never sees them together.

  This file uses Tree-sitter to parse the AST and extract:
    - Every function definition
    - Every class definition
    - Every method inside a class

  Each chunk = one logical unit of code + metadata:
    {
      "chunk_id":   "src/auth.py::authenticate::42",
      "content":    "def authenticate(user, password):\n    ...",
      "file_path":  "src/auth.py",
      "language":   "python",
      "start_line": 42,
      "end_line":   58,
      "chunk_type": "function",   # "function" | "class" | "fallback"
    }

  If Tree-sitter fails (unsupported language), we fall back to
  line-based chunking with overlap so context isn't lost.
"""

from pathlib import Path
from config import FALLBACK_CHUNK_LINES, CHUNK_OVERLAP_LINES

# Tree-sitter node types that represent a logical code block
FUNCTION_TYPES = {
    "function_definition",       # Python def
    "function_declaration",      # JS/TS function
    "arrow_function",            # JS arrow fn
    "method_definition",         # JS class method
    "method_declaration",        # Java/C# method
    "function_item",             # Rust fn
}

CLASS_TYPES = {
    "class_definition",          # Python class
    "class_declaration",         # JS/Java class
    "struct_item",               # Rust struct
    "impl_item",                 # Rust impl
}


def chunk_file(file: dict) -> list[dict]:
    """
    Main entry point. Takes a file dict from loader.py and returns chunks.

    Args:
        file: {"path": ..., "language": ..., "content": ...}

    Returns:
        list of chunk dicts (see module docstring for schema)
    """
    lang     = file["language"]
    content  = file["content"]
    path     = file["path"]

    # Try AST-based chunking first
    chunks = _try_ast_chunk(content, path, lang)

    # Fall back to line-based if AST fails or returns nothing
    if not chunks:
        chunks = _fallback_chunk(content, path, lang)

    return chunks


# ── AST chunking ──────────────────────────────────────────────────────────────

def _try_ast_chunk(content: str, path: str, lang: str) -> list[dict]:
    """Attempt Tree-sitter parse. Returns [] if library not available."""
    try:
        from tree_sitter import Language, Parser
        import tree_sitter_python as tspython
        import tree_sitter_javascript as tsjavascript
    except ImportError:
        return []   # Tree-sitter not installed; caller falls back

    # Map language label → tree-sitter language object
    lang_map = {
        "python":     Language(tspython.language()),
        "javascript": Language(tsjavascript.language()),
        "jsx":        Language(tsjavascript.language()),
        "typescript": Language(tsjavascript.language()),
        "tsx":        Language(tsjavascript.language()),
    }

    ts_lang = lang_map.get(lang)
    if ts_lang is None:
        return []   # unsupported language; caller falls back

    if hasattr(Parser, "set_language"):
        parser = Parser()
        parser.set_language(ts_lang)
    else:
        parser = Parser(ts_lang)
    tree = parser.parse(content.encode("utf-8"))

    lines  = content.splitlines()
    chunks = []
    _walk_ast(tree.root_node, lines, path, lang, chunks)
    return chunks


def _walk_ast(node, lines, path, lang, chunks):
    """Recursively walk the AST, extracting function/class nodes."""
    node_type = node.type

    if node_type in FUNCTION_TYPES or node_type in CLASS_TYPES:
        start = node.start_point[0]   # 0-indexed line
        end   = node.end_point[0]

        chunk_text = "\n".join(lines[start:end + 1])
        if len(chunk_text.strip()) < 20:  # skip trivial stubs
            return

        chunk_type = "function" if node_type in FUNCTION_TYPES else "class"

        # Try to extract the name for a readable chunk_id
        name = _extract_name(node) or f"block_{start}"

        chunks.append({
            "chunk_id":   f"{path}::{name}::{start + 1}",
            "content":    chunk_text,
            "file_path":  path,
            "language":   lang,
            "start_line": start + 1,   # 1-indexed for human readability
            "end_line":   end + 1,
            "chunk_type": chunk_type,
        })
        # Don't recurse into this node — we already captured the whole block
        return

    # Not a function/class — recurse into children
    for child in node.children:
        _walk_ast(child, lines, path, lang, chunks)


def _extract_name(node) -> str | None:
    """Pull the identifier name out of a function/class AST node."""
    for child in node.children:
        if child.type in ("identifier", "name", "property_identifier"):
            return child.text.decode("utf-8") if child.text else None
    return None


# ── Fallback: line-based chunking ─────────────────────────────────────────────

def _fallback_chunk(content: str, path: str, lang: str) -> list[dict]:
    """
    Split file into overlapping windows of FALLBACK_CHUNK_LINES lines.

    Used when Tree-sitter is unavailable or the language isn't supported.
    Overlap ensures no important context is cut exactly at a boundary.
    """
    lines  = content.splitlines()
    step   = FALLBACK_CHUNK_LINES - CHUNK_OVERLAP_LINES
    chunks = []

    for i in range(0, len(lines), step):
        window = lines[i : i + FALLBACK_CHUNK_LINES]
        text   = "\n".join(window).strip()
        if not text:
            continue

        chunks.append({
            "chunk_id":   f"{path}::lines_{i + 1}_{i + len(window)}",
            "content":    text,
            "file_path":  path,
            "language":   lang,
            "start_line": i + 1,
            "end_line":   i + len(window),
            "chunk_type": "fallback",
        })

    return chunks
