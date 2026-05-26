"""
generator/prompt_builder.py — Build the LLM prompt from retrieved chunks.

WHY PROMPT STRUCTURE MATTERS:
  The LLM has no idea about your codebase. We give it context by
  injecting the retrieved code chunks directly into the prompt.

  The prompt has 3 parts:
    1. System prompt  — tells the LLM its role and how to respond
    2. Context        — the retrieved code chunks with file citations
    3. User question  — what the user actually asked

  We also tell the LLM to ONLY use the provided context and to
  always cite file paths. This prevents hallucination — the LLM
  can't invent code that doesn't exist in the repo.
"""

SYSTEM_PROMPT = """You are an expert code assistant helping developers understand a codebase.

You will be given relevant code snippets retrieved from the codebase, along with a question.

Rules:
1. Answer ONLY based on the provided code snippets. Do not invent code.
2. Always cite the exact file path and line number when referencing code.
3. If the answer isn't in the provided snippets, say so clearly.
4. Be concise but complete. Show relevant code inline if it helps.
5. Format file citations as: `file_path` (lines X–Y)
"""


def build_prompt(query: str, chunks: list[dict]) -> list[dict]:
    """
    Build the messages list for the LLM API call.

    Returns:
        [
          {"role": "user", "content": "<context>\n...\n</context>\n\nQuestion: ..."}
        ]
    """
    context_parts = []

    for i, chunk in enumerate(chunks, 1):
        header = (
            f"[Snippet {i}] "
            f"`{chunk['file_path']}` "
            f"(lines {chunk['start_line']}–{chunk['end_line']}, "
            f"{chunk['language']})"
        )
        context_parts.append(f"{header}\n```{chunk['language']}\n{chunk['content']}\n```")

    context_block = "\n\n".join(context_parts)

    user_message = f"<context>\n{context_block}\n</context>\n\nQuestion: {query}"

    return [{"role": "user", "content": user_message}]
