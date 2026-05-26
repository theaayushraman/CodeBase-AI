# CodeBase AI

CodeBase AI is a retrieval-augmented Q&A system for source code. Paste a GitHub repository URL, index the project, and ask natural-language questions with cited answers from the actual files and line ranges.

The project is built as an end-to-end demo of a production-style code understanding pipeline: repository ingestion, code chunking, vector search, BM25 keyword search, reciprocal rank fusion, reranking, prompt construction, and LLM answer generation.

## What It Does

- Clones or reads a repository from a local path.
- Filters source files, including Python, JavaScript, TypeScript, HTML, CSS, and other common languages.
- Splits files into meaningful chunks using Tree-sitter where possible.
- Stores chunk embeddings in ChromaDB.
- Builds a BM25 index for exact keyword search.
- Combines semantic and keyword retrieval using reciprocal rank fusion.
- Reranks candidate chunks before sending context to the LLM.
- Generates answers with file and line citations.
- Provides a Streamlit demo UI with setup, question answering, retrieval trace, and extracted chunk inspection.

## Architecture

```text
repo URL/local path
  -> indexer/loader.py        clone/read repo and collect supported files
  -> indexer/chunker.py       create code-aware chunks with metadata
  -> indexer/embedder.py      embed chunks and persist them in ChromaDB
  -> retriever/bm25_search.py build keyword index
  -> retriever/hybrid.py      vector search + BM25 + RRF + rerank
  -> generator/prompt_builder.py
  -> generator/llm.py         call Groq, OpenAI, or Anthropic
  -> app.py / pipeline.py     UI and CLI entrypoints
```

## Demo UI

Run the interactive webpage:

```bash
streamlit run app.py
```

The UI has three sections:

- `Setup`: paste a GitHub URL or local path, index it, and inspect extracted chunks.
- `Questions`: ask questions, view the answer, source chunks, and retrieval trace.
- `How it works`: see the full retrieval pipeline and sample chunks from the indexed collection.

For fast demos, the UI uses local hashing embeddings and a lexical reranker by default. Groq is still used for the final answer when `GROQ_API_KEY` is present.

## CLI Demo

Run the offline end-to-end demo:

```bash
python3 demo.py
```

This creates a tiny sample Git repository in `demo_workspace/`, indexes it, prints extracted chunks, shows vector/BM25/RRF/reranking stages, builds the final prompt, and prints a cited demo answer.

## Setup

Create a virtual environment if desired, then install dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Create a `.env` file:

```bash
GROQ_API_KEY=your_groq_api_key
LLM_PROVIDER=groq
LLM_MODEL=llama-3.1-8b-instant
LLM_MAX_TOKENS=700
```

The default Groq model is `llama-3.1-8b-instant`, which is the cheapest production text model listed in the Groq model table at the time this project was configured.

## CLI Usage

Index a repository:

```bash
CODEBASEAI_FORCE_LOCAL_EMBEDDINGS=1 CODEBASEAI_FORCE_LEXICAL_RERANKER=1 \
python3 pipeline.py --index --repo https://github.com/user/repo
```

Ask a question:

```bash
CODEBASEAI_FORCE_LOCAL_EMBEDDINGS=1 CODEBASEAI_FORCE_LEXICAL_RERANKER=1 \
python3 pipeline.py --query "Where is authentication handled?" --repo repo-name
```

List indexed collections:

```bash
python3 pipeline.py --list
```

## Testing

Run local setup checks:

```bash
python3 test_setup.py
```

Run network/API checks:

```bash
python3 test_setup.py --with-network
```

## Important Directories

- `chroma_store/`: local ChromaDB persistence.
- `bm25_cache/`: pickled BM25 indexes.
- `repos/`: cloned GitHub repositories.
- `demo_workspace/`: generated demo repository.

These are runtime artifacts and should not be committed.

## Security Notes

- Do not commit `.env` or API keys.
- `config.py` reads secrets from environment variables.
- Generated repositories and vector indexes can contain third-party code, so they are intentionally ignored.

## Project Status

This is a working demo project intended to make the retrieval pipeline visible and easy to explain. The local embedding and lexical reranker fallbacks make demos reliable without downloading Hugging Face models. For higher answer quality in production, use the configured SentenceTransformer embedding model and cross-encoder reranker.
