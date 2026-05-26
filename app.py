"""
app.py - Streamlit demo UI for Codebase AI.

Run with:
  streamlit run app.py
"""

import os

os.environ.setdefault("CODEBASEAI_FORCE_LOCAL_EMBEDDINGS", "1")
os.environ.setdefault("CODEBASEAI_FORCE_LEXICAL_RERANKER", "1")

import streamlit as st

from config import LLM_MODEL, LLM_PROVIDER
from pipeline import CodebaseQA


st.set_page_config(
    page_title="Codebase AI Demo",
    layout="wide",
    initial_sidebar_state="collapsed",
)


CSS = """
<style>
  :root {
    --ink: #111827;
    --muted: #4b5b73;
    --line: #cfd8e6;
    --panel: #ffffff;
    --panel-soft: #f4f7fb;
    --blue: #245fd6;
    --cyan: #067d91;
    --green: #087f5b;
    --amber: #925a06;
    --red: #a83f3f;
  }
  .stApp {
    background:
      linear-gradient(180deg, #f8fbff 0%, #edf3f9 100%),
      repeating-linear-gradient(90deg, rgba(36,95,214,0.06) 0 1px, transparent 1px 88px);
    color: var(--ink) !important;
  }
  .block-container {
    max-width: 1220px;
    padding-top: 34px;
    padding-bottom: 56px;
  }
  .stMarkdown, .stMarkdown p, .stMarkdown li, .stMarkdown span,
  [data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] p,
  h1, h2, h3, h4, h5, h6, label, .stRadio label, .stCheckbox label {
    color: var(--ink) !important;
  }
  [data-testid="stCaptionContainer"], .stCaptionContainer, small {
    color: var(--muted) !important;
  }
  h1, h2, h3 {
    letter-spacing: 0;
    color: var(--ink) !important;
  }
  .stTextInput input, .stTextArea textarea, .stSelectbox div[data-baseweb="select"] > div {
    background: #ffffff !important;
    border-color: #b8c4d6 !important;
    color: var(--ink) !important;
  }
  .stTextInput input::placeholder, .stTextArea textarea::placeholder {
    color: #6f7d92 !important;
    opacity: 1 !important;
  }
  .stButton button {
    border-radius: 7px !important;
    border: 1px solid #b7c2d2 !important;
    color: var(--ink) !important;
    background: #ffffff !important;
    font-weight: 700 !important;
  }
  .stButton button[kind="primary"] {
    border-color: var(--blue) !important;
    background: var(--blue) !important;
    color: #ffffff !important;
  }
  [data-testid="stExpander"] {
    background: rgba(255,255,255,0.92) !important;
    border: 1px solid var(--line) !important;
    border-radius: 8px !important;
  }
  [data-testid="stExpander"] summary, [data-testid="stExpander"] summary p {
    color: var(--ink) !important;
    font-weight: 700 !important;
  }
  pre, code {
    color: #102033 !important;
    background: #eef3f8 !important;
  }
  .hero {
    border-bottom: 1px solid var(--line);
    padding: 0 0 22px;
    margin-bottom: 22px;
  }
  .eyebrow {
    color: var(--cyan);
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 0;
    text-transform: uppercase;
    margin-bottom: 6px;
  }
  .hero h1 {
    font-size: 42px;
    line-height: 1.05;
    margin: 0 0 8px;
  }
  .hero p {
    color: var(--muted) !important;
    font-size: 16px;
    max-width: 760px;
    margin: 0;
  }
  .status-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
    margin: 18px 0 8px;
  }
  .stat {
    background: rgba(255,255,255,0.94);
    border: 1px solid var(--line);
    border-radius: 8px;
    padding: 12px 14px;
  }
  .stat span {
    display: block;
    color: var(--muted) !important;
    font-size: 11px;
    font-weight: 800;
    text-transform: uppercase;
  }
  .stat strong {
    display: block;
    color: var(--ink) !important;
    font-size: 18px;
    margin-top: 4px;
  }
  .panel {
    background: rgba(255,255,255,0.96);
    border: 1px solid var(--line);
    border-radius: 8px;
    padding: 20px;
    box-shadow: 0 20px 48px rgba(31, 51, 86, 0.08);
  }
  .step-row {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 8px;
    margin-top: 12px;
  }
  .step {
    border: 1px solid var(--line);
    border-radius: 8px;
    padding: 10px;
    background: var(--panel-soft);
    min-height: 82px;
  }
  .step b {
    display: block;
    font-size: 13px;
    margin-bottom: 5px;
  }
  .step span {
    color: var(--muted) !important;
    font-size: 12px;
    line-height: 1.35;
  }
  .locked {
    background: #fff8ed;
    border: 1px solid #efd4aa;
    color: #765217;
    padding: 13px 14px;
    border-radius: 8px;
  }
  .chunk-meta {
    color: var(--muted);
    font-size: 12px;
    margin-top: -4px;
    margin-bottom: 8px;
  }
  @media (max-width: 820px) {
    .hero h1 { font-size: 32px; }
    .status-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .step-row { grid-template-columns: 1fr; }
  }
</style>
"""


@st.cache_resource
def get_qa():
    return CodebaseQA()


def init_state():
    st.session_state.setdefault("view", "Setup")
    st.session_state.setdefault("selected_repo", None)
    st.session_state.setdefault("last_answer", None)
    st.session_state.setdefault("last_question", "")
    st.session_state.setdefault("last_index_summary", None)


def main():
    st.markdown(CSS, unsafe_allow_html=True)
    init_state()
    qa = get_qa()
    repos = qa.list_repos()

    if st.session_state.selected_repo not in repos:
        st.session_state.selected_repo = repos[0] if repos else None

    render_header(repos)
    render_navigation(repos)

    if st.session_state.view == "Setup":
        render_setup(qa, repos)
    elif st.session_state.view == "Questions":
        render_questions(qa, repos)
    else:
        render_flow()


def render_header(repos: list[str]):
    selected = st.session_state.selected_repo or "None yet"
    summary = st.session_state.last_index_summary or {}
    st.markdown(
        f"""
        <div class="hero">
          <div class="eyebrow">Codebase AI demo console</div>
          <h1>Paste a repo. Index it. Ask the codebase.</h1>
          <p>
            This page demonstrates the full RAG flow: Git repo loading, AST chunking,
            ChromaDB vector retrieval, BM25 keyword search, RRF fusion, reranking,
            prompt construction, and Groq-powered answers with source chunks.
          </p>
        </div>
        <div class="status-grid">
          <div class="stat"><span>Indexed repos</span><strong>{len(repos)}</strong></div>
          <div class="stat"><span>Active repo</span><strong>{selected}</strong></div>
          <div class="stat"><span>LLM</span><strong>{LLM_PROVIDER}:{LLM_MODEL}</strong></div>
          <div class="stat"><span>Last index</span><strong>{summary.get("chunk_count", 0)} chunks</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_navigation(repos: list[str]):
    options = ["Setup", "Questions", "How it works"]
    choice = st.radio(
        "Demo section",
        options,
        horizontal=True,
        label_visibility="collapsed",
        index=options.index(st.session_state.view),
    )
    if choice == "Questions" and not repos:
        st.session_state.view = "Setup"
        st.markdown('<div class="locked">Index a repository first. The questions tab opens automatically after setup finishes.</div>', unsafe_allow_html=True)
    else:
        st.session_state.view = choice


def render_setup(qa: CodebaseQA, repos: list[str]):
    left, right = st.columns([1.12, 0.88], gap="large")

    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("Set Up A Repository")
        repo_source = st.text_input(
            "GitHub URL or local path",
            placeholder="https://github.com/theaayushraman/AgentAI",
            value="",
        )
        st.caption("Remote GitHub URLs are cloned into `repos/`. Local paths are indexed in place.")

        if st.button("Index repository", type="primary", use_container_width=True):
            if not repo_source.strip():
                st.warning("Enter a GitHub URL or local path first.")
            else:
                run_index(qa, repo_source.strip())
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("Indexed Repositories")
        if repos:
            selected = st.selectbox(
                "Choose active repo",
                repos,
                index=repos.index(st.session_state.selected_repo) if st.session_state.selected_repo in repos else 0,
            )
            st.session_state.selected_repo = selected
            if st.button("Open questions tab", use_container_width=True):
                st.session_state.view = "Questions"
                st.rerun()
        else:
            st.info("No indexed repositories yet.")

        summary = st.session_state.last_index_summary
        if summary:
            st.divider()
            st.write(f"Repository: `{summary['repo_name']}`")
            st.write(f"Collection: `{summary['collection_name']}`")
            st.write(f"Files indexed: `{summary['file_count']}`")
            st.write(f"Chunks created: `{summary['chunk_count']}`")
            st.write(f"Embeddings: `{summary['embedding_backend']}`")
        st.markdown("</div>", unsafe_allow_html=True)

    if st.session_state.selected_repo:
        render_chunk_explorer(qa, st.session_state.selected_repo, limit=12)


def run_index(qa: CodebaseQA, repo_source: str):
    steps = [
        ("Loading repo", "Clone or open the local folder."),
        ("Chunking", "Split files into code-aware chunks."),
        ("Embedding", "Store chunk vectors in ChromaDB."),
        ("BM25", "Build keyword search cache."),
        ("Ready", "Unlock questions."),
    ]
    placeholders = [st.empty() for _ in steps]
    for index, (title, detail) in enumerate(steps):
        placeholders[index].info(f"{title}: {detail}")

    try:
        with st.spinner("Indexing repository..."):
            collection = qa.index(repo_source)
    except Exception as e:
        st.error(f"Indexing failed: {e}")
        return

    st.session_state.selected_repo = collection
    st.session_state.last_index_summary = qa.last_index_summary
    st.session_state.view = "Questions"
    st.success(f"Indexed `{collection}`. Questions are ready.")
    st.rerun()


def render_questions(qa: CodebaseQA, repos: list[str]):
    if not repos:
        st.markdown('<div class="locked">Index a repository first. Then this tab becomes useful.</div>', unsafe_allow_html=True)
        return

    top, side = st.columns([1.18, 0.82], gap="large")
    with top:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("Ask A Question")
        selected = st.selectbox(
            "Repository",
            repos,
            index=repos.index(st.session_state.selected_repo) if st.session_state.selected_repo in repos else 0,
        )
        st.session_state.selected_repo = selected
        question = st.text_area(
            "Question",
            placeholder="Where is background colour decided?",
            value=st.session_state.last_question,
            height=96,
        )
        show_trace = st.checkbox("Show retrieval trace", value=True)

        if st.button("Ask codebase", type="primary", use_container_width=True):
            ask_question(qa, selected, question, show_trace)
        st.markdown("</div>", unsafe_allow_html=True)

    with side:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("Good Demo Questions")
        examples = [
            "Where is background colour decided?",
            "Where is the resume parsed?",
            "How are candidate scores calculated?",
            "Where does the app call the LLM?",
        ]
        for example in examples:
            if st.button(example, use_container_width=True):
                st.session_state.last_question = example
                st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    render_answer()

    if st.session_state.selected_repo:
        st.markdown("---")
        render_chunk_explorer(qa, st.session_state.selected_repo, limit=10)


def ask_question(qa: CodebaseQA, selected: str, question: str, show_trace: bool):
    if not question.strip():
        st.warning("Type a question first.")
        return

    st.session_state.last_question = question.strip()
    try:
        with st.spinner("Retrieving chunks, reranking, and asking Groq..."):
            result = qa.query_with_trace(question.strip(), selected)
            result["show_trace"] = show_trace
            st.session_state.last_answer = result
    except Exception as e:
        st.error(f"Question failed: {e}")


def render_answer():
    result = st.session_state.last_answer
    if not result:
        return

    st.markdown("---")
    st.subheader("Answer")
    st.markdown(result["answer"])

    if result.get("show_trace"):
        st.subheader("Retrieval Trace")
        trace = result["trace"]
        cols = st.columns(4)
        render_rank_list(cols[0], "Vector", trace["vector"], "score")
        render_rank_list(cols[1], "BM25", trace["bm25"], "score")
        render_rank_list(cols[2], "RRF", trace["fused"], "rrf_score")
        render_rank_list(cols[3], "Reranked", trace["reranked"], "rerank_score")

    st.subheader("Source Chunks")
    for index, chunk in enumerate(result["chunks"], 1):
        label = f"{index}. {chunk['file_path']} lines {chunk['start_line']}-{chunk['end_line']}"
        with st.expander(label):
            st.code(chunk["content"], language=chunk.get("language", "text"))


def render_chunk_explorer(qa: CodebaseQA, collection_name: str, limit: int):
    st.subheader("Extracted Chunks")
    try:
        chunks = qa.get_indexed_chunks(collection_name, limit=limit)
    except Exception as e:
        st.info(f"Chunks will appear here after indexing. {e}")
        return

    if not chunks:
        st.info("No chunks found for this collection yet.")
        return

    st.caption(
        "These are the exact chunks created during setup. The retriever searches and reranks from this pool."
    )
    for index, chunk in enumerate(chunks, 1):
        title = (
            f"{index}. {chunk['file_path']} "
            f"lines {chunk['start_line']}-{chunk['end_line']} "
            f"({chunk.get('chunk_type', 'chunk')})"
        )
        with st.expander(title):
            st.markdown(
                f"<div class='chunk-meta'>Language: {chunk.get('language', 'text')} | Chunk ID: {chunk.get('chunk_id', 'n/a')}</div>",
                unsafe_allow_html=True,
            )
            st.code(chunk["content"], language=chunk.get("language", "text"))


def render_rank_list(container, title: str, rows: list[dict], score_key: str):
    with container:
        st.markdown(f"**{title}**")
        for row in rows[:5]:
            score = row.get(score_key)
            score_text = f"{score:.4f}" if isinstance(score, float) else "n/a"
            st.caption(f"{row['file_path']}:{row['start_line']} | {score_text}")


def render_flow():
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("How The Demo Works")
    st.markdown(
        """
        <div class="step-row">
          <div class="step"><b>1. Load</b><span>Clone the repo or read a local folder, then filter useful source files.</span></div>
          <div class="step"><b>2. Chunk</b><span>Use Tree-sitter where possible, with line-window fallback for unsupported files.</span></div>
          <div class="step"><b>3. Index</b><span>Create embeddings and persist chunks in ChromaDB by collection name.</span></div>
          <div class="step"><b>4. Retrieve</b><span>Run vector search and BM25 keyword search for the question.</span></div>
          <div class="step"><b>5. Answer</b><span>Fuse, rerank, build the prompt, and call Groq with citations.</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()
    st.write("The UI runs in demo mode by default: local hash embeddings and lexical reranking keep indexing fast and reliable.")
    st.write("Groq is still used for final answer generation when `GROQ_API_KEY` is set in `.env`.")
    st.markdown("</div>", unsafe_allow_html=True)

    if st.session_state.selected_repo:
        render_chunk_explorer(get_qa(), st.session_state.selected_repo, limit=8)


if __name__ == "__main__":
    main()
