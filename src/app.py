"""
app.py - Streamlit web application for the Bank Document Intelligence Assistant.
Run with: ./venv/bin/streamlit run src/app.py
"""

import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

from ingestion import load_documents, split_documents
from embeddings import build_vectorstore, load_vectorstore, CHROMA_DIR
from chain import build_rag_chain, ask


st.set_page_config(page_title="Bank Document Assistant", page_icon="🏦", layout="wide")

st.markdown("""
<style>
    .main-header { font-size: 2rem; font-weight: 700; color: #1a3a5c; margin-bottom: 0.2rem; }
    .sub-header { font-size: 1rem; color: #5a7a9a; margin-bottom: 2rem; }
    .answer-box {
        background-color: #f0f4f8;
        color: #1a1a2e;
        border-left: 4px solid #1a3a5c;
        padding: 1rem 1.2rem;
        border-radius: 4px;
        font-size: 0.95rem;
        line-height: 1.6;
    }
    .disclaimer { font-size: 0.75rem; color: #888; margin-top: 2rem; }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">🏦 Bank Document Intelligence Assistant</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Ask questions about internal policies, compliance manuals, '
    'and product guides. Answers are grounded in official bank documents only.</div>',
    unsafe_allow_html=True,
)
st.divider()

# ── Check API key ─────────────────────────────────────────────────────────────
if not os.environ.get("GOOGLE_API_KEY"):
    st.error(
        "GOOGLE_API_KEY not found. Please add it to your .env file and restart the app.\n\n"
        "Get a free key at: https://aistudio.google.com"
    )
    st.stop()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Document Management")
    st.caption("Upload your bank PDF documents to build the knowledge base.")

    uploaded_files = st.file_uploader("Upload PDF documents", type=["pdf"], accept_multiple_files=True)

    if uploaded_files:
        upload_dir = Path(__file__).parent.parent / "data" / "sample_docs"
        upload_dir.mkdir(parents=True, exist_ok=True)
        for file in uploaded_files:
            with open(upload_dir / file.name, "wb") as f:
                f.write(file.getbuffer())
        st.success(f"{len(uploaded_files)} file(s) saved.")

    if st.button("Build Knowledge Base", type="primary"):
        with st.spinner("Loading and indexing documents..."):
            docs = load_documents()
            if not docs:
                st.error("No documents found. Please upload PDF files first.")
            else:
                chunks = split_documents(docs)
                build_vectorstore(chunks)
                st.session_state["vectorstore_ready"] = True
                st.success(f"Indexed {len(chunks)} chunks from {len(docs)} pages.")

    st.divider()
    st.markdown("**Sample questions to try:**")
    sample_qs = [
        "What are the customer due diligence requirements?",
        "What is said about suspicious transactions?",
        "What are the main topics in this document?",
        "What documentation is required for account opening?",
    ]
    for q in sample_qs:
        if st.button(q, key=q):
            st.session_state["prefill_question"] = q

    st.divider()
    st.markdown(
        '<div class="disclaimer">This assistant answers from uploaded documents only. '
        'Always verify critical compliance decisions with your compliance officer.</div>',
        unsafe_allow_html=True,
    )

# ── Load chain ────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_chain():
    chroma_path = Path(CHROMA_DIR)
    if chroma_path.exists() and any(chroma_path.iterdir()):
        try:
            vs = load_vectorstore()
            return build_rag_chain(vs)
        except Exception as e:
            st.error(f"Error loading knowledge base: {e}")
            return None
    return None


chain = get_chain()

if chain is None and not st.session_state.get("vectorstore_ready"):
    st.info("No knowledge base found yet.\n\nUpload PDF documents in the sidebar and click **Build Knowledge Base**.")
    st.stop()

if st.session_state.get("vectorstore_ready") and chain is None:
    vs = load_vectorstore()
    chain = build_rag_chain(vs)

# ── Chat ──────────────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state["messages"] = []

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prefill = st.session_state.pop("prefill_question", "")
question = st.chat_input("Ask a question about your bank's documents...") or prefill

if question:
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating answer..."):
            start = time.time()
            try:
                answer = ask(chain, question)
                elapsed = time.time() - start
                st.markdown(f'<div class="answer-box">{answer}</div>', unsafe_allow_html=True)
                st.caption(f"Response generated in {elapsed:.1f}s")
            except Exception as e:
                st.error(f"Error generating answer: {e}")
                answer = f"Error: {e}"

    st.session_state["messages"].append({"role": "assistant", "content": answer})

if st.session_state.get("messages"):
    if st.button("Clear conversation"):
        st.session_state["messages"] = []
        st.rerun()
