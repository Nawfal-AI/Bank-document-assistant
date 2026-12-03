"""
embeddings.py
Creates vector embeddings from document chunks and stores them in ChromaDB.
Uses sentence-transformers (free, runs locally) for embeddings.
"""

import os
import warnings
from pathlib import Path
from typing import List
from dotenv import load_dotenv

load_dotenv()

# Suppress the deprecation warning — langchain-community works fine here
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_chroma import Chroma
from langchain_core.documents import Document


CHROMA_DIR = str(Path(__file__).resolve().parent.parent / "chroma_store")
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def get_embedding_model() -> HuggingFaceEmbeddings:
    """
    Returns a free local embedding model using sentence-transformers.
    Downloads automatically on first run (~90MB, one time only).
    """
    print(f"[Embeddings] Loading embedding model: {EMBEDDING_MODEL}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )


def build_vectorstore(chunks: List[Document], persist_dir: str = CHROMA_DIR) -> Chroma:
    """
    Embeds document chunks and persists them to a local ChromaDB vector store.
    """
    embeddings = get_embedding_model()
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir,
        collection_name="bank_docs",
    )
    print(f"[Embeddings] Stored {len(chunks)} chunks in ChromaDB at {persist_dir}")
    return vectorstore


def load_vectorstore(persist_dir: str = CHROMA_DIR) -> Chroma:
    """
    Loads an existing ChromaDB vector store from disk.
    """
    embeddings = get_embedding_model()
    vectorstore = Chroma(
        persist_directory=persist_dir,
        embedding_function=embeddings,
        collection_name="bank_docs",
    )
    print(f"[Embeddings] Loaded ChromaDB from {persist_dir}")
    return vectorstore


if __name__ == "__main__":
    from ingestion import load_documents, split_documents

    docs = load_documents()
    if not docs:
        print("ERROR: No PDF files found in data/sample_docs/")
        print("Please add a PDF file and try again.")
        exit(1)

    chunks = split_documents(docs)
    build_vectorstore(chunks)
    print("[Embeddings] Done. ChromaDB is ready.")
