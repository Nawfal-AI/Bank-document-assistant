"""
embeddings.py
Creates vector embeddings from document chunks and stores them in ChromaDB.
"""

import os
from pathlib import Path
from typing import List

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.schema import Document


CHROMA_DIR = str(Path(__file__).resolve().parent.parent / "chroma_store")


def get_embedding_model() -> OpenAIEmbeddings:
    """
    Returns the OpenAI embedding model.
    Uses text-embedding-3-small: cost-efficient and high quality for retrieval.
    """
    return OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=os.environ["OPENAI_API_KEY"],
    )


def build_vectorstore(chunks: List[Document], persist_dir: str = CHROMA_DIR) -> Chroma:
    """
    Embeds document chunks and persists them to a local ChromaDB vector store.
    If the store already exists it is overwritten.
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
    Call this instead of build_vectorstore() after the first run.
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
    chunks = split_documents(docs)
    build_vectorstore(chunks)
