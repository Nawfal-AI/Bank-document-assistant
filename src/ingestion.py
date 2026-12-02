"""
ingestion.py
Loads PDF documents, splits them into chunks, and prepares them for embedding.
"""

import os
from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "sample_docs"


def load_documents(data_dir: str = str(DATA_DIR)) -> List[Document]:
    """
    Load all PDF files from the specified directory.
    Returns a list of LangChain Document objects.
    """
    loader = DirectoryLoader(
        data_dir,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        show_progress=True,
    )
    documents = loader.load()
    print(f"[Ingestion] Loaded {len(documents)} pages from {data_dir}")
    return documents


def split_documents(
    documents: List[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> List[Document]:
    """
    Split documents into smaller overlapping chunks.

    chunk_size=800   : balances context richness with retrieval precision.
    chunk_overlap=150: ensures sentences at chunk boundaries are not lost.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"[Ingestion] Split into {len(chunks)} chunks")
    return chunks


if __name__ == "__main__":
    docs = load_documents()
    chunks = split_documents(docs)
    print(f"Sample chunk:\n{chunks[0].page_content[:300]}")
