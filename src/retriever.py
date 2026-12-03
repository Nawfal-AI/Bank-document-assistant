"""
retriever.py
Wraps ChromaDB with a retriever that fetches the most relevant chunks
for a given user question using similarity search.
"""

from langchain_chroma import Chroma
from langchain_core.vectorstores import VectorStoreRetriever


def get_retriever(vectorstore: Chroma, k: int = 5) -> VectorStoreRetriever:
    """
    Returns a retriever that fetches the top-k most relevant chunks.

    k=5: retrieves enough context for complex banking questions
         without flooding the LLM context window.
    Uses MMR (Maximal Marginal Relevance) to reduce redundant chunks.
    """
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": k,
            "fetch_k": 20,
            "lambda_mult": 0.6,
        },
    )
    return retriever


def retrieve_chunks(retriever: VectorStoreRetriever, query: str) -> list:
    """
    Given a query string, returns the most relevant document chunks.
    """
    results = retriever.invoke(query)
    print(f"[Retriever] Found {len(results)} chunks for query: '{query}'")
    return results


if __name__ == "__main__":
    from embeddings import load_vectorstore

    vs = load_vectorstore()
    ret = get_retriever(vs)
    chunks = retrieve_chunks(ret, "What is the maximum loan-to-value ratio for mortgages?")
    for i, chunk in enumerate(chunks):
        print(f"\n--- Chunk {i+1} ---\n{chunk.page_content[:300]}")
