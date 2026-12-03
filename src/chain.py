"""
chain.py - RAG chain using Google Gemini (free, no credit card needed).
Get your free API key at: https://aistudio.google.com
"""

import os
from dotenv import load_dotenv

load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_chroma import Chroma

from retriever import get_retriever


SYSTEM_PROMPT = """You are a helpful internal assistant for a Swiss bank.
You answer employee questions strictly based on the provided policy documents and manuals.

Rules you must follow:
- Only use information from the context provided below.
- If the answer is not in the context, say: "I could not find this information in the available documents. Please contact your compliance officer."
- Always mention which document or section your answer comes from when possible.
- Keep answers clear, concise, and professional.
- Do not speculate or add information not present in the documents.

Context from documents:
{context}
"""

HUMAN_PROMPT = "Question: {question}"


def format_docs(docs: list) -> str:
    formatted = []
    for i, doc in enumerate(docs):
        source = doc.metadata.get("source", "Unknown document")
        page = doc.metadata.get("page", "?")
        source_name = os.path.basename(source) if source != "Unknown document" else source
        formatted.append(f"[Source {i+1}: {source_name}, Page {page}]\n{doc.page_content}")
    return "\n\n".join(formatted)


def build_rag_chain(vectorstore: Chroma):
    google_api_key = os.environ.get("GOOGLE_API_KEY")
    if not google_api_key:
        raise ValueError(
            "GOOGLE_API_KEY not found. Please add it to your .env file.\n"
            "Get a free key at: https://aistudio.google.com"
        )

    retriever = get_retriever(vectorstore)
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", HUMAN_PROMPT),
    ])

    llm = ChatGoogleGenerativeAI(
        model=os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        google_api_key=google_api_key,
    )

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt | llm | StrOutputParser()
    )
    return rag_chain


def ask(chain, question: str) -> str:
    return chain.invoke(question)


if __name__ == "__main__":
    from embeddings import load_vectorstore
    vs = load_vectorstore()
    chain = build_rag_chain(vs)
    for q in [
        "What are the main topics covered in this document?",
        "What are the customer due diligence requirements?",
        "What is said about suspicious transactions?",
    ]:
        print(f"\nQ: {q}")
        print(f"A: {ask(chain, q)}")
        print("-" * 60)
