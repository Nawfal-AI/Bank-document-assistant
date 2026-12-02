"""
chain.py
Builds the full RAG chain: retriever + prompt + LLM + output parser.
The chain takes a user question, retrieves relevant document chunks,
and generates a grounded answer with source references.
"""

import os
from langchain_groq import ChatGroq
llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0, groq_api_key=os.environ["GROQ_API_KEY"])
from langchain.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import Chroma

from retriever import get_retriever


SYSTEM_PROMPT = """You are a helpful internal assistant for a Swiss bank.
You answer employee questions strictly based on the provided policy documents and manuals.

Rules you must follow:
- Only use information from the context provided below.
- If the answer is not in the context, say: "I could not find this information in the available documents. Please contact your compliance officer."
- Always mention which document or section your answer comes from.
- Keep answers clear, concise, and professional.
- Do not speculate or add information not present in the documents.

Context from documents:
{context}
"""

HUMAN_PROMPT = "Question: {question}"


def format_docs(docs: list) -> str:
    """Formats retrieved chunks into a single context string with source labels."""
    formatted = []
    for i, doc in enumerate(docs):
        source = doc.metadata.get("source", "Unknown document")
        page = doc.metadata.get("page", "?")
        formatted.append(
            f"[Source {i+1}: {source}, Page {page}]\n{doc.page_content}"
        )
    return "\n\n".join(formatted)


def build_rag_chain(vectorstore: Chroma):
    """
    Builds and returns the full RAG chain using LangChain LCEL (pipe syntax).

    Chain flow:
    user question -> retriever -> format_docs -> prompt -> LLM -> string output
    """
    retriever = get_retriever(vectorstore)

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", HUMAN_PROMPT),
    ])

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        openai_api_key=os.environ["OPENAI_API_KEY"],
    )

    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


def ask(chain, question: str) -> str:
    """Runs a question through the RAG chain and returns the answer."""
    answer = chain.invoke(question)
    return answer


if __name__ == "__main__":
    from embeddings import load_vectorstore

    vs = load_vectorstore()
    chain = build_rag_chain(vs)

    test_questions = [
        "What is the maximum loan-to-value ratio for residential mortgages?",
        "What are the KYC requirements for opening a corporate account?",
        "How should suspicious transactions be reported?",
    ]

    for q in test_questions:
        print(f"\nQ: {q}")
        print(f"A: {ask(chain, q)}")
        print("-" * 60)
