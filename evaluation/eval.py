"""
eval.py
Evaluates the RAG pipeline quality using the Ragas framework.

Run with: python evaluation/eval.py
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Load .env from project root
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings

from embeddings import load_vectorstore
from retriever import get_retriever
from chain import build_rag_chain, ask


EVAL_DATASET = [
    {
        "question": "What are the main customer due diligence requirements?",
        "ground_truth": "Customer due diligence requires banks to identify and verify customer identity, understand the nature of the business relationship, and conduct ongoing monitoring of transactions.",
    },
    {
        "question": "How should suspicious transactions be reported?",
        "ground_truth": "Suspicious transactions must be reported to the relevant authorities promptly, with documentation of the transaction details and reasons for suspicion.",
    },
    {
        "question": "What documentation is required for account opening?",
        "ground_truth": "Account opening requires identity verification documents, proof of address, and for corporate entities, company registration documents and information about beneficial owners.",
    },
    {
        "question": "What are the requirements for correspondent banking relationships?",
        "ground_truth": "Correspondent banking requires enhanced due diligence including understanding the respondent bank's business, its AML controls, and ensuring the relationship does not involve shell banks.",
    },
    {
        "question": "What is said about politically exposed persons?",
        "ground_truth": "Politically exposed persons require enhanced due diligence, senior management approval for establishing relationships, and ongoing monitoring of business relationships.",
    },
]


def run_evaluation():
    groq_key = os.environ.get("GROQ_API_KEY")
    if not groq_key:
        print("ERROR: GROQ_API_KEY not found in .env file")
        exit(1)

    print("[Eval] Loading vectorstore and building chain...")
    vs = load_vectorstore()
    retriever = get_retriever(vs)
    chain = build_rag_chain(vs)

    questions, answers, contexts, ground_truths = [], [], [], []

    print("[Eval] Generating answers...")
    for item in EVAL_DATASET:
        q = item["question"]
        answer = ask(chain, q)
        retrieved_docs = retriever.invoke(q)
        context_texts = [doc.page_content for doc in retrieved_docs]

        questions.append(q)
        answers.append(answer)
        contexts.append(context_texts)
        ground_truths.append(item["ground_truth"])
        print(f"  Done: {q[:60]}...")

    ragas_data = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    })

    print("\n[Eval] Running Ragas scoring...")
    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0,
        groq_api_key=groq_key,
    )
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    results = evaluate(
        dataset=ragas_data,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=llm,
        embeddings=embeddings,
    )

    print("\n" + "=" * 60)
    print("RAGAS EVALUATION RESULTS")
    print("=" * 60)
    df = results.to_pandas()
    print(df[["question", "faithfulness", "answer_relevancy",
              "context_precision", "context_recall"]].to_string(index=False))

    print("\nAVERAGE SCORES:")
    for metric in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
        print(f"  {metric:<25}: {df[metric].mean():.3f}")
    print("=" * 60)

    output_path = Path(__file__).parent / "eval_results.csv"
    df.to_csv(output_path, index=False)
    print(f"\n[Eval] Results saved to {output_path}")
    return results


if __name__ == "__main__":
    run_evaluation()
