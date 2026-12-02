"""
eval.py
Evaluates the RAG pipeline using the Ragas framework.

Ragas measures four key metrics:
  - faithfulness      : Is the answer grounded in the retrieved context?
  - answer_relevancy  : Does the answer address the question?
  - context_precision : Are the retrieved chunks actually relevant?
  - context_recall    : Did we retrieve all necessary information?

Run with: python evaluation/eval.py
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from embeddings import load_vectorstore
from retriever import get_retriever
from chain import build_rag_chain, ask, format_docs


# ── Evaluation dataset ────────────────────────────────────────────────────────
# These are realistic questions a bank employee would ask.
# ground_truth answers are written based on common banking policy standards.
# Replace with answers from your actual documents for accurate scoring.

EVAL_DATASET = [
    {
        "question": "What is the maximum loan-to-value ratio for residential mortgages?",
        "ground_truth": "The maximum loan-to-value ratio for residential mortgages is 80% for primary residences, requiring a minimum 20% down payment from the borrower.",
    },
    {
        "question": "What are the KYC requirements for opening a corporate account?",
        "ground_truth": "KYC requirements for corporate accounts include verification of company registration, ownership structure, beneficial owners with over 25% ownership, and identification of authorized signatories.",
    },
    {
        "question": "How should suspicious transactions be reported?",
        "ground_truth": "Suspicious transactions must be reported to the compliance officer within 24 hours using the internal STR form. The report must include transaction details, parties involved, and reason for suspicion.",
    },
    {
        "question": "What is the data retention policy for client records?",
        "ground_truth": "Client records must be retained for a minimum of 10 years after the end of the client relationship, in accordance with Swiss financial regulations.",
    },
    {
        "question": "What are the daily transaction limits for retail clients?",
        "ground_truth": "Retail clients have a default daily transaction limit of CHF 10,000 for online transfers, which can be increased upon request with additional verification.",
    },
]


def run_evaluation():
    """
    Runs the full Ragas evaluation pipeline and prints a results table.
    """
    print("[Eval] Loading vectorstore and building chain...")
    vs = load_vectorstore()
    retriever = get_retriever(vs)
    chain = build_rag_chain(vs)

    questions = []
    answers = []
    contexts = []
    ground_truths = []

    print("[Eval] Generating answers and retrieving contexts...")
    for item in EVAL_DATASET:
        q = item["question"]
        gt = item["ground_truth"]

        # Generate answer
        answer = ask(chain, q)

        # Retrieve context chunks used
        retrieved_docs = retriever.get_relevant_documents(q)
        context_texts = [doc.page_content for doc in retrieved_docs]

        questions.append(q)
        answers.append(answer)
        contexts.append(context_texts)
        ground_truths.append(gt)

        print(f"  Q: {q[:60]}...")
        print(f"  A: {answer[:80]}...\n")

    # Build Ragas dataset
    ragas_data = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    })

    print("[Eval] Running Ragas evaluation...")
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    results = evaluate(
        dataset=ragas_data,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        ],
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
    print(f"  Faithfulness      : {df['faithfulness'].mean():.3f}")
    print(f"  Answer Relevancy  : {df['answer_relevancy'].mean():.3f}")
    print(f"  Context Precision : {df['context_precision'].mean():.3f}")
    print(f"  Context Recall    : {df['context_recall'].mean():.3f}")
    print("=" * 60)

    # Save results
    output_path = Path(__file__).parent / "eval_results.csv"
    df.to_csv(output_path, index=False)
    print(f"\n[Eval] Results saved to {output_path}")

    return results


if __name__ == "__main__":
    run_evaluation()
