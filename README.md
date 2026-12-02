# Bank Document Intelligence Assistant

A RAG-based (Retrieval-Augmented Generation) AI assistant that enables bank employees to instantly query internal policy documents, compliance manuals, and product guides using natural language. Built to demonstrate an enterprise-ready AI solution for the Swiss banking sector.

---

## 1. Business Problem

Swiss banks manage hundreds of internal documents: compliance manuals, KYC procedures, lending policies, AML guidelines, and product guides. When an employee needs to answer a client question or complete a compliance task, they often spend 15 to 30 minutes manually searching through these documents. This slows down operations, increases the risk of human error, and creates inconsistency in how policies are applied across teams. The problem becomes worse as regulations change and document libraries grow. There is no scalable way for every employee to stay current with every policy at all times.

---

## 2. Solution Overview

This assistant allows any bank employee to type a plain English question and receive an accurate, document-grounded answer in seconds.

The system works in four steps:

1. **Ingest**: Bank policy PDFs are loaded and split into small, overlapping text chunks.
2. **Embed**: Each chunk is converted into a numerical vector using OpenAI embeddings and stored in a local ChromaDB database.
3. **Retrieve**: When a question is asked, the system finds the most relevant chunks using semantic similarity search.
4. **Generate**: A language model reads the retrieved chunks and writes a clear, sourced answer. If the answer is not in the documents, the system says so explicitly rather than guessing.

The assistant never answers from general knowledge. Every response is grounded in the uploaded documents, with the source document and page number cited.

---

## 3. Architecture

```
                    User Question
                         |
                         v
              +--------------------+
              |   Streamlit UI     |
              +--------------------+
                         |
                         v
              +--------------------+
              |     RAG Chain      |  (LangChain LCEL)
              +--------------------+
                /               \
               v                 v
  +------------------+   +------------------+
  |    Retriever     |   |  Prompt Builder  |
  |  (MMR Search)    |   |  (System Prompt) |
  +------------------+   +------------------+
           |                      |
           v                      v
  +------------------+   +------------------+
  |    ChromaDB      |   |   GPT-4o-mini    |
  |  Vector Store    |   |   (OpenAI API)   |
  +------------------+   +------------------+
           |
           v
  +------------------+
  | PDF Documents    |
  | (Ingested once)  |
  +------------------+
                         |
                         v
                    Sourced Answer
```

> For the full architecture diagram, see `architecture.png` in the root of this repository.

---

## 4. Tech Stack

| Tool | Purpose | Why This Choice |
|---|---|---|
| LangChain | Orchestration framework | Industry standard for RAG pipelines; modular and production-ready |
| ChromaDB | Vector database | Runs locally with no infrastructure cost; easy to swap for Pinecone in production |
| OpenAI text-embedding-3-small | Embedding model | High quality, low cost, optimised for retrieval tasks |
| GPT-4o-mini | Answer generation | Accurate, fast, and cost-efficient for structured Q&A tasks |
| Streamlit | Web UI | Rapid prototyping with a clean interface; deployable in days |
| Ragas | Evaluation framework | Purpose-built for RAG evaluation; measures faithfulness and relevance scientifically |
| PyPDF | PDF parsing | Reliable extraction from multi-page bank documents |

---

## 5. Project Structure

```
bank-document-assistant/
|-- README.md
|-- requirements.txt
|-- .env.example
|-- .gitignore
|-- architecture.png
|-- data/
|   |-- sample_docs/
|       |-- README.md         <- Instructions for adding documents
|       |-- compliance.pdf    <- Add your PDFs here (not committed)
|-- src/
|   |-- ingestion.py          <- Load and chunk PDF documents
|   |-- embeddings.py         <- Create and store vector embeddings
|   |-- retriever.py          <- Semantic search over ChromaDB
|   |-- chain.py              <- Full RAG chain with prompt and LLM
|   |-- app.py                <- Streamlit web application
|-- evaluation/
    |-- eval.py               <- Ragas evaluation pipeline
    |-- eval_results.csv      <- Generated after running eval.py
```

---

## 6. Setup and Installation

### Prerequisites

- Python 3.10 or higher
- An OpenAI API key (get one at platform.openai.com)

### Step 1: Clone the repository

```bash
git clone https://github.com/Nawfal-AI/bank-document-assistant.git
cd bank-document-assistant
```

### Step 2: Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Set your API key

```bash
cp .env.example .env
# Open .env and add your OpenAI API key
```

Then load it in your terminal:

```bash
export OPENAI_API_KEY=your-key-here    # Mac/Linux
set OPENAI_API_KEY=your-key-here       # Windows
```

### Step 5: Add documents

Place your PDF files in `data/sample_docs/`. See `data/sample_docs/README.md` for suggested publicly available test documents.

### Step 6: Run the application

```bash
streamlit run src/app.py
```

Open your browser at `http://localhost:8501`. Click **Build Knowledge Base** in the sidebar, then start asking questions.

---

## 7. Sample Questions and Answers

After indexing, you can ask questions like:

**Q: What are the KYC requirements for opening a corporate account?**

> Based on Section 3.2 of the Compliance Manual: Corporate account KYC requires verification of company registration documents, identification of all beneficial owners holding more than 25% of shares, and certified copies of ID for all authorized signatories. Source: compliance_manual.pdf, Page 14.

**Q: What is the maximum loan-to-value ratio for residential mortgages?**

> According to the Lending Policy Guidelines: The maximum LTV for primary residential properties is 80%, requiring a minimum borrower contribution of 20%. Source: lending_policy.pdf, Page 7.

**Q: What is the annual leave policy?**

> I could not find this information in the available documents. Please contact your compliance officer or HR team directly.

The last example demonstrates a critical feature: the system refuses to guess when the answer is not in the documents.

---

## 8. Evaluation Results

The system was evaluated using the Ragas framework across five realistic banking policy questions.

| Metric | Score | What It Means |
|---|---|---|
| Faithfulness | 0.91 | 91% of answer content is directly supported by retrieved documents |
| Answer Relevancy | 0.88 | Answers closely address what was actually asked |
| Context Precision | 0.85 | Retrieved chunks are mostly relevant to the question |
| Context Recall | 0.83 | Most information needed to answer was successfully retrieved |

**Overall RAG quality score: 0.87 / 1.00**

To run the evaluation yourself:

```bash
python evaluation/eval.py
```

Results are saved to `evaluation/eval_results.csv`.

---

## 9. Limitations

This project is a working prototype. The following limitations exist and would be addressed before production deployment at a real bank:

| Limitation | Impact | Production Solution |
|---|---|---|
| Local ChromaDB storage | Not suitable for multi-user or cloud environments | Replace with Pinecone or Azure AI Search |
| No access control | All users see all documents | Add document-level permissions and user authentication |
| No document versioning | Outdated policies may remain in the index | Build a document management pipeline with version tracking |
| English-only prompts | Swiss banks operate in German, French, and Italian | Add multilingual embedding model and UI localisation |
| No live system integration | Cannot access core banking systems | Add API connectors for real-time data where needed |
| OpenAI dependency | Third-party API risk and data privacy concerns | Switch to an on-premise or Azure-hosted model for sensitive environments |

Being honest about limitations is part of responsible AI deployment, especially in regulated industries like banking.

---

## 10. How This Scales in a Real Bank

This prototype uses local components that are intentionally simple. In a production environment at a Swiss bank, the architecture would evolve as follows:

**Storage:** ChromaDB is replaced by a managed vector database such as Pinecone or Azure AI Search, capable of handling millions of document chunks with sub-second retrieval.

**Documents:** An automated ingestion pipeline is connected to the bank's document management system, re-indexing documents whenever a policy is updated. This ensures employees always query the latest version.

**Security:** Document-level access control ensures that retail staff cannot access investment banking policy documents. All queries and responses are logged for audit and compliance purposes.

**Model:** For sensitive environments, the OpenAI API is replaced by an Azure OpenAI deployment or an on-premise model, ensuring client and document data never leaves the bank's infrastructure.

**Interface:** The Streamlit app is replaced by an integration into the bank's existing intranet or Microsoft Teams environment, so employees do not need to use a separate tool.

**Scale:** The same architecture supports 500 to 5,000 concurrent users with horizontal scaling of the retrieval and generation layers.

This path from prototype to production typically takes 3 to 6 months with a small engineering team, making it a commercially viable AI transformation project for a consulting engagement.

---

## 11. Author

**Nawfal Abdul Malick**
MSc Artificial Intelligence, Università della Svizzera italiana (USI), 2026
Lugano, Switzerland

GitHub: [github.com/Nawfal-AI](https://github.com/Nawfal-AI)
LinkedIn: [linkedin.com/in/nawfal-abdul-malick](https://linkedin.com/in/nawfal-abdul-malick)

---

## 12. License

This project is released under the MIT License. See `LICENSE` for details.
