<div align="center">

# 📄 Invoice RAG Assistant

**Ask questions about PDF invoices in plain English and get exact answers grounded in the document.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1.x-1C3C3C?logo=langchain&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.x-1C3C3C)
![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o-412991?logo=openai&logoColor=white)
![FAISS](https://img.shields.io/badge/Vector%20DB-FAISS-0467DF)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)

</div>

---

## Overview

Businesses receive large volumes of invoices as PDFs: invoice numbers, dates, vendors, line items, payment and shipping terms, totals. Pulling those details out by hand is slow and error-prone.

**Invoice RAG Assistant** is a Retrieval-Augmented Generation (RAG) system that reads an invoice PDF, indexes its content, and answers questions such as *"What is the payment term?"* or *"What is the total amount?"*. Every answer comes from the invoice text alone, and the source passages are shown next to it so you can check it. For example, on the bundled sample invoice:

```text
Q: What is the invoice number?    →  GTM-243054
Q: What is the shipment term?     →  FOB KARACHI PAKISTAN
Q: Who is the CEO of the buyer?   →  I couldn't find that information in the invoice.
```

## Features

- **PDF ingestion with PyMuPDF**: fast text extraction with page-level metadata. Ligatures are expanded so the text matches what users type, and image-only (scanned) PDFs are detected with a clear error.
- **Semantic retrieval**: OpenAI `text-embedding-3-small` embeddings in an in-memory **FAISS** index, with top-k similarity search.
- **LangGraph pipeline**: question answering is a typed `retrieve → answer` state graph, so it is easy to extend with re-ranking, validation or routing nodes.
- **Grounded answers**: a custom prompt (not the default `RetrievalQA` chain) asks for exact values, uses `temperature=0`, and gives a fixed refusal when the answer isn't on the invoice.
- **Explainable**: each answer comes with the retrieved source chunks and their page numbers.
- **Interactive web app**: Streamlit UI with upload, invoice preview, one-click sample questions and query history.
- **Synthetic invoice generator**: builds realistic commercial-invoice PDFs for demos and testing, with no extra dependencies.
- **Evaluation script**: checks the pipeline against known answers, including a hallucination check.
- **Docker-ready**: a single command runs the app.

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion["① Ingestion (once per invoice)"]
        direction LR
        A[📄 Invoice PDF] -->|PyMuPDF| B[Page text<br/>+ page metadata]
        B -->|RecursiveCharacterTextSplitter<br/>1200 chars / 200 overlap| C[Chunks]
        C -->|OpenAI<br/>text-embedding-3-small| D[(FAISS<br/>vector index)]
    end

    subgraph Query["② Query: LangGraph StateGraph"]
        direction LR
        S((START)) --> R[retrieve<br/>top-k similarity search]
        R --> G[answer<br/>grounded prompt → GPT-4o]
        G --> E((END))
    end

    Q[❓ User question] --> S
    D -.-> R
    G --> O[✅ Answer + source chunks]
```

The graph state that flows through the query pipeline:

```python
class QueryState(TypedDict):
    query: str                    # the user's question
    source_chunks: List[Document] # filled by the "retrieve" node
    answer: str                   # filled by the "answer" node
```

## How It Works

| Step | Component | Details |
|---|---|---|
| **1. Extract** | `read_and_chunk_file()` | PyMuPDF reads each page's text and keeps `source` and `page` metadata. Ligatures (e.g. `ﬁ`) are expanded. A PDF with no selectable text raises an error that suggests OCR. |
| **2. Chunk** | `RecursiveCharacterTextSplitter` | 1200-character chunks with 200 overlap. A typical invoice fits in 1–2 chunks, so label/value pairs (e.g. `Payment Term: TT`) stay together, and the overlap protects fields that fall on a boundary. |
| **3. Index** | `create_index()` | Chunks are embedded with `text-embedding-3-small` and stored in FAISS. A new index replaces the old one only after it is built, so a failed upload never breaks the invoice already loaded. |
| **4. Retrieve** | `retrieve_top_chunks()` | Top-k (default 3) similarity search. Checks that an index exists and the question isn't empty. |
| **5. Generate** | `generate_answer()` | Runs the LangGraph `retrieve → answer` graph. The prompt labels context by page, asks for the exact value, and forbids guessing. |

## Project Structure

```text
invoice-rag/
├── app.py                    # Streamlit web app
├── src/
│   ├── invoice_processor.py  # RAG pipeline: extract → chunk → index → retrieve → answer (LangGraph)
│   └── invoice_generator.py  # Synthetic commercial-invoice PDF generator (PyMuPDF)
├── scripts/
│   └── evaluate.py           # Accuracy check against known answers
├── data/
│   └── sample_invoice.pdf    # Reference invoice used by the evaluation
├── Dockerfile
├── requirements.txt
└── .env.example              # Template for OPENAI_API_KEY
```

## Getting Started

### Prerequisites

- Python **3.10+**
- An **OpenAI API key**

### Installation

```bash
git clone https://github.com/<christakakis>/invoice-rag.git
cd invoice-rag

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

Create your `.env` file from the template and add your key:

```bash
cp .env.example .env             # Windows: copy .env.example .env
```

```dotenv
OPENAI_API_KEY=sk-...
```

### Run the app

```bash
streamlit run app.py
```

Open http://localhost:8501, then:

1. **Load Invoice**: upload your own PDF, or select `sample_invoice.pdf` (or generate random invoices) and click **Process selected invoice**.
2. **Query**: type a question or click one of the sample questions in the sidebar. Expand **View source chunks** to see the evidence.
3. **History**: review every question and answer for the current invoice.

### Run with Docker

```bash
docker build -t invoice-rag .
docker run --rm -p 8501:8501 --env-file .env invoice-rag
```

## Using the Pipeline in Code

```python
from dotenv import load_dotenv
from src.invoice_processor import InvoiceProcessor

load_dotenv()

processor = InvoiceProcessor()                 # gpt-4o + text-embedding-3-small
processor.process_invoice("data/sample_invoice.pdf")

result = processor.answer_invoice_query("What is the shipper line?")
print(result["answer"])                        # → Hapag
for chunk in result["source_chunks"]:
    print(chunk.metadata["page"], chunk.page_content[:80])
```

Chunking and retrieval are configurable:

```python
InvoiceProcessor(model_name="gpt-4o", chunk_size=800, chunk_overlap=100, top_k=5)
```

Generate sample invoices from the command line:

```bash
python -m src.invoice_generator   # writes data/sample_invoice.pdf + 5 random invoices
```

## Evaluation

`scripts/evaluate.py` indexes the reference invoice and asks a fixed set of questions. An answer passes if it contains the expected value (case-insensitive). The last question asks for something that is **not** on the invoice, to check that the model refuses instead of making something up.

| Question | Expected answer |
|---|---|
| What is the invoice number? | `GTM-243054` |
| What is the payment term? | `TT` |
| What is the shipper line? | `Hapag` |
| What is the shipment term? | `FOB KARACHI PAKISTAN` |
| What is the total amount? | `43,684.20` |
| What is the tax amount? | `2,080.20` |
| Who is the vendor? | `Green Thread Mills` |
| When is the invoice due? | `28 April 2024` |
| What is the port of discharge? | `Hamburg` |
| Who is the CEO of the buyer company? | *refusal: "I couldn't find that information in the invoice."* |

```bash
python -m scripts.evaluate
```

The script prints a PASS/FAIL table with the model's answers and an overall score. It exits with code `1` if any case fails, so it can serve as a regression gate.

## Design Decisions

- **LangGraph instead of `RetrievalQA`.** An explicit state graph makes each step visible, testable and replaceable. New nodes (a re-ranker, an answer validator, a "needs OCR" branch) slot in without rewriting the chain.
- **Custom prompt.** The default QA prompts are written for open-ended prose. Invoices need exact values, so the prompt asks for the value *as written*, forbids guessing, and uses a fixed refusal string that the evaluation can check.
- **`temperature=0`.** Extraction should be deterministic and repeatable.
- **Large chunks, small k.** Invoices are short and full of label/value pairs. Larger chunks keep related fields together, and `k=3` usually covers the whole document while keeping the prompt small.
- **In-memory FAISS.** One invoice is active at a time, so a local index is fast, free and needs no infrastructure.
- **Fail loudly at the boundaries.** Missing files, image-only PDFs, empty questions and queries before indexing all raise clear errors, which the UI shows to the user.

## Limitations & Roadmap

- [ ] **OCR for scanned invoices** (e.g. Tesseract or a vision model), which are currently rejected with a clear message.
- [ ] **Multi-invoice search**: index many invoices with metadata filters (vendor, date range).
- [ ] **Structured extraction**: return a validated JSON schema (Pydantic) for all key fields in one call.
- [ ] **Table-aware parsing** for complex line-item layouts.
- [ ] **Persistent vector store** (e.g. pgvector or Chroma) and embedding caching.
- [ ] **Model-agnostic backends** (Anthropic, Azure OpenAI, local models via Ollama).

## Tech Stack

| Layer | Technology |
|---|---|
| LLM | OpenAI GPT-4o |
| Embeddings | OpenAI `text-embedding-3-small` |
| Orchestration | LangGraph, LangChain |
| Vector store | FAISS |
| PDF processing | PyMuPDF |
| UI | Streamlit |
| Packaging | Docker |
