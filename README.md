# DocuSense - Local Document Q&A and Policy Retrieval Pipeline

A local Retrieval-Augmented Generation (RAG) retrieval backend built with Python, FastAPI, FAISS, and Sentence-Transformers. It extracts text from PDF files on disk, splits it into overlapping chunks with page metadata, indexes normalized embeddings locally, and serves grounded context with a similarity cutoff so out-of-scope queries do not trigger guesses.

## Architecture & Flowcharts

### End-to-End System Flowchart

```mermaid
flowchart TD
    A[PDF Files in docs/] --> B[ingest.py - pypdf Reader]
    B --> C[Recursive Splitter - 550 chars, 100 overlap]
    C --> D[Records: source, page, text]
    D --> E[SentenceTransformer: all-MiniLM-L6-v2]
    E --> F[L2-Normalized Embeddings]
    F --> G[FAISS IndexFlatIP]
    G --> H[(index.faiss)]
    D --> I[(metadata.json)]

    J[Client POST /query] --> K[app.py - FastAPI]
    K --> L[Embed Query - Normalized]
    L --> M[FAISS Top-K Search]
    H -.-> M
    I -.-> N[Metadata Lookup]
    M --> O{score >= 0.35?}
    O -- No --> P[Fallback: Not found in the indexed documents.]
    O -- Yes --> N
    N --> Q[Formatted Context + Citations JSON]
