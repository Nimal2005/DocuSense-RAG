# DocuSense - Local Document Q&A and Policy Retrieval Pipeline

A local Retrieval-Augmented Generation (RAG) retrieval pipeline built in Python, FastAPI, FAISS, and Sentence-Transformers.

## Features
- Recursive character chunking (550 chars, 100 char overlap) preserving paragraph, line, and sentence boundaries.
- Cosine-similarity search via local FAISS (`IndexFlatIP` on normalized embeddings).
- Similarity threshold cutoff (`0.35`) to prevent unsupported answers on out-of-scope queries.
- Source filename and page-number citations returned with every retrieved chunk.

## Quick Start
1. Create a virtual environment and install dependencies:
   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Put your PDF files in a `docs/` folder.
3. Build the local FAISS index:
   ```powershell
   python ingest.py
   ```
4. Run the FastAPI server:
   ```powershell
   uvicorn app:app --reload
   ```
