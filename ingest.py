import os
import json
import faiss
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

CHUNK_SIZE = 550
CHUNK_OVERLAP = 100
INDEX_PATH = "index.faiss"
META_PATH = "metadata.json"
MODEL_NAME = "all-MiniLM-L6-v2"


def recursive_split(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    """Split text by paragraphs, then newlines, then sentences/spaces with overlap."""
    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []

    chunks = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            # Prefer breaking on paragraph, newline, sentence, or space
            for sep in ["\n\n", "\n", ". ", " "]:
                idx = text.rfind(sep, start, end)
                if idx != -1 and idx > start + int(chunk_size * 0.5):
                    end = idx + len(sep)
                    break
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= length:
            break
        start = max(end - overlap, start + 1)
    return chunks


def build_index(pdf_folder: str = "docs"):
    model = SentenceTransformer(MODEL_NAME)
    records = []

    if not os.path.isdir(pdf_folder):
        raise FileNotFoundError(f"Folder '{pdf_folder}' not found. Add PDF files there first.")

    for filename in sorted(os.listdir(pdf_folder)):
        if not filename.lower().endswith(".pdf"):
            continue
        path = os.path.join(pdf_folder, filename)
        reader = PdfReader(path)
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            for chunk in recursive_split(text):
                records.append({
                    "source": filename,
                    "page": page_num,
                    "text": chunk
                })

    if not records:
        raise ValueError("No text extracted from PDFs.")

    embeddings = model.encode([r["text"] for r in records], normalize_embeddings=True)
    embeddings = np.asarray(embeddings, dtype="float32")

    # Inner product on normalized vectors equals cosine similarity
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, INDEX_PATH)
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"Indexed {len(records)} chunks from '{pdf_folder}'.")


if __name__ == "__main__":
    build_index()
