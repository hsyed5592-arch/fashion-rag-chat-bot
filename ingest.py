import hashlib
from pathlib import Path
from typing import TypedDict

import fitz
import lancedb
from llama_index.core.schema import TextNode

from rag import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DB_DIR,
    PDF_DIR,
    TABLE_NAME,
    get_embedding_model,
)


class PageText(TypedDict):
    text: str
    source: str
    page: int


def extract_pages(pdf_path: Path) -> list[PageText]:
    pages: list[PageText] = []
    with fitz.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append(
                    {
                        "text": text,
                        "source": pdf_path.name,
                        "page": page_number,
                    }
                )
    return pages


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between 0 and chunk_size - 1.")

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks


def ingest_pdfs() -> tuple[int, int]:
    pdf_paths = sorted(PDF_DIR.glob("*.pdf"))
    if not pdf_paths:
        raise RuntimeError(f"No PDF files found in {PDF_DIR}.")

    chunks: list[dict] = []
    for pdf_path in pdf_paths:
        for page in extract_pages(pdf_path):
            for chunk_number, text in enumerate(chunk_text(page["text"])):
                node = TextNode(
                    text=text,
                    metadata={
                        "source": page["source"],
                        "page": page["page"],
                        "chunk": chunk_number,
                    },
                )
                chunk_id = hashlib.sha256(
                    f"{page['source']}:{page['page']}:{chunk_number}:{text}".encode("utf-8")
                ).hexdigest()
                chunks.append(
                    {
                        "id": chunk_id,
                        "text": node.text,
                        "source": node.metadata["source"],
                        "page": node.metadata["page"],
                    }
                )

    if not chunks:
        raise RuntimeError("No searchable text was found in the PDFs.")

    vectors = get_embedding_model().encode(
        [chunk["text"] for chunk in chunks],
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    records = [
        {**chunk, "vector": vector.tolist()}
        for chunk, vector in zip(chunks, vectors)
    ]

    DB_DIR.mkdir(parents=True, exist_ok=True)
    db = lancedb.connect(str(DB_DIR))
    if TABLE_NAME in db.table_names():
        db.drop_table(TABLE_NAME, ignore_missing=True)
    db.create_table(TABLE_NAME, data=records)
    return len(pdf_paths), len(chunks)


if __name__ == "__main__":
    pdf_count, chunk_count = ingest_pdfs()
    print(f"Indexed {chunk_count} chunks from {pdf_count} PDF(s) in {DB_DIR}.")
