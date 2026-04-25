import os
from typing import Any

import fitz
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_pdf(
    pdf_path: str,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> list[dict[str, Any]]:
    """Read a PDF and return text chunks enriched with page metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    source_name = os.path.basename(pdf_path)
    source_path = os.path.abspath(pdf_path)
    doc = fitz.open(pdf_path)
    chunks: list[dict[str, Any]] = []

    try:
        for page_index in range(doc.page_count):
            page = doc.load_page(page_index)
            page_text = page.get_text("text").strip()
            if not page_text:
                continue

            split_chunks = splitter.split_text(page_text)
            for chunk_index, chunk_text in enumerate(split_chunks):
                cleaned = " ".join(chunk_text.split()).strip()
                if not cleaned:
                    continue

                chunks.append(
                    {
                        "text": cleaned,
                        "source": source_name,
                        "source_path": source_path,
                        "page": page_index + 1,
                        "chunk_id": f"{source_name}-p{page_index + 1}-c{chunk_index + 1}",
                        "char_count": len(cleaned),
                    }
                )
    finally:
        doc.close()

    return chunks
