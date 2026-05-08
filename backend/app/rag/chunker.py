"""
Verifiable RAG — Structure-Aware Document Chunker
Produces chunks that respect page boundaries and section headers,
with configurable overlap to preserve context across boundaries.
"""

from dataclasses import dataclass
from typing import Optional
from loguru import logger
from app.rag.extractor import ExtractedDocument, PageContent
from app.core.config import settings


def _sanitize(text: str) -> str:
    """Strip lone surrogate characters from PDF-extracted text.
    Some PDFs produce surrogates when their encoding is broken."""
    if not text:
        return ""
    return text.encode('utf-8', errors='replace').decode('utf-8', errors='replace')


@dataclass
class DocumentChunkData:
    """A single chunk ready for embedding and storage."""
    user_id: int
    document_id: int
    filename: str
    page_number: int
    chunk_index: int  # global across document
    section_header: Optional[str]
    text: str
    char_count: int

    def to_citation(self) -> str:
        return f"[Doc: {self.filename}, Page {self.page_number}, Chunk {self.chunk_index}]"

    def to_chroma_metadata(self) -> dict:
        return {
            "user_id": str(self.user_id),
            "document_id": str(self.document_id),
            "filename": self.filename,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "section_header": self.section_header or "",
        }


def _split_into_sentences(text: str) -> list[str]:
    """Basic sentence splitter that preserves paragraph structure."""
    import re
    # Split on sentence boundaries while keeping structure
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
    return [s.strip() for s in sentences if s.strip()]


def _split_page_into_chunks(
    page_text: str,
    chunk_size: int,
    chunk_overlap: int,
    section_header: Optional[str],
    page_number: int,
    user_id: int,
    document_id: int,
    filename: str,
    start_chunk_index: int,
) -> list[DocumentChunkData]:
    """
    Split a single page's text into overlapping chunks.
    Tries to split at sentence boundaries rather than arbitrary character positions.
    """
    if not page_text.strip():
        return []

    chunks = []
    sentences = _split_into_sentences(page_text)
    current_chunk = []
    current_length = 0
    chunk_index = start_chunk_index

    for sentence in sentences:
        sentence_len = len(sentence)

        if current_length + sentence_len > chunk_size and current_chunk:
            # Emit current chunk
            chunk_text = _sanitize(" ".join(current_chunk).strip())
            if chunk_text:
                chunks.append(
                    DocumentChunkData(
                        user_id=user_id,
                        document_id=document_id,
                        filename=filename,
                        page_number=page_number,
                        chunk_index=chunk_index,
                        section_header=section_header,
                        text=chunk_text,
                        char_count=len(chunk_text),
                    )
                )
                chunk_index += 1

            # Start new chunk with overlap: keep last N chars worth of sentences
            overlap_sentences = []
            overlap_len = 0
            for prev_sentence in reversed(current_chunk):
                if overlap_len + len(prev_sentence) <= chunk_overlap:
                    overlap_sentences.insert(0, prev_sentence)
                    overlap_len += len(prev_sentence)
                else:
                    break

            current_chunk = overlap_sentences
            current_length = overlap_len

        current_chunk.append(sentence)
        current_length += sentence_len

    # Emit the last chunk
    if current_chunk:
        chunk_text = _sanitize(" ".join(current_chunk).strip())
        if chunk_text and len(chunk_text) > 20:  # skip tiny trailing fragments
            chunks.append(
                DocumentChunkData(
                    user_id=user_id,
                    document_id=document_id,
                    filename=filename,
                    page_number=page_number,
                    chunk_index=chunk_index,
                    section_header=section_header,
                    text=chunk_text,
                    char_count=len(chunk_text),
                )
            )

    return chunks


def chunk_document(
    extracted: ExtractedDocument,
    user_id: int,
    document_id: int,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[DocumentChunkData]:
    """
    Chunk an extracted document into overlapping, structure-aware segments.

    Strategy:
    1. Process each page independently to preserve page boundaries
    2. Track current section header from detected headers
    3. Split page text using sentence-boundary-aware splitting
    4. Maintain overlap between chunks for context continuity
    5. Assign global chunk_index across the whole document

    Args:
        extracted: Output from extract_pdf()
        user_id: Owner's user ID
        document_id: Document DB record ID
        chunk_size: Max chars per chunk (defaults to config)
        chunk_overlap: Overlap chars between chunks (defaults to config)

    Returns:
        List of DocumentChunkData ready for embedding
    """
    chunk_size = chunk_size or settings.CHUNK_SIZE
    chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP

    all_chunks: list[DocumentChunkData] = []
    global_chunk_index = 0
    current_header: Optional[str] = None

    logger.info(
        f"Chunking '{extracted.filename}' — "
        f"{extracted.page_count} pages, "
        f"chunk_size={chunk_size}, overlap={chunk_overlap}"
    )

    for page in extracted.pages:
        # Update current section header if page has headers
        if page.headers:
            current_header = page.headers[0]  # Use first detected header

        if not page.text.strip():
            logger.debug(f"  Page {page.page_number}: empty, skipping")
            continue

        page_chunks = _split_page_into_chunks(
            page_text=page.text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            section_header=current_header,
            page_number=page.page_number,
            user_id=user_id,
            document_id=document_id,
            filename=extracted.filename,
            start_chunk_index=global_chunk_index,
        )

        global_chunk_index += len(page_chunks)
        all_chunks.extend(page_chunks)

        logger.debug(
            f"  Page {page.page_number}: {len(page_chunks)} chunks "
            f"(header: {current_header or 'none'})"
        )

    logger.info(
        f"Chunking complete: '{extracted.filename}' → {len(all_chunks)} total chunks"
    )
    return all_chunks
