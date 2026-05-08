"""
Verifiable RAG — PDF Text Extractor
Uses PyMuPDF (fitz) for page-by-page extraction with header detection.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import fitz  # PyMuPDF
from loguru import logger


@dataclass
class PageContent:
    """Represents extracted content from a single PDF page."""
    page_number: int  # 1-indexed
    text: str
    headers: list[str] = field(default_factory=list)
    char_count: int = 0
    word_count: int = 0

    def __post_init__(self):
        self.char_count = len(self.text)
        self.word_count = len(self.text.split())


@dataclass
class ExtractedDocument:
    """Full extraction result for a PDF file."""
    filepath: str
    filename: str
    page_count: int
    pages: list[PageContent]
    total_chars: int = 0
    total_words: int = 0

    def __post_init__(self):
        self.total_chars = sum(p.char_count for p in self.pages)
        self.total_words = sum(p.word_count for p in self.pages)


# Patterns that commonly indicate headers/section titles
HEADER_PATTERNS = [
    re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE),           # Markdown-style
    re.compile(r"^([A-Z][A-Z\s]{4,}):?\s*$", re.MULTILINE),   # ALL CAPS
    re.compile(r"^\d+\.\s+[A-Z].+$", re.MULTILINE),           # Numbered: "1. Introduction"
    re.compile(r"^[IVX]+\.\s+.+$", re.MULTILINE),              # Roman numerals
    re.compile(r"^(Chapter|Section|Part)\s+\d+", re.MULTILINE | re.IGNORECASE),
]


def detect_headers(text: str) -> list[str]:
    """Extract potential section headers from page text."""
    headers = []
    for pattern in HEADER_PATTERNS:
        for match in pattern.finditer(text):
            header = match.group().strip()
            if len(header) > 3 and len(header) < 200:
                headers.append(header)
    return list(dict.fromkeys(headers))  # deduplicate, preserve order


def clean_text(text: str) -> str:
    """Clean extracted PDF text: fix common artifacts."""
    # Remove excessive whitespace but preserve paragraph breaks
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    # Remove page headers/footers that are just numbers
    text = re.sub(r"^\s*\d+\s*$", "", text, flags=re.MULTILINE)
    # Fix hyphenated line breaks (common in PDFs)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    return text.strip()


def extract_pdf(filepath: str | Path) -> ExtractedDocument:
    """
    Extract text from a PDF file page by page using PyMuPDF.
    Returns an ExtractedDocument with per-page content and detected headers.

    Args:
        filepath: Path to the PDF file

    Returns:
        ExtractedDocument with full provenance data

    Raises:
        ValueError: If file is not a valid PDF
        FileNotFoundError: If file does not exist
    """
    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(f"PDF file not found: {filepath}")

    if filepath.suffix.lower() != ".pdf":
        raise ValueError(f"File is not a PDF: {filepath.name}")

    logger.info(f"Extracting PDF: {filepath.name}")

    try:
        doc = fitz.open(str(filepath))
    except Exception as e:
        raise ValueError(f"Failed to open PDF: {e}") from e

    pages: list[PageContent] = []

    for page_num in range(len(doc)):
        page = doc[page_num]

        # Extract text with layout preservation
        raw_text = page.get_text("text")  # type: ignore

        if not raw_text.strip():
            # Fallback for image-heavy pages — try HTML extraction
            raw_text = page.get_text("html")  # type: ignore
            # Strip HTML tags
            raw_text = re.sub(r"<[^>]+>", " ", raw_text)

        cleaned = clean_text(raw_text)
        headers = detect_headers(cleaned)

        page_content = PageContent(
            page_number=page_num + 1,
            text=cleaned,
            headers=headers,
        )
        pages.append(page_content)

        logger.debug(
            f"  Page {page_num + 1}/{len(doc)}: "
            f"{page_content.char_count} chars, "
            f"{len(headers)} headers detected"
        )

    doc.close()

    result = ExtractedDocument(
        filepath=str(filepath),
        filename=filepath.name,
        page_count=len(pages),
        pages=pages,
    )

    logger.info(
        f"Extraction complete: {filepath.name} — "
        f"{result.page_count} pages, {result.total_words} words"
    )
    return result
