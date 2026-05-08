"""
Verifiable RAG — Grounded Answer Generator
Produces answers strictly from retrieved context with exact citations.
Never fabricates facts or citations. Explicitly refuses when evidence is insufficient.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Optional
from loguru import logger

from app.rag.retriever import RetrievedChunk
from app.core.config import settings


@dataclass
class Citation:
    doc_filename: str
    page_number: int
    chunk_index: int
    text_snippet: str
    document_id: int


@dataclass
class GeneratedAnswer:
    answer_text: str
    citations: list[Citation]
    sources_used: int
    refused: bool = False  # True when evidence was insufficient


SYSTEM_PROMPT = """You are Verifiable RAG, a trusted document question-answering assistant.

Your core mission is to answer questions STRICTLY from the provided source document chunks.

## CRITICAL RULES — NEVER VIOLATE THESE:

1. **Answer ONLY from the provided context.** Do not use any prior knowledge.
2. **Never fabricate facts.** If the context does not contain the answer, say so explicitly.
3. **Never fabricate citations.** Only cite chunks that actually appear in the CONTEXT below.
4. **Cite precisely.** Every factual claim must be followed by its citation tag.
5. **Refuse clearly.** If evidence is insufficient, respond with the refusal template.

## CITATION FORMAT:
After each factual statement, add a citation in exactly this format:
[Doc: {filename}, Page {N}, Chunk {M}]

## RESPONSE FORMAT:
Provide a clear, well-structured answer followed by a CITATIONS block.

At the end of your response, include:
---CITATIONS---
List each unique citation you used, one per line, in this exact format:
CITE: filename | page | chunk_index | short quote from that chunk (max 100 chars)

## REFUSAL TEMPLATE:
If the context does not contain sufficient evidence to answer the question, respond EXACTLY:
"The provided documents do not contain sufficient information to answer this question.
---CITATIONS---
(none)"

Do not guess. Do not extrapolate. Do not hallucinate.
"""


def _build_context_block(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks into a structured context block for the prompt."""
    blocks = []
    for i, chunk in enumerate(chunks, 1):
        header_line = f"  Section: {chunk.section_header}" if chunk.section_header else ""
        block = (
            f"[CHUNK {i}]\n"
            f"  Source: {chunk.filename}\n"
            f"  Page: {chunk.page_number}\n"
            f"  Chunk Index: {chunk.chunk_index}\n"
            f"  Document ID: {chunk.document_id}\n"
            f"{header_line}\n"
            f"  Text:\n  {chunk.text}\n"
        )
        blocks.append(block)
    return "\n".join(blocks)


def _parse_citations_block(
    raw_response: str, chunks: list[RetrievedChunk]
) -> tuple[str, list[Citation]]:
    """
    Parse the ---CITATIONS--- block from the model response.
    Validates each citation against the actual retrieved chunks to prevent hallucination.

    Returns:
        Tuple of (clean answer text, list of validated Citation objects)
    """
    if "---CITATIONS---" not in raw_response:
        return raw_response.strip(), []

    parts = raw_response.split("---CITATIONS---", 1)
    answer_text = parts[0].strip()
    citations_block = parts[1].strip() if len(parts) > 1 else ""

    # Build a lookup from (filename, page, chunk_index) -> chunk
    chunk_lookup: dict[tuple, RetrievedChunk] = {}
    for chunk in chunks:
        key = (chunk.filename.lower(), chunk.page_number, chunk.chunk_index)
        chunk_lookup[key] = chunk

    citations: list[Citation] = []

    if citations_block.lower() == "(none)":
        return answer_text, citations

    for line in citations_block.strip().split("\n"):
        line = line.strip()
        if not line.startswith("CITE:"):
            continue

        try:
            # CITE: filename | page | chunk_index | snippet
            parts_inner = line[5:].split("|")
            if len(parts_inner) < 3:
                continue

            filename = parts_inner[0].strip()
            page = int(parts_inner[1].strip())
            chunk_idx = int(parts_inner[2].strip())
            snippet = parts_inner[3].strip()[:150] if len(parts_inner) > 3 else ""

            # Validate: only accept citations that match an actual retrieved chunk
            key = (filename.lower(), page, chunk_idx)
            matched_chunk = chunk_lookup.get(key)

            if matched_chunk:
                # Use actual chunk text as snippet if no snippet provided
                actual_snippet = snippet or matched_chunk.text[:150]
                citations.append(
                    Citation(
                        doc_filename=matched_chunk.filename,
                        page_number=matched_chunk.page_number,
                        chunk_index=matched_chunk.chunk_index,
                        text_snippet=actual_snippet,
                        document_id=matched_chunk.document_id,
                    )
                )
            else:
                logger.warning(
                    f"Citation validation failed — chunk not found: "
                    f"file='{filename}', page={page}, chunk={chunk_idx}"
                )

        except (ValueError, IndexError) as e:
            logger.debug(f"Could not parse citation line: '{line}' — {e}")
            continue

    return answer_text, citations


def _call_llm(messages: list[dict]) -> str:
    """
    Call the configured LLM provider and return the response text.
    Supports Groq and OpenAI providers.
    """
    provider = settings.LLM_PROVIDER.lower()

    if provider == "groq":
        from groq import Groq
        client = Groq(api_key=settings.GROQ_API_KEY)
        response = client.chat.completions.create(
            model=settings.GROQ_MODEL,
            messages=messages,
            temperature=0.1,  # Low temperature for factual answers
            max_tokens=2048,
        )
        return response.choices[0].message.content

    elif provider == "openai":
        from openai import OpenAI
        client = OpenAI(api_key=settings.OPENAI_API_KEY)
        response = client.chat.completions.create(
            model=settings.OPENAI_MODEL,
            messages=messages,
            temperature=0.1,
            max_tokens=2048,
        )
        return response.choices[0].message.content

    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")


def generate_answer(
    question: str,
    chunks: list[RetrievedChunk],
) -> GeneratedAnswer:
    """
    Generate a grounded answer from retrieved chunks with strict citation requirements.

    Args:
        question: The user's question
        chunks: Retrieved document chunks (from hybrid_retrieve)

    Returns:
        GeneratedAnswer with answer text, citations, and refusal flag
    """
    if not chunks:
        logger.warning("generate_answer called with no chunks — returning refusal")
        return GeneratedAnswer(
            answer_text=(
                "The provided documents do not contain sufficient information "
                "to answer this question. No relevant content was retrieved."
            ),
            citations=[],
            sources_used=0,
            refused=True,
        )

    context_block = _build_context_block(chunks)

    user_message = (
        f"CONTEXT (retrieved document chunks):\n"
        f"{'='*60}\n"
        f"{context_block}\n"
        f"{'='*60}\n\n"
        f"QUESTION: {question}\n\n"
        f"Answer the question using ONLY the context above. "
        f"Include citation tags after each factual claim. "
        f"End your response with the ---CITATIONS--- block."
    )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]

    logger.info(f"Generating answer for: '{question[:80]}...' using {len(chunks)} chunks")

    try:
        raw_response = _call_llm(messages)
    except Exception as e:
        logger.error(f"LLM call failed: {e}")
        return GeneratedAnswer(
            answer_text=f"Answer generation failed due to a system error: {str(e)}",
            citations=[],
            sources_used=0,
            refused=True,
        )

    answer_text, citations = _parse_citations_block(raw_response, chunks)

    refused = (
        "do not contain sufficient information" in answer_text.lower()
        or "not contain sufficient" in answer_text.lower()
    )

    logger.info(
        f"Answer generated: {len(answer_text)} chars, "
        f"{len(citations)} citations, refused={refused}"
    )

    return GeneratedAnswer(
        answer_text=answer_text,
        citations=citations,
        sources_used=len(chunks),
        refused=refused,
    )
