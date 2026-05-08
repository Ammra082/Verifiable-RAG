"""
Verifiable RAG — Confidence Evaluator
Runs a second LLM pass to assess how well the generated answer
is supported by the retrieved evidence. Returns a 0-100 score,
a label (High/Partial/Low), and a human-readable reason.
"""

import json
import re
from dataclasses import dataclass
from loguru import logger

from app.rag.retriever import RetrievedChunk
from app.rag.generator import GeneratedAnswer, _call_llm


@dataclass
class ConfidenceResult:
    confidence_score: float  # 0.0 - 100.0
    confidence_label: str    # "High", "Partial", "Low"
    confidence_reason: str


EVALUATOR_SYSTEM_PROMPT = """You are a strict evidence evaluator for an AI system.
Your job is to assess how well a generated answer is supported by retrieved source material.

You will be given:
1. A QUESTION
2. Retrieved CONTEXT chunks
3. A generated ANSWER

Evaluate the answer on these dimensions:
- Retrieval Relevance: Are the retrieved chunks actually relevant to the question?
- Source Support: Does the answer's content appear in the source chunks?
- Citation Coverage: Are claims backed by citations?
- Overclaiming: Does the answer make claims beyond what the sources support?

Output ONLY a JSON object in this exact format (no other text):
{
  "score": <integer 0-100>,
  "label": "<High|Partial|Low>",
  "reason": "<1-2 sentence explanation of the score>"
}

Scoring guide:
- 80-100 (High): The generated answer correctly reflects the information in the source chunks. Minor rephrasing is acceptable as long as facts remain accurate.
- 50-79 (Partial): The answer uses the sources but includes some assumptions not directly found in the chunks, or misses some key context.
- 0-49 (Low): The answer directly contradicts the sources, hallucinates major facts completely absent from the chunks, or the chunks are entirely irrelevant.

Note: Focus ONLY on factual alignment. If the answer accurately summarizes the chunks to answer the question, give it a High score (80-100).
"""


def evaluate_confidence(
    question: str,
    answer: GeneratedAnswer,
    chunks: list[RetrievedChunk],
) -> ConfidenceResult:
    """
    Evaluate the confidence of a generated answer against its source evidence.

    Args:
        question: Original user question
        answer: The GeneratedAnswer produced by generate_answer()
        chunks: The retrieved chunks that were used for generation

    Returns:
        ConfidenceResult with score, label, and reason
    """
    # Short-circuit for refused answers
    if answer.refused or not chunks:
        return ConfidenceResult(
            confidence_score=0.0,
            confidence_label="Low",
            confidence_reason=(
                "No relevant document content was found to support this answer. "
                "The system correctly refused to answer without evidence."
            ),
        )

    # Build context summary for evaluator (top 6 chunks to provide sufficient context)
    context_summary = "\n".join([
        f"[Chunk {i+1} — {c.filename}, p.{c.page_number}]: {c.text}"
        for i, c in enumerate(chunks[:6])
    ])

    citations_summary = (
        "\n".join([
            f"- {c.doc_filename}, Page {c.page_number}, Chunk {c.chunk_index}: "
            f"\"{c.text_snippet[:100]}\""
            for c in answer.citations
        ])
        if answer.citations
        else "(No citations attached)"
    )

    user_message = (
        f"QUESTION: {question}\n\n"
        f"RETRIEVED CONTEXT (sample):\n{context_summary}\n\n"
        f"GENERATED ANSWER:\n{answer.answer_text}\n\n"
        f"CITATIONS PROVIDED:\n{citations_summary}\n\n"
        f"Evaluate the confidence and return the JSON response."
    )

    messages = [
        {"role": "system", "content": EVALUATOR_SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]

    logger.info("Running confidence evaluation...")

    try:
        raw = _call_llm(messages)

        # Extract JSON from response (handle markdown code blocks)
        json_match = re.search(r"\{[^{}]+\}", raw, re.DOTALL)
        if not json_match:
            raise ValueError("No JSON object found in evaluator response")

        data = json.loads(json_match.group())

        score = max(0.0, min(100.0, float(data.get("score", 0))))
        label_raw = str(data.get("label", "Low")).strip()

        # Normalize label
        if label_raw.lower() in ("high", "partial", "low"):
            label = label_raw.capitalize()
        elif score >= 80:
            label = "High"
        elif score >= 50:
            label = "Partial"
        else:
            label = "Low"

        reason = str(data.get("reason", "Evaluation completed."))[:500]

        logger.info(
            f"Confidence evaluation: score={score}, label={label}, reason={reason[:80]}"
        )

        return ConfidenceResult(
            confidence_score=score,
            confidence_label=label,
            confidence_reason=reason,
        )

    except Exception as e:
        logger.error(f"Confidence evaluation failed: {e}")

        # Fallback: heuristic scoring based on citation count and chunk count
        citation_count = len(answer.citations)
        chunk_count = len(chunks)
        heuristic_score = min(100.0, (citation_count / max(chunk_count, 1)) * 80)

        if heuristic_score >= 60:
            label = "Partial"
        else:
            label = "Low"

        return ConfidenceResult(
            confidence_score=round(heuristic_score, 1),
            confidence_label=label,
            confidence_reason=(
                f"Automated evaluation unavailable. "
                f"Heuristic: {citation_count} citation(s) across {chunk_count} source chunk(s)."
            ),
        )
