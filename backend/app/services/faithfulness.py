"""
Verifiable RAG — Answer Faithfulness Scorer
Uses LLM-as-Judge to evaluate if the answer is actually supported by retrieved chunks.
Returns a score 0-100 and reason.
"""
import json
from loguru import logger


FAITHFULNESS_PROMPT = """You are an impartial evaluator assessing whether an AI answer is faithful to its source documents.

RETRIEVED CONTEXT:
{context}

QUESTION: {question}

AI ANSWER: {answer}

Evaluate faithfulness: does every factual claim in the answer appear in the retrieved context above?

Score 0-100:
- 90-100: Every claim is directly supported by context
- 70-89: Most claims supported, minor additions from general knowledge
- 50-69: About half the claims are supported
- 30-49: Few claims supported, significant unsupported content
- 0-29: Answer is largely not supported by the provided context

Respond with ONLY valid JSON (no markdown):
{{"score": <integer 0-100>, "label": "<Faithful|Mostly Faithful|Partial|Mostly Hallucinated|Hallucinated>", "reason": "<one sentence>"}}"""


def score_faithfulness(
    question: str,
    answer: str,
    chunks: list,
) -> dict:
    """
    Score answer faithfulness using LLM-as-Judge.
    Returns dict with score, label, reason. Never raises — returns defaults on failure.
    """
    try:
        from app.core.config import settings

        # Build context from chunks (cap at 3000 chars to keep prompt small)
        context_parts = []
        total = 0
        for i, chunk in enumerate(chunks[:6], 1):
            text = chunk.text if hasattr(chunk, "text") else chunk.get("text", "")
            snippet = text[:500]
            context_parts.append(f"[Chunk {i}] {snippet}")
            total += len(snippet)
            if total > 3000:
                break

        if not context_parts:
            return {"score": 0, "label": "Unknown", "reason": "No context available to evaluate against."}

        context = "\n\n".join(context_parts)
        prompt = FAITHFULNESS_PROMPT.format(
            context=context,
            question=question[:300],
            answer=answer[:1000],
        )

        provider = settings.LLM_PROVIDER.lower()
        if provider == "groq":
            from groq import Groq
            client = Groq(api_key=settings.GROQ_API_KEY)
            resp = client.chat.completions.create(
                model=settings.GROQ_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=150,
            )
            raw = resp.choices[0].message.content.strip()
        elif provider == "openai":
            from openai import OpenAI
            client = OpenAI(api_key=settings.OPENAI_API_KEY)
            resp = client.chat.completions.create(
                model=settings.OPENAI_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=150,
            )
            raw = resp.choices[0].message.content.strip()
        else:
            return {"score": 0, "label": "Unknown", "reason": "Unsupported provider."}

        # Parse JSON response
        # Handle markdown code blocks if LLM wraps it
        raw = raw.strip("` \n")
        if raw.startswith("json"):
            raw = raw[4:].strip()

        result = json.loads(raw)
        score = max(0, min(100, int(result.get("score", 0))))
        label = result.get("label", "Unknown")
        reason = result.get("reason", "")

        logger.info("Faithfulness score: {}/100 ({})".format(score, label))
        return {"score": score, "label": label, "reason": reason}

    except Exception as e:
        logger.warning("Faithfulness scoring failed: {}".format(e))
        return {"score": -1, "label": "Unknown", "reason": "Scoring unavailable."}
