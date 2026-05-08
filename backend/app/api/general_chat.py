"""
Verifiable RAG — Web-Grounded General Chat API
POST /api/chat/general

Instead of answering from LLM training memory, this endpoint:
1. Searches the web (DuckDuckGo) for relevant real-time sources
2. Grounds the LLM answer STRICTLY in those sources
3. Returns citations with real URLs — like Perplexity AI
"""
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from loguru import logger
from typing import Optional

from app.auth.dependencies import get_current_user
from app.models.user import User
from app.rag.web_search import web_search, build_web_context

router = APIRouter(prefix="/api/chat", tags=["General Chat"])


class GeneralChatRequest(BaseModel):
    question: str
    history: list = []


class WebCitation(BaseModel):
    index: int
    title: str
    url: str
    snippet: str


class GeneralChatResponse(BaseModel):
    answer: str
    web_citations: list[WebCitation] = []
    sources_searched: int = 0
    mode: str = "web_grounded"


WEB_GROUNDED_PROMPT = """You are Verifiable RAG — a research assistant that answers questions using ONLY the web sources provided below.

RULES:
1. Base your answer STRICTLY on the web sources below. Do not use knowledge outside of them.
2. Cite every factual claim with [Source N] where N is the source number.
3. If the sources don't contain enough information to answer confidently, say: "The retrieved sources don't fully cover this topic. Based on sources: [cite what you found]..."
4. Be clear, structured, and thorough.
5. At the end, always include a "Sources used:" line listing the source numbers you referenced.

WEB SOURCES:
{context}

QUESTION: {question}

Answer (with [Source N] citations):"""

FALLBACK_PROMPT = """You are a helpful, knowledgeable AI assistant. Answer the following question clearly and thoroughly based on your training knowledge.

Question: {question}"""


def _call_llm(messages: list) -> str:
    from app.core.config import settings
    provider = settings.LLM_PROVIDER.lower()
    if provider == "groq":
        from groq import Groq
        client = Groq(api_key=settings.GROQ_API_KEY)
        resp = client.chat.completions.create(
            model=settings.GROQ_MODEL,
            messages=messages,
            temperature=0.3,
            max_tokens=2048,
        )
        return resp.choices[0].message.content
    elif provider == "openai":
        from openai import OpenAI
        client = OpenAI(api_key=settings.OPENAI_API_KEY)
        resp = client.chat.completions.create(
            model=settings.OPENAI_MODEL,
            messages=messages,
            temperature=0.3,
            max_tokens=2048,
        )
        return resp.choices[0].message.content
    raise ValueError("Unsupported provider: {}".format(provider))


@router.post("/general", response_model=GeneralChatResponse)
def general_chat(
    request: GeneralChatRequest,
    current_user: User = Depends(get_current_user),
) -> GeneralChatResponse:
    """
    Web-grounded chat — searches the web for real sources, then generates
    a cited answer grounded in those sources. Like Perplexity AI.
    """
    q = request.question.strip()
    if not q:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Question cannot be empty")

    try:
        # 1. Search the web
        results = web_search(q, max_results=5)

        # 2. Build grounded or fallback prompt
        if results:
            context = build_web_context(results)
            user_content = WEB_GROUNDED_PROMPT.format(context=context, question=q)
            mode = "web_grounded"
        else:
            user_content = FALLBACK_PROMPT.format(question=q)
            mode = "web_fallback"

        # 3. Build message list (include recent history for multi-turn)
        messages = [{"role": "system", "content": (
            "You are Verifiable RAG — a research assistant that provides cited, "
            "source-backed answers. Always cite your sources."
        )}]
        for msg in request.history[-10:]:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": user_content})

        # 4. Generate answer
        answer = _call_llm(messages)

        # 5. Build citation objects
        citations = [
            WebCitation(
                index=i + 1,
                title=r.title,
                url=r.url,
                snippet=r.snippet[:200],
            )
            for i, r in enumerate(results)
        ]

        logger.info("Web chat: user={} q='{}' sources={} mode={}".format(
            current_user.id, q[:50], len(results), mode
        ))

        return GeneralChatResponse(
            answer=answer,
            web_citations=citations,
            sources_searched=len(results),
            mode=mode,
        )

    except Exception as e:
        logger.error("Web chat failed for user {}: {}".format(current_user.id, e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Chat failed: {}".format(str(e)),
        )
