"""
Verifiable RAG — PDF Export API
GET /api/export/session/{session_id}  — download chat session as PDF report
GET /api/export/session/{session_id}/messages — get messages for export preview
"""
import json
import io
from datetime import datetime
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.auth.dependencies import get_current_user
from app.models.user import User
from app.models.chat import ChatSession, ChatMessage

router = APIRouter(prefix="/api/export", tags=["Export"])


def _safe(text: str, max_len: int = 0) -> str:
    """Sanitize text for PDF — remove surrogates, truncate if needed."""
    if not isinstance(text, str):
        text = str(text)
    text = text.encode("utf-8", errors="replace").decode("utf-8", errors="replace")
    if max_len and len(text) > max_len:
        text = text[:max_len] + "..."
    return text


def _build_pdf(session: ChatSession, messages: list, username: str) -> bytes:
    """Build a PDF report of the chat session using fpdf2."""
    from fpdf import FPDF

    class PDF(FPDF):
        def header(self):
            self.set_font("Helvetica", "B", 10)
            self.set_text_color(99, 102, 241)
            self.cell(0, 8, "Verifiable RAG — Chat Report", align="C")
            self.ln(4)
            self.set_draw_color(99, 102, 241)
            self.set_line_width(0.3)
            self.line(10, self.get_y(), 200, self.get_y())
            self.ln(3)

        def footer(self):
            self.set_y(-15)
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(150, 150, 150)
            self.cell(0, 10, f"Page {self.page_no()} — Verifiable RAG", align="C")

    pdf = PDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # ── Title block ────────────────────────────────────────────
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(30, 30, 60)
    pdf.cell(0, 10, _safe(session.title, 80), ln=True)

    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(100, 100, 120)
    pdf.cell(0, 6, f"User: {_safe(username)}   |   "
             f"Created: {session.created_at.strftime('%Y-%m-%d %H:%M')}   |   "
             f"Messages: {len(messages)}", ln=True)
    pdf.ln(4)

    # ── Messages ───────────────────────────────────────────────
    for msg in messages:
        if msg.role == "user":
            # User bubble
            pdf.set_fill_color(240, 240, 255)
            pdf.set_font("Helvetica", "B", 9)
            pdf.set_text_color(60, 60, 180)
            pdf.cell(0, 6, "You", ln=True, fill=True)
            pdf.set_font("Helvetica", "", 9)
            pdf.set_text_color(30, 30, 60)
            pdf.multi_cell(0, 5, _safe(msg.content), fill=True)
            pdf.ln(3)

        else:
            mode = msg.chat_mode or "rag"
            # Assistant header
            mode_label = {"rag": "RAG (Document-Grounded)", "web_grounded": "Web-Grounded",
                          "web_fallback": "Web (No Sources Found)"}.get(mode, mode.upper())
            pdf.set_fill_color(230, 245, 235)
            pdf.set_font("Helvetica", "B", 9)
            pdf.set_text_color(16, 185, 129)
            pdf.cell(0, 6, f"Assistant [{mode_label}]", ln=True, fill=True)

            # Answer text
            pdf.set_font("Helvetica", "", 9)
            pdf.set_text_color(30, 30, 60)
            pdf.multi_cell(0, 5, _safe(msg.content, 2000), fill=True)

            # Confidence + faithfulness
            if msg.confidence_score is not None:
                pdf.set_font("Helvetica", "I", 8)
                pdf.set_text_color(100, 100, 130)
                conf_txt = f"Confidence: {msg.confidence_label} ({msg.confidence_score:.0f}/100)"
                if msg.faithfulness_score is not None and msg.faithfulness_score >= 0:
                    conf_txt += f"  |  Faithfulness: {msg.faithfulness_label} ({msg.faithfulness_score:.0f}/100)"
                pdf.cell(0, 5, conf_txt, ln=True)

            # Citations
            if msg.citations:
                try:
                    cites = json.loads(msg.citations)
                    if cites:
                        pdf.set_font("Helvetica", "B", 8)
                        pdf.set_text_color(99, 102, 241)
                        pdf.cell(0, 5, f"Citations ({len(cites)}):", ln=True)
                        pdf.set_font("Helvetica", "", 8)
                        pdf.set_text_color(80, 80, 110)
                        for i, c in enumerate(cites[:5], 1):
                            fn = _safe(c.get("doc_filename", "?"), 40)
                            pg = c.get("page_number", "?")
                            snip = _safe(c.get("text_snippet", ""), 120)
                            pdf.multi_cell(0, 4,
                                f"  [{i}] {fn} · Page {pg}\n      \"{snip}\"")
                except Exception:
                    pass

            pdf.ln(4)
            pdf.set_draw_color(200, 200, 220)
            pdf.set_line_width(0.2)
            pdf.line(10, pdf.get_y(), 200, pdf.get_y())
            pdf.ln(3)

    # ── Footer summary ─────────────────────────────────────────
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(30, 30, 60)
    pdf.cell(0, 8, "Session Summary", ln=True)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(80, 80, 80)
    total = len(messages)
    rag_msgs = [m for m in messages if m.role == "assistant" and m.chat_mode == "rag"]
    avg_conf = (sum(m.confidence_score for m in rag_msgs if m.confidence_score) / len(rag_msgs)) if rag_msgs else None
    pdf.cell(0, 6, f"Total messages: {total}", ln=True)
    pdf.cell(0, 6, f"RAG (document) answers: {len(rag_msgs)}", ln=True)
    if avg_conf:
        pdf.cell(0, 6, f"Average confidence score: {avg_conf:.1f}/100", ln=True)
    pdf.cell(0, 6, f"Exported: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}", ln=True)

    return bytes(pdf.output())


@router.get("/session/{session_id}")
def export_session_pdf(
    session_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> StreamingResponse:
    """Export a chat session as a downloadable PDF report."""
    session = db.query(ChatSession).filter(
        ChatSession.id == session_id,
        ChatSession.user_id == current_user.id,
    ).first()

    if not session:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail="Session not found or access denied")

    messages = (
        db.query(ChatMessage)
        .filter(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.created_at.asc())
        .all()
    )

    pdf_bytes = _build_pdf(session, messages, current_user.username)
    filename = f"verifiable_rag_session_{session_id}.pdf"

    return StreamingResponse(
        io.BytesIO(pdf_bytes),
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
