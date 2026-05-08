"""
Verifiable RAG — Analytics Dashboard API
GET /api/analytics/dashboard  — aggregated stats for current user
"""
from datetime import datetime, timedelta
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from sqlalchemy import func

from app.db.session import get_db
from app.auth.dependencies import get_current_user
from app.models.user import User
from app.models.chat import QueryAnalytics, ChatSession, ChatMessage

router = APIRouter(prefix="/api/analytics", tags=["Analytics"])


@router.get("/dashboard")
def get_dashboard(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Return aggregated analytics for the current user's dashboard."""
    uid = current_user.id

    # ── Totals ────────────────────────────────────────────────
    total_queries = db.query(QueryAnalytics).filter(QueryAnalytics.user_id == uid).count()
    total_sessions = db.query(ChatSession).filter(ChatSession.user_id == uid).count()
    total_messages = db.query(ChatMessage).filter(ChatMessage.user_id == uid).count()

    # ── Mode breakdown ─────────────────────────────────────────
    mode_rows = (
        db.query(QueryAnalytics.mode, func.count(QueryAnalytics.id))
        .filter(QueryAnalytics.user_id == uid)
        .group_by(QueryAnalytics.mode)
        .all()
    )
    mode_breakdown = {row[0]: row[1] for row in mode_rows}

    # ── Confidence distribution ────────────────────────────────
    conf_rows = (
        db.query(QueryAnalytics.confidence_label, func.count(QueryAnalytics.id))
        .filter(
            QueryAnalytics.user_id == uid,
            QueryAnalytics.confidence_label.isnot(None),
        )
        .group_by(QueryAnalytics.confidence_label)
        .all()
    )
    confidence_dist = {row[0]: row[1] for row in conf_rows}

    # ── Faithfulness distribution ──────────────────────────────
    faith_rows = (
        db.query(QueryAnalytics.faithfulness_label, func.count(QueryAnalytics.id))
        .filter(
            QueryAnalytics.user_id == uid,
            QueryAnalytics.faithfulness_label.isnot(None),
        )
        .group_by(QueryAnalytics.faithfulness_label)
        .all()
    )
    faithfulness_dist = {row[0]: row[1] for row in faith_rows}

    # ── Avg scores ────────────────────────────────────────────
    avg_conf = (
        db.query(func.avg(QueryAnalytics.confidence_score))
        .filter(
            QueryAnalytics.user_id == uid,
            QueryAnalytics.confidence_score.isnot(None),
        )
        .scalar()
    )
    avg_faith = (
        db.query(func.avg(QueryAnalytics.faithfulness_score))
        .filter(
            QueryAnalytics.user_id == uid,
            QueryAnalytics.faithfulness_score.isnot(None),
            QueryAnalytics.faithfulness_score >= 0,
        )
        .scalar()
    )

    # ── Queries per day (last 7 days) ─────────────────────────
    seven_days_ago = datetime.utcnow() - timedelta(days=7)
    daily_rows = (
        db.query(
            func.date(QueryAnalytics.created_at).label("day"),
            func.count(QueryAnalytics.id).label("count"),
        )
        .filter(
            QueryAnalytics.user_id == uid,
            QueryAnalytics.created_at >= seven_days_ago,
        )
        .group_by(func.date(QueryAnalytics.created_at))
        .order_by(func.date(QueryAnalytics.created_at))
        .all()
    )
    queries_per_day = [{"date": str(r.day), "count": r.count} for r in daily_rows]

    # ── Recent queries (last 10) ───────────────────────────────
    recent = (
        db.query(QueryAnalytics)
        .filter(QueryAnalytics.user_id == uid)
        .order_by(QueryAnalytics.created_at.desc())
        .limit(10)
        .all()
    )
    recent_queries = [
        {
            "question": r.question[:80],
            "mode": r.mode,
            "confidence_label": r.confidence_label,
            "faithfulness_label": r.faithfulness_label,
            "sources_found": r.sources_found,
            "created_at": r.created_at.isoformat(),
        }
        for r in recent
    ]

    return {
        "total_queries": total_queries,
        "total_sessions": total_sessions,
        "total_messages": total_messages,
        "mode_breakdown": mode_breakdown,
        "confidence_distribution": confidence_dist,
        "faithfulness_distribution": faithfulness_dist,
        "avg_confidence_score": round(avg_conf, 1) if avg_conf else None,
        "avg_faithfulness_score": round(avg_faith, 1) if avg_faith else None,
        "queries_per_day": queries_per_day,
        "recent_queries": recent_queries,
    }
