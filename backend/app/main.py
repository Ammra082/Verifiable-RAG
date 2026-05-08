"""
Verifiable RAG — FastAPI Application Entry Point
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger

from app.core.config import settings
from app.core.logging import setup_logging
from app.db.init_db import init_db
from app.api.auth import router as auth_router
from app.api.documents import router as documents_router
from app.api.chat import router as chat_router
from app.api.retrieval import router as retrieval_router
from app.api.general_chat import router as general_chat_router
from app.api.analytics import router as analytics_router
from app.api.export import router as export_router

# Initialize logging first
setup_logging()


def create_application() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title=settings.APP_NAME,
        description=(
            "Enterprise Document QA with Citations, "
            "Confidence Scoring, and User Authentication"
        ),
        version=settings.APP_VERSION,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Routers
    app.include_router(auth_router)
    app.include_router(documents_router)
    app.include_router(chat_router)
    app.include_router(general_chat_router)
    app.include_router(retrieval_router)
    app.include_router(analytics_router)
    app.include_router(export_router)

    @app.on_event("startup")
    async def startup_event():
        logger.info("Starting {} v{}".format(settings.APP_NAME, settings.APP_VERSION))
        init_db()
        logger.info("Application ready.")

    @app.get("/health", tags=["Health"])
    async def health_check():
        """Health check endpoint."""
        return JSONResponse(
            content={
                "status": "healthy",
                "app": settings.APP_NAME,
                "version": settings.APP_VERSION,
                "environment": settings.ENVIRONMENT,
            }
        )

    @app.get("/", tags=["Health"])
    async def root():
        return JSONResponse(
            content={
                "message": f"Welcome to {settings.APP_NAME}",
                "docs": "/docs",
                "health": "/health",
            }
        )

    return app


app = create_application()
