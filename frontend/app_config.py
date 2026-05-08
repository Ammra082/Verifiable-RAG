"""
Verifiable RAG — Frontend Configuration
"""

import os
from dotenv import load_dotenv

load_dotenv()

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")
APP_NAME = "Verifiable RAG"
APP_SUBTITLE = "Enterprise Document QA with Citations & Confidence Scoring"
