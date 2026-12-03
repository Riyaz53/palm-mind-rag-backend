"""
Test setup shared by every test file.

The environment variables are set BEFORE the app is imported, so the
settings never point at the real database or use a real API key.
"""

import os

os.environ["DATABASE_URL"] = "sqlite://"
os.environ["GEMINI_API_KEY"] = "test-key"
os.environ["REDIS_URL"] = "redis://localhost:6379/15"
os.environ["LOG_LEVEL"] = "WARNING"
