"""Vercel FastAPI entrypoint exporting the FitForm ASGI application."""

from backend.app import app

__all__ = ["app"]
