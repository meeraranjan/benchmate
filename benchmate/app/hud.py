"""The HUD server, at the path AGENTS.md §3 and §5.11 name (`app.hud.create_app`, `app.hud.Bridge`).

The routes live in app/api/routes.py; this module re-exports them so W3's app/main.py, which
imports `app.hud` when present, serves the dashboard with the real orchestrator.
"""

from app.api.routes import Bridge, create_app

__all__ = ["Bridge", "create_app"]
