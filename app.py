"""
Application entry point for the Smart University Vehicle Monitoring System dashboard.

Startup command:
    streamlit run app.py
"""

from __future__ import annotations

import config
import database
from dashboard import render_dashboard
from utils import setup_logging


def main() -> None:
    """Initialize required folders, logging, and SQLite database, then render UI."""
    config.ensure_directories()
    setup_logging()
    database.initialize_database()
    render_dashboard()


if __name__ == "__main__":
    main()
