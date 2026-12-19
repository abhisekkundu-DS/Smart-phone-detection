"""Blueprint registration for PhoneDetect AI."""

from flask import Flask

from app.routes.pages import pages_bp
from app.routes.api import api_bp


def register_blueprints(app: Flask) -> None:
    """Register HTML page and JSON API blueprints."""
    app.register_blueprint(pages_bp)
    app.register_blueprint(api_bp, url_prefix="/api")
