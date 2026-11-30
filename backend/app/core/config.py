"""
config.py — Application Configuration
======================================
This file reads environment variables from the .env file
and makes them available to the rest of the application.

Think of it as the "settings panel" for our backend.
Using pydantic-settings means we get automatic type checking
and helpful error messages if a required variable is missing.
"""

from pydantic_settings import BaseSettings
from pydantic import field_validator
from typing import List
import os


class Settings(BaseSettings):
    """
    All application settings come from environment variables.
    If a variable is not set, the default value below is used.
    """

    # ---- Security ----
    # The secret key used to sign JWT login tokens.
    # IMPORTANT: Change this in production! Never use the default.
    SECRET_KEY: str = "change-this-secret-key-in-production-use-random-32-chars"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30

    # ---- Database ----
    # SQLite for development (creates a file called artery_seg.db automatically)
    DATABASE_URL: str = "sqlite:///./artery_seg.db"

    # ---- File Upload ----
    MAX_UPLOAD_SIZE_BYTES: int = 52428800  # 50 MB
    UPLOAD_DIR: str = "uploads"
    ALLOWED_EXTENSIONS: str = ".png,.jpg,.jpeg,.tif,.tiff,.gif,.bmp"

    # ---- CORS ----
    FRONTEND_URL: str = "http://localhost:5173"

    # ---- App Info ----
    APP_NAME: str = "Artery Segmentation API"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = True

    def get_allowed_extensions(self) -> List[str]:
        """Convert the comma-separated string into a Python list."""
        return [ext.strip() for ext in self.ALLOWED_EXTENSIONS.split(",")]

    def get_upload_path(self) -> str:
        """Return the absolute path to the uploads directory."""
        base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        return os.path.join(base, self.UPLOAD_DIR)

    class Config:
        # Look for a .env file in the backend folder
        env_file = ".env"
        env_file_encoding = "utf-8"


# Create a single global settings object.
# Import this wherever you need settings: from app.core.config import settings
settings = Settings()
