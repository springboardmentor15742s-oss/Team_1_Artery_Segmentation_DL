"""
database.py — Database Connection Setup
========================================
This file sets up the connection between our FastAPI backend
and our SQLite database using SQLAlchemy (a Python library
that lets us work with databases using Python code instead of raw SQL).

Key concepts for beginners:
- Engine: The connection to the actual database file
- Session: A temporary workspace where we read/write data
- Base: The parent class that all our database table models inherit from
"""

from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from app.core.config import settings

# ---- Create the database engine ----
# The engine is the actual connection to the database.
# For SQLite, we need connect_args={"check_same_thread": False}
# because FastAPI uses multiple threads and SQLite needs this permission.
engine = create_engine(
    settings.DATABASE_URL,
    connect_args={"check_same_thread": False}  # Only needed for SQLite
)

# ---- Create a session factory ----
# A "session" is like opening a drawer to read/write database records.
# autocommit=False means we must manually save changes (safer).
# autoflush=False means changes aren't sent to the DB until we call commit().
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# ---- Base class for all database models ----
# All our database table classes (User, ImagingCase, etc.) will inherit from Base.
# This lets SQLAlchemy know which classes are database tables.
Base = declarative_base()


def get_db():
    """
    Dependency function: provides a database session for each request.

    This is used in FastAPI route functions like this:
        @app.get("/something")
        def my_route(db: Session = Depends(get_db)):
            ...

    The 'finally' block ensures the session is always closed after the request,
    even if an error occurs. This prevents database connection leaks.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def create_all_tables():
    """
    Create all database tables if they don't already exist.
    Called once when the application starts up.
    """
    # Import models here to ensure they are registered with Base
    from app.models import db_models  # noqa: F401
    Base.metadata.create_all(bind=engine)
