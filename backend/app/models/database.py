"""
app/models/database.py

SQLAlchemy engine/session/base, deliberately free of any SQLite-specific
code. `connect_args={"check_same_thread": False}` is the one SQLite-only
knob (SQLite refuses cross-thread connections by default, which breaks
under FastAPI's threadpool for sync DB calls); it's a no-op / ignored for
other dialects, so migrating to Postgres is just changing DATABASE_URL.
"""
from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import get_settings

settings = get_settings()

connect_args = {"check_same_thread": False} if settings.DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(settings.DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    pass


def get_db() -> Session:
    """FastAPI dependency - yields a session, guarantees it's closed."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    # Import models here (not at module top) so they're registered on
    # Base.metadata before create_all runs, without creating an import
    # cycle with db_models.py importing Base from this module.
    from app.models import db_models  # noqa: F401

    Base.metadata.create_all(bind=engine)
