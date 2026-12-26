"""
Asynchronous Database Connection and Session Management using SQLAlchemy 2.0 & asyncpg.
"""
import os
from typing import AsyncGenerator
from sqlalchemy.ext.asyncio import (
    create_async_engine,
    async_sessionmaker,
    AsyncSession,
    AsyncEngine
)
from sqlalchemy.orm import declarative_base

# PostgreSQL async URL (credentials from Docker container federateur_db_dev)
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+asyncpg://mediguard_user:change_me@localhost:5432/mediguard_db"
)

# Async engine with connection pool
engine: AsyncEngine = create_async_engine(
    DATABASE_URL,
    echo=False,
    pool_size=10,
    max_overflow=20,
    pool_pre_ping=True
)

# Async session factory
AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False
)

Base = declarative_base()


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency that yields an independent async session per request."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()