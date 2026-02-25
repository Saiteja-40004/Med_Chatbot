import os
from pathlib import Path
from urllib.parse import quote_plus
from dotenv import load_dotenv
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import declarative_base

ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=ENV_PATH)


def env_value(name: str, default: str | None = None) -> str | None:
    """Read env var and treat empty strings as missing."""
    value = os.getenv(name)
    if value is None:
        return default
    value = value.strip().strip('"').strip("'")
    return value if value else default


def resolve_database_url() -> str:
    """Resolve DATABASE_URL directly or build it from POSTGRES_* vars."""
    database_url = env_value("DATABASE_URL")
    if database_url:
        return database_url

    user = env_value("POSTGRES_USER")
    password = env_value("POSTGRES_PASSWORD")
    host = env_value("POSTGRES_HOST")
    port = env_value("POSTGRES_PORT", "5432")
    db_name = env_value("POSTGRES_DB", "postgres")

    if all([user, password, host, db_name]):
        user_enc = quote_plus(user)
        password_enc = quote_plus(password)
        return f"postgresql+asyncpg://{user_enc}:{password_enc}@{host}:{port}/{db_name}"

    raise RuntimeError(
        "DATABASE_URL is not set. Provide DATABASE_URL in .env or set POSTGRES_USER, "
        "POSTGRES_PASSWORD, POSTGRES_HOST, POSTGRES_PORT, and POSTGRES_DB."
    )


DATABASE_URL = resolve_database_url()

DB_CONNECT_TIMEOUT_SECONDS = float(env_value("DB_CONNECT_TIMEOUT_SECONDS", "10") or "10")
DB_COMMAND_TIMEOUT_SECONDS = float(env_value("DB_COMMAND_TIMEOUT_SECONDS", "30") or "30")
DB_POOL_RECYCLE_SECONDS = int(env_value("DB_POOL_RECYCLE_SECONDS", "300") or "300")

engine = create_async_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    pool_recycle=DB_POOL_RECYCLE_SECONDS,
    connect_args={
        "timeout": DB_CONNECT_TIMEOUT_SECONDS,
        "command_timeout": DB_COMMAND_TIMEOUT_SECONDS,
    },
)
SessionLocal = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)
Base = declarative_base()


async def get_db():
    async with SessionLocal() as session:
        yield session
