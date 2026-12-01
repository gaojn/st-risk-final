"""Standalone ClickHouse connection helper loading credentials from ~/.env or environment."""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import clickhouse_connect
import pandas as pd
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

_ENV_PATH = Path.home() / ".env"
if _ENV_PATH.exists():
    load_dotenv(_ENV_PATH, override=False)


def get_client(database: str | None = None):
    """Return a clickhouse-connect client using ~/.env or environment variables."""
    if not os.environ.get("CLICKHOUSE_WIND_PASSWORD") and _ENV_PATH.exists():
        load_dotenv(_ENV_PATH, override=True)

    password = os.environ.get("CLICKHOUSE_WIND_PASSWORD")
    host = os.environ.get("CLICKHOUSE_WIND_HOST")
    username = os.environ.get("CLICKHOUSE_WIND_USERNAME")
    missing = [
        k for k, v in (
            ("CLICKHOUSE_WIND_HOST", host),
            ("CLICKHOUSE_WIND_USERNAME", username),
            ("CLICKHOUSE_WIND_PASSWORD", password),
        )
        if not v
    ]
    if missing:
        raise RuntimeError(
            f"Missing ClickHouse env var(s): {', '.join(missing)}. Configure ~/.env or export them (see .env.example)."
        )

    port = int(os.environ.get("CLICKHOUSE_WIND_PORT", "8123"))
    db = database or os.environ.get("CLICKHOUSE_WIND_DATABASE", "wind_db")

    return clickhouse_connect.get_client(
        host=host,
        port=port,
        username=username,
        password=password,
        database=db,
        connect_timeout=15,
        send_receive_timeout=120,
    )


def query_df(sql: str, database: str | None = None, retries: int = 5) -> pd.DataFrame:
    """Execute SQL query against ClickHouse with retry and logging."""
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            client = get_client(database=database)
            t0 = time.time()
            df = client.query_df(sql)
            logger.debug("CK query returned %d rows in %.2fs", len(df), time.time() - t0)
            return df
        except Exception as exc:  # pragma: no cover - transient network
            last_err = exc
            logger.warning("CK query attempt %d/%d failed: %s", attempt, retries, exc)
            if attempt < retries:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"ClickHouse query failed after {retries} attempts: {last_err}") from last_err
