from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Optional

from sqlalchemy import create_engine, text

from ..settings import MEMORY_DB_PATH

os.makedirs(os.path.dirname(MEMORY_DB_PATH), exist_ok=True)
engine = create_engine(f"sqlite:///{MEMORY_DB_PATH}", future=True)

with engine.begin() as cx:
    cx.execute(text("""
    CREATE TABLE IF NOT EXISTS report_cache(
        intent_hash TEXT PRIMARY KEY,
        query TEXT NOT NULL,
        params_json TEXT NOT NULL,
        pdf_path TEXT NOT NULL,
        xlsx_path TEXT,
        summary_md TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """))


def compute_intent_hash(query: str, params: Dict[str, Any], intent: Dict[str, Any]) -> str:
    payload = {
        "query": query,
        "params": params,
        "intent": intent,
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return digest


def fetch_report(intent_hash: str) -> Optional[Dict[str, Any]]:
    with engine.begin() as cx:
        row = cx.execute(
            text("SELECT intent_hash, query, params_json, pdf_path, xlsx_path, summary_md, created_at, updated_at FROM report_cache WHERE intent_hash=:h"),
            {"h": intent_hash},
        ).fetchone()
        if not row:
            return None
        return {
            "intent_hash": row.intent_hash,
            "query": row.query,
            "params": json.loads(row.params_json),
            "pdf_path": row.pdf_path,
            "xlsx_path": row.xlsx_path,
            "summary_md": row.summary_md,
            "created_at": row.created_at,
            "updated_at": row.updated_at,
        }


def upsert_report(intent_hash: str, query: str, params: Dict[str, Any], reports: Dict[str, Any]) -> None:
    now = datetime.utcnow().isoformat()
    payload = {
        "pdf_path": reports.get("pdf", ""),
        "xlsx_path": reports.get("xlsx"),
        "summary_md": reports.get("summary_md", ""),
    }
    with engine.begin() as cx:
        cx.execute(text("""
        INSERT INTO report_cache(intent_hash, query, params_json, pdf_path, xlsx_path, summary_md, created_at, updated_at)
        VALUES(:intent_hash, :query, :params_json, :pdf_path, :xlsx_path, :summary_md, :created_at, :updated_at)
        ON CONFLICT(intent_hash) DO UPDATE SET
            query=excluded.query,
            params_json=excluded.params_json,
            pdf_path=excluded.pdf_path,
            xlsx_path=excluded.xlsx_path,
            summary_md=excluded.summary_md,
            updated_at=excluded.updated_at
        """), {
            "intent_hash": intent_hash,
            "query": query,
            "params_json": json.dumps(params, sort_keys=True),
            **payload,
            "created_at": now,
            "updated_at": now,
        })


__all__ = ["compute_intent_hash", "fetch_report", "upsert_report"]
