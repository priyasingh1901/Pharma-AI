from sqlalchemy import create_engine, text
from typing import Optional, Dict
import os
from ..settings import MEMORY_DB_PATH

os.makedirs(os.path.dirname(MEMORY_DB_PATH), exist_ok=True)
engine = create_engine(f"sqlite:///{MEMORY_DB_PATH}", future=True)

# simple key-value store: session_id -> last_intent (JSON as text)
with engine.begin() as cx:
    cx.execute(text("""
    CREATE TABLE IF NOT EXISTS session_memory(
      session_id TEXT PRIMARY KEY,
      last_intent TEXT
    )
    """))

def get_last_intent(session_id: str) -> Optional[str]:
    with engine.begin() as cx:
        r = cx.execute(text("SELECT last_intent FROM session_memory WHERE session_id=:sid"), {"sid": session_id}).fetchone()
        return r[0] if r else None

def set_last_intent(session_id: str, last_intent: str):
    with engine.begin() as cx:
        cx.execute(text("""
        INSERT INTO session_memory(session_id, last_intent) VALUES(:sid, :intent)
        ON CONFLICT(session_id) DO UPDATE SET last_intent=excluded.last_intent
        """), {"sid": session_id, "intent": last_intent})

def memory_snapshot(session_id: str) -> Dict[str, str]:
    return {"session_id": session_id, "last_intent": get_last_intent(session_id)}
