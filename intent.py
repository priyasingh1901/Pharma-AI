from __future__ import annotations

from functools import lru_cache
from typing import Optional

from ..services.intent_engine import IntentEngine, IntentResult, IntentEntities, IntentCategory


@lru_cache(maxsize=1)
def _engine() -> IntentEngine:
    # Embeddings are optional; they can be enabled through configuration later.
    return IntentEngine(enable_embeddings=False)


def parse_intent(query: str, fallback_indication: str = "", fallback_geo: str = "") -> IntentResult:
    """
    Entry point used by the FastAPI layer. It delegates to the shared IntentEngine
    instance so we keep model warm-up costs low.
    """
    return _engine().classify(query, fallback_indication=fallback_indication, fallback_geo=fallback_geo)


__all__ = ["parse_intent", "IntentResult", "IntentEntities", "IntentCategory"]
