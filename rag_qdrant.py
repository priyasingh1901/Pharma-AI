import os
from typing import List, Dict, Any
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm
from sentence_transformers import SentenceTransformer
from ..settings import QDRANT_HOST, QDRANT_PORT
from ..security import audit_log, ensure_allowed_collection, redact_pii, sanitize_text

# Must match the collection created by ingest_pdfs.py
COLLECTION = "internal_pdfs_chunks"
EMB = "intfloat/e5-base"
ALLOWED_COLLECTIONS = [c.strip() for c in os.getenv("QDRANT_ALLOWED_COLLECTIONS", COLLECTION).split(",") if c.strip()]
MAX_K = int(os.getenv("QDRANT_MAX_K", "10"))
MIN_SCORE = float(os.getenv("QDRANT_MIN_SCORE", "0.25"))

# Cache model + client
_model = None
_qc = None

def _get_model():
    global _model
    if _model is None:
        from ..security import verify_model_integrity
        verify_model_integrity(EMB)
        _model = SentenceTransformer(EMB)
    return _model

def _get_qc():
    global _qc
    if _qc is None:
        _qc = QdrantClient(
            host=QDRANT_HOST,
            port=QDRANT_PORT,
            api_key=os.getenv("QDRANT_API_KEY"),
            https=os.getenv("QDRANT_USE_HTTPS", "0") in {"1", "true", "True"},
            timeout=20,
        )
    return _qc


def ensure_collection(dim: int = 768):
    """Ensures the collection exists; if not, create."""
    qc = _get_qc()
    ensure_allowed_collection(COLLECTION, ALLOWED_COLLECTIONS)
    try:
        qc.get_collection(COLLECTION)
    except Exception:
        qc.recreate_collection(
            collection_name=COLLECTION,
            vectors_config=qm.VectorParams(size=dim, distance=qm.Distance.COSINE)
        )


def internal_search(query: str, k: int = 6) -> List[Dict[str, Any]]:
    """Semantic search inside ingested PDFs using e5-base embeddings."""
    safe_query = sanitize_text(query, allow_empty=False, max_length=512)
    if k > MAX_K:
        k = MAX_K
    ensure_collection(768)
    qc = _get_qc()
    model = _get_model()

    # e5 model works best with 'query:' prefix
    qvec = model.encode([f"query: {safe_query}"], normalize_embeddings=True)[0].tolist()

    results = qc.search(
        collection_name=COLLECTION,
        query_vector=qvec,
        limit=k,
        with_payload=True
    )

    output = []
    for r in results:
        if r.score is not None and r.score < MIN_SCORE:
            continue
        pl = r.payload or {}
        snippet = pl.get("text", "")[:1000]
        redacted, labels = redact_pii(snippet)
        output.append({
            "snippet": redacted,
            "meta": {
                "title": pl.get("title", ""),
                "page": pl.get("page", ""),
                "source": pl.get("source", "internal_pdf"),
                "score": r.score,
                "pii_redacted": bool(labels),
            }
        })
    audit_log("rag_search", {"query": safe_query, "results": len(output)})
    return output
