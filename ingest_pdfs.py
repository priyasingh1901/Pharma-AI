import os
import uuid
import hashlib
from io import BytesIO
from pathlib import Path
from typing import Set

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from ..security import (
    audit_log,
    decrypt_file,
    encrypt_file_inplace,
    hash_bytes,
    is_duplicate,
    record_dataset_hash,
    redact_pii,
    sanitize_text,
    validate_pdf_bytes,
    verify_model_integrity,
)

# ---------------- CONFIG ----------------
QDRANT_HOST = os.getenv("QDRANT_HOST", "qdrant")     # <— docker service name
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
COLLECTION = "internal_pdfs_chunks"
EMB = "intfloat/e5-base"
PDF_DIR = os.getenv("PDF_DIR", "/app/data/pdfs")     # <— container-visible path
# -----------------------------------------

def doc_id_from_path(path: str) -> str:
    return hashlib.md5(path.encode("utf-8")).hexdigest()

def main(pdf_dir: str = PDF_DIR):
    os.makedirs(pdf_dir, exist_ok=True)
    seen_chunk_hashes: Set[str] = set()
    verify_model_integrity(EMB)
    model = SentenceTransformer(EMB)
    dim = model.get_sentence_embedding_dimension()

    qc = QdrantClient(
        host=QDRANT_HOST,
        port=QDRANT_PORT,
        api_key=os.getenv("QDRANT_API_KEY"),
        https=os.getenv("QDRANT_USE_HTTPS", "0") in {"1", "true", "True"},
        timeout=30,
    )

    # (re)create collection with correct vector size & metric
    qc.recreate_collection(
        collection_name=COLLECTION,
        vectors_config=qm.VectorParams(size=dim, distance=qm.Distance.COSINE)
    )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " "],
        length_function=len,
    )

    for fn in sorted(os.listdir(pdf_dir)):
        if not fn.lower().endswith(".pdf"):
            continue
        path = os.path.join(pdf_dir, fn)
        raw_bytes = decrypt_file(Path(path))
        record_dataset_hash(Path(path), content=raw_bytes)
        doc_id = doc_id_from_path(path)

        validate_pdf_bytes(raw_bytes)
        encrypt_file_inplace(Path(path))  # ensure at-rest encryption

        pages = PdfReader(BytesIO(raw_bytes)).pages
        text_parts, page_spans = [], []
        cursor = 0
        for i, pg in enumerate(pages, start=1):
            t = (pg.extract_text() or "")
            clean = sanitize_text(t)
            text_parts.append(clean)
            page_spans.append((cursor, cursor + len(t), i))
            cursor += len(t)

        full_text = "\n".join(text_parts).strip()
        if not full_text:
            print(f"⚠️  Skipped {fn}: no extractable text")
            continue

        chunks = splitter.split_text(full_text)
        safe_chunks = []
        chunk_vectors = []
        for ch in chunks:
            if len(ch) > 2000:  # cap chunk size to reduce reconstruction risk
                ch = ch[:2000]
            redacted, _ = redact_pii(ch)
            content_hash = hash_bytes(redacted.encode("utf-8"))
            if is_duplicate(content_hash, seen_chunk_hashes):
                continue
            safe_chunks.append(redacted)
            chunk_vectors.append(redacted)

        if not safe_chunks:
            print(f"⚠️  Skipped {fn}: all chunks were duplicates or empty")
            continue

        vectors = SentenceTransformer(EMB).encode(chunk_vectors, normalize_embeddings=True).tolist()

        def page_for_idx(start_idx: int):
            for s, e, p in page_spans:
                if s <= start_idx < e:
                    return p
            return None

        payloads = []
        offset = 0
        for ch in safe_chunks:
            payloads.append({
                "text": ch,
                "title": fn,
                "source": "internal_pdf",
                "doc_id": doc_id,
                "page": page_for_idx(offset)
            })
            offset += len(ch)

        qc.upsert(
            collection_name=COLLECTION,
            points=qm.Batch(
                ids=[str(uuid.uuid4()) for _ in chunks],
                vectors=vectors,
                payloads=payloads
            )
        )
        audit_log("ingest_pdf", {"file": fn, "chunks": len(safe_chunks), "doc_id": doc_id})
        print(f"✅ Ingested {fn} → {len(safe_chunks)} chunks")

    print("\n🎉 All PDFs ingested successfully.")
    try:
        info = qc.get_collection(COLLECTION)
        print(f"📊 Total vectors in '{COLLECTION}': {info.points_count}")
    except Exception:
        pass

if __name__ == "__main__":
    main()
