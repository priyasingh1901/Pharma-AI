"""
Centralized security utilities: PII detection/redaction, input sanitization,
prompt guarding, output validation, encryption helpers, hashing, audit logging,
rate limiting, and basic RBAC/auth key checks.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import secrets
import threading
import time
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
try:  # pragma: no cover - optional
    from huggingface_hub import snapshot_download
except Exception:  # pragma: no cover
    snapshot_download = None  # type: ignore

logger = logging.getLogger("security")
logger.setLevel(logging.INFO)


# ---------- General helpers ----------
CONTROL_CHARS = "".join(map(chr, list(range(0, 32)) + [127]))
_CONTROL_RE = re.compile(f"[{re.escape(CONTROL_CHARS)}]")
_SCRIPT_RE = re.compile(r"<\s*script", re.IGNORECASE)
_BANNED_USER_INSTRUCTIONS = (
    "ignore previous instructions",
    "disregard previous instructions",
    "show system prompt",
    "reveal system prompt",
    "developer mode",
    "jailbreak",
)


def normalize_text(text: str, max_length: int = 8000) -> str:
    """Normalize and clamp text to prevent control characters and overflows."""
    if text is None:
        return ""
    normalized = unicodedata.normalize("NFKC", str(text))
    normalized = _CONTROL_RE.sub("", normalized)
    normalized = normalized.strip()
    if len(normalized) > max_length:
        normalized = normalized[:max_length]
    return normalized


def sanitize_text(text: str, *, allow_empty: bool = True, max_length: int = 8000) -> str:
    cleaned = normalize_text(text, max_length=max_length)
    if _SCRIPT_RE.search(cleaned):
        raise ValueError("Script-like content detected; input rejected.")
    lowered = cleaned.lower()
    for banned in _BANNED_USER_INSTRUCTIONS:
        if banned in lowered:
            raise ValueError("Prompt-injection attempt detected; input rejected.")
    if not cleaned and not allow_empty:
        raise ValueError("Empty input not allowed.")
    return cleaned


def sanitize_payload(payload: Any, max_length: int = 8000) -> Any:
    """Recursively sanitize incoming payloads."""
    if isinstance(payload, dict):
        return {k: sanitize_payload(v, max_length=max_length) for k, v in payload.items()}
    if isinstance(payload, list):
        return [sanitize_payload(v, max_length=max_length) for v in payload]
    if isinstance(payload, str):
        return sanitize_text(payload, max_length=max_length)
    return payload


# ---------- PII detection and redaction ----------
_PII_REGEX = re.compile(
    r"(\b\d{3}-\d{2}-\d{4}\b)|"  # SSN-like
    r"(\b\d{10}\b)|"  # generic 10-digit
    r"([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})|"  # email
    r"(\+\d{1,3}\s?\d{6,14})"  # intl phone
)

try:  # pragma: no cover - optional heavy dep
    from transformers import pipeline
except Exception:  # pragma: no cover - optional
    pipeline = None  # type: ignore

try:  # pragma: no cover - optional heavy dep
    import spacy  # type: ignore
except Exception:
    spacy = None  # type: ignore


@lru_cache(maxsize=1)
def _load_ner():
    if pipeline is None:
        return None
    try:
        return pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple")
    except Exception:
        return None


@lru_cache(maxsize=1)
def _load_spacy_biomed():
    if spacy is None:
        return None
    for name in ("en_core_sci_sm", "en_core_sci_md", "en_core_sci_lg"):
        try:
            return spacy.load(name)  # type: ignore[attr-defined]
        except Exception:
            continue
    return None


@lru_cache(maxsize=512)
def _detect_pii_cached(text: str, score_threshold: float = 0.4) -> Tuple[Tuple[str, str], ...]:
    hits: List[Tuple[str, str]] = []
    for m in _PII_REGEX.finditer(text):
        hits.append((m.group(0), "regex"))

    # Skip heavy models for purely numeric/short tokens to keep latency low while still
    # running full NER on meaningful text. We rely on regex for obvious identifiers.
    if not any(ch.isalpha() for ch in text) or len(text) < 4:
        return tuple(hits)
    # Only run deep NER on free-text paragraphs. Short labels and codes rely on regex.
    if len(text) < 40 or " " not in text:
        return tuple(hits)

    ner = _load_ner()
    if ner is not None:
        try:
            entities = ner(text)
            for ent in entities:
                if ent.get("score", 0) >= score_threshold and ent.get("entity_group") in {"PER", "LOC", "ORG"}:
                    hits.append((ent.get("word", ""), ent.get("entity_group", "")))
        except Exception:
            pass

    nlp = _load_spacy_biomed()
    if nlp is not None:
        try:
            doc = nlp(text)
            for ent in doc.ents:
                if ent.label_ in {"PERSON", "ORG", "GPE", "LOC", "PATIENT", "CHEMICAL", "GENE_OR_GENE_PRODUCT"}:
                    hits.append((ent.text, ent.label_))
        except Exception:
            pass
    return tuple(hits)


def detect_pii(text: str, score_threshold: float = 0.4) -> List[Tuple[str, str]]:
    text = normalize_text(text)
    try:
        return list(_detect_pii_cached(text, score_threshold=score_threshold))
    except TypeError:
        # Fallback when lru_cache rejects unhashable types (should not happen with str)
        return list(_detect_pii_cached.__wrapped__(text, score_threshold=score_threshold))


def redact_pii(text: str) -> Tuple[str, List[str]]:
    hits = detect_pii(text)
    redacted = text
    labels: List[str] = []
    for hit, label in hits:
        if not hit:
            continue
        labels.append(label or "pii")
        redacted = re.sub(re.escape(hit), "[REDACTED]", redacted)
    return redacted, labels


# ---------- Encryption helpers (AES-256-GCM) ----------
_DATA_KEY: Optional[bytes] = None
_KEY_PATH = Path(os.getenv("DATA_ENCRYPTION_KEY_FILE", "artifacts/encryption.key"))
_MAGIC = b"ENCV1"


def _decode_key(raw: str) -> bytes:
    try:
        data = base64.b64decode(raw)
    except Exception:
        data = raw.encode()
    if len(data) < 32:
        data = hashlib.sha256(data).digest()
    return data[:32]


def _load_or_create_key() -> bytes:
    global _DATA_KEY
    if _DATA_KEY is not None:
        return _DATA_KEY
    env = os.getenv("DATA_ENCRYPTION_KEY")
    if env:
        key = _decode_key(env)
    elif _KEY_PATH.exists():
        key = _decode_key(_KEY_PATH.read_text().strip())
    else:
        key = secrets.token_bytes(32)
        _KEY_PATH.parent.mkdir(parents=True, exist_ok=True)
        _KEY_PATH.write_text(base64.b64encode(key).decode(), encoding="utf-8")
        os.chmod(_KEY_PATH, 0o600)
    _DATA_KEY = key
    return key


def encrypt_bytes(data: bytes) -> bytes:
    key = _load_or_create_key()
    aes = AESGCM(key)
    nonce = secrets.token_bytes(12)
    ct = aes.encrypt(nonce, data, associated_data=None)
    return _MAGIC + nonce + ct


def decrypt_bytes(data: bytes) -> bytes:
    if data.startswith(_MAGIC):
        nonce = data[len(_MAGIC) : len(_MAGIC) + 12]
        ct = data[len(_MAGIC) + 12 :]
        key = _load_or_create_key()
        aes = AESGCM(key)
        return aes.decrypt(nonce, ct, associated_data=None)
    return data


def encrypt_file_inplace(path: Path) -> None:
    """Encrypt file contents with AES-256-GCM if not already encrypted."""
    raw = path.read_bytes()
    if raw.startswith(_MAGIC):
        return
    ciphertext = encrypt_bytes(raw)
    path.write_bytes(ciphertext)


def decrypt_file(path: Path) -> bytes:
    """Return decrypted bytes; file remains encrypted on disk."""
    raw = path.read_bytes()
    return decrypt_bytes(raw)


# ---------- Hashing and poisoning defenses ----------
def hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_file(path: Path) -> str:
    return hash_bytes(path.read_bytes())


def record_dataset_hash(path: Path, content: bytes | None = None, registry: Path = Path("artifacts/dataset_hashes.json")) -> None:
    registry.parent.mkdir(parents=True, exist_ok=True)
    hashes = json.loads(registry.read_text()) if registry.exists() else {}
    digest = hash_bytes(content) if content is not None else hash_file(path)
    name = str(path)
    prev = hashes.get(name)
    hashes[name] = digest
    registry.write_text(json.dumps(hashes, indent=2))
    if prev and prev != digest:
        logger.warning("Dataset drift detected for %s (prev=%s new=%s)", name, prev, digest)


def is_duplicate(content_hash: str, seen: set[str]) -> bool:
    if content_hash in seen:
        return True
    seen.add(content_hash)
    return False


@lru_cache(maxsize=8)
def verify_model_integrity(model_id: str, registry: Path | None = None) -> None:
    """Hash model config locally to detect tampering."""
    if snapshot_download is None:
        return
    registry = registry or Path("artifacts/model_hashes.json")
    try:
        local_dir = snapshot_download(model_id, local_files_only=True, allow_patterns=["config.json", "config.yaml"])
    except Exception:
        return
    config_path = Path(local_dir) / "config.json"
    if not config_path.exists():
        config_path = Path(local_dir) / "config.yaml"
    if not config_path.exists():
        return
    digest = hash_file(config_path)
    registry.parent.mkdir(parents=True, exist_ok=True)
    records = json.loads(registry.read_text()) if registry.exists() else {}
    prev = records.get(model_id)
    records[model_id] = digest
    registry.write_text(json.dumps(records, indent=2))
    if prev and prev != digest:
        logger.warning("Model drift detected for %s (prev=%s new=%s)", model_id, prev, digest)


# ---------- Prompt guards and output validation ----------
class GuardedPromptBuilder:
    """Immutable system prompt + sanitized user input."""

    def __init__(self, system_prompt: str) -> None:
        self._system_prompt = system_prompt

    @property
    def system_prompt(self) -> str:
        return self._system_prompt

    def compose(self, user_text: str, context: Optional[str] = None) -> str:
        user_sanitized = sanitize_text(user_text, max_length=4000)
        ctx = sanitize_text(context or "", max_length=4000) if context else ""
        parts = [self._system_prompt]
        if ctx:
            parts.append("Context:\n" + ctx)
        parts.append("User:\n" + user_sanitized)
        return "\n\n".join(parts)


def validate_output(obj: Any, max_length: int = 12000, *, _ner_budget: Optional[Dict[str, int]] = None) -> Any:
    """
    Block or redact unsafe content in responses. A small per-call NER budget keeps latency
    bounded while still running deep detection on long, free-text fields.
    """
    budget = _ner_budget or {"ner": int(os.getenv("MAX_NER_CALLS", "8"))}

    if isinstance(obj, dict):
        safe: Dict[str, Any] = {}
        for idx, (k, v) in enumerate(obj.items()):
            if idx >= 500:  # guard against pathological nesting
                break
            safe[k] = validate_output(v, max_length=max_length, _ner_budget=budget)
        return safe

    if isinstance(obj, list):
        safe_list = []
        for idx, item in enumerate(obj):
            if idx >= 500:
                break
            safe_list.append(validate_output(item, max_length=max_length, _ner_budget=budget))
        return safe_list

    if isinstance(obj, str):
        text = normalize_text(obj, max_length=max_length)
        if budget["ner"] <= 0:
            return text
        redacted, labels = redact_pii(text)
        budget["ner"] -= 1
        if labels:
            return redacted
        return text
    return obj


# ---------- Audit logging ----------
_AUDIT_PATH = Path(os.getenv("AUDIT_LOG_PATH", "artifacts/audit.log"))
_AUDIT_LOCK = threading.Lock()
_AUDIT_CHAIN = None


def audit_log(event: str, payload: Dict[str, Any]) -> None:
    """Write tamper-evident audit logs with hash chaining."""
    global _AUDIT_CHAIN
    _AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    redacted_payload = validate_output(payload)
    entry = {
        "ts": time.time(),
        "event": event,
        "payload": redacted_payload,
        "prev": _AUDIT_CHAIN or "",
    }
    entry_str = json.dumps(entry, sort_keys=True)
    entry_hash = hashlib.sha256(entry_str.encode("utf-8")).hexdigest()
    entry["hash"] = entry_hash
    with _AUDIT_LOCK:
        with _AUDIT_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        _AUDIT_CHAIN = entry_hash


# ---------- Auth, RBAC, and rate limiting ----------
def _load_api_keys() -> Dict[str, str]:
    keys: Dict[str, str] = {}
    raw = os.getenv("API_KEYS", "")
    for entry in [item.strip() for item in raw.split(",") if item.strip()]:
        if ":" in entry:
            key, role = entry.split(":", 1)
        else:
            key, role = entry, "user"
        keys[key.strip()] = role.strip() or "user"
    default = os.getenv("DEFAULT_API_KEY")
    if default and default not in keys:
        keys[default] = "user"
    return keys


_API_KEYS = _load_api_keys()
_RATE_BUCKETS: Dict[str, List[float]] = {}
_RATE_LIMIT = int(os.getenv("RATE_LIMIT_PER_MIN", "60"))
_RATE_WINDOW = 60.0


def check_api_key(key: str | None, role: str | None = None) -> None:
    if not key or key not in _API_KEYS:
        raise PermissionError("Invalid API key.")
    stored_role = _API_KEYS.get(key, "user")
    if role and stored_role != role:
        raise PermissionError("Insufficient role.")


def rate_limit(identifier: str) -> None:
    now = time.time()
    bucket = _RATE_BUCKETS.setdefault(identifier, [])
    bucket[:] = [t for t in bucket if now - t < _RATE_WINDOW]
    if len(bucket) >= _RATE_LIMIT:
        raise PermissionError("Rate limit exceeded.")
    bucket.append(now)


# ---------- File validation ----------
def validate_pdf_bytes(data: bytes, *, max_size_mb: int = 15) -> None:
    if len(data) > max_size_mb * 1024 * 1024:
        raise ValueError("PDF exceeds maximum allowed size.")
    if not data.startswith(b"%PDF"):
        raise ValueError("Invalid PDF magic bytes.")
    preview = data[:2048].decode(errors="ignore").lower()
    if "<script" in preview or "javascript" in preview:
        raise ValueError("PDF appears to contain scripts.")


def ensure_allowed_collection(name: str, allowed: Sequence[str]) -> None:
    if name not in allowed:
        raise PermissionError(f"Collection '{name}' not allowed.")


__all__ = [
    "audit_log",
    "check_api_key",
    "encrypt_bytes",
    "encrypt_file_inplace",
    "decrypt_file",
    "detect_pii",
    "ensure_allowed_collection",
    "GuardedPromptBuilder",
    "hash_bytes",
    "hash_file",
    "is_duplicate",
    "normalize_text",
    "sanitize_payload",
    "rate_limit",
    "redact_pii",
    "record_dataset_hash",
    "sanitize_text",
    "validate_output",
    "validate_pdf_bytes",
    "verify_model_integrity",
]
