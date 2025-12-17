"""Utility functions for evaluating retrieval quality (offline evaluation only)."""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
from sentence_transformers import SentenceTransformer
from ..security import sanitize_text, verify_model_integrity

_MODEL_NAME = "all-MiniLM-L6-v2"
_MODEL: SentenceTransformer | None = None


def _get_encoder() -> SentenceTransformer:
    """Lazily load and cache the sentence-transformer model."""
    global _MODEL
    if _MODEL is None:
        verify_model_integrity(_MODEL_NAME)
        _MODEL = SentenceTransformer(_MODEL_NAME)
    return _MODEL


def _l2_normalize(
    vectors: np.ndarray,
    axis: int = -1,
    epsilon: float = 1e-12,
) -> np.ndarray:
    """Normalize vectors to unit length to enable cosine similarity via dot product."""
    norms = np.linalg.norm(vectors, axis=axis, keepdims=True)
    norms = np.maximum(norms, epsilon)
    return vectors / norms


def compute_cosine_similarity(query: str, docs: List[str]) -> List[float]:
    """Return cosine similarity scores between a query and retrieved documents."""
    if not docs:
        return []

    query = sanitize_text(query, max_length=512)
    docs = [sanitize_text(doc, max_length=2000) for doc in docs]
    encoder = _get_encoder()
    query_embedding = encoder.encode(query, convert_to_numpy=True)
    doc_embeddings = encoder.encode(docs, convert_to_numpy=True)

    query_norm = _l2_normalize(query_embedding.reshape(1, -1))[0]
    doc_norms = _l2_normalize(doc_embeddings)

    similarities = doc_norms @ query_norm
    return similarities.tolist()


def compute_mmr(
    query_embedding: Sequence[float],
    doc_embeddings: Sequence[Sequence[float]],
    lambda_param: float = 0.5,
    top_k: int = 5,
) -> List[int]:
    """Rank documents with Maximal Marginal Relevance using cosine similarity."""
    if not 0 <= lambda_param <= 1:
        raise ValueError("lambda_param must be between 0 and 1.")

    doc_matrix = np.asarray(doc_embeddings, dtype=np.float32)
    if doc_matrix.size == 0:
        return []
    if doc_matrix.ndim != 2:
        raise ValueError("doc_embeddings must be a 2D array-like structure.")

    query_vector = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
    if query_vector.shape[1] != doc_matrix.shape[1]:
        raise ValueError("Embedding dimensionality mismatch between query and docs.")

    query_norm = _l2_normalize(query_vector)[0]
    doc_norms = _l2_normalize(doc_matrix)
    relevance = doc_norms @ query_norm

    k = min(top_k, len(doc_norms))
    if k <= 0:
        return []

    selected: List[int] = []
    candidates = list(range(len(doc_norms)))

    while len(selected) < k:
        mmr_scores = []
        for idx in candidates:
            if not selected:
                diversity_penalty = 0.0
            else:
                already_selected = doc_norms[selected]
                pairwise_sim = doc_norms[idx] @ already_selected.T
                diversity_penalty = float(np.max(pairwise_sim))
            score = lambda_param * relevance[idx] - (1 - lambda_param) * diversity_penalty
            mmr_scores.append((idx, score))

        best_idx = max(mmr_scores, key=lambda item: item[1])[0]
        selected.append(best_idx)
        candidates.remove(best_idx)

    return selected


def clean_text(text: str) -> str:
    """Lowercase and trim whitespace for consistent evaluation."""
    if not text:
        return ""
    normalized = " ".join(text.strip().split())
    return normalized.lower()


def average_top_k(scores: Sequence[float], k: int = 5) -> float:
    """Return the average of the top-k scores (k defaults to 5)."""
    if not scores or k <= 0:
        return 0.0
    sorted_scores = sorted(scores, reverse=True)
    top_scores = sorted_scores[: min(k, len(sorted_scores))]
    return float(np.mean(top_scores))


def thresholded_average(scores: Sequence[float], threshold: float = 0.4) -> float | None:
    """Average only the scores meeting or exceeding the given threshold."""
    filtered = [score for score in scores if score >= threshold]
    if not filtered:
        return None
    return float(np.mean(filtered))


def compute_per_source_cosine(
    query: str,
    source_docs: Dict[str, Sequence[str]],
) -> Dict[str, float]:
    """Compute per-source average cosine scores given a mapping of source to docs."""
    per_source: Dict[str, float] = {}
    for source, docs in source_docs.items():
        cleaned_docs = [clean_text(doc) for doc in docs if doc]
        if not cleaned_docs:
            continue
        scores = compute_cosine_similarity(query, cleaned_docs)
        if scores:
            per_source[source] = float(np.mean(scores))
    return per_source


def summarize_confidence(scores: Sequence[float]) -> Dict[str, float]:
    """Compute mean, standard deviation, min, and max for cosine scores."""
    if not scores:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    np_scores = np.asarray(scores, dtype=np.float32)
    return {
        "mean": float(np.mean(np_scores)),
        "std": float(np.std(np_scores)),
        "min": float(np.min(np_scores)),
        "max": float(np.max(np_scores)),
    }


def summarize_mmr_diversity(
    selected_indices: Sequence[int],
    doc_sources: Sequence[str],
    top_k: int = 5,
) -> tuple[int, int]:
    """Return (unique_sources, total_considered) for the selected top-k documents."""
    if not selected_indices or not doc_sources:
        return (0, 0)
    top_indices = selected_indices[:top_k]
    selected_sources = [
        doc_sources[idx] for idx in top_indices if 0 <= idx < len(doc_sources)
    ]
    if not selected_sources:
        return (0, 0)
    return (len(set(selected_sources)), len(selected_sources))


if __name__ == "__main__":
    sample_query = "How can AI accelerate drug discovery?"
    sample_source_docs = {
        "Market": [
            "AI-driven target identification speeds up discovery pipelines.",
            "Commercial forecasts show accelerated launch for AI-prioritized assets.",
        ],
        "Patent": [
            "Patent filings describe multi-modal AI agents screening biomarker panels.",
        ],
        "Trials": [
            "Adaptive trials pair lab automation with AI-designed molecules.",
            "Phase II oncology trial uses active-learning to refine dose escalation.",
        ],
        "Web": [
            "Generative chemistry models explore vast molecular spaces.",
            "Open web chatter links AI copilots to reduced assay setup errors.",
        ],
    }

    sample_docs: List[str] = []
    doc_sources: List[str] = []
    for source, docs in sample_source_docs.items():
        for doc in docs:
            cleaned = clean_text(doc)
            if not cleaned:
                continue
            sample_docs.append(cleaned)
            doc_sources.append(source)

    cosine_scores = compute_cosine_similarity(sample_query, sample_docs)

    encoder = _get_encoder()
    query_emb = encoder.encode(sample_query, convert_to_numpy=True)
    doc_embs = encoder.encode(sample_docs, convert_to_numpy=True)
    mmr_indices = compute_mmr(query_emb, doc_embs, top_k=5)

    avg_top5 = average_top_k(cosine_scores, k=5)
    thr_avg = thresholded_average(cosine_scores, threshold=0.40)
    per_source_avgs = compute_per_source_cosine(sample_query, sample_source_docs)
    unique_sources, considered = summarize_mmr_diversity(mmr_indices, doc_sources, top_k=5)
    confidence_stats = summarize_confidence(cosine_scores)

    print("Offline retrieval evaluation report")
    print(f" Avg@Top-5: {avg_top5:.4f}")
    if thr_avg is not None:
        print(f" ThrAvg@0.40: {thr_avg:.4f}")
    else:
        print(" ThrAvg@0.40: N/A")

    if per_source_avgs:
        print(" Per-source cosine averages:")
        for source, score in per_source_avgs.items():
            print(f"  - {source}: {score:.4f}")

    diversity_msg = (
        f" Diversity: {unique_sources}/{considered} unique sources (MMR Top-5)"
        if considered
        else " Diversity: N/A"
    )
    print(diversity_msg)
    print(
        " Confidence: "
        f"mean={confidence_stats['mean']:.4f} ± {confidence_stats['std']:.4f} "
        f"(min={confidence_stats['min']:.4f}, max={confidence_stats['max']:.4f})"
    )

    print(" MMR-selected documents:")
    for rank, idx in enumerate(mmr_indices, start=1):
        print(f"  {rank}. [{doc_sources[idx]}] {sample_docs[idx]}")
