from __future__ import annotations

import csv
import difflib
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


DATA_DIR = Path(__file__).resolve().parents[4] / "data" / "chem"
DRUGBANK_VOCAB = DATA_DIR / "drugbank vocabulary.csv"

ALIAS_SPLIT_PATTERN = re.compile(r"\s*[|;,/]\s*")


@dataclass(frozen=True)
class NormalizedTerm:
    raw: str
    canonical: str
    score: float
    matched_alias: str
    aliases: Tuple[str, ...] = ()

    def is_confident(self, threshold: float = 0.7) -> bool:
        return self.score >= threshold


def _normalise(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", text.strip()).lower()


@lru_cache(maxsize=1)
def _load_drugbank_synonyms() -> Dict[str, List[str]]:
    mapping: Dict[str, List[str]] = {}
    if not DRUGBANK_VOCAB.exists():
        return mapping
    with DRUGBANK_VOCAB.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            canonical = row.get("Common name") or row.get("Name") or ""
            canonical = canonical.strip()
            if not canonical:
                continue
            aliases = {canonical}
            for field in ("Common name", "Synonyms"):
                values = row.get(field)
                if not values:
                    continue
                for alias in ALIAS_SPLIT_PATTERN.split(values):
                    alias = alias.strip()
                    if alias:
                        aliases.add(alias)
            mapping[canonical] = sorted({alias for alias in aliases if alias})
    return mapping


def _sequence_score(a: str, b: str) -> float:
    a_norm = _normalise(a)
    b_norm = _normalise(b)
    if not a_norm or not b_norm:
        return 0.0
    if a_norm == b_norm:
        return 1.0
    if a_norm in b_norm or b_norm in a_norm:
        return 0.9
    return difflib.SequenceMatcher(None, a_norm, b_norm).ratio()


def sequence_similarity(a: str, b: str) -> float:
    return _sequence_score(a, b)


def normalize_drug_name(name: str, threshold: float = 0.5) -> NormalizedTerm:
    raw = name or ""
    best_match: Optional[Tuple[str, str, float]] = None
    vocab = _load_drugbank_synonyms()
    for canonical, aliases in vocab.items():
        for alias in aliases:
            score = _sequence_score(raw, alias)
            if best_match is None or score > best_match[2]:
                best_match = (canonical, alias, score)
    if best_match and best_match[2] >= threshold:
        canonical, alias, score = best_match
        return NormalizedTerm(
            raw=raw,
            canonical=canonical,
            score=round(score, 3),
            matched_alias=alias,
            aliases=tuple(vocab.get(canonical, [])),
        )
    return NormalizedTerm(raw=raw, canonical=raw.strip(), score=0.0, matched_alias=raw.strip(), aliases=(raw.strip(),))


def normalise_many_drugs(names: Iterable[str], threshold: float = 0.5) -> Dict[str, NormalizedTerm]:
    normalised: Dict[str, NormalizedTerm] = {}
    for name in names:
        term = normalize_drug_name(name, threshold=threshold)
        key = _normalise(term.canonical) or _normalise(term.raw)
        if not key:
            continue
        existing = normalised.get(key)
        if existing is None or term.score > existing.score:
            normalised[key] = term
    return normalised


def fuzzy_match_candidates(term: str, candidates: Iterable[str]) -> Tuple[str, float]:
    best = ("", 0.0)
    for candidate in candidates:
        score = _sequence_score(term, candidate)
        if score > best[1]:
            best = (candidate, score)
    return best


def compute_relevance_score(
    term_score: float,
    evidence_weight: float = 0.0,
    phenotype_overlap: float = 0.0,
) -> float:
    """
    Combine multiple factors into a bounded relevance score.
    Each component is expressed in the 0-1 range before weighting.
    """
    base = term_score * 0.6 + evidence_weight * 0.3 + phenotype_overlap * 0.1
    return round(min(max(base, 0.0), 1.0), 3)


__all__ = [
    "NormalizedTerm",
    "normalize_drug_name",
    "normalise_many_drugs",
    "fuzzy_match_candidates",
    "compute_relevance_score",
    "sequence_similarity",
]
