from __future__ import annotations

import csv
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

try:  # pragma: no cover
    csv.field_size_limit(1_000_000)
except (OverflowError, AttributeError):
    csv.field_size_limit(131072)

from .terminology import (
    compute_relevance_score,
    normalise_many_drugs,
    normalize_drug_name,
    sequence_similarity,
)


DATA_DIR = Path(__file__).resolve().parents[4] / "data" / "chem"
GENE_FILE = "cleaned_genes.csv"
DRUG_FILE = "cleaned_drugs.csv"
VARIANT_FILE = "cleaned_variants.csv"
RELATIONSHIP_FILE = "cleaned_relationships.csv"
PHENOTYPE_FILE = "cleaned_phenotypes.csv"


def _normalise(text: str | None) -> str:
    return text.strip().lower() if text else ""


def _tokenise(text: str | None) -> List[str]:
    if not text:
        return []
    return [segment.strip() for segment in re.split(r"[;,/|]", text) if segment.strip()]


def _token_set_from_strings(strings: Iterable[str | None]) -> set[str]:
    tokens: set[str] = set()
    for value in strings:
        if not value:
            continue
        normalised = _normalise(value)
        if normalised:
            tokens.add(normalised)
        tokens.update(_tokenise(value))
        tokens.update(segment for segment in re.split(r"[\s\-_\/]+", normalised) if segment)
    return {token for token in tokens if token}


@lru_cache(maxsize=8)
def _load_table(filename: str) -> List[Dict[str, str]]:
    path = DATA_DIR / filename
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return [dict(row) for row in reader]


def _best_match(values: Iterable[str | None], references: Sequence[str]) -> Tuple[str, float]:
    match_value = ""
    best_score = 0.0
    for value in values:
        if not value:
            continue
        value = str(value)
        for reference in references:
            score = sequence_similarity(value, reference)
            if score > best_score:
                match_value = value
                best_score = score
    return match_value, round(best_score, 3)


def _score_from_count(count: int, cap: int = 20) -> float:
    if count <= 0:
        return 0.0
    return min(count / cap, 1.0)


def _safe_int(value: object) -> int:
    if value is None:
        return 0
    if isinstance(value, bool):
        return int(value)
    try:
        text = str(value).strip()
        if not text:
            return 0
        if text.lower() == "true":
            return 1
        if text.lower() == "false":
            return 0
        if "." in text:
            return int(float(text))
        return int(text)
    except (ValueError, TypeError):
        return 0


def _summarise_genes(reference_terms: Sequence[str], limit: int = 5) -> List[Dict[str, Any]]:
    matches: List[Dict[str, Any]] = []
    if not reference_terms:
        return matches
    reference_tokens = _token_set_from_strings(reference_terms)
    for row in _load_table(GENE_FILE):
        values = [
            row.get("symbol"),
            row.get("name"),
            row.get("alternate_symbols"),
            row.get("alternate_names"),
        ]
        if reference_tokens and not reference_tokens.intersection(_token_set_from_strings(values)):
            continue
        matched_value, similarity = _best_match(values, reference_terms)
        if similarity < 0.45:
            continue
        clinical_count = _safe_int(row.get("clinical_annotation_count"))
        evidence_weight = _score_from_count(clinical_count, cap=15)
        if row.get("has_variant_annotation") == "True":
            evidence_weight = min(evidence_weight + 0.1, 1.0)

        score = compute_relevance_score(similarity, evidence_weight)
        matches.append({
            "symbol": row.get("symbol"),
            "name": row.get("name"),
            "match_term": matched_value,
            "match_confidence": similarity,
            "score": score,
            "is_vip": row.get("is_vip") == "True",
            "has_variant_annotation": row.get("has_variant_annotation") == "True",
            "chromosome": row.get("chromosome"),
            "clinical_annotation_count": clinical_count,
        })
    matches.sort(key=lambda row: (row["score"], row["clinical_annotation_count"]), reverse=True)
    return matches[:limit]


def _summarise_drugs(reference_terms: Sequence[str], limit: int = 5) -> List[Dict[str, Any]]:
    if not reference_terms:
        return []
    candidates: Dict[str, Dict[str, Any]] = {}
    reference_tokens = _token_set_from_strings(reference_terms)
    normalised_reference = normalise_many_drugs(reference_terms, threshold=0.4)
    for row in _load_table(DRUG_FILE):
        names = [
            row.get("name"),
            row.get("generic_names"),
            row.get("trade_names"),
            row.get("brand_mixtures"),
        ]
        if reference_tokens and not reference_tokens.intersection(_token_set_from_strings(names)):
            continue
        matched_value, similarity = _best_match(names, reference_terms)
        if similarity < 0.4:
            continue

        term = normalize_drug_name(matched_value or row.get("name") or "", threshold=0.4)
        canonical_key = _normalise(term.canonical) or _normalise(row.get("name"))
        if not canonical_key:
            continue
        clinical_count = _safe_int(row.get("clinical_annotation_count"))
        variant_count = _safe_int(row.get("variant_annotation_count"))
        evidence_weight = _score_from_count(clinical_count + variant_count, cap=30)
        if row.get("label_has_dosing_info") == "True":
            evidence_weight = min(evidence_weight + 0.1, 1.0)

        ref_match = normalised_reference.get(canonical_key)
        base_similarity = max(similarity, ref_match.score if ref_match else 0.0)
        score = compute_relevance_score(base_similarity, evidence_weight)

        payload = {
            "name": row.get("name"),
            "canonical_name": term.canonical,
            "matched_alias": term.matched_alias,
            "match_confidence": round(base_similarity, 3),
            "score": score,
            "type": row.get("type"),
            "clinical_annotation_count": clinical_count,
            "variant_annotation_count": variant_count,
            "label_testing_level": row.get("top_any_drug_label_testing_level"),
            "has_dosing": row.get("label_has_dosing_info") == "True",
            "aliases": list(term.aliases),
        }
        existing = candidates.get(canonical_key)
        if existing is None or payload["score"] > existing["score"]:
            candidates[canonical_key] = payload

    ranked = sorted(candidates.values(), key=lambda row: (row["score"], row["clinical_annotation_count"]), reverse=True)
    return ranked[:limit]


def _summarise_variants(reference_terms: Sequence[str], limit: int = 5) -> List[Dict[str, Any]]:
    matches: List[Dict[str, Any]] = []
    if not reference_terms:
        return matches
    reference_tokens = _token_set_from_strings(reference_terms)
    for row in _load_table(VARIANT_FILE):
        values = [
            row.get("variant_name"),
            row.get("gene_symbols"),
            row.get("synonyms"),
        ]
        if reference_tokens and not reference_tokens.intersection(_token_set_from_strings(values)):
            continue
        matched_value, similarity = _best_match(values, reference_terms)
        if similarity < 0.45:
            continue
        clinical_count = _safe_int(row.get("clinical_annotation_count"))
        variant_count = _safe_int(row.get("variant_annotation_count"))
        evidence_weight = _score_from_count(clinical_count + variant_count, cap=25)
        score = compute_relevance_score(similarity, evidence_weight)
        matches.append({
            "variant_name": row.get("variant_name"),
            "gene_symbols": row.get("gene_symbols"),
            "match_term": matched_value,
            "match_confidence": similarity,
            "score": score,
            "clinical_annotation_count": clinical_count,
            "variant_annotation_count": variant_count,
        })
    matches.sort(key=lambda row: (row["score"], row["clinical_annotation_count"]), reverse=True)
    return matches[:limit]


def _summarise_relationships(
    disease_terms: Sequence[str],
    target_terms: Sequence[str],
    limit: int = 8,
) -> List[Dict[str, Any]]:
    matches: List[Dict[str, Any]] = []
    if not (disease_terms or target_terms):
        return matches
    references = list(disease_terms) + list(target_terms)
    reference_tokens = _token_set_from_strings(references)
    for row in _load_table(RELATIONSHIP_FILE):
        values = [row.get("entity1_name"), row.get("entity2_name")]
        if reference_tokens and not reference_tokens.intersection(_token_set_from_strings(values)):
            continue
        matched_value, similarity = _best_match(values, references)
        if similarity < 0.35:
            continue
        pmids = _tokenise(row.get("pmids"))
        evidence_weight = min(len(pmids) / 5.0, 1.0)
        score = compute_relevance_score(similarity, evidence_weight)
        matches.append({
            "entity1": row.get("entity1_name"),
            "entity1_type": row.get("entity1_type"),
            "entity2": row.get("entity2_name"),
            "entity2_type": row.get("entity2_type"),
            "association": row.get("association"),
            "evidence": row.get("evidence"),
            "pmids": pmids[:3],
            "match_term": matched_value,
            "match_confidence": similarity,
            "score": score,
        })
    matches.sort(key=lambda row: (row["score"], row.get("pmids")), reverse=True)
    return matches[:limit]


def _summarise_phenotypes(symptom_terms: Sequence[str], disease_terms: Sequence[str], limit: int = 5) -> List[Dict[str, Any]]:
    references = list(symptom_terms) + list(disease_terms)
    matches: List[Dict[str, Any]] = []
    if not references:
        return matches
    reference_tokens = _token_set_from_strings(references)
    for row in _load_table(PHENOTYPE_FILE):
        names = [row.get("name"), row.get("alternate_names")]
        if reference_tokens and not reference_tokens.intersection(_token_set_from_strings(names)):
            continue
        matched_value, similarity = _best_match(names, references)
        if similarity < 0.35:
            continue
        cross_refs = _tokenise(row.get("cross_references"))
        evidence_weight = min(len(cross_refs) / 6.0, 1.0)
        phenotype_overlap = min(len(_tokenise(row.get("external_vocabulary"))) / 10.0, 1.0)
        score = compute_relevance_score(similarity, max(evidence_weight, phenotype_overlap), phenotype_overlap)
        matches.append({
            "name": row.get("name"),
            "matched_alias": matched_value,
            "match_confidence": similarity,
            "score": score,
            "cross_references": cross_refs[:5],
        })
    matches.sort(key=lambda row: (row["score"], len(row.get("cross_references", []))), reverse=True)
    return matches[:limit]


def summarise_external_chemistry(
    disease: str,
    targets: Sequence[str],
    symptoms: Sequence[str] | None = None,
) -> Dict[str, Any]:
    disease_terms = [disease] if disease else []
    target_terms = [t for t in targets if t]
    symptom_terms = [s for s in (symptoms or []) if s]

    genes = _summarise_genes(target_terms, limit=6)
    drugs = _summarise_drugs(disease_terms + target_terms, limit=6)
    variants = _summarise_variants(target_terms, limit=6)
    relationships = _summarise_relationships(disease_terms, target_terms, limit=8)
    phenotypes = _summarise_phenotypes(symptom_terms, disease_terms, limit=5)

    alerts: List[str] = []
    if genes:
        alerts.append(f"Gene evidence aligned (top score {genes[0]['score']:.2f}).")
    if drugs:
        alerts.append(f"Therapeutic matches normalised (top score {drugs[0]['score']:.2f}).")
    if variants:
        alerts.append(f"Variant associations identified (top score {variants[0]['score']:.2f}).")
    if phenotypes:
        alerts.append(f"Phenotype overlap detected for {phenotypes[0]['name']}.")
    if relationships:
        alerts.append(f"{len(relationships)} high-confidence knowledge graph links retrieved.")

    dataset_counts = {
        "gene_total": len(_load_table(GENE_FILE)),
        "drug_total": len(_load_table(DRUG_FILE)),
        "variant_total": len(_load_table(VARIANT_FILE)),
        "relationship_total": len(_load_table(RELATIONSHIP_FILE)),
        "phenotype_total": len(_load_table(PHENOTYPE_FILE)),
    }

    return {
        "genes": genes,
        "drugs": drugs,
        "variants": variants,
        "relationships": relationships,
        "phenotypes": phenotypes,
        "alerts": alerts,
        "totals": dataset_counts,
    }


__all__ = ["summarise_external_chemistry"]
