# backend/app/services/intent_engine.py
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Iterable, List, Optional, Tuple


IntentCategory = str  # lightweight alias for clarity


_DISEASE_HINT_WORDS = {
    "asthma",
    "arthritis",
    "alzheimers",
    "alzheimer",
    "oncology",
    "cancer",
    "breast cancer",
    "lung cancer",
    "colon cancer",
    "diabetes",
    "type 1 diabetes",
    "type 2 diabetes",
    "obesity",
    "copd",
    "chronic obstructive pulmonary disease",
    "respiratory infection",
    "respiratory infections",
    "hypertension",
    "cardiovascular disease",
    "heart failure",
    "stroke",
    "parkinsons",
    "parkinson",
    "epilepsy",
    "migraine",
    "psoriasis",
    "dermatitis",
    "lupus",
    "multiple sclerosis",
    "ms",
    "rti",
    "pediatric rti",
    "covid",
    "covid-19",
    "influenza",
    "flu",
    "hepatitis",
    "hiv",
    "aids",
    "tuberculosis",
    "tb",
    "malaria",
    "dengue",
    "rare disease",
    "oncology market",
    "respiratory disease",
    "gastrointestinal disease",
    "ibd",
    "crohns",
    "ulcerative colitis",
    "endocrine disorder",
    "thyroid disorder",
    "cns disorder",
    "neurology",
    "hematology",
    "immunology",
}

_DISEASE_HINT_SET = {term.lower() for term in _DISEASE_HINT_WORDS}

_MEDICAL_KEYWORDS = {
    "disease",
    "syndrome",
    "disorder",
    "cancer",
    "therapy",
    "indication",
    "infection",
    "respiratory",
    "oncology",
    "hematology",
    "neurology",
    "immunology",
    "cardio",
    "metabolic",
    "pediatric",
    "biopharma",
    "clinical",
    "trial",
}

_POPULATION_KEYWORDS: Dict[str, str] = {
    "pediatric": "pediatric",
    "child": "pediatric",
    "children": "pediatric",
    "infant": "pediatric",
    "neonate": "pediatric",
    "adult": "adult",
    "geriatric": "geriatric",
    "senior": "geriatric",
    "elderly": "geriatric",
}

_GEO_KEYWORDS: Dict[str, str] = {
    "us": "US",
    "usa": "US",
    "united states": "US",
    "america": "US",
    "north america": "North America",
    "canada": "Canada",
    "eu": "EU",
    "europe": "Europe",
    "european union": "EU",
    "uk": "UK",
    "united kingdom": "UK",
    "germany": "Germany",
    "france": "France",
    "italy": "Italy",
    "spain": "Spain",
    "india": "India",
    "china": "China",
    "japan": "Japan",
    "latam": "LATAM",
    "latin america": "LATAM",
    "global": "Global",
    "worldwide": "Global",
    "apac": "APAC",
    "asia": "Asia",
}

_GOAL_KEYWORDS: Dict[str, str] = {
    "low competition": "low competition",
    "less competition": "low competition",
    "white space": "low competition",
    "high burden": "high disease burden",
    "high incidence": "high disease burden",
    "market entry": "market entry",
    "launch strategy": "market entry",
    "opportunity": "opportunity assessment",
    "gap": "gap analysis",
    "differentiated": "differentiation",
    "premium": "margin expansion",
}

_CHEMISTRY_KEYWORDS = {
    "molecule",
    "compound",
    "lead optimization",
    "admet",
    "binding affinity",
    "smiles",
    "smarts",
    "qsar",
    "fragment",
    "r-group",
    "receptor",
    "ligand",
    "multi-target",
    "polypharmacology",
    "protein data bank",
    "dock",
    "docking",
    "inhibitor",
    "agonist",
    "antagonist",
    "pharmacophore",
    "in silico",
    "generative",
    "vae",
    "gan",
    "rnn",
    "synthon",
    "scaffold",
    "rdkit",
    "deepchem",
    "synthesis",
}

_STRATEGIC_KEYWORDS = {
    "market",
    "forecast",
    "iqvia",
    "trade",
    "exim",
    "patent",
    "competition",
    "commercial",
    "pricing",
    "reimbursement",
    "trial landscape",
    "clinical pipeline",
    "market share",
    "investment",
    "portfolio",
    "launch",
    "strategy",
    "go-to-market",
    "demand",
    "white space",
    "revenue",
    "sales",
    "geography",
}

_CHEMICAL_INTENT_HINTS = {
    "design",
    "generate",
    "synthesize",
    "propose",
    "optimize",
    "discover",
}

_MEDICAL_CORE_KEYWORDS = {
    "medical",
    "medicine",
    "medication",
    "therapeutic",
    "therapy",
    "treatment",
    "treat",
    "patient",
    "patients",
    "clinical",
    "trial",
    "trials",
    "drug",
    "drugs",
    "pharma",
    "pharmaceutical",
    "biopharma",
    "biotech",
    "biologic",
    "vaccine",
    "immunization",
    "diagnostic",
    "diagnosis",
    "oncology",
    "rare disease",
    "supply chain",
    "patent",
    "formulation",
    "dosage",
    "adverse event",
    "regulatory",
    "fda",
    "ema",
    "payer",
    "reimbursement",
}


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _find_disease(text: str) -> Optional[str]:
    normalized = _normalize(text)
    for term in sorted(_DISEASE_HINT_WORDS, key=len, reverse=True):
        if term in normalized:
            return term
    match = re.search(r"([a-z\s]{3,})\s+(disease|disorder|syndrome|cancer)\b", normalized)
    if match:
        return match.group(0)
    return None


def _find_from_keywords(text: str, mapping: Dict[str, str]) -> Optional[str]:
    normalized = _normalize(text)
    for alias, canonical in mapping.items():
        if alias in normalized:
            return canonical
    return None


def _count_hits(text: str, vocab: Iterable[str]) -> int:
    normalized = _normalize(text)
    return sum(1 for token in vocab if token in normalized)


def _has_medical_context(text: str, fallback_indication: str = "", population: Optional[str] = None) -> bool:
    normalized = _normalize(text)
    core_hits = sum(1 for token in _MEDICAL_CORE_KEYWORDS if token in normalized)
    if core_hits > 0:
        return True
    if fallback_indication and any(keyword in _normalize(fallback_indication) for keyword in _MEDICAL_KEYWORDS):
        return True
    if population and population.strip().lower() in _POPULATION_KEYWORDS:
        return True
    return False


def _infer_focus_topic(text: str) -> Optional[str]:
    normalized = _normalize(text)
    filler = {"the", "and", "with", "to", "for", "within", "around", "about"}

    def _clean(segment: str) -> Optional[str]:
        tokens = [tok for tok in segment.split(" ") if tok and tok not in filler]
        if not tokens:
            return None
        candidate = " ".join(tokens[:5]).strip()
        if candidate.upper() in {geo.upper() for geo in _GEO_KEYWORDS.values()}:
            return None
        return candidate

    patterns = [
        r"(?:for|of|about|regarding|targeting|around|versus)\s+([a-z0-9 \-]{3,})",
        r"(?:treat|therapy|treatment|manage)\s+([a-z0-9 \-]{3,})",
    ]
    for pattern in patterns:
        match = re.search(pattern, normalized)
        if match:
            cleaned = _clean(match.group(1))
            if cleaned:
                return cleaned

    if " in " in normalized:
        left, right = normalized.split(" in ", 1)
        left_tokens = [tok for tok in left.split(" ") if tok and tok not in filler]
        if left_tokens:
            candidate = " ".join(left_tokens[-4:])
            if candidate and candidate.upper() not in {geo.upper() for geo in _GEO_KEYWORDS.values()}:
                return candidate
        cleaned = _clean(right)
        if cleaned:
            return cleaned

    tokens = re.findall(r"[a-z0-9\-]{4,}", normalized)
    if tokens:
        return " ".join(tokens[:3])
    return None


@dataclass
class IntentEntities:
    disease: Optional[str] = None
    population: Optional[str] = None
    geo: Optional[str] = None
    goal: Optional[str] = None
    targets: List[str] = field(default_factory=list)
    modalities: List[str] = field(default_factory=list)
    pathways: List[str] = field(default_factory=list)
    chemistry_notes: List[str] = field(default_factory=list)


@dataclass
class IntentResult:
    category: IntentCategory
    is_medical: bool
    reason: str
    entities: IntentEntities
    confidence: float = 0.0
    strategy_weight: float = 0.0
    chemistry_weight: float = 0.0

    def asdict(self) -> Dict[str, Any]:
        return asdict(self)


class IntentEngine:
    """
    Lightweight intent engine that blends rule-based signals with language-model
    hooks (plumbed via optional embedding endpoints) to categorise medical queries.
    """

    def __init__(self, enable_embeddings: bool = False) -> None:
        self.enable_embeddings = enable_embeddings
        self._embedding_client = None
        if enable_embeddings:
            self._maybe_boot_embeddings()

    def _maybe_boot_embeddings(self) -> None:
        try:
            import sentence_transformers  # type: ignore  # noqa: F401
        except Exception:
            self._embedding_client = None
            return
        # Deferred init; real embedding usage can be wired later.

    # ----- Public API -----
    def classify(self, query: str, fallback_indication: str = "", fallback_geo: str = "") -> IntentResult:
        query = (query or "").strip()
        base_entities = self._extract_entities(query, fallback_indication, fallback_geo)

        strategic_hits = _count_hits(query, _STRATEGIC_KEYWORDS)
        chemical_hits = _count_hits(query, _CHEMISTRY_KEYWORDS | _CHEMICAL_INTENT_HINTS)

        chemistry_verbs = sum(1 for hint in _CHEMICAL_INTENT_HINTS if f"{hint} " in _normalize(query))
        chemical_hits += chemistry_verbs

        strategy_weight = float(strategic_hits)
        chemistry_weight = float(chemical_hits)

        population_hint = base_entities.population or _find_from_keywords(query, _POPULATION_KEYWORDS)
        has_context = _has_medical_context(query, fallback_indication, population_hint)

        category = self._decide_category(strategy_weight, chemistry_weight)
        confidence = self._confidence(strategy_weight, chemistry_weight)

        if not base_entities.disease:
            inferred_topic = _infer_focus_topic(query) if has_context else None
            if has_context or fallback_indication.strip():
                placeholder = (
                    fallback_indication.strip()
                    or (inferred_topic or "").strip()
                    or "General Condition"
                )
                base_entities.disease = placeholder
            else:
                return IntentResult(
                    category=category,
                    is_medical=False,
                    reason="No disease or medical condition detected in query.",
                    entities=base_entities,
                    confidence=confidence,
                    strategy_weight=strategy_weight,
                    chemistry_weight=chemistry_weight,
                )

        reason = "Medical query detected."
        enriched_entities = self._enrich_entities(query, base_entities, category)

        return IntentResult(
            category=category,
            is_medical=True,
            reason=reason,
            entities=enriched_entities,
            confidence=confidence,
            strategy_weight=strategy_weight,
            chemistry_weight=chemistry_weight,
        )

    # ----- Signal helpers -----
    def _extract_entities(
        self,
        query: str,
        fallback_indication: str,
        fallback_geo: str,
    ) -> IntentEntities:
        disease = _find_disease(query)
        population = _find_from_keywords(query, _POPULATION_KEYWORDS)
        geo = _find_from_keywords(query, _GEO_KEYWORDS)
        goal = _find_from_keywords(query, _GOAL_KEYWORDS)

        fallback_indication = (fallback_indication or "").strip()
        fallback_geo = (fallback_geo or "").strip()

        if not disease and fallback_indication:
            fallback_detected = _find_disease(fallback_indication)
            normalized_fallback = _normalize(fallback_indication)
            if fallback_detected:
                disease = fallback_detected
            elif any(keyword in normalized_fallback for keyword in _MEDICAL_KEYWORDS):
                disease = fallback_indication

        if not geo and fallback_geo:
            geo = fallback_geo

        if disease:
            normalized_disease = _normalize(disease)
            if not (_find_disease(disease) or any(keyword in normalized_disease for keyword in _MEDICAL_KEYWORDS)):
                disease = None
            elif normalized_disease not in _DISEASE_HINT_SET:
                if not any(keyword in normalized_disease for keyword in _MEDICAL_KEYWORDS):
                    disease = None

        return IntentEntities(
            disease=disease,
            population=population,
            geo=geo,
            goal=goal,
        )

    def _decide_category(self, strategy_weight: float, chemistry_weight: float) -> IntentCategory:
        if chemistry_weight <= 0 and strategy_weight <= 0:
            return "strategic"
        if chemistry_weight > 0 and strategy_weight > 0:
            ratio = chemistry_weight / max(strategy_weight, 1.0)
            if 0.65 <= ratio <= 1.4:
                return "hybrid"
        if chemistry_weight > strategy_weight:
            return "chemical"
        return "strategic"

    def _confidence(self, strategy_weight: float, chemistry_weight: float) -> float:
        total = strategy_weight + chemistry_weight
        if total <= 0:
            return 0.1
        # dampening so large keyword hits move confidence towards 1.0
        return max(0.2, min(0.95, 0.3 + math.log1p(total) / 3.0))

    def _enrich_entities(
        self,
        query: str,
        entities: IntentEntities,
        category: IntentCategory,
    ) -> IntentEntities:
        normalized = _normalize(query)

        chem_targets = []
        for pattern in [r"target(?:s)? ([A-Za-z0-9\- ]+)", r"against ([A-Za-z0-9\- ]+)"]:
            for match in re.finditer(pattern, normalized):
                candidate = match.group(1).strip()
                if candidate and candidate not in chem_targets:
                    chem_targets.append(candidate)

        # heuristics for modalities/pathways
        known_modalities = {
            "small molecule",
            "biologic",
            "monoclonal antibody",
            "mab",
            "oligonucleotide",
            "cell therapy",
            "gene therapy",
        }
        modalities = [mod for mod in known_modalities if mod in normalized]

        pathways = []
        for pattern in [r"pathway ([A-Za-z0-9\- ]+)", r"via ([A-Za-z0-9\- ]+) pathway"]:
            for match in re.finditer(pattern, normalized):
                candidate = match.group(1).strip()
                if candidate and candidate not in pathways:
                    pathways.append(candidate)

        chemistry_notes = []
        if category in {"chemical", "hybrid"}:
            for hint in sorted(_CHEMISTRY_KEYWORDS, key=len, reverse=True):
                if hint in normalized and len(chemistry_notes) < 10:
                    chemistry_notes.append(hint)

        return IntentEntities(
            disease=entities.disease,
            population=entities.population,
            geo=entities.geo,
            goal=entities.goal,
            targets=chem_targets,
            modalities=modalities,
            pathways=pathways,
            chemistry_notes=chemistry_notes,
        )


__all__ = [
    "IntentEngine",
    "IntentResult",
    "IntentEntities",
    "IntentCategory",
]
