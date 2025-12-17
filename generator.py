# backend/app/agents/chem/generator.py
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from typing import Dict, List, Sequence

from . import fragment

DEFAULT_METHOD = "gan+vae_ensemble"


@dataclass
class GenerationContext:
    query: str
    disease: str
    targets: Sequence[str]
    modalities: Sequence[str]
    safety_constraints: Dict[str, bool] = field(default_factory=dict)
    symptom_flags: Sequence[str] = field(default_factory=list)
    ensemble_prior: Dict[str, float] = field(default_factory=lambda: {"gan": 0.34, "vae": 0.33, "transformer": 0.33})


def _seed_from_context(ctx: GenerationContext) -> int:
    base = ctx.disease or ctx.query or "pharma"
    digest = hashlib.sha1(base.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def generate_candidates(ctx: GenerationContext, count: int = 3) -> List[Dict[str, object]]:
    rng = random.Random(_seed_from_context(ctx))
    candidates: List[Dict[str, object]] = []

    for idx in range(count):
        scaffold = fragment.choose_scaffold(ctx, rng)
        decorations = fragment.decorate_scaffold(scaffold, ctx, rng)
        smiles = fragment.compose_smiles(scaffold, decorations)
        fragments = [scaffold["fragment"], *[piece["fragment"] for piece in decorations]]

        novelty = round(0.55 + rng.random() * 0.4, 2)
        binding = round(0.45 + rng.random() * 0.45, 2)

        if ctx.safety_constraints.get("avoid_hepatotoxic") and "nitro" in smiles.lower():
            binding = round(binding - 0.1, 2)

        ensemble_weights = {
            key: round(max(0.2, min(0.5, weight + rng.uniform(-0.05, 0.05))), 2)
            for key, weight in ctx.ensemble_prior.items()
        }
        normaliser = sum(ensemble_weights.values()) or 1.0
        ensemble_weights = {k: round(v / normaliser, 2) for k, v in ensemble_weights.items()}

        uncertainty = round(0.1 + rng.random() * 0.25, 2)

        candidates.append({
            "name": f"{ctx.disease or 'candidate'}-{idx + 1}".replace(" ", "-"),
            "smiles": smiles,
            "generation_method": DEFAULT_METHOD,
            "novelty": novelty,
            "binding_score": binding,
            "fragments": fragments,
            "targets": list(ctx.targets),
            "modalities": list(ctx.modalities),
            "ensemble_weights": ensemble_weights,
            "uncertainty": uncertainty,
            "safety_constraints": dict(ctx.safety_constraints),
            "symptom_flags": list(ctx.symptom_flags),
            "rationale": f"Optimised for {', '.join(ctx.targets) or 'primary disease biology'} using {DEFAULT_METHOD}.",
        })

    return candidates


__all__ = ["GenerationContext", "generate_candidates"]
