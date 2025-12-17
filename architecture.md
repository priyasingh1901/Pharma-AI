# Chem-Agent+ Personalised Therapeutics Architecture

This document captures the target architecture for the next-generation chemistry workflow that adds personalised drug recommendations, clinical safety guardrails, and explainable decisioning on top of the existing LangGraph-powered Chem-Agent pipeline.

## 1. High-Level Flow

```
User Query + Patient Context
        │
        ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ Input Harmoniser                                                           │
│  • schema validation & unit normalisation                                  │
│  • symptom parsing & critical flag detection (hepatic, pregnancy, etc.)    │
└────────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ Knowledge Enrichment Agents                                                │
│  • Drug Filter (DrugBank, RxNorm, MedIndia, internal formulary)            │
│  • Adverse event knowledge (hepatotoxicity, allergenics, contraindications)│
│  • Pathway Mapper (targets ←→ pathways ←→ phenotypes)                      │
└────────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ Molecule Creation Ensemble                                                 │
│  • scaffold proposal (fragment library + domain heuristics)                │
│  • generative ensemble (GAN + VAE + conditional transformer)               │
│  • ADMET pre-screen + therapeutic fit scoring                              │
└────────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ Targeted Evaluation                                                         │
│  • Docking Agent (liver proteins: CYP2C9/3A4, OATP, bilirubin transporters) │
│  • Toxicology heuristics (DILI, hERG, allergenicity)                        │
│  • Polypharmacy stress tests and feedback loop                              │
└────────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ Explainability & Reliability Layer                                         │
│  • per-candidate XAI cards (shap proxy + rule paths + visual docking cues) │
│  • confidence scoring (ensemble variance + Bayesian posterior)             │
│  • bias audit (race/gender/age counterfactual passes)                      │
│  • self-correction cycle (reinforce / penalise stored heuristics)          │
└────────────────────────────────────────────────────────────────────────────┘
        │
        ▼
Structured payload → LangGraph state → API response → React UI

## 2. Agent Responsibilities

| Agent | Purpose | Key Inputs | Key Outputs |
|-------|---------|------------|-------------|
| `InputValidator` | Schema validation, unit harmonisation, missing value patching | `query`, `params`, patient demographics | clean `PatientContext`, validation warnings |
| `SymptomParser` | Extract age, gender, allergies, comorbidities, symptom clusters from free text (rule patterns + small LM prompt) | textual query + optional form overrides | structured `SymptomProfile`, severity taxonomy, hepatic flag |
| `DrugFilter` | Identify existing drugs matching disease and patient profile. Use rule-based connectors to DrugBank/RxNorm/MedIndia snapshots and internal formulary. Apply exclusion filters for hepatotoxicity, allergen/allergy conflicts, contraindications | `PatientContext`, `SymptomProfile`, knowledge sources | list of vetted `ReferenceTherapy` candidates, exclusion rationale |
| `FragmentPlanner` | Select scaffold seeds mindful of patient constraints (e.g., avoid nitro for hepatic) | `SymptomProfile`, `targets`, `modalities` | scaffold + allowed decorations |
| `MoleculeGenerator` | Run ensemble (GAN+VAE+conditional transformer) to propose molecules. Ensemble weights tracked for XAI. | `GenerationContext`, `FragmentPlanner` output | candidate molecules with provenance metadata |
| `ADMETProfiler` | Evaluate ADMET metrics (existing heuristics + new risk signals). | generated candidates | ADMET map, toxicity alerts |
| `DockingAgent` | Dock novel molecules & known drugs against liver proteins (CYP, UGT, SLCO). Use quick scoring functions with fallback heuristics. | candidate molecules, structure files | docking scores, binding poses, toxicity hints |
| `PathwayMapper` | Link targets to pathways (bilirubin metabolism, inflammation cascade, etc.) and infer mechanistic fit. | `targets`, `PatientContext`, knowledge graph | pathway alignment summary, contraindications |
| `BiasEvaluator` | Run fairness checks across race, gender, age counterfactual contexts. | `PatientContext`, scoring outputs | bias metrics, mitigation notes |
| `ReliabilityMonitor` | Run stress/adversarial scenarios (polypharmacy, comorbidity variants) and compute robustness scores. | candidate set, `DrugFilter` data | reliability index, flagged scenarios |
| `ExplainabilityEngine` | Compose human-readable rationales using XAI artefacts, highlight key drivers, produce confidence score. | all preceding outputs | per-candidate and portfolio explanations |

Agents communicate through typed payloads (Pydantic models) to preserve traceability and support LangGraph node composition.

## 3. Data Models & State

- Extend `MoleculeCard` with:
  - `confidence`, `docking`, `pathways`, `safety_flags`, `bias_report`, `reliability`.
- Extend `ChemistryOut` with:
  - `patient_context`, `reference_drugs`, `alerts`, `stress_tests`, `explanations`, `confidence_overview`.
- Add shared models (e.g., `PatientContext`, `SymptomProfile`, `DockingResult`, `BiasAudit`, `ReliabilitySummary`) to `backend/app/models.py`.
- LangGraph state is augmented with `patient_context`, `safety`, and `feedback` buckets enabling downstream graph nodes (e.g., decision agent) to reuse consistent structures.

## 4. Ensemble & Training Strategy

- Leverage three generative backbones (GAN, VAE, conditional transformer) with diversity gating. Store ensemble provenance per molecule for XAI.
- Bayesian model (e.g., Gaussian Process or Bayesian linear layer) provides uncertainty estimates and calibrates final confidence via posterior variance.
- Training metadata recorded in `ReliabilityMonitor` to support future re-training triggers.

## 5. Reliability, Stress Tests, and Self-Correction

1. **Polypharmacy Stress**: simulate co-administration with top filtered drugs, flag CYP competition risk.
2. **Comorbidity Stress**: run patient variants (renal impairment, hepatic failure, pregnancy).
3. **Adversarial Prompts**: detect conflicting instructions (e.g., request for hepatotoxic drugs) and downgrade confidence.
4. **Feedback Loop**: persist feedback into lightweight memory (JSON store) for subsequent runs; negative outcomes penalise heuristics, positive outcomes reinforce scaffold choices.

## 6. Frontend Mapping

- Chemistry tab now shows:
  - Patient panel (demographics, contraindications, alerts).
  - Reference therapies list with exclusion reasons.
  - Molecule cards with ADMET radar, docking scores, pathway chips.
  - Confidence gauge and bias badges.
  - Stress-test heatmap + download links.
- Visual components (2D/3D) sourced from new backend endpoints returning base64 PNG and GLTF/JSON representing 3D coordinates.

## 7. Deployment & Validation

- Input validator blocks incomplete payloads before downstream calls.
- Bias & reliability metrics logged for monitoring dashboards.
- Prospective validation hook writes anonymised recommendations + outcomes to analytics store (placeholder adapter).
- Unit slices added to ensure deterministic behaviour for heuristics.

This design anchors the implementation tasks defined in the roadmap while keeping compatibility with the existing LangGraph orchestration and UI contracts.
