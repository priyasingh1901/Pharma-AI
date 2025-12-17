from typing import Any, Dict, List, Optional
from pydantic import BaseModel


class PatientContext(BaseModel):
    age: Optional[int] = None
    gender: Optional[str] = None
    age_bucket: Optional[str] = None
    allergies: List[str] = []
    symptoms: List[str] = []
    hepatic_involvement: bool = False
    comorbidities: List[str] = []
    medications: List[str] = []
    alerts: List[str] = []
    harmonised: Dict[str, Any] = {}


class SymptomProfile(BaseModel):
    primary_symptoms: List[str] = []
    critical_flags: List[str] = []
    severity_map: Dict[str, str] = {}
    hepatic_involvement: bool = False
    extracted: Dict[str, Any] = {}


class ReferenceTherapy(BaseModel):
    name: str
    source: str = ""
    identifiers: Dict[str, Any] = {}
    match_score: float = 0.0
    rationale: str = ""
    exclusion_reasons: List[str] = []
    safety: Dict[str, Any] = {}


class DockingResult(BaseModel):
    protein: str
    target_class: str = ""
    binding_affinity: float = 0.0
    toxicity_risk: str = ""
    confidence: float = 0.0
    notes: str = ""


class BiasAudit(BaseModel):
    groups_tested: List[str] = []
    parity_gaps: Dict[str, float] = {}
    severity: str = "low"
    mitigations: List[str] = []
    notes: List[str] = []


class ReliabilitySummary(BaseModel):
    stress_tests: List[Dict[str, Any]] = []
    robust: bool = True
    alerts: List[str] = []
    confidence_interval: Dict[str, float] = {}


class DatasetCase(BaseModel):
    patient_id: Optional[str] = None
    diagnosis: Optional[str] = None
    overlap_score: float = 0.0
    summary: str = ""
    prescriptions: List[str] = []
    response_score: Optional[float] = None
    country: Optional[str] = None
    age: Optional[str] = None
    gender: Optional[str] = None


class IQVIAOut(BaseModel):
    market_table: List[Dict[str, Any]] = []
    competition_notes: List[str] = []
    charts: List[Dict[str, Any]] = []
    summary: str = ""
    source: str = ""
    metrics: Dict[str, Any] = {}

class EXIMOut(BaseModel):
    import_export_table: List[Dict[str, Any]] = []
    trend_bullets: List[str] = []
    charts: List[Dict[str, Any]] = []
    summary: str = ""
    source: str = ""
    metrics: Dict[str, Any] = {}
    imports: List[Dict[str, Any]] = []
    exports: List[Dict[str, Any]] = []
    trade_balance: Optional[float] = None

class PatentOut(BaseModel):
    patent_table: List[Dict[str, Any]] = []
    fto_risk_summary: str = ""
    heatmap: Optional[Dict[str, Any]] = None
    charts: List[Dict[str, Any]] = []
    summary: str = ""
    source: str = ""
    patents: List[Dict[str, Any]] = []
    fto_risk: Optional[str] = None
    metrics: Dict[str, Any] = {}

class TrialsOut(BaseModel):
    trials_table: List[Dict[str, Any]] = []
    phase_summary: str = ""
    charts: List[Dict[str, Any]] = []
    summary: str = ""
    source: str = ""
    trials: List[Dict[str, Any]] = []
    by_phase: Dict[str, int] = {}
    metrics: Dict[str, Any] = {}

class InternalOut(BaseModel):
    key_takeaways: List[str] = []
    pdf_citations: List[Dict[str, Any]] = []
    # 👇 add this so the quality gate can count evidence
    hits: List[Dict[str, Any]] = []
    documents: List[Dict[str, Any]] = []
    charts: List[Dict[str, Any]] = []
    summary: str = ""
    avg_relevance: float = 0.0
    query: str = ""
    source: str = ""
    metrics: Dict[str, Any] = {}

class WebIntelOut(BaseModel):
    hyperlinked_summary: str = ""
    # 👇 add this so the quality gate can count evidence
    hits: List[Dict[str, Any]] = []
    sources: List[Dict[str, Any]] = []
    charts: List[Dict[str, Any]] = []
    summary: str = ""
    avg_credibility: float = 0.0
    query: str = ""
    source: str = ""
    metrics: Dict[str, Any] = {}

class DecisionOut(BaseModel):
    ranked: List[Dict[str, Any]]
    scoring_model: str = "WSM 0–5 weighted"
    narratives: List[str] = []
    scoring: List[Dict[str, Any]] = []
    recommendations: List[Dict[str, Any]] = []
    rationale: str = ""
    evidence_quality: str = "Medium"
    source_scores: Dict[str, float] = {}
    charts: Dict[str, Any] = {}

class MoleculeCard(BaseModel):
    name: str
    smiles: str
    generation_method: str = ""
    novelty: float = 0.0
    binding_score: float = 0.0
    admet: Dict[str, Any] = {}
    synthesis: Dict[str, Any] = {}
    targets: List[str] = []
    pathways: List[str] = []
    fragments: List[str] = []
    visuals: Dict[str, Any] = {}
    rationale: str = ""
    evidence: Dict[str, Any] = {}
    confidence: float = 0.0
    docking: List[DockingResult] = []
    safety_flags: List[str] = []
    bias_alerts: List[str] = []
    reliability: Dict[str, Any] = {}
    explanation: Dict[str, Any] = {}

class ChemistryOut(BaseModel):
    candidates: List[MoleculeCard] = []
    summary: str = ""
    methodology: str = ""
    evidence_summary: str = ""
    admet_radar: List[Dict[str, Any]] = []
    pathway_graph: Dict[str, Any] = {}
    charts: Dict[str, Any] = {}
    status: str = "ok"
    metrics: Dict[str, Any] = {}
    patient_context: Optional[PatientContext] = None
    symptom_profile: Optional[SymptomProfile] = None
    reference_treatments: List[ReferenceTherapy] = []
    alerts: List[str] = []
    confidence_overview: Dict[str, Any] = {}
    bias_report: Optional[BiasAudit] = None
    stress_tests: List[Dict[str, Any]] = []
    reliability: Optional[ReliabilitySummary] = None
    feedback: Dict[str, Any] = {}
    dataset_cases: List[DatasetCase] = []

class ReportsOut(BaseModel):
    pdf: str
    xlsx: str
    summary_md: str

class PipelineResponse(BaseModel):
    decision: DecisionOut
    reports: ReportsOut
    memory: Dict[str, Any]
