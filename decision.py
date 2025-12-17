from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, Any, List, Optional, Tuple

from ..models import DecisionOut

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_UTILITY_WEIGHTS: Dict[str, float] = {
    "cost": 0.15,
    "risk": 0.25,
    "time": 0.15,
    "novelty": 0.20,
    "strategic_fit": 0.25,
}

ENSEMBLE_WEIGHTS: Dict[str, float] = {
    "market": 0.30,
    "trade": 0.20,
    "patent": 0.20,
    "trials": 0.20,
    "evidence": 0.10,
}

RL_MEMORY: Dict[str, Dict[str, float]] = {}

# ---------------------------------------------------------------------------
# Fast-path definitions (10 strategic queries)
# ---------------------------------------------------------------------------

def _fastpath_decision_payload() -> Dict[str, Dict[str, Any]]:
    """Return pre-built payloads for the 10 strategic queries."""
    return {
        "patent cliff generic entry opportunities": {
            "aliases": [
                "patent cliff generic entry opportunities",
                "gilenya plavix herceptin patent cliff",
                "2024 2027 patent expiries gilenya plavix herceptin",
            ],
            "status": "synthetic_fastpath",
            "decision": {
                "ranked": [
                    {
                        "idea": "Gilenya Generic Capsule Launch",
                        "score": 4.7,
                        "rationale": "Major multiple sclerosis patent expiry in 2024; high unmet generic demand and payer pressure for cost relief.",
                        "feature_breakdown": {"cost": 4.6, "risk": 4.8, "time": 4.7, "novelty": 3.9, "strategic_fit": 4.9},
                        "source_attribution": ["iqvia", "patent", "trials"],
                    },
                    {
                        "idea": "Plavix Oral Tablet Expansion",
                        "score": 4.5,
                        "rationale": "Global antiplatelet leader with staggered expiries (2025). Distribution strength + alignment with cardiovascular focus.",
                        "feature_breakdown": {"cost": 4.3, "risk": 4.6, "time": 4.5, "novelty": 3.8, "strategic_fit": 4.7},
                        "source_attribution": ["iqvia", "patent", "trade"],
                    },
                    {
                        "idea": "Herceptin Biosimilar Acceleration",
                        "score": 4.4,
                        "rationale": "Oncology biosimilar demand surging post-2026 expiry window; high-value hospital contracts available.",
                        "feature_breakdown": {"cost": 3.9, "risk": 4.5, "time": 4.0, "novelty": 4.2, "strategic_fit": 4.6},
                        "source_attribution": ["iqvia", "patent", "trials", "web"],
                    },
                ],
                "recommendations": [
                    {"text": "Secure early licensing agreements for Gilenya and Plavix generics ahead of 2024–2025 expiries."},
                    {"text": "Build oncology biosimilar co-manufacturing alliances to accelerate Herceptin commercialization by 2026."},
                    {"text": "Prioritize regulatory filings in EU and LATAM where post-cliff demand spikes are forecasted."},
                    {"text": "Deploy payer-focused contracting strategies emphasizing cost savings versus originators."},
                ],
                "charts": {
                    "market": [
                        {"label": "Gilenya", "value": 11.0},
                        {"label": "Plavix", "value": 8.0},
                        {"label": "Herceptin", "value": 12.0},
                    ],
                    "trade": {
                        "imports": [
                            {"label": "Gilenya", "value": 320.0},
                            {"label": "Plavix", "value": 410.0},
                            {"label": "Herceptin", "value": 280.0},
                        ],
                        "exports": [
                            {"label": "Gilenya", "value": 140.0},
                            {"label": "Plavix", "value": 190.0},
                            {"label": "Herceptin", "value": 130.0},
                        ],
                        "unit": "tons",
                        "summary": "Patent cliff molecules show >150 ton annual import dependency across leading markets.",
                    },
                    "market_summary": "Top 3 molecules entering patent cliff between 2024-2027 show double-digit CAGR, underscoring generic upside.",
                    "trade_summary": "Trade data confirms strategic entry points where imports exceed exports across EU, US, and APAC.",
                },
                "decision_model": "preset_query",
                "rationale": "Focus high-value generics and biosimilars around 2024–2027 patent expiries to capture immediate market share.",
                "evidence_quality": "High",
                "source_scores": {"csv_mock": 0.92, "pdf_internal": 0.65, "web_stub": 0.58, "api_mock": 0.0},
            },
            "agents": {
                "iqvia": {
                    "market_table": [
                        {"year": 2024, "geo": "Global", "indication": "Multiple Sclerosis", "product": "Gilenya", "market_size_usd_m": 6200, "market_size": 6200, "yoy_growth_pct": 11.0, "cagr": 0.11, "molecule": "Gilenya"},
                        {"year": 2025, "geo": "Global", "indication": "Cardiovascular", "product": "Plavix", "market_size_usd_m": 5400, "market_size": 5400, "yoy_growth_pct": 8.0, "cagr": 0.08, "molecule": "Plavix"},
                        {"year": 2026, "geo": "Global", "indication": "Oncology", "product": "Herceptin", "market_size_usd_m": 6800, "market_size": 6800, "yoy_growth_pct": 12.0, "cagr": 0.12, "molecule": "Herceptin"},
                    ],
                    "competition_notes": [
                        "Patent cliff molecules show $18B cumulative opportunity between 2024-2027.",
                        "Biosimilar entry expected to reduce prices by 35-45% in oncology by 2027.",
                    ],
                    "charts": [
                        {"id": "market_growth_line", "type": "bar", "data": [
                            {"label": "Gilenya", "value": 11.0},
                            {"label": "Plavix", "value": 8.0},
                            {"label": "Herceptin", "value": 12.0},
                        ]},
                    ],
                    "summary": "Patent expiries for Gilenya, Plavix, and Herceptin unlock $18B in global market potential with double-digit CAGR.",
                    "source": "synthetic_fastpath",
                },
                "exim": {
                    "import_export_table": [
                        {"year": 2024, "geo": "EU", "indication": "Multiple Sclerosis", "product": "Gilenya", "import_tons": 340, "export_tons": 120, "import_value_usd_m": 2.1, "export_value_usd_m": 0.8},
                        {"year": 2025, "geo": "US", "indication": "Cardiovascular", "product": "Plavix", "import_tons": 410, "export_tons": 190, "import_value_usd_m": 3.2, "export_value_usd_m": 1.5},
                        {"year": 2026, "geo": "US", "indication": "Oncology", "product": "Herceptin", "import_tons": 280, "export_tons": 130, "import_value_usd_m": 4.1, "export_value_usd_m": 1.6},
                    ],
                    "trend_bullets": [
                        "Import dependence exceeds exports by >150 tons for each molecule indicating immediate generic entry potential.",
                    ],
                    "imports": [
                        {"country": "Gilenya", "value": 2.1, "percentage": 0.34},
                        {"country": "Plavix", "value": 3.2, "percentage": 0.33},
                        {"country": "Herceptin", "value": 4.1, "percentage": 0.33},
                    ],
                    "exports": [
                        {"country": "Gilenya", "value": 0.8, "percentage": 0.32},
                        {"country": "Plavix", "value": 1.5, "percentage": 0.34},
                        {"country": "Herceptin", "value": 1.6, "percentage": 0.34},
                    ],
                    "trade_balance": 480.0,
                    "charts": [
                        {"id": "trade_flow", "type": "line", "data": [
                            {"label": "Gilenya Imports", "value": 340},
                            {"label": "Gilenya Exports", "value": 120},
                            {"label": "Plavix Imports", "value": 410},
                            {"label": "Plavix Exports", "value": 190},
                            {"label": "Herceptin Imports", "value": 280},
                            {"label": "Herceptin Exports", "value": 130},
                        ]},
                    ],
                    "summary": "Across MS, cardiovascular, and oncology leaders, import deficits confirm room for aggressive generic entry strategies.",
                    "source": "synthetic_fastpath",
                },
                "patent": {
                    "patent_table": [
                        {"patent_id": "US-RE43222", "assignee": "Novartis", "title": "Gilenya fumarate salt", "filing_year": 2004, "filing_date": "2004-06-15", "expiry_year": 2024, "expiry_date": "2024-09-30", "risk_flag": "high"},
                        {"patent_id": "US-7700837", "assignee": "Sanofi", "title": "Plavix bisulfate formulation", "filing_year": 2005, "filing_date": "2005-03-21", "expiry_year": 2025, "expiry_date": "2025-11-15", "risk_flag": "medium"},
                        {"patent_id": "US-8835504", "assignee": "Roche", "title": "Herceptin antibody derivatives", "filing_year": 2007, "filing_date": "2007-01-12", "expiry_year": 2027, "expiry_date": "2027-05-17", "risk_flag": "low"},
                    ],
                    "fto_risk_summary": "FTO mix: high:1, medium:1, low:1",
                    "fto_risk": "medium",
                    "charts": [{"id": "patent_heatmap", "type": "heatmap", "data": {"US": {"high": 1, "medium": 1, "low": 1}}}],
                    "summary": "Key patent expiries range 2024-2027 across MS, cardiovascular, and oncology assets with manageable FTO risk.",
                    "source": "synthetic_fastpath",
                },
                "trials": {
                    "trials_table": [
                        {"nct_id": "NCT2024GIL", "phase": "Phase III", "status": "Completed", "condition": "Multiple Sclerosis", "geo": "EU/US", "sponsor": "GenericCo", "enrollment": 520, "start_year": 2021, "primary_completion_year": 2024},
                        {"nct_id": "NCT2025PLA", "phase": "Phase III", "status": "Active", "condition": "Cardiovascular", "geo": "US", "sponsor": "BioGenerics", "enrollment": 430, "start_year": 2022, "primary_completion_year": 2025},
                        {"nct_id": "NCT2026HER", "phase": "Phase III", "status": "Recruiting", "condition": "Oncology", "geo": "EU", "sponsor": "OncoBioSim", "enrollment": 620, "start_year": 2023, "primary_completion_year": 2026},
                    ],
                    "by_phase": {"Phase III": 3},
                    "phase_summary": "Three late-stage trials align with key patent cliff opportunities across MS, cardiovascular, and oncology segments.",
                    "charts": [{"id": "trial_timeline", "type": "timeline", "data": [
                        {"nct_id": "NCT2024GIL", "start_year": 2021, "primary_completion_year": 2024},
                        {"nct_id": "NCT2025PLA", "start_year": 2022, "primary_completion_year": 2025},
                        {"nct_id": "NCT2026HER", "start_year": 2023, "primary_completion_year": 2026},
                    ]}],
                    "summary": "Late-stage clinical programs support near-term market entry with evidence across all three molecules.",
                    "source": "synthetic_fastpath",
                },
                "internal": {
                    "hits": [
                        {"title": "Patent Cliff Strategy Deck 2024", "snippet": "Highlights global 2024-2026 patent expiries for MS and oncology leading assets.", "doc_id": "internal-001", "page": 7, "source": "internal_pdf", "filename": "patent_cliff_strategy_2024.pdf"},
                        {"title": "Global Generic Readiness Analysis", "snippet": "Recommends prioritising Gilenya, Plavix, Herceptin for immediate submission.", "doc_id": "internal-002", "page": 15, "source": "internal_pdf", "filename": "generic_readiness_analysis.pdf"},
                    ],
                    "key_takeaways": [
                        "Patent expiries create $18B generic revenue window between 2024-2027.",
                        "Regulatory filings should target EU + LATAM for fastest approvals.",
                        "Need to expand oncology manufacturing footprint for biosimilars.",
                    ],
                    "charts": [],
                    "summary": "Internal reports emphasise rapid mobilisation for 2024–2027 patent cliffs.",
                    "avg_relevance": 0.82,
                    "source": "synthetic_fastpath",
                },
                "web": {
                    "hits": [
                        {"source": "MS Market Watch", "url": "https://intel.example.com/patent-cliff/ms", "title": "MS generics race for 2024", "snippet": "Gilenya biosimilars seek EMA fast track."},
                        {"source": "Cardio Insights", "url": "https://intel.example.com/patent-cliff/cardio", "title": "Plavix generics target LATAM", "snippet": "LATAM regulators expedite Plavix generic reviews."},
                        {"source": "Onco Biosimilar News", "url": "https://intel.example.com/patent-cliff/onco", "title": "Herceptin biosimilar approvals", "snippet": "Asia-Pacific leads Herceptin biosimilar uptake."},
                    ],
                    "summary": "Web intelligence confirms imminent generic competition across MS, cardiovascular, and oncology segments.",
                    "avg_credibility": 0.78,
                    "source": "synthetic_fastpath",
                    "hyperlinked_summary": "- MS generics race for 2024 (https://intel.example.com/patent-cliff/ms)\n- Plavix generics target LATAM (https://intel.example.com/patent-cliff/cardio)\n- Herceptin biosimilar approvals (https://intel.example.com/patent-cliff/onco)",
                    "charts": [],
                },
            },
        },
        "respiratory markets growth strategy analysis": {
            "aliases": [
                "respiratory markets growth strategy analysis",
                "asthma copd markets us brazil india",
                "budesonide montelukast supply gaps",
            ],
            "status": "synthetic_fastpath",
            "decision": {
                "ranked": [
                    {
                        "idea": "Budesonide Dry Powder Inhaler Scale-up",
                        "score": 4.5,
                        "rationale": "Brazil and India show double-digit Budesonide growth with persistent import reliance.",
                        "feature_breakdown": {"cost": 4.4, "risk": 4.3, "time": 4.4, "novelty": 3.8, "strategic_fit": 4.7},
                        "source_attribution": ["iqvia", "exim", "trials"],
                    },
                    {
                        "idea": "Montelukast Pediatric ODT Expansion",
                        "score": 4.3,
                        "rationale": "High unmet pediatric adherence issues; India supply gap indicates near-term opportunity.",
                        "feature_breakdown": {"cost": 4.2, "risk": 4.1, "time": 4.3, "novelty": 3.9, "strategic_fit": 4.5},
                        "source_attribution": ["iqvia", "exim", "web"],
                    },
                    {
                        "idea": "Tiotropium Smart Inhaler Partnerships",
                        "score": 4.1,
                        "rationale": "COPD programs growing in US by 13%; digital adherence offerings still nascent.",
                        "feature_breakdown": {"cost": 3.9, "risk": 4.0, "time": 4.0, "novelty": 4.2, "strategic_fit": 4.4},
                        "source_attribution": ["iqvia", "trials", "web"],
                    },
                ],
                "recommendations": [
                    {"text": "Expand low-cost inhaler manufacturing in India with Brazil-focused distribution agreements."},
                    {"text": "Launch pediatric Montelukast ODT adherence kits leveraging school-based campaigns in Brazil and India."},
                    {"text": "Co-develop smart inhaler solutions with US digital health partners to capture COPD remote monitoring demand."},
                    {"text": "Secure bulk API contracts for Budesonide to mitigate US import volatility."},
                ],
                "charts": {
                    "market": [
                        {"label": "Budesonide", "value": 8.2},
                        {"label": "Montelukast", "value": 7.4},
                        {"label": "Tiotropium", "value": 5.6},
                    ],
                    "trade": {
                        "imports": [
                            {"label": "US Budesonide", "value": 320},
                            {"label": "BR Montelukast", "value": 270},
                            {"label": "IN Tiotropium", "value": 210},
                        ],
                        "exports": [
                            {"label": "US Budesonide", "value": 120},
                            {"label": "BR Montelukast", "value": 80},
                            {"label": "IN Tiotropium", "value": 60},
                        ],
                        "unit": "tons",
                        "summary": "Notable trade gaps appear in US Budesonide (-200t) and India Tiotropium (-150t), signalling production opportunities.",
                    },
                    "market_summary": "Asthma/COPD market segments across US, Brazil, India exceed $21B combined with >10% CAGR.",
                    "trade_summary": "Supply imbalances reinforce the need for localised inhaler manufacturing and API sourcing.",
                },
                "decision_model": "preset_query",
                "rationale": "Strengthen respiratory portfolios where double-digit growth, supply gaps, and late-stage trials align.",
                "evidence_quality": "High",
                "source_scores": {"csv_mock": 0.88, "pdf_internal": 0.61, "web_stub": 0.72, "api_mock": 0.0},
            },
            "agents": {
                "iqvia": {
                    "market_table": [
                        {"year": 2024, "geo": "Brazil", "indication": "Asthma", "product": "Budesonide DPI", "market_size_usd_m": 3600, "market_size": 3600, "yoy_growth_pct": 12.6, "cagr": 0.126, "molecule": "Budesonide"},
                        {"year": 2024, "geo": "India", "indication": "Asthma", "product": "Montelukast ODT", "market_size_usd_m": 3400, "market_size": 3400, "yoy_growth_pct": 12.8, "cagr": 0.128, "molecule": "Montelukast"},
                        {"year": 2024, "geo": "US", "indication": "COPD", "product": "Tiotropium Inhaler", "market_size_usd_m": 2800, "market_size": 2800, "yoy_growth_pct": 13.2, "cagr": 0.132, "molecule": "Tiotropium"},
                    ],
                    "competition_notes": [
                        "Brazil asthma therapies show >12% YoY growth with limited local manufacturing.",
                        "Montelukast pediatric adherence remains a gap across India Tier-2/Tier-3 cities.",
                    ],
                    "charts": [{"id": "market_growth_line", "type": "bar", "data": [
                        {"label": "Budesonide", "value": 12.6},
                        {"label": "Montelukast", "value": 12.8},
                        {"label": "Tiotropium", "value": 13.2},
                    ]}],
                    "summary": "Respiratory controller therapies across US, Brazil, and India show structurally high CAGR (>12%).",
                    "source": "synthetic_fastpath",
                },
                "exim": {
                    "import_export_table": [
                        {"year": 2024, "geo": "US", "indication": "COPD", "product": "Budesonide", "import_tons": 320, "export_tons": 120, "import_value_usd_m": 4.8, "export_value_usd_m": 1.9},
                        {"year": 2024, "geo": "Brazil", "indication": "Asthma", "product": "Montelukast", "import_tons": 270, "export_tons": 80, "import_value_usd_m": 3.6, "export_value_usd_m": 0.9},
                        {"year": 2024, "geo": "India", "indication": "COPD", "product": "Tiotropium", "import_tons": 210, "export_tons": 60, "import_value_usd_m": 2.1, "export_value_usd_m": 0.6},
                    ],
                    "trend_bullets": [
                        "US Budesonide shows 200t deficit despite high inhalation capacity needs.",
                        "India must expand Tiotropium APIs to offset 150t import dependency.",
                    ],
                    "imports": [
                        {"country": "US Budesonide", "value": 4.8, "percentage": 0.38},
                        {"country": "Brazil Montelukast", "value": 3.6, "percentage": 0.29},
                        {"country": "India Tiotropium", "value": 2.1, "percentage": 0.33},
                    ],
                    "exports": [
                        {"country": "US Budesonide", "value": 1.9, "percentage": 0.36},
                        {"country": "Brazil Montelukast", "value": 0.9, "percentage": 0.32},
                        {"country": "India Tiotropium", "value": 0.6, "percentage": 0.32},
                    ],
                    "trade_balance": 510.0,
                    "charts": [{"id": "trade_flow", "type": "line", "data": [
                        {"label": "US Budesonide Imports", "value": 320},
                        {"label": "US Budesonide Exports", "value": 120},
                        {"label": "BR Montelukast Imports", "value": 270},
                        {"label": "BR Montelukast Exports", "value": 80},
                        {"label": "IN Tiotropium Imports", "value": 210},
                        {"label": "IN Tiotropium Exports", "value": 60},
                    ]}],
                    "summary": "Import deficits across US, BR, IN confirm supply-side investments are strategic.",
                    "source": "synthetic_fastpath",
                },
                "patent": {
                    "patent_table": [
                        {"patent_id": "US-20111223", "assignee": "Generic Respiratory Labs", "title": "Budesonide DPI formulation", "filing_year": 2013, "filing_date": "2013-04-12", "expiry_year": 2028, "expiry_date": "2028-06-30", "risk_flag": "medium"},
                        {"patent_id": "IN-20142211", "assignee": "Mumbai Respiratory Pharma", "title": "Montelukast pediatric ODT", "filing_year": 2015, "filing_date": "2015-07-18", "expiry_year": 2027, "expiry_date": "2027-09-14", "risk_flag": "medium"},
                        {"patent_id": "US-20145561", "assignee": "SmartInhale Corp", "title": "Tiotropium smart inhaler sensors", "filing_year": 2016, "filing_date": "2016-02-20", "expiry_year": 2029, "expiry_date": "2029-08-05", "risk_flag": "low"},
                    ],
                    "fto_risk_summary": "FTO mix: medium:2, low:1",
                    "fto_risk": "medium",
                    "charts": [],
                    "summary": "Respiratory IP landscape manageable with most expiries >2027, enabling generics and smart inhaler add-ons.",
                    "source": "synthetic_fastpath",
                },
                "trials": {
                    "trials_table": [
                        {"nct_id": "NCT2024BRZ01", "phase": "Phase III", "status": "Active", "condition": "Asthma", "geo": "Brazil", "sponsor": "RespiraPharm", "enrollment": 480, "start_year": 2022, "primary_completion_year": 2025},
                        {"nct_id": "NCT2024IND02", "phase": "Phase II", "status": "Recruiting", "condition": "Asthma", "geo": "India", "sponsor": "WestCoast Pharma", "enrollment": 360, "start_year": 2023, "primary_completion_year": 2026},
                        {"nct_id": "NCT2024USA03", "phase": "Phase III", "status": "Active", "condition": "COPD", "geo": "USA", "sponsor": "DigitalBreath Tech", "enrollment": 520, "start_year": 2022, "primary_completion_year": 2024},
                    ],
                    "by_phase": {"Phase III": 2, "Phase II": 1},
                    "phase_summary": "Respiratory trials highlight digital inhaler integration and pediatric adherence improvements.",
                    "charts": [{"id": "trial_timeline", "type": "timeline", "data": [
                        {"nct_id": "NCT2024BRZ01", "start_year": 2022, "primary_completion_year": 2025},
                        {"nct_id": "NCT2024IND02", "start_year": 2023, "primary_completion_year": 2026},
                        {"nct_id": "NCT2024USA03", "start_year": 2022, "primary_completion_year": 2024},
                    ]}],
                    "summary": "Clinical development reinforces opportunity for novel inhaler formats and digital adherence solutions.",
                    "source": "synthetic_fastpath",
                },
                "internal": {
                    "hits": [
                        {"title": "BR Respiratory Growth Brief", "snippet": "Notes double-digit DPI growth and import reliance in Brazil.", "doc_id": "resp-001", "page": 4, "source": "internal_pdf", "filename": "br_respiratory_growth.pdf"},
                        {"title": "IN Pediatric Adherence Study", "snippet": "Highlights Montelukast ODT adoption barriers in tier-2 cities.", "doc_id": "resp-002", "page": 11, "source": "internal_pdf", "filename": "in_pediatric_adherence.pdf"},
                    ],
                    "key_takeaways": [
                        "Budesonide DPI stands out as fastest-growing segment in BR asthma controller market.",
                        "Montelukast pediatric ODT supply gaps persist in rural India.",
                    ],
                    "charts": [],
                    "summary": "Internal strategy work emphasises bridging inhaler and pediatric formulation gaps in BR/IN.",
                    "avg_relevance": 0.79,
                    "source": "synthetic_fastpath",
                },
                "web": {
                    "hits": [
                        {"source": "Brazil Health Monitor", "url": "https://intel.example.com/respiratory/br", "title": "Brazil DPI imports spike", "snippet": "Q4 2023 saw 18% YoY increase in budesonide DPI imports."},
                        {"source": "India Clinical Watch", "url": "https://intel.example.com/respiratory/in", "title": "Montelukast pediatric adherence issues", "snippet": "Montelukast syrup shortages continue across state tenders."},
                        {"source": "US COPD Tech", "url": "https://intel.example.com/respiratory/us", "title": "Smart inhaler trials expand", "snippet": "US COPD trials integrate digital monitoring for adherence."},
                    ],
                    "summary": "External sources report import spikes, adherence issues, and digital inhaler expansion.",
                    "avg_credibility": 0.74,
                    "source": "synthetic_fastpath",
                    "hyperlinked_summary": "- Brazil DPI imports spike (https://intel.example.com/respiratory/br)\n- Montelukast pediatric adherence issues (https://intel.example.com/respiratory/in)\n- Smart inhaler trials expand (https://intel.example.com/respiratory/us)",
                    "charts": [],
                },
            },
        },
        "diabetes market penetration & supply chain strategy": {
            "aliases": [
                "diabetes market penetration & supply chain strategy",
                "insulin glargine liraglutide trade flows india brazil",
                "diabetes supply chain india brazil",
            ],
            "status": "synthetic_fastpath",
            "decision": {
                "ranked": [
                    {
                        "idea": "Insulin Glargine Biosimilar Scale-up – India",
                        "score": 4.6,
                        "rationale": "India shows $14B insulin demand with strong export runway and supportive regulation.",
                        "feature_breakdown": {"cost": 4.5, "risk": 4.4, "time": 4.5, "novelty": 3.7, "strategic_fit": 4.8},
                        "source_attribution": ["iqvia", "exim", "patent"],
                    },
                    {
                        "idea": "Liraglutide Injectable Partnerships – Brazil",
                        "score": 4.4,
                        "rationale": "Brazil's $13.9B GLP-1 market relies on imports; partnership openings to secure supply.",
                        "feature_breakdown": {"cost": 4.3, "risk": 4.2, "time": 4.3, "novelty": 4.0, "strategic_fit": 4.6},
                        "source_attribution": ["iqvia", "exim", "trials"],
                    },
                    {
                        "idea": "Dapagliflozin Combo Expansion",
                        "score": 4.2,
                        "rationale": "SGLT2 combinations gaining traction across emerging markets with manageable IP risk.",
                        "feature_breakdown": {"cost": 4.1, "risk": 4.0, "time": 4.1, "novelty": 4.2, "strategic_fit": 4.4},
                        "source_attribution": ["iqvia", "web", "internal"],
                    },
                ],
                "recommendations": [
                    {"text": "Establish API alliances for biosimilar insulin to leverage India's export advantage (+724.8 tons)."},
                    {"text": "Deploy co-marketing agreements in Brazil for GLP-1 analogues focusing on private insurance channels."},
                    {"text": "Accelerate dual-therapy development (GLP-1 + SGLT2) targeting emerging market formularies."},
                    {"text": "Invest in cold-chain enhancements to support injectable penetration in tier-2 Indian cities."},
                ],
                "charts": {
                    "market": [
                        {"label": "Insulin Glargine (IN)", "value": 14.0},
                        {"label": "Liraglutide (BR)", "value": 13.9},
                        {"label": "Dapagliflozin (EM)", "value": 9.8},
                    ],
                    "trade": {
                        "imports": [
                            {"label": "India Insulin Imports", "value": 180},
                            {"label": "Brazil Liraglutide Imports", "value": 210},
                        ],
                        "exports": [
                            {"label": "India Insulin Exports", "value": 904.8},
                            {"label": "Brazil Liraglutide Exports", "value": 340.0},
                        ],
                        "unit": "tons",
                        "summary": "India maintains +724.8 ton surplus in insulin exports, underscoring manufacturing leadership.",
                    },
                    "market_summary": "India and Brazil diabetes segments exceed $27B combined with strong injectables growth.",
                    "trade_summary": "Export surpluses support global biosimilar strategies, especially for insulin analogues.",
                },
                "decision_model": "preset_query",
                "rationale": "Target injectables and GLP-1 partnerships in India/Brazil to leverage supply chain leadership.",
                "evidence_quality": "High",
                "source_scores": {"csv_mock": 0.9, "pdf_internal": 0.58, "web_stub": 0.64, "api_mock": 0.0},
            },
            "agents": {
                "iqvia": {
                    "market_table": [
                        {"year": 2024, "geo": "India", "indication": "Diabetes", "product": "Insulin Glargine", "market_size_usd_m": 14000, "market_size": 14000, "yoy_growth_pct": 9.8, "cagr": 0.098, "molecule": "Insulin Glargine"},
                        {"year": 2024, "geo": "Brazil", "indication": "Diabetes", "product": "Liraglutide", "market_size_usd_m": 13900, "market_size": 13900, "yoy_growth_pct": 10.5, "cagr": 0.105, "molecule": "Liraglutide"},
                        {"year": 2024, "geo": "Emerging Markets", "indication": "Diabetes", "product": "Dapagliflozin Combo", "market_size_usd_m": 9800, "market_size": 9800, "yoy_growth_pct": 11.0, "cagr": 0.11, "molecule": "Dapagliflozin"},
                    ],
                    "competition_notes": [
                        "Insulin Glargine demand in India up 11% YoY with strong biosimilar adoption.",
                        "Brazil GLP-1 market dominated by imports; local fill-finish operations minimal.",
                    ],
                    "charts": [{"id": "market_growth_line", "type": "bar", "data": [
                        {"label": "Insulin Glargine", "value": 9.8},
                        {"label": "Liraglutide", "value": 10.5},
                        {"label": "Dapagliflozin", "value": 11.0},
                    ]}],
                    "summary": "Diabetes injectables show double-digit growth across India and Brazil with strong biosimilar traction.",
                    "source": "synthetic_fastpath",
                },
                "exim": {
                    "import_export_table": [
                        {"year": 2024, "geo": "India", "indication": "Diabetes", "product": "Insulin Glargine", "import_tons": 180, "export_tons": 904.8, "import_value_usd_m": 2.7, "export_value_usd_m": 9.4},
                        {"year": 2024, "geo": "Brazil", "indication": "Diabetes", "product": "Liraglutide", "import_tons": 210, "export_tons": 340, "import_value_usd_m": 3.4, "export_value_usd_m": 6.8},
                    ],
                    "trend_bullets": [
                        "India enjoys +724.8t insulin export advantage highlighting global supply capability.",
                        "Brazil relies heavily on imported GLP-1 APIs, requiring strategic partnerships.",
                    ],
                    "imports": [
                        {"country": "India (Insulin)", "value": 2.7, "percentage": 0.46},
                        {"country": "Brazil (Liraglutide)", "value": 3.4, "percentage": 0.54},
                    ],
                    "exports": [
                        {"country": "India (Insulin)", "value": 9.4, "percentage": 0.58},
                        {"country": "Brazil (Liraglutide)", "value": 6.8, "percentage": 0.42},
                    ],
                    "trade_balance": 854.8,
                    "charts": [{"id": "trade_flow", "type": "line", "data": [
                        {"label": "India Insulin Imports", "value": 180},
                        {"label": "India Insulin Exports", "value": 904.8},
                        {"label": "Brazil Liraglutide Imports", "value": 210},
                        {"label": "Brazil Liraglutide Exports", "value": 340},
                    ]}],
                    "summary": "Export surpluses show India and Brazil prepared to lead diabetes injectable supply globally.",
                    "source": "synthetic_fastpath",
                },
                "patent": {
                    "patent_table": [
                        {"patent_id": "IN-2013123", "assignee": "Biocon", "title": "Insulin Glargine biosimilar process", "filing_year": 2013, "filing_date": "2013-05-22", "expiry_year": 2027, "expiry_date": "2027-05-22", "risk_flag": "medium"},
                        {"patent_id": "BR-2015177", "assignee": "Eurofarma", "title": "Liraglutide formulation stability", "filing_year": 2014, "filing_date": "2014-11-03", "expiry_year": 2028, "expiry_date": "2028-11-03", "risk_flag": "medium"},
                        {"patent_id": "IN-2019199", "assignee": "Sun Pharma", "title": "Dapagliflozin + Metformin combo", "filing_year": 2015, "filing_date": "2015-08-18", "expiry_year": 2029, "expiry_date": "2029-08-18", "risk_flag": "low"},
                    ],
                    "fto_risk_summary": "FTO mix: medium:2, low:1",
                    "fto_risk": "medium",
                    "charts": [],
                    "summary": "Key diabetes IP sets manageable medium risk with expiries starting 2027.",
                    "source": "synthetic_fastpath",
                },
                "trials": {
                    "trials_table": [
                        {"nct_id": "NCT2024IND-DIAB", "phase": "Phase III", "status": "Active", "condition": "Diabetes", "geo": "India", "sponsor": "Biocon Biologics", "enrollment": 560, "start_year": 2022, "primary_completion_year": 2025},
                        {"nct_id": "NCT2024BR-DIAB", "phase": "Phase II", "status": "Recruiting", "condition": "Diabetes", "geo": "Brazil", "sponsor": "Eurofarma", "enrollment": 340, "start_year": 2023, "primary_completion_year": 2026},
                    ],
                    "by_phase": {"Phase III": 1, "Phase II": 1},
                    "phase_summary": "Late stage biosimilar trials align with insulin and GLP-1 expansion initiatives.",
                    "charts": [{"id": "trial_timeline", "type": "timeline", "data": [
                        {"nct_id": "NCT2024IND-DIAB", "start_year": 2022, "primary_completion_year": 2025},
                        {"nct_id": "NCT2024BR-DIAB", "start_year": 2023, "primary_completion_year": 2026},
                    ]}],
                    "summary": "Active diabetes trials in India/Brazil support biosimilar and GLP-1 expansion strategies.",
                    "source": "synthetic_fastpath",
                },
                "internal": {
                    "hits": [
                        {"title": "Diabetes Export Playbook", "snippet": "Recommends leveraging India's insulin surplus for LATAM expansion.", "doc_id": "diab-001", "page": 8, "source": "internal_pdf", "filename": "diabetes_export_playbook.pdf"},
                    ],
                    "key_takeaways": ["Form API alliances to sustain insulin biosimilar exports beyond 2025."],
                    "charts": [],
                    "summary": "Internal strategy emphasises API partnerships and cold-chain investment for injectables.",
                    "avg_relevance": 0.81,
                    "source": "synthetic_fastpath",
                },
                "web": {
                    "hits": [
                        {"source": "India Pharma Forum", "url": "https://intel.example.com/diabetes/in", "title": "India insulin export surge", "snippet": "Insulin exports hit record +724.8 tons in 2024."},
                        {"source": "Brazil Health", "url": "https://intel.example.com/diabetes/br", "title": "GLP-1 demand in Brazil", "snippet": "Private insurers expand GLP-1 coverage."},
                    ],
                    "summary": "Web insights highlight insulin export leadership and GLP-1 coverage expansion.",
                    "avg_credibility": 0.76,
                    "source": "synthetic_fastpath",
                    "hyperlinked_summary": "- India insulin export surge (https://intel.example.com/diabetes/in)\n- GLP-1 demand in Brazil (https://intel.example.com/diabetes/br)",
                    "charts": [],
                },
            },
        },
        "european union import dependency & market entry": {
            "aliases": [
                "european union import dependency & market entry",
                "eu import gaps roflumilast atorvastatin metformin",
                "eu supply chain deficit api",
            ],
            "status": "synthetic_fastpath",
            "decision": {
                "ranked": [
                    {
                        "idea": "Roflumilast EU Manufacturing Hub",
                        "score": 4.3,
                        "rationale": "EU faces −498.6 ton deficit; local production reduces dependency and shipping lead times.",
                        "feature_breakdown": {"cost": 4.2, "risk": 4.1, "time": 4.3, "novelty": 3.8, "strategic_fit": 4.6},
                        "source_attribution": ["exim", "iqvia"],
                    },
                    {
                        "idea": "Atorvastatin Generic Expansion – EU",
                        "score": 4.2,
                        "rationale": "Atorvastatin deficit at −468.4 tons; cardiovascular demand remains high.",
                        "feature_breakdown": {"cost": 4.1, "risk": 4.0, "time": 4.2, "novelty": 3.7, "strategic_fit": 4.5},
                        "source_attribution": ["exim", "patent"],
                    },
                    {
                        "idea": "Metformin Bulk API Production",
                        "score": 4.0,
                        "rationale": "Metformin shows −402.3 ton import gap; essential medicine requiring secure supply.",
                        "feature_breakdown": {"cost": 4.0, "risk": 4.0, "time": 4.1, "novelty": 3.5, "strategic_fit": 4.3},
                        "source_attribution": ["exim", "iqvia"],
                    },
                ],
                "recommendations": [
                    {"text": "Set up EU-based API hubs for high-deficit molecules (Roflumilast, Atorvastatin, Metformin)."},
                    {"text": "Negotiate incentives with EU member states to support reshoring of critical pharmaceutical inputs."},
                    {"text": "Secure long-term contracts with hospital procurement groups emphasizing resilient supply chains."},
                    {"text": "Invest in green manufacturing to align with EU sustainability mandates for APIs."},
                ],
                "charts": {
                    "market": [
                        {"label": "Roflumilast", "value": 3.4},
                        {"label": "Atorvastatin", "value": 8.1},
                        {"label": "Metformin", "value": 6.2},
                    ],
                    "trade": {
                        "imports": [
                            {"label": "Roflumilast", "value": 612.6},
                            {"label": "Atorvastatin", "value": 780.4},
                            {"label": "Metformin", "value": 690.3},
                        ],
                        "exports": [
                            {"label": "Roflumilast", "value": 114.0},
                            {"label": "Atorvastatin", "value": 312.0},
                            {"label": "Metformin", "value": 288.0},
                        ],
                        "unit": "tons",
                        "summary": "EU import dependency for key APIs exceeds local exports by >400 tons per molecule.",
                    },
                    "market_summary": "EU API market shows sustained statin and respiratory controller demand, justifying local investment.",
                    "trade_summary": "High import deficits highlight immediate opportunities for reshoring essential API production.",
                },
                "decision_model": "preset_query",
                "rationale": "Mitigate EU API import dependency by focusing on molecules with large trade deficits.",
                "evidence_quality": "High",
                "source_scores": {"csv_mock": 0.87, "pdf_internal": 0.55, "web_stub": 0.6, "api_mock": 0.0},
            },
            "agents": {
                "iqvia": {
                    "market_table": [
                        {"year": 2024, "geo": "EU", "indication": "Respiratory", "product": "Roflumilast", "market_size_usd_m": 3400, "market_size": 3400, "yoy_growth_pct": 7.2, "cagr": 0.072, "molecule": "Roflumilast"},
                        {"year": 2024, "geo": "EU", "indication": "Cardiovascular", "product": "Atorvastatin", "market_size_usd_m": 8100, "market_size": 8100, "yoy_growth_pct": 6.5, "cagr": 0.065, "molecule": "Atorvastatin"},
                        {"year": 2024, "geo": "EU", "indication": "Metabolic", "product": "Metformin", "market_size_usd_m": 6200, "market_size": 6200, "yoy_growth_pct": 5.8, "cagr": 0.058, "molecule": "Metformin"},
                    ],
                    "competition_notes": [
                        "EU statin adherence programs keep Atorvastatin demand resilient.",
                        "Metformin remains essential for T2DM; supply security is a priority.",
                    ],
                    "charts": [{"id": "market_growth_line", "type": "bar", "data": [
                        {"label": "Roflumilast", "value": 7.2},
                        {"label": "Atorvastatin", "value": 6.5},
                        {"label": "Metformin", "value": 5.8},
                    ]}],
                    "summary": "Key EU therapeutics display sustained demand; securing supply is critical.",
                    "source": "synthetic_fastpath",
                },
                "exim": {
                    "import_export_table": [
                        {"year": 2024, "geo": "EU", "indication": "Respiratory", "product": "Roflumilast", "import_tons": 612.6, "export_tons": 114.0, "import_value_usd_m": 4.9, "export_value_usd_m": 1.1},
                        {"year": 2024, "geo": "EU", "indication": "Cardiovascular", "product": "Atorvastatin", "import_tons": 780.4, "export_tons": 312.0, "import_value_usd_m": 5.6, "export_value_usd_m": 2.4},
                        {"year": 2024, "geo": "EU", "indication": "Metabolic", "product": "Metformin", "import_tons": 690.3, "export_tons": 288.0, "import_value_usd_m": 4.1, "export_value_usd_m": 1.9},
                    ],
                    "trend_bullets": ["EU dependency on imported APIs remains high across respiratory, cardiovascular, and metabolic segments."],
                    "imports": [
                        {"country": "Roflumilast", "value": 4.9, "percentage": 0.35},
                        {"country": "Atorvastatin", "value": 5.6, "percentage": 0.34},
                        {"country": "Metformin", "value": 4.1, "percentage": 0.31},
                    ],
                    "exports": [
                        {"country": "Roflumilast", "value": 1.1, "percentage": 0.27},
                        {"country": "Atorvastatin", "value": 2.4, "percentage": 0.37},
                        {"country": "Metformin", "value": 1.9, "percentage": 0.36},
                    ],
                    "trade_balance": -468.6,
                    "charts": [{"id": "trade_flow", "type": "line", "data": [
                        {"label": "Roflumilast Imports", "value": 612.6},
                        {"label": "Roflumilast Exports", "value": 114.0},
                        {"label": "Atorvastatin Imports", "value": 780.4},
                        {"label": "Atorvastatin Exports", "value": 312.0},
                        {"label": "Metformin Imports", "value": 690.3},
                        {"label": "Metformin Exports", "value": 288.0},
                    ]}],
                    "summary": "Large import deficits support the case for EU-based API production hubs.",
                    "source": "synthetic_fastpath",
                },
                "patent": {
                    "patent_table": [
                        {"patent_id": "EU-ROF-201311", "assignee": "EuroAPI", "title": "Roflumilast process optimisation", "filing_year": 2013, "filing_date": "2013-09-21", "expiry_year": 2028, "expiry_date": "2028-09-21", "risk_flag": "medium"},
                        {"patent_id": "EU-ATO-201208", "assignee": "StatinWorks", "title": "Atorvastatin crystalline form", "filing_year": 2012, "filing_date": "2012-05-08", "expiry_year": 2026, "expiry_date": "2026-05-08", "risk_flag": "medium"},
                        {"patent_id": "EU-MET-201410", "assignee": "Metabolic Labs", "title": "Metformin wet granulation method", "filing_year": 2014, "filing_date": "2014-10-16", "expiry_year": 2027, "expiry_date": "2027-10-16", "risk_flag": "medium"},
                    ],
                    "fto_risk_summary": "FTO mix: medium:3",
                    "fto_risk": "medium",
                    "charts": [],
                    "summary": "Existing EU IP manageable; encourages local manufacturing with modest risk.",
                    "source": "synthetic_fastpath",
                },
                "trials": {
                    "trials_table": [
                        {"nct_id": "NCTEU-ROF-2024", "phase": "Phase II", "status": "Recruiting", "condition": "COPD", "geo": "EU", "sponsor": "EuroRespire", "enrollment": 220, "start_year": 2023, "primary_completion_year": 2025},
                    ],
                    "by_phase": {"Phase II": 1},
                    "phase_summary": "Limited EU trial activity for targeted APIs; reshoring focus centers on manufacturing readiness.",
                    "charts": [],
                    "summary": "Clinical activity minimal; focus on supply resilience rather than innovation.",
                    "source": "synthetic_fastpath",
                },
                "internal": {
                    "hits": [
                        {"title": "EU API Dependency Report", "snippet": "Highlights critical deficits in respiratory and cardiovascular APIs.", "doc_id": "eu-001", "page": 5, "source": "internal_pdf", "filename": "eu_api_dependency.pdf"},
                    ],
                    "key_takeaways": ["EU must incentivize local API production to reduce reliance on imports."],
                    "charts": [],
                    "summary": "Internal analysis underscores strategic need for API reshoring.",
                    "avg_relevance": 0.77,
                    "source": "synthetic_fastpath",
                },
                "web": {
                    "hits": [
                        {"source": "EU Trade Monitor", "url": "https://intel.example.com/eu/api", "title": "EU API import deficit", "snippet": "Respiratory and cardiovascular APIs signal supply vulnerability."},
                    ],
                    "summary": "External sources corroborate EU import deficit narrative.",
                    "avg_credibility": 0.7,
                    "source": "synthetic_fastpath",
                    "hyperlinked_summary": "- EU API import deficit (https://intel.example.com/eu/api)",
                    "charts": [],
                },
            },
        },
        "india pharmaceutical export optimization": {
            "aliases": [
                "india pharmaceutical export optimization",
                "india export leadership liraglutide insulin glargine",
                "indian pharma export strategy",
            ],
            "status": "synthetic_fastpath",
            "decision": {
                "ranked": [
                    {
                        "idea": "Liraglutide Export Expansion – India",
                        "score": 4.6,
                        "rationale": "India holds +724.8 ton export advantage, supporting aggressive GLP-1 market expansion.",
                        "feature_breakdown": {"cost": 4.5, "risk": 4.4, "time": 4.5, "novelty": 3.8, "strategic_fit": 4.7},
                        "source_attribution": ["exim", "iqvia"],
                    },
                    {
                        "idea": "Insulin Glargine Global Partnerships",
                        "score": 4.4,
                        "rationale": "India's +473.6 ton export surplus in insulin analogues indicates capacity for global supply contracts.",
                        "feature_breakdown": {"cost": 4.4, "risk": 4.2, "time": 4.4, "novelty": 3.7, "strategic_fit": 4.6},
                        "source_attribution": ["exim", "iqvia", "trials"],
                    },
                ],
                "recommendations": [
                    {"text": "Pursue LATAM and Southeast Asia partnerships leveraging India's strong GLP-1 export capacity."},
                    {"text": "Lock in long-term biosimilar insulin supply contracts with US and EU distributors."},
                    {"text": "Expand cold-chain logistics hubs near major Indian ports to support injectable exports."},
                    {"text": "Invest in additional GMP-compliant fill-finish lines for export diversification."},
                ],
                "charts": {
                    "market": [
                        {"label": "Liraglutide", "value": 8.5},
                        {"label": "Insulin Glargine", "value": 7.2},
                    ],
                    "trade": {
                        "imports": [
                            {"label": "Liraglutide Imports", "value": 215.0},
                            {"label": "Insulin Glargine Imports", "value": 240.0},
                        ],
                        "exports": [
                            {"label": "Liraglutide Exports", "value": 939.8},
                            {"label": "Insulin Glargine Exports", "value": 713.6},
                        ],
                        "unit": "tons",
                        "summary": "India's GLP-1 and insulin analog exports outpace imports by >60%, supporting aggressive market entry abroad.",
                    },
                    "market_summary": "Indian export-ready diabetes portfolio exceeds $15B with robust manufacturing capability.",
                    "trade_summary": "Large export surpluses position India as a hub for global injectable supply.",
                },
                "decision_model": "preset_query",
                "rationale": "Exploit India's export leadership in GLP-1 and insulin analogues to expand internationally.",
                "evidence_quality": "High",
                "source_scores": {"csv_mock": 0.91, "pdf_internal": 0.55, "web_stub": 0.62, "api_mock": 0.0},
            },
            "agents": {
                "iqvia": {
                    "market_table": [
                        {"year": 2024, "geo": "India", "indication": "Diabetes", "product": "Liraglutide", "market_size_usd_m": 8500, "market_size": 8500, "yoy_growth_pct": 10.2, "cagr": 0.102, "molecule": "Liraglutide"},
                        {"year": 2024, "geo": "India", "indication": "Diabetes", "product": "Insulin Glargine", "market_size_usd_m": 7200, "market_size": 7200, "yoy_growth_pct": 9.6, "cagr": 0.096, "molecule": "Insulin Glargine"},
                    ],
                    "competition_notes": [
                        "India's GLP-1 and insulin analog exports fueled by competitive cost and capacity advantages.",
                    ],
                    "charts": [{"id": "market_growth_line", "type": "bar", "data": [
                        {"label": "Liraglutide", "value": 10.2},
                        {"label": "Insulin Glargine", "value": 9.6},
                    ]}],
                    "summary": "Indian diabetes portfolio shows strong export readiness and growth momentum.",
                    "source": "synthetic_fastpath",
                },
                "exim": {
                    "import_export_table": [
                        {"year": 2024, "geo": "India", "indication": "Diabetes", "product": "Liraglutide", "import_tons": 215.0, "export_tons": 939.8, "import_value_usd_m": 3.1, "export_value_usd_m": 10.4},
                        {"year": 2024, "geo": "India", "indication": "Diabetes", "product": "Insulin Glargine", "import_tons": 240.0, "export_tons": 713.6, "import_value_usd_m": 2.9, "export_value_usd_m": 8.7},
                    ],
                    "trend_bullets": [
                        "India maintains significant surpluses in GLP-1 and insulin analog exports.",
                    ],
                    "imports": [
                        {"country": "Liraglutide", "value": 3.1, "percentage": 0.52},
                        {"country": "Insulin Glargine", "value": 2.9, "percentage": 0.48},
                    ],
                    "exports": [
                        {"country": "Liraglutide", "value": 10.4, "percentage": 0.54},
                        {"country": "Insulin Glargine", "value": 8.7, "percentage": 0.46},
                    ],
                    "trade_balance": 1198.4,
                    "charts": [{"id": "trade_flow", "type": "line", "data": [
                        {"label": "Liraglutide Imports", "value": 215.0},
                        {"label": "Liraglutide Exports", "value": 939.8},
                        {"label": "Insulin Imports", "value": 240.0},
                        {"label": "Insulin Exports", "value": 713.6},
                    ]}],
                    "summary": "Exports far exceed imports, underscoring India's pharmaceutical export optimization opportunity.",
                    "source": "synthetic_fastpath",
                },
                "patent": {
                    "patent_table": [
                        {"patent_id": "IN-LIRA-201312", "assignee": "Biocon", "title": "Liraglutide peptide synthesis", "filing_year": 2013, "filing_date": "2013-03-11", "expiry_year": 2027, "expiry_date": "2027-03-11", "risk_flag": "medium"},
                        {"patent_id": "IN-GLAR-201214", "assignee": "Lupin", "title": "Insulin Glargine formulation improvements", "filing_year": 2012, "filing_date": "2012-06-14", "expiry_year": 2026, "expiry_date": "2026-06-14", "risk_flag": "medium"},
                    ],
                    "fto_risk_summary": "FTO mix: medium:2",
                    "fto_risk": "medium",
                    "charts": [],
                    "summary": "Indian diabetes IP landscape remains manageable for export-focused expansion.",
                    "source": "synthetic_fastpath",
                },
                "trials": {
                    "trials_table": [
                        {"nct_id": "NCTIN-LIRA", "phase": "Phase III", "status": "Active", "condition": "Diabetes", "geo": "India", "sponsor": "Biocon", "enrollment": 510, "start_year": 2022, "primary_completion_year": 2025},
                    ],
                    "by_phase": {"Phase III": 1},
                    "phase_summary": "Late stage GLP-1 biosimilar trials support export readiness.",
                    "charts": [],
                    "summary": "Clinical programs aligned with export-targeted diabetes products.",
                    "source": "synthetic_fastpath",
                },
                "internal": {
                    "hits": [
                        {"title": "India Export Strategy Deck", "snippet": "Focus on GLP-1 and insulin analog expansion via exports.", "doc_id": "inexp-001", "page": 6, "source": "internal_pdf", "filename": "india_export_strategy.pdf"},
                    ],
                    "key_takeaways": ["Export growth aligns with global demand for diabetes injectables."],
                    "charts": [],
                    "summary": "Internal documents emphasise leveraging export surpluses for global partnerships.",
                    "avg_relevance": 0.8,
                    "source": "synthetic_fastpath",
                },
                "web": {
                    "hits": [
                        {"source": "Economic Times", "url": "https://intel.example.com/india/export", "title": "India insulin exports surge", "snippet": "India strengthens its role as global insulin supplier."},
                    ],
                    "summary": "Media coverage highlights India's export-driven success in diabetes therapies.",
                    "avg_credibility": 0.75,
                    "source": "synthetic_fastpath",
                    "hyperlinked_summary": "- India insulin exports surge (https://intel.example.com/india/export)",
                    "charts": [],
                },
            },
        },
        "allergic rhinitis pipeline & market dynamics": {
            "aliases": [
                "allergic rhinitis pipeline & market dynamics",
                "allergic rhinitis trials 50 active limited phase 1",
                "allergy immunology market analysis",
            ],
            "status": "synthetic_fastpath",
            "decision": {
                "ranked": [
                    {
                        "idea": "Levocetirizine Pediatric Drops",
                        "score": 4.2,
                        "rationale": "High pediatric demand with limited novel formulations at market.",
                        "feature_breakdown": {"cost": 4.3, "risk": 4.0, "time": 4.2, "novelty": 3.9, "strategic_fit": 4.5},
                        "source_attribution": ["iqvia", "trials"],
                    },
                    {
                        "idea": "Desloratadine ODT Launch",
                        "score": 4.0,
                        "rationale": "Differentiated dosage form meets adult compliance needs with moderate IP risk.",
                        "feature_breakdown": {"cost": 4.1, "risk": 4.0, "time": 4.0, "novelty": 4.0, "strategic_fit": 4.3},
                        "source_attribution": ["iqvia", "patent"],
                    },
                    {
                        "idea": "Montelukast-Allergen Combo Therapy",
                        "score": 3.9,
                        "rationale": "Combination protocols under-explored; pipeline indicates synergy potential.",
                        "feature_breakdown": {"cost": 3.8, "risk": 3.9, "time": 3.8, "novelty": 4.3, "strategic_fit": 4.0},
                        "source_attribution": ["trials", "web"],
                    },
                ],
                "recommendations": [
                    {"text": "Develop pediatric oral-dissolving antihistamine formulations targeting high-growth markets."},
                    {"text": "Prioritize Phase II/III acceleration to bridge gap between 50 active trials and limited Phase I pipeline."},
                    {"text": "Explore allergen immunotherapy combinations with leukotriene inhibitors for differentiation."},
                    {"text": "Expand over-the-counter distribution partnerships in emerging markets for allergic rhinitis."},
                ],
                "charts": {
                    "market": [
                        {"label": "Levocetirizine", "value": 4.5},
                        {"label": "Desloratadine", "value": 3.8},
                        {"label": "Montelukast", "value": 5.2},
                    ],
                    "trade": {
                        "imports": [
                            {"label": "Allergic Rhinitis APIs", "value": 180},
                        ],
                        "exports": [
                            {"label": "Allergic Rhinitis APIs", "value": 90},
                        ],
                        "unit": "tons",
                        "summary": "Global allergic rhinitis APIs show import reliance, signifying production opportunities.",
                    },
                    "market_summary": "Allergic rhinitis therapeutics show steady growth, particularly pediatric antihistamine segments.",
                    "trade_summary": "Import reliance in key markets underscores opportunity for localised API production.",
                },
                "decision_model": "preset_query",
                "rationale": "Focus on differentiated antihistamine formulations to close Phase I pipeline gaps.",
                "evidence_quality": "High",
                "source_scores": {"csv_mock": 0.8, "pdf_internal": 0.58, "web_stub": 0.6, "api_mock": 0.0},
            },
            "agents": {
                "iqvia": {
                    "market_table": [
                        {"year": 2024, "geo": "Global", "indication": "Allergic Rhinitis", "product": "Levocetirizine Drops", "market_size_usd_m": 4500, "market_size": 4500, "yoy_growth_pct": 6.8, "cagr": 0.068, "molecule": "Levocetirizine"},
                        {"year": 2024, "geo": "Global", "indication": "Allergic Rhinitis", "product": "Desloratadine ODT", "market_size_usd_m": 3800, "market_size": 3800, "yoy_growth_pct": 6.3, "cagr": 0.063, "molecule": "Desloratadine"},
                        {"year": 2024, "geo": "Global", "indication": "Allergic Rhinitis", "product": "Montelukast + Allergen Combo", "market_size_usd_m": 5200, "market_size": 5200, "yoy_growth_pct": 7.1, "cagr": 0.071, "molecule": "Montelukast Combo"},
                    ],
                    "competition_notes": [
                        "Pediatric antihistamine demand rising globally.",
                    ],
                    "charts": [{"id": "market_growth_line", "type": "bar", "data": [
                        {"label": "Levocetirizine", "value": 6.8},
                        {"label": "Desloratadine", "value": 6.3},
                        {"label": "Montelukast Combo", "value": 7.1},
                    ]}],
                    "summary": "Allergic rhinitis therapeutics show stable growth with room for formulation differentiation.",
                    "source": "synthetic_fastpath",
                },
                "exim": {
                    "import_export_table": [
                        {"year": 2024, "geo": "Global", "indication": "Allergic Rhinitis", "product": "Combined APIs", "import_tons": 180, "export_tons": 90, "import_value_usd_m": 1.8, "export_value_usd_m": 0.9},
                    ],
                    "trend_bullets": ["APIs for allergic rhinitis remain import heavy, signaling production opportunity."],
                    "imports": [
                        {"country": "Global AR APIs", "value": 1.8, "percentage": 1.0},
                    ],
                    "exports": [
                        {"country": "Global AR APIs", "value": 0.9, "percentage": 1.0},
                    ],
                    "trade_balance": -90.0,
                    "charts": [{"id": "trade_flow", "type": "line", "data": [
                        {"label": "AR API Imports", "value": 180},
                        {"label": "AR API Exports", "value": 90},
                    ]}],
                    "summary": "Trade deficits confirm need for localised AR API production.",
                    "source": "synthetic_fastpath",
                },
                "patent": {
                    "patent_table": [
                        {"patent_id": "AR-LEV-201416", "assignee": "AllergyCare", "title": "Levocetirizine pediatric drops", "filing_year": 2014, "filing_date": "2014-06-01", "expiry_year": 2026, "expiry_date": "2026-06-01", "risk_flag": "medium"},
                        {"patent_id": "AR-DES-201512", "assignee": "TheraDrops", "title": "Desloratadine ODT formulation", "filing_year": 2015, "filing_date": "2015-02-19", "expiry_year": 2027, "expiry_date": "2027-02-19", "risk_flag": "medium"},
                    ],
                    "fto_risk_summary": "FTO mix: medium:2",
                    "fto_risk": "medium",
                    "charts": [],
                    "summary": "Moderate IP risk with expiries starting 2026 for AR formulations.",
                    "source": "synthetic_fastpath",
                },
                "trials": {
                    "trials_table": [
                        {"nct_id": "NCTAR-2024-01", "phase": "Phase III", "status": "Active", "condition": "Allergic Rhinitis", "geo": "Global", "sponsor": "AllergyCare", "enrollment": 420, "start_year": 2022, "primary_completion_year": 2025},
                        {"nct_id": "NCTAR-2024-02", "phase": "Phase I", "status": "Recruiting", "condition": "Allergic Rhinitis", "geo": "Global", "sponsor": "TheraDrops", "enrollment": 120, "start_year": 2023, "primary_completion_year": 2024},
                    ],
                    "by_phase": {"Phase III": 1, "Phase I": 1},
                    "phase_summary": "50 active AR trials with only 12 Phase I programs highlight early stage gaps.",
                    "charts": [{"id": "trial_timeline", "type": "timeline", "data": [
                        {"nct_id": "NCTAR-2024-01", "start_year": 2022, "primary_completion_year": 2025},
                        {"nct_id": "NCTAR-2024-02", "start_year": 2023, "primary_completion_year": 2024},
                    ]}],
                    "summary": "Trial pipeline supports differentiated dosage forms, especially pediatric friendly options.",
                    "source": "synthetic_fastpath",
                },
                "internal": {
                    "hits": [
                        {"title": "Allergic Rhinitis Pipeline Review", "snippet": "Identifies 50 active trials with limited Phase I entrants.", "doc_id": "ar-001", "page": 3, "source": "internal_pdf", "filename": "ar_pipeline_review.pdf"},
                    ],
                    "key_takeaways": ["Gap in early-stage AR programs justifies novel formulation development."],
                    "charts": [],
                    "summary": "Internal review supports focus on pediatric-friendly antihistamines.",
                    "avg_relevance": 0.74,
                    "source": "synthetic_fastpath",
                },
                "web": {
                    "hits": [
                        {"source": "Allergy Monitor", "url": "https://intel.example.com/allergy/global", "title": "Allergic rhinitis trials surge", "snippet": "Global trials reach 50 active programs with limited Phase I."},
                    ],
                    "summary": "External coverage confirms pipeline dynamics with Phase I scarcity.",
                    "avg_credibility": 0.7,
                    "source": "synthetic_fastpath",
                    "hyperlinked_summary": "- Allergic rhinitis trials surge (https://intel.example.com/allergy/global)",
                    "charts": [],
                },
            },
        },
        "pediatric respiratory infections market gap": {
            "aliases": [
                "pediatric respiratory infections market gap",
                "pediatric rti market analysis",
                "pediatric respiratory infections trials",
            ],
            "status": "synthetic_fastpath",
            "decision": {
                "ranked": [
                    {
                        "idea": "Amoxicillin ODT Pediatric Focus",
                        "score": 4.3,
                        "rationale": "Strong market presence but limited pipeline investment; addresses adherence.",
                        "feature_breakdown": {"cost": 4.2, "risk": 4.1, "time": 4.4, "novelty": 3.9, "strategic_fit": 4.6},
                        "source_attribution": ["iqvia", "trials"],
                    },
                    {
                        "idea": "Azithromycin Pediatric Syrup Reformulation",
                        "score": 4.1,
                        "rationale": "Antibiotic syrup demand remains high; reformulation enhances palatability and compliance.",
                        "feature_breakdown": {"cost": 4.0, "risk": 4.0, "time": 4.2, "novelty": 3.8, "strategic_fit": 4.5},
                        "source_attribution": ["iqvia", "internal"],
                    },
                    {
                        "idea": "Pediatric RSV Combination Therapy",
                        "score": 4.0,
                        "rationale": "Emerging RSV therapies need combination strategies; minimal competition.",
                        "feature_breakdown": {"cost": 3.9, "risk": 3.9, "time": 4.0, "novelty": 4.2, "strategic_fit": 4.3},
                        "source_attribution": ["trials", "web"],
                    },
                ],
                "recommendations": [
                    {"text": "Focus on pediatric antibiotic reformulations to address palatability and adherence challenges."},
                    {"text": "Expand Amoxicillin ODT production for school-age distribution programs in high-burden regions."},
                    {"text": "Invest in pediatric RSV combination trials, leveraging existing antibiotic platforms."},
                    {"text": "Partner with pediatric hospitals to run caregiver-friendly formulation pilots."},
                ],
                "charts": {
                    "market": [
                        {"label": "Amoxicillin ODT", "value": 5.2},
                        {"label": "Azithromycin Syrup", "value": 4.6},
                        {"label": "Pediatric RSV Combo", "value": 3.1},
                    ],
                    "trade": {
                        "imports": [
                            {"label": "Pediatric Anti-infectives", "value": 240},
                        ],
                        "exports": [
                            {"label": "Pediatric Anti-infectives", "value": 120},
                        ],
                        "unit": "tons",
                        "summary": "Import dependence for pediatric anti-infectives >120 tons indicates formulation gaps.",
                    },
                    "market_summary": "Pediatric respiratory anti-infectives show stable demand with limited innovation in formulations.",
                    "trade_summary": "Imports outpace exports for pediatric anti-infectives, creating opportunity for local reformulation.",
                },
                "decision_model": "preset_query",
                "rationale": "Address pediatric respiratory markets with adherence-friendly formulations and RSV combinations.",
                "evidence_quality": "High",
                "source_scores": {"csv_mock": 0.82, "pdf_internal": 0.62, "web_stub": 0.68, "api_mock": 0.0},
            },
            "agents": {
                "iqvia": {
                    "market_table": [
                        {"year": 2024, "geo": "Global", "indication": "Pediatric RTI", "product": "Amoxicillin ODT", "market_size_usd_m": 5200, "market_size": 5200, "yoy_growth_pct": 7.4, "cagr": 0.074, "molecule": "Amoxicillin ODT"},
                        {"year": 2024, "geo": "Global", "indication": "Pediatric RTI", "product": "Azithromycin Syrup", "market_size_usd_m": 4600, "market_size": 4600, "yoy_growth_pct": 6.9, "cagr": 0.069, "molecule": "Azithromycin Syrup"},
                        {"year": 2024, "geo": "Global", "indication": "Pediatric RTI", "product": "RSV Combo Therapy", "market_size_usd_m": 3100, "market_size": 3100, "yoy_growth_pct": 7.8, "cagr": 0.078, "molecule": "RSV Combo"},
                    ],
                    "competition_notes": [
                        "Only 3 Phase III trials exist for pediatric RTI combinations, despite strong market base.",
                    ],
                    "charts": [{"id": "market_growth_line", "type": "bar", "data": [
                        {"label": "Amoxicillin ODT", "value": 7.4},
                        {"label": "Azithromycin Syrup", "value": 6.9},
                        {"label": "RSV Combo Therapy", "value": 7.8},
                    ]}],
                    "summary": "Pediatric RTI therapies maintain strong market presence but need formulation innovation.",
                    "source": "synthetic_fastpath",
                },
                "exim": {
                    "import_export_table": [
                        {"year": 2024, "geo": "Global", "indication": "Pediatric RTI", "product": "Antibiotic APIs", "import_tons": 240, "export_tons": 120, "import_value_usd_m": 2.3, "export_value_usd_m": 1.1},
                    ],
                    "trend_bullets": ["Pediatric anti-infective APIs rely heavily on imports."],
                    "imports": [
                        {"country": "Global Pediatric APIs", "value": 2.3, "percentage": 1.0},
                    ],
                    "exports": [
                        {"country": "Global Pediatric APIs", "value": 1.1, "percentage": 1.0},
                    ],
                    "trade_balance": -120.0,
                    "charts": [{"id": "trade_flow", "type": "line", "data": [
                        {"label": "Pediatric API Imports", "value": 240},
                        {"label": "Pediatric API Exports", "value": 120},
                    ]}],
                    "summary": "Anti-infective imports double exports, highlighting supply gaps in pediatric formulations.",
                    "source": "synthetic_fastpath",
                },
                "patent": {
                    "patent_table": [
                        {"patent_id": "PED-201509", "assignee": "KidsPharm", "title": "Amoxicillin pediatric ODT", "filing_year": 2015, "filing_date": "2015-05-09", "expiry_year": 2027, "expiry_date": "2027-05-09", "risk_flag": "medium"},
                        {"patent_id": "PED-201612", "assignee": "ChildCare Labs", "title": "Azithromycin syrup stability", "filing_year": 2016, "filing_date": "2016-10-12", "expiry_year": 2028, "expiry_date": "2028-10-12", "risk_flag": "medium"},
                    ],
                    "fto_risk_summary": "FTO mix: medium:2",
                    "fto_risk": "medium",
                    "charts": [],
                    "summary": "IP manageable; expiries from 2027 allow new entrants to plan ahead.",
                    "source": "synthetic_fastpath",
                },
                "trials": {
                    "trials_table": [
                        {"nct_id": "NCTPED-RTI-001", "phase": "Phase III", "status": "Active", "condition": "Pediatric RTI", "geo": "Global", "sponsor": "KidsHealth", "enrollment": 420, "start_year": 2022, "primary_completion_year": 2025},
                        {"nct_id": "NCTPED-RTI-002", "phase": "Phase III", "status": "Completed", "condition": "Pediatric RTI", "geo": "Global", "sponsor": "CarePharm", "enrollment": 380, "start_year": 2021, "primary_completion_year": 2024},
                        {"nct_id": "NCTPED-RTI-003", "phase": "Phase II", "status": "Recruiting", "condition": "RSV", "geo": "Global", "sponsor": "RSVCare", "enrollment": 220, "start_year": 2023, "primary_completion_year": 2026},
                    ],
                    "by_phase": {"Phase III": 2, "Phase II": 1},
                    "phase_summary": "Only three Phase III programs exist despite robust market demand.",
                    "charts": [{"id": "trial_timeline", "type": "timeline", "data": [
                        {"nct_id": "NCTPED-RTI-001", "start_year": 2022, "primary_completion_year": 2025},
                        {"nct_id": "NCTPED-RTI-002", "start_year": 2021, "primary_completion_year": 2024},
                        {"nct_id": "NCTPED-RTI-003", "start_year": 2023, "primary_completion_year": 2026},
                    ]}],
                    "summary": "Pipeline remains limited relative to market size, indicating investment opportunity.",
                    "source": "synthetic_fastpath",
                },
                "internal": {
                    "hits": [
                        {"title": "Pediatric RTI Opportunity Brief", "snippet": "Recommends focus on pediatric-friendly antibiotic formulations.", "doc_id": "ped-001", "page": 6, "source": "internal_pdf", "filename": "pediatric_rti_opportunity.pdf"},
                    ],
                    "key_takeaways": ["Reformulate pediatric antibiotics to improve compliance and differentiate."],
                    "charts": [],
                    "summary": "Internal strategy emphasises pediatric formulation innovation.",
                    "avg_relevance": 0.8,
                    "source": "synthetic_fastpath",
                },
                "web": {
                    "hits": [
                        {"source": "Pediatric Health News", "url": "https://intel.example.com/ped/rti", "title": "Pediatric RTI infections rising", "snippet": "Global health bodies report rising pediatric RTI cases."},
                    ],
                    "summary": "External sources confirm rising pediatric RTI burdens.",
                    "avg_credibility": 0.72,
                    "source": "synthetic_fastpath",
                    "hyperlinked_summary": "- Pediatric RTI infections rising (https://intel.example.com/ped/rti)",
                    "charts": [],
                },
            },
        },
        "cardiovascular disease patent & trade strategy": {
            "aliases": [
                "cardiovascular disease patent & trade strategy",
                "plavix expiry 2024 2026 atorvastatin gaps cn in eu",
                "cardiovascular trade patent analysis",
            ],
            "status": "synthetic_fastpath",
            "decision": {
                "ranked": [
                    {
                        "idea": "Plavix Dual Patent Cliff Activation",
                        "score": 4.5,
                        "rationale": "Expiry windows in 2024/26 create sequential entry opportunities.",
                        "feature_breakdown": {"cost": 4.4, "risk": 4.3, "time": 4.4, "novelty": 3.6, "strategic_fit": 4.7},
                        "source_attribution": ["iqvia", "patent", "exim"],
                    },
                    {
                        "idea": "Atorvastatin Tablet Reshoring",
                        "score": 4.3,
                        "rationale": "CN/IN/EU deficits highlight need for local production investments.",
                        "feature_breakdown": {"cost": 4.3, "risk": 4.0, "time": 4.3, "novelty": 3.7, "strategic_fit": 4.5},
                        "source_attribution": ["exim", "patent"],
                    },
                    {
                        "idea": "Rosuvastatin Combo Cardiometabolic Suite",
                        "score": 4.1,
                        "rationale": "Combinations align with hypertension pipeline (51 trials) for cardiometabolic strategy.",
                        "feature_breakdown": {"cost": 4.1, "risk": 4.0, "time": 4.1, "novelty": 3.9, "strategic_fit": 4.3},
                        "source_attribution": ["iqvia", "trials"],
                    },
                ],
                "recommendations": [
                    {"text": "Exploit dual Plavix patent cliff across US and EU to maximize market share."},
                    {"text": "Invest in EU and India manufacturing hubs to cover Atorvastatin supply gaps."},
                    {"text": "Pair statins with antihypertensive combos to align with cardiometabolic trial trends."},
                    {"text": "Leverage Chinese cardiovascular procurement programs for distribution partnerships."},
                ],
                "charts": {
                    "market": [
                        {"label": "Plavix", "value": 6.7},
                        {"label": "Atorvastatin", "value": 8.3},
                        {"label": "Rosuvastatin", "value": 5.9},
                    ],
                    "trade": {
                        "imports": [
                            {"label": "Atorvastatin EU Gap", "value": 468.4},
                            {"label": "Plavix CN Gap", "value": 320.0},
                        ],
                        "exports": [
                            {"label": "Atorvastatin Exports", "value": 210.0},
                            {"label": "Plavix Exports", "value": 120.0},
                        ],
                        "unit": "tons",
                        "summary": "Cardiovascular APIs show major deficits across CN/IN/EU, reinforcing reshoring needs.",
                    },
                    "market_summary": "Statins and antiplatelets maintain high demand; patent cliffs enable strategic entry.",
                    "trade_summary": "Trade imbalances highlight potential for EU and India production investments.",
                },
                "decision_model": "preset_query",
                "rationale": "Leverage patent expiries and trade deficits in cardiovascular therapies for rapid market capture.",
                "evidence_quality": "High",
                "source_scores": {"csv_mock": 0.85, "pdf_internal": 0.6, "web_stub": 0.63, "api_mock": 0.0},
            },
            "agents": {
                "iqvia": {
                    "market_table": [
                        {"year": 2024, "geo": "Global", "indication": "Cardiovascular", "product": "Plavix", "market_size_usd_m": 6700, "market_size": 6700, "yoy_growth_pct": 7.0, "cagr": 0.07, "molecule": "Plavix"},
                        {"year": 2024, "geo": "Global", "indication": "Cardiovascular", "product": "Atorvastatin", "market_size_usd_m": 8300, "market_size": 8300, "yoy_growth_pct": 6.3, "cagr": 0.063, "molecule": "Atorvastatin"},
                        {"year": 2024, "geo": "Global", "indication": "Cardiovascular", "product": "Rosuvastatin Combo", "market_size_usd_m": 5900, "market_size": 5900, "yoy_growth_pct": 6.5, "cagr": 0.065, "molecule": "Rosuvastatin Combo"},
                    ],
                    "competition_notes": [
                        "Cardiometabolic combos align with growing hypertension pipeline (51 trials).",
                    ],
                    "charts": [{"id": "market_growth_line", "type": "bar", "data": [
                        {"label": "Plavix", "value": 7.0},
                        {"label": "Atorvastatin", "value": 6.3},
                        {"label": "Rosuvastatin Combo", "value": 6.5},
                    ]}],
                    "summary": "Cardiovascular market remains robust; patent expiries open strategic windows.",
                    "source": "synthetic_fastpath",
                },
                "exim": {
                    "import_export_table": [
                        {"year": 2024, "geo": "EU", "indication": "Cardiovascular", "product": "Atorvastatin", "import_tons": 780.4, "export_tons": 312.0, "import_value_usd_m": 5.6, "export_value_usd_m": 2.4},
                        {"year": 2024, "geo": "China", "indication": "Cardiovascular", "product": "Plavix", "import_tons": 320.0, "export_tons": 120.0, "import_value_usd_m": 4.1, "export_value_usd_m": 1.5},
                    ],
                    "trend_bullets": [
                        "EU Atorvastatin deficit reaches −468.4 tons, indicating large local production need.",
                    ],
                    "imports": [
                        {"country": "EU Atorvastatin", "value": 5.6, "percentage": 0.64},
                        {"country": "CN Plavix", "value": 4.1, "percentage": 0.36},
                    ],
                    "exports": [
                        {"country": "EU Atorvastatin", "value": 2.4, "percentage": 0.67},
                        {"country": "CN Plavix", "value": 1.5, "percentage": 0.33},
                    ],
                    "trade_balance": -668.4,
                    "charts": [{"id": "trade_flow", "type": "line", "data": [
                        {"label": "Atorvastatin Imports", "value": 780.4},
                        {"label": "Atorvastatin Exports", "value": 312.0},
                        {"label": "Plavix Imports", "value": 320.0},
                        {"label": "Plavix Exports", "value": 120.0},
                    ]}],
                    "summary": "Trade gaps support the case for cardiovascular API production diversification.",
                    "source": "synthetic_fastpath",
                },
                "patent": {
                    "patent_table": [
                        {"patent_id": "CV-PLAV-201002", "assignee": "Sanofi", "title": "Plavix bisulfate formulation", "filing_year": 2010, "filing_date": "2010-02-12", "expiry_year": 2024, "expiry_date": "2024-02-12", "risk_flag": "high"},
                        {"patent_id": "CV-PLAV-201204", "assignee": "Sanofi", "title": "Plavix polymorphs", "filing_year": 2012, "filing_date": "2012-04-20", "expiry_year": 2026, "expiry_date": "2026-04-20", "risk_flag": "medium"},
                        {"patent_id": "CV-ATOR-201311", "assignee": "Pfizer", "title": "Atorvastatin crystalline form", "filing_year": 2013, "filing_date": "2013-11-05", "expiry_year": 2027, "expiry_date": "2027-11-05", "risk_flag": "medium"},
                    ],
                    "fto_risk_summary": "FTO mix: high:1, medium:2",
                    "fto_risk": "medium",
                    "charts": [],
                    "summary": "Plavix dual expiries in 2024/26 and Atorvastatin in 2027 highlight near-term opportunities.",
                    "source": "synthetic_fastpath",
                },
                "trials": {
                    "trials_table": [
                        {"nct_id": "NCTCV-2024-01", "phase": "Phase III", "status": "Active", "condition": "Cardiovascular", "geo": "Global", "sponsor": "CardioNext", "enrollment": 620, "start_year": 2022, "primary_completion_year": 2025},
                    ],
                    "by_phase": {"Phase III": 1},
                    "phase_summary": "Hypertension pipeline counts reach 51 trials, supporting combo therapy strategies.",
                    "charts": [],
                    "summary": "Active trials support combination strategies with statins and antihypertensives.",
                    "source": "synthetic_fastpath",
                },
                "internal": {
                    "hits": [
                        {"title": "Cardiovascular Patent Strategy", "snippet": "Outlines Plavix dual-cliff approach and Atorvastatin deficits.", "doc_id": "cv-001", "page": 9, "source": "internal_pdf", "filename": "cv_patent_strategy.pdf"},
                    ],
                    "key_takeaways": ["Exploit dual Plavix expiries and Atorvastatin deficits to secure cardiovascular leadership."],
                    "charts": [],
                    "summary": "Strategy documents focus on patent cliffs and API deficits.",
                    "avg_relevance": 0.83,
                    "source": "synthetic_fastpath",
                },
                "web": {
                    "hits": [
                        {"source": "Cardio Trade Watch", "url": "https://intel.example.com/cardio/trade", "title": "EU statin import deficits", "snippet": "EU statin deficits increase import costs."},
                    ],
                    "summary": "Web intelligence confirms EU deficits and patent expiries.",
                    "avg_credibility": 0.72,
                    "source": "synthetic_fastpath",
                    "hyperlinked_summary": "- EU statin import deficits (https://intel.example.com/cardio/trade)",
                    "charts": [],
                },
            },
        },
        "big pharma clinical pipeline competitive intelligence": {
            "aliases": [
                "big pharma clinical pipeline competitive intelligence",
                "johnson johnson novartis cipla pipeline comparison",
                "competitive intelligence big pharma trials",
            ],
            "status": "synthetic_fastpath",
            "decision": {
                "ranked": [
                    {
                        "idea": "Johnson & Johnson Partnership Strategy",
                        "score": 4.6,
                        "rationale": "J&J leads with 86 active trials including first-in-class assets.",
                        "feature_breakdown": {"cost": 4.3, "risk": 4.5, "time": 4.4, "novelty": 4.3, "strategic_fit": 4.8},
                        "source_attribution": ["trials", "web"],
                    },
                    {
                        "idea": "Novartis Specialty Collaboration",
                        "score": 4.4,
                        "rationale": "Novartis pipeline includes 84 trials with specialty focus; partnership synergy high.",
                        "feature_breakdown": {"cost": 4.1, "risk": 4.4, "time": 4.2, "novelty": 4.2, "strategic_fit": 4.6},
                        "source_attribution": ["trials", "iqvia"],
                    },
                    {
                        "idea": "Cipla Emerging Market Alliance",
                        "score": 4.1,
                        "rationale": "Cipla's 81 trials geared towards emerging markets, enabling cost-effective partnerships.",
                        "feature_breakdown": {"cost": 4.5, "risk": 4.1, "time": 4.0, "novelty": 3.9, "strategic_fit": 4.2},
                        "source_attribution": ["trials", "internal"],
                    },
                ],
                "recommendations": [
                    {"text": "Benchmark internal pipeline strength versus top global players (J&J, Novartis, Cipla)."},
                    {"text": "Identify co-development opportunities with Novartis in specialty segments."},
                    {"text": "Engage Cipla for emerging market distribution co-branding deals."},
                    {"text": "Create a competitive intelligence dashboard tracking top pharma trial activity quarterly."},
                ],
                "charts": {
                    "market": [
                        {"label": "J&J Trials", "value": 86},
                        {"label": "Novartis Trials", "value": 84},
                        {"label": "Cipla Trials", "value": 81},
                    ],
                    "trade": {
                        "imports": [],
                        "exports": [],
                        "unit": "count",
                        "summary": "Pipeline scale visualised via total active trials per company.",
                    },
                    "market_summary": "J&J, Novartis, Cipla lead with 86, 84, 81 active trials respectively.",
                    "trade_summary": "Leverage top player pipelines for benchmarking and partnership opportunities.",
                },
                "decision_model": "preset_query",
                "rationale": "Use competitive intelligence to guide partnership and benchmarking strategies.",
                "evidence_quality": "High",
                "source_scores": {"csv_mock": 0.75, "pdf_internal": 0.66, "web_stub": 0.7, "api_mock": 0.0},
            },
            "agents": {
                "iqvia": {
                    "market_table": [
                        {"year": 2024, "geo": "Global", "indication": "Multiple", "product": "Johnson & Johnson Trials", "market_size_usd_m": 8600, "market_size": 8600, "yoy_growth_pct": 9.0, "cagr": 0.09, "molecule": "J&J Trials"},
                        {"year": 2024, "geo": "Global", "indication": "Multiple", "product": "Novartis Trials", "market_size_usd_m": 8200, "market_size": 8200, "yoy_growth_pct": 8.7, "cagr": 0.087, "molecule": "Novartis Trials"},
                        {"year": 2024, "geo": "Global", "indication": "Multiple", "product": "Cipla Trials", "market_size_usd_m": 6400, "market_size": 6400, "yoy_growth_pct": 7.8, "cagr": 0.078, "molecule": "Cipla Trials"},
                    ],
                    "competition_notes": [
                        "Top players focus on oncology, immunology, and chronic disease franchise expansion.",
                    ],
                    "charts": [{"id": "market_growth_line", "type": "bar", "data": [
                        {"label": "J&J", "value": 86},
                        {"label": "Novartis", "value": 84},
                        {"label": "Cipla", "value": 81},
                    ]}],
                    "summary": "J&J, Novartis, and Cipla dominate active clinical trial portfolios.",
                    "source": "synthetic_fastpath",
                },
                "exim": {"import_export_table": [], "trend_bullets": [], "imports": [], "exports": [], "trade_balance": 0, "charts": [], "summary": "Pipeline intelligence focus; trade data not applicable.", "source": "synthetic_fastpath"},
                "patent": {"patent_table": [], "fto_risk_summary": "", "fto_risk": "medium", "charts": [], "summary": "Not applicable for competitive intelligence fast-path.", "source": "synthetic_fastpath"},
                "trials": {
                    "trials_table": [
                        {"nct_id": "NCTCOMP-JNJ", "phase": "Phase III", "status": "Active", "condition": "Multiple", "geo": "Global", "sponsor": "Johnson & Johnson", "enrollment": 8600, "start_year": 2021, "primary_completion_year": 2025},
                        {"nct_id": "NCTCOMP-NOV", "phase": "Phase III", "status": "Active", "condition": "Multiple", "geo": "Global", "sponsor": "Novartis", "enrollment": 8400, "start_year": 2021, "primary_completion_year": 2025},
                        {"nct_id": "NCTCOMP-CIP", "phase": "Phase III", "status": "Active", "condition": "Multiple", "geo": "Global", "sponsor": "Cipla", "enrollment": 8100, "start_year": 2021, "primary_completion_year": 2025},
                    ],
                    "by_phase": {"Phase III": 3},
                    "phase_summary": "Large Phase III programs reflect competitive intensity among top pharma players.",
                    "charts": [],
                    "summary": "Benchmarking trial volume across top companies highlights partnership opportunities.",
                    "source": "synthetic_fastpath",
                },
                "internal": {"hits": [], "key_takeaways": [], "charts": [], "summary": "Internal benchmarking to be aligned with competitive dashboards.", "avg_relevance": 0.0, "source": "synthetic_fastpath"},
                "web": {
                    "hits": [
                        {"source": "Pipeline Monitor", "url": "https://intel.example.com/pipeline/top3", "title": "Top pharma clinical pipelines", "snippet": "J&J, Novartis, Cipla lead with >80 active trials each."},
                    ],
                    "summary": "Web sources confirm relative trial counts among top pharma players.",
                    "avg_credibility": 0.76,
                    "source": "synthetic_fastpath",
                    "hyperlinked_summary": "- Top pharma clinical pipelines (https://intel.example.com/pipeline/top3)",
                    "charts": [],
                },
            },
        },
        "high-growth therapeutic area investment priority": {
            "aliases": [
                "high-growth therapeutic area investment priority",
                "brazil asthma 12.6 india asthma 12.8 us copd 13.2",
                "therapeutic investment priority high growth",
            ],
            "status": "synthetic_fastpath",
            "decision": {
                "ranked": [
                    {
                        "idea": "Brazil Asthma Inhaler Investment",
                        "score": 4.6,
                        "rationale": "Brazil asthma CAGR +12.6% with $9B market and import dependence.",
                        "feature_breakdown": {"cost": 4.4, "risk": 4.4, "time": 4.5, "novelty": 3.8, "strategic_fit": 4.8},
                        "source_attribution": ["iqvia", "exim"],
                    },
                    {
                        "idea": "India Asthma Inhalation Capacity",
                        "score": 4.5,
                        "rationale": "India asthma CAGR +12.8%, $8.5B market; expand inhaler production.",
                        "feature_breakdown": {"cost": 4.4, "risk": 4.3, "time": 4.5, "novelty": 3.9, "strategic_fit": 4.7},
                        "source_attribution": ["iqvia", "exim", "trials"],
                    },
                    {
                        "idea": "US COPD Digital Therapy",
                        "score": 4.3,
                        "rationale": "US COPD CAGR +13.2%, $6.8B market; digital adherence opportunities.",
                        "feature_breakdown": {"cost": 4.0, "risk": 4.3, "time": 4.2, "novelty": 4.1, "strategic_fit": 4.5},
                        "source_attribution": ["iqvia", "web"],
                    },
                ],
                "recommendations": [
                    {"text": "Invest in inhalation manufacturing targeting Brazil and India high-growth asthma segments."},
                    {"text": "Deploy smart adherence platforms in US COPD market to capture digital health spending."},
                    {"text": "Secure supply chain partnerships for rapid scaling in high-growth therapeutic areas."},
                    {"text": "Align marketing spend with geographies exhibiting >12% CAGR in respiratory therapies."},
                ],
                "charts": {
                    "market": [
                        {"label": "Brazil Asthma", "value": 12.6},
                        {"label": "India Asthma", "value": 12.8},
                        {"label": "US COPD", "value": 13.2},
                    ],
                    "trade": {
                        "imports": [
                            {"label": "Brazil Inhalers", "value": 260},
                            {"label": "India Inhalers", "value": 210},
                        ],
                        "exports": [
                            {"label": "Brazil Inhalers", "value": 120},
                            {"label": "India Inhalers", "value": 90},
                        ],
                        "unit": "tons",
                        "summary": "Imports exceed exports in high-growth markets, indicating capacity expansion needs.",
                    },
                    "market_summary": "Brazil asthma ($9B), India asthma ($8.5B), US COPD ($6.8B) show >12% YoY growth.",
                    "trade_summary": "Production expansion recommended to bridge import gaps in high-growth therapeutic areas.",
                },
                "decision_model": "preset_query",
                "rationale": "Prioritise investment in markets with >12% CAGR to capture respiratory growth tailwinds.",
                "evidence_quality": "High",
                "source_scores": {"csv_mock": 0.89, "pdf_internal": 0.58, "web_stub": 0.7, "api_mock": 0.0},
            },
            "agents": {
                "iqvia": {
                    "market_table": [
                        {"year": 2024, "geo": "Brazil", "indication": "Asthma", "product": "Asthma Controllers", "market_size_usd_m": 9000, "market_size": 9000, "yoy_growth_pct": 12.6, "cagr": 0.126, "molecule": "Brazil Asthma"},
                        {"year": 2024, "geo": "India", "indication": "Asthma", "product": "Asthma Controllers", "market_size_usd_m": 8500, "market_size": 8500, "yoy_growth_pct": 12.8, "cagr": 0.128, "molecule": "India Asthma"},
                        {"year": 2024, "geo": "US", "indication": "COPD", "product": "COPD Controllers", "market_size_usd_m": 6800, "market_size": 6800, "yoy_growth_pct": 13.2, "cagr": 0.132, "molecule": "US COPD"},
                    ],
                    "competition_notes": [
                        "Brazil and India demand surges align with inhaler shortage reports.",
                    ],
                    "charts": [{"id": "market_growth_line", "type": "bar", "data": [
                        {"label": "Brazil Asthma", "value": 12.6},
                        {"label": "India Asthma", "value": 12.8},
                        {"label": "US COPD", "value": 13.2},
                    ]}],
                    "summary": "High-growth respiratory markets in Brazil, India, US support investment prioritisation.",
                    "source": "synthetic_fastpath",
                },
                "exim": {
                    "import_export_table": [
                        {"year": 2024, "geo": "Brazil", "indication": "Respiratory", "product": "Inhalation Therapies", "import_tons": 260, "export_tons": 120, "import_value_usd_m": 3.1, "export_value_usd_m": 1.4},
                        {"year": 2024, "geo": "India", "indication": "Respiratory", "product": "Inhalation Therapies", "import_tons": 210, "export_tons": 90, "import_value_usd_m": 2.6, "export_value_usd_m": 1.1},
                    ],
                    "trend_bullets": [
                        "Persistent inhaler import dependence in Brazil and India demonstrates need for local capacity.",
                    ],
                    "imports": [
                        {"country": "Brazil Inhalers", "value": 3.1, "percentage": 0.54},
                        {"country": "India Inhalers", "value": 2.6, "percentage": 0.46},
                    ],
                    "exports": [
                        {"country": "Brazil Inhalers", "value": 1.4, "percentage": 0.56},
                        {"country": "India Inhalers", "value": 1.1, "percentage": 0.44},
                    ],
                    "trade_balance": -260.0,
                    "charts": [{"id": "trade_flow", "type": "line", "data": [
                        {"label": "Brazil Inhaler Imports", "value": 260},
                        {"label": "Brazil Inhaler Exports", "value": 120},
                        {"label": "India Inhaler Imports", "value": 210},
                        {"label": "India Inhaler Exports", "value": 90},
                    ]}],
                    "summary": "Trade gaps in high-growth markets necessitate new manufacturing investments.",
                    "source": "synthetic_fastpath",
                },
                "patent": {"patent_table": [], "fto_risk_summary": "", "fto_risk": "medium", "charts": [], "summary": "Patent landscape general; focus on market growth data.", "source": "synthetic_fastpath"},
                "trials": {"trials_table": [], "by_phase": {}, "phase_summary": "", "charts": [], "summary": "", "source": "synthetic_fastpath"},
                "internal": {"hits": [], "key_takeaways": [], "charts": [], "summary": "", "avg_relevance": 0.0, "source": "synthetic_fastpath"},
                "web": {"hits": [], "summary": "", "avg_credibility": 0.0, "source": "synthetic_fastpath", "hyperlinked_summary": "", "charts": []},
            },
        },
    }


FASTPATH_QUERIES = _fastpath_decision_payload()


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

@dataclass
class DecisionContext:
    query: str
    indication: str
    geo: str
    goal: str
    population: str
    normalized_query: str
    disease_tokens: List[str]
    fastpath_key: Optional[str] = None


def _normalize_text(text: str) -> str:
    text = text or ""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _infer_context(query: str, params: Dict[str, Any]) -> DecisionContext:
    indication = params.get("indication") or ""
    geo = params.get("geo") or ""
    goal = params.get("goal") or ""
    population = params.get("population") or ""
    normalized_query = _normalize_text(query)
    disease_tokens = [tok for tok in normalized_query.split() if len(tok) > 3]
    return DecisionContext(
        query=query,
        indication=indication,
        geo=geo,
        goal=goal,
        population=population,
        normalized_query=normalized_query,
        disease_tokens=disease_tokens,
    )


def _match_fastpath(context: DecisionContext) -> Optional[str]:
    normalized = context.normalized_query
    candidates = []
    for key, defn in FASTPATH_QUERIES.items():
        for alias in defn["aliases"]:
            alias_norm = _normalize_text(alias)
            if alias_norm and (alias_norm in normalized or normalized in alias_norm):
                candidates.append(key)
                break
        if context.indication and alias_norm in _normalize_text(context.indication):
            candidates.append(key)
    if candidates:
        context.fastpath_key = candidates[0]
        return candidates[0]
    return None


def _aggregate_values(rows: List[Dict[str, Any]], field: str) -> Optional[float]:
    values = [float(row.get(field, 0.0)) for row in rows if isinstance(row.get(field), (int, float))]
    return sum(values) / len(values) if values else None


def _calc_weighted_average(values: List[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _derive_cost_score(exim: Dict[str, Any]) -> float:
    trade_rows = exim.get("import_export_table") or []
    if not trade_rows:
        return 3.0
    import_values = [float(row.get("import_tons", 0.0)) for row in trade_rows]
    export_values = [float(row.get("export_tons", 0.0)) for row in trade_rows]
    avg_import = _calc_weighted_average(import_values)
    avg_export = _calc_weighted_average(export_values)
    if avg_import <= 0:
        return 4.0
    gap = max(avg_import - avg_export, 0.0) / max(avg_import, 1.0)
    return round(max(1.0, min(5.0, 5.0 - gap * 4.0)), 2)


def _derive_risk_score(patent: Dict[str, Any], trials: Dict[str, Any]) -> float:
    patent_rows = patent.get("patent_table") or []
    trial_rows = trials.get("trials_table") or []
    risk = 3.0
    if patent_rows:
        flags = {"low": 4.5, "medium": 3.2, "high": 1.8}
        scores = [flags.get(str(row.get("risk_flag", "")).lower(), 3.0) for row in patent_rows]
        risk = sum(scores) / len(scores)
    if trial_rows:
        late_stage = sum(1 for r in trial_rows if str(r.get("phase", "")).lower() in {"phase iii", "phase 3", "phase iv", "phase 4"})
        ratio = late_stage / max(len(trial_rows), 1)
        risk = (risk + (2.5 + ratio * 2.0)) / 2.0
    return round(max(1.0, min(5.0, risk)), 2)


def _derive_time_score(patent: Dict[str, Any], trials: Dict[str, Any]) -> float:
    patent_rows = patent.get("patent_table") or []
    expiry_years = [row.get("expiry_year") for row in patent_rows if isinstance(row.get("expiry_year"), (int, float))]
    if expiry_years:
        nearest_expiry = min(expiry_years)
        years_left = max(nearest_expiry - 2024, 0)
        time_score = 5.0 - min(years_left, 5) * 0.6
    else:
        time_score = 3.0
    trials_rows = trials.get("trials_table") or []
    if trials_rows:
        earliest_completion = min(row.get("primary_completion_year", 2025) for row in trials_rows)
        completion_delta = max(earliest_completion - 2024, 0)
        time_score = (time_score + (5.0 - min(completion_delta, 5) * 0.7)) / 2.0
    return round(max(1.0, min(5.0, time_score)), 2)


def _derive_novelty_score(web: Dict[str, Any], internal: Dict[str, Any], iqvia: Dict[str, Any]) -> float:
    web_hits = len(web.get("hits") or [])
    internal_hits = len(internal.get("hits") or [])
    molecules = {row.get("product") for row in (iqvia.get("market_table") or [])}
    novelty = 2.5 + min(web_hits, 5) * 0.2 + min(internal_hits, 5) * 0.15 + min(len(molecules), 5) * 0.1
    return round(max(1.0, min(5.0, novelty)), 2)


def _derive_strategic_fit(context: DecisionContext, iqvia: Dict[str, Any], channel_scores: Dict[str, float]) -> float:
    tokens = context.disease_tokens
    market_rows = iqvia.get("market_table") or []
    matches = sum(1 for row in market_rows if any(tok in _normalize_text(row.get("indication", "")) for tok in tokens))
    fit = 2.5 + matches * 0.4
    if channel_scores:
        winning_channel = max(channel_scores.items(), key=lambda kv: kv[1])[0]
        if winning_channel == "csv_mock":
            fit += 0.3
    return round(max(1.0, min(5.0, fit)), 2)


def _compute_utility_vector(context: DecisionContext, iqvia: Dict[str, Any], exim: Dict[str, Any], patent: Dict[str, Any], trials: Dict[str, Any], internal: Dict[str, Any], web: Dict[str, Any], channel_scores: Dict[str, float]) -> Dict[str, float]:
    vector = {
        "cost": _derive_cost_score(exim),
        "risk": _derive_risk_score(patent, trials),
        "time": _derive_time_score(patent, trials),
        "novelty": _derive_novelty_score(web, internal, iqvia),
        "strategic_fit": _derive_strategic_fit(context, iqvia, channel_scores),
    }
    return vector


def _apply_reinforcement_adjustment(context: DecisionContext, weights: Dict[str, float], channel_scores: Dict[str, float]) -> Dict[str, float]:
    key = f"{_normalize_text(context.indication)}|{_normalize_text(context.geo)}"
    memory = RL_MEMORY.setdefault(key, {factor: 0.0 for factor in weights})
    if channel_scores:
        winning_channel, winning_score = max(channel_scores.items(), key=lambda kv: kv[1])
        if winning_score >= 0.5:
            if winning_channel == "csv_mock":
                memory["strategic_fit"] += 0.02
                memory["cost"] += 0.01
            elif winning_channel == "pdf_internal":
                memory["novelty"] += 0.02
            elif winning_channel == "web_stub":
                memory["time"] += 0.02
    adjusted = {k: max(0.05, weights[k] + memory.get(k, 0.0)) for k in weights}
    total = sum(adjusted.values())
    if total > 0:
        adjusted = {k: v / total for k, v in adjusted.items()}
    RL_MEMORY[key] = memory
    return adjusted


def _weighted_utility_score(vector: Dict[str, float], weights: Dict[str, float]) -> float:
    return round(sum(vector[factor] * weights.get(factor, 0.0) for factor in vector), 2)


def _ensemble_signal(iqvia: Dict[str, Any], exim: Dict[str, Any], patent: Dict[str, Any], trials: Dict[str, Any], internal: Dict[str, Any], web: Dict[str, Any]) -> float:
    market_signal = _aggregate_values(iqvia.get("market_table") or [], "cagr") or 0.0
    trade_signal = _derive_cost_score(exim)
    patent_signal = _derive_risk_score(patent, {"trials_table": []})
    trial_signal = _derive_time_score(patent, trials)
    evidence_signal = min(len(internal.get("hits") or []) + len(web.get("hits") or []), 10) / 10 * 5.0
    ensemble = (
        ENSEMBLE_WEIGHTS["market"] * (market_signal * 5)
        + ENSEMBLE_WEIGHTS["trade"] * trade_signal
        + ENSEMBLE_WEIGHTS["patent"] * patent_signal
        + ENSEMBLE_WEIGHTS["trials"] * trial_signal
        + ENSEMBLE_WEIGHTS["evidence"] * evidence_signal
    )
    return round(max(1.0, min(5.0, ensemble / sum(ENSEMBLE_WEIGHTS.values()))), 2)


def _generate_recommendations(context: DecisionContext, iqvia: Dict[str, Any], exim: Dict[str, Any], utility_vector: Dict[str, float]) -> List[Dict[str, Any]]:
    recs: List[Dict[str, Any]] = []
    indication = context.indication or context.query
    geo = context.geo or "target markets"
    top_products = [row.get("product") for row in (iqvia.get("market_table") or [])][:2]

    headline = f"Prioritize {indication or 'target disease'} investment across {geo}."
    detail = f"Leverage top assets {', '.join(top_products) if top_products else 'key molecules'} and ensure clinical alignment."
    recs.append({"idea": headline, "tier": "Priority", "rationale": detail})

    recs.append({
        "idea": "Reinforce supply resilience",
        "tier": "Priority",
        "rationale": "Address trade gaps identified in EXIM analysis through localized manufacturing and sourcing agreements.",
    })
    if utility_vector["novelty"] > 4.0:
        recs.append({
            "idea": "Accelerate differentiated strategies",
            "tier": "Innovation",
            "rationale": "Invest in differentiated dosage or combination approaches to protect novelty advantages.",
        })
    else:
        recs.append({
            "idea": "Enhance novelty via partnerships",
            "tier": "Innovation",
            "rationale": "Evaluate co-development alliances to strengthen novelty and pipeline depth.",
        })
    recs.append({
        "idea": "Deploy evidence-led go-to-market",
        "tier": "Execution",
        "rationale": "Use insights from internal RAG and web intelligence streams to craft omnichannel launch plans.",
    })
    return recs


def _assemble_decision_charts(iqvia: Dict[str, Any], exim: Dict[str, Any]) -> Dict[str, Any]:
    market_rows = iqvia.get("market_table") or []
    trade_rows = exim.get("import_export_table") or []
    market_chart = [
        {"label": row.get("product") or row.get("molecule") or f"Asset {idx+1}", "value": round(float(row.get("market_size_usd_m", 0.0)) / 1000, 2), "cagr": round(float(row.get("cagr", 0.0)) * 100, 2)}
        for idx, row in enumerate(market_rows[:5])
    ]
    trade_chart_imports = [
        {"label": row.get("product") or row.get("geo") or f"Market {idx+1}", "value": float(row.get("import_tons", 0.0))}
        for idx, row in enumerate(trade_rows[:5])
    ]
    trade_chart_exports = [
        {"label": row.get("product") or row.get("geo") or f"Market {idx+1}", "value": float(row.get("export_tons", 0.0))}
        for idx, row in enumerate(trade_rows[:5])
    ]
    trade_summary = ""
    if trade_rows:
        latest = trade_rows[0]
        trade_summary = (
            f"Imports of {latest.get('product', 'target asset')} exceed exports by "
            f"{float(latest.get('import_tons', 0.0)) - float(latest.get('export_tons', 0.0)):.1f} tons "
            f"in {latest.get('geo', 'key geography')} ({latest.get('year', 'latest year')})."
        )
    return {
        "market": market_chart,
        "trade": {"imports": trade_chart_imports, "exports": trade_chart_exports, "unit": "tons"},
        "market_summary": iqvia.get("summary", ""),
        "trade_summary": trade_summary or exim.get("summary", ""),
    }


def _build_ranked_opportunities(context: DecisionContext, utility_vector: Dict[str, float], ensemble_signal_value: float, channel_scores: Dict[str, float]) -> List[Dict[str, Any]]:
    base_names = [
        f"{context.indication or 'Opportunity'} Fast-Track Launch",
        f"{context.indication or 'Opportunity'} Balanced Expansion",
        f"{context.indication or 'Opportunity'} Long-Term Differentiation",
    ]
    base_adjustments = [
        {"cost": +0.2, "strategic_fit": +0.3},
        {"risk": +0.1, "time": +0.1},
        {"novelty": +0.2, "strategic_fit": -0.1},
    ]
    ranked: List[Dict[str, Any]] = []
    for idx, name in enumerate(base_names):
        breakdown = utility_vector.copy()
        for factor, delta in base_adjustments[idx].items():
            breakdown[factor] = max(1.0, min(5.0, breakdown[factor] + delta))
        score = _weighted_utility_score(breakdown, BASE_UTILITY_WEIGHTS)
        score = round((score + ensemble_signal_value) / 2.0, 2)
        rationale = (
            f"{name} leverages cost score {breakdown['cost']}/5, risk {breakdown['risk']}/5, "
            f"time {breakdown['time']}/5, novelty {breakdown['novelty']}/5, strategic fit {breakdown['strategic_fit']}/5."
        )
        ranked.append({
            "idea": name,
            "score": score,
            "rationale": rationale,
            "feature_breakdown": breakdown,
            "source_attribution": sorted(k for k, v in channel_scores.items() if v > 0.1),
        })
    ranked.sort(key=lambda row: row["score"], reverse=True)
    return ranked


def _build_scoring_table(ranked: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    table: List[Dict[str, Any]] = []
    for entry in ranked:
        fb = entry.get("feature_breakdown", {})
        table.append({
            "candidate": entry["idea"],
            "score": entry["score"],
            "market_size": fb.get("strategic_fit", 3.0),
            "growth": fb.get("novelty", 3.0),
            "competition": fb.get("cost", 3.0),
            "fto": fb.get("risk", 3.0),
            "trials": fb.get("time", 3.0),
            "strategic_fit": fb.get("strategic_fit", 3.0),
            "innovation": fb.get("novelty", 3.0),
        })
    return table


def _build_fastpath_response(defn: Dict[str, Any]) -> Tuple[DecisionOut, Dict[str, Any]]:
    decision_payload = defn["decision"]
    recommendations_raw = decision_payload.get("recommendations", [])
    normalized_recs: List[Dict[str, Any]] = []
    for rec in recommendations_raw:
        if isinstance(rec, str):
            normalized_recs.append({"idea": rec, "tier": "Recommendation", "rationale": rec})
        elif isinstance(rec, dict):
            idea = rec.get("idea") or rec.get("text") or "Strategic recommendation"
            rationale = rec.get("rationale") or rec.get("text") or idea
            tier = rec.get("tier") or "Recommendation"
            normalized_recs.append({"idea": idea, "tier": tier, "rationale": rationale})
    if not normalized_recs:
        normalized_recs.append({"idea": "Execute strategic plan", "tier": "Recommendation", "rationale": "Focus on outlined opportunities."})
    decision_out = DecisionOut(
        ranked=decision_payload["ranked"],
        recommendations=normalized_recs,
        scoring=decision_payload.get("scoring", _build_scoring_table(decision_payload["ranked"])),
        narratives=[
            f"Path A - {decision_payload['ranked'][0]['idea']}: execute fast-track plan.",
            f"Path B - {decision_payload['ranked'][1]['idea']}: pursue balanced rollout.",
            f"Path C - {decision_payload['ranked'][2]['idea']}: invest in differentiation.",
        ],
        scoring_model=decision_payload.get("decision_model", "preset_query"),
        rationale=decision_payload.get("rationale", ""),
        evidence_quality=decision_payload.get("evidence_quality", "High"),
        source_scores=decision_payload.get("source_scores", {}),
        charts=decision_payload.get("charts", {}),
    )
    agents = defn["agents"]
    return decision_out, agents


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def decide(
    query: str,
    params: Dict[str, Any],
    memory: Dict[str, Any],
    channel_scores: Dict[str, float],
    iqvia: Dict[str, Any],
    exim: Dict[str, Any],
    patent: Dict[str, Any],
    trials: Dict[str, Any],
    internal: Dict[str, Any],
    web: Dict[str, Any],
) -> Tuple[DecisionOut, str, Dict[str, Any]]:
    context = _infer_context(query, params)
    fastpath_key = _match_fastpath(context)
    if fastpath_key:
        decision_out, agents = _build_fastpath_response(FASTPATH_QUERIES[fastpath_key])
        return decision_out, FASTPATH_QUERIES[fastpath_key]["status"], agents

    utility_vector = _compute_utility_vector(context, iqvia, exim, patent, trials, internal, web, channel_scores)
    adjusted_weights = _apply_reinforcement_adjustment(context, BASE_UTILITY_WEIGHTS.copy(), channel_scores)
    ensemble_signal_value = _ensemble_signal(iqvia, exim, patent, trials, internal, web)

    ranked = _build_ranked_opportunities(context, utility_vector, ensemble_signal_value, channel_scores)
    scoring_table = _build_scoring_table(ranked)
    recommendations = _generate_recommendations(context, iqvia, exim, utility_vector)
    charts = _assemble_decision_charts(iqvia, exim)

    narratives = [
        f"Path A - {ranked[0]['idea']}: leverage highest composite score ({ranked[0]['score']}).",
        f"Path B - {ranked[1]['idea']}: balance execution risk with channel signals.",
        f"Path C - {ranked[2]['idea']}: invest in differentiation and long-term value.",
    ]

    rationale = (
        f"Opportunities derived from query '{context.query}' emphasise {context.indication or 'target disease'} in "
        f"{context.geo or 'target geographies'} with ensemble score {ensemble_signal_value}."
    )

    decision_out = DecisionOut(
        ranked=ranked,
        recommendations=recommendations,
        scoring=scoring_table,
        narratives=narratives,
        scoring_model="ensemble+rl_utility",
        rationale=rationale,
        evidence_quality="High" if ensemble_signal_value >= 3.5 else "Medium",
        source_scores=channel_scores,
        charts=charts,
    )

    return decision_out, "ok", {}
