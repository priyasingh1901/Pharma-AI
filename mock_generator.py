from __future__ import annotations

import random
import re
import statistics
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd

CURRENT_YEAR = datetime.utcnow().year
MAX_ROWS = 20
MIN_ROWS = 5

_CANDIDATE_DATA_ROOTS = [
    Path(__file__).resolve().parents[2] / "data",
    Path(__file__).resolve().parents[3] / "data",
]
for _candidate in _CANDIDATE_DATA_ROOTS:
    if _candidate.exists():
        DATA_ROOT = _candidate
        break
else:
    DATA_ROOT = Path(__file__).resolve().parents[1] / "data"

GEO_ALIASES: Dict[str, List[str]] = {
    "global": ["global", "world", "worldwide", "all"],
    "india": ["in", "india", "bharat"],
    "united states": ["us", "usa", "united states", "united states of america", "america"],
    "europe": ["eu", "europe", "european union", "eu27"],
    "china": ["cn", "china"],
    "japan": ["jp", "japan"],
    "brazil": ["br", "brazil"],
    "canada": ["ca", "canada"],
    "germany": ["de", "germany"],
    "france": ["fr", "france"],
    "united kingdom": ["uk", "united kingdom", "britain", "gb"],
}

INDICATION_CLUSTERS: Dict[str, List[str]] = {
    "respiratory": ["respiratory", "pulmonary", "rti", "asthma", "copd"],
    "oncology": ["oncology", "cancer", "tumor", "carcinoma"],
    "cardio": ["cardio", "cardiovascular", "heart", "hypertension", "stroke"],
    "dermatology": ["derma", "dermatology", "psoriasis", "eczema", "atopic"],
    "diabetes": ["diabetes", "metabolic", "glucose"],
    "neurology": ["neuro", "neurology", "cns", "parkinson", "epilepsy"],
    "infectious": ["infectious", "antibiotic", "anti-infective"],
    "immunology": ["immunology", "autoimmune", "inflammation"],
    "rare": ["rare", "orphan"],
}

MARKET_ALIASES = {
    "year": ["year", "calendar_year", "fiscal_year"],
    "geo": ["geo", "geography", "region", "country", "market"],
    "indication": ["indication", "disease", "condition", "therapy_area", "therapy", "segment"],
    "product": ["product", "molecule", "asset", "brand", "product_name", "treatment"],
    "market_size_usd_m": [
        "market_size_usd_m",
        "market_usd_m",
        "market_size",
        "market_value_usd_m",
        "market_value",
        "revenue_usd_m",
    ],
    "yoy_growth_pct": ["yoy_growth_pct", "cagr_pct", "growth_pct", "growth_percent", "growth_rate"],
}

TRADE_ALIASES = {
    "year": ["year", "calendar_year", "fiscal_year"],
    "geo": ["geo", "geography", "region", "country", "market"],
    "indication": ["indication", "disease", "condition", "therapy_area", "therapy"],
    "import_tons": ["import_tons", "imports_tons", "import_volume_tons", "import_quantity_tons"],
    "export_tons": ["export_tons", "exports_tons", "export_volume_tons", "export_quantity_tons"],
    "import_value_usd_m": [
        "import_value_usd_m",
        "imports_value_usd_m",
        "import_value",
        "import_value_usd",
        "imports_value",
    ],
    "export_value_usd_m": [
        "export_value_usd_m",
        "exports_value_usd_m",
        "export_value",
        "export_value_usd",
        "exports_value",
    ],
}

PATENT_ALIASES = {
    "patent_id": ["patent_id", "application_id", "publication_id", "doc_id"],
    "assignee": ["assignee", "applicant", "owner", "company"],
    "title": ["title", "patent_title", "invention_title"],
    "filing_year": ["filing_year", "filed_year", "filing_date", "application_date"],
    "expiry_year": ["expiry_year", "expires_year", "expiry_date", "expiration_date"],
    "risk_flag": ["risk_flag", "ip_risk", "fto_risk", "risk_level"],
    "geo": ["geo", "geography", "region", "country"],
    "indication": ["indication", "disease", "condition", "therapy_area"],
}

TRIAL_ALIASES = {
    "nct_id": ["nct_id", "trial_id", "study_id"],
    "phase": ["phase"],
    "status": ["status", "overall_status"],
    "condition": ["condition", "indication", "disease"],
    "geo": ["geo", "geography", "country", "region"],
    "sponsor": ["sponsor", "sponsor_name", "organization"],
    "enrollment": ["enrollment", "enrolled", "participants", "enrollment_count"],
    "start_year": ["start_year", "start_date_year", "study_start_year", "start_date"],
    "primary_completion_year": [
        "primary_completion_year",
        "completion_year",
        "primary_completion_date",
        "study_completion_year",
    ],
}

DATASET_CONFIG = {
    "market": {
        "filename": "iqvia_market.csv",
        "aliases": MARKET_ALIASES,
        "numeric": ["year", "market_size_usd_m", "yoy_growth_pct"],
        "string": ["geo", "indication", "product"],
        "required": ["year", "geo", "indication", "product", "market_size_usd_m", "yoy_growth_pct"],
        "sort": ["year", "market_size_usd_m"],
        "indication_field": "indication",
        "geo_field": "geo",
    },
    "trade": {
        "filename": "exim_trade.csv",
        "aliases": TRADE_ALIASES,
        "numeric": ["year", "import_tons", "export_tons", "import_value_usd_m", "export_value_usd_m"],
        "string": ["geo", "indication"],
        "required": ["year", "geo", "indication", "import_tons", "export_tons"],
        "sort": ["year"],
        "indication_field": "indication",
        "geo_field": "geo",
    },
    "patent": {
        "filename": "patents.csv",
        "aliases": PATENT_ALIASES,
        "numeric": ["filing_year", "expiry_year"],
        "string": ["geo", "indication", "patent_id", "assignee", "title", "risk_flag"],
        "required": ["patent_id", "assignee", "title", "filing_year", "expiry_year", "risk_flag"],
        "sort": ["expiry_year"],
        "indication_field": "indication",
        "geo_field": "geo",
    },
    "trials": {
        "filename": "trials.csv",
        "aliases": TRIAL_ALIASES,
        "numeric": ["enrollment", "start_year", "primary_completion_year"],
        "string": ["geo", "condition", "phase", "status", "sponsor", "nct_id"],
        "required": [
            "nct_id",
            "phase",
            "status",
            "condition",
            "geo",
            "sponsor",
            "enrollment",
            "start_year",
            "primary_completion_year",
        ],
        "sort": ["primary_completion_year", "start_year"],
        "indication_field": "condition",
        "geo_field": "geo",
    },
}

_DATAFRAME_CACHE: Dict[str, Optional[pd.DataFrame]] = {}


@dataclass(frozen=True)
class MockContext:
    disease: str
    geo: str
    population: str

    @property
    def disease_label(self) -> str:
        return self.disease or "General Condition"

    @property
    def geo_label(self) -> str:
        return self.geo or "Global"

    @property
    def population_label(self) -> str:
        return self.population or "General"

    @property
    def seed(self) -> int:
        token = f"{self.disease_label.lower()}|{self.geo_label.lower()}"
        return abs(hash(token)) % (2**32)


def context_from_params(params: Dict[str, Any]) -> MockContext:
    params = params or {}
    return MockContext(
        disease=(params.get("indication") or "").strip(),
        geo=(params.get("geo") or "").strip(),
        population=(params.get("population") or "").strip(),
    )


def _load_dataframe(name: str) -> Optional[pd.DataFrame]:
    if name in _DATAFRAME_CACHE:
        return _DATAFRAME_CACHE[name]
    config = DATASET_CONFIG[name]
    path = DATA_ROOT / config["filename"]
    if not path.exists():
        _DATAFRAME_CACHE[name] = None
        return None
    df = pd.read_csv(path)
    df.columns = [col.strip() for col in df.columns]
    df = _normalize_columns(df, config["aliases"])
    for col in config["string"]:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str)
    for col in config["numeric"]:
        if col in df.columns:
            df[col] = _coerce_numeric_series(df[col])
            if "year" in col:
                df[col] = df[col].round().astype("Int64")
    _DATAFRAME_CACHE[name] = df
    return df


def _normalize_columns(df: pd.DataFrame, aliases: Dict[str, Iterable[str]]) -> pd.DataFrame:
    rename: Dict[str, str] = {}
    lower_map = {col.lower(): col for col in df.columns}
    for canonical, options in aliases.items():
        for opt in options:
            if opt.lower() in lower_map:
                rename[lower_map[opt.lower()]] = canonical
                break
    df = df.rename(columns=rename)
    for canonical in aliases:
        if canonical not in df.columns:
            df[canonical] = None
    return df


def _coerce_numeric_series(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.isna().any():
        dt = pd.to_datetime(series, errors="coerce")
        if not isinstance(dt, pd.Series):
            dt = pd.Series(pd.NaT, index=series.index)
        numeric = numeric.fillna(dt.dt.year)
    return numeric


def _geo_candidates(geo: str) -> List[str]:
    if not geo:
        return []
    geo_norm = geo.strip().lower()
    for canonical, variants in GEO_ALIASES.items():
        if geo_norm in variants:
            return variants + [canonical]
    return [geo_norm]


def _keyword_list(indication: str) -> List[str]:
    tokens = [tok for tok in re.split(r"[^a-zA-Z0-9]+", indication.lower()) if len(tok) > 3]
    for cluster, keywords in INDICATION_CLUSTERS.items():
        if any(tok in keywords for tok in tokens):
            tokens.extend(keywords)
    return list(dict.fromkeys(tokens))


def _apply_cascade(df: pd.DataFrame, ctx: MockContext, config: Dict[str, Any]) -> pd.DataFrame:
    data = df.copy()
    limit = config.get("limit", MAX_ROWS)
    min_rows = config.get("min_rows", MIN_ROWS)
    indication_field = config.get("indication_field", "indication")
    geo_field = config.get("geo_field", "geo")

    def _mask_indication(match_value: str) -> pd.Series:
        if not match_value or indication_field not in data.columns:
            return pd.Series([True] * len(data), index=data.index)
        series = data[indication_field].astype(str).str.lower()
        target = match_value.lower()
        mask = series == target
        if not mask.any():
            simplified = target.rstrip("s")
            mask = series.str.contains(re.escape(target), na=False)
            if simplified and not mask.any():
                mask = series.str.contains(re.escape(simplified), na=False)
        return mask

    def _mask_geo(match_value: str) -> pd.Series:
        if not match_value or geo_field not in data.columns:
            return pd.Series([True] * len(data), index=data.index)
        candidates = _geo_candidates(match_value)
        return data[geo_field].astype(str).str.lower().isin(candidates)

    subsets: List[pd.DataFrame] = []
    subset = data[_mask_indication(ctx.disease_label) & _mask_geo(ctx.geo_label)]
    subsets.append(subset)

    if subset.empty and ctx.disease_label:
        subset = data[_mask_indication(ctx.disease_label)]
        subsets.append(subset)

    if subset.empty and ctx.disease_label:
        keywords = _keyword_list(ctx.disease_label)
        if keywords:
            mask = pd.Series(False, index=data.index)
            indication_series = data["indication"].astype(str).str.lower()
            for kw in keywords:
                mask = mask | indication_series.str.contains(kw, na=False)
            subset = data[mask]
            subsets.append(subset)

    if subset.empty and ctx.geo_label:
        subset = data[_mask_geo(ctx.geo_label)]
        subsets.append(subset)

    if subset.empty:
        subset = data

    subset = subset.dropna(subset=[config["sort"][0]])
    subset = subset.sort_values(config["sort"], ascending=[False] * len(config["sort"]))
    subset = subset.head(limit)

    if len(subset) < min_rows:
        topup = data.sort_values(config["sort"], ascending=[False] * len(config["sort"])).head(limit)
        subset = pd.concat([subset, topup]).drop_duplicates().head(limit)
    return subset


def _calc_freshness(latest_year: Optional[float]) -> float:
    if latest_year is None or pd.isna(latest_year):
        return 0.0
    try:
        diff = max(0, CURRENT_YEAR - int(latest_year))
    except Exception:
        diff = 10
    return max(0.0, min(1.0, 1.0 - (diff / 10.0)))


def _calc_consistency(df: pd.DataFrame, required: Iterable[str]) -> float:
    scores: List[float] = []
    for col in required:
        if col in df.columns:
            scores.append(float(df[col].notna().mean()))
    return float(sum(scores) / len(scores)) if scores else 0.0


def _prepare_market(ctx: MockContext, df: pd.DataFrame) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    subset = _apply_cascade(df, ctx, {"sort": ["year", "market_size_usd_m"], "limit": MAX_ROWS})
    if subset.empty:
        return _fallback_market(ctx)

    subset = subset.copy()
    subset["year"] = subset["year"].fillna(CURRENT_YEAR).astype(int)
    subset["product"] = subset["product"].replace("", pd.NA).fillna("Unnamed Product")
    subset["market_size_usd_m"] = subset["market_size_usd_m"].fillna(0.0).astype(float)
    subset["yoy_growth_pct"] = subset["yoy_growth_pct"].fillna(subset["yoy_growth_pct"].mean()).astype(float)
    subset["share_pct"] = subset.get("share_pct", 0.0)
    if "share_pct" not in subset or subset["share_pct"].isna().all():
        total_size = subset["market_size_usd_m"].sum()
        if total_size > 0:
            subset["share_pct"] = subset["market_size_usd_m"] / total_size * 100.0
        else:
            subset["share_pct"] = 0.0
    subset["molecule"] = subset["product"]
    subset["market_size"] = subset["market_size_usd_m"]
    subset["cagr"] = subset["yoy_growth_pct"]

    latest_per_product = (
        subset.sort_values(["product", "year"], ascending=[True, False]).drop_duplicates("product", keep="first")
    )
    limited = latest_per_product.sort_values(["market_size_usd_m", "year"], ascending=[False, False]).head(MAX_ROWS)
    limited["cagr"] = limited["yoy_growth_pct"] / 100.0
    total_size = limited["market_size_usd_m"].sum()
    limited["share_pct"] = limited["market_size_usd_m"] / total_size * 100.0 if total_size else 0.0

    records = limited.to_dict(orient="records")
    for record in records:
        record["cagr"] = float(record.get("cagr", 0.0))
    growth_line = (
        subset.groupby("year")["yoy_growth_pct"]
        .mean()
        .reset_index()
        .sort_values("year")
        .to_dict(orient="records")
    )
    size_chart = limited.sort_values("market_size_usd_m", ascending=False)[["product", "market_size_usd_m"]]
    size_chart = size_chart.rename(columns={"product": "label", "market_size_usd_m": "value"}).to_dict(orient="records")
    avg_growth = float(round(limited["yoy_growth_pct"].mean(), 2))
    summary = (
        f"{ctx.geo_label} {ctx.disease_label or 'condition'} market averages ${total_size:.0f}M "
        f"across {len(subset)} entries with {avg_growth:.1f}% YoY growth."
    )
    metrics = {
        "rows": len(subset),
        "latest_year": int(subset["year"].max()) if not subset["year"].isna().all() else None,
        "coverage": min(1.0, len(subset) / MAX_ROWS),
        "freshness": _calc_freshness(subset["year"].max()),
        "consistency": _calc_consistency(subset, DATASET_CONFIG["market"]["required"]),
    }
    payload = {
        "market_table": records,
        "competition_notes": [
            summary,
            f"Top product: {records[0]['product']} with share {records[0]['share_pct']:.1f}%"
            if records
            else "",
        ],
        "charts": [
            {"id": "market_growth_line", "type": "line", "data": growth_line},
            {"id": "market_share_bar", "type": "bar", "data": size_chart},
        ],
        "summary": summary,
        "source": "csv_mock",
    }
    return payload, metrics


def _prepare_trade(ctx: MockContext, df: pd.DataFrame) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    subset = _apply_cascade(df, ctx, {"sort": ["year"], "limit": MAX_ROWS})
    if subset.empty:
        return _fallback_trade(ctx)

    subset = subset.copy()
    subset["year"] = subset["year"].fillna(CURRENT_YEAR).astype(int)
    subset["import_tons"] = subset["import_tons"].fillna(0.0).astype(float)
    subset["export_tons"] = subset["export_tons"].fillna(0.0).astype(float)
    if "import_value_usd_m" in subset.columns:
        subset["import_value_usd_m"] = subset["import_value_usd_m"].fillna(0.0).astype(float)
    else:
        subset["import_value_usd_m"] = subset["import_tons"] * 1.2
    if subset["import_value_usd_m"].sum() == 0.0:
        subset["import_value_usd_m"] = subset["import_tons"] * 1.2
    if "export_value_usd_m" in subset.columns:
        subset["export_value_usd_m"] = subset["export_value_usd_m"].fillna(0.0).astype(float)
    else:
        subset["export_value_usd_m"] = subset["export_tons"] * 1.1
    if subset["export_value_usd_m"].sum() == 0.0:
        subset["export_value_usd_m"] = subset["export_tons"] * 1.1

    records = subset.sort_values("year", ascending=False).head(MAX_ROWS).to_dict(orient="records")
    chart = subset.sort_values("year").to_dict(orient="records")
    trade_balance = float(round(subset.iloc[-1]["import_tons"] - subset.iloc[-1]["export_tons"], 2))
    avg_import = float(round(subset["import_tons"].mean(), 2))
    avg_export = float(round(subset["export_tons"].mean(), 2))
    summary = (
        f"{ctx.geo_label} {ctx.disease_label or 'condition'} trade averages {avg_import:.1f}k tons imports vs "
        f"{avg_export:.1f}k tons exports (latest gap {trade_balance:.1f}k tons)."
    )
    total_import = subset["import_tons"].sum() or 1.0
    total_export = subset["export_tons"].sum() or 1.0
    imports_list = []
    exports_list = []
    for row in records:
        label = row.get("product") or row.get("geo", ctx.geo_label)
        imports_list.append(
            {
                "country": label,
                "value": float(round(row.get("import_value_usd_m", 0.0), 2)),
                "percentage": float(round(row.get("import_tons", 0.0) / total_import, 4)),
            }
        )
        exports_list.append(
            {
                "country": label,
                "value": float(round(row.get("export_value_usd_m", 0.0), 2)),
                "percentage": float(round(row.get("export_tons", 0.0) / total_export, 4)),
            }
        )
    metrics = {
        "rows": len(subset),
        "latest_year": int(subset["year"].max()) if not subset["year"].isna().all() else None,
        "coverage": min(1.0, len(subset) / MAX_ROWS),
        "freshness": _calc_freshness(subset["year"].max()),
        "consistency": _calc_consistency(subset, DATASET_CONFIG["trade"]["required"]),
    }
    payload = {
        "import_export_table": records,
        "trend_bullets": [summary],
        "charts": [{"id": "trade_flow", "type": "line", "data": chart}],
        "summary": summary,
        "source": "csv_mock",
        "imports": imports_list,
        "exports": exports_list,
        "trade_balance": trade_balance,
    }
    return payload, metrics


def _prepare_patents(ctx: MockContext, df: pd.DataFrame) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    subset = _apply_cascade(df, ctx, {"sort": ["expiry_year", "filing_year"], "limit": MAX_ROWS})
    if subset.empty:
        return _fallback_patents(ctx)

    subset = subset.copy()
    subset["filing_year"] = subset["filing_year"].fillna(CURRENT_YEAR - 5).astype(int)
    subset["expiry_year"] = subset["expiry_year"].fillna(subset["filing_year"] + 10).astype(int)
    subset["risk_flag"] = (
        subset["risk_flag"].replace("", pd.NA).fillna("medium").astype(str).str.lower()
    )
    subset["assignee"] = subset["assignee"].replace("", pd.NA).fillna("Unknown Assignee")
    subset["title"] = subset["title"].replace("", pd.NA).fillna("Untitled Patent")
    for idx in subset.index:
        risk = subset.at[idx, "risk_flag"]
        if risk not in {"low", "medium", "high"}:
            years_left = subset.at[idx, "expiry_year"] - CURRENT_YEAR
            if years_left <= 3:
                subset.at[idx, "risk_flag"] = "high"
            elif years_left <= 6:
                subset.at[idx, "risk_flag"] = "medium"
            else:
                subset.at[idx, "risk_flag"] = "low"
    subset["filing_date"] = subset["filing_year"].apply(lambda y: f"{int(y)}-06-30")
    subset["expiry_date"] = subset["expiry_year"].apply(lambda y: f"{int(y)}-06-30")
    records = subset.sort_values("expiry_year", ascending=False).head(MAX_ROWS).to_dict(orient="records")
    heatmap = subset.pivot_table(
        index="geo",
        columns="risk_flag",
        values="patent_id",
        aggfunc="count",
        fill_value=0,
    ).to_dict()
    risk_counts = subset["risk_flag"].value_counts().to_dict()
    summary = "FTO mix: " + ", ".join(f"{flag}:{count}" for flag, count in risk_counts.items())
    fto_risk = max(risk_counts.items(), key=lambda x: x[1])[0] if risk_counts else "medium"
    metrics = {
        "rows": len(subset),
        "latest_year": int(subset["expiry_year"].max()) if not subset["expiry_year"].isna().all() else None,
        "coverage": min(1.0, len(subset) / MAX_ROWS),
        "freshness": _calc_freshness(subset["expiry_year"].max()),
        "consistency": _calc_consistency(subset, DATASET_CONFIG["patent"]["required"]),
    }
    payload = {
        "patent_table": records,
        "patents": records,
        "fto_risk_summary": summary,
        "fto_risk": fto_risk,
        "heatmap": {"matrix": heatmap},
        "charts": [{"id": "patent_heatmap", "type": "heatmap", "data": heatmap}],
        "summary": summary,
        "source": "csv_mock",
    }
    return payload, metrics


def _prepare_trials(ctx: MockContext, df: pd.DataFrame) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    subset = _apply_cascade(df, ctx, {"sort": ["primary_completion_year", "start_year"], "limit": MAX_ROWS})
    if subset.empty:
        return _fallback_trials(ctx)

    subset = subset.copy()
    subset["start_year"] = subset["start_year"].fillna(CURRENT_YEAR - 2).astype(int)
    subset["primary_completion_year"] = subset["primary_completion_year"].fillna(subset["start_year"] + 2).astype(int)
    subset["enrollment"] = subset["enrollment"].fillna(150).astype(int)
    subset["phase"] = subset["phase"].replace("", "Unknown Phase")
    subset["status"] = subset["status"].replace("", "Unknown")

    records = subset.sort_values("primary_completion_year", ascending=False).head(MAX_ROWS).to_dict(orient="records")
    timeline = subset.sort_values("start_year")[["nct_id", "start_year", "primary_completion_year"]].to_dict(
        orient="records"
    )
    by_phase = subset["phase"].value_counts().to_dict()
    late_stage = sum(count for phase, count in by_phase.items() if "iii" in phase.lower() or "iv" in phase.lower())
    summary = (
        f"{len(subset)} trials identified; {late_stage} late-stage (Phase III/IV). "
        f"Median enrollment {int(subset['enrollment'].median())}."
    )
    metrics = {
        "rows": len(subset),
        "latest_year": int(subset["primary_completion_year"].max())
        if not subset["primary_completion_year"].isna().all()
        else None,
        "coverage": min(1.0, len(subset) / MAX_ROWS),
        "freshness": _calc_freshness(subset["primary_completion_year"].max()),
        "consistency": _calc_consistency(subset, DATASET_CONFIG["trials"]["required"]),
    }
    payload = {
        "trials_table": records,
        "trials": records,
        "by_phase": by_phase,
        "phase_summary": summary,
        "charts": [{"id": "trial_timeline", "type": "timeline", "data": timeline}],
        "summary": summary,
        "source": "csv_mock",
    }
    return payload, metrics


def load_market(ctx: MockContext) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    df = _load_dataframe("market")
    if df is not None:
        return _prepare_market(ctx, df)
    return _fallback_market(ctx)


def load_trade(ctx: MockContext) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    df = _load_dataframe("trade")
    if df is not None:
        return _prepare_trade(ctx, df)
    return _fallback_trade(ctx)


def load_patents(ctx: MockContext) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    df = _load_dataframe("patent")
    if df is not None:
        return _prepare_patents(ctx, df)
    return _fallback_patents(ctx)


def load_trials(ctx: MockContext) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    df = _load_dataframe("trials")
    if df is not None:
        return _prepare_trials(ctx, df)
    return _fallback_trials(ctx)


def load_internal(ctx: MockContext, query: str = "") -> Tuple[Dict[str, Any], Dict[str, Any]]:
    rng = random.Random(ctx.seed ^ 0xABC)
    hits = []
    for i in range(5):
        hits.append(
            {
                "title": f"{ctx.disease_label.title()} Insight {i+1}",
                "snippet": f"{ctx.disease_label.title()} case study highlighting {_theme(rng)} in {ctx.geo_label}.",
                "doc_id": f"{ctx.seed}-doc-{i+1}",
                "page": rng.randint(2, 18),
                "source": "internal_pdf",
                "filename": f"{ctx.disease_label.lower().replace(' ', '_')}_insight_{i+1}.pdf",
            }
        )
    summary = f"{len(hits)} internal documents retrieved for {ctx.disease_label or 'the condition'}."
    chart = [{"doc_id": h["doc_id"], "relevance_score": round(rng.uniform(0.6, 0.95), 2)} for h in hits]
    metrics = {
        "rows": len(hits),
        "coverage": min(1.0, len(hits) / 8),
        "freshness": 0.5,
        "consistency": 0.9,
    }
    payload = {
        "hits": hits,
        "key_takeaways": [hit["snippet"] for hit in hits[:3]],
        "pdf_citations": hits,
        "documents": hits,
        "charts": [{"id": "internal_relevance", "type": "bar", "data": chart}],
        "summary": summary,
        "avg_relevance": round(sum(item["relevance_score"] for item in chart) / len(chart), 2),
        "query": query,
        "source": "internal_pdf",
    }
    return payload, metrics


def load_web(ctx: MockContext, query: str = "") -> Tuple[Dict[str, Any], Dict[str, Any]]:
    rng = random.Random(ctx.seed ^ 0x123)
    hits = []
    slug = ctx.disease_label.replace(" ", "-").lower()
    for i in range(5):
        cred = round(rng.uniform(0.55, 0.92), 2)
        hits.append(
            {
                "source": f"{ctx.geo_label} Medical News",
                "url": f"https://intel.example.com/{slug}/{i+1}",
                "title": f"{ctx.disease_label.title()} update {i+1}",
                "snippet": f"{ctx.geo_label} briefing on {_theme(rng)} for {ctx.disease_label or 'the condition'}.",
                "credibility_score": cred,
            }
        )
    summary = f"{len(hits)} curated web sources for {ctx.disease_label or 'the condition'}."
    hyperlinked = "\n".join(f"- {item['title']} ({item['url']})" for item in hits)
    chart = [{"label": item["title"], "value": item["credibility_score"]} for item in hits]
    metrics = {
        "rows": len(hits),
        "coverage": min(1.0, len(hits) / 8),
        "freshness": 0.6,
        "consistency": 0.95,
    }
    payload = {
        "hits": hits,
        "sources": hits,
        "hyperlinked_summary": hyperlinked,
        "charts": [{"id": "web_sentiment", "type": "line", "data": chart}],
        "summary": summary,
        "avg_credibility": round(sum(item["value"] for item in chart) / len(chart), 2),
        "query": query,
        "source": "web_stub",
    }
    return payload, metrics


def compute_source_scores(csv_metrics: Dict[str, Any], internal_metrics: Dict[str, Any], web_metrics: Dict[str, Any]) -> Dict[str, float]:
    scores: Dict[str, float] = {}

    def _blend(metrics_list: List[Dict[str, Any]]) -> Dict[str, float]:
        values = {"coverage": 0.0, "freshness": 0.0, "consistency": 0.0}
        count = 0
        for metrics in metrics_list:
            if not metrics:
                continue
            count += 1
            for key in values:
                values[key] += float(metrics.get(key, 0.0))
        if count == 0:
            return values
        for key in values:
            values[key] /= count
        return values

    csv_values = _blend([csv_metrics.get("market"), csv_metrics.get("trade"), csv_metrics.get("patent"), csv_metrics.get("trials")])
    scores["csv_mock"] = round(
        0.5 * csv_values["coverage"] + 0.3 * csv_values["freshness"] + 0.2 * csv_values["consistency"], 4
    )

    pdf_values = internal_metrics or {"coverage": 0.0, "freshness": 0.0, "consistency": 0.0}
    scores["pdf_internal"] = round(
        0.5 * pdf_values.get("coverage", 0.0)
        + 0.3 * pdf_values.get("freshness", 0.0)
        + 0.2 * pdf_values.get("consistency", 0.0),
        4,
    )

    web_values = web_metrics or {"coverage": 0.0, "freshness": 0.0, "consistency": 0.0}
    scores["web_stub"] = round(
        0.5 * web_values.get("coverage", 0.0)
        + 0.3 * web_values.get("freshness", 0.0)
        + 0.2 * web_values.get("consistency", 0.0),
        4,
    )

    scores["api_mock"] = 0.15  # placeholder for potential live API integration
    return scores


def build_decision(
    ctx: MockContext,
    market: Dict[str, Any],
    trade: Dict[str, Any],
    patent: Dict[str, Any],
    trials: Dict[str, Any],
    internal: Dict[str, Any],
    web: Dict[str, Any],
    channel_scores: Dict[str, float],
) -> Dict[str, Any]:
    market_rows = market.get("market_table", [])
    trade_rows = trade.get("import_export_table", [])
    patent_rows = patent.get("patent_table", [])
    trial_rows = trials.get("trials_table", [])
    internal_hits = internal.get("hits", [])
    web_hits = web.get("hits", [])

    avg_cagr = statistics.mean([row.get("yoy_growth_pct", 0.0) for row in market_rows]) if market_rows else 6.0
    avg_market_size = statistics.mean([row.get("market_size_usd_m", 0.0) for row in market_rows]) if market_rows else 120.0
    trade_gap = 0.0
    margin_ratio = 0.0
    if trade_rows:
        latest = trade_rows[0]
        trade_gap = float(latest.get("import_tons", 0.0) - latest.get("export_tons", 0.0))
        imports = float(latest.get("import_tons", 0.0)) or 1.0
        margin_ratio = trade_gap / imports

    risk_counts = {}
    for row in patent_rows:
        flag = (row.get("risk_flag") or "medium").lower()
        risk_counts[flag] = risk_counts.get(flag, 0) + 1
    low_risk = risk_counts.get("low", 0)
    medium_risk = risk_counts.get("medium", 0)
    high_risk = risk_counts.get("high", 0)
    total_patents = max(1, low_risk + medium_risk + high_risk)

    late_trials = sum(1 for row in trial_rows if str(row.get("phase", "")).lower().strip() in {"phase iii", "phase 3", "phase iv", "phase 4"})
    trials_ratio = late_trials / max(1, len(trial_rows))

    internal_coverage = min(1.0, len(internal_hits) / 8)
    web_coverage = min(1.0, len(web_hits) / 8)

    def _scale(value: float, lo: float, hi: float) -> float:
        if hi - lo == 0:
            return 2.5
        value = max(lo, min(hi, value))
        return round(5.0 * (value - lo) / (hi - lo), 2)

    base_features = {
        "tam_growth": _scale(avg_cagr, 0.0, 20.0),
        "clinical_feas": _scale(trials_ratio * 100.0, 0.0, 80.0),
        "reg_path": _scale((internal_coverage + web_coverage) * 50.0, 0.0, 100.0),
        "ip_fto": _scale((low_risk - high_risk) / total_patents * 100.0 + 50.0, 0.0, 120.0),
        "mfg_complex": _scale(5.0 - abs(margin_ratio) * 5.0, 0.0, 5.0),
        "margin": _scale(margin_ratio * 100.0, -80.0, 80.0),
        "supply_fit": _scale(internal_coverage * 100.0, 0.0, 100.0),
    }

    winning_channel = max(channel_scores.items(), key=lambda item: item[1])[0] if channel_scores else "csv_mock"
    channel_bumps = {
        "csv_mock": {"tam_growth": 0.3, "margin": 0.3},
        "pdf_internal": {"supply_fit": 0.5, "reg_path": 0.3},
        "web_stub": {"reg_path": 0.4, "innovation": 0.3},
        "api_mock": {"tam_growth": 0.1, "clinical_feas": 0.2},
    }
    bump = channel_bumps.get(winning_channel, {})

    def _apply_bump(features: Dict[str, float], adjustments: Dict[str, float]) -> Dict[str, float]:
        result = features.copy()
        for key, delta in adjustments.items():
            current = result.get(key, 2.5)
            result[key] = max(0.0, min(5.0, round(current + delta, 2)))
        return result

    idea_profiles = [
        ("Fast Track Growth Play", {"tam_growth": 0.6, "reg_path": 0.4}),
        ("Balanced Market Expansion", {"tam_growth": 0.2, "margin": 0.2, "supply_fit": 0.2}),
        ("Long-Term Differentiation", {"ip_fto": 0.4, "innovation": 0.4, "clinical_feas": 0.3}),
    ]

    ranked: List[Dict[str, Any]] = []
    scoring_rows: List[Dict[str, Any]] = []
    raw_recommendations: List[Dict[str, Any]] = []

    for idx, (label, adjustments) in enumerate(idea_profiles):
        features = _apply_bump(base_features, adjustments)
        features = _apply_bump(features, bump)
        score = round(sum(features.values()) / len(features), 2)
        idea_name = f"{ctx.disease_label.title()} {label}"
        rationale = (
            f"{idea_name}: leverages {avg_cagr:.1f}% CAGR, trade gap {trade_gap:.1f}k tons, "
            f"{late_trials} late-stage trials, and patent risk mix {risk_counts or {'low':0}}."
        )
        ranked.append({"idea": idea_name, "score": score, "rationale": rationale, "features": features})
        scoring_rows.append(
            {
                "candidate": idea_name,
                "score": score,
                "market_size": features["tam_growth"],
                "growth": features["tam_growth"],
                "competition": features["margin"],
                "fto": features["ip_fto"],
                "trials": features["clinical_feas"],
                "strategic_fit": features["supply_fit"],
                "innovation": features.get("reg_path", 3.0),
            }
        )
        raw_recommendations.append({"idea": idea_name, "rationale": rationale})

    ranked.sort(key=lambda row: row["score"], reverse=True)
    scoring_rows.sort(key=lambda row: row["score"], reverse=True)
    tiers = ["Fast Track", "Explore", "Monitor"]
    recommendations = []
    for idx, item in enumerate(ranked[: len(tiers)]):
        base = next((rec for rec in raw_recommendations if rec["idea"] == item["idea"]), item)
        recommendations.append({"tier": tiers[idx], "idea": item["idea"], "rationale": base.get("rationale", "")})

    narratives = [
        f"Path A - {ranked[0]['idea']}: driven by {winning_channel.upper()}, prioritise rapid market entry.",
        f"Path B - {ranked[1]['idea']}: balance execution with channel synergies.",
        f"Path C - {ranked[2]['idea']}: stage investments to de-risk innovation.",
    ]

    rationale = (
        f"{ctx.disease_label or 'The condition'} in {ctx.geo_label} guided by {winning_channel.upper()} evidence. "
        f"CAGR {avg_cagr:.1f}%, market size ${avg_market_size:.0f}M, trade gap {trade_gap:.1f}k tons, "
        f"{late_trials} late-stage trials and patent risk mix {risk_counts or {'low':0}}."
    )
    evidence_quality = "High" if channel_scores.get(winning_channel, 0) >= 0.6 else "Medium"

    return {
        "ranked": ranked,
        "scoring": scoring_rows,
        "recommendations": recommendations,
        "narratives": narratives,
        "scoring_model": "Evidence-weighted deterministic score (0-5)",
        "rationale": rationale,
        "evidence_quality": evidence_quality,
        "source_scores": channel_scores,
    }


def _fallback_market(ctx: MockContext) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    rng = random.Random(ctx.seed ^ 0x999)
    year = CURRENT_YEAR
    records = []
    for idx in range(MAX_ROWS):
        records.append(
            {
                "year": year - idx % 5,
                "geo": ctx.geo_label,
                "indication": ctx.disease_label,
                "product": f"{ctx.disease_label.title()} Product {chr(65 + idx % 5)}",
                "market_size_usd_m": 250 + idx * 10,
                "market_size": 250 + idx * 10,
                "yoy_growth_pct": round(6 + rng.uniform(-2, 2), 2),
                "share_pct": round(rng.uniform(10, 30), 1),
                "molecule": f"{ctx.disease_label.title()} Product {chr(65 + idx % 5)}",
                "cagr": round(6 + rng.uniform(-2, 2), 2),
            }
        )
    chart = [{"year": rec["year"], "yoy_growth_pct": rec["yoy_growth_pct"]} for rec in records]
    summary = f"{ctx.geo_label} {ctx.disease_label or 'condition'} market synthetic fallback."
    metrics = {"rows": len(records), "latest_year": year, "coverage": 1.0, "freshness": 0.5, "consistency": 0.9}
    payload = {
        "market_table": records,
        "competition_notes": [summary],
        "charts": [{"id": "market_growth_line", "type": "line", "data": chart}],
        "summary": summary,
        "source": "synthetic",
    }
    return payload, metrics


def _fallback_trade(ctx: MockContext) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    year = CURRENT_YEAR
    records = []
    for idx in range(MAX_ROWS):
        records.append(
            {
                "year": year - idx % 5,
                "geo": ctx.geo_label,
                "indication": ctx.disease_label,
                "import_tons": 120 + idx * 3,
                "export_tons": 90 + idx * 2,
                "import_value_usd_m": 150 + idx * 3,
                "export_value_usd_m": 110 + idx * 2,
            }
        )
    chart = [{"year": rec["year"], "import_tons": rec["import_tons"], "export_tons": rec["export_tons"]} for rec in records]
    summary = f"{ctx.geo_label} {ctx.disease_label or 'condition'} trade synthetic fallback."
    metrics = {"rows": len(records), "latest_year": year, "coverage": 1.0, "freshness": 0.5, "consistency": 0.9}
    payload = {
        "import_export_table": records,
        "trend_bullets": [summary],
        "charts": [{"id": "trade_flow", "type": "line", "data": chart}],
        "summary": summary,
        "source": "synthetic",
    }
    return payload, metrics


def _fallback_patents(ctx: MockContext) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    year = CURRENT_YEAR
    records = []
    for idx in range(MAX_ROWS):
        records.append(
            {
                "patent_id": f"{ctx.disease_label[:3].upper()}-{1000+idx}",
                "assignee": f"{ctx.disease_label.title()} Pharma {chr(65 + idx % 5)}",
                "title": f"{ctx.disease_label.title()} formulation patent {idx+1}",
                "filing_year": year - 10 + idx % 5,
                "expiry_year": year + 5 + idx % 7,
                "risk_flag": ["low", "medium", "high"][idx % 3],
                "geo": ctx.geo_label,
                "indication": ctx.disease_label,
            }
        )
    heatmap = {"matrix": {"global": {"low": 3, "medium": 2, "high": 1}}}
    summary = "Synthetic patent fallback."
    metrics = {"rows": len(records), "latest_year": year + 5, "coverage": 1.0, "freshness": 0.5, "consistency": 0.9}
    payload = {
        "patent_table": records,
        "patents": records,
        "fto_risk_summary": summary,
        "fto_risk": "medium",
        "heatmap": heatmap,
        "charts": [{"id": "patent_heatmap", "type": "heatmap", "data": heatmap["matrix"]}],
        "summary": summary,
        "source": "synthetic",
    }
    return payload, metrics


def _fallback_trials(ctx: MockContext) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    year = CURRENT_YEAR
    records = []
    for idx in range(MAX_ROWS):
        records.append(
            {
                "nct_id": f"NCT{ctx.seed % 100000 + idx}",
                "phase": ["Phase I", "Phase II", "Phase III", "Phase IV"][idx % 4],
                "status": ["Recruiting", "Active", "Completed"][idx % 3],
                "condition": ctx.disease_label,
                "geo": ctx.geo_label,
                "sponsor": f"{ctx.geo_label} Sponsor {chr(65 + idx % 5)}",
                "enrollment": 120 + idx * 10,
                "start_year": year - (idx % 5) - 3,
                "primary_completion_year": year - (idx % 3),
            }
        )
    timeline = [{"nct_id": rec["nct_id"], "start_year": rec["start_year"], "primary_completion_year": rec["primary_completion_year"]} for rec in records]
    by_phase: Dict[str, int] = {}
    for rec in records:
        by_phase[rec["phase"]] = by_phase.get(rec["phase"], 0) + 1
    summary = "Synthetic trials fallback."
    metrics = {"rows": len(records), "latest_year": year, "coverage": 1.0, "freshness": 0.5, "consistency": 0.9}
    payload = {
        "trials_table": records,
        "trials": records,
        "by_phase": by_phase,
        "phase_summary": summary,
        "charts": [{"id": "trial_timeline", "type": "timeline", "data": timeline}],
        "summary": summary,
        "source": "synthetic",
    }
    return payload, metrics


def _theme(rng: random.Random) -> str:
    themes = [
        "digital adherence",
        "supply resilience",
        "value-based contracting",
        "diagnostic acceleration",
        "patient onboarding",
        "clinical workflow automation",
    ]
    return rng.choice(themes)


__all__ = [
    "MockContext",
    "context_from_params",
    "load_market",
    "load_trade",
    "load_patents",
    "load_trials",
    "load_internal",
    "load_web",
    "build_decision",
    "compute_source_scores",
]
