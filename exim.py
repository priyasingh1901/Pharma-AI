# backend/app/agents/exim.py
import os, requests
from ..models import EXIMOut
from ..utils.mock_generator import context_from_params, load_trade

EXIM_API = os.getenv("EXIM_API", "")

def run(params) -> EXIMOut:
    """Fetch import/export data; deterministic mock when API absent."""
    ctx = context_from_params(params)
    payload, metrics = load_trade(ctx)

    try:
        if EXIM_API:
            r = requests.get(EXIM_API, params=params, timeout=10)
            r.raise_for_status()
            payload_api = r.json()
            if "data" in payload_api and payload_api["data"]:
                return EXIMOut(
                    import_export_table=payload_api["data"],
                    trend_bullets=payload_api.get("trends", []),
                    charts=payload.get("charts", []),
                    summary=payload.get("summary", ""),
                    imports=payload.get("imports", []),
                    exports=payload.get("exports", []),
                    trade_balance=payload.get("trade_balance"),
                    source="live_api",
                    metrics=metrics,
                )
    except Exception as e:
        print(f"[EXIM] API failed: {e}")

    return EXIMOut(
        import_export_table=payload["import_export_table"],
        trend_bullets=payload["trend_bullets"],
        charts=payload["charts"],
        summary=payload.get("summary", ""),
        imports=payload.get("imports", []),
        exports=payload.get("exports", []),
        trade_balance=payload.get("trade_balance"),
        source=payload.get("source", "csv_mock"),
        metrics=metrics,
    )
