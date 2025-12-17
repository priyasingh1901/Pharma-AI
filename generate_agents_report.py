"""
Generate an agents report (PDF + Excel) from a JSON/YAML definition.

The script:
  • Loads agent metadata from a JSON or YAML file.
  • Calls Ollama to draft plain-language descriptions for every agent.
  • Builds markdown-like sections combining metadata + generated prose.
  • Creates performance charts with Matplotlib.
  • Writes a PDF and Excel companion file via backend/app/io/report.py helpers.

Usage example:
    python backend/scripts/generate_agents_report.py \
        --data data/agents.yaml \
        --model llama3.1 \
        --pdf artifacts/agents_report.pdf \
        --excel artifacts/agents_report.xlsx
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import requests

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover - optional dep
    yaml = None

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from app.io.report import write_pdf, write_excel  # noqa: E402


def load_agents(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"No agent definition file found at {path}")

    text = path.read_text(encoding="utf-8")
    data: Dict[str, Any] | List[Dict[str, Any]]
    if path.suffix.lower() in {".yaml", ".yml"}:
        if yaml is None:
            raise RuntimeError("PyYAML is required to load YAML files. Install `pyyaml`.")
        data = yaml.safe_load(text) or {}
    else:
        data = json.loads(text or "{}")

    agents = data.get("agents") if isinstance(data, dict) else data
    if not agents:
        return []

    normalized: List[Dict[str, Any]] = []
    for idx, raw in enumerate(agents):
        if not isinstance(raw, dict):
            continue
        agent = {
            "name": str(raw.get("name") or f"Agent {idx + 1}"),
            "role": raw.get("role") or "Unspecified role",
            "parameters": raw.get("parameters") or {},
            "performance": raw.get("performance") or {},
        }
        normalized.append(agent)
    return normalized


def call_ollama(
    prompt: str,
    model: str = "llama3.1",
    host: str | None = None,
    timeout: int = 60,
) -> str:
    """
    Send a non-streaming prompt to Ollama. Falls back to a placeholder
    message on failure so the pipeline can proceed.
    """
    endpoint = f"{host or os.environ.get('OLLAMA_HOST', 'http://localhost:11434')}/api/generate"
    payload = {"model": model, "prompt": prompt, "stream": False, "options": {"temperature": 0.5}}

    try:
        resp = requests.post(endpoint, json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        text = data.get("response") or ""
        return text.strip() or "Description unavailable."
    except Exception as exc:  # pragma: no cover - best-effort fallback
        return f"Description unavailable (Ollama error: {exc})."


def build_prompt(agent: Dict[str, Any]) -> str:
    param_lines = [f"- {k}: {v}" for k, v in (agent.get("parameters") or {}).items()]
    perf_lines = [f"- {k}: {v}" for k, v in (agent.get("performance") or {}).items()]

    prompt = [
        f"You are documenting an autonomous agent named '{agent['name']}'.",
        f"Role: {agent.get('role', 'Unspecified')}",
        "Parameters:",
        *(param_lines or ["- none provided"]),
        "Performance metrics:",
        *(perf_lines or ["- none provided"]),
        "",
        "Produce a concise paragraph (<=120 words) summarizing what the agent does,",
        "the type of inputs it expects, and how the performance metrics should be interpreted.",
        "Write in a professional but accessible tone.",
    ]
    return "\n".join(prompt)


def summarise_agents(
    agents: List[Dict[str, Any]],
    descriptions: Dict[str, str],
) -> str:
    if not agents:
        return "# Agents Report\n\n_No data available._"

    lines = ["# Agents Report", ""]
    for agent in agents:
        desc = descriptions.get(agent["name"], "Description unavailable.")
        lines.append(f"## {agent['name']}")
        lines.append("")
        lines.append(desc)
        lines.append("")
        lines.append(f"**Role:** {agent.get('role', 'Unspecified role')}")

        params = agent.get("parameters") or {}
        if params:
            lines.append("")
            lines.append("**Parameters**")
            for key, value in params.items():
                lines.append(f"- `{key}`: {value}")
        else:
            lines.append("")
            lines.append("**Parameters**: _None provided_")

        perf = agent.get("performance") or {}
        if perf:
            lines.append("")
            lines.append("**Performance Metrics**")
            for key, value in perf.items():
                lines.append(f"- {key}: {value}")
        else:
            lines.append("")
            lines.append("**Performance Metrics**: _No metrics available_")
        lines.append("")
    return "\n".join(lines)


def build_charts(agents: List[Dict[str, Any]]) -> Tuple[List[Any], List[str]]:
    if not agents:
        return [], []

    metric_names: List[str] = []
    for agent in agents:
        for metric in (agent.get("performance") or {}).keys():
            if metric not in metric_names:
                metric_names.append(metric)

    charts: List[Any] = []
    chart_titles: List[str] = []

    for metric in metric_names:
        names: List[str] = []
        values: List[float] = []
        for agent in agents:
            perf = agent.get("performance") or {}
            value = perf.get(metric)
            try:
                num = float(value)
            except (TypeError, ValueError):
                continue
            names.append(agent["name"])
            values.append(num)

        if not names:
            continue

        fig, ax = plt.subplots(figsize=(6, 3.2))
        bars = ax.bar(names, values, color="#2563eb")
        ax.set_title(metric)
        ax.set_ylabel("Value")
        ax.set_ylim(bottom=0)
        ax.tick_params(axis="x", rotation=45, ha="right")
        ax.grid(axis="y", linestyle="--", alpha=0.4)

        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.2f}", ha="center", va="bottom", fontsize=8)

        plt.tight_layout()
        charts.append(fig)
        chart_titles.append(metric)
    return charts, chart_titles


def prepare_excel_data(agents: List[Dict[str, Any]]) -> Dict[str, Any]:
    tables: Dict[str, Any] = {}
    tables["Agents"] = agents or [{"status": "No data available"}]

    if agents:
        perf_rows = []
        for agent in agents:
            base = {"name": agent["name"], "role": agent.get("role")}
            for metric, value in (agent.get("performance") or {}).items():
                row = base | {"metric": metric, "value": value}
                perf_rows.append(row)
        tables["Performance Metrics"] = perf_rows or [{"status": "No metrics available"}]
    else:
        tables["Performance Metrics"] = [{"status": "No metrics available"}]
    return tables


def generate_report(
    data_file: str,
    model: str,
    pdf_out: str,
    excel_out: str,
    ollama_host: str | None = None,
) -> None:
    agents = load_agents(Path(data_file))

    descriptions: Dict[str, str] = {}
    for agent in agents:
        prompt = build_prompt(agent)
        descriptions[agent["name"]] = call_ollama(prompt, model=model, host=ollama_host)

    summary_text = summarise_agents(agents, descriptions)
    charts, _ = build_charts(agents)

    if not charts:
        charts = []  # ensure we pass an empty iterable instead of None

    write_pdf(summary_text, charts=charts, out=pdf_out)
    write_excel(prepare_excel_data(agents), out=excel_out)

    for chart in charts:
        plt.close(chart)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Agent Report PDF/Excel.")
    parser.add_argument("--data", required=True, help="Path to JSON/YAML file containing agent definitions.")
    parser.add_argument("--model", default=os.environ.get("OLLAMA_MODEL", "llama3.1"), help="Ollama model name.")
    parser.add_argument("--ollama-host", default=os.environ.get("OLLAMA_HOST"), help="Base URL for Ollama (default http://localhost:11434).")
    parser.add_argument("--pdf", default="artifacts/agents_report.pdf", help="Path for output PDF.")
    parser.add_argument("--excel", default="artifacts/agents_report.xlsx", help="Path for output Excel file.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_report(
        data_file=args.data,
        model=args.model,
        pdf_out=args.pdf,
        excel_out=args.excel,
        ollama_host=args.ollama_host,
    )
