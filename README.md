# Pharma Innovation Agents

Pharma Innovation Agents is an end-to-end intelligence and molecular design platform built for pharmaceutical strategy and analytics teams.  
The system combines multi-agent strategic analysis with optional chemistry innovation, orchestrated using FastAPI and LangGraph, and delivered through an interactive React dashboard.

It enables decision-makers to rapidly evaluate markets, patents, clinical trials, trade flows, internal documents, and chemistry insights — all in one unified workflow.

---

## 🚀 Key Highlights

- **Multi-Agent Orchestration**
  Parallel agents for market intelligence, EXIM trade analysis, patent landscape, clinical trials, internal RAG, web intelligence, and optional chemistry design.

- **Deterministic Mock Data**
  Reproducible demo datasets that mirror real-world pharma data structures.

- **Explainable Decision Engine**
  Evidence aggregation and weighted scoring with transparent reasoning.

- **Chemistry Innovation Track (Optional)**
  Molecule generation, ADMET safety checks, docking heuristics, and comparison with known drugs.

- **Unified Reporting**
  One-click generation of professional PDF and Excel reports.

- **Security by Design**
  API-key authentication, PII detection & redaction, prompt-injection defenses, encrypted artifacts, and hardened containers.

---

## 🧱 Architecture Overview

- **Frontend:** React + Vite dashboard (served via Nginx)
- **Backend:** FastAPI with LangGraph-based orchestration
- **Vector Store:** Qdrant for internal document RAG
- **LLM Host:** Ollama (local, optional)
- **Storage:** SQLite (session memory, cache)
- **Deployment:** Docker Compose (local, on-prem ready)

---

## ⚡ Quick Start (Docker Compose)

### Requirements
- Docker Engine 24+
- Docker Compose plugin

```bash
git clone <your-repo-url>
cd pharma-innovation-agents

docker compose up --build -d
