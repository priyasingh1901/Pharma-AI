# Pharma Innovation Agents UI

A Vite + React + TypeScript front-end for orchestrating AI agents that surface market, trade, patent, clinical, and competitive intelligence for pharmaceutical decision makers. The app offers an interactive dashboard for running investigations, a multi-tabbed results workspace, and instant report exports.

## Highlights

- AI-ready dashboard with a guided query builder, curated strategic scenarios, and live KPI tiles.
- Results hub that consolidates market, trade, patent, trials, internal dossiers, web intelligence, and decision analytics in one place.
- Connected backend via Axios with health monitoring, request/response logging, and session persistence.
- Downloadable outputs: PDF report and Excel annexure exposed through floating action buttons.
- Modern UX with TailwindCSS theming, dark/light toggle, animated charts (Recharts), and responsive navigation.

## Tech Stack

- React 18 with React Router 7, TypeScript, Vite 5
- React Query for data fetching and mutation handling
- TailwindCSS & PostCSS for styling, Lucide/Heroicons for icons
- Recharts for data visualizations
- Axios for HTTP client, uuid + localStorage for session management
- React Hot Toast for inline notifications

## Getting Started

### Prerequisites
- Node.js 18+ (or an active LTS release)
- npm 9+ (ships with Node)

### Installation

```bash
npm install
```

### Environment Variables

Create a `.env.local` (or `.env`) file in the project root to point the UI at your backend:

```
VITE_API_URL=https://your-backend-hostname
```

Expected endpoints on `VITE_API_URL`:
- `GET /health` — service availability check
- `POST /run` — executes an AI agent query; accepts `session_id`, `query`, `indication`, `geography`
- `GET /download/pdf` and `GET /download/xlsx` — serve generated report assets

### Local Development

```bash
npm run dev
```

Vite prints a local URL (defaults to `http://localhost:5173`). The app talks to the backend defined by `VITE_API_URL`.

### Production Build & Preview

```bash
npm run build
npm run preview
```

- `npm run build` outputs static assets under `dist/`.
- `npm run preview` serves the built app locally to verify the bundle.

### Quality Checks

```bash
npm run lint       # ESLint with the project config
npm run typecheck  # TypeScript project-wide type checking
```

## Project Structure

```
pharma_agent_UI/
├─ src/
│  ├─ api/          # Axios client and service layer
│  ├─ components/   # Layout, dashboard, results, charts, shared UI
│  ├─ contexts/     # Theme + query state providers
│  ├─ hooks/        # React Query hooks (health check, run query)
│  ├─ pages/        # Route-level screens
│  ├─ types/        # API response and domain models
│  └─ utils/        # Downloads, session utilities
├─ public/          # Static assets (if any)
├─ package.json
└─ vite.config.ts
```

## Application Overview

- **AppShell** (`src/components/layout/AppShell.tsx`) wraps the header, sidebar navigation, and floating download controls.
- **Header** surfaces backend health (`useHealthCheck`), session ID, and theme toggle.
- **Sidebar** provides quick links to the dashboard plus deep links to each analysis tab (Overview, Market, Trade, Patents, Trials, Internal Docs, Web Intel, Decision).
- **Dashboard (`/`)**
  - `QueryBuilder` lets users submit custom analyses with indication and geography filters, persisting state via `QueryContext`.
  - `StrategicQueries` offers one-click scenarios that trigger the same workflow.
  - `KPITiles` highlights key metrics from the most recent response.
- **Results (`/results`)**
  - `TabContainer` swaps between domain-specific views.
  - Each tab component (Market, Trade, Patents, Trials, Internal Docs, Web Intel, Decision) handles its own empty state, summary cards, tables, and charts.
  - `MockDataBanner` and strict-mode warnings communicate data quality flags from the backend.
- **Downloads**
  - `FloatingDownloadButtons` invoke `handlePDFDownload` / `handleExcelDownload`, which stream file blobs through Axios and trigger client-side downloads.

State and data flow:

1. The user submits a query → `useRunQuery` posts to `/run`, storing both request and response in `QueryContext`.
2. React Query handles pending/error states and triggers toast messaging.
3. Route components read from `QueryContext` to render insights; KPI tiles and tabs automatically refresh after each successful query.
4. Session IDs persist across reloads via `utils/session.ts`.

## Styling & Theming

- TailwindCSS powers utility-first styling; see `src/index.css` for theme tokens.
- Theme preference (dark/light) is saved to `localStorage` (`pharma_theme`) and applied to the root HTML class.

## Extending the App

- Add strategic query presets by updating `strategicQueries` in `src/components/dashboard/StrategicQueries.tsx`.
- Introduce new data tabs by creating a component under `src/components/results`, adding a route (if needed), and registering it in `src/pages/Results.tsx`.
- Augment API typing by extending `src/types/api.ts` so TypeScript and UI components stay in sync with backend payloads.
- Customize charting by modifying wrappers under `src/components/charts`.

## Troubleshooting

- **Backend offline:** Header badge shows “Offline”; ensure `VITE_API_URL` is reachable and CORS is configured.
- **Downloads fail:** Console logs and toast errors surface details; verify `/download/pdf` and `/download/xlsx` return a blob.
- **Stale session:** Clear `localStorage` key `pharma_agents_session_id` to trigger a fresh session.

## License

Add your license or usage terms here.

---

Need more onboarding or want to automate deployments? Let us know!
