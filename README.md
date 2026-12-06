# MedSupply AI

> **AI-powered medicine supply intelligence platform** that predicts facility-level stockouts, flags FEFO expiry waste, optimizes inter-facility stock redistribution and fallback procurement, and explains every decision with grounded Gemini AI (plus full deterministic fallback when no API key is present). *Simulated healthcare supply data only.*

---

## 1. Problem Statement

Public and regional healthcare supply networks frequently suffer from **simultaneous shortages and expiry waste** across nearby facilities:
- Rural Primary Health Centres (PHCs) and District Hospitals run out of essential medicines (e.g., antibiotics, ORS, antimalarials, cold-chain insulin) before supplier deliveries arrive.
- Meanwhile, nearby Community Health Centres (CHCs) or regional stores hold excess batches of those exact medicines that expire unused on shelves.
- Static reorder spreadsheets miss weekday seasonality, sudden demand surges, in-transit deliveries, cold-chain transit constraints, and batch-level First-Expired-First-Out (FEFO) dynamics.

## 2. Solution Overview

**MedSupply AI** unifies deterministic supply-chain analytics with grounded generative AI explanations in a lightweight, zero-build web application:
1. **Predicts** 30-day daily demand and exact days-to-stockout per facility × medicine, factoring in scheduled in-transit purchase orders and anomaly surges.
2. **Simulates FEFO batch depletion** to quantify projected expiry waste value and prioritize mitigation actions.
3. **Optimizes** inter-facility transfers first (preferring near-expiry donor surplus under safety-stock, expiry-in-transit, cold-chain, pack-size, and vehicle-load constraints), then sizes **fallback supplier procurement** consolidated by supplier.
4. **Scores** every facility × medicine pair on a **0–100 composite risk scale** with transparent driver attribution.
5. **Explains** decisions in natural language via **Gemini (`google-genai`)** strictly grounded in a SHA-256-hashed JSON fact sheet—with automatic deterministic rule-based fallback if no key is set, on timeout, or on any ungrounded number.

---

## 3. Core Capabilities (Mapped to the 5 Required Features)

| # | Required Feature | Implementation in MedSupply AI | Endpoint(s) |
|---|---|---|---|
| **1** | **Demand & Stockout Forecasting** | Holt's linear exponential smoothing + multiplicative weekday seasonality, 28-day MAE grid search (WAPE/MAE/MAPE), 80% interval, day-by-day stockout simulation with arrival-date replenishment + `stockout_gap_days`, `mean + 3σ` surge detection | `GET /api/predictions/stockouts`<br>`GET /api/predictions/{facility_id}/{medicine_id}` |
| **2** | **FEFO Expiry Intelligence** | Batch-level day-by-day FEFO simulation against forecast, `HIGH`/`MEDIUM`/`LOW` risk classification, 4-tier action priority synced with active `REDIST-*` proposals (`TRANSFER > USE_FIRST > RETURN_TO_SUPPLIER > PLAN_DISPOSAL`) | `GET /api/expiry/risks` |
| **3** | **Inter-Facility Redistribution Optimizer** | Greedy optimizer ranked by composite `impact_score` (`REDIST-001` highest impact) under safety-stock, expiry-in-transit, cold-chain (`<=1d`), vehicle load, and pack-size constraints; stateful Approve/Reject + audit log | `GET /api/redistribution/proposals`<br>`POST /api/redistribution/proposals/{id}/approve`<br>`POST /api/redistribution/proposals/{id}/reject`<br>`GET /api/redistribution/audit-log` |
| **4** | **Fallback Procurement & Consolidated POs** | Criticality-weighted safety stock (`A/B/C`), reorder point, 14-day review target, subtraction of approved/pending transfers & expiring stock, supplier-consolidated POs + INR CSV export (`unit_cost_inr`, `estimated_cost_inr`) | `GET /api/procurement/recommendations`<br>`GET /api/procurement/purchase-order.csv` |
| **5** | **Composite Risk & Grounded AI Explainer** | 0–100 composite risk score with top 3 drivers; Gemini structured JSON (`response_schema`, 8s–15s timeout), numeric grounding verifier, `/api/ai/status` health indicator, `/api/ai/briefing`, `/api/ai/ask` (clinical synonym & entity matching), and What-If simulator | `GET /api/risk/overview`<br>`GET /api/ai/status`<br>`GET /api/ai/briefing`<br>`GET /api/ai/explain/{facility_id}/{medicine_id}`<br>`POST /api/ai/ask`<br>`POST /api/simulate/what-if` |

---

## 4. Architecture Diagram

```mermaid
flowchart LR
  UI["Accessible Frontend (static/index.html, app.js, Chart.js)"] -->|"HTTPS / REST JSON"| API["FastAPI App (app/main.py + Security, GZip, SlowAPI)"]
  API -->|"Startup Seed=42"| STORE["In-Memory SupplyStore (app/data/store.py)"]
  GEN["Deterministic Generator (app/data/generator.py)"] -->|"6 Facilities, 12 Meds, 180d History, Batches"| STORE

  STORE --> FC["Forecast & Anomaly Engine (app/engine/forecast.py)"]
  STORE --> EXP["FEFO Expiry Engine (app/engine/expiry.py)"]
  FC --> RED["Redistribution Optimizer (app/engine/redistribution.py)"]
  EXP --> RED
  RED -->|"Uncovered Need Only"| PROC["Procurement & PO Consolidator (app/engine/procurement.py)"]
  FC --> RISK["Composite Risk Scorer 0-100 (app/engine/risk.py)"]
  EXP --> RISK

  RISK -->|"Compact Fact Sheet + SHA-256"| EXP_AI["Grounded Explainer (app/ai/explainer.py)"]
  EXP_AI -->|"If GEMINI_API_KEY set (8s timeout)"| GEM["Google Gemini API (google-genai)"]
  EXP_AI -->|"No key / timeout / ungrounded"| RULES["Deterministic Rule-Based Fallback"]
```

---

## 5. How Each Analytical & AI Method Works

1. **Demand Forecasting & Anomaly Detection (`app/engine/forecast.py`)**
   - Estimates normalized multiplicative day-of-week indices from historical consumption using NumPy `bincount`.
   - Deseasonalizes the 180-day series and runs Holt's linear exponential smoothing (`level`, damped `trend`) over a small grid of `(alpha, beta)` minimizing one-step MAE across the trailing 28 days.
   - Outputs 30-day reseasonalized point forecasts, 80% prediction intervals (`±1.28155 * residual_std * sqrt(1 + 0.02*(h-1))`), backtest WAPE & MAE (plus MAPE in API), and flags demand surges exceeding `mean + 3σ`.
   - `predict_stockout` simulates day-by-day depletion adding scheduled `in_transit` stock only on its `expected_arrival_date`, uses conservative floor `days_to_stockout`, counts pre-replenishment `stockout_gap_days`, computes cumulative lead-time stockout probability via `math.erf`, and assigns `CRITICAL` (`<= 7d` or `<= lead_time`), `WARNING` (`<= 14d`), or `OK`.

2. **FEFO Expiry Simulation (`app/engine/expiry.py`)**
   - Sorts batches per facility × medicine by `days_to_expiry` ascending and consumes daily forecasted demand strictly from the earliest non-expired lot first.
   - Any lot balance remaining when `day == days_to_expiry` becomes `projected_waste_units` (`HIGH` if `waste > 0` and `<= 30d`, `MEDIUM` if `waste > 0`, else `LOW`).
   - Assigns mitigation actions in priority: `1) TRANSFER`, `2) USE_FIRST`, `3) RETURN_TO_SUPPLIER`, `4) PLAN_DISPOSAL`.

3. **Inter-Facility Redistribution Optimizer (`app/engine/redistribution.py`)**
   - Computes `need = max(0, forecast(L + 7) + safety_stock - stock - in_transit)` and `safe_surplus = max(0, stock - forecast(L + 14) - safety_stock)`, also counting FEFO-unusable expiring units as sendable surplus.
   - Ranks recipients by `(days_to_stockout, criticality A->B->C)` and scores donors by expiring-waste priority, `transit_days` (Haversine at 40 km/h), and `distance_km`.
   - Enforces: donor never drops below `safety_stock`, batch must arrive and be consumable before expiry at recipient, cold-chain medicines require cold-chain capability on both ends + `<= 1` day transit, configurable max vehicle load per route per day, and `pack_size` rounding.
   - Approving a proposal deducts donor batches, injects an incoming transfer, refreshes cached predictions, and records an immutable audit log entry.

4. **Fallback Procurement Formulas (`app/engine/procurement.py`)**
   - Uses criticality service levels `z = {A: 2.05, B: 1.65, C: 1.28}`:
     - `safety_stock = z * σ * √L`
     - `reorder_point = avg * L + safety_stock`
     - `target_stock = avg * (L + 14) + safety_stock`
     - `order_qty = max(0, target_stock - stock - in_transit - approved_transfers) - expiring_unconsumed`, rounded up to `pack_size`.
   - Only orders when redistribution cannot cover the need; sets `order_by_date = stockout_date - L` and consolidates lines per `(supplier, medicine)` with downloadable CSV.

5. **Grounded Gemini Explainer + Fallback (`app/ai/explainer.py`)**
   - Builds a compact JSON fact sheet (stock, forecast, stockout, anomalies, expiring lots, transfers, procurement, risk drivers) and hashes it with SHA-256 for caching.
   - Calls `google-genai` (`GEMINI_MODEL`, default `gemini-2.5-flash`) with a prompt-injection-hardened system instruction, Pydantic `response_schema`, and an 8-second timeout (15-second timeout for daily briefing).
   - Validates output via Pydantic and verifies every numeric value in the AI text exists in the fact sheet; any failure, timeout, invalid JSON, or missing key logs the fallback reason, updates `GET /api/ai/status`, and falls back to deterministic templates (`source: "rules"`).

---

## 6. Brief A/B/C Example Walkthrough (Actual App Numbers, `seed=42`)

Brief mapping: **Medicine X = `MED-AMOX` (Amoxicillin 500mg, pack 10, lead time 5d)**, **Medicine Y = `MED-ORS` (ORS Sachets)**, **Medicine Z = `MED-ARTL` (Artemether-Lumefantrine)**.

| Brief SKU | Medicine | Facility A (District Hosp) | Facility B (CHC) | Facility C (PHC) |
|---|---|---:|---:|---:|
| **Medicine X** | Amoxicillin 500mg (`MED-AMOX`) | **5** | **100** (`80` @ 22d + `20` @ 165d) | **20** |
| **Medicine Y** | ORS Sachets (`MED-ORS`) | **80** | **10** | **15** |
| **Medicine Z** | Artemether-Lumefantrine (`MED-ARTL`) | **20** | **15** | **120** |

Step-by-step live trace for **Medicine X (`MED-AMOX`)**:
1. **Prediction (`FAC-A`)**: On hand = `5`, in transit = `0`, forecast = `1.14/day` → **`days_to_stockout = 4`** (`2026-12-09`, conservative floor), lead-time stockout probability **`57.6%`**, status **`CRITICAL`**.
2. **Expiry (`FAC-B`)**: Lot `LOT-0023` (`80` units, expires `2026-12-27` in `22` days) has `55` units consumed locally → **`25` projected waste units (`₹87.50`, `HIGH` risk)**, synced with `REDIST-001` (`20` to Facility A) and `REDIST-005` (`20` to Facility C).
3. **Transfer Proposal (`REDIST-001`, `#1` Ranked, Impact Score `228.0`)**: Recommends moving **`20` units** (`2` packs) from **Facility B → Facility A** (`13.57 km`, `1` day transit), averting **`18` shortage days**, avoiding **`20` waste units**, and saving **`₹70.00`**.
4. **After Approval**: `FAC-A` incoming transfer becomes `20` units → `days_to_stockout` jumps from **`4` (`CRITICAL`) to `21` (`OK`, `2026-12-26`)**, lead-time risk drops to **`0.0%`**, and `FAC-B`'s `LOT-0023` projected waste drops from **`25` to `5` units (`₹17.50`)**.
5. **Network Totals (`seed=42`)**: `7` CRITICAL stockout predictions, `12` WARNING stockout predictions, `47` projected waste units (`₹8,447.50` total / `₹7,687.50` avoidable), `14` redistribution proposals, and `12` fallback procurement orders (`₹76,860.00`).

---

## 7. Tech Stack & Google Services Used

- **Backend**: Python 3.11 (container target), FastAPI, Pydantic v2, NumPy, pandas, `slowapi`, `python-dotenv`, `uvicorn`
- **Frontend**: Plain HTML5, CSS3 (custom design system tokens, collapsible sidebar, dark/light theme toggle), Vanilla JS, Chart.js 4.4.7 & Leaflet 1.9.4 (CDN with SRI hashes, zero build step, `< 160 KB` total static assets)
- **Testing**: `pytest`, `pytest-cov`, `httpx`
- **Google Services**:
  - **Google Gemini API (`google-genai` SDK)**: Structured, grounded supply-chain explanations (`gemini-2.5-flash`)
  - **Google Cloud Run**: Serverless container hosting (`Dockerfile`, `PORT` env var)
  - **Google Cloud Secret Manager**: Secure runtime injection of `GEMINI_API_KEY`
  - **Antigravity**: AI-assisted engineering, verification, and testing workflow

---

## 8. Local Setup

```bash
python -m venv venv
# Windows: venv\Scripts\activate
# Linux/macOS: source venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env
uvicorn app.main:app --reload --port 8080
```

Open `http://127.0.0.1:8080` (works fully **without** setting `GEMINI_API_KEY` via the deterministic rule engine).

---

## 9. Running Tests

```bash
pytest -v
```

Includes unit tests for every engine module, API integration tests, security/hardening tests, frontend accessibility/XSS checks, and deployment config tests (`>= 80%` coverage enforced by `pyproject.toml`).

---

## Deploy to Cloud Run

1. **Enable required Google Cloud APIs**:

```bash
gcloud services enable run.googleapis.com secretmanager.googleapis.com cloudbuild.googleapis.com
```

2. **Create the `gemini-api-key` secret in Secret Manager**:

```bash
printf '%s' 'YOUR_GEMINI_API_KEY' | gcloud secrets create gemini-api-key --data-file=-
```

(If the secret already exists, add a new version instead:)

```bash
printf '%s' 'YOUR_GEMINI_API_KEY' | gcloud secrets versions add gemini-api-key --data-file=-
```

3. **Grant the Cloud Run runtime service account access to the secret**:

```bash
PROJECT_NUMBER=$(gcloud projects describe "$(gcloud config get-value project)" --format="value(projectNumber)")
gcloud secrets add-iam-policy-binding gemini-api-key \
  --member="serviceAccount:${PROJECT_NUMBER}-compute@developer.gserviceaccount.com" \
  --role="roles/secretmanager.secretAccessor"
```

4. **Deploy to Cloud Run**:

```bash
gcloud run deploy medsupply-ai --source . --region asia-south1 --allow-unauthenticated --set-secrets GEMINI_API_KEY=gemini-api-key:latest
```

---

## 11. Security, Accessibility & Testing Notes

- **Security**: Pydantic v2 validation on all inputs, `404`/`422` errors for invalid/unknown IDs and out-of-range params, restricted CORS, strict CSP (`'self'` + SRI-pinned Chart.js CDN) and security headers, `slowapi` rate limiting (`10/min`) on AI endpoints, prompt-injection guard + control-char stripping, global JSON 500 handler without stack traces, `.env` git-ignored, and `textContent`-only frontend DOM rendering (no `innerHTML`).
- **Accessibility (WCAG 2.1 AA)**: Single `<h1>`, semantic landmarks, skip link, keyboard-operable ARIA tabs (Arrow/Home/End keys), visible `:focus-visible` rings, `aria-live="polite"` status announcements, icon + text status badges (never color alone), visually-hidden `.sr-only` data table alternative for charts, `@media (prefers-reduced-motion: reduce)`, responsive down to `360px`, and light/dark `prefers-color-scheme` (`>= 4.5:1` contrast).

---

## 12. Assumptions & Limitations

- **Simulated data only**: All facilities, medicines, batches, and 180-day consumption records are deterministically generated in memory from `SIMULATION_SEED` (no external database or PHI).
- **Human-in-the-loop governance**: No stock transfer is executed automatically; every redistribution proposal starts in `PENDING_APPROVAL` and requires explicit clinical/supply approval with approver name and justification recorded in the audit log.
- **In-memory state**: Approved transfers and audit logs persist for the lifetime of the running container instance.

## 13. Future Work

- Persist batch ledgers, approvals, and audit trails to Cloud SQL / Firestore.
- Integrate live ERP / eLMIS webhooks and cold-chain IoT temperature telemetry.
- Multi-echelon vehicle routing with split-lot cold-pack scheduling and supplier EDI automation.

---

## 14. Screenshots

To keep the Git repository lightweight (`< 10 MB`) and clean, binary screenshots are excluded from version control. Store local capture PNGs in `docs/screenshots/` (git-ignored or external links for submission):

- `docs/screenshots/overview-dark-1440.png` — Desktop Overview (`1440px`, dark theme): hero strip, KPI sparklines, platform impact card, Brief A/B/C 5-step stepper, Daily AI Briefing, risk heatmap with side drawer, and Leaflet supply network map.
- `docs/screenshots/overview-light-1440.png` — Desktop Overview (`1440px`, light theme toggle active).
- `docs/screenshots/stockouts-chart.png` — Per-item historical demand, 30-day Holt-Winters forecast with 80% interval band, Today marker, and Stockout marker.
- `docs/screenshots/redistribution-askai.png` — Inter-facility transfer cards with impact chips + Ask AI chat bubbles and suggestion chips.
- `docs/screenshots/mobile-360.png` — Mobile (`360px`) stacked card layout and slide-over navigation drawer with zero horizontal scroll.
