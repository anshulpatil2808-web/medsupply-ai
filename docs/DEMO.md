# MedSupply AI — 2-Minute Judge Demo Script

**Setup before demo:** Start the server locally (`uvicorn app.main:app --port 8080`) or open the deployed Cloud Run URL in a browser (`http://127.0.0.1:8080`). Notice the **"Simulated data"** badge in the header.

---

### 0:00 – 0:20 | Problem & Network Overview
- **Show:** The **Overview** tab.
- **Say:** *"Hospitals and rural clinics often run out of critical medicines while a clinic 14 km away lets those same batches expire. MedSupply AI predicts stockouts, quantifies FEFO expiry waste, optimizes inter-facility transfers first, and explains every decision."*
- **Point out:**
  - The 4 KPI cards (`7` critical stockout predictions, `47` units at expiry risk, `₹7,687.50` avoidable waste value, `14` pending transfers) plus the header **AI status badge** (`AI: Gemini connected` or `AI: rule-based fallback`).
  - The 6×12 **Composite Risk Heatmap** (notice every cell uses both color and consistent `CRIT`/`HIGH`/`MED`/`LOW` text label + score—accessible without relying on color alone).

---

### 0:20 – 0:50 | Brief A/B/C Spotlight ("Run AI analysis")
- **Show:** The **Brief Spotlight: Facilities A, B & C** card on Overview (`MED-AMOX` at `A=5, B=100, C=20`; `MED-ORS` at `A=80, B=10, C=15`; `MED-ARTL` at `A=20, B=15, C=120`).
- **Action:** Click **"Run AI analysis"**.
- **Say:** *"With one click, MedSupply AI walks through the entire Medicine X pipeline for Facility A:"*
  1. **Stockout Prediction:** Facility A holds `5` capsules (~`1.14/day`), hitting **CRITICAL stockout in 4 days** (`57.6%` lead-time risk).
  2. **Expiry Risk:** Facility B's `LOT-0023` (`80` units expiring in `22` days) can only use `55` units locally, leaving **`25` units (`₹87.50`) at HIGH expiry risk**.
  3. **Transfer Proposal:** `REDIST-001` (#1 highest-impact proposal, score `228.0`) proposes moving **`20` units B → A** (`13.57 km`, `1` day transit), averting **`18` shortage days** and **`20` waste units**.
  4. **Grounded Explanation:** Expand **"Facts used"** to show the exact JSON fact sheet and `"Gemini"` or `"Rule-based"` source badge—every number is verified against the fact sheet.

---

### 0:50 – 1:15 | Stockout Forecasting & Anomaly Detection
- **Action:** Switch to the **Stockouts** tab (keyboard ArrowRight works too!).
- **Show:**
  - Click **Facility A (`FAC-A`) + `MED-CEFT` (Ceftriaxone)** to see the 180-day history, 30-day Holt-Winters forecast, 80% confidence band, and the recent **4× surge event** detected by `mean + 3σ`.
  - Switch back to **`FAC-A` + `MED-AMOX`** to show the projected stockout marker at Day 4 (`2026-12-09`) and `Forecast error (WAPE)` metric.

---

### 1:15 – 1:40 | Human-in-the-Loop Redistribution Approval
- **Action:** Open the **Redistribution** tab.
- **Show:** Top-ranked proposal card **`REDIST-001`** (`Facility B → Facility A`, `20` units of `Amoxicillin 500mg`).
- **Action:** Click **Approve**, enter Approver Name (`Dr. Priya Rao`) and Reason (`Prevent Facility A stockout and avoid Lot 0023 expiry waste`), and confirm.
- **Point out:**
  - The **Audit Log** records the approval immediately.
  - Switch back to **Stockouts** / **Overview**: Facility A's `Amoxicillin 500mg` updates live from **`4` days (`CRITICAL`) to `21` days (`OK`, `0%` lead-time risk)**, and Facility B's projected waste drops from `25` to `5` units.

---

### 1:40 – 2:00 | Fallback Procurement, Ask AI & Resilience
- **Action:** Briefly show **Procurement** tab (only orders remaining gaps redistribution cannot cover, plus **"Download purchase order CSV"**).
- **Action:** Open **Ask AI**, submit *"Which facilities face the highest stockout risk and what should we do?"*, and show the structured actions table, source badge (`Gemini` or `Rule-based`), and expandable `Facts used`.
- **Close:** *"MedSupply AI is Cloud Run–ready, WCAG 2.1 AA accessible, strictly grounded against AI hallucinations, and runs 100% deterministically even without a Gemini key."*
