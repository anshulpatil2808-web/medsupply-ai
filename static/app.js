"use strict";

/* ==========================================================================
   MedSupply AI — Accessible Healthcare Operations Dashboard
   Vanilla JS, Chart.js + Leaflet (SRI), safe DOM API rendering, strict CSP safe
   ========================================================================== */

const LEVEL_SHORT = {
  CRITICAL: "CRIT",
  HIGH: "HIGH",
  MEDIUM: "MED",
  LOW: "LOW",
};

const STATUS_ICON = {
  CRITICAL: "[!]",
  HIGH: "[▲]",
  MEDIUM: "[●]",
  NORMAL: "[●]",
  WARNING: "[▲]",
  LOW: "[✓]",
  OK: "[✓]",
  PENDING_APPROVAL: "[…]",
  APPROVED: "[✓]",
  REJECTED: "[✕]",
  APPROVE: "[✓]",
  REJECT: "[✕]",
};

const RISK_HEX = {
  CRITICAL: "#ef4444",
  HIGH: "#f97316",
  MEDIUM: "#eab308",
  LOW: "#22c55e",
};

const INR_FORMATTER = new Intl.NumberFormat("en-IN", {
  style: "currency",
  currency: "INR",
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
});

const appState = {
  facilities: [],
  medicines: [],
  riskOverview: null,
  stockouts: [],
  expiryRisks: null,
  proposals: [],
  auditLog: [],
  procurement: null,
  stockoutSort: { key: "days_to_stockout", asc: true },
  stockoutChart: null,
  drawerChart: null,
  sparkCharts: {},
  networkMap: null,
  mapLayerGroup: null,
  pendingDialog: null,
  activeChartPair: { facilityId: "FAC-A", medicineId: "MED-AMOX" },
  activeDrawerPair: null,
  lastFocusedBeforeDrawer: null,
  activeTooltipTrigger: null,
  spotlightProposal: null,
};

/* ---------- DOM & FORMATTING HELPERS ---------- */

function clearNode(node) {
  while (node && node.firstChild) {
    node.removeChild(node.firstChild);
  }
}

function tdText(value, dataLabel = "") {
  const td = document.createElement("td");
  td.textContent = value === null || value === undefined ? "--" : String(value);
  if (dataLabel) td.setAttribute("data-label", dataLabel);
  return td;
}

function makeBadge(label, levelKey) {
  const span = document.createElement("span");
  const cls = levelKey || label;
  span.className = `badge lvl-${cls}`;

  const icon = document.createElement("span");
  icon.setAttribute("aria-hidden", "true");
  icon.textContent = STATUS_ICON[cls] || "[●]";

  const txt = document.createElement("span");
  txt.textContent = label;
  span.appendChild(icon);
  span.appendChild(txt);
  return span;
}

function fmtInr(amount) {
  return INR_FORMATTER.format(Number(amount || 0));
}

function pluralize(count, singular, plural = `${singular}s`) {
  return `${count} ${Number(count) === 1 ? singular : plural}`;
}

function prefersReducedMotion() {
  return Boolean(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
}

function delayMs(ms) {
  return prefersReducedMotion()
    ? Promise.resolve()
    : new Promise((resolve) => window.setTimeout(resolve, ms));
}

function getCssToken(name, fallback) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
}

function setStatus(message) {
  const el = document.getElementById("live-status");
  if (!el) return;
  const span = el.querySelector("span") || el;
  span.textContent = message;
}

function setError(message) {
  const banner = document.getElementById("error-banner");
  const textEl = document.getElementById("error-text");
  if (!banner || !textEl) return;
  textEl.textContent = message || "";
  banner.hidden = !message;
}

function showToast(message) {
  const region = document.getElementById("toast-region");
  if (!region) return;
  const toast = document.createElement("div");
  toast.className = "toast";
  toast.textContent = message;
  region.appendChild(toast);
  window.setTimeout(() => {
    if (toast.parentNode) toast.parentNode.removeChild(toast);
  }, 4200);
}

function updateLastUpdatedBadge() {
  const el = document.getElementById("last-updated-badge");
  if (!el) return;
  const now = new Date();
  const hh = String(now.getHours()).padStart(2, "0");
  const mm = String(now.getMinutes()).padStart(2, "0");
  el.textContent = `Updated ${hh}:${mm}`;
}

function updateAiStatusIndicator(statusObj) {
  const pill = document.getElementById("ai-status-indicator");
  if (!pill || !statusObj) return;
  const geminiActive = Boolean(statusObj.gemini_configured) && statusObj.last_source === "gemini";
  pill.classList.remove("ai-pill-gemini", "ai-pill-rules");
  if (geminiActive) {
    pill.textContent = "Gemini connected";
    pill.classList.add("ai-pill-gemini");
    pill.title = `Gemini model ${statusObj.model || "gemini-2.5-flash"} active`;
  } else {
    const reason = statusObj.last_fallback_reason ? ` (${statusObj.last_fallback_reason})` : "";
    pill.textContent = "Rule-based fallback";
    pill.classList.add("ai-pill-rules");
    pill.title = `Deterministic fallback active${reason}`;
  }
}

async function refreshAiStatusIndicator(fallbackSource) {
  try {
    updateAiStatusIndicator(await fetchJson("/api/ai/status"));
  } catch (_ignored) {
    updateAiStatusIndicator({
      gemini_configured: fallbackSource === "gemini",
      last_source: fallbackSource,
    });
  }
}

async function fetchJson(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const err = await response.json();
      if (err && typeof err.detail === "string") detail = err.detail;
    } catch (_ignored) {
      // preserve HTTP status detail
    }
    throw new Error(detail);
  }
  return response.json();
}

function populateSelect(selectEl, items, labelFn, includeAllLabel = "") {
  if (!selectEl) return;
  const prevValue = selectEl.value;
  clearNode(selectEl);
  if (includeAllLabel) {
    const allOpt = document.createElement("option");
    allOpt.value = "";
    allOpt.textContent = includeAllLabel;
    selectEl.appendChild(allOpt);
  }
  items.forEach((item) => {
    const opt = document.createElement("option");
    opt.value = item.id;
    opt.textContent = labelFn ? labelFn(item) : item.name;
    selectEl.appendChild(opt);
  });
  if (prevValue && Array.from(selectEl.options).some((o) => o.value === prevValue)) {
    selectEl.value = prevValue;
  }
}

function makeMedicineCell(medicineId, medicineName, dataLabel = "Medicine") {
  const td = document.createElement("td");
  if (dataLabel) td.setAttribute("data-label", dataLabel);

  const med = appState.medicines.find((m) => m.id === medicineId);
  const nameSpan = document.createElement("span");
  nameSpan.textContent = medicineName;
  td.appendChild(nameSpan);

  if (med && med.cold_chain) {
    const pill = document.createElement("span");
    pill.className = "med-pill med-pill-cold";
    pill.textContent = "2–8°C";
    pill.title = "Cold-chain controlled storage (2–8°C)";
    td.appendChild(document.createTextNode(" "));
    td.appendChild(pill);
  }
  return td;
}

/* ---------- THEME, SIDEBAR & KEYBOARD FOCUS TRAP ---------- */

function resolveEffectiveTheme() {
  const saved = window.localStorage ? localStorage.getItem("medsupply_theme") : null;
  if (saved === "light" || saved === "dark") return saved;
  return window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
}

function applyTheme(theme, persist = false) {
  document.documentElement.dataset.theme = theme;
  if (persist && window.localStorage) localStorage.setItem("medsupply_theme", theme);

  const labelEl = document.getElementById("theme-toggle-label");
  const iconUse = document.querySelector("#theme-toggle-icon use");
  const btn = document.getElementById("theme-toggle-btn");
  const toDark = theme === "light";
  if (labelEl) labelEl.textContent = toDark ? "Dark" : "Light";
  if (iconUse) iconUse.setAttribute("href", toDark ? "#icon-moon" : "#icon-sun");
  if (btn) btn.setAttribute("aria-label", toDark ? "Switch to dark theme" : "Switch to light theme");

  renderKpiSparklines();
  if (appState.activeChartPair) {
    loadStockoutDetailChart(appState.activeChartPair.facilityId, appState.activeChartPair.medicineId, false);
  }
  const drawer = document.getElementById("pair-drawer");
  if (appState.activeDrawerPair && drawer && !drawer.hidden) {
    openPairDrawer(appState.activeDrawerPair.facilityId, appState.activeDrawerPair.medicineId, null, true);
  }
}

function trapDrawerFocus(event, drawer) {
  const focusable = Array.from(
    drawer.querySelectorAll(
      'a[href], button:not(:disabled), input:not(:disabled), select:not(:disabled), textarea:not(:disabled), [tabindex]:not([tabindex="-1"])'
    )
  ).filter((el) => el.getClientRects().length > 0);
  if (focusable.length === 0) return;

  const first = focusable[0];
  const last = focusable[focusable.length - 1];
  if (event.shiftKey && (document.activeElement === first || !drawer.contains(document.activeElement))) {
    event.preventDefault();
    last.focus();
  } else if (!event.shiftKey && document.activeElement === last) {
    event.preventDefault();
    first.focus();
  }
}

function wireThemeAndSidebar() {
  applyTheme(resolveEffectiveTheme(), false);
  document.getElementById("theme-toggle-btn")?.addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "light" ? "dark" : "light";
    applyTheme(next, true);
    showToast(`Switched to ${next} theme.`);
  });

  const shell = document.getElementById("app-shell");
  const collapseBtn = document.getElementById("sidebar-collapse-btn");
  collapseBtn?.addEventListener("click", () => {
    const collapsed = shell?.classList.toggle("sidebar-collapsed");
    collapseBtn.setAttribute("aria-expanded", String(!collapsed));
    window.setTimeout(() => appState.networkMap?.invalidateSize(), 200);
  });

  const mobileBtn = document.getElementById("mobile-menu-btn");
  const backdrop = document.getElementById("sidebar-backdrop");
  const closeMobileNav = () => {
    shell?.classList.remove("mobile-nav-open");
    if (mobileBtn) mobileBtn.setAttribute("aria-expanded", "false");
    if (backdrop) backdrop.hidden = true;
  };
  mobileBtn?.addEventListener("click", () => {
    const opening = !shell?.classList.contains("mobile-nav-open");
    shell?.classList.toggle("mobile-nav-open", opening);
    mobileBtn.setAttribute("aria-expanded", String(opening));
    if (backdrop) backdrop.hidden = !opening;
  });
  backdrop?.addEventListener("click", closeMobileNav);

  document.addEventListener("keydown", (event) => {
    const drawer = document.getElementById("pair-drawer");
    if (event.key === "Escape") {
      closeMobileNav();
      if (drawer && !drawer.hidden) closePairDrawer();
    } else if (event.key === "Tab" && drawer && !drawer.hidden) {
      trapDrawerFocus(event, drawer);
    }
  });
}

/* ---------- TABS (Keyboard + ARIA) ---------- */

function activateTab(tabButton, moveFocus = false) {
  document.querySelectorAll('[role="tab"]').forEach((btn) => {
    const isTarget = btn === tabButton;
    btn.setAttribute("aria-selected", String(isTarget));
    btn.setAttribute("tabindex", isTarget ? "0" : "-1");
    const panel = document.getElementById(btn.getAttribute("aria-controls") || "");
    if (panel) panel.hidden = !isTarget;
  });

  const shell = document.getElementById("app-shell");
  if (shell?.classList.contains("mobile-nav-open")) {
    shell.classList.remove("mobile-nav-open");
    document.getElementById("mobile-menu-btn")?.setAttribute("aria-expanded", "false");
    const backdrop = document.getElementById("sidebar-backdrop");
    if (backdrop) backdrop.hidden = true;
  }

  if (moveFocus) tabButton.focus();
  const label = tabButton.querySelector(".tab-label")?.textContent.trim() || tabButton.textContent.trim();
  setStatus(`Viewing ${label}.`);

  if (tabButton.id === "tab-overview" && appState.networkMap) {
    window.setTimeout(() => appState.networkMap.invalidateSize(), 120);
  } else if (!moveFocus) {
    window.scrollTo({ top: 0, behavior: prefersReducedMotion() ? "auto" : "smooth" });
  }
}

function wireTabs() {
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  tabs.forEach((tab, idx) => {
    tab.addEventListener("click", () => activateTab(tab, false));
    tab.addEventListener("keydown", (event) => {
      const nextByKey = {
        ArrowRight: (idx + 1) % tabs.length,
        ArrowDown: (idx + 1) % tabs.length,
        ArrowLeft: (idx - 1 + tabs.length) % tabs.length,
        ArrowUp: (idx - 1 + tabs.length) % tabs.length,
        Home: 0,
        End: tabs.length - 1,
      };
      if (event.key in nextByKey) {
        event.preventDefault();
        activateTab(tabs[nextByKey[event.key]], true);
      }
    });
  });
}

/* ---------- OVERVIEW KPIS, SPARKLINES & IMPACT ---------- */

function renderSingleSparkline(canvasId, values, colorToken) {
  if (typeof Chart === "undefined") return;
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  appState.sparkCharts[canvasId]?.destroy();

  const strokeColor = getCssToken(colorToken, "#2dd4bf");
  appState.sparkCharts[canvasId] = new Chart(canvas, {
    type: "line",
    data: {
      labels: values.map((_, i) => String(i + 1)),
      datasets: [
        {
          data: values,
          borderColor: strokeColor,
          backgroundColor: strokeColor,
          borderWidth: 2,
          pointRadius: 0,
          tension: 0.35,
          fill: false,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      plugins: { legend: { display: false }, tooltip: { enabled: false } },
      scales: { x: { display: false }, y: { display: false, beginAtZero: true } },
    },
  });
}

function renderKpiSparklines() {
  if (!appState.facilities.length || !appState.stockouts.length) return;
  const facIds = appState.facilities.map((f) => f.id);

  renderSingleSparkline(
    "spark-critical",
    facIds.map((fid) => appState.stockouts.filter((s) => s.facility_id === fid && s.status === "CRITICAL").length),
    "--crit-bd"
  );
  if (appState.expiryRisks) {
    renderSingleSparkline(
      "spark-expiry",
      facIds.map((fid) => appState.expiryRisks.risks.filter((r) => r.facility_id === fid).reduce((a, r) => a + r.projected_waste_units, 0)),
      "--high-bd"
    );
    renderSingleSparkline(
      "spark-waste",
      facIds.map((fid) => appState.expiryRisks.risks.filter((r) => r.facility_id === fid).reduce((a, r) => a + r.avoidable_waste_value, 0)),
      "--low-bd"
    );
  }
  renderSingleSparkline(
    "spark-transfers",
    facIds.map((fid) => appState.proposals.filter((p) => p.to_facility_id === fid).length),
    "--primary"
  );
}

function renderOverviewKpis() {
  const critCount = appState.stockouts.filter((s) => s.status === "CRITICAL").length;
  const warnCount = appState.stockouts.filter((s) => s.status === "WARNING").length;
  document.getElementById("kpi-critical").textContent = String(critCount);
  document.getElementById("kpi-warning").textContent = `Warning: ${warnCount}`;

  if (appState.expiryRisks) {
    const s = appState.expiryRisks.summary;
    document.getElementById("kpi-expiry-units").textContent = s.total_projected_waste_units.toLocaleString("en-IN");
    document.getElementById("kpi-expiry-batches").textContent = `High-risk batches: ${s.high_risk_count}`;
    document.getElementById("kpi-avoidable-value").textContent = fmtInr(s.total_avoidable_waste_value);
    document.getElementById("kpi-total-waste").textContent = `Total waste: ${fmtInr(s.total_projected_waste_value)}`;
    document.getElementById("impact-waste-avoided").textContent = fmtInr(s.total_avoidable_waste_value);
    document.getElementById("impact-avoidance-rate").textContent = `Mitigation rate: ${s.avoidance_rate_pct}%`;
  }

  const pendingCount = appState.proposals.filter((p) => p.status === "PENDING_APPROVAL").length;
  const approvedCount = appState.proposals.filter((p) => p.status === "APPROVED").length;
  document.getElementById("kpi-pending-transfers").textContent = String(pendingCount);
  if (appState.procurement) {
    document.getElementById("kpi-proc-orders").textContent = `Fallback POs: ${appState.procurement.total_recommendations}`;
  }

  const activeProps = appState.proposals.filter((p) => p.status !== "REJECTED");
  const daysPrevented = activeProps.reduce((sum, p) => sum + Number(p.shortage_days_averted || 0), 0);
  const unitsScheduled = activeProps.reduce((sum, p) => sum + Number(p.qty || 0), 0);
  const costPreserved = activeProps.reduce((sum, p) => sum + Number(p.cost_saved || 0), 0);

  document.getElementById("impact-days-prevented").textContent = pluralize(daysPrevented, "day");
  document.getElementById("impact-transfers-ratio").textContent = `${appState.proposals.length} / ${approvedCount}`;
  document.getElementById("impact-units-moved").textContent = `${pluralize(unitsScheduled, "unit")} scheduled`;
  document.getElementById("impact-cost-saved").textContent = fmtInr(costPreserved);
  renderKpiSparklines();
}

/* ---------- BRIEF SPOTLIGHT (A/B/C) & ANIMATED 5-STEP STEPPER ---------- */

function renderBriefMatrix() {
  const tbody = document.getElementById("brief-matrix-body");
  clearNode(tbody);
  const briefSpecs = [
    { brief: "Medicine X", id: "MED-AMOX", name: "Amoxicillin 500mg" },
    { brief: "Medicine Y", id: "MED-ORS", name: "ORS Sachets" },
    { brief: "Medicine Z", id: "MED-ARTL", name: "Artemether-Lumefantrine" },
  ];
  const stockLookup = new Map(appState.stockouts.map((s) => [`${s.facility_id}:${s.medicine_id}`, s.stock_on_hand]));

  briefSpecs.forEach((spec) => {
    const tr = document.createElement("tr");
    tr.appendChild(tdText(spec.brief, "Brief SKU"));
    tr.appendChild(tdText(`${spec.name} (${spec.id})`, "Medicine"));
    tr.appendChild(tdText(stockLookup.get(`FAC-A:${spec.id}`) ?? "--", "Facility A"));
    tr.appendChild(tdText(stockLookup.get(`FAC-B:${spec.id}`) ?? "--", "Facility B"));
    tr.appendChild(tdText(stockLookup.get(`FAC-C:${spec.id}`) ?? "--", "Facility C"));
    tbody.appendChild(tr);
  });
}

function setStepperStage(stageNum, isFinalDone = false) {
  for (let i = 1; i <= 5; i += 1) {
    const pill = document.getElementById(`step-pill-${i}`);
    const li = document.getElementById(`wt-li-${i}`);
    if (pill) {
      pill.classList.remove("is-active", "is-done");
      if (isFinalDone || i < stageNum) pill.classList.add("is-done");
      else if (i === stageNum) pill.classList.add("is-active");
    }
    li?.classList.toggle("step-active", !isFinalDone && i === stageNum);
  }
}

async function renderWalkthroughStages(statusEl) {
  setStepperStage(1);
  statusEl.textContent = "Step 1/5: Predicting stockout horizon for Facility A (Amoxicillin)...";
  const predDetail = await fetchJson("/api/predictions/FAC-A/MED-AMOX");
  const so = predDetail.stockout;
  document.getElementById("wt-step-prediction").textContent =
    `Status ${so.status}: ${so.stock_on_hand} capsules on hand, ${so.avg_daily_forecast}/day forecast → stockout in ${pluralize(so.days_to_stockout, "day")} (${so.stockout_date || "N/A"}).`;
  await delayMs(200);

  setStepperStage(2);
  statusEl.textContent = "Step 2/5: Evaluating FEFO expiry exposure at donor Facility B...";
  const expiryData = await fetchJson("/api/expiry/risks");
  const bRisk = expiryData.risks.find(
    (r) => r.facility_id === "FAC-B" && r.medicine_id === "MED-AMOX" && r.projected_waste_units > 0
  );
  document.getElementById("wt-step-expiry").textContent = bRisk
    ? `Lot ${bRisk.batch_id} at Facility B (${pluralize(bRisk.qty, "unit")}, ${bRisk.days_to_expiry}d left) faces ${pluralize(bRisk.projected_waste_units, "unit")} projected waste (${fmtInr(bRisk.waste_value)}, ${bRisk.risk_level} risk).`
    : "No expiring donor batch currently flagged.";
  await delayMs(200);

  setStepperStage(3);
  statusEl.textContent = "Step 3/5: Ranking inter-facility redistribution proposal...";
  const proposals = await fetchJson("/api/redistribution/proposals");
  const prop = proposals.find(
    (p) => p.medicine_id === "MED-AMOX" && p.from_facility_id === "FAC-B" && p.to_facility_id === "FAC-A"
  );
  appState.spotlightProposal = prop || null;
  document.getElementById("wt-step-transfer").textContent = prop
    ? `${prop.id}: Transfer ${pluralize(prop.qty, "unit")} B → A (${prop.transit_days}d transit, averts ${pluralize(prop.shortage_days_averted, "shortage day")}, avoids ${pluralize(prop.waste_units_avoided, "waste unit")}, saves ${fmtInr(prop.cost_saved)}, impact score ${prop.impact_score}, status ${prop.status}).`
    : "No matching B → A transfer proposal found.";
  await delayMs(200);
  return prop;
}

async function runBriefAnalysisWalkthrough() {
  const btn = document.getElementById("run-brief-analysis-btn");
  const statusEl = document.getElementById("walkthrough-status");
  document.getElementById("brief-walkthrough").hidden = false;
  btn.disabled = true;
  setError("");

  try {
    const prop = await renderWalkthroughStages(statusEl);
    setStepperStage(4);
    statusEl.textContent = "Step 4/5: Generating grounded AI explanation...";
    const aiResp = await fetchJson("/api/ai/explain/FAC-A/MED-AMOX");
    document.getElementById("wt-step-explain").textContent = aiResp.summary;

    const badge = document.getElementById("wt-source-badge");
    badge.textContent = aiResp.source === "gemini" ? "Gemini" : "Rule-based";
    badge.hidden = false;
    document.getElementById("wt-facts-pre").textContent = JSON.stringify(aiResp.facts_used || {}, null, 2);
    document.getElementById("wt-facts-details").hidden = false;
    await delayMs(200);

    const pending = Boolean(prop && prop.status === "PENDING_APPROVAL");
    setStepperStage(5, !pending);
    document.getElementById("wt-approval-actions").hidden = !pending;
    document.getElementById("wt-step-approve").textContent = pending
      ? `${prop.id} awaits pharmacist approval to move ${pluralize(prop.qty, "unit")} from Facility B to Facility A.`
      : prop
        ? `${prop.id} status is ${prop.status}${prop.reviewed_by ? ` (by ${prop.reviewed_by})` : ""}.`
        : "No pending transfer requires approval.";

    await refreshAiStatusIndicator(aiResp.source);
    statusEl.textContent = "Walkthrough complete.";
    setStatus("Brief A/B/C AI analysis walkthrough completed.");
  } catch (err) {
    statusEl.textContent = "Walkthrough failed.";
    setError(`Walkthrough error: ${err.message}`);
  } finally {
    btn.disabled = false;
  }
}

/* ---------- HEATMAP, TOOLTIP & DRILL-DOWN SIDE DRAWER ---------- */

function showHeatmapTooltip(targetBtn, item) {
  const tip = document.getElementById("heatmap-tooltip");
  if (!tip || !item) return;
  if (appState.activeTooltipTrigger && appState.activeTooltipTrigger !== targetBtn) {
    appState.activeTooltipTrigger.removeAttribute("aria-describedby");
  }
  appState.activeTooltipTrigger = targetBtn;
  targetBtn.setAttribute("aria-describedby", "heatmap-tooltip");
  clearNode(tip);

  const title = document.createElement("strong");
  title.textContent = `${item.facility_id} · ${item.medicine_name}`;
  const line1 = document.createElement("div");
  const dStr = item.days_to_stockout === null ? ">30d" : pluralize(item.days_to_stockout, "day");
  line1.textContent = `Stock: ${item.stock_on_hand} · Stockout: ${dStr} · Risk: ${item.risk_level} (${item.risk_score}/100)`;
  const line2 = document.createElement("div");
  const driver = item.top_drivers?.[0]?.detail || "Balanced inventory";
  line2.textContent = `Top driver: ${driver}`;

  tip.appendChild(title);
  tip.appendChild(line1);
  tip.appendChild(line2);
  tip.hidden = false;

  const rect = targetBtn.getBoundingClientRect();
  tip.style.top = `${Math.max(8, rect.top - tip.offsetHeight - 8)}px`;
  tip.style.left = `${Math.min(window.innerWidth - tip.offsetWidth - 12, Math.max(8, rect.left))}px`;
}

function hideHeatmapTooltip() {
  if (appState.activeTooltipTrigger) {
    appState.activeTooltipTrigger.removeAttribute("aria-describedby");
    appState.activeTooltipTrigger = null;
  }
  const tip = document.getElementById("heatmap-tooltip");
  if (tip) tip.hidden = true;
}

function renderRiskHeatmap() {
  if (!appState.riskOverview) return;
  const head = document.getElementById("heatmap-head");
  const body = document.getElementById("heatmap-body");
  clearNode(head);
  clearNode(body);

  const headerRow = document.createElement("tr");
  const cornerTh = document.createElement("th");
  cornerTh.scope = "col";
  cornerTh.textContent = "Facility";
  headerRow.appendChild(cornerTh);

  appState.medicines.forEach((med) => {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = med.id.replace("MED-", "");
    th.title = med.name;
    headerRow.appendChild(th);
  });
  head.appendChild(headerRow);

  const byPair = new Map(appState.riskOverview.items.map((item) => [`${item.facility_id}:${item.medicine_id}`, item]));
  appState.facilities.forEach((fac) => {
    const tr = document.createElement("tr");
    const rowTh = document.createElement("th");
    rowTh.scope = "row";
    rowTh.textContent = `${fac.id} (${fac.type})`;
    tr.appendChild(rowTh);

    appState.medicines.forEach((med) => {
      const td = document.createElement("td");
      const item = byPair.get(`${fac.id}:${med.id}`);
      if (item) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = `heatmap-cell-btn lvl-${item.risk_level}`;
        btn.textContent = `${LEVEL_SHORT[item.risk_level] || item.risk_level.slice(0, 4)} ${Math.round(item.risk_score)}`;
        btn.setAttribute(
          "aria-label",
          `${fac.name}, ${med.name}: risk ${item.risk_level} score ${item.risk_score}. Open forecast and AI explanation drawer.`
        );
        btn.addEventListener("mouseenter", () => showHeatmapTooltip(btn, item));
        btn.addEventListener("mouseleave", hideHeatmapTooltip);
        btn.addEventListener("focus", () => showHeatmapTooltip(btn, item));
        btn.addEventListener("blur", hideHeatmapTooltip);
        btn.addEventListener("click", () => {
          hideHeatmapTooltip();
          openPairDrawer(fac.id, med.id, btn);
        });
        td.appendChild(btn);
      } else {
        td.textContent = "--";
      }
      tr.appendChild(td);
    });
    body.appendChild(tr);
  });
}

function populateDrawerExplanation(detail, aiResp) {
  const so = detail.stockout;
  document.getElementById("drawer-title").textContent = detail.facility.name;
  document.getElementById("drawer-subtitle").textContent = `${detail.medicine.name} (${detail.medicine.id}) · Status ${so.status}`;
  document.getElementById("drawer-on-hand").textContent = String(so.stock_on_hand);
  document.getElementById("drawer-days").textContent = so.days_to_stockout === null ? ">30d" : pluralize(so.days_to_stockout, "day");
  document.getElementById("drawer-wape").textContent = `${detail.forecast.backtest_wape}%`;

  renderForecastChartIntoCanvas("drawer-chart", "drawerChart", "drawer-chart-sr-body", detail, true);

  document.getElementById("drawer-ai-skeleton").hidden = true;
  const badge = document.getElementById("drawer-ai-badge");
  badge.textContent = aiResp.source === "gemini" ? "Gemini" : "Rule-based";
  badge.hidden = false;
  document.getElementById("drawer-ai-summary").textContent = aiResp.summary;

  const whyUl = document.getElementById("drawer-ai-why");
  clearNode(whyUl);
  aiResp.why_shortage_may_occur.forEach((txt) => {
    const li = document.createElement("li");
    li.textContent = txt;
    whyUl.appendChild(li);
  });

  const actUl = document.getElementById("drawer-ai-actions");
  clearNode(actUl);
  aiResp.recommended_actions.forEach((act) => {
    const li = document.createElement("li");
    li.textContent = `${act.action} (${act.owner})`;
    actUl.appendChild(li);
  });
}

async function openPairDrawer(facilityId, medicineId, triggerEl = null, isThemeRefresh = false) {
  const drawer = document.getElementById("pair-drawer");
  const backdrop = document.getElementById("drawer-backdrop");
  if (!drawer || !backdrop) return;

  if (!isThemeRefresh) appState.lastFocusedBeforeDrawer = triggerEl || document.activeElement;
  appState.activeDrawerPair = { facilityId, medicineId };
  drawer.hidden = false;
  backdrop.hidden = false;

  document.getElementById("drawer-title").textContent = `${facilityId} × ${medicineId}`;
  document.getElementById("drawer-subtitle").textContent = "Loading forecast and AI explanation...";
  document.getElementById("drawer-ai-skeleton").hidden = false;
  document.getElementById("drawer-ai-summary").textContent = "";
  clearNode(document.getElementById("drawer-ai-why"));
  clearNode(document.getElementById("drawer-ai-actions"));
  document.getElementById("drawer-ai-badge").hidden = true;
  if (!isThemeRefresh) document.getElementById("drawer-close-btn").focus();

  try {
    const [detail, aiResp] = await Promise.all([
      fetchJson(`/api/predictions/${encodeURIComponent(facilityId)}/${encodeURIComponent(medicineId)}`),
      fetchJson(`/api/ai/explain/${encodeURIComponent(facilityId)}/${encodeURIComponent(medicineId)}`),
    ]);
    populateDrawerExplanation(detail, aiResp);
  } catch (err) {
    document.getElementById("drawer-ai-skeleton").hidden = true;
    document.getElementById("drawer-ai-summary").textContent = `Could not load drawer details: ${err.message}`;
  }
}

function closePairDrawer() {
  const drawer = document.getElementById("pair-drawer");
  const backdrop = document.getElementById("drawer-backdrop");
  if (drawer) drawer.hidden = true;
  if (backdrop) backdrop.hidden = true;
  appState.activeDrawerPair = null;
  if (appState.lastFocusedBeforeDrawer && typeof appState.lastFocusedBeforeDrawer.focus === "function") {
    appState.lastFocusedBeforeDrawer.focus();
  }
}

/* ---------- NETWORK MAP (LEAFLET + OSM + SR LIST) ---------- */

function computeArrowheadTriangle(fromLatLng, toLatLng) {
  const [lat1, lon1] = fromLatLng;
  const [lat2, lon2] = toLatLng;
  const angle = Math.atan2(lon2 - lon1, lat2 - lat1);
  const tipLat = lat1 + (lat2 - lat1) * 0.65;
  const tipLon = lon1 + (lon2 - lon1) * 0.65;
  const arrowLen = 0.045;
  const spread = 0.52;
  return [
    [tipLat, tipLon],
    [tipLat - arrowLen * Math.cos(angle - spread), tipLon - arrowLen * Math.sin(angle - spread)],
    [tipLat - arrowLen * Math.cos(angle + spread), tipLon - arrowLen * Math.sin(angle + spread)],
  ];
}

function renderMapSrLists(peakRiskByFacility, activeTransfers) {
  const srFacilities = document.getElementById("map-sr-facilities");
  const srTransfers = document.getElementById("map-sr-transfers");
  clearNode(srFacilities);
  clearNode(srTransfers);

  appState.facilities.forEach((fac) => {
    const peak = peakRiskByFacility.get(fac.id);
    const li = document.createElement("li");
    li.textContent =
      `${fac.id} (${fac.name}, ${fac.city}, ${fac.type}) — Peak risk: ${peak ? peak.risk_level : "LOW"} ` +
      `(score ${peak ? peak.risk_score : 0}${peak ? `, ${peak.medicine_name}` : ""}) at lat ${fac.lat}, lon ${fac.lon}.`;
    srFacilities.appendChild(li);
  });

  if (activeTransfers.length === 0) {
    const li = document.createElement("li");
    li.textContent = "No active or pending transfer routes.";
    srTransfers.appendChild(li);
    return;
  }
  activeTransfers.forEach((p) => {
    const li = document.createElement("li");
    li.textContent = `${p.id} [${p.status}]: ${p.from_facility_name} → ${p.to_facility_name}, ${pluralize(p.qty, "unit")} of ${p.medicine_name} (${p.transit_days}d transit, ${p.distance_km} km).`;
    srTransfers.appendChild(li);
  });
}

function renderFacilityMapMarkers(peakRiskByFacility) {
  const boundsCoords = [];
  appState.facilities.forEach((fac) => {
    const peak = peakRiskByFacility.get(fac.id);
    const level = peak ? peak.risk_level : "LOW";
    const score = peak ? Math.round(peak.risk_score) : 0;
    boundsCoords.push([fac.lat, fac.lon]);

    const marker = L.circleMarker([fac.lat, fac.lon], {
      radius: 10, color: "#0f172a", weight: 2,
      fillColor: RISK_HEX[level] || RISK_HEX.LOW, fillOpacity: 0.92,
    });
    const labelEl = document.createElement("span");
    labelEl.textContent = `${fac.id} · ${LEVEL_SHORT[level] || level} (${score})`;
    marker.bindTooltip(labelEl, { permanent: true, direction: "top", offset: [0, -8], className: "map-facility-label" });

    const popupEl = document.createElement("div");
    const titleEl = document.createElement("strong");
    titleEl.textContent = fac.name;
    const infoEl = document.createElement("p");
    infoEl.textContent = `${fac.city} (${fac.type}) · Peak risk ${level} (${score}/100)`;
    popupEl.appendChild(titleEl);
    popupEl.appendChild(infoEl);
    marker.bindPopup(popupEl);
    marker.addTo(appState.mapLayerGroup);
  });
  return boundsCoords;
}

function renderTransferMapPolylines(activeTransfers, facilityById) {
  activeTransfers.forEach((p) => {
    const src = facilityById.get(p.from_facility_id);
    const dst = facilityById.get(p.to_facility_id);
    if (!src || !dst) return;

    const lineColor = p.status === "APPROVED" ? "#22c55e" : "#2dd4bf";
    const routeCoords = [[src.lat, src.lon], [dst.lat, dst.lon]];
    const line = L.polyline(routeCoords, {
      color: lineColor, weight: 3, dashArray: p.status === "APPROVED" ? null : "6 5", opacity: 0.88,
    });
    const tipEl = document.createElement("span");
    tipEl.textContent = `${p.id}: ${p.qty} ${p.medicine_id} (${p.from_facility_id} → ${p.to_facility_id})`;
    line.bindTooltip(tipEl);
    line.addTo(appState.mapLayerGroup);

    L.polygon(computeArrowheadTriangle(routeCoords[0], routeCoords[1]), {
      color: lineColor, fillColor: lineColor, fillOpacity: 0.95, weight: 1,
    }).addTo(appState.mapLayerGroup);
  });
}

function renderNetworkMap() {
  const peakRiskByFacility = new Map();
  appState.riskOverview?.items.forEach((item) => {
    const prev = peakRiskByFacility.get(item.facility_id);
    if (!prev || item.risk_score > prev.risk_score) peakRiskByFacility.set(item.facility_id, item);
  });

  const activeTransfers = appState.proposals.filter((p) => p.status === "PENDING_APPROVAL" || p.status === "APPROVED");
  renderMapSrLists(peakRiskByFacility, activeTransfers);

  const mapEl = document.getElementById("network-map");
  if (!mapEl || typeof L === "undefined") return;
  if (!appState.networkMap) {
    appState.networkMap = L.map(mapEl, { scrollWheelZoom: false });
    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 18, attribution: "&copy; OpenStreetMap contributors",
    }).addTo(appState.networkMap);
    appState.mapLayerGroup = L.layerGroup().addTo(appState.networkMap);
  } else {
    appState.mapLayerGroup.clearLayers();
  }

  const facilityById = new Map(appState.facilities.map((fac) => [fac.id, fac]));
  const boundsCoords = renderFacilityMapMarkers(peakRiskByFacility);
  renderTransferMapPolylines(activeTransfers, facilityById);
  if (boundsCoords.length > 0) appState.networkMap.fitBounds(boundsCoords, { padding: [36, 36] });
}

/* ---------- SHARED FORECAST CHART RENDERER ---------- */

function populateChartSrTable(srBodyId, histTail, forecastPts, compact) {
  const srBody = document.getElementById(srBodyId);
  if (!srBody) return;
  clearNode(srBody);

  if (!compact) {
    histTail.forEach((h) => {
      const tr = document.createElement("tr");
      [h.date, "Historical", h.qty, "--", "--"].forEach((val) => tr.appendChild(tdText(val)));
      srBody.appendChild(tr);
    });
  }
  forecastPts.forEach((f) => {
    const tr = document.createElement("tr");
    const cols = compact
      ? [f.date, f.point_forecast, f.lower_80, f.upper_80]
      : [f.date, "Forecast", f.point_forecast, f.lower_80, f.upper_80];
    cols.forEach((val) => tr.appendChild(tdText(val)));
    srBody.appendChild(tr);
  });
}

function renderForecastChartIntoCanvas(canvasId, stateKey, srBodyId, detail, compact = false) {
  const histTail = detail.history.slice(compact ? -21 : -45);
  const forecastPts = detail.forecast.daily_points;
  populateChartSrTable(srBodyId, histTail, forecastPts, compact);

  if (typeof Chart === "undefined") return;
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  appState[stateKey]?.destroy();

  const labels = [...histTail.map((h) => h.date), ...forecastPts.map((f) => f.date)];
  const maxVal = Math.max(10, ...histTail.map((h) => h.qty), ...forecastPts.map((f) => f.upper_80));
  const todayDate = histTail.length > 0 ? histTail[histTail.length - 1].date : null;
  const textColor = getCssToken("--text", "#f1f5f9");
  const gridColor = getCssToken("--chart-grid", "rgba(203, 213, 225, 0.18)");
  const bandBorder = getCssToken("--chart-band-border", "rgba(251, 146, 60, 0.55)");

  appState[stateKey] = new Chart(canvas, {
    type: "line",
    data: {
      labels,
      datasets: [
        { label: "Historical Demand", data: [...histTail.map((h) => h.qty), ...forecastPts.map(() => null)], borderColor: getCssToken("--chart-hist", "#38bdf8"), tension: 0.2, pointRadius: compact ? 1 : 2 },
        { label: "Upper 80% Band", data: [...histTail.map(() => null), ...forecastPts.map((f) => f.upper_80)], borderColor: bandBorder, backgroundColor: getCssToken("--chart-band-bg", "rgba(251, 146, 60, 0.18)"), fill: "+1", pointRadius: 0 },
        { label: "Lower 80% Band", data: [...histTail.map(() => null), ...forecastPts.map((f) => f.lower_80)], borderColor: bandBorder, fill: false, pointRadius: 0 },
        { label: "Point Forecast", data: [...histTail.map(() => null), ...forecastPts.map((f) => f.point_forecast)], borderColor: getCssToken("--chart-forecast", "#fb923c"), borderDash: [5, 4], tension: 0.2, pointRadius: compact ? 1 : 2 },
        { label: "Today", data: labels.map((l) => (todayDate && l === todayDate ? maxVal : null)), type: "bar", backgroundColor: getCssToken("--chart-today", "#2dd4bf"), barThickness: 3 },
        { label: "Projected Stockout Day", data: labels.map((l) => (detail.stockout.stockout_date && l === detail.stockout.stockout_date ? maxVal : null)), type: "bar", backgroundColor: getCssToken("--chart-stockout", "#f87171"), barThickness: 4 },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: textColor } } },
      scales: {
        x: { ticks: { color: textColor, maxTicksLimit: compact ? 8 : 14 }, grid: { color: gridColor } },
        y: { beginAtZero: true, ticks: { color: textColor }, grid: { color: gridColor } },
      },
    },
  });
}

/* ---------- STOCKOUTS TAB & FILTERING ---------- */

function renderEmptyRow(tbody, colSpan, message) {
  const tr = document.createElement("tr");
  const td = document.createElement("td");
  td.colSpan = colSpan;
  const empty = document.createElement("div");
  empty.className = "empty-state";
  empty.textContent = message;
  td.appendChild(empty);
  tr.appendChild(td);
  tbody.appendChild(tr);
}

function renderStockoutsTable() {
  const tbody = document.getElementById("stockouts-table-body");
  clearNode(tbody);

  const fFac = document.getElementById("filter-stockout-facility")?.value || "";
  const fMed = document.getElementById("filter-stockout-medicine")?.value || "";
  const fStatus = document.getElementById("filter-stockout-status")?.value || "";
  const fSearch = (document.getElementById("filter-stockout-search")?.value || "").trim().toLowerCase();

  const filtered = appState.stockouts.filter((item) => {
    if ((fFac && item.facility_id !== fFac) || (fMed && item.medicine_id !== fMed) || (fStatus && item.status !== fStatus)) return false;
    return !fSearch || `${item.facility_name} ${item.medicine_name} ${item.facility_id} ${item.medicine_id}`.toLowerCase().includes(fSearch);
  });

  const { key, asc } = appState.stockoutSort;
  const rows = [...filtered].sort((a, b) => {
    let va = key === "days_to_stockout" && a[key] === null ? 9999 : a[key];
    let vb = key === "days_to_stockout" && b[key] === null ? 9999 : b[key];
    if (typeof va === "string" && typeof vb === "string") return asc ? va.localeCompare(vb) : vb.localeCompare(va);
    return asc ? Number(va) - Number(vb) : Number(vb) - Number(va);
  });

  document.getElementById("stockout-count-label").textContent = `${rows.length} pairs`;
  if (rows.length === 0) return renderEmptyRow(tbody, 9, "No stockout records match the selected filters.");

  rows.forEach((item) => {
    const tr = document.createElement("tr");
    tr.appendChild(tdText(item.facility_name, "Facility"));
    tr.appendChild(makeMedicineCell(item.medicine_id, item.medicine_name, "Medicine"));
    tr.appendChild(tdText(item.stock_on_hand, "On Hand"));
    tr.appendChild(tdText(item.in_transit_qty, "In Transit"));
    tr.appendChild(tdText(`${item.avg_daily_forecast}/day`, "Daily Forecast"));
    tr.appendChild(tdText(item.days_to_stockout === null ? ">30d" : `${item.days_to_stockout}d`, "Days to Stockout"));
    tr.appendChild(tdText(`${Math.round(item.probability_within_lead_time * 100)}%`, "Lead-Time Risk"));

    const statusTd = document.createElement("td");
    statusTd.setAttribute("data-label", "Status");
    statusTd.appendChild(makeBadge(item.status, item.status));
    tr.appendChild(statusTd);

    const btnTd = document.createElement("td");
    btnTd.setAttribute("data-label", "Chart");
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn btn-secondary btn-sm";
    btn.textContent = "View Chart";
    btn.addEventListener("click", () => {
      document.getElementById("stockout-facility-select").value = item.facility_id;
      document.getElementById("stockout-medicine-select").value = item.medicine_id;
      loadStockoutDetailChart(item.facility_id, item.medicine_id);
    });
    btnTd.appendChild(btn);
    tr.appendChild(btnTd);
    tbody.appendChild(tr);
  });
}

function wireStockoutSorting() {
  const buttons = Array.from(document.querySelectorAll(".sort-btn"));
  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.getAttribute("data-sort-key");
      appState.stockoutSort.asc = appState.stockoutSort.key === key ? !appState.stockoutSort.asc : true;
      appState.stockoutSort.key = key;
      buttons.forEach((b) => {
        const th = b.closest("th");
        if (th) th.setAttribute("aria-sort", b === btn ? (appState.stockoutSort.asc ? "ascending" : "descending") : "none");
      });
      renderStockoutsTable();
    });
  });
}

async function loadStockoutDetailChart(facilityId, medicineId, showLoading = true) {
  appState.activeChartPair = { facilityId, medicineId };
  const summaryEl = document.getElementById("stockout-detail-summary");
  if (showLoading) summaryEl.textContent = `Loading forecast for ${facilityId} / ${medicineId}...`;

  try {
    setError("");
    const detail = await fetchJson(`/api/predictions/${encodeURIComponent(facilityId)}/${encodeURIComponent(medicineId)}`);
    const so = detail.stockout;
    const daysTxt = so.days_to_stockout === null ? ">30 days" : `${pluralize(so.days_to_stockout, "day")} (${so.stockout_date})`;
    const gapTxt = so.stockout_gap_days > 0 ? `, Pre-arrival gap: ${pluralize(so.stockout_gap_days, "day")}` : "";
    summaryEl.textContent =
      `${detail.facility.name} · ${detail.medicine.name} — On hand: ${so.stock_on_hand}, In transit: ${so.in_transit_qty}, ` +
      `Stockout: ${daysTxt}${gapTxt}, Status: ${so.status}, Forecast error (WAPE): ${detail.forecast.backtest_wape}% (MAE: ${detail.forecast.backtest_mae}).`;
    renderForecastChartIntoCanvas("stockout-chart", "stockoutChart", "stockout-chart-sr-body", detail, false);
  } catch (err) {
    setError(`Failed to load forecast detail: ${err.message}`);
  }
}

/* ---------- EXPIRY TAB ---------- */

function renderExpiryTab() {
  if (!appState.expiryRisks) return;
  const s = appState.expiryRisks.summary;
  document.getElementById("exp-total-batches").textContent = String(s.total_batches_evaluated);
  document.getElementById("exp-high-count").textContent = String(s.high_risk_count);
  document.getElementById("exp-total-value").textContent = fmtInr(s.total_projected_waste_value);
  document.getElementById("exp-avoidable-value").textContent = fmtInr(s.total_avoidable_waste_value);

  const fFac = document.getElementById("filter-expiry-facility")?.value || "";
  const fMed = document.getElementById("filter-expiry-medicine")?.value || "";
  const fRisk = document.getElementById("filter-expiry-risk")?.value || "";
  const fSearch = (document.getElementById("filter-expiry-search")?.value || "").trim().toLowerCase();

  const rows = appState.expiryRisks.risks.filter((r) => {
    if ((fFac && r.facility_id !== fFac) || (fMed && r.medicine_id !== fMed) || (fRisk && r.risk_level !== fRisk)) return false;
    return !fSearch || `${r.batch_id} ${r.facility_name} ${r.medicine_name} ${r.action_rationale}`.toLowerCase().includes(fSearch);
  });

  const countLbl = document.getElementById("expiry-count-label");
  if (countLbl) countLbl.textContent = `${rows.length} batches`;

  const tbody = document.getElementById("expiry-table-body");
  clearNode(tbody);
  if (rows.length === 0) return renderEmptyRow(tbody, 9, "No expiry batches match the selected filters.");

  rows.slice(0, 60).forEach((r) => {
    const tr = document.createElement("tr");
    tr.appendChild(tdText(r.batch_id, "Batch ID"));
    tr.appendChild(tdText(r.facility_name, "Facility"));
    tr.appendChild(makeMedicineCell(r.medicine_id, r.medicine_name, "Medicine"));
    tr.appendChild(tdText(r.qty, "Qty"));
    tr.appendChild(tdText(`${r.days_to_expiry}d (${r.expiry_date})`, "Days to Expiry"));
    tr.appendChild(tdText(r.projected_waste_units, "Projected Waste"));
    tr.appendChild(tdText(fmtInr(r.waste_value), "Waste Value"));
    const riskTd = document.createElement("td");
    riskTd.setAttribute("data-label", "Risk Level");
    riskTd.appendChild(makeBadge(r.risk_level, r.risk_level));
    tr.appendChild(riskTd);
    tr.appendChild(tdText(`${r.recommended_action}: ${r.action_rationale}`, "Recommended Action"));
    tbody.appendChild(tr);
  });
}

/* ---------- REDISTRIBUTION TAB & DIALOG ---------- */

function openDecisionDialog(proposal, actionType) {
  appState.pendingDialog = { proposalId: proposal.id, actionType };
  document.getElementById("dialog-title").textContent =
    actionType === "approve" ? `Approve ${proposal.id}` : `Reject ${proposal.id}`;
  document.getElementById("dialog-subtitle").textContent =
    `${proposal.medicine_name}: ${pluralize(proposal.qty, "unit")} (${proposal.from_facility_name} → ${proposal.to_facility_name})`;
  document.getElementById("decision-approver").value = "";
  document.getElementById("decision-reason").value = "";
  document.getElementById("decision-dialog").showModal();
}

function buildProposalCard(prop) {
  const card = document.createElement("article");
  card.className = "proposal-card";

  const head = document.createElement("div");
  head.className = "proposal-card-head";
  const title = document.createElement("h3");
  title.textContent = `${prop.id}: ${prop.medicine_name}`;
  head.appendChild(title);
  head.appendChild(makeBadge(prop.status, prop.status));
  card.appendChild(head);

  const routeBox = document.createElement("div");
  routeBox.className = "route-visual";
  const lineSpan = document.createElement("span");
  lineSpan.className = "route-line";
  lineSpan.setAttribute("aria-hidden", "true");
  const [srcSpan, transitSpan, dstSpan] = [prop.from_facility_id, `${prop.transit_days}d · ${prop.distance_km} km`, prop.to_facility_id].map((t) => {
    const s = document.createElement("span");
    s.textContent = t;
    return s;
  });
  routeBox.append(srcSpan, lineSpan, transitSpan, dstSpan);
  card.appendChild(routeBox);

  const chips = document.createElement("div");
  chips.className = "impact-chips";
  [`${pluralize(prop.shortage_days_averted, "day")} averted`, `${pluralize(prop.waste_units_avoided, "unit")} saved`, `${fmtInr(prop.cost_saved)} saved`, `Score ${prop.impact_score}`]
    .forEach((chipText) => {
      const chip = document.createElement("span");
      chip.className = "impact-chip";
      chip.textContent = chipText;
      chips.appendChild(chip);
    });
  card.appendChild(chips);

  const ul = document.createElement("ul");
  ul.className = "proposal-meta";
  const metaLines = [`${prop.from_facility_name} → ${prop.to_facility_name}`, `Quantity: ${pluralize(prop.qty, "unit")} (Lots: ${prop.batch_ids.join(", ")})`];
  if (prop.reviewed_by) metaLines.push(`Reviewed by ${prop.reviewed_by}: ${prop.review_reason}`);
  metaLines.forEach((text) => {
    const li = document.createElement("li");
    li.textContent = text;
    ul.appendChild(li);
  });
  card.appendChild(ul);

  if (prop.status === "PENDING_APPROVAL") {
    const actions = document.createElement("div");
    actions.className = "proposal-actions";
    [["Approve", "btn btn-primary btn-sm", "approve"], ["Reject", "btn btn-danger btn-sm", "reject"]].forEach(([lbl, cls, action]) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = cls;
      btn.textContent = lbl;
      btn.addEventListener("click", () => openDecisionDialog(prop, action));
      actions.appendChild(btn);
    });
    card.appendChild(actions);
  }
  return card;
}

function renderAuditLogSection() {
  const timeline = document.getElementById("audit-timeline");
  clearNode(timeline);
  if (appState.auditLog.length === 0) {
    const li = document.createElement("li");
    li.className = "muted-text";
    li.textContent = "No approval or rejection decisions recorded yet in this session.";
    timeline.appendChild(li);
  } else {
    appState.auditLog.slice(0, 6).forEach((entry) => {
      const li = document.createElement("li");
      li.className = "audit-timeline-item";
      li.textContent = `${entry.timestamp} · ${entry.proposal_id} [${entry.action}] by ${entry.approver_name} — ${entry.reason}`;
      timeline.appendChild(li);
    });
  }

  const auditBody = document.getElementById("audit-log-body");
  clearNode(auditBody);
  appState.auditLog.forEach((entry) => {
    const tr = document.createElement("tr");
    tr.appendChild(tdText(entry.timestamp, "Timestamp"));
    tr.appendChild(tdText(entry.proposal_id, "Proposal ID"));
    const actTd = document.createElement("td");
    actTd.setAttribute("data-label", "Action");
    actTd.appendChild(makeBadge(entry.action, entry.action));
    tr.appendChild(actTd);
    tr.appendChild(tdText(entry.approver_name, "Approver"));
    tr.appendChild(tdText(entry.reason, "Reason"));
    tr.appendChild(tdText(entry.details, "Details"));
    auditBody.appendChild(tr);
  });
}

function renderRedistributionTab() {
  const grid = document.getElementById("proposals-grid");
  clearNode(grid);

  const fFac = document.getElementById("filter-redist-facility")?.value || "";
  const fMed = document.getElementById("filter-redist-medicine")?.value || "";
  const fStatus = document.getElementById("filter-redist-status")?.value || "";
  const fSearch = (document.getElementById("filter-redist-search")?.value || "").trim().toLowerCase();

  const rows = appState.proposals.filter((p) => {
    if ((fFac && p.from_facility_id !== fFac && p.to_facility_id !== fFac) || (fMed && p.medicine_id !== fMed) || (fStatus && p.status !== fStatus)) return false;
    return !fSearch || `${p.id} ${p.medicine_name} ${p.from_facility_name} ${p.to_facility_name} ${p.batch_ids.join(" ")}`.toLowerCase().includes(fSearch);
  });

  if (rows.length === 0) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = "No redistribution proposals match the current filter.";
    grid.appendChild(empty);
  } else {
    rows.forEach((prop) => grid.appendChild(buildProposalCard(prop)));
  }
  renderAuditLogSection();
}

/* ---------- PROCUREMENT TAB ---------- */

function renderProcurementRecsTable(recs) {
  const recBody = document.getElementById("procurement-table-body");
  clearNode(recBody);
  if (recs.length === 0) return renderEmptyRow(recBody, 10, "No procurement recommendations match the selected filters.");

  recs.forEach((r) => {
    const tr = document.createElement("tr");
    tr.appendChild(tdText(r.id, "ID"));
    tr.appendChild(tdText(r.facility_name, "Facility"));
    tr.appendChild(makeMedicineCell(r.medicine_id, r.medicine_name, "Medicine"));
    tr.appendChild(tdText(r.supplier_name, "Supplier"));
    tr.appendChild(tdText(r.stock_on_hand, "On Hand"));
    tr.appendChild(tdText(`${r.safety_stock} / ${r.reorder_point}`, "Safety / ROP"));
    tr.appendChild(tdText(`${r.order_qty} ${r.unit}`, "Order Qty"));
    tr.appendChild(tdText(fmtInr(r.estimated_cost), "Est. Cost (INR)"));
    tr.appendChild(tdText(r.order_by_date, "Order By"));
    const prioTd = document.createElement("td");
    prioTd.setAttribute("data-label", "Priority");
    prioTd.appendChild(makeBadge(r.priority, r.priority));
    tr.appendChild(prioTd);
    recBody.appendChild(tr);
  });
}

function renderConsolidatedPoTable(pos) {
  const poBody = document.getElementById("consolidated-po-body");
  clearNode(poBody);
  if (pos.length === 0) return renderEmptyRow(poBody, 7, "No consolidated purchase orders match the selected filters.");

  pos.forEach((po) => {
    const tr = document.createElement("tr");
    tr.appendChild(tdText(po.po_reference, "PO Reference"));
    tr.appendChild(tdText(po.supplier_name, "Supplier"));
    tr.appendChild(tdText(po.medicine_name, "Medicine"));
    tr.appendChild(tdText(`${po.total_order_qty} ${po.unit}`, "Total Qty"));
    tr.appendChild(tdText(fmtInr(po.total_estimated_cost), "Total Cost (INR)"));
    tr.appendChild(tdText(po.earliest_order_by_date, "Earliest Order By"));
    const prioTd = document.createElement("td");
    prioTd.setAttribute("data-label", "Priority");
    prioTd.appendChild(makeBadge(po.highest_priority, po.highest_priority));
    tr.appendChild(prioTd);
    poBody.appendChild(tr);
  });
}

function renderProcurementTab() {
  if (!appState.procurement) return;
  const fFac = document.getElementById("filter-proc-facility")?.value || "";
  const fMed = document.getElementById("filter-proc-medicine")?.value || "";
  const fPrio = document.getElementById("filter-proc-priority")?.value || "";
  const fSearch = (document.getElementById("filter-proc-search")?.value || "").trim().toLowerCase();

  const recs = appState.procurement.recommendations.filter((r) => {
    if ((fFac && r.facility_id !== fFac) || (fMed && r.medicine_id !== fMed) || (fPrio && r.priority !== fPrio)) return false;
    return !fSearch || `${r.id} ${r.facility_name} ${r.medicine_name} ${r.supplier_name}`.toLowerCase().includes(fSearch);
  });
  const pos = appState.procurement.consolidated_purchase_orders.filter((po) => {
    if (fFac && !po.facility_lines.some((line) => line.facility_id === fFac)) return false;
    if ((fMed && po.medicine_id !== fMed) || (fPrio && po.highest_priority !== fPrio)) return false;
    return !fSearch || `${po.po_reference} ${po.supplier_name} ${po.medicine_name}`.toLowerCase().includes(fSearch);
  });
  renderProcurementRecsTable(recs);
  renderConsolidatedPoTable(pos);
}

/* ---------- ASK AI CHAT & EXPLANATION ---------- */

function appendChatBubble(role, text, sourceLabel = "") {
  const thread = document.getElementById("ai-chat-thread");
  if (!thread) return;
  const bubble = document.createElement("div");
  bubble.className = role === "user" ? "chat-bubble chat-bubble-user" : "chat-bubble chat-bubble-ai";
  if (sourceLabel) {
    const tagRow = document.createElement("div");
    tagRow.className = "badge-row";
    const pill = document.createElement("span");
    pill.className = "source-pill";
    pill.textContent = sourceLabel;
    tagRow.appendChild(pill);
    bubble.appendChild(tagRow);
  }
  const p = document.createElement("p");
  p.textContent = text;
  bubble.appendChild(p);
  thread.appendChild(bubble);
  thread.scrollTop = thread.scrollHeight;
}

function renderAiExplanation(resp) {
  const srcLabel = resp.source === "gemini" ? "Gemini" : "Rule-based";
  const sourceBadge = document.getElementById("ai-source-badge");
  sourceBadge.textContent = srcLabel;
  sourceBadge.hidden = false;
  document.getElementById("ai-cached-badge").hidden = !resp.cached;
  document.getElementById("ai-answer-summary").textContent = resp.summary;
  document.getElementById("ai-answer-body").hidden = false;

  const populateList = (elId, items) => {
    const ul = document.getElementById(elId);
    clearNode(ul);
    items.forEach((item) => {
      const li = document.createElement("li");
      li.textContent = item;
      ul.appendChild(li);
    });
  };
  populateList("ai-why-list", resp.why_shortage_may_occur);
  populateList("ai-facilities-list", resp.affected_facilities);

  const actBody = document.getElementById("ai-actions-body");
  clearNode(actBody);
  resp.recommended_actions.forEach((a) => {
    const tr = document.createElement("tr");
    tr.appendChild(tdText(a.action, "Action"));
    tr.appendChild(tdText(a.expected_impact, "Expected Impact"));
    tr.appendChild(tdText(a.owner, "Owner"));
    actBody.appendChild(tr);
  });

  document.getElementById("ai-confidence-caveats").textContent = `Confidence: ${resp.confidence.toUpperCase()} — ${resp.caveats}`;
  document.getElementById("ai-facts-pre").textContent = JSON.stringify(resp.facts_used || {}, null, 2);
  appendChatBubble("ai", resp.summary, srcLabel);
}

/* ---------- WHAT-IF SIMULATOR ---------- */

function renderWhatIfDiff(res) {
  document.getElementById("what-if-summary").textContent =
    `Scenario for ${res.medicine_name} at ${res.facility_name}: ` +
    `demand ${res.demand_change_pct >= 0 ? "+" : ""}${res.demand_change_pct}%, supplier delay +${res.supplier_delay_days}d.`;
  document.getElementById("what-if-diff-wrap").hidden = false;

  const tbody = document.getElementById("what-if-diff-body");
  clearNode(tbody);
  const fmtSigned = (n, suffix = "") => `${n >= 0 ? "+" : ""}${n}${suffix}`;
  const bDays = res.baseline_stockout.days_to_stockout === null ? ">30d" : `${res.baseline_stockout.days_to_stockout}d`;
  const sDays = res.simulated_stockout.days_to_stockout === null ? ">30d" : `${res.simulated_stockout.days_to_stockout}d`;
  const daysDiff = res.days_to_stockout_delta === null ? "N/A" : fmtSigned(res.days_to_stockout_delta, "d");
  const rows = [
    ["Days to Stockout", bDays, sDays, daysDiff],
    ["Stockout Status", res.baseline_stockout.status, res.simulated_stockout.status, res.status_changed ? "Changed" : "Unchanged"],
    ["Lead-Time Risk", `${Math.round(res.baseline_stockout.probability_within_lead_time * 100)}%`, `${Math.round(res.simulated_stockout.probability_within_lead_time * 100)}%`, fmtSigned(Math.round(res.probability_delta * 100), "%")],
    ["Medicine Transfers Count", String(res.baseline_transfers_count), String(res.simulated_transfers_count), fmtSigned(res.simulated_transfers_count - res.baseline_transfers_count)],
    ["Facility Transfer Qty", String(res.baseline_transfer_qty), String(res.simulated_transfer_qty), fmtSigned(res.simulated_transfer_qty - res.baseline_transfer_qty)],
    ["Procurement Order Qty", String(res.baseline_order_qty), String(res.simulated_order_qty), fmtSigned(res.order_qty_delta)],
    ["Estimated Order Cost", fmtInr(res.baseline_estimated_cost), fmtInr(res.simulated_estimated_cost), `${res.cost_delta >= 0 ? "+" : "-"}${fmtInr(Math.abs(res.cost_delta))}`],
  ];
  rows.forEach(([metric, baseVal, simVal, diffVal]) => {
    const tr = document.createElement("tr");
    tr.appendChild(tdText(metric, "Metric"));
    tr.appendChild(tdText(baseVal, "Baseline"));
    tr.appendChild(tdText(simVal, "Simulated"));
    tr.appendChild(tdText(diffVal, "Diff"));
    tbody.appendChild(tr);
  });

  const diffList = document.getElementById("what-if-transfer-diffs");
  clearNode(diffList);
  res.transfer_diff_summary.forEach((line) => {
    const li = document.createElement("li");
    li.textContent = line;
    diffList.appendChild(li);
  });
}

/* ---------- DAILY AI BRIEFING ---------- */

async function loadDailyBriefing() {
  const btn = document.getElementById("refresh-briefing-btn");
  const headlineEl = document.getElementById("briefing-headline");
  const listEl = document.getElementById("briefing-bullets");
  const skelEl = document.getElementById("briefing-skeleton");
  if (btn) btn.disabled = true;
  if (headlineEl) headlineEl.textContent = "Generating daily briefing...";
  if (skelEl) skelEl.hidden = false;

  try {
    const data = await fetchJson("/api/ai/briefing");
    if (skelEl) skelEl.hidden = true;
    headlineEl.textContent = data.headline;

    const srcBadge = document.getElementById("briefing-source-badge");
    srcBadge.textContent = data.source === "gemini" ? "Gemini" : "Rule-based";
    srcBadge.hidden = false;
    document.getElementById("briefing-cached-badge").hidden = !data.cached;

    clearNode(listEl);
    data.bullets.forEach((bullet) => {
      const li = document.createElement("li");
      const colonIdx = bullet.indexOf(":");
      if (colonIdx > 0 && colonIdx < 48) {
        const strong = document.createElement("strong");
        strong.textContent = `${bullet.slice(0, colonIdx + 1)} `;
        li.appendChild(strong);
        li.appendChild(document.createTextNode(bullet.slice(colonIdx + 1).trim()));
      } else {
        li.textContent = bullet;
      }
      listEl.appendChild(li);
    });

    document.getElementById("briefing-facts-pre").textContent = JSON.stringify(data.facts_used || {}, null, 2);
    document.getElementById("briefing-facts-details").hidden = false;
    await refreshAiStatusIndicator(data.source);
  } catch (err) {
    if (skelEl) skelEl.hidden = true;
    headlineEl.textContent = `Briefing unavailable: ${err.message}`;
  } finally {
    if (btn) btn.disabled = false;
  }
}

/* ---------- BOOTSTRAP, FILTER WIRING & EVENT HANDLERS ---------- */

async function refreshAllData() {
  setStatus("Loading supply intelligence data...");
  setError("");

  const [facilities, medicines, riskOverview, stockouts, expiryRisks, proposals, auditLog, procurement, aiStatus] =
    await Promise.all([
      fetchJson("/api/facilities"),
      fetchJson("/api/medicines"),
      fetchJson("/api/risk/overview"),
      fetchJson("/api/predictions/stockouts"),
      fetchJson("/api/expiry/risks"),
      fetchJson("/api/redistribution/proposals"),
      fetchJson("/api/redistribution/audit-log"),
      fetchJson("/api/procurement/recommendations"),
      fetchJson("/api/ai/status").catch(() => null),
    ]);

  Object.assign(appState, { facilities, medicines, riskOverview, stockouts, expiryRisks, proposals, auditLog, procurement });
  if (aiStatus) updateAiStatusIndicator(aiStatus);
  updateLastUpdatedBadge();

  [
    ["filter-stockout-facility", "filter-stockout-medicine"],
    ["filter-expiry-facility", "filter-expiry-medicine"],
    ["filter-redist-facility", "filter-redist-medicine"],
    ["filter-proc-facility", "filter-proc-medicine"],
  ].forEach(([facSelectId, medSelectId]) => {
    populateSelect(document.getElementById(facSelectId), facilities, (f) => `${f.id} — ${f.name}`, "All facilities");
    populateSelect(document.getElementById(medSelectId), medicines, (m) => `${m.id} — ${m.name}`, "All medicines");
  });

  renderOverviewKpis();
  renderBriefMatrix();
  renderRiskHeatmap();
  renderNetworkMap();
  renderStockoutsTable();
  renderExpiryTab();
  renderRedistributionTab();
  renderProcurementTab();
  renderAboutTab();
}

function renderAboutTab() {
  const medBody = document.getElementById("about-medicines-body");
  if (medBody) {
    clearNode(medBody);
    appState.medicines.forEach((m) => {
      const tr = document.createElement("tr");
      tr.appendChild(tdText(m.id, "SKU ID"));
      tr.appendChild(tdText(m.name, "Medicine"));
      tr.appendChild(tdText(m.unit, "Dosage Form"));

      const storeTd = document.createElement("td");
      storeTd.setAttribute("data-label", "Storage");
      const storePill = document.createElement("span");
      storePill.className = m.cold_chain ? "med-pill med-pill-cold" : "med-pill";
      storePill.textContent = m.cold_chain ? "2–8°C Cold-Chain" : "Ambient 15–25°C";
      storeTd.appendChild(storePill);
      tr.appendChild(storeTd);

      const critTd = document.createElement("td");
      critTd.setAttribute("data-label", "Criticality");
      const critPill = document.createElement("span");
      critPill.className = m.criticality === "A" ? "med-pill med-pill-crit-a" : "med-pill";
      critPill.textContent = m.criticality === "A" ? "Class A (Vital)" : m.criticality === "B" ? "Class B (Essential)" : "Class C (Supportive)";
      critTd.appendChild(critPill);
      tr.appendChild(critTd);

      tr.appendChild(tdText(m.pack_size, "Pack Size"));
      tr.appendChild(tdText(pluralize(m.lead_time_days, "day"), "Lead Time"));
      tr.appendChild(tdText(fmtInr(m.unit_cost), "Unit Cost (INR)"));
      medBody.appendChild(tr);
    });
  }

  const facBody = document.getElementById("about-facilities-body");
  if (facBody) {
    clearNode(facBody);
    appState.facilities.forEach((f) => {
      const tr = document.createElement("tr");
      tr.appendChild(tdText(f.id, "ID"));
      tr.appendChild(tdText(f.name, "Facility Name"));
      tr.appendChild(tdText(f.type, "Tier"));
      tr.appendChild(tdText(f.city, "City"));
      tr.appendChild(tdText(f.cold_chain_capable ? "Yes (2–8°C)" : "Ambient Only", "Cold-Chain"));
      tr.appendChild(tdText(Number(f.storage_capacity).toLocaleString("en-IN"), "Capacity (Units)"));
      facBody.appendChild(tr);
    });
  }
}

function wireFilterControls() {
  [
    [["filter-stockout-facility", "filter-stockout-medicine", "filter-stockout-status", "filter-stockout-search"], renderStockoutsTable],
    [["filter-expiry-facility", "filter-expiry-medicine", "filter-expiry-risk", "filter-expiry-search"], renderExpiryTab],
    [["filter-redist-facility", "filter-redist-medicine", "filter-redist-status", "filter-redist-search"], renderRedistributionTab],
    [["filter-proc-facility", "filter-proc-medicine", "filter-proc-priority", "filter-proc-search"], renderProcurementTab],
  ].forEach(([ids, handler]) => {
    ids.forEach((id) => document.getElementById(id)?.addEventListener("input", handler));
  });
}

async function submitAiQuery({ endpoint, fetchOptions, buttonId, userBubble, busyStatus, doneStatus, failStatus, errPrefix }) {
  const btn = document.getElementById(buttonId);
  const typingEl = document.getElementById("ai-typing-indicator");
  btn.disabled = true;
  if (typingEl) typingEl.hidden = false;
  setError("");
  setStatus(busyStatus);
  appendChatBubble("user", userBubble);

  try {
    const resp = await fetchJson(endpoint, fetchOptions);
    renderAiExplanation(resp);
    await refreshAiStatusIndicator(resp.source);
    setStatus(doneStatus);
  } catch (err) {
    setError(`${errPrefix}: ${err.message}`);
    setStatus(failStatus);
  } finally {
    if (typingEl) typingEl.hidden = true;
    btn.disabled = false;
  }
}

function wireOverviewAndDrawerControls() {
  document.querySelectorAll("[data-jump-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const tabEl = document.getElementById(btn.getAttribute("data-jump-tab") || "");
      if (tabEl) activateTab(tabEl, true);
    });
  });
  document.querySelectorAll("[data-jump-target]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById(btn.getAttribute("data-jump-target") || "")
        ?.scrollIntoView({ behavior: prefersReducedMotion() ? "auto" : "smooth", block: "start" });
    });
  });
  document.getElementById("back-to-top-btn")?.addEventListener("click", () => {
    window.scrollTo({ top: 0, behavior: prefersReducedMotion() ? "auto" : "smooth" });
  });
  document.getElementById("run-brief-analysis-btn")?.addEventListener("click", runBriefAnalysisWalkthrough);
  document.getElementById("refresh-briefing-btn")?.addEventListener("click", () => {
    loadDailyBriefing();
    showToast("Refreshing daily pharmacist briefing...");
  });
  document.getElementById("wt-approve-btn")?.addEventListener("click", () => {
    if (appState.spotlightProposal) openDecisionDialog(appState.spotlightProposal, "approve");
  });
  document.getElementById("wt-reject-btn")?.addEventListener("click", () => {
    if (appState.spotlightProposal) openDecisionDialog(appState.spotlightProposal, "reject");
  });
  document.getElementById("drawer-close-btn")?.addEventListener("click", closePairDrawer);
  document.getElementById("drawer-backdrop")?.addEventListener("click", closePairDrawer);
  document.getElementById("drawer-open-tab-btn")?.addEventListener("click", () => {
    if (!appState.activeDrawerPair) return;
    const { facilityId, medicineId } = appState.activeDrawerPair;
    closePairDrawer();
    document.getElementById("stockout-facility-select").value = facilityId;
    document.getElementById("stockout-medicine-select").value = medicineId;
    activateTab(document.getElementById("tab-stockouts"), true);
    loadStockoutDetailChart(facilityId, medicineId);
  });
}

function wireAiAndSimulationForms() {
  const toggleMapListBtn = document.getElementById("toggle-map-list-btn");
  toggleMapListBtn?.addEventListener("click", () => {
    const srBox = document.getElementById("map-sr-alternative");
    const nextExpanded = toggleMapListBtn.getAttribute("aria-pressed") !== "true";
    toggleMapListBtn.setAttribute("aria-pressed", String(nextExpanded));
    toggleMapListBtn.textContent = nextExpanded ? "Hide Text List" : "Show Text List";
    srBox.classList.toggle("sr-only", !nextExpanded);
    srBox.classList.toggle("map-text-list-visible", nextExpanded);
  });

  const qInput = document.getElementById("ai-question-input");
  const qCount = document.getElementById("question-char-count");
  qInput?.addEventListener("input", () => { qCount.textContent = `${qInput.value.length} / 500 characters`; });
  document.querySelectorAll(".suggestion-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const q = chip.getAttribute("data-question") || "";
      qInput.value = q;
      qCount.textContent = `${q.length} / 500 characters`;
      document.getElementById("ask-ai-form").requestSubmit();
    });
  });

  document.getElementById("ask-ai-form")?.addEventListener("submit", (event) => {
    event.preventDefault();
    const question = qInput.value.trim();
    if (!question) return;
    submitAiQuery({
      endpoint: "/api/ai/ask",
      fetchOptions: { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question }) },
      buttonId: "ask-ai-submit-btn", userBubble: question,
      busyStatus: "Querying AI analyst...", doneStatus: "AI response received.", failStatus: "Ask AI failed.", errPrefix: "Ask AI failed",
    });
  });

  document.getElementById("explain-pair-form")?.addEventListener("submit", (event) => {
    event.preventDefault();
    const fid = document.getElementById("ai-facility-select").value;
    const mid = document.getElementById("ai-medicine-select").value;
    submitAiQuery({
      endpoint: `/api/ai/explain/${encodeURIComponent(fid)}/${encodeURIComponent(mid)}`,
      fetchOptions: undefined, buttonId: "explain-pair-btn", userBubble: `Explain risk for ${fid} × ${mid}`,
      busyStatus: `Explaining ${fid} / ${mid}...`, doneStatus: `Explanation loaded for ${fid} / ${mid}.`, failStatus: "Explanation failed.", errPrefix: "Explanation failed",
    });
  });

  document.getElementById("what-if-form")?.addEventListener("submit", async (event) => {
    event.preventDefault();
    const btn = document.getElementById("run-what-if-btn");
    btn.disabled = true;
    setError("");
    setStatus("Running what-if simulation...");
    try {
      const resp = await fetchJson("/api/simulate/what-if", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          facility_id: document.getElementById("sim-facility").value,
          medicine_id: document.getElementById("sim-medicine").value,
          demand_change_pct: Number(document.getElementById("sim-demand-pct").value),
          supplier_delay_days: Number(document.getElementById("sim-delay-days").value),
        }),
      });
      renderWhatIfDiff(resp);
      setStatus("What-if simulation complete.");
      showToast("What-if impact computed.");
    } catch (err) {
      setError(`Simulation failed: ${err.message}`);
      setStatus("Simulation failed.");
    } finally {
      btn.disabled = false;
    }
  });
}

function wireDecisionDialogAndRetry() {
  const dialog = document.getElementById("decision-dialog");
  document.getElementById("decision-cancel-btn")?.addEventListener("click", () => {
    appState.pendingDialog = null;
    dialog.close();
  });

  document.getElementById("decision-form")?.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!appState.pendingDialog) return;
    const { proposalId, actionType } = appState.pendingDialog;
    const approverName = document.getElementById("decision-approver").value.trim();
    const reason = document.getElementById("decision-reason").value.trim();
    const confirmBtn = document.getElementById("decision-confirm-btn");
    confirmBtn.disabled = true;
    setError("");
    setStatus(`Submitting ${actionType} for ${proposalId}...`);
    try {
      await fetchJson(`/api/redistribution/proposals/${encodeURIComponent(proposalId)}/${actionType}`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ approver_name: approverName, reason }),
      });
      dialog.close();
      appState.pendingDialog = null;
      await refreshAllData();
      const stockFac = document.getElementById("stockout-facility-select").value;
      const stockMed = document.getElementById("stockout-medicine-select").value;
      if (stockFac && stockMed) await loadStockoutDetailChart(stockFac, stockMed);
      if (!document.getElementById("brief-walkthrough").hidden) await runBriefAnalysisWalkthrough();
      const msg = `Proposal ${proposalId} ${actionType}d and predictions refreshed.`;
      setStatus(msg);
      showToast(msg);
    } catch (err) {
      setError(`Decision failed: ${err.message}`);
      setStatus("Decision failed.");
    } finally {
      confirmBtn.disabled = false;
    }
  });

  document.getElementById("error-retry-btn")?.addEventListener("click", async () => {
    try {
      await refreshAllData();
      await loadDailyBriefing();
      showToast("Supply network refreshed.");
    } catch (err) {
      setError(`Retry failed: ${err.message}`);
    }
  });
}

async function initApp() {
  wireThemeAndSidebar();
  wireTabs();
  wireStockoutSorting();
  wireFilterControls();
  wireOverviewAndDrawerControls();
  wireAiAndSimulationForms();
  wireDecisionDialogAndRetry();

  try {
    await refreshAllData();
    const stockFacSel = document.getElementById("stockout-facility-select");
    const stockMedSel = document.getElementById("stockout-medicine-select");
    [
      [stockFacSel, stockMedSel],
      [document.getElementById("ai-facility-select"), document.getElementById("ai-medicine-select")],
      [document.getElementById("sim-facility"), document.getElementById("sim-medicine")],
    ].forEach(([facEl, medEl]) => {
      populateSelect(facEl, appState.facilities, (f) => `${f.id} — ${f.name}`);
      populateSelect(medEl, appState.medicines, (m) => `${m.id} — ${m.name}`);
    });
    stockFacSel.addEventListener("change", () => loadStockoutDetailChart(stockFacSel.value, stockMedSel.value));
    stockMedSel.addEventListener("change", () => loadStockoutDetailChart(stockFacSel.value, stockMedSel.value));

    await loadStockoutDetailChart(stockFacSel.value, stockMedSel.value);
    await loadDailyBriefing();
    setStatus("MedSupply AI ready.");
  } catch (err) {
    setError(`Initialization failed: ${err.message}`);
    setStatus("Failed to load supply data.");
  }
}

document.addEventListener("DOMContentLoaded", initApp);
