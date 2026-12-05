/* MedSupply AI Vanilla JS Frontend — strictly textContent and createElement DOM construction. */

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
  networkMap: null,
  mapLayerGroup: null,
  pendingDialog: null,
};

const STATUS_ICON = {
  CRITICAL: "[!]",
  HIGH: "[!]",
  WARNING: "[▲]",
  MEDIUM: "[●]",
  NORMAL: "[●]",
  OK: "[✓]",
  LOW: "[✓]",
  PENDING_APPROVAL: "[…]",
  APPROVED: "[✓]",
  REJECTED: "[✕]",
};

function setStatus(message) {
  const el = document.getElementById("live-status");
  if (el) el.textContent = message;
}

function setError(message) {
  const el = document.getElementById("error-banner");
  if (!el) return;
  if (!message) {
    el.hidden = true;
    el.textContent = "";
    return;
  }
  el.textContent = message;
  el.hidden = false;
}

function clearNode(node) {
  while (node && node.firstChild) {
    node.removeChild(node.firstChild);
  }
}

function tdText(value) {
  const td = document.createElement("td");
  td.textContent = String(value);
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

const LEVEL_SHORT = {
  CRITICAL: "CRIT",
  HIGH: "HIGH",
  MEDIUM: "MED",
  LOW: "LOW",
};

const INR_FORMATTER = new Intl.NumberFormat("en-IN", {
  style: "currency",
  currency: "INR",
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
});

function fmtInr(amount) {
  return INR_FORMATTER.format(Number(amount || 0));
}

function pluralize(count, singular, plural = `${singular}s`) {
  const n = Number(count);
  return `${count} ${n === 1 ? singular : plural}`;
}

function updateAiStatusIndicator(statusObj) {
  const pill = document.getElementById("ai-status-indicator");
  if (!pill || !statusObj) return;
  const geminiActive = Boolean(statusObj.gemini_configured) && statusObj.last_source === "gemini";
  pill.classList.remove("ai-pill-gemini", "ai-pill-rules");
  if (geminiActive) {
    pill.textContent = "AI: Gemini connected";
    pill.classList.add("ai-pill-gemini");
    pill.title = `Gemini model ${statusObj.model || "gemini-2.5-flash"} active`;
  } else {
    const reason = statusObj.last_fallback_reason ? ` (${statusObj.last_fallback_reason})` : "";
    pill.textContent = "AI: rule-based fallback";
    pill.classList.add("ai-pill-rules");
    pill.title = `Deterministic fallback active${reason}`;
  }
}

async function fetchJson(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const err = await response.json();
      if (err && typeof err.detail === "string") {
        detail = err.detail;
      }
    } catch (_ignored) {
      // keep default detail
    }
    throw new Error(detail);
  }
  return response.json();
}

function populateSelect(selectEl, items, labelFn) {
  clearNode(selectEl);
  items.forEach((item) => {
    const opt = document.createElement("option");
    opt.value = item.id;
    opt.textContent = labelFn ? labelFn(item) : item.name;
    selectEl.appendChild(opt);
  });
}

/* ---------- TABS (Keyboard + ARIA) ---------- */

function activateTab(tabButton, moveFocus = false) {
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  tabs.forEach((btn) => {
    const isTarget = btn === tabButton;
    btn.setAttribute("aria-selected", String(isTarget));
    btn.setAttribute("tabindex", isTarget ? "0" : "-1");
    const panelId = btn.getAttribute("aria-controls");
    const panel = panelId ? document.getElementById(panelId) : null;
    if (panel) {
      panel.hidden = !isTarget;
    }
  });
  if (moveFocus) {
    tabButton.focus();
  }
  const label = tabButton.textContent ? tabButton.textContent.trim() : "view";
  setStatus(`Viewing ${label}.`);
}

function wireTabs() {
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  tabs.forEach((tab, idx) => {
    tab.addEventListener("click", () => activateTab(tab, false));
    tab.addEventListener("keydown", (event) => {
      let nextIdx = null;
      if (event.key === "ArrowRight") nextIdx = (idx + 1) % tabs.length;
      else if (event.key === "ArrowLeft") nextIdx = (idx - 1 + tabs.length) % tabs.length;
      else if (event.key === "Home") nextIdx = 0;
      else if (event.key === "End") nextIdx = tabs.length - 1;

      if (nextIdx !== null) {
        event.preventDefault();
        activateTab(tabs[nextIdx], true);
      }
    });
  });
}

/* ---------- OVERVIEW & BRIEF WALKTHROUGH ---------- */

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
    document.getElementById("kpi-total-waste").textContent = `Total projected waste: ${fmtInr(s.total_projected_waste_value)}`;
  }

  const pendingCount = appState.proposals.filter((p) => p.status === "PENDING_APPROVAL").length;
  document.getElementById("kpi-pending-transfers").textContent = String(pendingCount);
  if (appState.procurement) {
    document.getElementById("kpi-proc-orders").textContent = `Fallback POs: ${appState.procurement.total_recommendations}`;
  }
}

function renderBriefMatrix() {
  const tbody = document.getElementById("brief-matrix-body");
  clearNode(tbody);

  const briefSpecs = [
    { brief: "Medicine X", id: "MED-AMOX", name: "Amoxicillin 500mg" },
    { brief: "Medicine Y", id: "MED-ORS", name: "ORS Sachets" },
    { brief: "Medicine Z", id: "MED-ARTL", name: "Artemether-Lumefantrine" },
  ];

  const stockLookup = new Map();
  appState.stockouts.forEach((s) => {
    stockLookup.set(`${s.facility_id}:${s.medicine_id}`, s.stock_on_hand);
  });

  briefSpecs.forEach((spec) => {
    const tr = document.createElement("tr");
    tr.appendChild(tdText(spec.brief));
    tr.appendChild(tdText(`${spec.name} (${spec.id})`));
    tr.appendChild(tdText(stockLookup.get(`FAC-A:${spec.id}`) ?? "--"));
    tr.appendChild(tdText(stockLookup.get(`FAC-B:${spec.id}`) ?? "--"));
    tr.appendChild(tdText(stockLookup.get(`FAC-C:${spec.id}`) ?? "--"));
    tbody.appendChild(tr);
  });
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

  const byPair = new Map();
  appState.riskOverview.items.forEach((item) => {
    byPair.set(`${item.facility_id}:${item.medicine_id}`, item);
  });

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
        const shortLvl = LEVEL_SHORT[item.risk_level] || item.risk_level.slice(0, 4);
        btn.textContent = `${shortLvl} ${Math.round(item.risk_score)}`;
        btn.setAttribute(
          "aria-label",
          `${fac.name}, ${med.name}: risk ${item.risk_level} score ${item.risk_score}. Inspect chart.`
        );
        btn.addEventListener("click", () => {
          document.getElementById("stockout-facility-select").value = fac.id;
          document.getElementById("stockout-medicine-select").value = med.id;
          activateTab(document.getElementById("tab-stockouts"), true);
          loadStockoutDetailChart(fac.id, med.id);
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

async function runBriefAnalysisWalkthrough() {
  const btn = document.getElementById("run-brief-analysis-btn");
  const box = document.getElementById("brief-walkthrough");
  const statusEl = document.getElementById("walkthrough-status");
  box.hidden = false;
  btn.disabled = true;
  setError("");

  try {
    statusEl.textContent = "Step 1/4: Running stockout prediction for Facility A (Amoxicillin)...";
    const predDetail = await fetchJson("/api/predictions/FAC-A/MED-AMOX");
    const so = predDetail.stockout;
    document.getElementById("wt-step-prediction").textContent =
      `Status ${so.status}: ${so.stock_on_hand} capsules on hand, ${so.avg_daily_forecast}/day forecast → stockout in ${pluralize(so.days_to_stockout, "day")} (${so.stockout_date || "N/A"}).`;

    statusEl.textContent = "Step 2/4: Checking donor expiry risk at Facility B...";
    const expiryData = await fetchJson("/api/expiry/risks");
    const bRisk = expiryData.risks.find(
      (r) => r.facility_id === "FAC-B" && r.medicine_id === "MED-AMOX" && r.projected_waste_units > 0
    );
    document.getElementById("wt-step-expiry").textContent = bRisk
      ? `Lot ${bRisk.batch_id} at Facility B (${pluralize(bRisk.qty, "unit")}, ${bRisk.days_to_expiry}d to expiry) faces ${pluralize(bRisk.projected_waste_units, "unit")} projected waste (${bRisk.risk_level} risk).`
      : "No expiring donor batch found.";

    statusEl.textContent = "Step 3/4: Fetching redistribution proposal...";
    const proposals = await fetchJson("/api/redistribution/proposals");
    const prop = proposals.find(
      (p) => p.medicine_id === "MED-AMOX" && p.from_facility_id === "FAC-B" && p.to_facility_id === "FAC-A"
    );
    document.getElementById("wt-step-transfer").textContent = prop
      ? `${prop.id}: Transfer ${pluralize(prop.qty, "unit")} B → A (${prop.transit_days}d transit, averts ${pluralize(prop.shortage_days_averted, "shortage day")}, avoids ${pluralize(prop.waste_units_avoided, "waste unit")}, impact score ${prop.impact_score}, status ${prop.status}).`
      : "No matching B → A transfer proposal currently pending.";

    statusEl.textContent = "Step 4/4: Generating grounded AI explanation...";
    const aiResp = await fetchJson("/api/ai/explain/FAC-A/MED-AMOX");
    document.getElementById("wt-step-explain").textContent = aiResp.summary;
    updateAiStatusIndicator({ gemini_configured: aiResp.source === "gemini", last_source: aiResp.source, model: "" });

    const badge = document.getElementById("wt-source-badge");
    badge.textContent = aiResp.source === "gemini" ? "Gemini" : "Rule-based";
    badge.hidden = false;

    const factsDetails = document.getElementById("wt-facts-details");
    const factsPre = document.getElementById("wt-facts-pre");
    factsPre.textContent = JSON.stringify(aiResp.facts_used || {}, null, 2);
    factsDetails.hidden = false;

    statusEl.textContent = "Walkthrough complete.";
    setStatus("Brief A/B/C AI analysis walkthrough completed.");
  } catch (err) {
    statusEl.textContent = "Walkthrough failed.";
    setError(`Walkthrough error: ${err.message}`);
  } finally {
    btn.disabled = false;
  }
}

/* ---------- NETWORK MAP (LEAFLET + OSM + SR LIST) ---------- */

const RISK_HEX = {
  CRITICAL: "#b91c1c",
  HIGH: "#c2410c",
  MEDIUM: "#a16207",
  LOW: "#15803d",
};

function computeArrowheadTriangle(fromLatLng, toLatLng) {
  const [lat1, lon1] = fromLatLng;
  const [lat2, lon2] = toLatLng;
  const dLat = lat2 - lat1;
  const dLon = lon2 - lon1;
  const length = Math.hypot(dLat, dLon) || 1;
  const ux = dLon / length;
  const uy = dLat / length;
  const tipLat = lat1 + dLat * 0.72;
  const tipLon = lon1 + dLon * 0.72;
  const size = Math.min(0.06, Math.max(0.025, length * 0.14));
  const leftLat = tipLat - uy * size + ux * (size * 0.55);
  const leftLon = tipLon - ux * size - uy * (size * 0.55);
  const rightLat = tipLat - uy * size - ux * (size * 0.55);
  const rightLon = tipLon - ux * size + uy * (size * 0.55);
  return [
    [tipLat, tipLon],
    [leftLat, leftLon],
    [rightLat, rightLon],
  ];
}

function renderNetworkMap() {
  const srFacilities = document.getElementById("map-sr-facilities");
  const srTransfers = document.getElementById("map-sr-transfers");
  clearNode(srFacilities);
  clearNode(srTransfers);

  const peakRiskByFacility = new Map();
  if (appState.riskOverview) {
    appState.riskOverview.items.forEach((item) => {
      const prev = peakRiskByFacility.get(item.facility_id);
      if (!prev || item.risk_score > prev.risk_score) {
        peakRiskByFacility.set(item.facility_id, item);
      }
    });
  }

  const facilityById = new Map();
  appState.facilities.forEach((fac) => {
    facilityById.set(fac.id, fac);
    const peak = peakRiskByFacility.get(fac.id);
    const level = peak ? peak.risk_level : "LOW";
    const score = peak ? peak.risk_score : 0;
    const li = document.createElement("li");
    li.textContent =
      `${fac.id} (${fac.name}, ${fac.city}, ${fac.type}) — Peak risk: ${level} ` +
      `(score ${score}${peak ? `, ${peak.medicine_name}` : ""}) at lat ${fac.lat}, lon ${fac.lon}.`;
    srFacilities.appendChild(li);
  });

  const activeTransfers = appState.proposals.filter(
    (p) => p.status === "PENDING_APPROVAL" || p.status === "APPROVED"
  );
  if (activeTransfers.length === 0) {
    const li = document.createElement("li");
    li.textContent = "No active or pending transfer routes.";
    srTransfers.appendChild(li);
  } else {
    activeTransfers.forEach((p) => {
      const li = document.createElement("li");
      li.textContent =
        `${p.id} [${p.status}]: ${p.from_facility_name} → ${p.to_facility_name}, ` +
        `${p.qty} units of ${p.medicine_name} (${p.transit_days}d transit, ${p.distance_km} km).`;
      srTransfers.appendChild(li);
    });
  }

  const mapEl = document.getElementById("network-map");
  if (!mapEl || typeof L === "undefined") {
    return;
  }

  if (!appState.networkMap) {
    appState.networkMap = L.map(mapEl, { scrollWheelZoom: false });
    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 18,
      attribution: "&copy; OpenStreetMap contributors",
    }).addTo(appState.networkMap);
    appState.mapLayerGroup = L.layerGroup().addTo(appState.networkMap);
  } else {
    appState.mapLayerGroup.clearLayers();
  }

  const boundsCoords = [];

  appState.facilities.forEach((fac) => {
    const peak = peakRiskByFacility.get(fac.id);
    const level = peak ? peak.risk_level : "LOW";
    const score = peak ? Math.round(peak.risk_score) : 0;
    const color = RISK_HEX[level] || RISK_HEX.LOW;

    boundsCoords.push([fac.lat, fac.lon]);

    const marker = L.circleMarker([fac.lat, fac.lon], {
      radius: 10,
      color: "#111827",
      weight: 2,
      fillColor: color,
      fillOpacity: 0.9,
    });

    const labelEl = document.createElement("span");
    labelEl.textContent = `${fac.id} · ${level} (${score})`;
    marker.bindTooltip(labelEl, {
      permanent: true,
      direction: "top",
      offset: [0, -8],
      className: "map-facility-label",
    });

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

  activeTransfers.forEach((p) => {
    const src = facilityById.get(p.from_facility_id);
    const dst = facilityById.get(p.to_facility_id);
    if (!src || !dst) return;

    const lineColor = p.status === "APPROVED" ? "#15803d" : "#0f4c81";
    const routeCoords = [
      [src.lat, src.lon],
      [dst.lat, dst.lon],
    ];
    const line = L.polyline(routeCoords, {
      color: lineColor,
      weight: 3,
      dashArray: p.status === "APPROVED" ? null : "6 5",
      opacity: 0.85,
    });

    const tipEl = document.createElement("span");
    tipEl.textContent = `${p.id}: ${p.qty} ${p.medicine_id} (${p.from_facility_id} → ${p.to_facility_id})`;
    line.bindTooltip(tipEl);
    line.addTo(appState.mapLayerGroup);

    const arrow = L.polygon(computeArrowheadTriangle(routeCoords[0], routeCoords[1]), {
      color: lineColor,
      fillColor: lineColor,
      fillOpacity: 0.95,
      weight: 1,
    });
    arrow.addTo(appState.mapLayerGroup);
  });

  if (boundsCoords.length > 0) {
    appState.networkMap.fitBounds(boundsCoords, { padding: [36, 36] });
  }
}

/* ---------- STOCKOUTS TAB & CHART ---------- */

function renderStockoutsTable() {
  const tbody = document.getElementById("stockouts-table-body");
  clearNode(tbody);

  const { key, asc } = appState.stockoutSort;
  const rows = [...appState.stockouts].sort((a, b) => {
    let va = a[key];
    let vb = b[key];
    if (key === "days_to_stockout") {
      va = va === null ? 9999 : va;
      vb = vb === null ? 9999 : vb;
    }
    if (typeof va === "string" && typeof vb === "string") {
      return asc ? va.localeCompare(vb) : vb.localeCompare(va);
    }
    return asc ? Number(va) - Number(vb) : Number(vb) - Number(va);
  });

  document.getElementById("stockout-count-label").textContent = `${rows.length} pairs`;

  rows.forEach((item) => {
    const tr = document.createElement("tr");
    tr.appendChild(tdText(item.facility_name));
    tr.appendChild(tdText(item.medicine_name));
    tr.appendChild(tdText(item.stock_on_hand));
    tr.appendChild(tdText(item.in_transit_qty));
    tr.appendChild(tdText(`${item.avg_daily_forecast}/day`));
    tr.appendChild(tdText(item.days_to_stockout === null ? ">30d" : `${item.days_to_stockout}d`));
    tr.appendChild(tdText(`${Math.round(item.probability_within_lead_time * 100)}%`));

    const statusTd = document.createElement("td");
    statusTd.appendChild(makeBadge(item.status, item.status));
    tr.appendChild(statusTd);

    const btnTd = document.createElement("td");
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
      if (appState.stockoutSort.key === key) {
        appState.stockoutSort.asc = !appState.stockoutSort.asc;
      } else {
        appState.stockoutSort.key = key;
        appState.stockoutSort.asc = true;
      }
      buttons.forEach((b) => {
        const th = b.closest("th");
        if (!th) return;
        if (b === btn) {
          th.setAttribute("aria-sort", appState.stockoutSort.asc ? "ascending" : "descending");
        } else {
          th.setAttribute("aria-sort", "none");
        }
      });
      renderStockoutsTable();
    });
  });
}

async function loadStockoutDetailChart(facilityId, medicineId) {
  const summaryEl = document.getElementById("stockout-detail-summary");
  summaryEl.textContent = `Loading forecast for ${facilityId} / ${medicineId}...`;

  try {
    setError("");
    const detail = await fetchJson(
      `/api/predictions/${encodeURIComponent(facilityId)}/${encodeURIComponent(medicineId)}`
    );

    const so = detail.stockout;
    const daysTxt = so.days_to_stockout === null ? ">30 days" : `${pluralize(so.days_to_stockout, "day")} (${so.stockout_date})`;
    const gapTxt = so.stockout_gap_days > 0 ? `, Pre-arrival gap: ${pluralize(so.stockout_gap_days, "day")}` : "";
    summaryEl.textContent =
      `${detail.facility.name} · ${detail.medicine.name} — On hand: ${so.stock_on_hand}, In transit: ${so.in_transit_qty}, ` +
      `Stockout: ${daysTxt}${gapTxt}, Status: ${so.status}, Forecast error (WAPE): ${detail.forecast.backtest_wape}% (MAE: ${detail.forecast.backtest_mae}).`;

    // Trailing 45 days history + 30 days forecast
    const histTail = detail.history.slice(-45);
    const forecastPts = detail.forecast.daily_points;

    // Visually-hidden accessible table alternative
    const srBody = document.getElementById("stockout-chart-sr-body");
    clearNode(srBody);
    histTail.forEach((h) => {
      const tr = document.createElement("tr");
      tr.appendChild(tdText(h.date));
      tr.appendChild(tdText("Historical"));
      tr.appendChild(tdText(h.qty));
      tr.appendChild(tdText("--"));
      tr.appendChild(tdText("--"));
      srBody.appendChild(tr);
    });
    forecastPts.forEach((f) => {
      const tr = document.createElement("tr");
      tr.appendChild(tdText(f.date));
      tr.appendChild(tdText("Forecast"));
      tr.appendChild(tdText(f.point_forecast));
      tr.appendChild(tdText(f.lower_80));
      tr.appendChild(tdText(f.upper_80));
      srBody.appendChild(tr);
    });

    if (typeof Chart === "undefined") return;

    const labels = [
      ...histTail.map((h) => h.date),
      ...forecastPts.map((f) => f.date),
    ];
    const histSeries = [
      ...histTail.map((h) => h.qty),
      ...forecastPts.map(() => null),
    ];
    const fcSeries = [
      ...histTail.map(() => null),
      ...forecastPts.map((f) => f.point_forecast),
    ];
    const upperSeries = [
      ...histTail.map(() => null),
      ...forecastPts.map((f) => f.upper_80),
    ];
    const lowerSeries = [
      ...histTail.map(() => null),
      ...forecastPts.map((f) => f.lower_80),
    ];
    const maxVal = Math.max(
      10,
      ...histTail.map((h) => h.qty),
      ...forecastPts.map((f) => f.upper_80)
    );
    const stockoutLineSeries = labels.map((lbl) =>
      so.stockout_date && lbl === so.stockout_date ? maxVal : null
    );

    const isDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
    const theme = isDark
      ? {
          text: "#f8fafc",
          grid: "rgba(203, 213, 225, 0.25)",
          histBorder: "#38bdf8",
          fcBorder: "#fb923c",
          bandBorder: "rgba(251, 146, 60, 0.55)",
          bandBg: "rgba(251, 146, 60, 0.18)",
          stockoutBg: "rgba(248, 113, 113, 0.6)",
        }
      : {
          text: "#111827",
          grid: "rgba(100, 116, 139, 0.22)",
          histBorder: "#0f4c81",
          fcBorder: "#c2410c",
          bandBorder: "rgba(194, 65, 12, 0.45)",
          bandBg: "rgba(194, 65, 12, 0.14)",
          stockoutBg: "rgba(185, 28, 28, 0.45)",
        };

    const canvas = document.getElementById("stockout-chart");
    if (appState.stockoutChart) {
      appState.stockoutChart.destroy();
    }

    appState.stockoutChart = new Chart(canvas, {
      type: "line",
      data: {
        labels,
        datasets: [
          {
            label: "Historical Consumption",
            data: histSeries,
            borderColor: theme.histBorder,
            tension: 0.2,
            pointRadius: 2,
          },
          {
            label: "Upper 80% Band",
            data: upperSeries,
            borderColor: theme.bandBorder,
            backgroundColor: theme.bandBg,
            fill: "+1",
            pointRadius: 0,
          },
          {
            label: "Lower 80% Band",
            data: lowerSeries,
            borderColor: theme.bandBorder,
            fill: false,
            pointRadius: 0,
          },
          {
            label: "Point Forecast",
            data: fcSeries,
            borderColor: theme.fcBorder,
            borderDash: [5, 4],
            tension: 0.2,
            pointRadius: 2,
          },
          {
            label: "Projected Stockout Day",
            data: stockoutLineSeries,
            type: "bar",
            backgroundColor: theme.stockoutBg,
            barThickness: 4,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: {
            labels: {
              color: theme.text,
            },
          },
        },
        scales: {
          x: {
            ticks: { color: theme.text },
            grid: { color: theme.grid },
          },
          y: {
            beginAtZero: true,
            ticks: { color: theme.text },
            grid: { color: theme.grid },
          },
        },
      },
    });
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

  const tbody = document.getElementById("expiry-table-body");
  clearNode(tbody);
  appState.expiryRisks.risks.slice(0, 40).forEach((r) => {
    const tr = document.createElement("tr");
    tr.appendChild(tdText(r.batch_id));
    tr.appendChild(tdText(r.facility_name));
    tr.appendChild(tdText(r.medicine_name));
    tr.appendChild(tdText(r.qty));
    tr.appendChild(tdText(`${r.days_to_expiry}d (${r.expiry_date})`));
    tr.appendChild(tdText(r.projected_waste_units));
    tr.appendChild(tdText(fmtInr(r.waste_value)));

    const riskTd = document.createElement("td");
    riskTd.appendChild(makeBadge(r.risk_level, r.risk_level));
    tr.appendChild(riskTd);

    tr.appendChild(tdText(`${r.recommended_action}: ${r.action_rationale}`));
    tbody.appendChild(tr);
  });
}

/* ---------- REDISTRIBUTION TAB & DIALOG ---------- */

function openDecisionDialog(proposal, actionType) {
  const dialog = document.getElementById("decision-dialog");
  appState.pendingDialog = { proposalId: proposal.id, actionType };

  document.getElementById("dialog-title").textContent =
    actionType === "approve" ? `Approve ${proposal.id}` : `Reject ${proposal.id}`;
  document.getElementById("dialog-subtitle").textContent =
    `${proposal.medicine_name}: ${pluralize(proposal.qty, "unit")} (${proposal.from_facility_name} → ${proposal.to_facility_name})`;
  document.getElementById("decision-approver").value = "";
  document.getElementById("decision-reason").value = "";
  dialog.showModal();
}

function renderRedistributionTab() {
  const grid = document.getElementById("proposals-grid");
  clearNode(grid);

  if (appState.proposals.length === 0) {
    const p = document.createElement("p");
    p.textContent = "No redistribution proposals currently generated.";
    grid.appendChild(p);
  }

  appState.proposals.forEach((prop) => {
    const card = document.createElement("article");
    card.className = "proposal-card";

    const title = document.createElement("h3");
    title.textContent = `${prop.id}: ${prop.medicine_name}`;
    card.appendChild(title);

    card.appendChild(makeBadge(prop.status, prop.status));

    const ul = document.createElement("ul");
    ul.className = "proposal-meta";
    const lines = [
      `Route: ${prop.from_facility_name} → ${prop.to_facility_name} (${prop.transit_days}d transit)`,
      `Quantity: ${pluralize(prop.qty, "unit")} (Lots: ${prop.batch_ids.join(", ")})`,
      `Impact (Score ${prop.impact_score}): ${pluralize(prop.shortage_days_averted, "shortage day")} averted · ${pluralize(prop.waste_units_avoided, "waste unit")} avoided`,
      `Estimated Cost Saved: ${fmtInr(prop.cost_saved)}`,
    ];
    if (prop.reviewed_by) {
      lines.push(`Reviewed by ${prop.reviewed_by}: ${prop.review_reason}`);
    }
    lines.forEach((text) => {
      const li = document.createElement("li");
      li.textContent = text;
      ul.appendChild(li);
    });
    card.appendChild(ul);

    if (prop.status === "PENDING_APPROVAL") {
      const actions = document.createElement("div");
      actions.className = "proposal-actions";

      const approveBtn = document.createElement("button");
      approveBtn.type = "button";
      approveBtn.className = "btn btn-primary btn-sm";
      approveBtn.textContent = "Approve";
      approveBtn.addEventListener("click", () => openDecisionDialog(prop, "approve"));

      const rejectBtn = document.createElement("button");
      rejectBtn.type = "button";
      rejectBtn.className = "btn btn-danger btn-sm";
      rejectBtn.textContent = "Reject";
      rejectBtn.addEventListener("click", () => openDecisionDialog(prop, "reject"));

      actions.appendChild(approveBtn);
      actions.appendChild(rejectBtn);
      card.appendChild(actions);
    }

    grid.appendChild(card);
  });

  const auditBody = document.getElementById("audit-log-body");
  clearNode(auditBody);
  appState.auditLog.forEach((entry) => {
    const tr = document.createElement("tr");
    tr.appendChild(tdText(entry.timestamp));
    tr.appendChild(tdText(entry.proposal_id));

    const actTd = document.createElement("td");
    actTd.appendChild(makeBadge(entry.action, entry.action));
    tr.appendChild(actTd);

    tr.appendChild(tdText(entry.approver_name));
    tr.appendChild(tdText(entry.reason));
    tr.appendChild(tdText(entry.details));
    auditBody.appendChild(tr);
  });
}

/* ---------- PROCUREMENT TAB ---------- */

function renderProcurementTab() {
  if (!appState.procurement) return;

  const recBody = document.getElementById("procurement-table-body");
  clearNode(recBody);
  appState.procurement.recommendations.forEach((r) => {
    const tr = document.createElement("tr");
    tr.appendChild(tdText(r.id));
    tr.appendChild(tdText(r.facility_name));
    tr.appendChild(tdText(r.medicine_name));
    tr.appendChild(tdText(r.supplier_name));
    tr.appendChild(tdText(r.stock_on_hand));
    tr.appendChild(tdText(`${r.safety_stock} / ${r.reorder_point}`));
    tr.appendChild(tdText(`${r.order_qty} ${r.unit}`));
    tr.appendChild(tdText(fmtInr(r.estimated_cost)));
    tr.appendChild(tdText(r.order_by_date));

    const prioTd = document.createElement("td");
    prioTd.appendChild(makeBadge(r.priority, r.priority));
    tr.appendChild(prioTd);

    recBody.appendChild(tr);
  });

  const poBody = document.getElementById("consolidated-po-body");
  clearNode(poBody);
  appState.procurement.consolidated_purchase_orders.forEach((po) => {
    const tr = document.createElement("tr");
    tr.appendChild(tdText(po.po_reference));
    tr.appendChild(tdText(po.supplier_name));
    tr.appendChild(tdText(po.medicine_name));
    tr.appendChild(tdText(`${po.total_order_qty} ${po.unit}`));
    tr.appendChild(tdText(fmtInr(po.total_estimated_cost)));
    tr.appendChild(tdText(po.earliest_order_by_date));

    const prioTd = document.createElement("td");
    prioTd.appendChild(makeBadge(po.highest_priority, po.highest_priority));
    tr.appendChild(prioTd);

    poBody.appendChild(tr);
  });
}

/* ---------- ASK AI TAB ---------- */

function renderAiExplanation(resp) {
  const sourceBadge = document.getElementById("ai-source-badge");
  sourceBadge.textContent = resp.source === "gemini" ? "Gemini" : "Rule-based";
  sourceBadge.hidden = false;

  const cachedBadge = document.getElementById("ai-cached-badge");
  cachedBadge.hidden = !resp.cached;

  document.getElementById("ai-answer-summary").textContent = resp.summary;
  document.getElementById("ai-answer-body").hidden = false;

  const whyList = document.getElementById("ai-why-list");
  clearNode(whyList);
  resp.why_shortage_may_occur.forEach((item) => {
    const li = document.createElement("li");
    li.textContent = item;
    whyList.appendChild(li);
  });

  const facList = document.getElementById("ai-facilities-list");
  clearNode(facList);
  resp.affected_facilities.forEach((f) => {
    const li = document.createElement("li");
    li.textContent = f;
    facList.appendChild(li);
  });

  const actBody = document.getElementById("ai-actions-body");
  clearNode(actBody);
  resp.recommended_actions.forEach((a) => {
    const tr = document.createElement("tr");
    tr.appendChild(tdText(a.action));
    tr.appendChild(tdText(a.expected_impact));
    tr.appendChild(tdText(a.owner));
    actBody.appendChild(tr);
  });

  document.getElementById("ai-confidence-caveats").textContent =
    `Confidence: ${resp.confidence.toUpperCase()} — ${resp.caveats}`;

  document.getElementById("ai-facts-pre").textContent = JSON.stringify(
    resp.facts_used || {},
    null,
    2
  );
}

/* ---------- WHAT-IF SIMULATOR ---------- */

function renderWhatIfDiff(res) {
  document.getElementById("what-if-summary").textContent =
    `Scenario for ${res.medicine_name} at ${res.facility_name}: ` +
    `demand ${res.demand_change_pct >= 0 ? "+" : ""}${res.demand_change_pct}%, ` +
    `supplier delay +${res.supplier_delay_days}d.`;
  document.getElementById("what-if-diff-wrap").hidden = false;

  const tbody = document.getElementById("what-if-diff-body");
  clearNode(tbody);

  const bDays = res.baseline_stockout.days_to_stockout === null ? ">30d" : `${res.baseline_stockout.days_to_stockout}d`;
  const sDays = res.simulated_stockout.days_to_stockout === null ? ">30d" : `${res.simulated_stockout.days_to_stockout}d`;
  const daysDiff = res.days_to_stockout_delta === null ? "N/A" : `${res.days_to_stockout_delta >= 0 ? "+" : ""}${res.days_to_stockout_delta}d`;

  const bProb = `${Math.round(res.baseline_stockout.probability_within_lead_time * 100)}%`;
  const sProb = `${Math.round(res.simulated_stockout.probability_within_lead_time * 100)}%`;
  const pDelta = `${res.probability_delta >= 0 ? "+" : ""}${Math.round(res.probability_delta * 100)}%`;

  const rows = [
    ["Days to Stockout", bDays, sDays, daysDiff],
    ["Stockout Status", res.baseline_stockout.status, res.simulated_stockout.status, res.status_changed ? "Changed" : "Unchanged"],
    ["Lead-Time Risk", bProb, sProb, pDelta],
    ["Medicine Transfers Count", String(res.baseline_transfers_count), String(res.simulated_transfers_count), `${res.simulated_transfers_count - res.baseline_transfers_count >= 0 ? "+" : ""}${res.simulated_transfers_count - res.baseline_transfers_count}`],
    ["Facility Transfer Qty", String(res.baseline_transfer_qty), String(res.simulated_transfer_qty), `${res.simulated_transfer_qty - res.baseline_transfer_qty >= 0 ? "+" : ""}${res.simulated_transfer_qty - res.baseline_transfer_qty}`],
    ["Procurement Order Qty", String(res.baseline_order_qty), String(res.simulated_order_qty), `${res.order_qty_delta >= 0 ? "+" : ""}${res.order_qty_delta}`],
    ["Estimated Order Cost", fmtInr(res.baseline_estimated_cost), fmtInr(res.simulated_estimated_cost), `${res.cost_delta >= 0 ? "+" : "-"}${fmtInr(Math.abs(res.cost_delta))}`],
  ];

  rows.forEach(([metric, baseVal, simVal, diffVal]) => {
    const tr = document.createElement("tr");
    tr.appendChild(tdText(metric));
    tr.appendChild(tdText(baseVal));
    tr.appendChild(tdText(simVal));
    tr.appendChild(tdText(diffVal));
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
  if (btn) btn.disabled = true;
  if (headlineEl) headlineEl.textContent = "Generating daily briefing...";

  try {
    const data = await fetchJson("/api/ai/briefing");
    headlineEl.textContent = data.headline;

    const srcBadge = document.getElementById("briefing-source-badge");
    srcBadge.textContent = data.source === "gemini" ? "Gemini" : "Rule-based";
    srcBadge.hidden = false;

    const cacheBadge = document.getElementById("briefing-cached-badge");
    cacheBadge.hidden = !data.cached;

    clearNode(listEl);
    data.bullets.forEach((bullet) => {
      const li = document.createElement("li");
      li.textContent = bullet;
      listEl.appendChild(li);
    });

    document.getElementById("briefing-facts-pre").textContent = JSON.stringify(
      data.facts_used || {},
      null,
      2
    );
    document.getElementById("briefing-facts-details").hidden = false;
    try {
      const aiStatus = await fetchJson("/api/ai/status");
      updateAiStatusIndicator(aiStatus);
    } catch (_ignored) {
      updateAiStatusIndicator({ gemini_configured: data.source === "gemini", last_source: data.source });
    }
  } catch (err) {
    headlineEl.textContent = `Briefing unavailable: ${err.message}`;
  } finally {
    if (btn) btn.disabled = false;
  }
}

/* ---------- BOOTSTRAP & REFRESH ---------- */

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

  appState.facilities = facilities;
  appState.medicines = medicines;
  appState.riskOverview = riskOverview;
  appState.stockouts = stockouts;
  appState.expiryRisks = expiryRisks;
  appState.proposals = proposals;
  appState.auditLog = auditLog;
  appState.procurement = procurement;
  if (aiStatus) {
    updateAiStatusIndicator(aiStatus);
  }

  renderOverviewKpis();
  renderBriefMatrix();
  renderRiskHeatmap();
  renderNetworkMap();
  renderStockoutsTable();
  renderExpiryTab();
  renderRedistributionTab();
  renderProcurementTab();
}

async function initApp() {
  wireTabs();
  wireStockoutSorting();

  document.getElementById("run-brief-analysis-btn").addEventListener("click", runBriefAnalysisWalkthrough);
  document.getElementById("refresh-briefing-btn").addEventListener("click", loadDailyBriefing);

  const toggleMapListBtn = document.getElementById("toggle-map-list-btn");
  toggleMapListBtn.addEventListener("click", () => {
    const srBox = document.getElementById("map-sr-alternative");
    const isExpanded = toggleMapListBtn.getAttribute("aria-pressed") === "true";
    const nextExpanded = !isExpanded;
    toggleMapListBtn.setAttribute("aria-pressed", String(nextExpanded));
    toggleMapListBtn.textContent = nextExpanded ? "Hide Text List" : "Show Text List";
    if (nextExpanded) {
      srBox.classList.remove("sr-only");
      srBox.classList.add("map-text-list-visible");
    } else {
      srBox.classList.add("sr-only");
      srBox.classList.remove("map-text-list-visible");
    }
  });

  const qInput = document.getElementById("ai-question-input");
  const qCount = document.getElementById("question-char-count");
  qInput.addEventListener("input", () => {
    qCount.textContent = `${qInput.value.length} / 500 characters`;
  });

  document.getElementById("ask-ai-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const btn = document.getElementById("ask-ai-submit-btn");
    btn.disabled = true;
    setError("");
    setStatus("Querying AI analyst...");
    try {
      const resp = await fetchJson("/api/ai/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: qInput.value.trim() }),
      });
      renderAiExplanation(resp);
      try {
        updateAiStatusIndicator(await fetchJson("/api/ai/status"));
      } catch (_ignored) {
        updateAiStatusIndicator({ gemini_configured: resp.source === "gemini", last_source: resp.source });
      }
      setStatus("AI response received.");
    } catch (err) {
      setError(`Ask AI failed: ${err.message}`);
      setStatus("Ask AI failed.");
    } finally {
      btn.disabled = false;
    }
  });

  document.getElementById("explain-pair-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const fid = document.getElementById("ai-facility-select").value;
    const mid = document.getElementById("ai-medicine-select").value;
    const btn = document.getElementById("explain-pair-btn");
    btn.disabled = true;
    setError("");
    setStatus(`Explaining ${fid} / ${mid}...`);
    try {
      const resp = await fetchJson(`/api/ai/explain/${encodeURIComponent(fid)}/${encodeURIComponent(mid)}`);
      renderAiExplanation(resp);
      try {
        updateAiStatusIndicator(await fetchJson("/api/ai/status"));
      } catch (_ignored) {
        updateAiStatusIndicator({ gemini_configured: resp.source === "gemini", last_source: resp.source });
      }
      setStatus(`Explanation loaded for ${fid} / ${mid}.`);
    } catch (err) {
      setError(`Explanation failed: ${err.message}`);
      setStatus("Explanation failed.");
    } finally {
      btn.disabled = false;
    }
  });

  const dialog = document.getElementById("decision-dialog");
  document.getElementById("decision-cancel-btn").addEventListener("click", () => {
    appState.pendingDialog = null;
    dialog.close();
  });

  document.getElementById("decision-form").addEventListener("submit", async (event) => {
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
      await fetchJson(
        `/api/redistribution/proposals/${encodeURIComponent(proposalId)}/${actionType}`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ approver_name: approverName, reason }),
        }
      );
      dialog.close();
      appState.pendingDialog = null;
      await refreshAllData();
      const selFac = document.getElementById("stockout-facility-select").value;
      const selMed = document.getElementById("stockout-medicine-select").value;
      if (selFac && selMed) {
        await loadStockoutDetailChart(selFac, selMed);
      }
      setStatus(`Proposal ${proposalId} ${actionType}d and predictions refreshed.`);
    } catch (err) {
      setError(`Decision failed: ${err.message}`);
      setStatus("Decision submission failed.");
    } finally {
      confirmBtn.disabled = false;
    }
  });

  document.getElementById("what-if-form").addEventListener("submit", async (event) => {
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
    } catch (err) {
      setError(`Simulation failed: ${err.message}`);
      setStatus("Simulation failed.");
    } finally {
      btn.disabled = false;
    }
  });

  try {
    await refreshAllData();
    const stockFacSel = document.getElementById("stockout-facility-select");
    const stockMedSel = document.getElementById("stockout-medicine-select");
    const aiFacSel = document.getElementById("ai-facility-select");
    const aiMedSel = document.getElementById("ai-medicine-select");
    const simFacSel = document.getElementById("sim-facility");
    const simMedSel = document.getElementById("sim-medicine");

    populateSelect(stockFacSel, appState.facilities, (f) => `${f.id} — ${f.name}`);
    populateSelect(stockMedSel, appState.medicines, (m) => `${m.id} — ${m.name}`);
    populateSelect(aiFacSel, appState.facilities, (f) => `${f.id} — ${f.name}`);
    populateSelect(aiMedSel, appState.medicines, (m) => `${m.id} — ${m.name}`);
    populateSelect(simFacSel, appState.facilities, (f) => `${f.id} — ${f.name}`);
    populateSelect(simMedSel, appState.medicines, (m) => `${m.id} — ${m.name}`);

    stockFacSel.addEventListener("change", () =>
      loadStockoutDetailChart(stockFacSel.value, stockMedSel.value)
    );
    stockMedSel.addEventListener("change", () =>
      loadStockoutDetailChart(stockFacSel.value, stockMedSel.value)
    );

    await loadStockoutDetailChart(stockFacSel.value, stockMedSel.value);
    await loadDailyBriefing();
    setStatus("MedSupply AI ready.");
  } catch (err) {
    setError(`Initialization failed: ${err.message}`);
    setStatus("Failed to load supply data.");
  }
}

document.addEventListener("DOMContentLoaded", initApp);
