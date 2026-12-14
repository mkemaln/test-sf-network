"use strict";

const state = {
  snapshot: null,
  models: [],
  cy: null,
  selectedProtectedSwitches: new Set(),
  selectedProtectedLinks: new Set(),
};

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const text = await response.text();
  const body = text ? JSON.parse(text) : {};
  if (!response.ok) {
    throw new Error(body.detail || `${response.status} ${response.statusText}`);
  }
  return body;
}

function post(path, payload) {
  return api(path, { method: "POST", body: JSON.stringify(payload ?? {}) });
}

function $(id) { return document.getElementById(id); }

function fmtPercent(value) {
  if (value === null || value === undefined) return "\u2013";
  return `${(100 * Number(value)).toFixed(1)}%`;
}

function fmtSeconds(value) {
  if (value === null || value === undefined) return "\u2013";
  return `${Number(value).toFixed(2)} s`;
}

function flash(text, kind = "") {
  const el = $("message");
  el.textContent = text;
  el.className = `message ${kind}`;
  if (text) setTimeout(() => { if (el.textContent === text) el.className = "message"; }, 4000);
}

async function guard(fn) {
  try {
    await fn();
    await refresh();
  } catch (error) {
    flash(error.message, "error");
  }
}

function renderStatus(snap) {
  const el = $("status");
  const stateName = snap.state;
  let cls = "status";
  if (["RUNNING"].includes(stateName)) cls += " ok";
  else if (["PAUSED", "AWAITING_APPROVAL", "CALIBRATING", "READY"].includes(stateName)) cls += " warn";
  else if (["UNSAFE", "ERROR"].includes(stateName)) cls += " bad";
  el.textContent = `${stateName} \u00b7 ${snap.mode}`;
  el.className = cls;
}

function renderSessionMeta(snap) {
  const el = $("session-meta");
  el.textContent = `session ${snap.session_id || "\u2013"} \u00b7 log ${snap.log_path || "\u2013"}`;
}

function renderMetrics(snap) {
  $("m-state").textContent = snap.state;
  $("m-mode").textContent = snap.mode;
  $("m-avail").textContent = fmtPercent(snap.metrics.availability);
  $("m-ttr").textContent = snap.failure.recovery_time_s === null ? "\u2013" : fmtSeconds(snap.failure.recovery_time_s);
  const decision = snap.last_decision;
  $("m-decision").textContent = decision
    ? `${decision.action.demand ?? "no-op"} \u2192 ${decision.action.path ?? "-"} (${decision.execution})`
    : "\u2013";
  const health = snap.health;
  $("m-poll").textContent = health.last_poll_ok
    ? `ok${health.last_poll_age_s !== null ? ` (${health.last_poll_age_s}s ago)` : ""}`
    : `${health.consecutive_poll_failures} failures`;
}

function renderDemands(snap) {
  const container = $("demands");
  container.innerHTML = "";
  for (const [id, paths] of Object.entries(snap.paths)) {
    const activeIndex = snap.active_paths[id];
    const qos = snap.qos[id] || {};
    const recovered = snap.metrics.recovered[id] ? "recovered" : "in progress";
    const div = document.createElement("div");
    div.className = `demand ${id}`;
    const active = paths.find((p) => p.index === activeIndex);
    const route = active ? active.switches.join(" \u2192 ") : "\u2013";
    div.innerHTML = `
      <div class="top"><span>${id.toUpperCase()} &middot; active p${activeIndex ?? "\u2013"}</span><span>${qos.valid === false ? "invalid telemetry" : recovered}</span></div>
      <div class="route">${route}</div>
      <div class="qos">
        <span>RTT ${qos.rtt_s ? (qos.rtt_s * 1000).toFixed(1) + " ms" : "\u2013"}</span>
        <span>loss ${fmtPercent(qos.loss)}</span>
        <span>delivered ${fmtPercent(qos.delivered_ratio)}</span>
        <span>source ${qos.source || "\u2013"}</span>
        <span>hops ${active ? active.hops : "\u2013"}</span>
        <span>delay ${active ? active.delay_ms + " ms" : "\u2013"}</span>
      </div>`;
    container.appendChild(div);
  }
}

function renderProtected(snap) {
  const switches = snap.guardrails.protected_switches || [];
  const links = snap.guardrails.protected_links || [];
  const container = $("protected");
  container.innerHTML = "";
  const topology = state.snapshot;
  const allSwitches = ["s1", "s2", "s3", "s4", "s5", "s6"];
  const allLinks = (snap.links || []).map((l) => [l.a, l.b]);
  for (const sw of allSwitches) {
    const chip = document.createElement("span");
    chip.className = `chip ${switches.includes(sw) ? "on" : ""}`;
    chip.textContent = sw;
    chip.onclick = () => {
      const next = switches.includes(sw) ? switches.filter((s) => s !== sw) : [...switches, sw];
      guard(() => post("/api/guardrails/protect", { switches: next, links }));
    };
    container.appendChild(chip);
  }
  for (const [a, b] of allLinks) {
    const key = `${a}-${b}`;
    const isOn = links.some((l) => (l[0] === a && l[1] === b) || (l[0] === b && l[1] === a));
    const chip = document.createElement("span");
    chip.className = `chip ${isOn ? "on" : ""}`;
    chip.textContent = key;
    chip.onclick = () => {
      const next = isOn
        ? links.filter((l) => !((l[0] === a && l[1] === b) || (l[0] === b && l[1] === a)))
        : [...links, [a, b]];
      guard(() => post("/api/guardrails/protect", { switches, links: next }));
    };
    container.appendChild(chip);
  }
}

function renderFailure(snap) {
  const fail = snap.failure;
  const el = $("failure-state");
  if (fail.injected) {
    el.textContent = `link ${fail.link.join("-")} down at ${Number(fail.onset_s).toFixed(1)}s \u00b7 ${fail.disrupting ? "disrupting active path" : "NON-DISRUPTING: no Traffic Demand uses this link, so no reroute is expected"}${fail.restored ? " (restored)" : ""}`;
  } else {
    el.textContent = "no active failure";
  }
}

function renderDecisions(snap) {
  const body = $("decisions");
  body.innerHTML = "";
  const records = (snap.recent_records || []).filter((r) => r.event === "DECISION").reverse();
  for (const record of records.slice(0, 12)) {
    const action = record.action || {};
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${(record.ts || "").split("T")[1] || ""}</td>
      <td>${action.demand ?? "no-op"}</td>
      <td>${action.path ?? "\u2013"}</td>
      <td><span class="tag ${record.guardrail}">${record.guardrail}</span></td>
      <td><span class="tag ${record.execution}">${record.execution}</span></td>
      <td>${record.latency_ms ?? "\u2013"} ms</td>
      <td>${record.reward ?? "\u2013"}</td>`;
    body.appendChild(tr);
  }
}

function renderAlerts(snap) {
  const list = $("alerts");
  list.innerHTML = "";
  const alerts = snap.health.alerts || [];
  if (!alerts.length) {
    list.innerHTML = '<li class="hint">No alerts.</li>';
    return;
  }
  for (const alert of alerts.slice(-8).reverse()) {
    const li = document.createElement("li");
    li.textContent = alert;
    list.appendChild(li);
  }
}

function renderApproval(snap) {
  const panel = $("approval");
  if (snap.state !== "AWAITING_APPROVAL" || !snap.proposal) {
    panel.classList.add("hidden");
    return;
  }
  panel.classList.remove("hidden");
  const p = snap.proposal;
  $("approval-detail").textContent = `Demand ${p.demand_id} \u2192 candidate path ${p.path_index} (raw action ${p.action}). Telemetry is frozen until you decide.`;
}

function renderControls(snap) {
  const busy = ["IDLE", "ERROR", "UNSAFE", "CALIBRATING"].includes(snap.state);
  $("btn-start-session").disabled = !["IDLE", "ERROR"].includes(snap.state);
  $("btn-reset").disabled = busy || snap.state === "IDLE";
  $("btn-start-agent").disabled = !["READY", "PAUSED"].includes(snap.state);
  $("btn-pause").disabled = !["RUNNING", "AWAITING_APPROVAL"].includes(snap.state);
  $("btn-kill").disabled = snap.state === "IDLE";
  $("mode-select").value = snap.mode;

  const demandSelect = $("manual-demand");
  const pathSelect = $("manual-path");
  if (demandSelect.options.length === 0) {
    Object.keys(snap.paths).forEach((id, index) => {
      const option = document.createElement("option");
      option.value = String(index);
      option.textContent = id.toUpperCase();
      demandSelect.appendChild(option);
    });
  }
  const demandIndex = Number(demandSelect.value || 0);
  const demandId = Object.keys(snap.paths)[demandIndex];
  const paths = snap.paths[demandId] || [];
  if (pathSelect.options.length !== paths.length) {
    pathSelect.innerHTML = "";
    for (const path of paths) {
      const option = document.createElement("option");
      option.value = String(path.index);
      option.textContent = `p${path.index} (${path.switches.join("\u2192")}, ${path.delay_ms}ms)`;
      pathSelect.appendChild(option);
    }
  }
  $("rollback-depth").textContent = `${(snap.rollback || []).length} change(s) in stack`;
}

function renderFailureLinkOptions(snap) {
  const select = $("failure-link");
  if (select.options.length) return;
  for (const link of snap.links || []) {
    const option = document.createElement("option");
    option.value = JSON.stringify([link.a, link.b]);
    option.textContent = `${link.a}\u2013${link.b}`;
    select.appendChild(option);
  }
}

function buildTopology(snap) {
  if (!window.cytoscape || state.cy) return;
  const elements = [];
  for (const sw of ["s1", "s2", "s3", "s4", "s5", "s6"]) {
    elements.push({ data: { id: sw, label: sw, kind: "switch" } });
  }
  const hostMap = { h1: "s1", h2: "s5", h3: "s6" };
  for (const [host, sw] of Object.entries(hostMap)) {
    elements.push({ data: { id: host, label: host, kind: "host" } });
    elements.push({ data: { id: `${host}-${sw}`, source: host, target: sw, kind: "hostlink" } });
  }
  for (const link of snap.links || []) {
    elements.push({ data: { id: `${link.a}-${link.b}`, source: link.a, target: link.b, kind: "link" } });
  }
  state.cy = cytoscape({
    container: $("topology"),
    elements,
    style: [
      { selector: 'node[kind="switch"]', style: { "background-color": "#2f7dff", label: "data(label)", color: "#e7ecff", "font-size": 11, "text-valign": "center", "text-halign": "center", width: 34, height: 34 } },
      { selector: 'node[kind="host"]', style: { "background-color": "#7fc4ff", label: "data(label)", color: "#0b1020", "font-size": 10, "text-valign": "center", "text-halign": "center", width: 26, height: 26 } },
      { selector: 'edge[kind="hostlink"]', style: { "line-color": "#2a3b60", width: 1.5, "curve-style": "bezier" } },
      { selector: 'edge[kind="link"]', style: { "line-color": "#35d07f", width: 3, "curve-style": "bezier", label: "data(id)", "font-size": 9, color: "#8ea0c8" } },
      { selector: 'edge.active-d1', style: { "line-color": "#2f7dff", width: 5 } },
      { selector: 'edge.active-d2', style: { "line-color": "#ff9f43", width: 5 } },
      { selector: 'edge.active-both', style: { "line-color": "#c07bff", width: 5 } },
      { selector: 'edge[health="yellow"]', style: { "line-color": "#f2c744" } },
      { selector: 'edge[health="red"]', style: { "line-color": "#ff5d6c", "line-style": "dashed" } },
    ],
    layout: { name: "cose", animate: false, padding: 20 },
  });
}

function updateTopology(snap) {
  buildTopology(snap);
  if (!state.cy) return;

  const edgeByPair = {};
  for (const link of snap.links || []) {
    const edgeId = `${link.a}-${link.b}`;
    edgeByPair[`${link.a}-${link.b}`] = edgeId;
    edgeByPair[`${link.b}-${link.a}`] = edgeId;
    const edge = state.cy.getElementById(edgeId);
    if (edge.length) edge.data("health", link.health);
  }

  state.cy.edges("[kind='link']").removeClass("active-d1 active-d2 active-both");
  const claims = {};
  for (const [demandId, paths] of Object.entries(snap.paths || {})) {
    const activeIndex = snap.active_paths[demandId];
    const active = (paths || []).find((path) => path.index === activeIndex);
    if (!active) continue;
    const links = active.links && active.links.length
      ? active.links
      : active.switches.slice(0, -1).map((sw, index) => [sw, active.switches[index + 1]]);
    for (const [a, b] of links) {
      const edgeId = edgeByPair[`${a}-${b}`];
      if (!edgeId) continue;
      (claims[edgeId] = claims[edgeId] || new Set()).add(demandId.toUpperCase());
    }
  }
  for (const [edgeId, demands] of Object.entries(claims)) {
    const edge = state.cy.getElementById(edgeId);
    if (!edge.length) continue;
    const cls = demands.size >= 2 ? "active-both" : (demands.has("D1") ? "active-d1" : "active-d2");
    edge.addClass(cls);
  }
}

function renderModels() {
  const select = $("model-select");
  select.innerHTML = "";
  if (!state.models.length) {
    const option = document.createElement("option");
    option.textContent = "no artifacts found";
    option.value = "";
    select.appendChild(option);
    return;
  }
  for (const model of state.models) {
    const option = document.createElement("option");
    option.value = model.path;
    option.textContent = `${model.path}${model.algorithm ? ` (${model.algorithm.toUpperCase()})` : ""}`;
    select.appendChild(option);
  }
  if (state.snapshot?.model?.path) select.value = state.snapshot.model.path;
}

async function refresh() {
  const [snap, models] = await Promise.all([api("/api/state"), api("/api/models")]);
  state.snapshot = snap;
  state.models = models.available || [];
  renderStatus(snap);
  renderSessionMeta(snap);
  renderMetrics(snap);
  renderDemands(snap);
  renderProtected(snap);
  renderFailure(snap);
  renderDecisions(snap);
  renderAlerts(snap);
  renderApproval(snap);
  renderControls(snap);
  renderFailureLinkOptions(snap);
  updateTopology(snap);
  if (!state.models.length || $("model-select").options.length !== state.models.length) renderModels();
}

function bind() {
  $("btn-start-session").onclick = () => guard(() => post("/api/session/start"));
  $("btn-reset").onclick = () => guard(() => post("/api/session/reset"));
  $("btn-start-agent").onclick = () => guard(() => post("/api/agent/start", { acknowledge_topology: $("ack-topology").checked }));
  $("btn-pause").onclick = () => guard(() => post("/api/agent/pause"));
  $("btn-kill").onclick = () => guard(() => post("/api/agent/kill"));
  $("mode-select").onchange = (event) => guard(() => post("/api/agent/mode", { mode: event.target.value }));
  $("btn-load-model").onclick = () => guard(() => post("/api/models/load", { path: $("model-select").value }));
  $("btn-inject").onclick = () => {
    const link = JSON.parse($("failure-link").value);
    const onset = $("failure-onset").value;
    guard(() => post("/api/failures/inject", { link, onset_s: onset ? Number(onset) : null }));
  };
  $("btn-random").onclick = () => guard(() => post("/api/failures/inject", {}));
  $("btn-restore").onclick = () => guard(() => post("/api/failures/restore"));
  $("btn-manual").onclick = async () => {
    const button = $("btn-manual");
    const resultLine = $("manual-result");
    button.disabled = true;
    try {
      const result = await post("/api/manual/reroute", {
        demand_index: Number($("manual-demand").value || 0),
        path_index: Number($("manual-path").value || 0),
        force: $("manual-force").checked,
      });
      let text = result.message || `manual reroute: ${result.execution}`;
      if (result.warning) text += ` \u00b7 WARNING: ${result.warning}`;
      resultLine.textContent = text;
      resultLine.className = `hint ${result.warning || result.execution !== "EXECUTED" ? "warn-text" : "ok-text"}`;
      flash(text, result.execution === "EXECUTED" && !result.warning ? "ok" : "error");
      await refresh();
    } catch (error) {
      resultLine.textContent = error.message;
      resultLine.className = "hint warn-text";
      flash(error.message, "error");
    } finally {
      button.disabled = false;
    }
  };
  $("btn-rollback").onclick = () => guard(() => post("/api/rollback", { count: Number($("rollback-count").value || 1) }));
  $("btn-approve").onclick = () => guard(() => post("/api/agent/approve"));
  $("btn-reject").onclick = () => guard(() => post("/api/agent/reject"));
}

document.addEventListener("DOMContentLoaded", () => {
  bind();
  refresh().catch((error) => flash(error.message, "error"));
  setInterval(() => refresh().catch((error) => flash(error.message, "error")), 1000);
});
