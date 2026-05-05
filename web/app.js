const $ = (id) => document.getElementById(id);

function fmtTs(ms) {
  const d = new Date(ms);
  return d.toLocaleTimeString();
}

const state = {
  connected: false,
  runActive: false,
  seats: [],
  events: [],
  activeProfile: "balanced",
  perf: {},
};

const ui = {
  seatsQueued: false,
  timelineQueued: false,
  perfQueued: false,
};
let wsHealthy = false;
let healthTimer = null;

function queueRender(kind, fn) {
  if (ui[kind]) return;
  ui[kind] = true;
  window.requestAnimationFrame(() => {
    ui[kind] = false;
    fn();
  });
}

function scoreTier(score) {
  const v = Number(score ?? 0);
  if (v > 50) return "risk";
  return "safe";
}

function showToast(message, type = "info", ttlMs = 2400) {
  const wrap = $("toastRegion");
  if (!wrap) return;
  const el = document.createElement("div");
  el.className = `toast toast-${type}`;
  el.textContent = String(message || "");
  wrap.appendChild(el);
  window.setTimeout(() => {
    el.classList.add("toast-hide");
    window.setTimeout(() => el.remove(), 200);
  }, ttlMs);
}

function debounce(fn, waitMs) {
  let t = null;
  return (...args) => {
    if (t) window.clearTimeout(t);
    t = window.setTimeout(() => fn(...args), waitMs);
  };
}

function renderSeats() {
  const wrap = $("seatList");
  wrap.innerHTML = "";

  if (!state.seats.length) {
    const empty = document.createElement("div");
    empty.className = "seatCard";
    empty.innerHTML =
      `<div class="seatRow"><div class="seatId">No seats loaded</div><div class="score">—</div></div>
       <div class="seatMeta">Seat map will be loaded from config once implemented.</div>`;
    wrap.appendChild(empty);
    return;
  }

  for (const s of state.seats) {
    const tier = scoreTier(s.score);
    const el = document.createElement("div");
    el.className = `seatCard seatCard-${tier}`;
    el.innerHTML = `
      <div class="seatRow">
        <div>
          <div class="seatId">${s.seat_id}</div>
          <div class="seatMeta">${(s.name || "—")} • ${(s.roll || "—")}</div>
        </div>
        <div class="score score-${tier}">${(s.score ?? 0).toFixed(1)}</div>
      </div>
      <div class="seatMeta">State: ${s.state || "Normal"} • Flags: ${(s.flags || []).join(", ") || "—"}</div>
    `;
    wrap.appendChild(el);
  }
}

function renderTimeline() {
  const wrap = $("timeline");
  const q = ($("filterQuery").value || "").toLowerCase();
  const t = $("filterType").value || "";

  wrap.innerHTML = "";
  const filtered = state.events.filter((e) => {
    if (t && e.type !== t) return false;
    if (!q) return true;
    const hay = `${e.seat_id} ${e.student?.name || ""} ${e.student?.roll || ""} ${e.type} ${e.description || ""}`.toLowerCase();
    return hay.includes(q);
  });

  if (!filtered.length) {
    const empty = document.createElement("div");
    empty.className = "event";
    empty.innerHTML =
      `<div class="eventTime">—</div>
       <div class="eventBody">
         <div class="eventTitle">No events yet</div>
         <div class="eventDesc">Alerts will appear here once detection is running.</div>
       </div>`;
    wrap.appendChild(empty);
    return;
  }

  for (const e of filtered.slice(-250).reverse()) {
    const sev = Number(e.severity ?? 0);
    const sevClass = sev >= 0.75 ? "event-critical" : sev >= 0.5 ? "event-high" : "";
    const el = document.createElement("div");
    el.className = `event ${sevClass}`;
    el.innerHTML = `
      <div class="eventTime">${fmtTs(e.ts_ms || Date.now())}</div>
      <div class="eventBody">
        <div class="eventTitle">${e.type} • ${e.seat_id}</div>
        <div class="eventDesc">${e.student?.name || "—"} (${e.student?.roll || "—"}) • severity=${e.severity ?? "—"} • ${(e.description || "")}</div>
      </div>
    `;
    wrap.appendChild(el);
  }
}

function renderPerf() {
  const box = $("perfBox");
  if (!box) return;
  const p = state.perf || {};
  const items = [
    ["Profile", p.profile ?? state.activeProfile ?? "—"],
    ["Model", p.model ?? "—"],
    ["Img Size", p.imgsz ?? "—"],
    ["FPS (EMA)", p.fps_ema != null ? Number(p.fps_ema).toFixed(1) : "—"],
    ["Infer ms (EMA)", p.infer_ms_ema != null ? Number(p.infer_ms_ema).toFixed(1) : "—"],
    ["Infer every N", p.inference_every_n_frames ?? "—"],
    ["Frame idx", p.frame_idx ?? "—"],
    ["Last infer ms", p.last_infer_ms != null ? Number(p.last_infer_ms).toFixed(1) : "—"],
  ];
  box.innerHTML = items
    .map(
      ([k, v]) => `<div class="perfItem"><div class="perfK">${k}</div><div class="perfV">${v}</div></div>`
    )
    .join("");
}

function setPill(id, text, kind) {
  const el = $(id);
  el.textContent = text;
  el.className = `pill ${kind || "pill-gray"}`;
}

async function pingHealth() {
  if (wsHealthy) return;
  try {
    const r = await fetch("/api/health");
    if (!r.ok) throw new Error("bad status");
    state.connected = true;
    setPill("serverStatus", "Connected", "pill-ok");
  } catch {
    state.connected = false;
    setPill("serverStatus", "Disconnected", "pill-danger");
  }
}

function connectWs() {
  const wsUrl = `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/api/ws`;
  const ws = new WebSocket(wsUrl);

  ws.onopen = () => {
    wsHealthy = true;
    state.connected = true;
    setPill("serverStatus", "Connected", "pill-ok");
  };
  ws.onclose = () => {
    wsHealthy = false;
    setPill("serverStatus", "Disconnected", "pill-danger");
    window.setTimeout(connectWs, 1000);
  };
  ws.onmessage = (msg) => {
    try {
      const m = JSON.parse(msg.data);
      if (m.type === "status") {
        const st = m.data || {};
        state.runActive = !!st.run_active;
        $("btnStart").disabled = state.runActive;
        $("btnStop").disabled = !state.runActive;
        $("btnExport").disabled = state.runActive;
        setPill("runStatus", state.runActive ? "Run: active" : "Run: stopped", state.runActive ? "pill-warn" : "pill-gray");
        if (Array.isArray(st.seats)) state.seats = st.seats;
        if (st.perf) state.perf = st.perf;
        queueRender("seatsQueued", renderSeats);
        queueRender("perfQueued", renderPerf);
        if (st.error) {
          console.warn("Run error:", st.error);
          setPill("runStatus", `Run: error`, "pill-danger");
        }
      } else if (m.type === "event") {
        state.events.push(m.data);
        if (state.events.length > 1000) state.events = state.events.slice(-1000);
        queueRender("timelineQueued", renderTimeline);
      }
    } catch {
      // ignore
    }
  };

  return ws;
}

async function postJson(url) {
  const r = await fetch(url, { method: "POST" });
  let data = {};
  try {
    data = await r.json();
  } catch {
    data = { ok: false, error: `non_json_response:${r.status}` };
  }
  if (!r.ok && data.ok == null) data.ok = false;
  return data;
}

async function postJsonBody(url, body) {
  const r = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
  });
  let data = {};
  try {
    data = await r.json();
  } catch {
    data = { ok: false, error: `non_json_response:${r.status}` };
  }
  if (!r.ok && data.ok == null) data.ok = false;
  return data;
}

async function withBusy(btnId, labelBusy, fn) {
  const btn = $(btnId);
  if (!btn) return await fn();
  const prev = btn.textContent;
  btn.disabled = true;
  btn.textContent = labelBusy;
  try {
    return await fn();
  } finally {
    btn.textContent = prev;
  }
}

async function loadProfileState() {
  try {
    const r = await fetch("/api/config/profile");
    const out = await r.json();
    if (!out.ok) return;
    const sel = $("profileSelect");
    if (Array.isArray(out.profiles) && out.profiles.length) {
      sel.innerHTML = "";
      for (const p of out.profiles) {
        const op = document.createElement("option");
        op.value = p;
        op.textContent = p;
        sel.appendChild(op);
      }
    }
    state.activeProfile = out.active_profile || "balanced";
    sel.value = state.activeProfile;
  } catch {
    // ignore
  }
}

function wireControls() {
  $("btnClear").onclick = () => {
    $("filterQuery").value = "";
    $("filterType").value = "";
    renderTimeline();
  };

  const debouncedTimeline = debounce(() => renderTimeline(), 120);
  $("filterQuery").oninput = () => debouncedTimeline();
  $("filterType").onchange = () => renderTimeline();

  $("btnStart").onclick = async () => {
    const out = await withBusy("btnStart", "Starting...", async () => postJson("/api/run/start"));
    if (!out.ok) showToast(`Start failed: ${out.error || "unknown"}`, "error");
    else showToast("Run started", "ok");
  };
  $("btnStop").onclick = async () => {
    const out = await withBusy("btnStop", "Stopping...", async () => postJson("/api/run/stop"));
    if (!out.ok) showToast(`Stop failed: ${out.error || "unknown"}`, "error");
    else showToast("Run stopped", "ok");
  };
  $("btnExport").onclick = async () => {
    const res = await withBusy("btnExport", "Exporting...", async () => postJson("/api/run/report"));
    if (res.ok && res.report_html) {
      showToast(`Report generated: ${res.report_html}`, "ok", 3200);
    } else {
      showToast(`Report error: ${res.error || "unknown"}`, "error", 3200);
    }
  };

  $("btnApplyProfile").onclick = async () => {
    const p = $("profileSelect").value;
    const out = await withBusy("btnApplyProfile", "Applying...", async () => postJsonBody("/api/config/profile", { profile: p }));
    if (out.ok) {
      state.activeProfile = out.active_profile || p;
      showToast(`Profile set to "${state.activeProfile}" (restart run to apply)`, "ok", 3000);
    } else {
      showToast(`Profile update failed: ${out.error || "unknown"}`, "error", 3000);
    }
  };
}

async function bootstrap() {
  wireControls();
  await pingHealth();
  await loadProfileState();
  connectWs();
  renderSeats();
  renderPerf();
  renderTimeline();
  healthTimer = window.setInterval(pingHealth, 1500);
}

bootstrap();

