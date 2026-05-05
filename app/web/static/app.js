async function postJSON(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: body ? JSON.stringify(body) : "{}",
  });
  return await res.json();
}

async function getJSON(url) {
  const res = await fetch(url);
  return await res.json();
}

function fmtScores(scores) {
  const rows = Object.entries(scores)
    .sort((a, b) => b[1] - a[1])
    .map(([seat, sc]) => `${seat.padEnd(4)}  score=${sc.toFixed(2)}`);
  return rows.join("\n");
}

function fmtEvents(events) {
  const rows = events.map((e) => {
    const t = new Date(e.ts_ms).toLocaleTimeString();
    const sev = e.severity.toFixed(2);
    return `${t}  ${e.seat_id}  ${e.roll} ${e.name}\n  ${e.event_type}  severity=${sev}\n`;
  });
  return rows.join("\n");
}

async function refresh() {
  const s = await getJSON("/api/scores");
  document.getElementById("scores").textContent = fmtScores(s.scores || {});

  const e = await getJSON("/api/events?limit=50");
  document.getElementById("events").textContent = fmtEvents(e.events || []);
}

async function init() {
  const rd = await getJSON("/api/run_dir");
  document.getElementById("metaRun").textContent = `Run: ${rd.run_dir}`;

  document.getElementById("btnStart").addEventListener("click", async () => {
    await postJSON("/api/start");
    await refresh();
  });
  document.getElementById("btnStop").addEventListener("click", async () => {
    await postJSON("/api/stop");
  });
  document.getElementById("btnReport").addEventListener("click", async () => {
    const r = await postJSON("/api/report");
    alert(`Report generated:\n${r.paths.report_html}\n${r.paths.report_json}`);
  });

  // Keep UI fresh
  setInterval(refresh, 1000);
  await refresh();
}

init();

