const snap = document.getElementById("snap");
const canvas = document.getElementById("overlay");
const ctx = canvas.getContext("2d");
const seatsEl = document.getElementById("seats");

const state = {
  imgW: 0,
  imgH: 0,
  drawing: false,
  start: null,
  rects: [],
  selected: -1,
};

function fitCanvas() {
  const r = snap.getBoundingClientRect();
  canvas.width = Math.floor(r.width);
  canvas.height = Math.floor(r.height);
  draw();
}

function toImgCoords(x, y) {
  const r = snap.getBoundingClientRect();
  const nx = (x - r.left) / r.width;
  const ny = (y - r.top) / r.height;
  return {
    x: Math.max(0, Math.min(state.imgW - 1, Math.round(nx * state.imgW))),
    y: Math.max(0, Math.min(state.imgH - 1, Math.round(ny * state.imgH))),
  };
}

function draw() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.lineWidth = 2;

  for (let i = 0; i < state.rects.length; i++) {
    const rr = state.rects[i];
    const color = i === state.selected ? "rgba(255,204,102,0.95)" : "rgba(110,168,255,0.9)";
    const r = snap.getBoundingClientRect();
    const sx1 = (rr.x1 / state.imgW) * r.width;
    const sy1 = (rr.y1 / state.imgH) * r.height;
    const sx2 = (rr.x2 / state.imgW) * r.width;
    const sy2 = (rr.y2 / state.imgH) * r.height;
    ctx.strokeStyle = color;
    ctx.strokeRect(sx1, sy1, sx2 - sx1, sy2 - sy1);
    ctx.fillStyle = color;
    ctx.font = "12px ui-sans-serif, system-ui, Segoe UI, Roboto, Arial";
    ctx.fillText(rr.seat_id || `Seat${i + 1}`, sx1 + 6, Math.max(14, sy1 - 6));
  }
}

function renderList() {
  seatsEl.innerHTML = "";
  if (!state.rects.length) {
    const d = document.createElement("div");
    d.className = "seatItem";
    d.innerHTML = `<div class="small">No seats. Capture a snapshot and draw rectangles.</div>`;
    seatsEl.appendChild(d);
    document.getElementById("btnSave").disabled = true;
    document.getElementById("btnAutoFitAll").disabled = true;
    return;
  }

  for (let i = 0; i < state.rects.length; i++) {
    const rr = state.rects[i];
    const el = document.createElement("div");
    el.className = "seatItem";
    el.onclick = (evt) => {
      // Do not steal focus from input fields/buttons while editing.
      if (evt.target && evt.target.closest && evt.target.closest("input,button,label,textarea,select")) {
        return;
      }
      state.selected = i;
      draw();
      renderList();
    };
    el.innerHTML = `
      <div><b>${rr.seat_id || `Seat${i + 1}`}</b> <span class="small">(${rr.x1},${rr.y1})–(${rr.x2},${rr.y2})</span></div>
      <div class="row" style="margin-top:8px">
        <input class="input" placeholder="Seat ID (e.g. A1)" value="${rr.seat_id || ""}" data-k="seat_id" />
        <input class="input" placeholder="Student name" value="${rr.name || ""}" data-k="name" />
        <input class="input" placeholder="Roll number" value="${rr.roll || ""}" data-k="roll" />
      </div>
      <div class="row" style="margin-top:8px">
        <button class="btn btn-tertiary" data-act="autofit">Auto-fit</button>
        <button class="btn btn-tertiary" data-act="delete">Delete</button>
      </div>
    `;
    el.querySelectorAll("input").forEach((inp) => {
      inp.addEventListener("click", (e) => e.stopPropagation());
      inp.addEventListener("mousedown", (e) => e.stopPropagation());
      inp.addEventListener("input", (e) => {
        const k = inp.getAttribute("data-k");
        state.rects[i][k] = inp.value;
        draw();
      });
    });
    el.querySelector("[data-act=delete]").onclick = (e) => {
      e.stopPropagation();
      state.rects.splice(i, 1);
      state.selected = -1;
      draw();
      renderList();
    };
    el.querySelector("[data-act=autofit]").onclick = async (e) => {
      e.stopPropagation();
      const rr = state.rects[i];
      const resp = await fetch("/api/calibration/suggest_seat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ rect: { x1: rr.x1, y1: rr.y1, x2: rr.x2, y2: rr.y2 } }),
      });
      const out = await resp.json().catch(() => ({}));
      if (!resp.ok || !out.ok) {
        alert(`Auto-fit failed: ${out.error || resp.status}`);
        return;
      }
      if (!out.seat) {
        alert("No person detected to auto-fit. Try better lighting / ensure student visible.");
        return;
      }
      state.rects[i].x1 = out.seat.x1;
      state.rects[i].y1 = out.seat.y1;
      state.rects[i].x2 = out.seat.x2;
      state.rects[i].y2 = out.seat.y2;
      state.selected = i;
      draw();
      renderList();
    };
    if (i === state.selected) el.style.borderColor = "rgba(255,204,102,0.6)";
    seatsEl.appendChild(el);
  }

  document.getElementById("btnSave").disabled = false;
  document.getElementById("btnAutoFitAll").disabled = false;
}

canvas.addEventListener("mousedown", (e) => {
  if (!state.imgW) return;
  state.drawing = true;
  state.start = toImgCoords(e.clientX, e.clientY);
});

canvas.addEventListener("mousemove", (e) => {
  if (!state.drawing || !state.start) return;
  const p = toImgCoords(e.clientX, e.clientY);
  const x1 = Math.min(state.start.x, p.x);
  const y1 = Math.min(state.start.y, p.y);
  const x2 = Math.max(state.start.x, p.x);
  const y2 = Math.max(state.start.y, p.y);
  state.selected = -1;
  draw();
  const r = snap.getBoundingClientRect();
  ctx.strokeStyle = "rgba(255,204,102,0.95)";
  ctx.lineWidth = 2;
  ctx.strokeRect((x1 / state.imgW) * r.width, (y1 / state.imgH) * r.height, ((x2 - x1) / state.imgW) * r.width, ((y2 - y1) / state.imgH) * r.height);
});

canvas.addEventListener("mouseup", (e) => {
  if (!state.drawing || !state.start) return;
  state.drawing = false;
  const p = toImgCoords(e.clientX, e.clientY);
  const x1 = Math.min(state.start.x, p.x);
  const y1 = Math.min(state.start.y, p.y);
  const x2 = Math.max(state.start.x, p.x);
  const y2 = Math.max(state.start.y, p.y);
  state.start = null;
  if (x2 - x1 < 20 || y2 - y1 < 20) return;
  state.rects.push({ seat_id: "", name: "", roll: "", x1, y1, x2, y2 });
  state.selected = state.rects.length - 1;
  draw();
  renderList();
});

window.addEventListener("keydown", (e) => {
  if (e.key === "Delete" && state.selected >= 0) {
    state.rects.splice(state.selected, 1);
    state.selected = -1;
    draw();
    renderList();
  }
});

document.getElementById("btnClear").onclick = () => {
  state.rects = [];
  state.selected = -1;
  draw();
  renderList();
};

document.getElementById("btnSnap").onclick = async () => {
  const r = await fetch("/api/calibration/snapshot");
  if (!r.ok) {
    alert("Snapshot failed. Make sure webcam is available.");
    return;
  }
  const blob = await r.blob();
  const url = URL.createObjectURL(blob);
  snap.onload = () => {
    state.imgW = snap.naturalWidth;
    state.imgH = snap.naturalHeight;
    fitCanvas();
    renderList();
    document.getElementById("btnSuggest").disabled = false;
  };
  snap.src = url;
};

document.getElementById("btnSuggest").onclick = async () => {
  if (!state.imgW || !state.imgH) {
    alert("Capture snapshot first.");
    return;
  }
  const r = await fetch("/api/calibration/suggest_seats", { method: "POST" });
  const out = await r.json().catch(() => ({}));
  if (!r.ok || !out.ok) {
    alert(`Auto-suggest failed: ${out.error || r.status}`);
    return;
  }
  const suggestions = Array.isArray(out.seats) ? out.seats : [];
  if (!suggestions.length) {
    alert("No person detected for auto-suggest. Try better lighting and full-body visibility.");
    return;
  }
  state.rects = suggestions.map((s, idx) => ({
    seat_id: String(s.seat_id || `S${idx + 1}`),
    name: "",
    roll: "",
    x1: Math.max(0, Math.min(state.imgW - 1, Number(s.x1 || 0))),
    y1: Math.max(0, Math.min(state.imgH - 1, Number(s.y1 || 0))),
    x2: Math.max(0, Math.min(state.imgW - 1, Number(s.x2 || 0))),
    y2: Math.max(0, Math.min(state.imgH - 1, Number(s.y2 || 0))),
  }));
  state.selected = state.rects.length ? 0 : -1;
  draw();
  renderList();
  alert(`Auto-suggested ${state.rects.length} seat box(es). Review and adjust before saving.`);
};

document.getElementById("btnAutoFitAll").onclick = async () => {
  if (!state.rects.length) {
    alert("No seats to auto-fit.");
    return;
  }
  const r = await fetch("/api/calibration/suggest_seats", { method: "POST" });
  const out = await r.json().catch(() => ({}));
  if (!r.ok || !out.ok) {
    alert(`Auto-fit all failed: ${out.error || r.status}`);
    return;
  }
  const suggestions = Array.isArray(out.seats) ? out.seats : [];
  if (!suggestions.length) {
    alert("No person detected for auto-fit. Improve lighting and make sure students are visible.");
    return;
  }

  // Preserve current identity fields, only update geometry.
  // Match by left-to-right order (best for classroom rows).
  const curIdx = state.rects
    .map((rr, i) => ({ i, cx: (rr.x1 + rr.x2) * 0.5 }))
    .sort((a, b) => a.cx - b.cx)
    .map((x) => x.i);
  const sug = suggestions
    .map((s) => ({ ...s, cx: (Number(s.x1 || 0) + Number(s.x2 || 0)) * 0.5 }))
    .sort((a, b) => a.cx - b.cx);

  const n = Math.min(curIdx.length, sug.length);
  for (let k = 0; k < n; k++) {
    const i = curIdx[k];
    const s = sug[k];
    state.rects[i].x1 = Math.max(0, Math.min(state.imgW - 1, Number(s.x1 || 0)));
    state.rects[i].y1 = Math.max(0, Math.min(state.imgH - 1, Number(s.y1 || 0)));
    state.rects[i].x2 = Math.max(0, Math.min(state.imgW - 1, Number(s.x2 || 0)));
    state.rects[i].y2 = Math.max(0, Math.min(state.imgH - 1, Number(s.y2 || 0)));
  }

  state.selected = n ? curIdx[0] : -1;
  draw();
  renderList();
  alert(`Auto-fit updated ${n} seat box(es). Review and save.`);
};

document.getElementById("btnSave").onclick = async () => {
  // Ensure stable, non-empty seat_ids (backend also auto-fills, this just makes it visible).
  for (let i = 0; i < state.rects.length; i++) {
    if (!String(state.rects[i].seat_id || "").trim()) {
      state.rects[i].seat_id = `S${i + 1}`;
    }
  }
  renderList();

  const payload = {
    seats: state.rects.map((r) => ({
      seat_id: (r.seat_id || "").trim(),
      name: (r.name || "").trim(),
      roll: (r.roll || "").trim(),
      x1: r.x1, y1: r.y1, x2: r.x2, y2: r.y2,
    })),
  };
  const resp = await fetch("/api/calibration/save", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const out = await resp.json().catch(() => ({}));
  if (resp.ok && out.ok) {
    alert(`Saved ${out.n_seats || 0} seats. You can go back and start the run.`);
  } else {
    alert(`Save failed: ${out.error || resp.status}`);
  }
};

window.addEventListener("resize", fitCanvas);
renderList();

