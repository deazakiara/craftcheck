// CraftCheck frontend — plain JavaScript, no build step.
const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

let state = { status: null, lastInspection: null, uploadLabel: "acceptable" };

// ---------- helpers ----------
function adminKey() {
  try { return localStorage.getItem("craftcheck_admin_key") || ""; } catch { return ""; }
}

async function api(path, options = {}) {
  const headers = { ...(options.headers || {}) };
  const key = adminKey();
  if (key) headers["X-Admin-Key"] = key;
  const res = await fetch(path, { ...options, headers });
  const isJson = (res.headers.get("content-type") || "").includes("json");
  const body = isJson ? await res.json() : await res.text();
  if (!res.ok) {
    const msg = (body && body.detail) ? (typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail)) : res.statusText;
    throw new Error(res.status === 401 ? "Admin key required — set it in Settings." : msg);
  }
  return body;
}

function setStatus(el, text, kind = "") {
  el.textContent = text;
  el.className = "status" + (kind ? " " + kind : "");
}

function toast(text) {
  const t = $("#toast");
  t.textContent = text;
  t.classList.add("show");
  clearTimeout(t._timer);
  t._timer = setTimeout(() => t.classList.remove("show"), 2600);
}

const pct = (x) => (x * 100).toFixed(1) + "%";
const fmt = (x) => (x === null || x === undefined ? "—" : (x * 100).toFixed(1) + "%");
const zoneText = { acceptable: "Acceptable", defective: "Potentially defective", review: "Needs manual review" };

// ---------- tabs ----------
function showTab(name) {
  $$(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  $$(".panel").forEach((p) => p.classList.toggle("active", p.id === "tab-" + name));
  if (name === "dataset") loadGallery();
  if (name === "train") renderModels();
  if (name === "review") loadReview();
  history.replaceState(null, "", "#" + name);
}
$$(".tab").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));

// ---------- status ----------
async function refreshStatus() {
  const s = await api("/api/status");
  state.status = s;
  $("#model-badge").textContent = s.model ? `Model v${s.model.version}` : "No model yet";
  const c = s.dataset;
  const rows = ["train", "val", "test"].map((k) =>
    `<tr><td>${k === "val" ? "validation" : k}</td><td>${c[k].acceptable}</td><td>${c[k].defective}</td><td>${c[k].acceptable + c[k].defective}</td></tr>`).join("");
  const tot = (lab) => c.train[lab] + c.val[lab] + c.test[lab];
  $("#counts").innerHTML = `<tr><th>Split</th><th>Acceptable</th><th>Defective</th><th>Total</th></tr>${rows}
    <tr><th>Total</th><th>${tot("acceptable")}</th><th>${tot("defective")}</th><th>${tot("acceptable") + tot("defective")}</th></tr>`;
  $("#tlow").value = s.thresholds.t_low;
  $("#thigh").value = s.thresholds.t_high;
  updateThresholdOutputs();
  $("#admin-card").classList.toggle("hidden", !s.admin_required);
  return s;
}

// ---------- inspect ----------
const drop = $("#inspect-drop");
$("#inspect-file").addEventListener("change", (e) => e.target.files[0] && inspect(e.target.files[0]));
["dragover", "dragenter"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("drag"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, () => drop.classList.remove("drag")));
drop.addEventListener("drop", (e) => { e.preventDefault(); if (e.dataTransfer.files[0]) inspect(e.dataTransfer.files[0]); });

async function inspect(file) {
  const status = $("#inspect-status");
  setStatus(status, "Analyzing…");
  const fd = new FormData();
  fd.append("file", file);
  try {
    const r = await api("/api/inspect", { method: "POST", body: fd });
    state.lastInspection = r;
    renderResult(r);
    setStatus(status, "");
    loadRecent();
  } catch (err) {
    setStatus(status, err.message, "error");
  } finally {
    $("#inspect-file").value = "";
  }
}

function renderResult(r) {
  const { t_low, t_high } = state.status.thresholds;
  $("#result").classList.remove("hidden");
  const v = $("#verdict");
  v.textContent = zoneText[r.zone];
  v.className = "verdict " + r.zone;
  $("#result-meta").innerHTML =
    `Defect probability <strong>${pct(r.probability_defective)}</strong><br>` +
    `Confidence ${pct(r.confidence)} · ${r.inference_ms} ms · model v${r.model_version}`;
  $("#zone-ok").style.flex = t_low;
  $("#zone-review").style.flex = t_high - t_low;
  $("#zone-bad").style.flex = 1 - t_high;
  $("#needle").style.left = pct(r.probability_defective);
  setView("photo");
  setStatus($("#feedback-status"), "");
  $$("[data-fb]").forEach((b) => (b.disabled = false));
  $("#result").scrollIntoView({ behavior: "smooth", block: "start" });
}

function setView(view) {
  const r = state.lastInspection;
  if (!r) return;
  $$("[data-view]").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
  $("#result-img").src = view === "heatmap" ? r.heatmap : r.image_url;
}
$$("[data-view]").forEach((b) => b.addEventListener("click", () => setView(b.dataset.view)));

$$("[data-fb]").forEach((b) => b.addEventListener("click", async () => {
  const r = state.lastInspection;
  const st = $("#feedback-status");
  try {
    const out = await api(`/api/inspections/${r.id}/feedback`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ label: b.dataset.fb }),
    });
    $$("[data-fb]").forEach((x) => (x.disabled = true));
    setStatus(st, `Saved as ${b.dataset.fb} (${out.was_correct ? "model was right" : "correction"}) → added to the ${out.split} split. Retrain to use it.`, "success");
    refreshStatus(); loadReviewCount();
  } catch (err) { setStatus(st, err.message, "error"); }
}));

async function loadRecent() {
  const items = await api("/api/inspections");
  $("#recent").innerHTML = items.length ? items.map((i) => `
    <div class="thumb"><img src="/media/inspections/${i.filename}" alt="" loading="lazy">
      <span class="tag ${i.zone}">${zoneText[i.zone]}</span>
      <div class="meta">p=${i.probability.toFixed(2)}${i.feedback_label ? " · ✓ " + i.feedback_label : ""}</div></div>`).join("")
    : `<p class="muted small">No inspections yet.</p>`;
}

// ---------- dataset ----------
$$("#label-toggle .seg").forEach((b) => b.addEventListener("click", () => {
  state.uploadLabel = b.dataset.label;
  $$("#label-toggle .seg").forEach((x) => x.classList.toggle("active", x === b));
}));

$("#upload-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const files = [...$("#upload-files").files];
  const st = $("#upload-status");
  if (!files.length) return setStatus(st, "Choose at least one photo.", "error");
  const btn = e.submitter; btn.disabled = true;
  let done = 0;
  try {
    // Upload in small batches so phones on slow connections don't time out.
    for (let i = 0; i < files.length; i += 5) {
      const fd = new FormData();
      fd.append("label", state.uploadLabel);
      fd.append("product_id", $("#product-id").value);
      files.slice(i, i + 5).forEach((f) => fd.append("files", f));
      setStatus(st, `Uploading ${done}/${files.length}…`);
      await api("/api/images", { method: "POST", body: fd });
      done += Math.min(5, files.length - i);
    }
    setStatus(st, `Added ${done} ${state.uploadLabel} photo(s).`, "success");
    $("#upload-files").value = "";
    await refreshStatus(); loadGallery();
  } catch (err) {
    setStatus(st, `${done} uploaded. ${err.message}`, "error");
  } finally { btn.disabled = false; }
});

$("#gallery-filter").addEventListener("change", loadGallery);

async function loadGallery() {
  const label = $("#gallery-filter").value;
  const items = await api("/api/images" + (label ? `?label=${label}` : ""));
  $("#gallery").innerHTML = items.length ? items.map((i) => `
    <div class="thumb"><img src="/media/images/${i.filename}" alt="" loading="lazy">
      <span class="tag ${i.label}">${i.label}</span>
      <button class="del" data-id="${i.id}" title="Delete">✕</button>
      <div class="meta">${i.split} · ${i.product_id.startsWith("photo-") ? "—" : escapeHtml(i.product_id)}</div></div>`).join("")
    : `<p class="muted small">No photos yet.</p>`;
  $$("#gallery .del").forEach((b) => b.addEventListener("click", async () => {
    if (!confirm("Delete this photo from the dataset?")) return;
    try { await api(`/api/images/${b.dataset.id}`, { method: "DELETE" }); loadGallery(); refreshStatus(); }
    catch (err) { toast(err.message); }
  }));
}

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// ---------- train ----------
$("#train-btn").addEventListener("click", async () => {
  const btn = $("#train-btn"); const st = $("#train-status");
  btn.disabled = true; setStatus(st, "Training…");
  try {
    const r = await api("/api/train", { method: "POST" });
    setStatus(st, `Model v${r.version} trained.`, "success");
    await refreshStatus(); renderModels();
  } catch (err) { setStatus(st, err.message, "error"); }
  finally { btn.disabled = false; }
});

function metricsTable(m) {
  const rows = [["train", "Train"], ["validation", "Validation"], ["test", "Test"]].map(([k, name]) => {
    const x = m[k];
    return x ? `<tr><td>${name}</td><td>${x.n}</td><td>${fmt(x.accuracy)}</td><td>${fmt(x.precision)}</td><td>${fmt(x.recall)}</td><td>${fmt(x.f1)}</td></tr>`
      : `<tr><td>${name}</td><td colspan="5" class="muted">no photos in this split</td></tr>`;
  }).join("");
  return `<table class="table"><tr><th>Split</th><th>n</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th></tr>${rows}</table>`;
}

function confusion(cm) {
  return `<div class="cm">
    <div class="h"></div><div class="h">Pred. acceptable</div><div class="h">Pred. defective</div>
    <div class="h">Actual acceptable</div><div class="hit">${cm[0][0]}</div><div class="miss">${cm[0][1]}</div>
    <div class="h">Actual defective</div><div class="miss">${cm[1][0]}</div><div class="hit">${cm[1][1]}</div></div>`;
}

async function renderModels() {
  const models = await api("/api/models");
  if (!models.length) {
    $("#metrics").innerHTML = `<p class="muted">No model trained yet. Add at least 3 acceptable and 3 defective photos, then train.</p>`;
    $("#history").innerHTML = "";
    return;
  }
  const m = models[0].metrics;
  $("#metrics").innerHTML = `<p class="muted small">v${models[0].version} · ${models[0].created_at} · C=${m.c_value} · ${m.inference_ms} ms per image</p>` +
    metricsTable(m) + (m.test ? `<h3 style="margin-top:1rem">Test confusion matrix</h3>${confusion(m.test.confusion_matrix)}` : "");
  $("#history").innerHTML = `<table class="table"><tr><th>Version</th><th>Date</th><th>Test acc.</th><th>Test recall</th><th>Test F1</th></tr>` +
    models.map((x) => `<tr><td>v${x.version}</td><td>${x.created_at.slice(0, 16).replace("T", " ")}</td><td>${fmt(x.metrics.test?.accuracy)}</td><td>${fmt(x.metrics.test?.recall)}</td><td>${fmt(x.metrics.test?.f1)}</td></tr>`).join("") + "</table>";
}

// ---------- review ----------
async function loadReviewCount() {
  const items = await api("/api/review");
  const n = items.filter((i) => i.zone === "review").length;
  $("#review-count").textContent = n || "";
  return items;
}

async function loadReview() {
  const items = await loadReviewCount();
  $("#review-list").innerHTML = items.length ? items.map((i) => `
    <div class="review-item">
      <img src="/media/inspections/${i.filename}" alt="">
      <div>
        <div><span class="tag ${i.zone}">${zoneText[i.zone]}</span> · p(defective) = <strong>${i.probability.toFixed(2)}</strong></div>
        <div class="btn-row" style="margin-top:.5rem">
          <button class="btn ok small" data-rid="${i.id}" data-l="acceptable">Acceptable</button>
          <button class="btn bad small" data-rid="${i.id}" data-l="defective">Defective</button>
        </div>
      </div>
    </div>`).join("") : `<p class="muted">Nothing to review. 🎉</p>`;
  $$("#review-list [data-rid]").forEach((b) => b.addEventListener("click", async () => {
    try {
      await api(`/api/inspections/${b.dataset.rid}/feedback`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ label: b.dataset.l }),
      });
      toast("Label saved and added to the dataset.");
      loadReview(); refreshStatus();
    } catch (err) { toast(err.message); }
  }));
}

// ---------- settings ----------
function updateThresholdOutputs() {
  $("#tlow-out").textContent = Number($("#tlow").value).toFixed(2);
  $("#thigh-out").textContent = Number($("#thigh").value).toFixed(2);
}
$("#tlow").addEventListener("input", updateThresholdOutputs);
$("#thigh").addEventListener("input", updateThresholdOutputs);

$("#save-thresholds").addEventListener("click", async () => {
  const st = $("#settings-status");
  try {
    await api("/api/settings", {
      method: "PUT", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ t_low: Number($("#tlow").value), t_high: Number($("#thigh").value) }),
    });
    setStatus(st, "Saved.", "success"); refreshStatus();
  } catch (err) { setStatus(st, err.message, "error"); }
});

$("#save-key").addEventListener("click", async () => {
  const st = $("#key-status");
  try { localStorage.setItem("craftcheck_admin_key", $("#admin-key").value); } catch { /* storage unavailable */ }
  try { await api("/api/auth/check", { method: "POST" }); setStatus(st, "Key accepted.", "success"); }
  catch (err) { setStatus(st, "Key rejected.", "error"); }
  $("#admin-key").value = "";
});

// ---------- start ----------
(async function init() {
  try {
    await refreshStatus();
    loadRecent(); loadReviewCount();
    const tab = location.hash.slice(1);
    if (["inspect", "dataset", "train", "review", "settings"].includes(tab)) showTab(tab);
  } catch (err) {
    setStatus($("#inspect-status"), "Cannot reach the server: " + err.message, "error");
  }
})();
