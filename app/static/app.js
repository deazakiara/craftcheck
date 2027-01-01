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
    if (res.status === 413) throw new Error("Upload too large. Try smaller photos or select fewer at once.");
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
  $("#screening-note").classList.toggle("hidden", !s.model || !!s.model.metrics?.screening);
  $("#approval-warning").classList.toggle("hidden", s.model?.metrics?.acceptance?.target_met !== false);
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
  const picker = $("#inspect-file");
  const product = $("#inspect-product-id");
  if (picker.disabled) return;
  picker.disabled = product.disabled = true;
  state.lastInspection = null;
  $("#result").classList.add("hidden");
  $("#photo-guidance").classList.add("hidden");
  setStatus(status, "Checking the photo…");
  const fd = new FormData();
  fd.append("file", file);
  fd.append("product_id", product.value.trim());
  try {
    const r = await api("/api/inspect", { method: "POST", body: fd });
    setStatus(status, "");
    if (r.zone === "retake" || r.zone === "unsupported") {
      const retake = r.zone === "retake";
      $("#guidance-title").textContent = retake ? "Retake the photo" : "Product not recognized";
      $("#guidance-reason").textContent = r.message || (retake
        ? "Check the lighting and focus, then try again."
        : "Choose a candle similar to the examples used for training.");
      $("#photo-guidance").classList.remove("hidden");
      return;
    }
    state.lastInspection = r;
    renderResult(r);
    loadRecent(); loadReviewCount();
  } catch (err) {
    setStatus(status, err.message, "error");
  } finally {
    picker.value = "";
    picker.disabled = product.disabled = false;
  }
}

function renderResult(r) {
  const { t_low, t_high } = r.thresholds || state.status.thresholds;
  $("#result").classList.remove("hidden");
  const v = $("#verdict");
  v.textContent = zoneText[r.zone];
  v.className = "verdict " + r.zone;
  $("#result-meta").innerHTML =
    `Defect score <strong>${pct(r.probability_defective)}</strong><br>` +
    `${r.inference_ms} ms · model v${r.model_version}`;
  const hint = document.createElement("div");
  hint.className = "small";
  const nearLimit = pct(r.probability_defective) === pct(t_low) || pct(r.probability_defective) === pct(t_high);
  hint.textContent = r.zone === "review"
    ? (nearLimit ? "Check this item manually. The unrounded score falls inside the review range."
      : `Check this item manually. Automatic approval requires a defect score of ${pct(t_low)} or less.`)
    : `Accept at ${pct(t_low)} or below. Flag at ${pct(t_high)} or above.`;
  $("#result-meta").append(hint);
  $("#zone-ok").style.flex = t_low;
  $("#zone-review").style.flex = t_high - t_low;
  $("#zone-bad").style.flex = 1 - t_high;
  $("#needle").style.left = pct(r.probability_defective);
  setView("photo");
  $("#feedback-product").innerHTML = feedbackProduct(r);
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

function isGeneratedId(id) {
  return !id || /^photo-(?:[0-9a-f]{32}|[0-9a-f]{64})$/.test(id);
}

function feedbackProduct(item) {
  if (!(item.product_id_generated ?? isGeneratedId(item.product_id))) {
    return `<p class="small product-name">Product ID <strong>${escapeHtml(item.product_id)}</strong></p>`;
  }
  return `<label class="field">
    <span class="label">Product ID (optional)</span>
    <input type="text" maxlength="80" placeholder="Use the ID of this candle">
  </label>`;
}

// The same inspection can be open on both Inspect and Review.
const pendingFeedback = new Set();
function feedbackBusy(id, busy) {
  if (state.lastInspection?.id === id) {
    $$(".feedback button, .feedback input").forEach((el) => el.disabled = busy);
  }
  $$(".review-item").forEach((row) => {
    if (row.dataset.id === id) row.querySelectorAll("button, input").forEach((el) => el.disabled = busy);
  });
}

async function saveFeedback(id, label, source) {
  if (!id || pendingFeedback.has(id)) return;
  const product = source.querySelector("input")?.value.trim();
  pendingFeedback.add(id);
  feedbackBusy(id, true);
  try {
    const out = await api(`/api/inspections/${id}/feedback`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ label, product_id: product || undefined }),
    });
    const split = out.split === "val" ? "validation" : out.split;
    const message = out.added === false
      ? `Feedback saved. This photo is already in the ${split} set.`
      : `Saved as ${label} in the ${split} set.`;
    if (state.lastInspection?.id === id) {
      $("#feedback-product").innerHTML = isGeneratedId(out.product_id) ? "" : feedbackProduct(out);
      setStatus($("#feedback-status"), message, "success");
    }
    if ($("#tab-review").classList.contains("active")) toast(message);
    loadReview(); loadRecent(); refreshStatus();
  } catch (err) {
    feedbackBusy(id, false);
    if (state.lastInspection?.id === id) setStatus($("#feedback-status"), err.message, "error");
    if ($("#tab-review").classList.contains("active")) toast(err.message);
  } finally {
    pendingFeedback.delete(id);
  }
}

$$("[data-fb]").forEach((b) => b.addEventListener("click", () => {
  saveFeedback(state.lastInspection?.id, b.dataset.fb, b.closest(".feedback"));
}));

async function loadRecent() {
  const items = await api("/api/inspections");
  $("#recent").innerHTML = items.length ? items.map((i) => `
    <div class="thumb"><img src="/media/inspections/${i.filename}" alt="" loading="lazy">
      <span class="tag ${i.zone}">${zoneText[i.zone]}</span>
      <div class="meta">Score ${pct(i.probability)}${i.feedback_label ? " · ✓ " + i.feedback_label : ""}</div></div>`).join("")
    : `<p class="muted small">No inspections yet.</p>`;
}

// ---------- dataset ----------
$$("#label-toggle .seg").forEach((b) => b.addEventListener("click", () => {
  state.uploadLabel = b.dataset.label;
  $$("#label-toggle .seg").forEach((x) => x.classList.toggle("active", x === b));
}));

$("#upload-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const picker = $("#upload-files");
  if (picker.disabled) return;
  const files = [...picker.files];
  const st = $("#upload-status");
  if (!files.length) return setStatus(st, "Choose at least one photo.", "error");
  // One request keeps the entire selection in the same database transaction.
  const fd = new FormData();
  fd.append("label", state.uploadLabel);
  fd.append("product_id", $("#product-id").value.trim());
  files.forEach((f) => fd.append("files", f));
  const controls = [...e.currentTarget.elements];
  controls.forEach((el) => el.disabled = true);
  setStatus(st, `Checking and uploading ${files.length} photo(s)…`);
  try {
    const { added, skipped } = await api("/api/images", { method: "POST", body: fd });
    const duplicates = skipped?.length ? ` Skipped ${skipped.length} already in the dataset.` : "";
    setStatus(st, `Added ${added.length} ${state.uploadLabel} photo(s).${duplicates}`, "success");
    picker.value = "";
    refreshStatus(); loadGallery();
  } catch (err) {
    setStatus(st, `${err.message} You can retry safely. Identical photos are skipped.`, "error");
  } finally {
    controls.forEach((el) => el.disabled = false);
  }
});

$("#gallery-filter").addEventListener("change", loadGallery);

async function loadGallery() {
  const label = $("#gallery-filter").value;
  const items = await api("/api/images" + (label ? `?label=${label}` : ""));
  $("#gallery").innerHTML = items.length ? items.map((i) => `
    <div class="thumb"><img src="/media/images/${i.filename}" alt="" loading="lazy">
      <span class="tag ${i.label}">${i.label}</span>
      <button class="del" data-id="${i.id}" title="Delete">✕</button>
      <div class="meta">${i.split} · ${isGeneratedId(i.product_id) ? "Auto ID" : escapeHtml(i.product_id)}</div></div>`).join("")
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
function augmentationSummary(metrics) {
  const aug = metrics.augmentation;
  return aug ? `Used ${aug.examples} training examples from ${aug.originals} original photos.` : "";
}

$("#train-btn").addEventListener("click", async () => {
  const btn = $("#train-btn"); const st = $("#train-status");
  btn.disabled = true; setStatus(st, "Preparing augmented examples and training the model…");
  try {
    const r = await api("/api/train", { method: "POST" });
    setStatus(st, `Model v${r.version} trained. ${augmentationSummary(r)}`, "success");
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

function acceptanceNote(a) {
  if (!a) return "This model uses a 5% fallback limit. Retrain to set a limit from validation photos.";
  if (a.source === "fallback") {
    return `Using a ${pct(a.cap)} fallback limit. Training needs at least five validation photos per class to choose a limit.`;
  }
  const note = `At this model’s ${pct(a.cap)} limit, ${a.accepted_defective} of ${a.validation_defective} validation defects scored low enough to pass.`;
  return note + (a.target_met ? "" : ` Even the strictest limit missed the ${pct(a.target_rate)} target. Check approvals manually.`);
}

async function renderModels() {
  const models = await api("/api/models");
  if (!models.length) {
    $("#metrics").innerHTML = `<p class="muted">No model trained yet. Add at least 3 acceptable and 3 defective photos, then train.</p>`;
    $("#history").innerHTML = "";
    return;
  }
  const m = models[0].metrics;
  const screening = m.screening
    ? (m.test && Number.isInteger(m.test_unsupported)
      ? `Product screening would set aside ${m.test_unsupported} of ${m.test.n} test photos as unfamiliar. The test scores include all of them.`
      : "Product screening enabled.")
    : "Retrain to enable checks for unfamiliar products.";
  $("#metrics").innerHTML = `<p class="muted small">v${models[0].version} · ${models[0].created_at} · C=${m.c_value} · ${m.inference_ms} ms per image</p>` +
    (m.augmentation ? `<p class="small">${augmentationSummary(m)} Scores below use the original photos.</p>` : "") +
    `<p class="${m.screening ? "small" : "notice"}">${screening}</p>` +
    `<p class="${m.acceptance?.target_met ? "small" : "notice"}">${acceptanceNote(m.acceptance)}</p>` +
    `<p class="muted small">The metrics use a 50% score cutoff before screening and manual review.</p>` +
    metricsTable(m) + (m.test ? `<h3 style="margin-top:1rem">Test confusion matrix</h3>${confusion(m.test.confusion_matrix)}` : "");
  $("#history").innerHTML = `<table class="table"><tr><th>Version</th><th>Date</th><th>Test acc.</th><th>Test recall</th><th>Test F1</th></tr>` +
    models.map((x) => `<tr><td>v${x.version}</td><td>${x.created_at.slice(0, 16).replace("T", " ")}</td><td>${fmt(x.metrics.test?.accuracy)}</td><td>${fmt(x.metrics.test?.recall)}</td><td>${fmt(x.metrics.test?.f1)}</td></tr>`).join("") + "</table>";
}

// ---------- review ----------
async function loadReviewCount() {
  const { pending } = await api("/api/review/count");
  $("#review-count").textContent = pending || "";
}

async function loadReview() {
  const [items] = await Promise.all([api("/api/review"), loadReviewCount()]);
  $("#review-list").innerHTML = items.length ? items.map((i) => `
    <div class="review-item" data-id="${i.id}">
      <img src="/media/inspections/${i.filename}" alt="">
      <div>
        <div><span class="tag ${i.zone}">${zoneText[i.zone]}</span> · Defect score <strong>${pct(i.probability)}</strong></div>
        ${feedbackProduct(i)}
        <div class="btn-row" style="margin-top:.5rem">
          <button class="btn ok small" data-rid="${i.id}" data-l="acceptable">Acceptable</button>
          <button class="btn bad small" data-rid="${i.id}" data-l="defective">Defective</button>
        </div>
      </div>
    </div>`).join("") : `<p class="muted">Nothing to review. 🎉</p>`;
  pendingFeedback.forEach((id) => feedbackBusy(id, true));
  $$("#review-list [data-rid]").forEach((b) => b.addEventListener("click", () => {
    saveFeedback(b.dataset.rid, b.dataset.l, b.closest(".review-item"));
  }));
}

// ---------- settings ----------
function updateThresholdOutputs() {
  const low = Number($("#tlow").value), high = Number($("#thigh").value);
  $("#tlow-out").textContent = pct(low);
  $("#thigh-out").textContent = pct(high);
  const s = state.status;
  const cap = s?.thresholds.model_cap;
  const preview = $("#threshold-preview");
  $("#save-thresholds").disabled = low >= high;
  if (low >= high) {
    preview.textContent = "Choose an acceptance limit below the flag threshold.";
  } else if (!s?.model) {
    preview.textContent = "Train a model to see its acceptance limit.";
  } else {
    const source = s.model.metrics?.acceptance?.source === "validation" ? "Validation limit" : "Fallback limit";
    preview.textContent = `${source} ${pct(cap)}. With these settings, scores up to ${pct(Math.min(low, cap))} pass automatically.`;
  }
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
