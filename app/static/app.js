// CraftCheck frontend. Plain JavaScript, no build step. Motion uses anime.js v4 (vendor/).
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

const A = window.anime || null;
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const motionOn = !!A && !reduceMotion;

// Animate when anime.js is available and motion is allowed; otherwise jump to the end state.
// Without anime.js (CDN unreachable) the end state is written to inline styles directly.
const SKIP = ["duration", "delay", "ease", "loop", "alternate", "onUpdate", "onComplete", "autoplay"];
function asList(t) {
  if (typeof t === "string") return [...document.querySelectorAll(t)];
  if (t instanceof Element) return [t];
  return [...t];
}
function setPlain(targets, end) {
  asList(targets).forEach((el, i) => {
    const tf = [];
    for (const [k, raw] of Object.entries(end)) {
      const v = typeof raw === "function" ? raw(el, i) : raw;
      if (k === "x") tf.push(`translateX(${typeof v === "number" ? v + "px" : v})`);
      else if (k === "y") tf.push(`translateY(${typeof v === "number" ? v + "px" : v})`);
      else if (k === "scale") tf.push(`scale(${v})`);
      else el.style[k] = typeof v === "number" && !["opacity", "flexGrow"].includes(k) ? v + "px" : v;
    }
    if (tf.length) el.style.transform = tf.join(" ");
  });
}
function move(targets, params) {
  if (motionOn) return A.animate(targets, params);
  const end = {};
  for (const [k, v] of Object.entries(params)) {
    if (SKIP.includes(k)) continue;
    end[k] = Array.isArray(v) ? v[v.length - 1] : (v && typeof v === "object" && "to" in v ? v.to : v);
  }
  if (A) A.utils.set(targets, end); else setPlain(targets, end);
  if (params.onUpdate) params.onUpdate({ progress: 1 });
  if (params.onComplete) params.onComplete();
  return null;
}
const stag = (ms) => (motionOn ? A.stagger(ms) : 0);

// Count a number element from its current value to `to`.
function countTo(el, to, { decimals = 1, duration = 700 } = {}) {
  const from = Number(el.dataset.v || 0);
  const obj = { v: from };
  el.dataset.v = to;
  if (!motionOn) { el.textContent = to.toFixed(decimals); return; }
  A.animate(obj, { v: to, duration, ease: "out(3)", onUpdate: () => { el.textContent = obj.v.toFixed(decimals); } });
}

let state = { status: null, lastInspection: null, uploadLabel: "acceptable", filter: "", picked: [] };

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
    const msg = body && body.detail ? (typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail)) : res.statusText;
    throw new Error(res.status === 401 ? "This needs the admin key. Add it in Settings." : msg);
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
  clearTimeout(t._timer);
  move(t, { opacity: [0, 1], y: [12, 0], duration: 220, ease: "out(3)" });
  t._timer = setTimeout(() => move(t, { opacity: 0, y: 12, duration: 200 }), 2800);
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

const pct = (x) => (x * 100).toFixed(1) + "%";
const fmt = (x) => (x === null || x === undefined ? "n/a" : (x * 100).toFixed(1) + "%");
const shortZone = { acceptable: "Acceptable", review: "Review", defective: "Defective" };
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);
const zoneText = { acceptable: "Acceptable", defective: "Possibly defective", review: "Needs manual review" };
const zoneNote = {
  acceptable: "Looks within tolerance. Pack it.",
  review: "The model is unsure. Check this sticker by eye.",
  defective: "Likely a visible flaw. Recheck or reprint before packing.",
};
const dateShort = (iso) => (iso ? new Date(iso).toLocaleString([], { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }) : "");

// ---------- segmented controls (sliding background) ----------
function placeSegInk(group, animate = true) {
  const active = $(".seg.active", group);
  const ink = $(".seg-ink", group);
  if (!active || !ink) return;
  const params = { x: active.offsetLeft - 3, width: active.offsetWidth, duration: animate ? 260 : 0, ease: "out(3)" };
  if (animate) move(ink, params); else if (A) A.utils.set(ink, { x: params.x, width: params.width });
  else setPlain(ink, { x: params.x, width: params.width });
}
function segSelect(group, btn) {
  $$(".seg", group).forEach((b) => {
    const on = b === btn;
    b.classList.toggle("active", on);
    b.setAttribute("aria-checked", on);
  });
  placeSegInk(group);
}

// ---------- tabs ----------
const TABS = ["overview", "inspect", "dataset", "train", "review", "settings"];
function placeTabInk(animate = true) {
  const tab = $(".tab[aria-selected='true']");
  const ink = $("#tab-ink");
  if (!tab) return;
  const vertical = window.innerWidth >= 1024;
  const to = vertical
    ? { x: 0, y: tab.offsetTop, width: tab.offsetWidth, height: tab.offsetHeight }
    : { x: tab.offsetLeft, y: 0, width: tab.offsetWidth, height: tab.offsetHeight };
  if (animate && motionOn) A.animate(ink, { ...to, duration: 380, ease: "out(4)" });
  else if (A) A.utils.set(ink, to);
  else setPlain(ink, to);
}

function showTab(name, { focus = false } = {}) {
  if (!TABS.includes(name)) name = "overview";
  $$(".tab").forEach((b) => {
    const on = b.dataset.tab === name;
    b.setAttribute("aria-selected", on);
    b.tabIndex = on ? 0 : -1;
    if (on && focus) b.focus();
  });
  $$(".panel").forEach((p) => {
    const on = p.id === "tab-" + name;
    p.classList.toggle("active", on);
    p.hidden = !on;
  });
  placeTabInk();
  window.scrollTo(0, 0);
  const panel = $("#tab-" + name);
  move([...panel.children], { opacity: [0, 1], y: [8, 0], duration: 320, delay: stag(50), ease: "out(3)" });
  $$(".seg-group", panel).forEach((g) => placeSegInk(g, false));
  if (name === "overview") initOverview();
  if (name === "dataset") loadGallery();
  if (name === "train") renderModels();
  if (name === "review") loadReview();
  if (name === "settings") updateThresholdOutputs();
  history.replaceState(null, "", "#" + name);
}

$$(".tab").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
$("#tablist").addEventListener("keydown", (e) => {
  const i = TABS.indexOf($(".tab[aria-selected='true']").dataset.tab);
  let j = null;
  if (e.key === "ArrowRight") j = (i + 1) % TABS.length;
  if (e.key === "ArrowLeft") j = (i - 1 + TABS.length) % TABS.length;
  if (e.key === "Home") j = 0;
  if (e.key === "End") j = TABS.length - 1;
  if (j !== null) { e.preventDefault(); showTab(TABS[j], { focus: true }); }
});
window.addEventListener("resize", () => { placeTabInk(false); $$(".panel.active .seg-group").forEach((g) => placeSegInk(g, false)); });

// ---------- overview: scroll story ----------
let overviewReady = false;
const STORY_CAPS = ["Step 01 · photo in", "Step 02 · 7 × 7 feature grid", "Step 03 · defect score 0.87", "Step 04 · above 0.70, reprint"];
function setStoryStep(i) {
  $$("#story-steps li").forEach((li, j) => { li.classList.toggle("active", j === i); li.classList.toggle("done", j < i); });
  $("#sr-cap").textContent = STORY_CAPS[i];
}
function buildGrid() {
  const g = $("#st-grid");
  const NS = "http://www.w3.org/2000/svg";
  const x0 = 96, size = 208 / 7;
  for (let r = 0; r < 7; r++) for (let c = 0; c < 7; c++) {
    const cx = x0 + (c + 0.5) * size, cy = x0 + (r + 0.5) * size;
    const d = Math.hypot(cx - 150, cy - 262);
    const rect = document.createElementNS(NS, "rect");
    rect.setAttribute("x", x0 + c * size); rect.setAttribute("y", x0 + r * size);
    rect.setAttribute("width", size); rect.setAttribute("height", size);
    rect.dataset.w = (Math.pow(Math.max(0, 1 - d / 130), 1.4) * 0.85).toFixed(3);
    g.appendChild(rect);
  }
}
function initOverview() {
  if (overviewReady) return;
  overviewReady = true;
  buildGrid();
  if (!motionOn) {
    document.body.classList.add("no-motion");
    setPlain("#st-grid rect", { opacity: 1 });
    $$("#st-grid rect").forEach((r) => { r.style.fillOpacity = r.dataset.w; });
    setPlain("#st-stamp", { opacity: 1 });
    $("#st-stamp").setAttribute("opacity", 1);
    $("#sr-num").textContent = "87";
    $("#sr-needle").style.left = "87%";
    $$("#story-steps li").forEach((li) => li.classList.add("active"));
    return;
  }
  const { animate, createTimeline, onScroll, stagger } = A;
  // Hero: stickers drop onto the sheet, then the verdict tags appear.
  createTimeline({ defaults: { ease: "out(3)" } })
    .add(".hs", { opacity: [0, 1], y: [-40, 0], rotate: [-6, 0], duration: 700, delay: stagger(140) })
    .add(".hero-tags g", { opacity: [0, 1], duration: 300, delay: stagger(120) }, "-=250");
  // Hero sheet drifts and tilts as you scroll past it.
  animate(".hero-sheet", { rotate: [1.2, -4], y: [0, -80], ease: "linear",
    autoplay: onScroll({ target: ".hero", enter: "top top", leave: "bottom top", sync: 0.3 }) });
  // Pinned story: scroll position scrubs one timeline through the four steps.
  const score = { v: 0 };
  const corner = [[-34, -34], [34, -34], [34, 34], [-34, 34]];
  createTimeline({
    defaults: { ease: "linear" },
    autoplay: onScroll({
      target: "#how", enter: "top top", leave: "bottom bottom", sync: 0.35,
      onUpdate: (self) => setStoryStep(Math.min(3, Math.floor(self.progress * 4))),
    }),
  })
    .add("#st-crops path", { opacity: [0, 1], x: (el, i) => [corner[i][0], 0], y: (el, i) => [corner[i][1], 0], duration: 180 }, 0)
    .add("#st-sticker", { scale: [0.9, 1], duration: 200 }, 0)
    .add("#st-scan", { opacity: [0, 1], duration: 20 }, 250)
    .add("#st-scan", { y: [0, 205], duration: 230 }, 250)
    .add("#st-scan", { opacity: 0, duration: 20 }, 480)
    .add("#st-grid rect", { opacity: [0, 1], duration: 60, delay: stagger(4, { grid: [7, 7], from: "first" }) }, 260)
    .add("#st-grid rect", { fillOpacity: (el) => [0, Number(el.dataset.w)], duration: 180 }, 520)
    .add(score, { v: [0, 87], duration: 200, onUpdate: () => { $("#sr-num").textContent = Math.round(score.v); } }, 520)
    .add("#sr-needle", { left: ["0%", "87%"], duration: 200 }, 520)
    .add("#st-stamp", { opacity: [0, 1], scale: [1.7, 1], duration: 120, ease: "out(3)" }, 790)
    .add("#st-sticker", { opacity: [1, 0.55], duration: 100 }, 790);
  // Sections fade up once as they enter.
  $$(".reveal").forEach((el) => animate(el, { opacity: [0, 1], y: [40, 0], duration: 700, ease: "out(3)",
    autoplay: onScroll({ target: el, enter: "bottom-=10% top", repeat: false }) }));
}

// ---------- status ----------
async function refreshStatus() {
  const s = await api("/api/status");
  state.status = s;
  const dot = $("#model-dot");
  if (s.model) {
    $("#model-badge").textContent = `Model v${s.model.version} · ${dateShort(s.model.created_at)}`;
    dot.classList.add("ready");
  } else {
    $("#model-badge").textContent = "No model trained yet";
    dot.classList.remove("ready");
  }
  renderSplits(s.dataset);
  renderSetup(s);
  $("#tlow").value = s.thresholds.t_low;
  $("#thigh").value = s.thresholds.t_high;
  updateThresholdOutputs();
  $("#admin-card").classList.toggle("hidden", !s.admin_required);
  return s;
}

// First-run checklist on the Inspect tab, driven by the real dataset and model state.
const MIN_PER_CLASS = 3;
function renderSetup(s) {
  const c = s.dataset;
  const tot = (lab) => c.train[lab] + c.val[lab] + c.test[lab];
  const a = tot("acceptable"), d = tot("defective");
  const hasData = a >= MIN_PER_CLASS && d >= MIN_PER_CLASS;
  const hasModel = !!s.model;
  $("#setup-title").textContent = hasModel ? "Ready. Inspect your next sticker." : "Three steps to the first check";
  $("#verdict-wait").textContent = hasModel
    ? "Waiting for a photo. You get a defect score, a recommendation and a heatmap of where the model looked."
    : "No model yet. Add labeled photos in Dataset and train one first.";
  $("#rail-meta").textContent = `${a + d} photos · ${a} ok · ${d} defective`;
  $("#step-data-sub").textContent = `${Math.min(a, MIN_PER_CLASS)}/${MIN_PER_CLASS} acceptable and ${Math.min(d, MIN_PER_CLASS)}/${MIN_PER_CLASS} defective. More is better.`;
  const steps = [["#step-data", hasData], ["#step-train", hasModel], ["#step-inspect", false]];
  const current = steps.findIndex(([, done]) => !done);
  steps.forEach(([sel, done], i) => {
    $(sel).classList.toggle("done", done);
    $(sel).classList.toggle("current", i === current);
  });
  move("#bar-a", { width: Math.min(100, (a / MIN_PER_CLASS) * 100) + "%", duration: 600, ease: "out(3)" });
  move("#bar-d", { width: Math.min(100, (d / MIN_PER_CLASS) * 100) + "%", duration: 600, delay: 80, ease: "out(3)" });
}
$$("[data-goto]").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.goto)));

function renderSplits(c) {
  const names = { train: "Train", val: "Validation", test: "Test" };
  const max = Math.max(1, ...["train", "val", "test"].map((k) => c[k].acceptable + c[k].defective));
  const tot = (lab) => c.train[lab] + c.val[lab] + c.test[lab];
  $("#counts").innerHTML = ["train", "val", "test"].map((k) => {
    const a = c[k].acceptable, d = c[k].defective;
    return `<div class="split-row">
      <span class="split-name">${names[k]}</span>
      <div class="split-bar" title="${a} acceptable, ${d} defective">
        <span class="a" data-w="${(a / max) * 100}"></span><span class="d" data-w="${(d / max) * 100}"></span>
      </div>
      <span class="split-total">${a + d}</span></div>`;
  }).join("") + `<div class="row-between">
      <div class="legend"><span><i style="background:var(--ok-zone)"></i>Acceptable ${tot("acceptable")}</span>
      <span><i style="background:var(--bad-zone)"></i>Defective ${tot("defective")}</span></div>
      <span class="muted small">${tot("acceptable") + tot("defective")} photos</span></div>`;
  const bars = $$("#counts .split-bar span");
  bars.forEach((b) => { b.style.width = "0%"; });
  move(bars, { width: (el) => el.dataset.w + "%", duration: 600, delay: stag(60), ease: "out(3)" });
}

// ---------- inspect ----------
const drop = $("#inspect-drop");
$("#inspect-file").addEventListener("change", (e) => e.target.files[0] && inspect(e.target.files[0]));
["dragover", "dragenter"].forEach((ev) => $("#stage").addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("drag"); }));
["dragleave", "drop"].forEach((ev) => $("#stage").addEventListener(ev, () => drop.classList.remove("drag")));
$("#stage").addEventListener("drop", (e) => { e.preventDefault(); if (e.dataTransfer.files[0]) inspect(e.dataTransfer.files[0]); });

let scanAnim = null;
function startScan() {
  const scan = $("#scan");
  scan.classList.add("on");
  if (!motionOn) return;
  const h = $("#frame").clientHeight;
  scanAnim = A.animate("#scan-line", { y: [0, h - 2], duration: 1100, ease: "inOut(2)", loop: true, alternate: true });
}
function stopScan() {
  if (scanAnim) { scanAnim.pause(); scanAnim = null; }
  $("#scan").classList.remove("on");
}

async function inspect(file) {
  const status = $("#inspect-status");
  // Show the photo right away so the user sees what is being analysed.
  const localUrl = URL.createObjectURL(file);
  $("#inspect-drop").classList.add("hidden");
  $("#viewer").classList.remove("hidden");
  $("#result-img").src = localUrl;
  $("#heat-img").removeAttribute("src");
  $("#blend").value = 0; applyBlend();
  $("#blend").disabled = true;
  startScan();
  setStatus(status, "Analysing the photo…");
  const fd = new FormData();
  fd.append("file", file);
  try {
    const r = await api("/api/inspect", { method: "POST", body: fd });
    state.lastInspection = r;
    stopScan();
    $("#heat-img").src = r.heatmap;
    $("#blend").disabled = false;
    setStatus(status, "");
    renderResult(r);
    loadRecent();
  } catch (err) {
    stopScan();
    setStatus(status, err.message, "error");
  } finally {
    $("#inspect-file").value = "";
  }
}

function applyBlend() {
  $("#heat-img").style.opacity = $("#blend").value / 100;
}
$("#blend").addEventListener("input", applyBlend);

function renderMeter(p, lo, hi) {
  $("#zone-ok").style.flex = `${lo} 0 0`;
  $("#zone-review").style.flex = `${hi - lo} 0 0`;
  $("#zone-bad").style.flex = `${1 - hi} 0 0`;
  $("#meter-labels").innerHTML = `<span style="left:${lo * 100}%">${lo.toFixed(2)}</span><span style="left:${hi * 100}%">${hi.toFixed(2)}</span>`;
  $("#meter").setAttribute("aria-label", `Defect score ${pct(p)}. Cutoffs ${lo.toFixed(2)} and ${hi.toFixed(2)}.`);
  move("#needle", { left: ["0%", p * 100 + "%"], duration: 900, ease: "out(4)" });
}

function renderResult(r) {
  const { t_low, t_high } = state.status.thresholds;
  $("#verdict-empty").classList.add("hidden");
  $("#heat-hint").classList.remove("hidden");
  $("#result").classList.remove("hidden");
  const v = $("#verdict");
  v.textContent = zoneText[r.zone];
  v.className = "verdict " + r.zone;
  $("#verdict-note").textContent = zoneNote[r.zone];
  $("#score-num").dataset.v = 0;
  countTo($("#score-num"), r.probability_defective * 100, { duration: 900 });
  renderMeter(r.probability_defective, t_low, t_high);
  $("#result-meta").innerHTML =
    `<dt>Confidence</dt><dd>${pct(r.confidence)}</dd>` +
    `<dt>Inference</dt><dd>${r.inference_ms} ms</dd>` +
    `<dt>Model</dt><dd>v${r.model_version}</dd>`;
  setStatus($("#feedback-status"), "");
  $$("[data-fb]").forEach((b) => { b.disabled = false; b.classList.remove("picked"); });
  if (motionOn) {
    A.createTimeline({ defaults: { ease: "out(3)" } })
      .add("#verdict", { opacity: [0, 1], y: [10, 0], duration: 360 })
      .add("#verdict-note", { opacity: [0, 1], duration: 300 }, "-=200")
      .add("#result .facts, #result .feedback", { opacity: [0, 1], y: [6, 0], duration: 300, delay: A.stagger(80) }, "-=150");
  }
  if (window.innerWidth <= 860) $("#verdict-card").scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" });
}

async function sendFeedback(label) {
  const r = state.lastInspection;
  const st = $("#feedback-status");
  if (!r || $(`[data-fb="${label}"]`).disabled) return;
  try {
    const out = await api(`/api/inspections/${r.id}/feedback`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ label }),
    });
    $$("[data-fb]").forEach((x) => { x.disabled = true; x.classList.toggle("picked", x.dataset.fb === label); });
    setStatus(st, `Saved as ${label}. ${out.was_correct ? "The model was right." : "Logged as a correction."} Added to the ${out.split} split; retrain to use it.`, "success");
    refreshStatus(); loadReviewCount(); loadRecent();
  } catch (err) { setStatus(st, err.message, "error"); }
}
$$("[data-fb]").forEach((b) => b.addEventListener("click", () => sendFeedback(b.dataset.fb)));

async function loadRecent() {
  const items = await api("/api/inspections");
  $("#recent-note").textContent = items.length ? `${items.length} shown` : "";
  $("#recent").innerHTML = items.length ? items.map((i) => `
    <figure class="thumb" style="margin:0">
      <img src="/media/inspections/${i.filename}" alt="" loading="lazy" width="132" height="132">
      <figcaption class="meta"><span class="tag ${i.zone}">${shortZone[i.zone]}</span>
      <span>${(i.probability * 100).toFixed(0)}%${i.feedback_label ? " · labeled" : ""}</span></figcaption></figure>`).join("")
    : `<p class="empty">Nothing inspected yet. Each inspection lands here with its score, so you can compare a batch at a glance.</p>`;
  move($$("#recent .thumb"), { opacity: [0, 1], y: [8, 0], duration: 300, delay: stag(30), ease: "out(3)" });
}

// ---------- dataset ----------
$$("#label-toggle .seg").forEach((b) => b.addEventListener("click", () => {
  state.uploadLabel = b.dataset.label;
  segSelect($("#label-toggle"), b);
  updateUploadBtn();
}));

function updateUploadBtn() {
  const n = state.picked.length;
  const btn = $("#upload-btn");
  btn.disabled = n === 0;
  btn.textContent = n ? `Upload ${n} ${state.uploadLabel} photo${n > 1 ? "s" : ""}` : "Upload photos";
}

function renderPicked() {
  $("#picked").innerHTML = state.picked.map((p, i) => `
    <div class="pick"><img src="${p.url}" alt="" width="64" height="64"><button type="button" data-i="${i}" aria-label="Remove ${escapeHtml(p.file.name)}">✕</button></div>`).join("");
  $$("#picked button").forEach((b) => b.addEventListener("click", () => {
    const [gone] = state.picked.splice(Number(b.dataset.i), 1);
    URL.revokeObjectURL(gone.url);
    renderPicked(); updateUploadBtn();
  }));
  move($$("#picked .pick"), { opacity: [0, 1], scale: [0.9, 1], duration: 220, delay: stag(20), ease: "out(3)" });
}

function addPicked(files) {
  [...files].filter((f) => f.type.startsWith("image/")).forEach((f) => state.picked.push({ file: f, url: URL.createObjectURL(f) }));
  renderPicked(); updateUploadBtn();
}
$("#upload-files").addEventListener("change", (e) => { addPicked(e.target.files); e.target.value = ""; });
const udrop = $("#upload-drop");
["dragover", "dragenter"].forEach((ev) => udrop.addEventListener(ev, (e) => { e.preventDefault(); udrop.classList.add("drag"); }));
["dragleave", "drop"].forEach((ev) => udrop.addEventListener(ev, () => udrop.classList.remove("drag")));
udrop.addEventListener("drop", (e) => { e.preventDefault(); addPicked(e.dataTransfer.files); });

$("#upload-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const files = state.picked.map((p) => p.file);
  const st = $("#upload-status");
  if (!files.length) return setStatus(st, "Choose at least one photo.", "error");
  const btn = $("#upload-btn"); btn.disabled = true;
  const bar = $("#upload-progress");
  bar.classList.remove("hidden");
  const setBar = (done) => {
    const v = Math.round((done / files.length) * 100);
    bar.setAttribute("aria-valuenow", v);
    move($("span", bar), { width: v + "%", duration: 250, ease: "out(2)" });
  };
  setBar(0);
  let done = 0;
  try {
    // Small batches so phones on slow connections don't time out.
    for (let i = 0; i < files.length; i += 5) {
      const fd = new FormData();
      fd.append("label", state.uploadLabel);
      fd.append("product_id", $("#product-id").value);
      files.slice(i, i + 5).forEach((f) => fd.append("files", f));
      setStatus(st, `Uploading ${done} of ${files.length}…`);
      await api("/api/images", { method: "POST", body: fd });
      done += Math.min(5, files.length - i);
      setBar(done);
    }
    setStatus(st, `Added ${done} ${state.uploadLabel} photo${done > 1 ? "s" : ""}.`, "success");
    state.picked.forEach((p) => URL.revokeObjectURL(p.url));
    state.picked = [];
    renderPicked();
    await refreshStatus(); loadGallery();
  } catch (err) {
    setStatus(st, `${done} uploaded. ${err.message}`, "error");
  } finally {
    updateUploadBtn();
    setTimeout(() => bar.classList.add("hidden"), 800);
  }
});

$$("#gallery-filter .seg").forEach((b) => b.addEventListener("click", () => {
  state.filter = b.dataset.filter;
  segSelect($("#gallery-filter"), b);
  loadGallery();
}));

async function loadGallery() {
  const label = state.filter;
  const items = await api("/api/images" + (label ? `?label=${label}` : ""));
  $("#gallery").innerHTML = items.length ? items.map((i) => `
    <figure class="thumb" style="margin:0" data-id="${i.id}">
      <img src="/media/images/${i.filename}" alt="" loading="lazy" width="130" height="130">
      <button class="del" data-id="${i.id}" aria-label="Delete photo">✕</button>
      <figcaption class="meta"><span class="tag ${i.label}">${cap(i.label)}</span>
      <span>${i.split === "val" ? "Val" : cap(i.split)}${i.product_id.startsWith("photo-") ? "" : " · " + escapeHtml(i.product_id)}</span></figcaption></figure>`).join("")
    : `<p class="empty">${label ? `No ${label} photos yet.` : "No photos yet. Add acceptable and defective stickers above to build the dataset."}</p>`;
  move($$("#gallery .thumb"), { opacity: [0, 1], y: [8, 0], duration: 280, delay: stag(15), ease: "out(3)" });
  $$("#gallery .del").forEach((b) => b.addEventListener("click", async () => {
    if (!confirm("Delete this photo from the dataset?")) return;
    const card = b.closest(".thumb");
    try {
      await api(`/api/images/${b.dataset.id}`, { method: "DELETE" });
      move(card, { opacity: 0, scale: 0.92, duration: 200, ease: "in(2)", onComplete: () => { loadGallery(); refreshStatus(); } });
    } catch (err) { toast(err.message); }
  }));
}

// ---------- train ----------
$("#train-btn").addEventListener("click", async () => {
  const btn = $("#train-btn"); const st = $("#train-status");
  const bar = $("#train-progress");
  btn.disabled = true; setStatus(st, "Training. Features are cached, so this usually takes seconds.");
  bar.classList.remove("hidden");
  const sweep = motionOn ? A.animate($("span", bar), { x: ["-100%", "340%"], duration: 1100, ease: "inOut(2)", loop: true }) : null;
  try {
    const r = await api("/api/train", { method: "POST" });
    setStatus(st, `Model v${r.version} trained and now in use.`, "success");
    await refreshStatus(); renderModels();
  } catch (err) { setStatus(st, err.message, "error"); }
  finally { if (sweep) sweep.pause(); bar.classList.add("hidden"); btn.disabled = false; }
});

// Targets come from Table 3 of the proposal.
const TARGETS = { accuracy: 0.80, recall: 0.85, precision: null, f1: 0.80 };

function kpis(test) {
  const items = [["accuracy", "Accuracy"], ["recall", "Defect recall"], ["precision", "Precision"], ["f1", "F1 score"]];
  return `<div class="kpis">${items.map(([k, name]) => {
    const v = test ? test[k] : null;
    const t = TARGETS[k];
    let tgt = `<div class="kpi-target na">${t ? "target ≥ " + (t * 100).toFixed(0) + "%" : "reported only"}</div>`;
    if (v !== null && v !== undefined && t) tgt = `<div class="kpi-target ${v >= t ? "met" : "miss"}">${v >= t ? "meets" : "below"} target ≥ ${(t * 100).toFixed(0)}%</div>`;
    return `<div class="kpi"><div class="kpi-name">${name}</div>
      <div class="kpi-val">${v === null || v === undefined ? "n/a" : `<span class="num" data-to="${v * 100}">0</span>%`}</div>${tgt}</div>`;
  }).join("")}</div>`;
}

function metricsTable(m) {
  const rows = [["train", "Train"], ["validation", "Validation"], ["test", "Test"]].map(([k, name]) => {
    const x = m[k];
    return x ? `<tr><td>${name}</td><td>${x.n}</td><td>${fmt(x.accuracy)}</td><td>${fmt(x.precision)}</td><td>${fmt(x.recall)}</td><td>${fmt(x.f1)}</td></tr>`
      : `<tr><td>${name}</td><td colspan="5" class="muted">No photos in this split</td></tr>`;
  }).join("");
  return `<div class="table-wrap"><table class="table"><tr><th>Split</th><th>Photos</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th></tr>${rows}</table></div>`;
}

function confusion(cm) {
  return `<div class="cm" role="table" aria-label="Test confusion matrix">
    <div class="h"></div><div class="h">Predicted acceptable</div><div class="h">Predicted defective</div>
    <div class="h">Actually acceptable</div><div class="hit">${cm[0][0]}</div><div class="miss">${cm[0][1]}</div>
    <div class="h">Actually defective</div><div class="miss">${cm[1][0]}</div><div class="hit">${cm[1][1]}</div></div>`;
}

async function renderModels() {
  const models = await api("/api/models");
  if (!models.length) {
    $("#metrics-meta").textContent = "";
    $("#metrics").innerHTML = `<p class="empty">No model yet. Add at least 3 acceptable and 3 defective photos in Dataset, then press Train new model.</p>`;
    $("#history").innerHTML = `<p class="muted small">Each training run is listed here with its test scores.</p>`;
    return;
  }
  const m = models[0].metrics;
  $("#metrics-meta").textContent = `v${models[0].version} · ${dateShort(models[0].created_at)} · C = ${m.c_value} · ${m.inference_ms} ms per photo`;
  $("#metrics").innerHTML = kpis(m.test) + metricsTable(m) +
    (m.test ? `<div class="cm-wrap"><div><h3>Test confusion matrix</h3>${confusion(m.test.confusion_matrix)}</div>
      <p class="muted small">Green cells are correct calls. The bottom-left cell counts defective stickers the model let through, the error that matters most before packing.</p></div>` : "");
  $$("#metrics .num").forEach((el) => countTo(el, Number(el.dataset.to), { duration: 800 }));
  move($$("#metrics .kpi"), { opacity: [0, 1], y: [8, 0], duration: 300, delay: stag(60), ease: "out(3)" });
  $("#history").innerHTML = `<div class="table-wrap"><table class="table"><tr><th>Version</th><th>Trained</th><th>Test accuracy</th><th>Test recall</th><th>Test F1</th></tr>` +
    models.map((x) => `<tr><td>v${x.version}</td><td>${dateShort(x.created_at)}</td><td>${fmt(x.metrics.test?.accuracy)}</td><td>${fmt(x.metrics.test?.recall)}</td><td>${fmt(x.metrics.test?.f1)}</td></tr>`).join("") + "</table></div>";
}

// ---------- review ----------
async function loadReviewCount() {
  const items = await api("/api/review");
  const n = items.filter((i) => i.zone === "review").length;
  const c = $("#review-count");
  const before = c.textContent;
  c.textContent = n || "";
  if (n && String(n) !== before) move(c, { scale: [1.3, 1], duration: 300, ease: "out(3)" });
  return items;
}

async function loadReview() {
  const items = await loadReviewCount();
  const { t_low, t_high } = state.status ? state.status.thresholds : { t_low: 0.3, t_high: 0.7 };
  $("#review-list").innerHTML = items.length ? items.map((i, idx) => `
    <article class="review-item${idx === 0 ? " first" : ""}" data-id="${i.id}">
      <img src="/media/inspections/${i.filename}" alt="Inspected sticker" width="96" height="96">
      <div>
        <div class="tag ${i.zone}">${zoneText[i.zone]}</div>
        <div class="p">${(i.probability * 100).toFixed(1)}%</div>
        <div class="mini-meter" style="--lo:${t_low * 100}%;--hi:${t_high * 100}%"><i style="left:${i.probability * 100}%"></i></div>
      </div>
      <div class="btn-row">
        <button class="btn small choice ok" data-l="acceptable">Acceptable</button>
        <button class="btn small choice bad" data-l="defective">Defective</button>
      </div>
    </article>`).join("")
    : `<p class="empty">Nothing to review. Inspections that score between the two cutoffs land here.</p>`;
  move($$("#review-list .review-item"), { opacity: [0, 1], x: [-8, 0], duration: 280, delay: stag(40), ease: "out(3)" });
  $$("#review-list [data-l]").forEach((b) => b.addEventListener("click", () => labelReview(b.closest(".review-item"), b.dataset.l)));
}

async function labelReview(item, label) {
  if (!item || item.dataset.busy) return;
  item.dataset.busy = "1";
  try {
    await api(`/api/inspections/${item.dataset.id}/feedback`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ label }),
    });
    toast(`Labeled ${label} and added to the dataset.`);
    const done = () => { loadReview(); refreshStatus(); };
    if (motionOn) {
      A.createTimeline({ onComplete: done })
        .add(item, { opacity: 0, x: label === "acceptable" ? -40 : 40, duration: 220, ease: "in(2)" })
        .add(item, { height: 0, paddingTop: 0, paddingBottom: 0, marginTop: 0, borderWidth: 0, duration: 200, ease: "inOut(2)" });
    } else done();
  } catch (err) { delete item.dataset.busy; toast(err.message); }
}

// ---------- keyboard shortcuts ----------
document.addEventListener("keydown", (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName)) return;
  const key = e.key.toLowerCase();
  if (key !== "a" && key !== "d") return;
  const label = key === "a" ? "acceptable" : "defective";
  const active = $(".panel.active").id;
  if (active === "tab-review") labelReview($("#review-list .review-item"), label);
  else if (active === "tab-inspect" && !$("#result").classList.contains("hidden")) sendFeedback(label);
});

// ---------- settings ----------
function updateThresholdOutputs() {
  let lo = Number($("#tlow").value), hi = Number($("#thigh").value);
  $("#tlow-out").textContent = lo.toFixed(2);
  $("#thigh-out").textContent = hi.toFixed(2);
  const bad = lo >= hi;
  const zones = $$("#zones-preview .zone");
  if (!bad) {
    zones[0].style.flexGrow = lo; zones[1].style.flexGrow = hi - lo; zones[2].style.flexGrow = 1 - hi;
  }
  $("#zone-summary").textContent = bad
    ? "The low cutoff must be below the high cutoff."
    : `A score of 54% would be: ${0.54 < lo ? "Acceptable" : 0.54 > hi ? "Defective" : "Needs manual review"}. About ${Math.round((hi - lo) * 100)}% of the score range goes to manual review.`;
  $("#zone-summary").className = "small " + (bad ? "status error" : "muted");
  $("#save-thresholds").disabled = bad;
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
    setStatus(st, "Cutoffs saved. New inspections use them.", "success"); refreshStatus();
  } catch (err) { setStatus(st, err.message, "error"); }
});

$("#save-key").addEventListener("click", async () => {
  const st = $("#key-status");
  try { localStorage.setItem("craftcheck_admin_key", $("#admin-key").value); } catch { /* storage unavailable */ }
  try { await api("/api/auth/check", { method: "POST" }); setStatus(st, "Key accepted.", "success"); }
  catch { setStatus(st, "Key rejected. Check it with whoever set up the server.", "error"); }
  $("#admin-key").value = "";
});

// ---------- start ----------
(async function init() {
  const tab = location.hash.slice(1);
  showTab(TABS.includes(tab) ? tab : "overview");
  requestAnimationFrame(() => { placeTabInk(false); $$(".seg-group").forEach((g) => placeSegInk(g, false)); });
  try {
    await refreshStatus();
    loadRecent(); loadReviewCount();
  } catch (err) {
    $("#model-badge").textContent = "Server unreachable";
    setStatus($("#inspect-status"), "Cannot reach the server: " + err.message, "error");
  }
})();
