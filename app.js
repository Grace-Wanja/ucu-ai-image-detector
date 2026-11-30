// MazimaCheck v2: page behaviour. The model code is in engine.js, the batch test in batch.js.
const VCLASS = { "real": "real", "AI-generated": "ai", "uncertain": "unsure" };
const VTEXT = { "real": "Likely real", "AI-generated": "Likely AI-generated", "uncertain": "Uncertain" };
const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
let current = null;            // the photo on the desk: { file, bmp, result, map }
let modelReady = null, modelFailed = false;
let after = null;           // set by a card or the Lab: "map" shows the map, "lab" runs the stress test, once the photo is checked

/* ---------------- views ---------------- */
function show(view) {
  document.querySelectorAll(".view").forEach((s) => (s.hidden = s.id !== "v-" + view));
  document.querySelectorAll(".tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.view === view)));
  if (view === "history") renderHistory();
  if (view === "lab") { $("labneed").hidden = !!current; $("labneed").textContent = "Choose a photo to test. It is checked first, then the stress test runs on its own."; $("labgo").hidden = !current; $("labpick").hidden = !!current; if (current) $("labwhich").textContent = "Photo: " + current.name; }
  if (location.hash !== "#" + view) history.replaceState(null, "", "#" + view);
  window.scrollTo(0, 0);
}
document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => show(b.dataset.view)));

/* ---------------- model state ---------------- */
function startModel() {
  modelFailed = false;
  $("modelstate").textContent = "Starting the model";
  modelReady = loadModel((frac, fromDevice) => {
    $("statefill").style.width = Math.round(100 * frac) + "%";
    $("modelstate").textContent = fromDevice ? "Opening the saved model" : `Downloading the model, ${Math.round(100 * frac)}%`;
  }).then(async (info) => {
    $("modelstate").textContent = info.fromDevice ? "Model ready (saved on this device)" : "Model ready and saved for next time";
    $("statefill").style.width = "100%";
    drawGauge();
    document.querySelectorAll(".zr").forEach((e) => (e.textContent = pct(REAL_BELOW)));
    document.querySelectorAll(".za").forEach((e) => (e.textContent = pct(AI_FROM)));
  });
  modelReady.catch((e) => {
    console.error(e);
    modelFailed = true;
    $("modelstate").textContent = e.message === "offline-no-model"
      ? "You are offline and the model has not been saved yet. Connect once to download it."
      : "The model could not be loaded: " + (e.message || "unknown error") + " It will be tried again with your next photo.";
  });
}

/* ---------------- gauge ---------------- */
function drawGauge() {
  $("zreal").style.width = (100 * REAL_BELOW) + "%";
  $("zunsure").style.width = (100 * (AI_FROM - REAL_BELOW)) + "%";
  $("zai").style.width = (100 * (1 - AI_FROM)) + "%";
  let h = "";
  for (let i = 0; i <= 20; i++) h += `<span class="${i % 2 ? "" : "major"}" style="left:${i * 5}%"></span>`;
  [REAL_BELOW, AI_FROM].forEach((v) => (h += `<em style="left:${100 * v}%">${pct(v)}</em>`));
  $("ticks").innerHTML = h;
}

/* A failed load is restarted for the next photo, so one dropped connection never leaves the app stuck. */
function ensureModel() {
  if (modelFailed) startModel();
  return modelReady;
}

/* ---------------- photo ---------------- */
function photoError(msg) { $("error").textContent = msg; $("error").hidden = false; $("droptext").textContent = "You can also drop a photo here or paste one. Choose several photos at once and they go to the batch test."; }

async function onPhoto(file) {
  if (!file) return;
  $("error").hidden = true;
  if (!/^image\//.test(file.type) && !/\.(jpe?g|png|webp|bmp|gif)$/i.test(file.name || "")) return photoError("That file is not a picture. Choose a JPG, PNG or WebP photo.");
  if (file.size > MAX_MB * 1024 * 1024) return photoError(`That photo is larger than ${MAX_MB} MB. Choose a smaller copy.`);
  const then = after; after = null;
  if (then === "lab") { show("lab"); $("labneed").hidden = false; $("labneed").textContent = "Checking your photo first"; $("labgo").hidden = true; $("labpick").hidden = true; }
  else show("photo");
  $("droptext").textContent = session ? "Checking the photo" : "Your photo is waiting for the model to finish loading. It will be checked automatically.";
  try {
    await ensureModel();
    $("droptext").textContent = "Checking the photo";
    const t0 = performance.now();
    const result = await analyseFile(file, true);
    const ms = performance.now() - t0;
    if (current && current.bmp && current.bmp.close) current.bmp.close();
    current = { file, bmp: result.bmp, result, map: null, name: file.name || "pasted photo", ms };
    renderPhoto();
    fileFacts(file).then((f) => renderFacts(f)).catch(() => renderFacts({ exif: {}, credentials: false }));
    if (then === "map") toggleMap().catch((e) => console.error(e));
    if (then === "lab") { show("lab"); runLab(); }
    saveHistory({ kind: "photo", name: current.name, p: result.p, verdict: result.label, w: result.width, h: result.height, thumb: thumbOf(result.bmp) });
  } catch (e) {
    console.error(e);
    if (then === "lab") show("photo");
    photoError(session ? "That photo could not be read. Try saving it again as JPG or PNG." : "The model could not be loaded on this connection. Check the signal and choose the photo again; the download restarts and continues.");
  }
}

function renderPhoto() {
  const r = current.result;
  if (!(history.state && history.state.res)) history.pushState({ res: 1 }, "", "#photo");
  $("p-empty").hidden = true; $("p-result").hidden = false;
  $("timing").textContent = current.ms ? `Checked on this device in ${(current.ms / 1000).toFixed(1)} s. Nothing was uploaded.` : "";
  const img = $("preview");
  if (img.dataset.url) URL.revokeObjectURL(img.dataset.url);
  img.dataset.url = img.src = URL.createObjectURL(current.file);
  clearMap();
  $("verdictbox").className = "verdict " + VCLASS[r.label];
  $("verdict").textContent = VTEXT[r.label];
  $("score").textContent = (100 * r.p).toFixed(1) + "%";
  $("vwhy").textContent = r.label === "real" ? `Scores below ${pct(REAL_BELOW)} were real 84% of the time in our tests.`
    : r.label === "AI-generated" ? `Scores of ${pct(AI_FROM)} and above were AI 78% of the time in our tests.`
    : "In this range the model was right barely more often than a coin toss.";
  $("vmeans").innerHTML = `<b>What this means.</b> ${{
    "real": "The model found no strong sign that this photo was made by AI. That does not guarantee it is genuine, because some AI images score here too. If it matters, run a reverse image search below.",
    "uncertain": "The model cannot tell. Treat this as no answer. Look at the suspicion map, run a reverse image search below, and try to find where the photo first appeared.",
    "AI-generated": "The model found strong signs of AI generation, but that is not proof: about 1 in 5 photos that scored here were real. Find the original source before you share it."
  }[r.label]} <a href="#about">How to read a verdict</a>`;
  $("pin").style.left = (100 * r.p) + "%"; $("pinval").textContent = (100 * r.p).toFixed(0) + "%";
  $("notes").innerHTML = r.notes.map((n) => `<li>${esc(n)}</li>`).join("");
  $("facts").innerHTML = "";
  $("droptext").textContent = "You can also drop a photo here or paste one. Choose several photos at once and they go to the batch test.";
}

function renderFacts(f) {
  const r = current.result, file = current.file, mp = r.width * r.height / 1e6;
  const kb = file.size / 1024, rows = [];
  rows.push(["Size", `${r.width} x ${r.height} pixels (${mp.toFixed(1)} megapixels)`]);
  rows.push(["File", `${(file.type || "unknown type").replace("image/", "").toUpperCase()}, ${kb > 1024 ? (kb / 1024).toFixed(1) + " MB" : kb.toFixed(0) + " KB"}`]);
  const e = f.exif || {};
  if (e.make || e.model) rows.push(["Camera", [e.make, e.model].filter(Boolean).join(" ")]);
  if (e.taken || e.modified) rows.push(["Date in file", e.taken || e.modified]);
  if (e.software) rows.push(["Software", e.software]);
  if (!e.make && !e.model && !e.taken && !e.software) rows.push(["Camera details", "None in the file. Chat apps and screenshots strip them, so this alone proves nothing."]);
  rows.push(["Content Credentials", f.credentials ? "A label is embedded in this file. MazimaCheck does not verify it yet." : "No label found"]);
  $("facts").innerHTML = rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("");
}

/* ---------------- suspicion map ---------------- */
function tileColour(p) { return p < REAL_BELOW ? "23,128,61" : (p >= AI_FROM ? "196,22,28" : "245,184,0"); }
function clearMap() {
  const c = $("mapcanvas"); c.width = c.height = 0;
  $("mapbtn").textContent = "Show the suspicion map"; $("mapbtn").disabled = false;
  $("mapstate").textContent = ""; $("maplegend").hidden = true;
}
function drawMap() {
  const m = current && current.map, img = $("preview"), c = $("mapcanvas");
  if (!m || !img.clientWidth) return;
  const w = img.clientWidth, h = img.clientHeight, dpr = window.devicePixelRatio || 1;
  c.style.width = w + "px"; c.style.height = h + "px"; c.style.left = img.offsetLeft + "px"; c.style.top = img.offsetTop + "px";
  c.width = Math.round(w * dpr); c.height = Math.round(h * dpr);
  const g = c.getContext("2d"); g.scale(dpr, dpr);
  const tw = w / m.cols, th = h / m.rows, k = w / m.W;
  g.font = "700 12px Figtree, sans-serif"; g.textBaseline = "top";
  for (const t of m.tiles) {
    const col = tileColour(t.p), a = 0.22 + 0.4 * Math.abs(t.p - 0.5) * 2;
    g.fillStyle = `rgba(${col},${a.toFixed(2)})`; g.fillRect(t.c * tw, t.r * th, tw, th);
    g.strokeStyle = "rgba(255,255,255,.55)"; g.lineWidth = 1; g.strokeRect(t.c * tw + .5, t.r * th + .5, tw - 1, th - 1);
    g.strokeStyle = "#fff"; g.lineWidth = 1.5; g.strokeRect(t.x * k, t.y * k, CROP * k, CROP * k);
    if (tw > 44) { g.fillStyle = "rgba(15,30,54,.85)"; g.fillRect(t.c * tw + 4, t.r * th + 4, 34, 18); g.fillStyle = "#fff"; g.fillText((100 * t.p).toFixed(0) + "%", t.c * tw + 8, t.r * th + 7); }
  }
}
async function toggleMap() {
  if (!current) return;
  const c = $("mapcanvas");
  if (current.map && c.width) { c.width = c.height = 0; $("mapbtn").textContent = "Show the suspicion map"; $("maplegend").hidden = true; return; }
  if (!current.map) {
    const mine = current;
    $("mapbtn").disabled = true;
    const m = await suspicionMap(mine.bmp, (d, n) => ($("mapstate").textContent = `Reading sample ${d} of ${n}`));
    $("mapbtn").disabled = false;
    if (mine !== current) return;
    if (!m) { $("mapstate").textContent = "This photo is too small for a map."; return; }
    mine.map = m;
    const hot = m.tiles.filter((t) => t.p >= AI_FROM).length;
    $("mapstate").textContent = `${m.tiles.length} samples, average ${(100 * m.mean).toFixed(0)}%. ${hot} of ${m.tiles.length} read as likely AI.`;
  }
  drawMap(); $("mapbtn").textContent = "Hide the suspicion map"; $("maplegend").hidden = false;
}
$("mapbtn").addEventListener("click", () => toggleMap().catch((e) => { console.error(e); $("mapbtn").disabled = false; $("mapstate").textContent = "The map could not be drawn for this photo."; }));
window.addEventListener("resize", () => { if ($("mapcanvas").width) drawMap(); });

["file", "file2"].forEach((id) => $(id).addEventListener("change", (e) => {
  const fs = e.target.files;
  if (fs && fs.length > 1) { openBatch(fs); e.target.value = ""; return; }   // several photos at once go to the batch test
  onPhoto(fs[0]); e.target.value = "";
}));
function openBatch(fs) {
  after = null; show("lab");
  if (fs) onBatchPick(Array.from(fs));
  setTimeout(() => $("batch").scrollIntoView({ behavior: "smooth", block: "start" }), 50);
}
$("tobatch").addEventListener("click", () => openBatch(null));
const drop = $("drop");
["dragenter", "dragover"].forEach((t) => document.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((t) => document.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
document.addEventListener("drop", (e) => {
  const f = e.dataTransfer && e.dataTransfer.files[0]; if (!f) return;
  if (/^video\//.test(f.type)) return photoError("MazimaCheck checks photos only. Choose a JPG, PNG or WebP photo.");
  if (e.dataTransfer.files.length > 1) return openBatch(e.dataTransfer.files);
  if (!$("v-lab").hidden) after = "lab";
  onPhoto(f);
});
document.addEventListener("paste", (e) => { const it = [...(e.clipboardData || {}).items || []].find((i) => i.type.startsWith("image/")); if (it) onPhoto(it.getAsFile()); });
$("tolab").addEventListener("click", () => { show("lab"); runLab(); });

/* ---------------- lab: chat-app stress test ---------------- */
const STEPS = [
  { name: "As you gave it", longest: Infinity, q: null },
  { name: "Light: 2048 px, quality 85", longest: 2048, q: 0.85 },
  { name: "Typical chat: 1600 px, quality 75", longest: 1600, q: 0.75 },
  { name: "Heavy: 1280 px, quality 60", longest: 1280, q: 0.60 },
  { name: "Forwarded many times: 800 px, quality 45", longest: 800, q: 0.45 },
];
let labBusy = false;
async function runLab() {
  if (!current || labBusy) return;
  labBusy = true; $("labrun").disabled = true; $("labout").innerHTML = ""; $("labsum").textContent = "";
  const mine = current, ps = [];
  try {
    for (let i = 0; i < STEPS.length; i++) {
      const s = STEPS[i];
      $("labstate").textContent = `Step ${i + 1} of ${STEPS.length}`;
      let p, info;
      if (s.q == null) { p = mine.result.p; info = `${mine.result.width} x ${mine.result.height}`; }
      else { const d = await degrade(mine.bmp, s.longest, s.q); p = (await scoreBitmap(d.bmp)).p; info = `${d.w} x ${d.h}, ${(d.bytes / 1024).toFixed(0)} KB`; d.bmp.close && d.bmp.close(); }
      ps.push(p);
      const v = verdictFor(p);
      $("labout").insertAdjacentHTML("beforeend", `<div class="step"><div><b>${esc(s.name)}</b><br><span class="small">${info}</span></div><div class="track"><b style="width:${(100 * p).toFixed(1)}%;background:rgb(${tileColour(p)})"></b></div><div class="num">${(100 * p).toFixed(1)}%</div><div class="tag ${VCLASS[v]}">${VTEXT[v].replace("-generated", "")}</div></div>`);
    }
    const verdicts = new Set(ps.map(verdictFor)), swing = 100 * (Math.max(...ps) - Math.min(...ps));
    $("labsum").textContent = verdicts.size === 1
      ? `The verdict held across the original and all four re-saved copies. The score moved by ${swing.toFixed(0)} points.`
      : `The verdict changed as the photo was shrunk and compressed, and the score moved by ${swing.toFixed(0)} points. A copy of this photo that has travelled through chat apps could get a different answer from the original.`;
    $("labstate").textContent = "";
  } catch (e) { console.error(e); $("labstate").textContent = "The stress test could not finish on this photo."; }
  labBusy = false; $("labrun").disabled = false;
}
$("labrun").addEventListener("click", runLab);


/* ---------------- history (kept on this device only) ---------------- */
const HKEY = "mz-history-v1";
function thumbOf(bmp, size = 128) {
  const k = size / Math.max(bmp.width, bmp.height), c = document.createElement("canvas");
  c.width = Math.max(1, Math.round(bmp.width * k)); c.height = Math.max(1, Math.round(bmp.height * k));
  const g = c.getContext("2d"); g.drawImage(bmp, 0, 0, c.width, c.height);
  return c.toDataURL("image/jpeg", 0.6);
}
function readHistory() { try { return JSON.parse(localStorage.getItem(HKEY) || "[]"); } catch (e) { return []; } }
function saveHistory(item) {
  try {
    const list = readHistory(); list.unshift({ ...item, at: new Date().toISOString() });
    localStorage.setItem(HKEY, JSON.stringify(list.slice(0, 60)));
  } catch (e) { /* storage full or blocked: history is a convenience, so carry on */ }
}
function renderHistory() {
  const list = readHistory();
  $("hempty").hidden = !!list.length;
  $("hlist").innerHTML = list.map((h) => `<div class="hitem ${VCLASS[h.verdict] || ""}"><img src="${h.thumb}" alt=""><div><b>${esc(h.name)}</b><span>${h.kind === "video" ? "Video" : "Photo"}, ${h.w} x ${h.h}, ${new Date(h.at).toLocaleString()}</span><br><span class="tag ${VCLASS[h.verdict] || ""}">${VTEXT[h.verdict] || ""}</span></div><strong>${(100 * h.p).toFixed(0)}%</strong></div>`).join("");
}
$("hclear").addEventListener("click", () => { try { localStorage.removeItem(HKEY); } catch (e) {} renderHistory(); });
$("hexport").addEventListener("click", () => {
  const q = (t) => '"' + String(t).replace(/"/g, '""') + '"';
  const lines = readHistory().map((h) => [h.at, h.kind, q(h.name), h.p.toFixed(4), h.verdict, h.w, h.h].join(","));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([["checked_at,kind,name,ai_score,verdict,width,height", ...lines].join("\n")], { type: "text/csv" }));
  a.download = "mazimacheck_history.csv"; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 2000);
});

/* ---------------- install and offline ---------------- */
let installEvent = null;
window.addEventListener("beforeinstallprompt", (e) => { e.preventDefault(); installEvent = e; $("install").hidden = false; });
$("install").addEventListener("click", async () => { if (!installEvent) return; installEvent.prompt(); await installEvent.userChoice; installEvent = null; $("install").hidden = true; });
if ("serviceWorker" in navigator && location.protocol === "https:") navigator.serviceWorker.register("sw.js").catch((e) => console.warn(e));

// in-page links (footer, cards, "How to read a verdict") switch view at once
document.addEventListener("click", (e) => {
  const l = e.target.closest && e.target.closest("a[href^='#']"); if (!l || l.classList.contains("brand") || l.classList.contains("skip")) return;
  const v = l.getAttribute("href").slice(1); if (!["photo", "lab", "history", "about"].includes(v)) return;
  e.preventDefault(); show(v);
});
window.addEventListener("hashchange", () => { const v = location.hash.slice(1); if (["photo", "lab", "history", "about"].includes(v)) show(v); });
/* ---------------- start ---------------- */
const first = location.hash.slice(1);
show(["photo", "lab", "history", "about"].includes(first) ? first : "photo");
startModel();
window.__mz = { onPhoto, runLab, toggleMap, get current() { return current; }, ready: () => modelReady };

// landing: cards that open the photo picker, and the verdict reader
document.querySelectorAll("[data-go]").forEach((b) => b.addEventListener("click", () => {
  if (b.dataset.go === "lab" && current) { show("lab"); runLab(); return; }
  after = b.dataset.go === "pick" ? null : b.dataset.go; $("file").click();
}));
// choosing a photo the ordinary way never carries over a card's follow-up
["file", "file2"].forEach((id) => { const l = $(id).closest("label"); l.addEventListener("click", (e) => { if (e.target === l) after = null; }); });
$("file3").addEventListener("change", (e) => { after = "lab"; onPhoto(e.target.files[0]); e.target.value = ""; });
$("file4").addEventListener("change", (e) => { after = "lab"; onPhoto(e.target.files[0]); e.target.value = ""; });
// the logo returns to the start screen
function goStart() { show("photo"); $("p-result").hidden = true; $("p-empty").hidden = false; }
document.querySelector(".brand").addEventListener("click", (e) => { e.preventDefault(); goStart(); });
$("backbtn").addEventListener("click", () => { if (history.state && history.state.res) history.back(); else goStart(); });
$("cardbatch").addEventListener("click", () => openBatch(null));
// the phone's back button leaves a result and returns to the start screen
window.addEventListener("popstate", () => { if (!$("p-result").hidden && !(history.state && history.state.res)) goStart(); });
(function () {
  const band = document.querySelector(".rband"); if (!band) return;
  const pin = $("rpin"), tabs = [...band.querySelectorAll(".z")];
  function pick(t) {
    tabs.forEach((x) => x.setAttribute("aria-selected", x === t));
    document.querySelectorAll(".rtext [data-for]").forEach((d) => (d.hidden = d.dataset.for !== t.dataset.z));
    pin.style.left = t.offsetLeft + t.offsetWidth / 2 + "px";
  }
  tabs.forEach((t) => t.addEventListener("click", () => pick(t)));
  const again = () => pick(tabs.find((x) => x.getAttribute("aria-selected") === "true"));
  addEventListener("resize", again); new ResizeObserver(again).observe(band);
})();

// the result page has no headline band, so the header gets its own band-coloured background there
(function () {
  const sync = () => document.body.classList.toggle("res", !$("p-result").hidden && !$("v-photo").hidden);
  const mo = new MutationObserver(sync);
  mo.observe($("p-result"), { attributes: true, attributeFilter: ["hidden"] }); mo.observe($("v-photo"), { attributes: true, attributeFilter: ["hidden"] }); sync();
})();
