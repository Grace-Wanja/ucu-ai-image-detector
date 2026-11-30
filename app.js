// MazimaCheck v2: page behaviour. The model code is in engine.js, the batch test in batch.js.
const VCLASS = { "real": "real", "AI-generated": "ai", "uncertain": "unsure" };
const VTEXT = { "real": "Likely real", "AI-generated": "Likely AI-generated", "uncertain": "Uncertain" };
const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
let current = null;            // the photo on the desk: { file, bmp, result, map }
let modelReady = null, modelFailed = false;

/* ---------------- views ---------------- */
function show(view) {
  document.querySelectorAll(".view").forEach((s) => (s.hidden = s.id !== "v-" + view));
  document.querySelectorAll(".tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.view === view)));
  if (view === "history") renderHistory();
  if (view === "lab") { $("labneed").hidden = !!current; $("labgo").hidden = !current; }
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
    await loadFaces().catch((e) => console.warn("face finder unavailable", e));
    // The face-swap model is not loaded: it flagged real faces too often to show to users (see the report).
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
function photoError(msg) { $("error").textContent = msg; $("error").hidden = false; $("droptext").textContent = "You can also drop a photo here or paste one."; }

async function onPhoto(file) {
  if (!file) return;
  $("error").hidden = true;
  if (!/^image\//.test(file.type) && !/\.(jpe?g|png|webp|bmp|gif)$/i.test(file.name || "")) return photoError("That file is not a picture. Choose a JPG, PNG or WebP photo.");
  if (file.size > MAX_MB * 1024 * 1024) return photoError(`That photo is larger than ${MAX_MB} MB. Choose a smaller copy.`);
  show("photo");
  $("droptext").textContent = session ? "Checking the photo" : "Your photo is waiting for the model to finish loading. It will be checked automatically.";
  try {
    await ensureModel();
    $("droptext").textContent = "Checking the photo";
    const t0 = performance.now();
    const result = await analyseFile(file, true);
    const faces = await detectFaces(result.bmp).catch((e) => { console.warn(e); return []; });
    await scoreFaces(result.bmp, faces);
    const ms = performance.now() - t0;
    if (current && current.bmp && current.bmp.close) current.bmp.close();
    current = { file, bmp: result.bmp, result, faces, map: null, name: file.name || "pasted photo", ms };
    renderPhoto();
    fileFacts(file).then((f) => renderFacts(f)).catch(() => renderFacts({ exif: {}, credentials: false }));
    saveHistory({ kind: "photo", name: current.name, p: result.p, verdict: result.label, w: result.width, h: result.height, thumb: thumbOf(result.bmp) });
  } catch (e) {
    console.error(e);
    photoError(session ? "That photo could not be read. Try saving it again as JPG or PNG." : "The model could not be loaded on this connection. Check the signal and choose the photo again; the download restarts and continues.");
  }
}

function renderPhoto() {
  const r = current.result;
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
  renderFaces();
  $("facts").innerHTML = "";
  $("droptext").textContent = "You can also drop a photo here or paste one.";
}

/* ---------------- faces ---------------- */
function placeOverlay(c) {
  const img = $("preview"), w = img.clientWidth, h = img.clientHeight, dpr = window.devicePixelRatio || 1;
  c.style.width = w + "px"; c.style.height = h + "px"; c.style.left = img.offsetLeft + "px"; c.style.top = img.offsetTop + "px";
  c.width = Math.round(w * dpr); c.height = Math.round(h * dpr);
  const g = c.getContext("2d"); g.scale(dpr, dpr); return { g, w, h };
}
function faceCrop(bmp, f, height = 84) {
  const pad = 0.2, x = Math.max(0, f.x - pad * f.w), y = Math.max(0, f.y - pad * f.h);
  const w = Math.min(bmp.width - x, f.w * (1 + 2 * pad)), h = Math.min(bmp.height - y, f.h * (1 + 2 * pad));
  const c = document.createElement("canvas"); c.height = height * 2; c.width = Math.max(1, Math.round(height * 2 * w / h));
  c.getContext("2d").drawImage(bmp, x, y, w, h, 0, 0, c.width, c.height);
  return c.toDataURL("image/jpeg", 0.8);
}
function renderFaces() {
  const faces = current.faces || [], c = $("facecanvas");
  c.width = c.height = 0;
  if (!faceSession) { $("facetext").textContent = "The face finder did not load, so faces were not looked for."; $("facelist").innerHTML = ""; return; }
  if (!faces.length) {
    $("facetext").textContent = "No faces found. Small or turned-away faces can be missed.";
    $("facelist").innerHTML = ""; return;
  }
  const nf = faces.length === 1 ? "face" : "faces";
  if (forgedNet) {
    const v = faces.map((f) => faceVerdict(f.p)), bad = v.filter((x) => x === "forged").length, unsure = v.filter((x) => x === "uncertain").length;
    $("facetext").textContent = `${faces.length} ${nf} found. Experimental face check: ${bad} flagged, ${unsure} uncertain. It recognises one style of face swap and sometimes flags real faces, so treat it as a hint only.` + (faces.length > 12 ? " Only the first 12 were scored." : "");
  } else $("facetext").textContent = `${faces.length} ${nf} found. The boxes show where the face finder looked. It does not judge faces on their own: the verdict above covers the whole photo.`;
  const shown = faces.slice(0, 12);
  $("facelist").innerHTML = shown.map((f, i) => `<figure class="face"><img src="${faceCrop(current.bmp, f)}" alt="Face ${i + 1}"><b>Face ${i + 1}</b><br>${Math.round(f.w)} x ${Math.round(f.h)} px${Math.min(f.w, f.h) < 64 ? ", small" : ""}${faceChip(f)}</figure>`).join("") + (faces.length > shown.length ? `<p class="small">Showing the first ${shown.length}. All ${faces.length} are boxed on the photo.</p>` : "");
  drawFaces();
}
const FACECOL = { real: "#0E7A2B", forged: "#C4161C", uncertain: "#E9B449" };
function faceChip(f) {
  const v = faceVerdict(f.p); if (!v) return "";
  return `<br><span class="tag ${{ real: "real", forged: "ai", uncertain: "unsure" }[v]}">${{ real: "Not flagged", forged: "Flagged (experimental)", uncertain: "Uncertain" }[v]} ${(100 * f.p).toFixed(0)}%</span>`;
}
function drawFaces() {
  const faces = current && current.faces, img = $("preview");
  if (!faces || !faces.length || !img.clientWidth) return;
  const { g, w } = placeOverlay($("facecanvas")), k = w / current.bmp.width;
  g.lineWidth = 2.5; g.font = "700 13px Figtree, sans-serif"; g.textBaseline = "middle";
  faces.forEach((f, i) => {
    const col = FACECOL[faceVerdict(f.p)] || "#F5B800";
    g.strokeStyle = col; g.strokeRect(f.x * k, f.y * k, f.w * k, f.h * k);
    const tx = f.x * k, ty = Math.max(0, f.y * k - 20);
    g.fillStyle = col; g.fillRect(tx, ty, 22, 20); g.fillStyle = col === "#F5B800" ? "#07361F" : "#fff"; g.fillText(String(i + 1), tx + 7, ty + 10.5);
  });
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
window.addEventListener("resize", () => { if ($("mapcanvas").width) drawMap(); if (current && $("facecanvas").width) drawFaces(); });

["file", "file2"].forEach((id) => $(id).addEventListener("change", (e) => { onPhoto(e.target.files[0]); e.target.value = ""; }));
const drop = $("drop");
["dragenter", "dragover"].forEach((t) => document.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((t) => document.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
document.addEventListener("drop", (e) => {
  const f = e.dataTransfer && e.dataTransfer.files[0]; if (!f) return;
  if (/^video\//.test(f.type)) onVideo(f); else if (!$("v-lab").hidden && e.dataTransfer.files.length > 1) return; else onPhoto(f);
});
document.addEventListener("paste", (e) => { const it = [...(e.clipboardData || {}).items || []].find((i) => i.type.startsWith("image/")); if (it) onPhoto(it.getAsFile()); });
$("tolab").addEventListener("click", () => show("lab"));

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

/* ---------------- video ---------------- */
let vRun = 0, vPoints = [];
function seekTo(video, t) {
  return new Promise((res, rej) => {
    const done = () => { video.removeEventListener("seeked", done); res(); };
    video.addEventListener("seeked", done);
    setTimeout(() => { video.removeEventListener("seeked", done); rej(new Error("seek timeout")); }, 8000);
    video.currentTime = t;
  });
}
async function onVideo(file) {
  if (!file) return;
  show("video"); $("verror").hidden = true;
  const run = ++vRun, video = $("vplayer");
  if (video.dataset.url) URL.revokeObjectURL(video.dataset.url);
  video.dataset.url = video.src = URL.createObjectURL(file);
  $("vwork").hidden = false; $("vframes").innerHTML = ""; vPoints = []; drawChart();
  $("vverdictbox").className = "verdict"; $("vverdict").textContent = "Checking frames"; $("vscore").textContent = ""; $("vvwhy").textContent = "";
  try {
    await ensureModel();
    await new Promise((res, rej) => { if (video.readyState >= 1) return res(); video.onloadedmetadata = res; video.onerror = () => rej(new Error("unreadable")); });
    const dur = video.duration;
    if (!isFinite(dur) || dur <= 0 || !video.videoWidth) throw new Error("unreadable");
    const n = Math.max(2, Math.min(parseInt($("vcount").value, 10), Math.floor(dur * 4) || 2));
    const c = document.createElement("canvas"); c.width = video.videoWidth; c.height = video.videoHeight;
    const g = c.getContext("2d", { willReadFrequently: true });
    $("vstop").hidden = false;
    for (let i = 0; i < n && run === vRun; i++) {
      const t = dur * (i + 0.5) / n;
      await seekTo(video, t);
      g.drawImage(video, 0, 0);
      const bmp = await createImageBitmap(c);
      const { p } = await scoreBitmap(bmp);
      const faces = await detectFaces(bmp).catch(() => []);
      await scoreFaces(bmp, faces, 6);
      if (run !== vRun) { bmp.close && bmp.close(); break; }
      const fp = faces.map((x) => x.p).filter((x) => x != null), worst = fp.length ? Math.max(...fp) : null;
      const pt = { t, p, faces: faces.length, worst, thumb: thumbOf(bmp, 184, faces) }; bmp.close && bmp.close();
      vPoints.push(pt); drawChart(dur);
      const v = verdictFor(p), b = document.createElement("button");
      b.className = VCLASS[v]; b.innerHTML = `<img src="${pt.thumb}" alt="Frame at ${t.toFixed(1)} seconds">${t.toFixed(1)} s, ${(100 * p).toFixed(0)}%<small>${faces.length} ${faces.length === 1 ? "face" : "faces"}${worst != null ? ", top face " + (100 * worst).toFixed(0) + "%" : ""}</small>`;
      b.addEventListener("click", () => { video.currentTime = t; });
      $("vframes").appendChild(b);
      $("vstate").textContent = `Checked frame ${i + 1} of ${n}`;
    }
    $("vstop").hidden = true;
    if (!vPoints.length) return;
    const ps = vPoints.map((x) => x.p), mean = ps.reduce((a, b) => a + b, 0) / ps.length, hot = ps.filter((p) => p >= AI_FROM).length;
    const v = verdictFor(mean);
    $("vverdictbox").className = "verdict " + VCLASS[v];
    $("vverdict").textContent = { "real": "Frame scores are mostly low", "AI-generated": "Frame scores are mostly high", "uncertain": "Frame scores are mixed" }[v];
    $("vscore").innerHTML = `<span>${(100 * mean).toFixed(1)}%</span> average AI score over ${ps.length} frames`;
    const withFaces = vPoints.filter((x) => x.faces > 0).length, most = Math.max(...vPoints.map((x) => x.faces));
    $("vvwhy").textContent = `${hot} of ${ps.length} frames read as likely AI. Highest frame ${(100 * Math.max(...ps)).toFixed(0)}%, lowest ${(100 * Math.min(...ps)).toFixed(0)}%. ` +
      (faceSession ? (withFaces ? `Faces were found in ${withFaces} of ${ps.length} frames (up to ${most} at once).` : "No faces were found in these frames.") : "") +
      (forgedNet && withFaces ? ` The experimental face check flagged a face in ${vPoints.filter((x) => x.worst != null && faceVerdict(x.worst) === "forged").length} frames. It sometimes flags real faces.` : "");
    $("vstate").textContent = run === vRun ? "Done" : "Stopped";
    saveHistory({ kind: "video", name: file.name || "recorded clip", p: mean, verdict: v, w: video.videoWidth, h: video.videoHeight, thumb: vPoints[Math.floor(vPoints.length / 2)].thumb });
  } catch (e) {
    console.error(e); $("vstop").hidden = true;
    $("verror").textContent = e.message === "unreadable" ? "This browser could not open that video. MP4 files recorded on a phone work best." : "The video check stopped early. Try a shorter clip.";
    $("verror").hidden = false;
  }
}
function drawChart(dur) {
  const c = $("vchart"), g = c.getContext("2d"), W = c.width, H = c.height, L = 52, R = 16, T = 14, B = 32;
  g.clearRect(0, 0, W, H);
  const y = (p) => T + (1 - p) * (H - T - B), D = dur || (vPoints.length ? vPoints[vPoints.length - 1].t * 1.05 : 1), x = (t) => L + (t / D) * (W - L - R);
  [[0, REAL_BELOW, "23,128,61"], [REAL_BELOW, AI_FROM, "245,184,0"], [AI_FROM, 1, "196,22,28"]].forEach(([a, b, col]) => { g.fillStyle = `rgba(${col},.2)`; g.fillRect(L, y(b), W - L - R, y(a) - y(b)); });
  g.fillStyle = css("--mute"); g.font = "600 15px Figtree, sans-serif"; g.textAlign = "right"; g.textBaseline = "middle";
  [0, REAL_BELOW, AI_FROM, 1].forEach((p) => g.fillText(pct(p), L - 6, y(p)));
  g.textAlign = "center"; g.textBaseline = "top"; g.fillText("0 s", L, H - B + 8); g.fillText(D.toFixed(0) + " s", W - R - 10, H - B + 8);
  if (!vPoints.length) return;
  g.strokeStyle = css("--ink"); g.lineWidth = 2; g.beginPath();
  vPoints.forEach((pt, i) => (i ? g.lineTo(x(pt.t), y(pt.p)) : g.moveTo(x(pt.t), y(pt.p)))); g.stroke();
  vPoints.forEach((pt) => { g.fillStyle = `rgb(${tileColour(pt.p)})`; g.beginPath(); g.arc(x(pt.t), y(pt.p), 5, 0, 7); g.fill(); g.strokeStyle = css("--ink"); g.lineWidth = 1.5; g.stroke(); });
  c._x = x;
}
$("vchart").addEventListener("click", (e) => {
  const c = $("vchart"); if (!vPoints.length || !c._x) return;
  const px = (e.clientX - c.getBoundingClientRect().left) * c.width / c.clientWidth;
  const near = vPoints.reduce((a, b) => (Math.abs(c._x(b.t) - px) < Math.abs(c._x(a.t) - px) ? b : a));
  $("vplayer").currentTime = near.t;
});
["vfile"].forEach((id) => $(id).addEventListener("change", (e) => { onVideo(e.target.files[0]); e.target.value = ""; }));
$("vstop").addEventListener("click", () => { vRun++; $("vstate").textContent = "Stopped"; $("vstop").hidden = true; });

/* ---------------- history (kept on this device only) ---------------- */
const HKEY = "mz-history-v1";
function thumbOf(bmp, size = 128, faces = []) {
  const k = size / Math.max(bmp.width, bmp.height), c = document.createElement("canvas");
  c.width = Math.max(1, Math.round(bmp.width * k)); c.height = Math.max(1, Math.round(bmp.height * k));
  const g = c.getContext("2d"); g.drawImage(bmp, 0, 0, c.width, c.height);
  g.strokeStyle = "#F5B800"; g.lineWidth = 2;
  faces.forEach((f) => g.strokeRect(f.x * k, f.y * k, f.w * k, f.h * k));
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

window.addEventListener("hashchange", () => { const v = location.hash.slice(1); if (["photo", "video", "lab", "history", "about"].includes(v)) show(v); });
/* ---------------- start ---------------- */
const first = location.hash.slice(1);
show(["photo", "video", "lab", "history", "about"].includes(first) ? first : "photo");
startModel();
window.__mz = { onPhoto, onVideo, runLab, toggleMap, get current() { return current; }, get vPoints() { return vPoints; }, ready: () => modelReady };

// landing: cards that open the photo picker, and the verdict reader
document.querySelectorAll("[data-go=pick]").forEach((b) => b.addEventListener("click", () => $("file").click()));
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
