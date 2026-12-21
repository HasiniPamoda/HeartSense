import { Strip, overview, heroStrip, spark, beatPlot, whyPlot, COLOURS } from "./ecg.js";
import { KIND, esc, pct, num, many, clock, verdict } from "./text.js";

const main = document.querySelector("#main"), nav = document.querySelector("#nav"), menu = document.querySelector(".menu");
const state = { info: null, samples: null, source: null, preview: null, result: null, beat: null, upload: null };
let live = []; // things to switch off when leaving a page
const $ = (s, root = main) => root.querySelector(s), $$ = (s, root = main) => [...root.querySelectorAll(s)];
const ORDER = ["N", "S", "V", "F", "Q"];
const dot = c => `<i class="key" style="background:${COLOURS[c]}"></i>`;
const best = b => Math.max(...b.p);

async function api(path, options) {
  let res;
  try { res = await fetch(path, options); }
  catch { throw new Error("HeartSense isn't responding. Check that the program is still running in your terminal, then try again."); }
  if (!res.ok) {
    let detail; try { detail = (await res.json()).detail; } catch { /* not JSON */ }
    throw new Error(typeof detail === "string" ? detail : "Something went wrong while reading this. Please try again.");
  }
  return res.json();
}
const busy = text => `<div class="busy" role="status"><svg viewBox="0 0 110 34" aria-hidden="true"><path d="M0 20h34l5-8 7 20 8-30 6 18h50"/></svg><span>${text}</span></div>`;
const problem = text => `<div class="msg bad" role="alert"><p>${esc(text)}</p></div>`;

const breakdown = counts => {
  const total = ORDER.reduce((a, c) => a + counts[c], 0);
  return `<div class="breakdown">${ORDER.map(c => `<div class="bar"><span>${dot(c)}${KIND[c].short}</span><span class="track"><span class="fill" style="display:block;width:${counts[c] / total * 100}%;background:${COLOURS[c]}"></span></span><span class="val num">${num(counts[c])}</span></div>`).join("")}</div>`;
};
const probabilities = b => `<div class="breakdown">${ORDER.map((c, i) => `<div class="bar"><span>${dot(c)}${KIND[c].short}</span><span class="track"><span class="fill" style="display:block;width:${(b.p[i] * 100).toFixed(1)}%;background:${COLOURS[c]}"></span></span><span class="val num">${pct(b.p[i])}</span></div>`).join("")}</div>`;
const tag = b => b.unsure ? `<span class="tag maybe">The model is unsure</span>` : b.flagged ? `<span class="tag flag">Potentially abnormal pattern</span>` : `<span class="tag">Normal-pattern classification</span>`;
const plot = b => { const ref = b.cls === "N" ? "N" : b.cls; return beatPlot(b.wave, state.info.typical[ref], COLOURS[b.cls], `Typical ${ref}`); };
const expert = b => b.expert ? `<p class="small soft">${b.expert === b.cls ? "The label in the dataset is the same" : `The label in the dataset is different: <strong>${KIND[b.expert].name.toLowerCase()}</strong>`}.</p>` : "";

async function analyse(source) {
  state.result = await api(`/api/analyse?source=${encodeURIComponent(source)}`, { method: "POST" });
  const r = state.result; state.source = source;
  state.beat = (r.beats.find(b => b.flagged) ?? r.beats[0]).i;
}

/* ---------- Home ---------- */
async function home() {
  main.innerHTML = `
  <section class="hero"><div class="wrap">
    <h1>Your heart tells a story through every beat</h1>
    <p class="lead">HeartSense helps explore those patterns using ECG analysis and machine learning.</p>
    <a class="btn main big" href="#/analyse">Start analysing</a></div>
    <figure><canvas aria-hidden="true"></canvas><figcaption class="wrap">Real sample ECG from the MIT-BIH Arrhythmia Database, recording 103.</figcaption></figure>
  </section>
  <div class="wrap page">
    <section class="twocol">
      <div><h2>What it's for</h2><p style="margin-top:.6rem">An ECG records the heart's electrical activity as a line. HeartSense finds each beat in that line, compares its shape and timing with thousands labelled by cardiologists, and shows you which ones look different.</p></div>
      <div><h2>What it can't do</h2><p style="margin-top:.6rem">It is a university-style learning project. It can't diagnose anything, it makes mistakes, and it hasn't been tested in a clinic. If you're worried about your heart, please talk to a doctor.</p></div>
    </section>
    <section><h2>Two views of the same heart</h2><p style="margin-top:.6rem">An ECG shows how the heart's electrical signal behaves, beat by beat. An MRI scan shows its structure. Doctors often look at both: irregular rhythms such as atrial fibrillation tend to go together with an enlarged left atrium, the chamber the MRI model measures. HeartSense lets you explore each side.</p></section>
    <section class="modules">
      <article class="module"><div class="pic"><canvas data-mini aria-hidden="true"></canvas></div><div><h2>Heartbeats</h2><p>Choose a sample or bring your own ECG file. You'll see every beat sorted into one of five groups, on a strip you can play, zoom and click.</p><a href="#/analyse">Look at an ECG</a></div></article>
      <article class="module"><div class="pic" data-mri></div><div><h2>Heart MRI</h2><p>A second model outlines the left atrium in 3D MRI scans and measures its volume. Try a sample, or upload a scan of your own.</p><a href="#/mri">Look at a heart scan</a></div></article>
    </section>
  </div>`;
  const strip = await api("/api/preview?source=sample:steady");
  if (!$(".hero canvas")) return;
  heroStrip($(".hero canvas"), strip.signal.slice(0, 125 * 14), 125);
  api("/api/preview?source=sample:extra-lower").then(p => {
    const c = $("[data-mini]"); if (c) live.push(new Strip(c, { signal: p.signal.slice(0, 600), theme: "screen", seconds: 3.2 }));
  });
  api("/api/mri/scans").then(m => {
    const box = $("[data-mri]"); if (!box || !m.scans?.length) return;
    box.innerHTML = `<img alt="" src="/api/mri/slice?scan=${m.scans[0].id}&k=${m.scans[0].middle}&layer=image">`;
  }).catch(() => {});
}

/* ---------- ECG analysis ---------- */
async function analysePage() {
  state.samples ??= await api("/api/samples");
  main.innerHTML = `<div class="wrap page">
    <header><h1>Look at an ECG</h1><p class="lead">Pick a sample to see how it works, or use a file of your own.</p></header>
    <div class="chooser">
      <section class="card"><h2>Sample recordings</h2>
        <p class="soft small">One minute each, from real, anonymous patients in a public research dataset. The model never saw these people while learning.</p>
        <fieldset class="samples"><legend hidden>Sample recordings</legend>${state.samples.map(s => `<label class="sample"><input type="radio" name="s" value="sample:${s.id}">${spark(s.spark, 120, 38)}<span><strong>${s.title}</strong><span>${s.text}</span></span></label>`).join("")}</fieldset></section>
      <section class="card"><h2>Your own file</h2>
        <p class="soft small">Use a CSV file of ECG values. It stays in this computer's memory and is gone when HeartSense closes.</p>
        <div class="field"><label for="fs">Samples per second</label><input id="fs" type="number" min="50" max="5000" placeholder="e.g. 360" inputmode="numeric"><span class="soft small">Not needed if the file has a time column</span></div>
        <label class="drop"><input type="file" accept=".csv,.txt,text/csv"><strong>Choose a CSV file</strong><br><span class="soft small">or drop it here, up to 20 MB</span></label>
        <div data-upload aria-live="polite" style="margin-top:1rem"></div>
        <details class="small"><summary>What should the file look like?</summary>
          <p><strong>A continuous recording.</strong> One row per moment, with a voltage column and, ideally, a time column in seconds. At least 5 seconds, at most 30 minutes. <a href="/api/template/strip">Download an example</a></p>
          <p style="margin-top:.6rem"><strong>Separate beats.</strong> One heartbeat per row with 187 values, as in the Kaggle heartbeat dataset. <a href="/api/template/beats">Download an example</a></p>
        </details></section>
    </div>
    <section id="stage" aria-live="polite"></section></div>`;
  const stage = $("#stage");
  $$("[name=s]").forEach(i => { i.checked = i.value === state.source; i.onchange = () => show(i.value); });

  const send = async file => {
    if (!file) return;
    const box = $("[data-upload]"); box.innerHTML = busy("Reading your file…");
    const form = new FormData(); form.append("file", file); if ($("#fs").value) form.append("sampling_rate", $("#fs").value);
    try {
      const p = await api("/api/upload", { method: "POST", body: form });
      box.innerHTML = `<div class="msg"><p><strong>${esc(p.name)}</strong> is ready.</p></div>`;
      $$("[name=s]").forEach(i => i.checked = false); state.upload = null; show(p.source, p);
    } catch (e) { box.innerHTML = problem(e.message); state.upload = file; }
  };
  const drop = $(".drop"), input = $("input", drop);
  input.onchange = () => { send(input.files[0]); input.value = ""; };
  $("#fs").onchange = () => state.upload && send(state.upload); // a missing rate can be filled in without choosing again
  drop.ondragover = e => { e.preventDefault(); drop.classList.add("over"); }; drop.ondragleave = () => drop.classList.remove("over");
  drop.ondrop = e => { e.preventDefault(); drop.classList.remove("over"); send(e.dataTransfer.files[0]); };

  async function show(source, ready) {
    live.forEach(x => x.destroy?.()); live = [];
    if (state.result?.source !== source) state.result = null;
    state.source = source; stage.innerHTML = busy("Opening the recording…");
    try { state.preview = ready ?? await api(`/api/preview?source=${encodeURIComponent(source)}`); }
    catch (e) { stage.innerHTML = problem(e.message); return; }
    const p = state.preview;
    stage.innerHTML = `<div style="display:grid;gap:1.1rem;grid-template-columns:minmax(0,1fr)"><h2>${esc(p.name)}</h2>
      <p class="soft">${p.kind === "strip" ? `${num(p.seconds)} seconds long. Drag the strip to move along it.` : `${many(p.count, "separate beat")}${p.count > 12 ? ", the first 12 shown here" : ""}.`}${p.sample ? " Sample data." : ""}</p>
      ${p.notes.map(n => `<p class="note">${esc(n)}</p>`).join("")}
      <div class="strip"><canvas role="img" aria-label="ECG waveform of ${esc(p.name)}"></canvas></div>
      <div data-run class="row"><button class="btn main big">Analyse this ECG</button></div><div data-out></div></div>`;
    let strip = new Strip($(".strip canvas"), { signal: p.signal, seconds: innerWidth < 600 ? 4 : 9 }); live.push(strip);
    const run = $("[data-run]"), out = $("[data-out]");
    const finish = () => {
      const r = state.result, v = verdict(r); run.remove(); strip.destroy();
      const fresh = $(".strip canvas").cloneNode(); $(".strip canvas").replaceWith(fresh);
      strip = new Strip(fresh, { signal: r.signal, beats: r.beats, seconds: strip.seconds, onPick: i => { state.beat = i; pick(); } }); live.push(strip);
      out.innerHTML = `<div style="display:grid;gap:1.75rem"><div class="verdict ${r.summary.flagged ? "flag" : ""}"><h2 tabindex="-1">${v.head}</h2><p style="margin-top:.5rem">${v.body}</p></div>
        <div class="twocol"><div><h3>Beats in each group</h3><div style="margin-top:.9rem">${breakdown(r.summary.counts)}</div></div><div data-beat></div></div>
        <div class="row"><a class="btn main" href="#/monitor">Open in the monitor</a><a class="btn" href="#/results">Read the explanation</a><button class="btn" data-csv>Download as CSV</button></div></div>`;
      const pick = () => { const b = r.beats[state.beat]; $("[data-beat]").innerHTML = `<h3>Beat ${b.i + 1}: ${KIND[b.cls].name.toLowerCase()}</h3><p class="soft small" style="margin:.2rem 0 .9rem">How strongly the model leans towards each group. Click another beat on the strip to change.</p>${probabilities(b)}`; };
      pick(); strip.pick(state.beat, true); $("[data-csv]").onclick = download;
    };
    $("button", run).onclick = async () => {
      run.innerHTML = busy("Finding each beat and comparing it with what the model has learned…");
      try { await analyse(source); finish(); $("[data-out] h2").focus({ preventScroll: true }); $(".strip").scrollIntoView({ block: "start" }); }
      catch (e) { run.innerHTML = problem(e.message); }
    };
    if (state.result) finish(); else if (ready || !state.first) stage.scrollIntoView({ block: "nearest" });
    state.first = false;
  }
  if (state.source) show(state.source, state.preview?.source === state.source ? state.preview : undefined);
  else stage.innerHTML = `<p class="soft">Your ECG will appear here once you choose one.</p>`;
}
async function download() {
  const res = await fetch(`/api/export?source=${encodeURIComponent(state.source)}`, { method: "POST" });
  const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(await res.blob()), download: "heartsense_beats.csv" });
  a.click(); URL.revokeObjectURL(a.href);
}

/* ---------- Nothing analysed yet ---------- */
function empty(title, text) {
  main.innerHTML = `<div class="wrap page"><div class="empty"><h1>${title}</h1><p class="lead">${text}</p>
    <div class="row" style="margin-top:1.5rem"><button class="btn main">Show me with a sample</button><a class="btn" href="#/analyse">Choose a recording</a></div><div data-out style="margin-top:1rem"></div></div></div>`;
  $("button").onclick = async () => {
    $("[data-out]").innerHTML = busy("Analysing a sample recording…");
    try { state.preview = null; await analyse("sample:extra-lower"); route(); } catch (e) { $("[data-out]").innerHTML = problem(e.message); }
  };
}

/* ---------- Monitor ---------- */
function monitor() {
  const r = state.result;
  if (!r) return empty("The monitor is waiting for an ECG", "It plays a recording beat by beat, like the screen beside a hospital bed, and marks the beats that look different.");
  const flagged = r.beats.filter(b => b.flagged);
  main.innerHTML = `<div class="wrap page" style="gap:1.5rem">
    <header><h1>${esc(r.name)}</h1><p class="soft" style="margin-top:.4rem">${r.sample ? "Sample data. " : ""}Press play, or drag the strip and click any beat. Red dots mark potentially abnormal patterns.</p></header>
    <section class="screen" aria-label="ECG monitor">
      <div class="head num"><div class="read"><b data-rate>${r.summary.rate ?? "n/a"}</b>beats per minute</div><div class="read"><b data-time>0:00.0</b>of ${clock(r.summary.seconds)}</div><div class="read"><b>${num(r.summary.flagged)}</b>marked of ${num(r.summary.beats)}</div><div class="read now"><b data-now></b><span data-nowsub></span></div></div>
      <canvas id="big" tabindex="0" role="application" aria-label="ECG strip. Left and right arrows move between beats, plus and minus zoom, space plays or pauses."></canvas>
      <canvas id="mini" aria-hidden="true"></canvas>
      <div class="ctl"><button class="btn play">Play</button>
        <button class="btn" data-go="-1" ${flagged.length ? "" : "disabled"}>Previous marked</button><button class="btn" data-go="1" ${flagged.length ? "" : "disabled"}>Next marked</button>
        <label>Zoom <input type="range" min="0" max="100" aria-label="Zoom"></label>
        <label>Speed <select style="background:#22405B;border:1px solid #3A5C78;color:#fff;border-radius:8px;padding:.35rem .5rem"><option value=".5">Half</option><option value="1" selected>Normal</option><option value="2">Double</option></select></label></div>
    </section>
    <section class="card inspect" data-inspect aria-live="polite"></section>
    <section>${flagged.length ? `<h2>All marked beats</h2><div class="flags">${flagged.slice(0, 400).map(b => `<button class="chip" data-i="${b.i}">${dot(b.cls)}${clock(b.t)}</button>`).join("")}</div>${flagged.length > 400 ? `<p class="soft small">Showing the first 400.</p>` : ""}` : `<h2>No beats were marked</h2><p class="soft">The model classified every beat as a normal pattern. It can still miss things.</p>`}</section></div>`;
  const big = $("#big"), play = $(".play"), zoom = $("[type=range]"), max = Math.min(30, r.summary.seconds);
  let sketch = () => {}, lastBeat = -1;
  const toSlider = s => 100 - Math.log(s) / Math.log(max) * 100, fromSlider = v => Math.exp((100 - v) / 100 * Math.log(max));
  const now = b => { const el = $("[data-now]"); el.textContent = b ? KIND[b.cls].name : ""; el.classList.toggle("on", !!b?.flagged); $("[data-nowsub]").textContent = b ? (strip.playing ? "latest beat" : `beat ${b.i + 1}, ${pct(best(b))} confidence`) : ""; };
  const strip = new Strip(big, { signal: r.signal, beats: r.beats, theme: "screen", seconds: innerWidth < 600 ? 4 : 10, onPick: i => { state.beat = i; inspect(); }, onView: s => {
    const t = s.playing ? s.clock : s.start; $("[data-time]").textContent = clock(t); sketch(); zoom.value = toSlider(s.seconds);
    if (s.playing) {
      let k = -1; for (const b of r.beats) { if (b.t > t) break; k = b.i; }
      if (k !== lastBeat && k >= 0) { lastBeat = k; now(r.beats[k]); const near = r.beats.slice(Math.max(0, k - 8), k + 1); if (r.summary.rate && near.length > 3) $("[data-rate]").textContent = Math.round(60 * (near.length - 1) / (near.at(-1).t - near[0].t)); }
    } else if (r.summary.rate) $("[data-rate]").textContent = r.summary.rate;
  } });
  live.push(strip); sketch = overview($("#mini"), strip);
  const label = () => play.textContent = strip.playing ? "Pause" : "Play";
  strip.onEnd = () => { label(); now(r.beats[state.beat]); };
  const toggle = () => { strip.playing ? strip.pause() : strip.play(); label(); now(strip.playing ? null : r.beats[state.beat]); };
  const stop = () => { if (strip.playing) { strip.pause(); label(); } };
  const inspect = () => {
    const b = r.beats[state.beat]; now(b);
    $("[data-inspect]").innerHTML = `<div class="beatplot">${plot(b)}</div><div><h2>Beat ${num(b.i + 1)}: ${KIND[b.cls].name.toLowerCase()}</h2><p class="row" style="margin:.5rem 0">${tag(b)}<span class="soft num">at ${clock(b.t)}</span></p><p>${KIND[b.cls].result}</p>${expert(b)}<div style="margin-top:1rem">${probabilities(b)}</div><p style="margin-top:1rem"><a href="#/results">What does this mean?</a></p></div>`;
    $$(".chip").forEach(c => c.setAttribute("aria-pressed", +c.dataset.i === b.i));
  };
  play.onclick = toggle;
  zoom.value = toSlider(strip.seconds); zoom.oninput = () => { stop(); strip.zoom(fromSlider(+zoom.value), r.beats[state.beat]?.t >= strip.start && r.beats[state.beat]?.t <= strip.start + strip.seconds ? r.beats[state.beat].t : undefined); };
  $("select").onchange = e => strip.speed = +e.target.value;
  const jump = d => { stop(); const here = r.beats[state.beat].i, next = d > 0 ? flagged.find(b => b.i > here) ?? flagged[0] : flagged.findLast(b => b.i < here) ?? flagged.at(-1); if (next) strip.pick(next.i, true); };
  $$("[data-go]").forEach(b => b.onclick = () => jump(+b.dataset.go));
  $$(".chip").forEach(c => c.onclick = () => { stop(); strip.pick(+c.dataset.i, true); $(".screen").scrollIntoView({ block: "nearest" }); });
  big.onkeydown = e => {
    const step = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
    if (step) { stop(); strip.pick(Math.max(0, Math.min(r.beats.length - 1, state.beat + step)), true); }
    else if (e.key === " ") toggle(); else if (e.key === "+" || e.key === "=") strip.zoom(strip.seconds / 1.4, r.beats[state.beat].t); else if (e.key === "-") strip.zoom(strip.seconds * 1.4, r.beats[state.beat].t); else return;
    e.preventDefault();
  };
  strip.pick(state.beat, true);
}

/* ---------- Results and explanation ---------- */
function results() {
  const r = state.result;
  if (!r) return empty("No results yet", "Once you've analysed an ECG, this page explains what the model found in everyday words.");
  const v = verdict(r), s = r.summary, test = state.info.results[r.model], labelled = r.beats.filter(b => b.expert), same = labelled.filter(b => b.expert === b.cls).length;
  main.innerHTML = `<div class="wrap page">
    <header><p class="soft">${esc(r.name)}${r.sample ? " (sample data)" : ""}</p><div class="verdict ${s.flagged ? "flag" : ""}" style="margin-top:.8rem"><h1>${v.head}</h1><p class="lead">${v.body}</p></div></header>
    <section class="card"><div class="row" style="justify-content:space-between"><h2>One beat up close</h2><div class="row"><button class="btn" data-go="-1">Previous</button><button class="btn" data-go="1">Next</button></div></div><div class="inspect" data-inspect aria-live="polite" style="margin-top:1.2rem"></div>
      <div data-why class="beatplot" aria-live="polite" style="margin-top:1.6rem;border-top:1px solid var(--line);padding-top:1.4rem"></div></section>
    <section class="twocol"><div><h2>The whole recording</h2><div style="margin-top:1rem">${breakdown(s.counts)}</div>
      <p class="soft" style="margin-top:1rem">${num(s.beats)} beats${s.rate ? `, about ${s.rate} per minute` : ""}. <a href="#/monitor">See them on the monitor</a></p></div>
      <div><h2>How far to trust this</h2><div style="display:grid;gap:.8rem;margin-top:.7rem" data-trust></div></div></section>
    ${labelled.length ? `<section><h2>Checking against the cardiologists</h2><p style="margin-top:.6rem">This sample comes with labels written by cardiologists. The model gave the same answer for <strong>${num(same)} of ${num(labelled.length)}</strong> beats. ${same / labelled.length < .8 ? "That gap is a good reminder not to lean on it." : "It won't always do this well."}</p></section>` : ""}
    <section><h2>The five groups</h2><p class="soft" style="margin:.5rem 0 1.2rem">The line beside each one is the typical shape in the training data.</p>${kinds()}</section>
    <div class="row"><button class="btn" data-csv>Download beats as CSV</button><a class="btn" href="#/analyse">Analyse another ECG</a></div></div>`;
  const show = () => {
    const b = r.beats[state.beat], c = test?.per_class[b.cls];
    $("[data-inspect]").innerHTML = `<div class="beatplot">${plot(b)}</div><div><h3>Beat ${num(b.i + 1)} of ${num(s.beats)}</h3><p style="font-size:1.35rem;font-weight:650;line-height:1.25;margin:.15rem 0 .5rem">${KIND[b.cls].name}</p>${tag(b)}<p style="margin-top:.8rem">${KIND[b.cls].result} The model's confidence is ${pct(best(b))}.${b.unsure ? " That is low, so treat this as a guess." : ""}</p>${expert(b)}<div style="margin-top:1rem">${probabilities(b)}</div></div>`;
    why(b);
    $("[data-trust]").innerHTML = `<p><strong>Confidence is not certainty.</strong> A figure like ${pct(best(b))} says how closely a beat matches what the model has learned. It isn't the chance that something is wrong with a heart.</p>` + (c ? (c.support && c.precision ? `<p>On ${num(test.beats)} beats from people it had never seen, when the model answered “${KIND[b.cls].name.toLowerCase()}” it was right <strong>${pct(c.precision)}</strong> of the time. It found <strong>${pct(c.recall)}</strong> of the beats that really belonged there.</p>` : `<p>In testing on new people, the model was never right when it gave this answer. Please don't rely on it.</p>`) : "") + `<p><a href="#/about">How it was tested</a></p>`;
  };
  const seen = new Map();
  const why = async b => {
    const box = $("[data-why]"), mine = b.i; box.innerHTML = `<h3>Why this answer?</h3><p class="soft small" style="margin-top:.4rem">Working it out…</p>`;
    try {
      const e = seen.get(b.i) ?? await api(`/api/explain?source=${encodeURIComponent(r.source)}&i=${b.i}`); seen.set(b.i, e);
      if (state.beat !== mine || !$("[data-why]")) return;
      const name = KIND[b.cls].name.toLowerCase(), gap = e.p_on_time == null ? 0 : e.p - e.p_on_time;
      const timing = e.p_on_time == null ? "These beats came without timing information, so only the shape counted."
        : gap > .15 ? `<strong>Timing mattered.</strong> Had this beat arrived exactly on time, the model's confidence in “${name}” would drop from ${pct(e.p)} to ${pct(e.p_on_time)}.`
        : gap < -.15 ? `Timing made the model less sure: on time, its confidence in “${name}” would rise from ${pct(e.p)} to ${pct(e.p_on_time)}.`
        : `Timing made little difference here (${pct(e.p)} against ${pct(e.p_on_time)} if on time), so the shape decided it.`;
      box.innerHTML = `<h3>Why this answer?</h3><p style="margin:.4rem 0 1rem">${timing} The shading shows which parts of the beat pushed the model towards its answer.</p>${whyPlot(e, COLOURS[b.cls])}<p class="soft small" style="margin-top:.6rem">Shading from Grad-CAM. It shows where the model looked, not proof of why a heart behaves this way.</p>`;
    } catch (err) { if ($("[data-why]")) $("[data-why]").innerHTML = ""; }
  };
  $$("[data-go]").forEach(b => b.onclick = () => { state.beat = (state.beat + +b.dataset.go + r.beats.length) % r.beats.length; show(); });
  $("[data-csv]").onclick = download; show();
}
const kinds = () => `<div class="kinds">${ORDER.map(c => `<div class="kind">${spark(state.info.typical[c].slice(0, 110), 130, 64, COLOURS[c])}<div><h3>${KIND[c].name} <span class="soft" style="font-weight:400">(${c})</span></h3><p>${KIND[c].what}</p></div></div>`).join("")}</div>`;

/* ---------- Heart MRI ---------- */
async function mri() {
  main.innerHTML = `<div class="wrap page"><header><h1>Look inside a heart</h1><p class="lead">This model outlines the left atrium, the chamber that collects blood returning from the lungs, and measures its volume. An enlarged left atrium often goes together with atrial fibrillation, a common irregular heartbeat, which is why doctors measure it.</p></header><div data-body>${busy("Finding the scans…")}</div></div>`;
  const body = $("[data-body]"), m = await api("/api/mri/scans");
  if (!m.available || !m.scans.length) { body.innerHTML = `<div class="msg"><h3>This part isn't set up yet</h3><p>${esc(m.reason ?? "No scans were found.")}</p></div>`; return; }
  body.style.cssText = "display:grid;gap:1.75rem;grid-template-columns:minmax(0,1fr)";
  body.innerHTML = `<div class="row" role="group" aria-label="Choose a scan">${m.scans.map(s => `<button class="btn" data-scan="${s.id}">${esc(s.title)}</button>`).join("")}<label class="btn" data-up>Upload your own scan<input type="file" accept=".nii,.gz,application/gzip" hidden></label><span class="soft small">Samples are anonymous scans from a public research dataset</span></div>
    <div data-upmsg aria-live="polite"></div>
    <details class="small"><summary>Which scans can I upload?</summary><p>A single 3D heart MRI saved as <strong>.nii</strong> or <strong>.nii.gz</strong>, up to ${m.max_mb} MB. The model learned from one kind of heart MRI, so it works best on similar scans; other scans may give poor outlines without any warning. A DICOM series can be converted with the free tool dcm2niix. Your file stays on this computer and is deleted when HeartSense closes.</p></details>
    <section class="viewer"><div class="panes"><figure class="pane"><figcaption>Original scan</figcaption><div class="stack"><img data-l="image" alt=""></div></figure><figure class="pane"><figcaption data-cap>With the model's drawing</figcaption><div class="stack"><img data-l="image" alt=""><img data-l="mask" alt="" hidden><img data-l="truth" alt="" hidden></div></figure></div>
    <div class="ctl"><label class="slice">Slice <input type="range" data-k aria-label="Slice"><output class="num" data-kout style="min-width:5.5rem"></output></label><label>Strength <input type="range" data-a min="10" max="100" value="75" aria-label="Overlay strength"></label><label data-tl><input type="checkbox" data-t> Expert outline</label><span class="row small" style="gap:.5rem">less sure <i class="ramp"></i> more sure</span></div></section>
    <div data-run></div><section data-facts></section>
    <section class="twocol"><div><h2>What you're looking at</h2><p style="margin-top:.6rem">An MRI scan is a stack of thin pictures. These show the chest from the side, with the head end at the top and the front of the chest on the left. Move the slice slider to travel from one side of the body to the other. Red to yellow marks where the model thinks the left atrium is, and yellow is where it's most sure.</p></div><div><h2>How good is it?</h2><div data-how style="margin-top:.6rem"></div></div></section>`;
  const t = state.info.mri, cv = state.info.mri_cv;
  $("[data-how]").innerHTML = cv ? `<p>Each of the 20 expert-outlined scans was tested by a model that never saw it in training. On average, its outlines overlapped the experts' with a Dice score of <strong>${cv.dice_mean.toFixed(2)}</strong>, where 1 is a perfect match and 0 is none, and its volumes were within ${Math.round(cv.volume_error_mean * 100)}% of theirs.</p>`
    : t ? `<p>On ${t.cases.length} scans kept aside from training, its outlines overlapped the experts' with an average Dice score of <strong>${t.mean.dice.toFixed(2)}</strong>, where 1 is a perfect match and 0 is none.</p>` : `<p>No test results are saved yet.</p>`;
  let scan, k, token = 0;
  const url = layer => `/api/mri/slice?scan=${scan.id}&k=${k}&layer=${layer}`, has = () => scan.done;
  const draw = () => {
    $$("[data-l=image]").forEach((i, n) => { i.src = url("image"); i.alt = n ? "The same slice with the segmentation on top" : `MRI slice ${k + 1}`; });
    const mask = $("[data-l=mask]"), truth = $("[data-l=truth]"); mask.hidden = !has(); if (has()) mask.src = url("mask"); mask.style.opacity = $("[data-a]").value / 100;
    $("[data-tl]").style.display = scan.expert ? "" : "none"; truth.hidden = !scan.expert || !$("[data-t]").checked; if (!truth.hidden) truth.src = url("truth"); $("[data-kout]").textContent = `${k + 1} of ${scan.slices}`;
    $("[data-cap]").textContent = has() ? "With the model's drawing" : "The model hasn't drawn on this yet";
  };
  const facts = f => !f.found ? `<div class="msg bad"><p>The model didn't find a left atrium in this scan. It may not be a heart MRI of the kind the model learned from.</p></div>`
    : (f.unsure ? `<div class="msg bad" style="margin-bottom:1rem"><p><strong>The model was unsure about this scan.</strong> Its outline is patchy or an unusual size, which happens when a scan differs from the ones it learned from. Treat this outline and volume with extra caution.</p></div>` : "") + (f.dice == null ? `<div class="facts"><div><b class="num">${f.volume_ml.toFixed(0)} ml</b>left atrium volume the model measured</div><div><b class="num">${scan.slices}</b>slices checked, in under a minute</div></div><p class="soft small" style="margin-top:.8rem">There's no expert outline for an uploaded scan, so its accuracy can't be scored. Please don't read this volume as a medical result.</p>`
    : `<div class="facts"><div><b class="num">${f.dice.toFixed(2)}</b>Dice score: how much the model's area and the expert's overlap</div><div><b class="num">${f.volume_ml.toFixed(0)} ml</b>volume the model measured. The expert's drawing gives ${f.truth_ml.toFixed(0)} ml</div><div><b class="num">${f.hd95_mm == null ? "n/a" : f.hd95_mm.toFixed(0) + " mm"}</b>edge error: 95% of the outline lies within this distance of the expert's</div></div>`);
  const choose = id => {
    scan = m.scans.find(s => s.id === id); k = scan.middle; token++;
    $$("[data-scan]").forEach(b => { const on = b.dataset.scan === id; b.classList.toggle("main", on); b.setAttribute("aria-pressed", on); });
    const s = $("[data-k]"); s.min = 0; s.max = scan.slices - 1; s.value = k; draw(); panel();
  };
  const panel = () => {
    const run = $("[data-run]"), box = $("[data-facts]"); box.innerHTML = scan.done ? facts(scan.metrics) : ""; run.innerHTML = scan.done ? "" : `<button class="btn main big">Find the left atrium</button>`;
    if (!scan.done) $("button", run).onclick = async () => {
      const mine = token, target = scan; run.innerHTML = busy("The model is working through the scan. This can take up to a minute on a laptop…");
      try { target.metrics = await api(`/api/mri/segment?scan=${target.id}`, { method: "POST" }); target.done = true; if (mine === token) { if (!target.expert && target.metrics.found) { k = target.metrics.best_slice; $("[data-k]").value = k; } draw(); panel(); } } catch (e) { if (mine === token) run.innerHTML = problem(e.message); }
    };
  };
  const wire = () => $$("[data-scan]").forEach(b => b.onclick = () => choose(b.dataset.scan));
  const up = $("[data-up] input");
  up.onchange = async () => {
    const file = up.files[0]; up.value = ""; if (!file) return;
    const msg = $("[data-upmsg]"); msg.innerHTML = busy("Reading your scan…");
    const form = new FormData(); form.append("file", file);
    try {
      const s = await api("/api/mri/upload", { method: "POST", body: form });
      m.scans = m.scans.filter(x => !x.id.startsWith("upload_")); m.scans.push(s);
      $("[data-scan^=upload_]")?.remove();
      $("[data-up]").insertAdjacentHTML("beforebegin", `<button class="btn" data-scan="${s.id}">${esc(s.title)}</button>`);
      msg.innerHTML = ""; wire(); choose(s.id);
    } catch (e) { msg.innerHTML = problem(e.message); }
  };
  wire();
  $("[data-k]").oninput = e => { k = +e.target.value; draw(); }; $("[data-a]").oninput = draw; $("[data-t]").onchange = draw;
  choose(m.scans[0].id);
}

/* ---------- How it works ---------- */
function about() {
  const R = state.info.results, A = R.wide, T = A?.tests, B = R.beatwise;
  const cols = A ? [["MIT-BIH test patients", T.mitbih], ["INCART: another country, other equipment", T.incart], ["For contrast: same people in training and test", B]].filter(c => c[1]) : [];
  const fig = (f, t) => state.info.figures.includes(f) ? `<figure><img loading="lazy" src="/figures/${f}" alt="${t}"><figcaption>${t}</figcaption></figure>` : "";
  main.innerHTML = `<div class="wrap page">
    <header><h1>How HeartSense works</h1><p class="lead">What happens between your ECG and the answer, and how often that answer is right.</p></header>
    <section><h2>From a line to an answer</h2><ol class="steps" style="margin-top:1.2rem">
      <li><div><h3>Find the beats</h3><p>The tall spike in each beat comes just before the lower chambers squeeze. HeartSense finds every spike.</p></div></li>
      <li><div><h3>Cut them out</h3><p>Each beat is trimmed, scaled to the same height and lined up, so only its shape matters. The gaps to its neighbours are noted too.</p></div></li>
      <li><div><h3>Look for patterns</h3><p>A small neural network looks at each beat next to that person\u2019s own usual beat, because healthy hearts differ. It learned what to look for from nearly 194,000 labelled beats.</p></div></li>
      <li><div><h3>Lean towards a group</h3><p>The network spreads 100% across five groups. The largest share becomes the answer. When it is under 60%, HeartSense tells you the model is unsure.</p></div></li></ol></section>
    ${A ? `<section><h2>How often it finds each kind of beat</h2><p style="margin:.6rem 0 1.2rem">The first two columns are the fair tests: people the model has never met. The last one comes from a simpler model tested on the same people it learned from, which is how many published scores for this dataset are made.</p><div class="scroll"><table><caption>Share of beats found (recall) on test data</caption><thead><tr><th>Beat group</th>${cols.map(c => `<th>${c[0]}</th>`).join("")}</tr></thead><tbody>${ORDER.map(c => `<tr><td>${dot(c)}${KIND[c].name}</td>${cols.map(x => `<td>${x[1].per_class[c].support < 20 ? "too few" : pct(x[1].per_class[c].recall)}</td>`).join("")}</tr>`).join("")}<tr><td>All beats, right answer</td>${cols.map(x => `<td>${pct(x[1].accuracy)}</td>`).join("")}</tr></tbody></table></div></section>
    <section class="twocol"><div><h2>When it misses a beat</h2><p style="margin-top:.6rem">A <strong>false negative</strong> is an unusual beat called normal. In the two fair tests this happened to ${num(A.flagging.false_negative)} of ${num(A.flagging.false_negative + A.flagging.true_positive)} unusual beats. These matter most, because nobody is prompted to look again.</p></div><div><h2>When it raises a false alarm</h2><p style="margin-top:.6rem">A <strong>false positive</strong> is a normal beat marked as unusual. This happened to ${num(A.flagging.false_positive)} of ${num(A.flagging.false_positive + A.flagging.true_negative)} normal beats. It can cause needless worry, which is why a mark here never means something is wrong.</p></div></section>
    <section><h2>Where it still struggles</h2><ul class="plain"><li><strong>Blended beats.</strong> It almost never recognises them. They are very rare, so there was little to learn from.</li><li><strong>People whose beats are mostly early.</strong> It compares you with your own usual beat. In one test patient, 78% of beats were early ones, so early looked usual and most were missed.</li><li><strong>Early beats in general.</strong> About two out of three marks for this group are false alarms.</li></ul></section>` : ""}
    <section><h2>Where the answers went</h2><div class="figs" style="margin-top:1.2rem">${fig("confusion_wide_mitbih.png", "MIT-BIH test patients. Each row adds up to about 100%.")}${fig("confusion_wide_incart.png", "INCART recordings. It has only six beats of type Q, so ignore that row.")}<div style="grid-column:1/-1">${fig("five_runs.png", "Average of five training runs. The thin lines show the range between the best and worst run.")}</div></div></section>
    <section><h2>The data in pictures</h2><div class="figs" style="margin-top:1.2rem"><div style="grid-column:1/-1">${fig("class_comparison.png", "The typical beat in each group, starting at its tallest point.")}</div>${fig("twenty_N_beats.png", "Twenty beats from the normal group, each from a different recording.")}${fig("twenty_V_beats.png", "Twenty extra beats from the lower heart. The first spike usually takes longer to fall.")}${fig("class_distribution.png", "How many beats of each kind are in the data.")}${fig("waveform_characteristics.png", "Two simple measurements of each beat. Boxes cover the middle half.")}</div></section>
    <section class="twocol"><div><h2>The heart MRI model</h2><p style="margin-top:.6rem">A 3D U-Net reads the whole stack of MRI slices at once and marks every voxel that belongs to the left atrium. Adding those voxels up gives the chamber's volume, a measurement that otherwise means tracing the outline by hand on around a hundred slices.</p></div><div><h2>Why both?</h2><p style="margin-top:.6rem">The ECG model looks at single heartbeats, not long rhythms, so it doesn't detect atrial fibrillation itself. Together, the two models show two kinds of evidence doctors weigh side by side: how the heart beats, and how it is built.</p></div></section>
    <section><h2>Limits worth knowing</h2><ul class="plain"><li>It learned from just over 80 recordings and was tested on 98 others. Other people, devices and sensor positions may give different results.</li><li>The model sees one beat and its nearest neighbours. It can't recognise longer rhythm problems such as atrial fibrillation, or a heart attack.</li><li>Noise, movement or a loose sensor can make a healthy beat look strange.</li></ul></section>
    <section><h2>Where the data comes from</h2><p style="margin-top:.6rem">ECGs: MIT-BIH Arrhythmia Database, Moody and Mark (2001), via <a href="https://physionet.org/content/mitdb/1.0.0/">PhysioNet</a>, and two more PhysioNet collections, the <a href="https://physionet.org/content/svdb/1.0.0/">Supraventricular Arrhythmia Database</a> and <a href="https://physionet.org/content/incartdb/1.0.0/">INCART</a>. All use the Open Data Commons Attribution License. Beat format: <a href="https://arxiv.org/abs/1805.00794">Kachuee et al. (2018)</a>. MRI scans: Medical Segmentation Decathlon, <a href="https://arxiv.org/abs/1902.09063">Simpson et al. (2019)</a>, CC BY-SA 4.0.</p></section></div>`;
}

/* ---------- Routing ---------- */
const pages = { home: [home, "HeartSense"], analyse: [analysePage, "ECG analysis"], monitor: [monitor, "Monitor"], results: [results, "Results"], mri: [mri, "Heart MRI"], about: [about, "How it works"] };
async function route() {
  const key = location.hash.replace("#/", "") || "home", [page, title] = pages[key] ?? pages.home;
  live.forEach(x => x.destroy?.()); live = []; state.first = true;
  nav.classList.remove("open"); menu.setAttribute("aria-expanded", false);
  nav.querySelectorAll("a").forEach(a => a.getAttribute("href") === `#/${key}` ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"));
  document.title = title === "HeartSense" ? title : `${title} | HeartSense`; window.scrollTo(0, 0);
  try { state.info ??= await api("/api/info"); await page(); }
  catch (e) { console.error(e); main.innerHTML = `<div class="wrap page">${problem(e.message)}<p><button class="btn">Try again</button></p></div>`; $("button").onclick = route; }
}
menu.onclick = () => menu.setAttribute("aria-expanded", nav.classList.toggle("open"));
addEventListener("hashchange", () => { route(); main.focus({ preventScroll: true }); });
route();
