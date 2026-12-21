// ECG drawing: one canvas component used for previews, the analysis strip and the monitor.

export const COLOURS = { N: "#2A8C89", S: "#D98A00", V: "#D4574C", F: "#7A5BC7", Q: "#3F7FC4" };

const THEMES = {
  paper: { bg: "#FFFFFF", fine: "#F0F3F1", bold: "#DCE5E2", trace: "#1F3350", flag: "#C44B41", text: "#55647A", band: "rgba(196,75,65,.10)", pick: "rgba(35,121,122,.16)", width: 1.7 },
  screen: { bg: "#16283F", fine: "#1B3049", bold: "#24405A", trace: "#93DACF", flag: "#FF8A7A", text: "#9FB5C4", band: "rgba(255,138,122,.13)", pick: "rgba(255,255,255,.13)", width: 2 },
};

export function fit(canvas) {
  const r = Math.min(window.devicePixelRatio || 1, 2), w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * r) || canvas.height !== Math.round(h * r)) {
    canvas.width = Math.round(w * r); canvas.height = Math.round(h * r);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(r, 0, 0, r, 0, 0);
  return [ctx, w, h];
}

export function range(signal) {
  const s = Float32Array.from(signal).sort(), q = p => s[Math.floor(p * (s.length - 1))];
  let lo = q(0.002), hi = q(0.998);
  if (hi - lo < 1e-6) hi = lo + 1;
  const pad = (hi - lo) * 0.14;
  return [lo - pad, hi + pad];
}

export class Strip {
  constructor(canvas, { signal, fs = 125, beats = [], theme = "paper", seconds = 8, onPick = null, onView = null }) {
    Object.assign(this, { canvas, signal, fs, beats, onPick, onView, seconds });
    this.t = THEMES[theme]; this.dark = theme === "screen";
    this.duration = signal.length / fs; this.start = 0; this.picked = null;
    this.playing = false; this.clock = 0; this.speed = 1;
    this.seconds = Math.min(seconds, this.duration);
    [this.lo, this.hi] = range(signal);
    this.observer = new ResizeObserver(() => this.draw()); this.observer.observe(canvas);
    this.#listen(); this.draw();
  }
  destroy() { this.playing = false; this.observer.disconnect(); }

  x(sec, w) { return (sec - this.start) / this.seconds * w; }
  y(v, h) { const top = this.dark ? 40 : 26; return top + (1 - (v - this.lo) / (this.hi - this.lo)) * (h - top - 26); }

  moveTo(start) {
    this.start = Math.max(0, Math.min(this.duration - this.seconds, start));
    this.draw(); this.onView?.(this);
  }
  zoom(seconds, centre = this.start + this.seconds / 2) {
    const f = (centre - this.start) / this.seconds;
    this.seconds = Math.max(1, Math.min(Math.min(30, this.duration), seconds));
    this.moveTo(centre - f * this.seconds);
  }
  pick(i, centre = false) {
    this.picked = i;
    if (centre && i != null) {
      const t = this.beats[i].r / this.fs;
      if (t < this.start + 0.3 || t > this.start + this.seconds - 0.5) this.start = Math.max(0, Math.min(this.duration - this.seconds, t - this.seconds / 2));
    }
    this.draw(); this.onView?.(this); this.onPick?.(i);
  }

  play() {
    if (this.playing) return;
    if (this.clock >= this.duration - 0.05 || Math.abs(this.clock - this.start - this.seconds) > this.seconds) this.clock = this.start;
    if (this.start + this.seconds >= this.duration - 0.01) this.clock = 0;
    this.playing = true; this.origin = this.clock; let last = performance.now();
    const step = now => {
      if (!this.playing) return;
      this.clock += Math.min(0.1, (now - last) / 1000) * this.speed; last = now;
      if (this.clock >= this.duration) { this.pause(); this.onEnd?.(); return; }
      this.draw(); this.onView?.(this);
      requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }
  pause() { this.playing = false; this.moveTo(this.clock - this.seconds); }

  #grid(ctx, w, h) {
    const t = this.t, px = w / this.seconds, small = px * 0.2 > 9 ? 0.2 : null;
    ctx.fillStyle = t.bg; ctx.fillRect(0, 0, w, h); ctx.lineWidth = 1;
    const base = this.playing ? 0 : this.start;
    const lines = (stepS, colour) => {
      ctx.strokeStyle = colour; ctx.beginPath();
      for (let s = Math.ceil(base / stepS) * stepS; s <= base + this.seconds; s += stepS) { const x = Math.round((s - base) * px) + .5; ctx.moveTo(x, 0); ctx.lineTo(x, h); }
      for (let y = h - .5; y > 0; y -= stepS * px) { ctx.moveTo(0, y); ctx.lineTo(w, y); }
      ctx.stroke();
    };
    if (small) lines(small, t.fine);
    lines(px > 40 ? 1 : 5, t.bold);
  }
  #trace(ctx, w, h, from, to, offset) { // seconds in the recording, drawn at (sec - offset)
    const px = w / this.seconds, a = Math.max(0, Math.floor(from * this.fs)), b = Math.min(this.signal.length - 1, Math.ceil(to * this.fs));
    if (b <= a) return;
    ctx.beginPath();
    const dense = (b - a) / w > 2, bin = dense ? (b - a) / w / 1.5 : 1;
    for (let i = a; i <= b; i += Math.max(1, Math.floor(bin))) {
      let v = this.signal[i];
      if (dense) for (let j = i; j < i + bin && j <= b; j++) if (Math.abs(this.signal[j] - this.lo) > Math.abs(v - this.lo)) v = this.signal[j];
      const x = (i / this.fs - offset) * px, y = this.y(v, h);
      i === a ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    }
    ctx.stroke();
  }
  #marks(ctx, w, h, from, to, offset) {
    const px = w / this.seconds;
    for (const b of this.beats) {
      const s = b.r / this.fs; if (s < from - .4 || s > to + .1) continue;
      const x = (s - offset) * px, half = Math.max(5, Math.min(.28 * px, 40));
      if (b.i === this.picked) { ctx.fillStyle = this.t.pick; ctx.fillRect(x - half, 0, half * 2, h); }
      if (!b.flagged) continue;
      ctx.fillStyle = this.t.band; ctx.fillRect(x - half, 0, half * 2, h);
      ctx.fillStyle = this.t.flag;
      const r = b.i === this.picked ? 7 : 5;
      ctx.beginPath(); ctx.arc(x, 14, r, 0, 7); ctx.fill();
      if (px > 55) { ctx.font = "600 13px 'Atkinson Next', sans-serif"; ctx.textAlign = "left"; ctx.fillText(b.cls, x + r + 4, 18.5); }
    }
  }
  draw() {
    const [ctx, w, h] = fit(this.canvas); if (!w) return;
    const t = this.t; this.#grid(ctx, w, h);
    ctx.lineJoin = "round"; ctx.lineWidth = t.width; ctx.strokeStyle = t.trace;
    if (this.playing) { // monitor sweep: the pen moves right, erasing the previous screen
      const N = this.seconds, run = this.clock - this.origin, page = Math.floor(run / N), from = this.origin + page * N, pen = run - page * N;
      this.#marks(ctx, w, h, from, this.clock, from); ctx.strokeStyle = t.trace; ctx.lineWidth = t.width;
      this.#trace(ctx, w, h, from, this.clock, from);
      if (page > 0) {
        const gap = N * .05, x0 = (pen + gap) / N * w;
        ctx.save(); ctx.beginPath(); ctx.rect(x0, 0, w, h); ctx.clip(); ctx.globalAlpha = .45;
        this.#marks(ctx, w, h, from - N + pen, from, from - N); ctx.strokeStyle = t.trace; ctx.lineWidth = t.width;
        this.#trace(ctx, w, h, from - N + pen + gap, from, from - N); ctx.restore();
      }
      const v = this.signal[Math.min(this.signal.length - 1, Math.floor(this.clock * this.fs))];
      ctx.fillStyle = "#fff"; ctx.beginPath(); ctx.arc(pen / N * w, this.y(v, h), 3.5, 0, 7); ctx.fill();
      return;
    }
    this.#marks(ctx, w, h, this.start, this.start + this.seconds, this.start);
    ctx.strokeStyle = t.trace; ctx.lineWidth = t.width;
    this.#trace(ctx, w, h, this.start, this.start + this.seconds, this.start);
    ctx.fillStyle = t.text; ctx.font = "12px 'Atkinson Next', sans-serif"; ctx.textAlign = "left";
    const every = this.seconds > 15 ? 5 : this.seconds > 3 ? 1 : .5;
    for (let s = Math.ceil(this.start / every) * every; s < this.start + this.seconds - .2; s += every) ctx.fillText(`${+s.toFixed(1)} s`, this.x(s, w) + 4, h - 7);
  }

  #near(e) {
    const box = this.canvas.getBoundingClientRect(), s = this.start + (e.clientX - box.left) / box.width * this.seconds;
    let best = null, d = Math.max(.35, this.seconds / box.width * 22);
    for (const b of this.beats) { const k = Math.abs(b.r / this.fs - s); if (k < d) { d = k; best = b; } }
    return best;
  }
  #listen() {
    const c = this.canvas; let down = null; const fingers = new Map(); let pinch = null;
    c.addEventListener("pointerdown", e => {
      if (this.playing) { this.pause(); this.onEnd?.(); }
      fingers.set(e.pointerId, e.clientX);
      if (fingers.size === 2) { const [a, b] = [...fingers.values()]; pinch = { gap: Math.abs(a - b) || 1, seconds: this.seconds }; down = null; return; }
      down = { x: e.clientX, start: this.start, moved: false }; c.setPointerCapture(e.pointerId);
    });
    c.addEventListener("pointermove", e => {
      if (fingers.has(e.pointerId)) fingers.set(e.pointerId, e.clientX);
      if (pinch && fingers.size === 2) { const [a, b] = [...fingers.values()]; this.zoom(pinch.seconds * pinch.gap / (Math.abs(a - b) || 1)); return; }
      if (!down) return;
      const dx = e.clientX - down.x; if (Math.abs(dx) > 4) down.moved = true;
      if (down.moved) this.moveTo(down.start - dx / c.clientWidth * this.seconds);
    });
    const up = e => {
      fingers.delete(e.pointerId); pinch = null;
      if (down && !down.moved && e.type === "pointerup" && this.onPick) { const b = this.#near(e); if (b) this.pick(b.i); }
      down = null;
    };
    c.addEventListener("pointerup", up); c.addEventListener("pointercancel", up);
    c.addEventListener("wheel", e => {
      const box = c.getBoundingClientRect();
      if (e.ctrlKey || e.metaKey) { e.preventDefault(); this.zoom(this.seconds * Math.exp(e.deltaY * .002), this.start + (e.clientX - box.left) / box.width * this.seconds); }
      else if (Math.abs(e.deltaX) > Math.abs(e.deltaY)) { e.preventDefault(); this.moveTo(this.start + e.deltaX / box.width * this.seconds); }
    }, { passive: false });
  }
}

// Whole recording in one thin band with a window showing what the big strip displays.
export function overview(canvas, strip) {
  const draw = () => {
    const [ctx, w, h] = fit(canvas); if (!w) return;
    const { signal, fs, duration } = strip, n = signal.length;
    ctx.fillStyle = "#122135"; ctx.fillRect(0, 0, w, h);
    const a = strip.playing ? Math.max(0, strip.clock - strip.seconds) : strip.start;
    ctx.fillStyle = "#27435F"; ctx.fillRect(a / duration * w, 0, Math.max(6, strip.seconds / duration * w), h);
    ctx.strokeStyle = "#6FA9A8"; ctx.lineWidth = 1; ctx.beginPath();
    for (let x = 0; x < w; x++) {
      let lo = Infinity, hi = -Infinity;
      for (let i = Math.floor(x / w * n), e = Math.max(i + 1, Math.floor((x + 1) / w * n)); i < e; i++) { lo = Math.min(lo, signal[i]); hi = Math.max(hi, signal[i]); }
      const y = v => 18 + (1 - Math.max(0, Math.min(1, (v - strip.lo) / (strip.hi - strip.lo)))) * (h - 22);
      ctx.moveTo(x + .5, y(hi)); ctx.lineTo(x + .5, y(lo) + 1);
    }
    ctx.stroke(); ctx.fillStyle = "#FF8A7A";
    for (const b of strip.beats) if (b.flagged) ctx.fillRect(b.r / fs / duration * w - 1, 5, 2, 8);
  };
  const go = e => { const b = canvas.getBoundingClientRect(); if (strip.playing) { strip.pause(); strip.onEnd?.(); } strip.moveTo((e.clientX - b.left) / b.width * strip.duration - strip.seconds / 2); };
  let held = false;
  canvas.addEventListener("pointerdown", e => { held = true; canvas.setPointerCapture(e.pointerId); go(e); });
  canvas.addEventListener("pointermove", e => held && go(e));
  canvas.addEventListener("pointerup", () => held = false); canvas.addEventListener("pointercancel", () => held = false);
  new ResizeObserver(draw).observe(canvas); draw();
  return draw;
}

// The home page strip: a real recording, drawn once from left to right.
export function heroStrip(canvas, signal, fs, { animate = true, theme = "hero" } = {}) {
  const [lo, hi] = range(signal), seconds = signal.length / fs; let done = 0;
  const draw = () => {
    const [ctx, w, h] = fit(canvas); if (!w) return;
    ctx.clearRect(0, 0, w, h); const view = Math.min(seconds, Math.max(3, w / 170)), px = w / view;
    for (const [step, colour] of [[.2 * px / 1, "#EEF0EB"], [px, "#DFE5E0"]]) {
      ctx.strokeStyle = colour; ctx.lineWidth = 1; ctx.beginPath();
      for (let x = .5; x < w; x += step) { ctx.moveTo(x, 0); ctx.lineTo(x, h); }
      for (let y = h - .5; y > 0; y -= step) { ctx.moveTo(0, y); ctx.lineTo(w, y); }
      ctx.stroke();
    }
    ctx.strokeStyle = "#23797A"; ctx.lineWidth = 2.6; ctx.lineJoin = "round"; ctx.beginPath();
    const n = Math.floor(view * fs * done); let x = 0, y = 0;
    for (let i = 0; i < n; i++) { x = i / fs * px; y = 12 + (1 - (signal[i] - lo) / (hi - lo)) * (h - 24); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
    ctx.stroke();
    if (n && done < 1) { ctx.fillStyle = "#23797A"; ctx.beginPath(); ctx.arc(x, y, 5, 0, 7); ctx.fill(); }
  };
  new ResizeObserver(draw).observe(canvas);
  if (!animate || matchMedia("(prefers-reduced-motion: reduce)").matches) { done = 1; draw(); return; }
  const t0 = performance.now(), step = t => { done = Math.min(1, (t - t0) / 3200); draw(); if (done < 1 && canvas.isConnected) requestAnimationFrame(step); };
  requestAnimationFrame(step);
}

export function spark(values, w, h, colour = null) {
  const lo = Math.min(...values), hi = Math.max(...values), k = (hi - lo) || 1;
  const d = values.map((v, i) => `${i ? "L" : "M"}${(i / (values.length - 1) * w).toFixed(1)} ${(3 + (1 - (v - lo) / k) * (h - 6)).toFixed(1)}`).join("");
  return `<svg viewBox="0 0 ${w} ${h}" aria-hidden="true"${colour ? ` style="stroke:${colour}"` : ""}><path d="${d}"/></svg>`;
}

// One beat against the typical beat of its class (or the typical normal beat).
export function beatPlot(wave, reference, colour, refLabel) {
  const W = 460, H = 230, L = 10, B = 30, end = Math.max(60, wave.reduce((m, v, i) => v ? i : m, 0));
  const path = a => a.slice(0, end + 1).map((v, i) => `${i ? "L" : "M"}${(L + i / end * (W - 2 * L)).toFixed(1)} ${(28 + (1 - v) * (H - B - 40)).toFixed(1)}`).join("");
  const ticks = []; for (let ms = 0; ms <= end * 8; ms += 200) ticks.push(`<line x1="${L + ms / 8 / end * (W - 2 * L)}" x2="${L + ms / 8 / end * (W - 2 * L)}" y1="24" y2="${H - B}" stroke="#E8E6DF"/><text x="${L + ms / 8 / end * (W - 2 * L)}" y="${H - 10}" text-anchor="${ms ? "middle" : "start"}">${ms ? ms + " ms" : "peak"}</text>`);
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Shape of the selected beat compared with ${refLabel}">${ticks.join("")}
    <path d="${path(reference)}" fill="none" stroke="#A9B2BC" stroke-width="2" stroke-dasharray="5 5"/>
    <path d="${path(wave)}" fill="none" stroke="${colour}" stroke-width="2.8" stroke-linejoin="round"/>
    <g transform="translate(${W - 196} 12)"><line x2="22" stroke="${colour}" stroke-width="2.8"/><text x="28" y="4">This beat</text><line x1="92" x2="114" stroke="#A9B2BC" stroke-width="2" stroke-dasharray="5 4"/><text x="120" y="4">${refLabel}</text></g></svg>`;
}

// Where the model looked: the beat (and the person's usual beat) over a shaded attention band.
export function whyPlot(e, colour) {
  const W = 920, H = 250, L = 12, T = 34, B = 34, n = e.beat.length, ms = 8;
  const all = e.usual ? e.beat.concat(e.usual) : e.beat, lo = Math.min(...all), hi = Math.max(...all), k = (hi - lo) || 1;
  const X = i => L + i / (n - 1) * (W - 2 * L), Y = v => T + (1 - (v - lo) / k) * (H - T - B);
  const path = a => a.map((v, i) => `${i ? "L" : "M"}${X(i).toFixed(1)} ${Y(v).toFixed(1)}`).join("");
  const stops = e.cam.map((c, i) => `<stop offset="${(i / (n - 1)).toFixed(4)}" stop-color="#F0B13C" stop-opacity="${(Math.max(0, c - .08) * .55).toFixed(3)}"/>`).join("");
  const bands = `<defs><linearGradient id="cam">${stops}</linearGradient></defs><rect x="${L}" y="${T - 6}" width="${W - 2 * L}" height="${H - T - B + 6}" fill="url(#cam)"/>`;
  const ticks = []; for (let t = Math.ceil(e.start_ms / 250) * 250; t <= e.start_ms + (n - 1) * ms; t += 250) { const x = X((t - e.start_ms) / ms); ticks.push(`<line x1="${x}" x2="${x}" y1="${T - 6}" y2="${H - B}" stroke="#ECEAE3"/><text x="${x}" y="${H - 12}" text-anchor="${x < L + 30 ? "start" : "middle"}">${t === 0 ? "peak" : t + " ms"}</text>`); }
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="The beat with the parts the model relied on shaded">${ticks.join("")}${bands}
    ${e.usual ? `<path d="${path(e.usual)}" fill="none" stroke="#A9B2BC" stroke-width="2" stroke-dasharray="5 5"/>` : ""}
    <path d="${path(e.beat)}" fill="none" stroke="${colour}" stroke-width="2.6" stroke-linejoin="round"/>
    <g transform="translate(${L} 14)"><rect width="16" height="10" y="-8" fill="#F0B13C" opacity=".45"/><text x="22">what the model relied on most</text>
    <line x1="250" x2="272" y1="-3" y2="-3" stroke="${colour}" stroke-width="2.6"/><text x="278">this beat</text>
    ${e.usual ? `<line x1="352" x2="374" y1="-3" y2="-3" stroke="#A9B2BC" stroke-width="2" stroke-dasharray="5 4"/><text x="380">this person's usual beat</text>` : ""}</g></svg>`;
}
