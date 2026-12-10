/* ==========================================================================
   Poisson Init — Minimalist Interactive Article Engine
   Exact IEEE float64 Algorithm 1 + Verified 5B Sparse MoE Empirical Data
   ========================================================================== */

(function () {
  "use strict";

  const PLANES_LIST = [4, 8, 16, 24, 32, 64];
  const STEPS_K = [5, 10, 15, 20];

  // Exact 31-block step-20k empirical arrays extracted lossless from fig_main_loss.pdf & fig_attn_heatmap_v2.pdf
  const EMPIRICAL_5B = {
    base: {
      label: "Base",
      fullLabel: "Base (bias-free RoPE)",
      losses5to20: [3.0820, 2.9070, 2.8336, 2.7863],
      attnActive: 14,
      expActive: 28,
      interceptStep: 12.3,
      interceptLoss: 2.7863,
      interceptText: "Poisson matches Base 20k at 12.3k (−39% tokens)",
      attn31: [0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,1,0,1,0,1, 2,1,1,0,2,2,1,2,2,2,2,2],
      overlap: [93.4,90.7,92.2,92.4,83.6,81.5,82.5,83.2,84.0,85.7,86.8,88.1,89.9,91.8,88.6,90.4,89.6,79.1,59.6,30.9,32.3,30.5,35.7,45.8,30.3,33.2,33.1,35.3,41.9,43.2,35.9],
      stalled: [89.2,86.5,85.0,85.8,80.7,76.9,77.3,76.5,77.7,78.6,77.8,77.6,77.9,78.3,65.7,68.0,68.1,49.9,34.9,0.1,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.1],
      norm: [1.23,1.32,1.34,1.29,1.36,1.33,1.30,1.31,1.24,1.22,1.21,1.21,1.13,1.12,1.28,1.22,0.95,1.07,1.27,2.94,2.93,2.97,2.95,2.96,3.02,3.04,3.05,3.07,3.08,3.10,3.10],
      story: "<strong>Base (2.7863 nats):</strong> Deeper layers escape the (0, 0) positional saddle first and monopolize context, leaving 16 of 19 shallow-to-middle attention blocks inactive (14 / 31 active) and 45.6% of routed-expert parameters stalled (89.2% in Block 1)."
    },
    shortconv: {
      label: "ShortConv",
      fullLabel: "ShortConv (B1–19, k=3)",
      losses5to20: [3.0685, 2.8819, 2.8018, 2.7526],
      attnActive: 15,
      expActive: 31,
      interceptStep: 14.7,
      interceptLoss: 2.7526,
      interceptText: "Poisson matches ShortConv 20k at 14.7k (−26% tokens)",
      attn31: [0,0, 0,0,0,0,0,1,0,1, 0,0,0,0,1,0,0,0,1, 2,1,2,0,1,2,1,2,2,2,1,2],
      overlap: [64.0,59.8,66.1,62.5,60.3,61.7,50.9,44.8,40.2,34.8,34.1,33.7,31.0,31.5,31.0,32.5,32.0,32.0,32.0,29.7,34.6,29.3,36.0,44.5,27.4,29.1,33.3,31.2,36.2,39.6,34.5],
      stalled: [30.8,14.9,19.3,13.5,8.1,8.3,2.1,0.7,0.1,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.3],
      norm: [1.88,2.05,1.99,2.08,2.20,2.20,2.45,2.65,2.70,2.85,2.82,2.85,2.86,2.86,2.88,2.89,2.89,2.87,2.83,2.85,2.81,2.90,2.87,2.94,3.02,3.02,3.02,3.06,3.08,3.08,3.08],
      story: "<strong>ShortConv (2.7526 nats, +3.6% step time):</strong> Feeding 3-gram depthwise convolutions to the MoE input activates all 31 expert layers (3.2% stalled), yet bypasses upstream attention—leaving shallow attention nearly dormant (15 / 31 active, 18.7% stalled)."
    },
    llal: {
      label: "LLAL",
      fullLabel: "LLAL (Block-1 aux loss)",
      losses5to20: [3.0422, 2.8644, 2.7844, 2.7342],
      attnActive: 16,
      expActive: 22,
      interceptStep: 16.5,
      interceptLoss: 2.7342,
      interceptText: "Poisson matches LLAL 20k at 16.5k (−18% tokens)",
      attn31: [2,2, 0,0,0,0,0,0,0,0, 0,2,0,0,1,0,0,0,1, 2,1,1,0,2,2,1,1,1,2,1,2],
      overlap: [78.4,26.6,26.4,26.7,26.6,27.4,27.7,27.1,28.5,28.9,30.4,31.0,31.8,34.3,33.3,34.8,37.6,44.8,51.6,28.7,32.0,29.8,31.5,39.1,28.5,29.7,30.6,32.4,34.7,36.7,31.5],
      stalled: [0.4,0.0,0.0,0.0,0.1,0.1,0.0,0.0,0.1,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.1,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0],
      norm: [2.83,2.83,2.84,2.84,2.84,2.84,2.84,2.84,2.83,2.82,2.80,2.89,2.89,2.89,2.91,2.91,2.90,2.90,2.85,2.94,2.94,2.95,2.92,2.98,3.02,3.03,3.04,3.05,3.06,3.05,3.06],
      story: "<strong>LLAL (2.7342 nats, +4.8% aux-phase overhead):</strong> Supervising Block 1 clears global stalling (0.1%) and heavily concentrates attention onto Blocks 1–2, yet leaves all eight blocks B3–10 attention-inactive (16 / 31) and collapses B2–10 expert contribution (dropping active expert layers from 28 to 22)."
    },
    poschannel: {
      label: "PosChannel",
      fullLabel: "PosChannel (B0–19)",
      losses5to20: [3.0293, 2.8531, 2.7747, 2.7250],
      attnActive: 18,
      expActive: 31,
      interceptStep: 17.4,
      interceptLoss: 2.7250,
      interceptText: "Poisson matches PosChannel 20k at 17.4k (−13% tokens)",
      attn31: [0,0, 1,1,1,1,0,0,1,2, 1,2,2,1,2,0,1,2,2, 0,0,0,0,0,1,0,0,0,1,1,1],
      overlap: [94.0,76.6,64.9,65.0,60.8,41.3,50.7,63.9,71.8,30.6,38.8,29.6,35.9,42.1,30.6,31.7,39.5,34.7,29.8,32.4,33.9,34.5,32.4,32.7,31.6,29.7,29.3,29.1,29.8,29.8,33.8],
      stalled: [68.8,30.0,8.6,9.3,5.6,0.4,0.5,1.2,2.3,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.2,4.8],
      norm: [1.55,1.91,2.29,2.23,2.30,2.68,2.64,2.58,2.45,2.95,2.93,2.94,2.97,2.97,2.98,2.98,2.99,2.97,2.99,3.00,3.00,3.01,3.01,3.00,3.01,3.01,3.00,3.01,3.00,2.98,2.79],
      story: "<strong>PosChannel (2.7250 nats):</strong> Adding unstructured shared offsets only in Blocks 0–19 wakes middle Blocks 3–19 at the expense of both ends—leaving Blocks 1–2 below threshold (68.8% Block-1 stalling) and starving uninitialized deep Blocks 20–31 (only 4 / 12 active)."
    },
    poisson: {
      label: "Poisson Init",
      fullLabel: "Poisson Init (ours)",
      losses5to20: [3.0000, 2.8278, 2.7491, 2.7001],
      attnActive: 31,
      expActive: 31,
      interceptStep: 12.3,
      interceptLoss: 2.7863,
      interceptText: "Reaches Base 20k loss at step 12.3k (−39% tokens)",
      attn31: [1,1, 1,1,1,1,1,1,1,1, 1,1,1,1,1,2,1,1,1, 2,1,1,1,1,1,1,1,1,1,1,1],
      overlap: [76.2,68.0,62.6,62.3,37.4,34.5,37.4,40.8,37.7,33.9,37.2,34.2,32.5,29.2,27.0,33.5,31.2,34.9,32.0,33.8,35.8,35.1,34.6,30.4,30.9,32.0,28.7,32.7,28.5,28.7,31.5],
      stalled: [22.4,4.0,0.9,0.6,0.1,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.1,0.2,6.0],
      norm: [2.02,2.34,2.55,2.55,2.80,2.82,2.84,2.86,2.87,2.85,2.84,2.86,2.90,2.89,2.91,2.96,2.96,2.97,2.97,2.99,3.01,3.02,3.02,3.02,3.02,3.03,3.02,3.02,3.03,3.02,2.91],
      story: "<strong>Poisson Init (2.7001 nats, −39% tokens vs. Base):</strong> Prescribing closed-form multi-scale Poisson windows + variance-matched &gamma;<sub><em>h</em></sub><span style=\"text-decoration:overline;\"><em>W</em></span><sub><em>o</em></sub> across all 32 blocks keeps all <strong>31 / 31</strong> attention layers and <strong>31 / 31</strong> routed-expert layers active within ~1% step-time overhead."
    }
  };

  // State
  const state = {
    heroHead: 0,
    heroTimer: null,
    starveOverlay: "none",
    starveHoverBlock: null,
    kHead: 0,
    kPlaneIdx: 2, // P = 16
    kAlpha: 2.0,
    kShowCauchy: false,
    selectedMethod: "poisson"
  };

  // Precomputed trig cache for T = 4096
  const trigCache = {};

  function isDark() {
    return document.documentElement.getAttribute("data-theme") === "dark";
  }

  function palette() {
    const dark = isDark();
    return {
      dark,
      ink: dark ? "#eceff4" : "#16181d",
      sec: dark ? "#cbd5e1" : "#2e333d",
      muted: dark ? "#94a3b8" : "#6b7079",
      grid: dark ? "rgba(255,255,255,0.09)" : "rgba(15,23,42,0.08)",
      border: dark ? "rgba(255,255,255,0.16)" : "rgba(15,23,42,0.13)",
      blue: dark ? "#7aa7ff" : "#2457d6",
      blueFill: dark ? "rgba(122,167,255,0.15)" : "rgba(36,87,214,0.10)",
      red: dark ? "#f87171" : "#b91c1c",
      redFill: dark ? "rgba(248,113,113,0.13)" : "rgba(185,28,28,0.08)",
      teal: dark ? "#2dd4bf" : "#0f766e",
      tealFill: dark ? "rgba(45,212,191,0.14)" : "rgba(15,118,110,0.10)",
      amber: dark ? "#fbbf24" : "#b45309",
      slate: dark ? "#7c8ba1" : "#64748b",
      deepBand: dark ? "rgba(255,255,255,0.035)" : "rgba(15,23,42,0.032)"
    };
  }

  function setupCanvas(canvas) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(240, Math.floor(rect.width));
    const h = Math.max(140, Math.floor(rect.height));
    const tw = Math.floor(w * dpr);
    const th = Math.floor(h * dpr);
    if (canvas.width !== tw || canvas.height !== th) {
      canvas.width = tw;
      canvas.height = th;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
  }

  function niceCeil3(raw) {
    const target = Math.max(1e-4, raw * 1.14);
    const steps = [0.003, 0.006, 0.015, 0.03, 0.06, 0.09, 0.12, 0.15, 0.24, 0.30, 0.45, 0.60, 0.75, 0.90, 1.05];
    for (const s of steps) {
      if (target <= s) return s;
    }
    return Math.ceil((target * 10) / 3) * 0.3;
  }

  function roundedRect(ctx, x, y, w, h, r) {
    const rr = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rr, y);
    ctx.lineTo(x + w - rr, y);
    ctx.arcTo(x + w, y, x + w, y + rr, rr);
    ctx.lineTo(x + w, y + h - rr);
    ctx.arcTo(x + w, y + h, x + w - rr, y + h, rr);
    ctx.lineTo(x + rr, y + h);
    ctx.arcTo(x, y + h, x, y + h - rr, rr);
    ctx.lineTo(x, y + rr);
    ctx.arcTo(x, y, x + rr, y, rr);
    ctx.closePath();
  }

  // ==========================================================================
  // Exact Float64 Poisson / Cauchy Math Engine (Algorithm 1)
  // ==========================================================================

  function getTrig(P, T, thetaBase) {
    const key = P + "_" + T + "_" + thetaBase;
    if (trigCache[key]) return trigCache[key];
    const thetas = new Float64Array(P);
    for (let f = 0; f < P; f++) thetas[f] = Math.pow(thetaBase, -f / P);
    const cosT = new Float64Array(P * T);
    const sinT = new Float64Array(P * T);
    for (let f = 0; f < P; f++) {
      const th = thetas[f];
      const base = f * T;
      for (let d = 0; d < T; d++) {
        cosT[base + d] = Math.cos(th * d);
        sinT[base + d] = Math.sin(th * d);
      }
    }
    let harm = 0.0;
    for (let t = 1; t <= T; t++) harm += 1.0 / t;
    const nUnif = T / harm;
    trigCache[key] = { thetas, cosT, sinT, nUnif };
    return trigCache[key];
  }

  function softmax(scores, len) {
    let m = -Infinity;
    for (let i = 0; i < len; i++) if (scores[i] > m) m = scores[i];
    const out = new Float64Array(len);
    let s = 0.0;
    for (let i = 0; i < len; i++) {
      const v = Math.exp(scores[i] - m);
      out[i] = v;
      s += v;
    }
    const inv = 1.0 / s;
    for (let i = 0; i < len; i++) out[i] *= inv;
    return out;
  }

  function evalKernelHead(h, H, P, T, alpha, kind) {
    const thetaBase = 10000.0;
    const { thetas, cosT, sinT, nUnif } = getTrig(P, T, thetaBase);
    const lnRho = Math.log(thetaBase) / P;
    const tau = Math.pow(thetaBase, h / H);
    const scores = new Float64Array(T);
    const target = new Float64Array(T);

    if (kind === "poisson") {
      const sc = alpha * lnRho;
      for (let f = 0; f < P; f++) {
        const wf = sc * Math.exp(-tau * thetas[f]);
        const base = f * T;
        for (let d = 0; d < T; d++) scores[d] += wf * cosT[base + d];
      }
      let ts = 0.0;
      const pExp = 0.5 * alpha;
      for (let d = 0; d < T; d++) {
        const v = Math.pow(tau * tau + d * d, -pExp);
        target[d] = v;
        ts += v;
      }
      for (let d = 0; d < T; d++) target[d] /= ts;
    } else {
      // Shifted Cauchy (beta = 1/pi, omega = 1)
      const sc = alpha * lnRho;
      const bTau = tau / Math.PI;
      for (let f = 0; f < P; f++) {
        const u = tau * thetas[f];
        const wf = sc * Math.exp(-bTau * thetas[f]);
        const cu = Math.cos(u), su = Math.sin(u);
        const base = f * T;
        for (let d = 0; d < T; d++) {
          scores[d] += wf * (cosT[base + d] * cu + sinT[base + d] * su);
        }
      }
      let ts = 0.0;
      const pExp = 0.5 * alpha;
      for (let d = 0; d < T; d++) {
        const diff = d - tau;
        const v = Math.pow(bTau * bTau + diff * diff, -pExp);
        target[d] = v;
        ts += v;
      }
      for (let d = 0; d < T; d++) target[d] /= ts;
    }

    const probs = softmax(scores, T);
    let cum = 0.0, empMed = T - 1, found = false, tv = 0.0;
    for (let d = 0; d < T; d++) {
      cum += probs[d];
      if (!found && cum >= 0.5) {
        empMed = d;
        found = true;
      }
      tv += Math.abs(probs[d] - target[d]);
    }
    tv *= 0.5;

    const midLen = Math.floor(T / 2) + 1;
    const pMid = softmax(scores, midLen);
    let sumSq = 0.0;
    for (let d = 0; d < midLen; d++) sumSq += pMid[d] * pMid[d];
    const nEff = 1.0 / sumSq;
    const gamma = Math.min(1.0, Math.sqrt(nEff / nUnif));
    const varRaw = nUnif / nEff;
    const varScaled = gamma * gamma * varRaw;

    return { h, tau, probs, target, empMed, tv, nEff, nUnif, gamma, varRaw, varScaled };
  }

  // ==========================================================================
  // 1. HERO VISUAL: Standard Bias-Free RoPE vs. Multi-Scale Poisson Init
  // ==========================================================================

  function drawHero() {
    const canvas = document.getElementById("heroCanvas");
    if (!canvas) return;
    const { ctx, w, h } = setupCanvas(canvas);
    const isStack = window.matchMedia("(max-width: 680px)").matches || w < 600;
    const pal = palette();

    const H = 16, P = 16, T = 24; // Shared 24-token prefix so both panels use the exact same 1/T normalization height
    const heads24 = [];
    for (let i = 0; i < H; i++) heads24.push(evalKernelHead(i, H, P, T, 2.0, "poisson"));
    // Full T=4096 stats for exact Algorithm 1 annotation
    const fullStat = evalKernelHead(state.heroHead, H, P, 4096, 2.0, "poisson");
    const tauStr = fullStat.tau < 10 ? fullStat.tau.toFixed(1) : fullStat.tau.toFixed(0);
    document.getElementById("heroHeadVal").innerHTML = `h = ${state.heroHead} (&tau;<sub>${state.heroHead}</sub> = ${tauStr})`;

    const nShow = 12; // tokens x_{t-11} .. x_t (query at right!)
    const panels = isStack
      ? [
          { x: 12, y: 6, pw: w - 24, ph: 184, mode: "base" },
          { x: 12, y: 202, pw: w - 24, ph: 184, mode: "poisson" }
        ]
      : [
          { x: 14, y: 8, pw: (w - 52) / 2, ph: h - 14, mode: "base" },
          { x: 38 + (w - 52) / 2, y: 8, pw: (w - 52) / 2, ph: h - 14, mode: "poisson" }
        ];

    for (const pn of panels) {
      const plotL = pn.x + 34;
      const plotR = pn.x + pn.pw - 10;
      const plotT = pn.y + 42;
      const plotB = pn.y + pn.ph - 44;
      const plotW = plotR - plotL;
      const plotH = plotB - plotT;
      const yMax = 0.45;

      // Panel title & subtitle
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.font = "700 13.5px 'IBM Plex Sans', sans-serif";
      ctx.fillStyle = pn.mode === "base" ? pal.sec : pal.blue;
      ctx.fillText(
        pn.mode === "base" ? "Standard bias-free RoPE (step 0)" : "Poisson Init (step 0, all 16 heads)",
        plotL,
        pn.y + 2
      );
      ctx.font = "400 12px 'IBM Plex Sans', sans-serif";
      ctx.fillStyle = pal.muted;
      const baseSub = pn.pw < 360
        ? "All heads flat 1/t · positional grad = 0"
        : "Every head averages uniformly (1/t) · positional gradient = 0";
      const poisSub = pn.pw < 360
        ? `h = ${state.heroHead}: scale τ = ${tauStr} tok · γ = ${fullStat.gamma.toFixed(3)}`
        : `Head h = ${state.heroHead}: median scale τ = ${tauStr} tok · output scale γ = ${fullStat.gamma.toFixed(3)}`;
      ctx.fillText(pn.mode === "base" ? baseSub : poisSub, plotL, pn.y + 20);

      // Y baseline & subtle grid
      ctx.strokeStyle = pal.grid;
      ctx.lineWidth = 1;
      for (const yv of [0, 0.2, 0.4]) {
        const py = plotB - (yv / yMax) * plotH;
        ctx.beginPath();
        ctx.moveTo(plotL, py);
        ctx.lineTo(plotR, py);
        ctx.stroke();
        ctx.font = "400 10.5px 'IBM Plex Mono', monospace";
        ctx.fillStyle = pal.muted;
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        ctx.fillText(yv.toFixed(1), plotL - 6, py);
      }

      const stepX = plotW / (nShow - 1);
      // Token boxes along bottom: left = t-11 ... right = t (query)
      for (let k = 0; k < nShow; k++) {
        const delta = nShow - 1 - k; // delta=0 at right (query x_t)
        const cx = plotL + k * stepX;
        const isQuery = delta === 0;
        const bw = Math.min(28, stepX * 0.78);
        roundedRect(ctx, cx - bw / 2, plotB + 6, bw, 18, 4);
        ctx.fillStyle = isQuery ? pal.blueFill : (pal.dark ? "rgba(255,255,255,0.04)" : "#f4f5f8");
        ctx.fill();
        ctx.strokeStyle = isQuery ? pal.blue : pal.border;
        ctx.lineWidth = isQuery ? 1.3 : 1;
        ctx.stroke();

        if (k === nShow - 1 || k === nShow - 2 || k === nShow - 4 || k === 0) {
          ctx.font = isQuery ? "600 10px 'IBM Plex Mono', monospace" : "400 9.5px 'IBM Plex Mono', monospace";
          ctx.fillStyle = isQuery ? pal.blue : pal.muted;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(isQuery ? "q" : `−${delta}`, cx, plotB + 15);
        }
      }

      // Subtle axis hint under token strip
      ctx.font = "400 10px 'IBM Plex Sans', sans-serif";
      ctx.fillStyle = pal.muted;
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText("Causal prefix offsets (−11 … −1) → current query q", plotL + plotW / 2, plotB + 28);

      if (pn.mode === "base") {
        // Flat 1/t uniform line across all tokens at shared prefix length T = 24
        const unifVal = 1.0 / T;
        const uy = plotB - (unifVal / yMax) * plotH;
        ctx.save();
        ctx.strokeStyle = pal.red;
        ctx.lineWidth = 2.2;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(plotL, uy);
        ctx.lineTo(plotR, uy);
        ctx.stroke();
        ctx.setLineDash([]);

        for (let k = 0; k < nShow; k++) {
          const cx = plotL + k * stepX;
          ctx.fillStyle = pal.red;
          ctx.beginPath();
          ctx.arc(cx, uy, 2.7, 0, Math.PI * 2);
          ctx.fill();
        }

        ctx.fillStyle = pal.red;
        ctx.font = "600 11.5px 'IBM Plex Sans', sans-serif";
        ctx.textAlign = "left";
        ctx.textBaseline = "bottom";
        ctx.fillText(
          pn.pw < 360 ? "All 16 heads flat 1/t (t = 24)" : "All 16 heads identical (flat 1/t, shown at t = 24)",
          plotL + 4,
          uy - 7
        );
        ctx.restore();
      } else {
        // Draw all 16 Poisson heads as smooth background fan
        for (let hi = H - 1; hi >= 0; hi--) {
          const hd = heads24[hi];
          const isSel = hi === state.heroHead;
          ctx.save();
          ctx.strokeStyle = isSel ? pal.blue : pal.slate;
          ctx.globalAlpha = isSel ? 1.0 : 0.25;
          ctx.lineWidth = isSel ? 2.8 : 1.3;
          ctx.beginPath();
          for (let k = 0; k < nShow; k++) {
            const delta = nShow - 1 - k;
            const cx = plotL + k * stepX;
            const py = plotB - (Math.min(yMax, hd.probs[delta]) / yMax) * plotH;
            if (k === 0) ctx.moveTo(cx, py);
            else ctx.lineTo(cx, py);
          }
          ctx.stroke();

          if (isSel) {
            // Area fill & token dots for active head
            ctx.lineTo(plotR, plotB);
            ctx.lineTo(plotL, plotB);
            ctx.closePath();
            ctx.fillStyle = pal.blueFill;
            ctx.fill();

            for (let k = 0; k < nShow; k++) {
              const delta = nShow - 1 - k;
              const cx = plotL + k * stepX;
              const py = plotB - (Math.min(yMax, hd.probs[delta]) / yMax) * plotH;
              ctx.fillStyle = pal.blue;
              ctx.beginPath();
              ctx.arc(cx, py, 3.3, 0, Math.PI * 2);
              ctx.fill();
            }
          }
          ctx.restore();
        }

        // Direct on-chart annotation
        ctx.font = "600 11.5px 'IBM Plex Sans', sans-serif";
        ctx.fillStyle = pal.blue;
        ctx.textAlign = "left";
        ctx.textBaseline = "top";
        const poolTxt = fullStat.nEff < 50 ? fullStat.nEff.toFixed(1) : fullStat.nEff.toFixed(0);
        ctx.fillText(
          pn.pw < 360 ? `T=4096 pool: ${poolTxt} tok` : `Mid-context pool (T=4096): ${poolTxt} tokens`,
          plotL + 6,
          plotT + 6
        );
      }
    }
  }

  // ==========================================================================
  // 2. FIGURE 1.1: 3-Panel 31-Block Empirical Starvation Explorer
  // ==========================================================================

  const STARVE_CAPTIONS = {
    none:
      "Under <strong>standard RoPE (Base)</strong>, shallow blocks B1&ndash;19 lock into static token-identity routing (<strong>87.9%</strong> top-8 overlap across B1&ndash;17), pushing <strong>89.2%</strong> of Block-1 expert parameters below AdamW&rsquo;s <em>&epsilon;</em> floor and shrinking weight norms. <strong>Poisson Init</strong> restores context-dependent routing (<strong>42.1%</strong>), cuts mean expert stalling from <strong>45.6% to 1.1%</strong>, and sustains 2&ndash;3&times; norm growth across depth.",
    shortconv:
      "<strong>ShortConv overlay (amber):</strong> Injecting causal 3-gram depthwise convolutions right before MoE routing clears routed-expert stalling (<strong>3.2%</strong> mean) and restores expert norms across B1&ndash;31, yet <em>bypasses upstream attention</em>&mdash;leaving shallow attention nearly dormant (only <strong>15 / 31</strong> active attention layers; see Section 4).",
    llal:
      "<strong>LLAL overlay (amber):</strong> Attaching a Block-1 auxiliary LM loss clears global stalling (<strong>0.1%</strong>) and makes expert norms look flatly healthy across B1&ndash;31&mdash;yet this masks severe capacity crowding onto Block 1 (&Delta;<em>&#8466;</em> = 0.38 nats), leaving all eight blocks B3&ndash;10 attention-inactive and <strong>collapsing active expert layers from 28 / 31 down to 22 / 31</strong> (Section 4).",
    poschannel:
      "<strong>PosChannel overlay (amber):</strong> Adding an unstructured shared input vector in Blocks 0&ndash;19 wakes middle blocks B3&ndash;19, yet leaves Block 1 heavily stalled (<strong>68.8%</strong>, 94.0% overlap) and starves uninitialized deep attention in Blocks 20&ndash;31 (capping active attention at <strong>18 / 31</strong>; Section 4)."
  };

  function drawStarve() {
    const canvas = document.getElementById("starveCanvas");
    if (!canvas) return;
    const { ctx, w, h } = setupCanvas(canvas);
    const isStack = window.matchMedia("(max-width: 660px)").matches || w < 580;
    const pal = palette();

    const panels = [
      { key: "overlap", title: "Same-token top-8 overlap", unit: "%", yMin: 20, yMax: 100, ticks: [20, 60, 100] },
      { key: "stalled", title: "Stalled expert params (√v̂ < ε)", unit: "%", yMin: 0, yMax: 100, ticks: [0, 50, 100] },
      { key: "norm", title: "Expert weight norm / initial", unit: "×", yMin: 0.8, yMax: 3.3, ticks: [1, 2, 3] }
    ];

    const gap = isStack ? 18 : 24;
    const colW = isStack ? w : (w - 2 * gap) / 3;
    const rowH = isStack ? (h - 2 * gap) / 3 : h;

    const ovKey = state.starveOverlay;
    const ovLeg = document.getElementById("starveOverlayLeg");
    const ovName = document.getElementById("starveOverlayName");
    if (ovLeg && ovName) {
      if (ovKey !== "none") {
        ovLeg.style.display = "inline-flex";
        ovName.textContent = EMPIRICAL_5B[ovKey].fullLabel;
      } else {
        ovLeg.style.display = "none";
      }
    }
    const stCap = document.getElementById("starveCaption");
    if (stCap && STARVE_CAPTIONS[ovKey]) {
      stCap.innerHTML = STARVE_CAPTIONS[ovKey];
    }
    const series = [
      { key: "base", color: pal.red, width: 2.1, alpha: 0.9 },
      ...(ovKey !== "none" ? [{ key: ovKey, color: pal.amber, width: 2.0, alpha: 0.92 }] : []),
      { key: "poisson", color: pal.blue, width: 2.5, alpha: 1.0 }
    ];

    panels.forEach((pn, idx) => {
      const ox = isStack ? 0 : idx * (colW + gap);
      const oy = isStack ? idx * (rowH + gap) : 0;
      const padL = 36, padR = 10, padT = 30, padB = 28;
      const pw = colW - padL - padR;
      const ph = rowH - padT - padB;
      const x0 = ox + padL;
      const y0 = oy + padT;

      const xOfBlock = (b) => x0 + ((b - 1) / 30) * pw;
      const yOfVal = (v) => y0 + (1 - (v - pn.yMin) / (pn.yMax - pn.yMin)) * ph;

      // Deep blocks B20-31 subtle background band
      const x20 = xOfBlock(20);
      ctx.fillStyle = pal.deepBand;
      ctx.fillRect(x20, y0, x0 + pw - x20, ph);

      // Panel title
      ctx.font = "600 12.5px 'IBM Plex Sans', sans-serif";
      ctx.fillStyle = pal.ink;
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.fillText(pn.title, x0, oy + 4);

      // Y grid & ticks
      ctx.font = "400 10.5px 'IBM Plex Mono', monospace";
      ctx.fillStyle = pal.muted;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      for (const tk of pn.ticks) {
        const py = yOfVal(tk);
        ctx.strokeStyle = pal.grid;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(x0, py);
        ctx.lineTo(x0 + pw, py);
        ctx.stroke();
        ctx.fillText(tk + (pn.unit === "×" ? "×" : "%"), x0 - 5, py);
      }

      // X ticks: MoE blocks 1, 10, 19, 31
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      for (const bk of [1, 10, 19, 31]) {
        ctx.fillText("B" + bk, xOfBlock(bk), y0 + ph + 6);
      }

      // Curves
      for (const sr of series) {
        const arr = EMPIRICAL_5B[sr.key][pn.key];
        ctx.save();
        ctx.strokeStyle = sr.color;
        ctx.lineWidth = sr.width;
        ctx.globalAlpha = sr.alpha;
        ctx.beginPath();
        for (let b = 1; b <= 31; b++) {
          const px = xOfBlock(b);
          const py = yOfVal(arr[b - 1]);
          if (b === 1) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
        ctx.restore();
      }

      // Direct inline series labels on panel 0 (or hover readout across all 3 panels)
      if (state.starveHoverBlock !== null) {
        const hb = state.starveHoverBlock;
        const hx = xOfBlock(hb);
        ctx.strokeStyle = pal.border;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(hx, y0);
        ctx.lineTo(hx, y0 + ph);
        ctx.stroke();

        const bVal = EMPIRICAL_5B.base[pn.key][hb - 1];
        const pVal = EMPIRICAL_5B.poisson[pn.key][hb - 1];
        ctx.font = "600 10.5px 'IBM Plex Mono', monospace";
        ctx.textAlign = "left";
        ctx.textBaseline = "top";
        const segs = [
          { t: `B${hb}: `, c: pal.muted },
          { t: `${bVal}${pn.unit}`, c: pal.red },
          { t: " · ", c: pal.muted },
          { t: `${pVal}${pn.unit}`, c: pal.blue }
        ];
        if (ovKey !== "none") {
          segs.push(
            { t: " · ", c: pal.muted },
            { t: `${EMPIRICAL_5B[ovKey][pn.key][hb - 1]}${pn.unit}`, c: pal.amber }
          );
        }
        let cxText = x0;
        for (const sg of segs) {
          ctx.fillStyle = sg.c;
          ctx.fillText(sg.t, cxText, oy + 17);
          cxText += ctx.measureText(sg.t).width;
        }

        for (const sr of series) {
          const vy = yOfVal(EMPIRICAL_5B[sr.key][pn.key][hb - 1]);
          ctx.fillStyle = sr.color;
          ctx.beginPath();
          ctx.arc(hx, vy, 3.4, 0, Math.PI * 2);
          ctx.fill();
        }
      } else if (idx === 2) {
        ctx.font = "500 10.5px 'IBM Plex Sans', sans-serif";
        ctx.fillStyle = pal.muted;
        ctx.textAlign = "right";
        ctx.fillText("B20–31 deep", x0 + pw - 4, y0 + ph - 14);
      }
    });
  }

  // ==========================================================================
  // 3. FIGURE 3.1: Live Float64 Frullani Kernel & 116x Variance Matching
  // ==========================================================================

  function drawKernelLab() {
    const kCanvas = document.getElementById("kernelCanvas");
    const vCanvas = document.getElementById("varianceCanvas");
    if (!kCanvas || !vCanvas) return;

    const pal = palette();
    const H = 16, T = 4096;
    const P = PLANES_LIST[state.kPlaneIdx];
    const alpha = state.kAlpha;
    const hIdx = state.kHead;

    document.getElementById("kHeadVal").textContent = `h = ${hIdx}`;
    document.getElementById("kPlaneVal").textContent = `P = ${P}`;
    document.getElementById("kAlphaVal").textContent = `α = ${alpha.toFixed(1)}`;

    const heads = [];
    for (let i = 0; i < H; i++) heads.push(evalKernelHead(i, H, P, T, alpha, "poisson"));
    const cur = heads[hIdx];
    const cauchy = state.kShowCauchy ? evalKernelHead(hIdx, H, P, T, alpha, "cauchy") : null;
    const cLeg = document.getElementById("cauchyLeg");
    if (cLeg) cLeg.style.display = state.kShowCauchy ? "inline-flex" : "none";

    // Left Canvas: Step-0 attention weight p_h(Delta) vs continuous target
    {
      const { ctx, w, h } = setupCanvas(kCanvas);
      const padL = 44, padR = 14, padT = 36, padB = 34;
      const pw = w - padL - padR;
      const ph = h - padT - padB;

      // Auto-adapt local window range to current head's scale tau_h so every head h=0..15 is crisp!
      const useLog = cur.tau > 10;
      const maxD = useLog ? T - 1 : 16;
      const logDen = Math.log(1 + maxD);
      const xOfD = (d) => useLog ? padL + (Math.log(1 + d) / logDen) * pw : padL + (d / maxD) * pw;

      let rawMax = 0;
      for (let d = 0; d <= maxD; d++) {
        if (cur.probs[d] > rawMax) rawMax = cur.probs[d];
        if (cur.target[d] > rawMax) rawMax = cur.target[d];
        if (cauchy && cauchy.probs[d] > rawMax) rawMax = cauchy.probs[d];
        if (cauchy && cauchy.target[d] > rawMax) rawMax = cauchy.target[d];
      }
      const yMax = niceCeil3(rawMax);
      const yOfW = (val) => padT + (1 - val / yMax) * ph;

      const tauStr = cur.tau < 10 ? cur.tau.toFixed(2) : cur.tau < 1000 ? cur.tau.toFixed(1) : cur.tau.toFixed(0);
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.font = "600 13px 'IBM Plex Sans', sans-serif";
      ctx.fillStyle = pal.ink;
      ctx.fillText(`Step-0 kernel on head h = ${hIdx} (τ = ${tauStr} tok)`, padL, 4);
      ctx.font = "400 11.5px 'IBM Plex Mono', monospace";
      ctx.fillStyle = pal.muted;
      ctx.fillText(
        `Poisson TV = ${cur.tv.toFixed(2)} · emp. median Δ = ${cur.empMed} tok`,
        padL,
        20
      );

      // Y grid
      ctx.font = "400 10.5px 'IBM Plex Mono', monospace";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      for (let i = 0; i <= 3; i++) {
        const frac = i / 3;
        const val = yMax * frac;
        const py = padT + (1 - frac) * ph;
        ctx.strokeStyle = pal.grid;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(padL, py);
        ctx.lineTo(padL + pw, py);
        ctx.stroke();
        ctx.fillStyle = pal.muted;
        ctx.fillText(yMax >= 0.06 ? val.toFixed(2) : val.toExponential(1), padL - 6, py);
      }

      // Vertical marker at tau_h
      if (cur.tau <= maxD) {
        const tx = xOfD(cur.tau);
        ctx.save();
        ctx.strokeStyle = pal.teal;
        ctx.lineWidth = 1.3;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(tx, padT);
        ctx.lineTo(tx, padT + ph);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = pal.teal;
        ctx.font = "600 10.5px 'IBM Plex Mono', monospace";
        ctx.textAlign = tx > padL + pw - 70 ? "right" : "left";
        ctx.fillText(`τ = ${tauStr}`, tx + (tx > padL + pw - 70 ? -5 : 5), padT + 8);
        ctx.restore();
      }

      // Optional Shifted Cauchy comparison (dotted target + solid crimson smeared RoPE)
      if (cauchy) {
        ctx.save();
        ctx.strokeStyle = pal.red;
        ctx.globalAlpha = 0.55;
        ctx.lineWidth = 1.6;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        let lastX = -999;
        for (let d = 0; d <= maxD; d++) {
          const px = xOfD(d);
          if (useLog && d > 0 && d < maxD && px - lastX < 1.0) continue;
          const py = yOfW(cauchy.target[d]);
          if (d === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
          lastX = px;
        }
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.globalAlpha = 0.92;
        ctx.lineWidth = 2.1;
        ctx.beginPath();
        lastX = -999;
        for (let d = 0; d <= maxD; d++) {
          const px = xOfD(d);
          if (useLog && d > 0 && d < maxD && px - lastX < 1.0) continue;
          const py = yOfW(cauchy.probs[d]);
          if (d === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
          lastX = px;
        }
        ctx.stroke();

        ctx.fillStyle = pal.red;
        ctx.font = "600 11px 'IBM Plex Sans', sans-serif";
        ctx.textAlign = "right";
        ctx.fillText(`Shifted Cauchy (TV ${cauchy.tv.toFixed(2)})`, padL + pw - 4, padT + 22);
        ctx.restore();
      }

      // Continuous Poisson target dashed curve
      ctx.save();
      ctx.strokeStyle = pal.slate;
      ctx.lineWidth = 1.8;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      let lastX = -999;
      for (let d = 0; d <= maxD; d++) {
        const px = xOfD(d);
        if (useLog && d > 0 && d < maxD && px - lastX < 1.0) continue;
        const py = yOfW(cur.target[d]);
        if (d === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
        lastX = px;
      }
      ctx.stroke();
      ctx.restore();

      // Realized P-plane Poisson solid curve + fill
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(xOfD(0), padT + ph);
      lastX = -999;
      for (let d = 0; d <= maxD; d++) {
        const px = xOfD(d);
        if (useLog && d > 0 && d < maxD && px - lastX < 1.0) continue;
        ctx.lineTo(px, yOfW(cur.probs[d]));
        lastX = px;
      }
      ctx.lineTo(xOfD(maxD), padT + ph);
      ctx.closePath();
      ctx.fillStyle = pal.blueFill;
      ctx.fill();

      ctx.strokeStyle = pal.blue;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      lastX = -999;
      for (let d = 0; d <= maxD; d++) {
        const px = xOfD(d);
        if (useLog && d > 0 && d < maxD && px - lastX < 1.0) continue;
        const py = yOfW(cur.probs[d]);
        if (d === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
        lastX = px;
      }
      ctx.stroke();

      if (!useLog) {
        for (let d = 0; d <= maxD; d++) {
          ctx.fillStyle = pal.blue;
          ctx.beginPath();
          ctx.arc(xOfD(d), yOfW(cur.probs[d]), 3.1, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      ctx.restore();

      // X ticks
      ctx.font = "400 10.5px 'IBM Plex Mono', monospace";
      ctx.fillStyle = pal.muted;
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      const xTicks = useLog ? [0, 1, 10, 100, 1000, 4095] : [0, 2, 4, 8, 12, 16];
      for (const tk of xTicks) {
        ctx.fillText(String(tk), xOfD(tk), padT + ph + 6);
      }
      ctx.font = "400 11px 'IBM Plex Sans', sans-serif";
      ctx.fillText(useLog ? "Lookback Δ (log-spaced tokens)" : "Lookback Δ (tokens before query)", padL + pw / 2, h - 13);
    }

    // Right Canvas: Per-head unscaled variance spike vs gamma_h-matched 1.0x
    {
      const { ctx, w, h } = setupCanvas(vCanvas);
      const padL = 42, padR = 12, padT = 36, padB = 34;
      const pw = w - padL - padR;
      const ph = h - padT - padB;

      const logMin = -0.8, logMax = 2.45;
      const yOfLog = (lv) => padT + (1 - (lv - logMin) / (logMax - logMin)) * ph;

      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.font = "600 13px 'IBM Plex Sans', sans-serif";
      ctx.fillStyle = pal.ink;
      ctx.fillText("Residual write variance across heads", padL, 4);
      ctx.font = "400 11.5px 'IBM Plex Mono', monospace";
      ctx.fillStyle = pal.muted;
      ctx.fillText(`h = ${hIdx}: ${cur.varRaw.toFixed(1)}× raw → ${cur.varScaled.toFixed(2)}× (γ = ${cur.gamma.toFixed(3)})`, padL, 20);

      ctx.font = "400 10.5px 'IBM Plex Mono', monospace";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      for (const tv of [1, 10, 100]) {
        const py = yOfLog(Math.log10(tv));
        ctx.strokeStyle = tv === 1 ? pal.teal : pal.grid;
        ctx.lineWidth = tv === 1 ? 1.4 : 1;
        ctx.setLineDash(tv === 1 ? [4, 3] : []);
        ctx.beginPath();
        ctx.moveTo(padL, py);
        ctx.lineTo(padL + pw, py);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = tv === 1 ? pal.teal : pal.muted;
        ctx.fillText(tv + "×", padL - 6, py);
      }

      const slotW = pw / H;
      const barW = Math.max(5, slotW * 0.62);
      const baseY = padT + ph;

      for (let i = 0; i < H; i++) {
        const vr = Math.max(0.18, heads[i].varRaw);
        const py = yOfLog(Math.log10(vr));
        const cx = padL + (i + 0.5) * slotW;
        const bh = Math.max(2, baseY - py);
        const isSel = i === hIdx;

        ctx.fillStyle = vr > 1.05 ? pal.red : pal.slate;
        ctx.globalAlpha = isSel ? 0.92 : 0.35;
        roundedRect(ctx, cx - barW / 2, baseY - bh, barW, bh, 2.5);
        ctx.fill();
        ctx.globalAlpha = 1.0;

        // Rescaled variance dot (1.0x for sharp heads)
        const pyS = yOfLog(Math.log10(Math.max(0.18, heads[i].varScaled)));
        ctx.fillStyle = pal.blue;
        ctx.beginPath();
        ctx.arc(cx, pyS, isSel ? 3.8 : 2.5, 0, Math.PI * 2);
        ctx.fill();

        if (i % 2 === 0) {
          ctx.font = isSel ? "600 10px 'IBM Plex Mono', monospace" : "400 9.5px 'IBM Plex Mono', monospace";
          ctx.fillStyle = isSel ? pal.ink : pal.muted;
          ctx.textAlign = "center";
          ctx.textBaseline = "top";
          ctx.fillText("h" + i, cx, baseY + 6);
        }
      }
      ctx.font = "400 11px 'IBM Plex Sans', sans-serif";
      ctx.fillStyle = pal.muted;
      ctx.textAlign = "center";
      ctx.fillText("Bars: unscaled · Blue dots: rescaled by γ", padL + pw / 2, h - 13);
    }

    // Dynamic prose caption
    const cap = document.getElementById("kernelCaption");
    const tauStr = cur.tau < 10 ? cur.tau.toFixed(2) : cur.tau.toFixed(0);
    if (alpha <= 1.0) {
      cap.innerHTML =
        `<strong>Sub-critical &alpha; = ${alpha.toFixed(1)} &le; 1:</strong> The continuous integral diverges with context length <em>T</em>&mdash;local mass collapses into the prefix tail (empirical median jumps to <strong>${cur.empMed} tokens</strong> vs. target &tau;<sub>${hIdx}</sub> = ${tauStr}).`;
    } else if (Math.abs(alpha - 2.0) > 0.15) {
      const drift = alpha < 2.0 ? "leaks past" : "contracts inside";
      cap.innerHTML =
        `<strong>Off-critical &alpha; = ${alpha.toFixed(1)} &ne; 2:</strong> Probability mass ${drift} &tau;<sub>${hIdx}</sub> = ${tauStr} (empirical median shifts to <strong>${cur.empMed} tokens</strong>). Only &alpha; = 2 splits half-plane mass evenly at &tau;<sub><em>h</em></sub>.`;
    } else if (cauchy) {
      const cmpNote = cauchy.tv > cur.tv + 0.01
        ? `centering a narrow Cauchy peak off &Delta; = 0 at &Delta; = &tau;<sub><em>h</em></sub> suffers finite-RoPE high-frequency smearing (<strong>TV = ${cauchy.tv.toFixed(2)}</strong> vs. <strong>${cur.tv.toFixed(2)}</strong> for aligned Poisson)`
        : `once &tau;<sub><em>h</em></sub> / &pi; &gg; 1, high-frequency truncation fades and both kernels track their continuous targets closely (<strong>TV = ${cauchy.tv.toFixed(2)}</strong> vs. <strong>${cur.tv.toFixed(2)}</strong> for aligned Poisson)`;
      cap.innerHTML =
        `<strong>Aligned Poisson vs. shifted Cauchy (h = ${hIdx}, P = ${P}):</strong> Here ${cmpNote}, while achieving indistinguishable 5B 6k loss (2.9382 vs. 2.9394).`;
    } else {
      const varNote = cur.varRaw > 1.02
        ? `multiplying <span style="text-decoration:overline;"><em>W</em></span><sub><em>o</em>,${hIdx}</sub> by <strong>&gamma;<sub>${hIdx}</sub> = ${cur.gamma.toFixed(3)}</strong> neutralizes the <strong>${cur.varRaw.toFixed(1)}&times;</strong> unscaled variance spike to <strong>1.00&times;</strong>.`
        : `wide pooling (<em>N</em><sub>${hIdx}</sub> = ${cur.nEff.toFixed(0)} &ge; <em>N</em><sub>u</sub>) leaves <span style="text-decoration:overline;"><em>W</em></span><sub><em>o</em>,${hIdx}</sub> unscaled (<strong>&gamma;<sub>${hIdx}</sub> = 1.000</strong>).`;
      cap.innerHTML =
        `At <strong>h = ${hIdx} (&tau;<sub>${hIdx}</sub> = ${tauStr}, P = ${P}, &alpha; = 2.0)</strong>, aligned Poisson damping matches its continuous target within <strong>TV = ${cur.tv.toFixed(2)}</strong>, while ${varNote}`;
    }
  }

  // ==========================================================================
  // 4. FIGURE 4.1: 5-Method × 31-Block Matrix + Coupled 5k–20k Validation Loss
  // ==========================================================================

  function buildMatrixDOM() {
    const host = document.getElementById("matrixRows");
    if (!host) return;
    host.innerHTML = "";
    const order = ["base", "shortconv", "llal", "poschannel", "poisson"];
    for (const key of order) {
      const m = EMPIRICAL_5B[key];
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "matrix-row" + (key === state.selectedMethod ? " active" : "");
      btn.setAttribute("data-method", key);
      btn.setAttribute("aria-pressed", key === state.selectedMethod ? "true" : "false");
      btn.setAttribute(
        "aria-label",
        `${m.label}: ${m.attnActive} of 31 attention layers active, 20k validation loss ${m.losses5to20[3].toFixed(4)} nats`
      );

      const nameSpan = document.createElement("span");
      nameSpan.className = "matrix-name";
      nameSpan.textContent = m.label;

      const cellsDiv = document.createElement("div");
      cellsDiv.className = "matrix-cells";
      for (let i = 0; i < 31; i++) {
        const c = document.createElement("span");
        const v = m.attn31[i];
        c.className =
          "m-cell" +
          (v === 1 ? " on" : v === 2 ? " strong" : "") +
          (i === 2 || i === 10 || i === 19 ? " gap" : "");
        c.title = `${m.label} · Block B${i + 1}: ${v === 0 ? "inactive (<0.005 nats)" : v === 2 ? "ΔL ≥ 0.05 nats" : "active (≥0.005 nats)"}`;
        cellsDiv.appendChild(c);
      }

      const cntSpan = document.createElement("span");
      cntSpan.className = "matrix-count";
      cntSpan.textContent = `${m.attnActive} / 31`;

      btn.appendChild(nameSpan);
      btn.appendChild(cellsDiv);
      btn.appendChild(cntSpan);

      btn.addEventListener("click", () => {
        state.selectedMethod = key;
        document.querySelectorAll("#matrixRows .matrix-row").forEach((r) => {
          const on = r.getAttribute("data-method") === key;
          r.classList.toggle("active", on);
          r.setAttribute("aria-pressed", on ? "true" : "false");
        });
        drawLoss();
      });

      host.appendChild(btn);
    }
  }

  function drawLoss() {
    const canvas = document.getElementById("lossCanvas");
    if (!canvas) return;
    const { ctx, w, h } = setupCanvas(canvas);
    const pal = palette();

    const padL = 46, padR = w < 520 ? 18 : 82, padT = 26, padB = 30;
    const pw = w - padL - padR;
    const ph = h - padT - padB;
    const yMin = 2.68, yMax = 3.10;

    const xOfS = (s) => padL + ((s - 5) / 15) * pw;
    const yOfL = (v) => padT + (1 - (v - yMin) / (yMax - yMin)) * ph;

    if (w >= 520) {
      ctx.font = "500 10.5px 'IBM Plex Sans', sans-serif";
      ctx.fillStyle = pal.muted;
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.fillText("Val. loss (nats)", 4, 4);
    } else {
      // Compact 1-line color legend on narrow mobile where right-margin labels are hidden
      ctx.font = "600 10.5px 'IBM Plex Sans', sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      let lx = padL;
      const items = [
        { t: "Base", c: pal.red },
        ...(state.selectedMethod !== "base" && state.selectedMethod !== "poisson"
          ? [{ t: EMPIRICAL_5B[state.selectedMethod].label, c: pal.amber }]
          : []),
        { t: "Poisson Init", c: pal.blue }
      ];
      for (const it of items) {
        ctx.fillStyle = it.c;
        ctx.fillRect(lx, 9, 9, 2.5);
        lx += 13;
        ctx.fillText(it.t, lx, 3);
        lx += ctx.measureText(it.t).width + 12;
      }
    }

    ctx.font = "400 10.5px 'IBM Plex Mono', monospace";
    ctx.fillStyle = pal.muted;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const yv of [2.70, 2.80, 2.90, 3.00, 3.10]) {
      const py = yOfL(yv);
      ctx.strokeStyle = pal.grid;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, py);
      ctx.lineTo(padL + pw, py);
      ctx.stroke();
      ctx.fillText(yv.toFixed(2), padL - 6, py);
    }

    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const sk of STEPS_K) {
      ctx.fillText(sk + "k", xOfS(sk), padT + ph + 6);
    }
    ctx.font = "400 11px 'IBM Plex Sans', sans-serif";
    ctx.fillText(
      w < 460 ? "Training steps (5k–20k)" : "Training steps (5k–20k · 0.26M tokens/step)",
      padL + pw / 2,
      h - 12
    );

    const order = ["base", "shortconv", "llal", "poschannel", "poisson"];
    for (const key of order) {
      const m = EMPIRICAL_5B[key];
      const isSel = key === state.selectedMethod;
      const isPoisson = key === "poisson";
      const col = isPoisson ? pal.blue : isSel ? pal.amber : key === "base" ? pal.red : pal.slate;

      ctx.save();
      ctx.strokeStyle = col;
      ctx.globalAlpha = isPoisson || isSel || key === "base" ? 1.0 : 0.34;
      ctx.lineWidth = isPoisson || isSel ? 2.7 : 1.6;
      ctx.beginPath();
      for (let i = 0; i < STEPS_K.length; i++) {
        const px = xOfS(STEPS_K[i]);
        const py = yOfL(m.losses5to20[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      for (let i = 0; i < STEPS_K.length; i++) {
        const px = xOfS(STEPS_K[i]);
        const py = yOfL(m.losses5to20[i]);
        ctx.fillStyle = col;
        ctx.beginPath();
        ctx.arc(px, py, isPoisson || isSel ? 3.5 : 2.5, 0, Math.PI * 2);
        ctx.fill();
      }

      if (w >= 520 && (isPoisson || key === "base" || isSel)) {
        ctx.fillStyle = col;
        ctx.font = isPoisson || isSel ? "600 11px 'IBM Plex Sans', sans-serif" : "500 10.5px 'IBM Plex Sans', sans-serif";
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        let ly = yOfL(m.losses5to20[3]);
        if (state.selectedMethod === "poschannel") {
          if (key === "poschannel") ly -= 5;
          if (key === "poisson") ly += 5;
        }
        ctx.fillText(m.label, xOfS(20) + 6, ly);
      }
      ctx.restore();
    }

    // Token-savings intercept callout
    const sel = EMPIRICAL_5B[state.selectedMethod];
    const ix = xOfS(sel.interceptStep);
    const iy = yOfL(sel.interceptLoss);
    const x20 = xOfS(20);

    ctx.save();
    ctx.strokeStyle = pal.teal;
    ctx.lineWidth = 1.6;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(ix, iy);
    ctx.lineTo(x20, iy);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = pal.teal;
    ctx.beginPath();
    ctx.arc(ix, iy, 4.2, 0, Math.PI * 2);
    ctx.fill();

    // Non-overlapping callout label in upper-right empty space
    ctx.font = "600 11px 'IBM Plex Sans', sans-serif";
    const lbl = w < 460 ? `Matches at ${sel.interceptStep}k` : sel.interceptText;
    const tw = ctx.measureText(lbl).width;
    const bx = Math.max(padL + 4, padL + pw - tw - 16);
    const by = padT + 4;
    ctx.strokeStyle = pal.teal;
    ctx.globalAlpha = 0.35;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(Math.max(bx + 10, Math.min(bx + tw + 6, ix)), by + 20);
    ctx.lineTo(ix, iy - 5);
    ctx.stroke();
    ctx.globalAlpha = 1.0;

    roundedRect(ctx, bx, by, tw + 14, 20, 5);
    ctx.fillStyle = pal.tealFill;
    ctx.fill();
    ctx.fillStyle = pal.teal;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(lbl, bx + (tw + 14) / 2, by + 10);
    ctx.restore();

    document.getElementById("lossCaption").innerHTML = sel.story;
  }

  // ==========================================================================
  // Syntax Highlighting, Copy, Scroll-Spy TOC & Event Wiring
  // ==========================================================================

  function escapeHtml(s) {
    return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function highlightPython() {
    const re = /(#[^\n]*)|("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')|\b(from|import|as|def|return|or|in)\b|\b(apply_poisson_init|your_existing_rope|poisson_init_split_half_|getattr|no_grad)\b|(@torch\.no_grad)|\b(\d+(?:\.\d+)?)\b/g;
    document.querySelectorAll('code[data-lang="python"]').forEach((el) => {
      const raw = el.textContent;
      el.dataset.raw = raw.trim();
      let out = "", last = 0, m;
      re.lastIndex = 0;
      while ((m = re.exec(raw)) !== null) {
        out += escapeHtml(raw.slice(last, m.index));
        const [full, cm, str, kw, fn, dec, num] = m;
        if (cm) out += `<span class="cm">${escapeHtml(cm)}</span>`;
        else if (str) out += `<span class="str">${escapeHtml(str)}</span>`;
        else if (kw || dec) out += `<span class="kw">${escapeHtml(full)}</span>`;
        else if (fn) out += `<span class="fn">${escapeHtml(fn)}</span>`;
        else if (num) out += `<span class="num">${escapeHtml(num)}</span>`;
        else out += escapeHtml(full);
        last = re.lastIndex;
      }
      out += escapeHtml(raw.slice(last));
      el.innerHTML = out;
    });
  }

  function fallbackCopy(txt, done) {
    try {
      const ta = document.createElement("textarea");
      ta.value = txt;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      if (document.execCommand("copy")) done();
      document.body.removeChild(ta);
    } catch (e) {}
  }

  function initCopyButtons() {
    document.querySelectorAll("[data-copy]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = document.getElementById(btn.getAttribute("data-copy"));
        if (!target) return;
        const txt = target.dataset.raw || target.textContent.trim();
        const orig = btn.textContent;
        const done = () => {
          btn.classList.add("copied");
          btn.textContent = "Copied";
          setTimeout(() => {
            btn.classList.remove("copied");
            btn.textContent = orig;
          }, 1600);
        };
        if (navigator.clipboard && navigator.clipboard.writeText) {
          navigator.clipboard.writeText(txt).then(done).catch(() => fallbackCopy(txt, done));
        } else {
          fallbackCopy(txt, done);
        }
      });
    });
  }

  function initScrollSpy() {
    const ids = ["sec-pathology", "sec-saddle", "sec-method", "sec-results", "sec-code", "sec-citation"];
    const links = Array.from(document.querySelectorAll("#tocList a"));
    function onScroll() {
      const atBottom = window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 24;
      let activeId = ids[0];
      if (atBottom) {
        activeId = ids[ids.length - 1];
      } else {
        const y = window.scrollY + 130;
        for (const id of ids) {
          const el = document.getElementById(id);
          if (el && el.offsetTop <= y) activeId = id;
        }
      }
      links.forEach((a) => {
        const on = a.getAttribute("href") === "#" + activeId;
        a.classList.toggle("active", on);
        if (on) a.setAttribute("aria-current", "location");
        else a.removeAttribute("aria-current");
      });
    }
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
  }

  function renderAll() {
    drawHero();
    drawStarve();
    drawKernelLab();
    drawLoss();
  }

  function boot() {
    // Theme toggle
    const syncThemeUI = () => {
      const dark = isDark();
      document.getElementById("iconSun").style.display = dark ? "block" : "none";
      document.getElementById("iconMoon").style.display = dark ? "none" : "block";
      document.getElementById("themeToggle").setAttribute("aria-pressed", dark ? "true" : "false");
    };
    syncThemeUI();
    document.getElementById("themeToggle").addEventListener("click", () => {
      const next = isDark() ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      try { localStorage.setItem("poisson-init-theme", next); } catch (e) {}
      syncThemeUI();
      renderAll();
    });

    // Hero controls
    const heroSlider = document.getElementById("heroHeadSlider");
    const heroPlayBtn = document.getElementById("heroPlayBtn");
    const stopHeroPlay = () => {
      if (state.heroTimer) {
        clearInterval(state.heroTimer);
        state.heroTimer = null;
        document.getElementById("heroPlayIcon").style.display = "block";
        document.getElementById("heroPauseIcon").style.display = "none";
        heroPlayBtn.setAttribute("aria-pressed", "false");
      }
    };
    heroSlider.addEventListener("input", (e) => {
      stopHeroPlay();
      state.heroHead = Number(e.target.value);
      drawHero();
    });
    heroPlayBtn.addEventListener("click", () => {
      if (state.heroTimer) {
        stopHeroPlay();
      } else {
        document.getElementById("heroPlayIcon").style.display = "none";
        document.getElementById("heroPauseIcon").style.display = "block";
        heroPlayBtn.setAttribute("aria-pressed", "true");
        state.heroTimer = setInterval(() => {
          state.heroHead = (state.heroHead + 1) % 16;
          heroSlider.value = String(state.heroHead);
          drawHero();
        }, 850);
      }
    });

    // Figure 1.1 controls & pointer hover/scrub
    document.querySelectorAll("[data-overlay]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.starveOverlay = btn.getAttribute("data-overlay");
        document.querySelectorAll("[data-overlay]").forEach((b) => {
          const on = b === btn;
          b.classList.toggle("active", on);
          b.setAttribute("aria-pressed", on ? "true" : "false");
        });
        drawStarve();
      });
    });
    const stCanvas = document.getElementById("starveCanvas");
    const onStarvePtr = (clientX) => {
      const rect = stCanvas.getBoundingClientRect();
      const mx = clientX - rect.left;
      const isStack = window.matchMedia("(max-width: 660px)").matches || rect.width < 580;
      const gap = isStack ? 18 : 24;
      const colW = isStack ? rect.width : (rect.width - 2 * gap) / 3;
      const localX = isStack ? mx : (mx % (colW + gap));
      const padL = 36, padR = 10;
      const pw = colW - padL - padR;
      if (localX < padL || localX > padL + pw) return;
      const b = Math.min(31, Math.max(1, Math.round(1 + ((localX - padL) / pw) * 30)));
      if (b !== state.starveHoverBlock) {
        state.starveHoverBlock = b;
        drawStarve();
      }
    };
    stCanvas.addEventListener("pointerdown", (e) => onStarvePtr(e.clientX));
    stCanvas.addEventListener("pointermove", (e) => {
      if (e.pointerType === "mouse" || e.pointerType === "touch" || e.buttons > 0) onStarvePtr(e.clientX);
    });
    stCanvas.addEventListener("pointerleave", () => {
      state.starveHoverBlock = null;
      drawStarve();
    });
    stCanvas.addEventListener("pointercancel", () => {
      state.starveHoverBlock = null;
      drawStarve();
    });
    document.addEventListener("pointerdown", (e) => {
      if (state.starveHoverBlock !== null && e.target !== stCanvas) {
        state.starveHoverBlock = null;
        drawStarve();
      }
    });

    // Figure 3.1 controls & variance bar click
    document.getElementById("kHeadSlider").addEventListener("input", (e) => {
      state.kHead = Number(e.target.value);
      drawKernelLab();
    });
    document.getElementById("kPlaneSlider").addEventListener("input", (e) => {
      state.kPlaneIdx = Number(e.target.value);
      drawKernelLab();
    });
    document.getElementById("kAlphaSlider").addEventListener("input", (e) => {
      state.kAlpha = Number(e.target.value);
      drawKernelLab();
    });
    const cBtn = document.getElementById("cauchyToggle");
    cBtn.addEventListener("click", () => {
      state.kShowCauchy = !state.kShowCauchy;
      cBtn.classList.toggle("active", state.kShowCauchy);
      cBtn.setAttribute("aria-pressed", state.kShowCauchy ? "true" : "false");
      drawKernelLab();
    });
    const vCanvas = document.getElementById("varianceCanvas");
    vCanvas.style.cursor = "pointer";
    const pickVarHead = (clientX) => {
      const rect = vCanvas.getBoundingClientRect();
      const padL = 42, padR = 12;
      const pw = rect.width - padL - padR;
      const mx = clientX - rect.left;
      if (mx < padL || mx > padL + pw) return;
      const h = Math.min(15, Math.max(0, Math.floor(((mx - padL) / pw) * 16)));
      state.kHead = h;
      document.getElementById("kHeadSlider").value = String(h);
      drawKernelLab();
    };
    vCanvas.addEventListener("pointerdown", (e) => pickVarHead(e.clientX));
    vCanvas.addEventListener("pointermove", (e) => {
      if (e.buttons > 0 || e.pointerType === "touch") pickVarHead(e.clientX);
    });

    buildMatrixDOM();
    highlightPython();
    initCopyButtons();
    initScrollSpy();
    renderAll();

    // Synchronous container ResizeObserver eliminates anamorphic canvas squishing on mobile/viewport transitions
    if (typeof ResizeObserver !== "undefined") {
      let rafId = 0;
      const ro = new ResizeObserver(() => {
        if (rafId) cancelAnimationFrame(rafId);
        rafId = requestAnimationFrame(() => {
          rafId = 0;
          renderAll();
        });
      });
      const heroViz = document.querySelector(".hero-viz");
      const proseEl = document.querySelector(".prose");
      if (heroViz) ro.observe(heroViz);
      if (proseEl) ro.observe(proseEl);
    }
    window.addEventListener("resize", () => {
      requestAnimationFrame(renderAll);
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
