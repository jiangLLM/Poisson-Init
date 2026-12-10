/* ==========================================================================
   Poisson-Init Interactive Research Page — Mathematical & Empirical Engine
   Matches src/poisson_init/kernel.py and src/poisson_init/math_check.py
   ========================================================================== */

(function () {
  "use strict";

  const PLANES_STEPS = [4, 8, 12, 16, 24, 32, 64];
  const SEQ_LENS = [1024, 2048, 4096];

  // State for Lab 1 (Poisson Kernel & Variance Calibration)
  const lab1 = {
    kind: "poisson",    // "poisson" | "cauchy" | "ladder" | "uniform"
    ghost: "uniform",   // "uniform" | "alt" | "none"
    view: "single",     // "single" | "fan"
    scale: "linear",    // "linear" (Local 0..16) | "log" (0..T-1)
    gammaMode: "gamma", // "gamma" | "variance"
    H: 16,
    h: 0,
    planeIdx: 3,        // P = 16
    alpha: 2.0,
    T: 4096,
    thetaBase: 10000.0,
    hoverDelta: null,
    cachedCosKey: "",
    cosTable: null,
    sinTable: null,
    thetas: null,
    lastResult: null,
    altResult: null
  };

  // Verified Paper Data for Lab 2 (5B Sparse MoE, Tables 1 & 3, Figure 5 31-block attention map)
  // attnBlocks31: 0 = inactive (<0.005 nats), 1 = active (>=0.005), 2 = strongly active (>=0.05)
  const METHODS_5B = {
    poisson: {
      name: "Poisson Init (Ours)",
      shortLabel: "Poisson",
      color: "#0f4c81",
      darkColor: "#58a6ff",
      losses: [3.8712, 3.0000, 2.8278, 2.7491, 2.7001],
      badge: "−0.0862 nats · 39% tokens saved",
      lossSub: "−0.0862 nats vs. Base",
      tokensVal: "−39% tokens",
      tokensSub: "Matches Base 20k at 12.3k",
      interceptStep: 12.3,
      interceptTargetLoss: 2.7863,
      interceptLabel: "Matches Base 20k loss at 12.3k (−39% tokens)",
      attnActive: 31,
      expActive: 31,
      attnStall: 0.3,
      expStall: 1.1,
      headsVal: "375 / 512",
      headsSub: "Scale Spearman <em>r</em> = +0.71",
      runtimeVal: "~1%",
      runtimeSub: "544 scalars / block",
      attnBlocks31: [
        1, 1,
        1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 2, 1, 1, 1,
        2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1
      ], // sum active = 31/31
      descHtml:
        "Prescribes closed-form multi-scale half-plane Poisson windows + variance-matched &gamma;<sub><em>h</em></sub><span style=\"text-decoration:overline;\"><em>W</em></span><sub><em>o</em></sub> across all 32 blocks at step 0. Uniquely activates all 31 MoE attention layers and all 31 routed-expert layers without changing FlashAttention or the loss."
    },
    poschannel: {
      name: "PosChannel (Blocks 0–19)",
      shortLabel: "PosChannel",
      color: "#0f766e",
      darkColor: "#2dd4bf",
      losses: [3.9383, 3.0293, 2.8531, 2.7747, 2.7250],
      badge: "2.7250 nats · 18/31 active attn",
      lossSub: "+0.0249 nats behind Poisson",
      tokensVal: "Poisson −13%",
      tokensSub: "Matched by Poisson at 17.4k",
      interceptStep: 17.4,
      interceptTargetLoss: 2.7250,
      interceptLabel: "Poisson matches PosChannel 20k at 17.4k (−13% tokens)",
      attnActive: 18,
      expActive: 31,
      attnStall: 5.2,
      expStall: 4.3,
      headsVal: "292 / 512",
      headsSub: "Scale Spearman <em>r</em> = +0.02",
      runtimeVal: "~1%",
      runtimeSub: "B0–19 shared vector",
      attnBlocks31: [
        0, 0,
        1, 1, 1, 1, 0, 0, 1, 2,
        1, 2, 2, 1, 2, 0, 1, 2, 2,
        0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1
      ], // 0 + 6 + 8 + 4 = 18/31
      descHtml:
        "Passes a fixed token-shared random vector through existing projections in Blocks 0&ndash;19. Wakes middle Blocks 3&ndash;19, yet faster-escaping middle layers leave Blocks 1&ndash;2 dormant (69% Block-1 stalling) and starve uninitialized deep Blocks 20&ndash;31 (4/12 active)."
    },
    llal: {
      name: "LLAL (Block-1 Aux Loss)",
      shortLabel: "LLAL",
      color: "#b45309",
      darkColor: "#fbbf24",
      losses: [4.0760, 3.0422, 2.8644, 2.7844, 2.7342],
      badge: "2.7342 nats · collapses B2–10 experts",
      lossSub: "+0.0341 nats behind Poisson",
      tokensVal: "Poisson −18%",
      tokensSub: "Matched by Poisson at 16.5k",
      interceptStep: 16.5,
      interceptTargetLoss: 2.7342,
      interceptLabel: "Poisson matches LLAL 20k at 16.5k (−18% tokens)",
      attnActive: 16,
      expActive: 22,
      attnStall: 10.4,
      expStall: 0.1,
      headsVal: "289 / 512",
      headsSub: "30 uniform · <em>r</em> = +0.01",
      runtimeVal: "+4.8%",
      runtimeSub: "During 0–4k aux phase",
      attnBlocks31: [
        2, 2,
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 2, 0, 0, 1, 0, 0, 0, 1,
        2, 1, 1, 0, 2, 2, 1, 1, 1, 2, 1, 2
      ], // 2 + 0 + 3 + 11 = 16/31
      descHtml:
        "Attaches a linearly annealed (0&rarr;4k) LM head loss after Block 1. Clears global stalling to 0.1%, but crowds expert utility onto Block 1 (&Delta;&#8466; = 0.38 nats) and attention onto Blocks 1&ndash;2 while collapsing Blocks 2&ndash;10 expert utility, dropping active expert layers from 28 to 22."
    },
    shortconv: {
      name: "ShortConv (Blocks 1–19, k=3)",
      shortLabel: "ShortConv",
      color: "#7c3aed",
      darkColor: "#c084fc",
      losses: [4.1177, 3.0685, 2.8819, 2.8018, 2.7526],
      badge: "2.7526 nats · bypasses attention",
      lossSub: "+0.0525 nats behind Poisson",
      tokensVal: "Poisson −26%",
      tokensSub: "Matched by Poisson at 14.7k",
      interceptStep: 14.7,
      interceptTargetLoss: 2.7526,
      interceptLabel: "Poisson matches ShortConv 20k at 14.7k (−26% tokens)",
      attnActive: 15,
      expActive: 31,
      attnStall: 18.7,
      expStall: 3.2,
      headsVal: "227 / 512",
      headsSub: "Scale Spearman <em>r</em> = &minus;0.03",
      runtimeVal: "+3.6%",
      runtimeSub: "Throughout training",
      attnBlocks31: [
        0, 0,
        0, 0, 0, 0, 0, 1, 0, 1,
        0, 0, 0, 0, 1, 0, 0, 0, 1,
        2, 1, 2, 0, 1, 2, 1, 2, 2, 2, 1, 2
      ], // 0 + 2 + 2 + 11 = 15/31
      descHtml:
        "Mixes 3 preceding tokens via a residual depthwise causal convolution before MoE routing in Blocks 1&ndash;19. Supplies local 3-gram features to experts (31/31 active), yet bypasses upstream attention (15/31 active, 18.7% stalled) and adds permanent architectural overhead."
    },
    base: {
      name: "Base (Standard Bias-Free RoPE)",
      shortLabel: "Base",
      color: "#64748b",
      darkColor: "#94a3b8",
      losses: [4.0916, 3.0820, 2.9070, 2.8336, 2.7863],
      badge: "2.7863 nats · 45.6% experts stalled",
      lossSub: "Reference baseline",
      tokensVal: "Baseline",
      tokensSub: "Poisson saves 39% (12.3k)",
      interceptStep: 12.3,
      interceptTargetLoss: 2.7863,
      interceptLabel: "Poisson reaches Base 20k loss at step 12.3k (−39% tokens)",
      attnActive: 14,
      expActive: 28,
      attnStall: 25.0,
      expStall: 45.6,
      headsVal: "220 / 512",
      headsSub: "Scale Spearman <em>r</em> = &minus;0.02",
      runtimeVal: "0%",
      runtimeSub: "Reference step time",
      attnBlocks31: [
        0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 1, 0, 1, 0, 1,
        2, 1, 1, 0, 2, 2, 1, 2, 2, 2, 2, 2
      ], // 0 + 0 + 3 + 11 = 14/31
      descHtml:
        "Standard pretraining with bias-free rotary attention under AdamW (&epsilon; = 10<sup>&minus;8</sup>). Deeper layers escape the (0, 0) positional saddle first, leaving shallow attention B1&ndash;19 largely inactive (14/31 active) and 45.6% of routed-expert parameters stalled (89.2% in Block 1)."
    }
  };

  const CHECKPOINT_STEPS = [1, 5, 10, 15, 20];
  let selectedMethod = "poisson";
  let hoverStepIdx = null;
  let lossZoomMode = "zoom"; // "zoom" (5k-20k) | "full" (1k-20k)

  // ==========================================================================
  // Cross-Browser Helpers (Theme, Rounded Rect Path, Subscript Canvas Text)
  // ==========================================================================

  function isDark() {
    return document.documentElement.getAttribute("data-theme") === "dark";
  }

  function updateThemeIcons() {
    const dark = isDark();
    const moon = document.getElementById("iconMoon");
    const sun = document.getElementById("iconSun");
    const btn = document.getElementById("themeToggle");
    if (moon && sun) {
      moon.style.display = dark ? "none" : "block";
      sun.style.display = dark ? "block" : "none";
    }
    if (btn) btn.setAttribute("aria-pressed", dark ? "true" : "false");
  }

  function initThemeToggle() {
    updateThemeIcons();
    const btn = document.getElementById("themeToggle");
    if (!btn) return;
    btn.addEventListener("click", function () {
      const next = isDark() ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      try {
        localStorage.setItem("poisson-init-theme", next);
      } catch (e) {}
      updateThemeIcons();
      renderLab1();
      renderLossChart();
    });
  }

  function roundedRectPath(ctx, x, y, w, h, radii) {
    let tl = 0, tr = 0, br = 0, bl = 0;
    if (typeof radii === "number") {
      tl = tr = br = bl = radii;
    } else if (Array.isArray(radii)) {
      tl = radii[0] || 0;
      tr = radii[1] || 0;
      br = radii[2] || 0;
      bl = radii[3] || 0;
    }
    const maxR = Math.min(w / 2, h / 2);
    tl = Math.min(tl, maxR);
    tr = Math.min(tr, maxR);
    br = Math.min(br, maxR);
    bl = Math.min(bl, maxR);

    ctx.beginPath();
    ctx.moveTo(x + tl, y);
    ctx.lineTo(x + w - tr, y);
    ctx.arcTo(x + w, y, x + w, y + tr, tr);
    ctx.lineTo(x + w, y + h - br);
    ctx.arcTo(x + w, y + h, x + w - br, y + h, br);
    ctx.lineTo(x + bl, y + h);
    ctx.arcTo(x, y + h, x, y + h - bl, bl);
    ctx.lineTo(x, y + tl);
    ctx.arcTo(x, y, x + tl, y, tl);
    ctx.closePath();
  }

  // Draws "τ" + true lowered subscript index + " = val" without relying on missing Unicode ₕ glyph
  function drawTauLabel(ctx, hIdx, valStr, x, y, alignRight, color) {
    ctx.save();
    ctx.fillStyle = color;
    ctx.textBaseline = "alphabetic";
    const mainFont = "600 11px JetBrains Mono, monospace";
    const subFont = "600 8.5px JetBrains Mono, monospace";

    ctx.font = mainFont;
    const wTau = ctx.measureText("τ").width;
    const eqText = " = " + valStr;
    const wEq = ctx.measureText(eqText).width;
    ctx.font = subFont;
    const subText = String(hIdx);
    const wSub = ctx.measureText(subText).width;

    const totalW = wTau + wSub + wEq;
    const startX = alignRight ? x - totalW : x;

    ctx.textAlign = "left";
    ctx.font = mainFont;
    ctx.fillText("τ", startX, y);
    ctx.font = subFont;
    ctx.fillText(subText, startX + wTau + 0.5, y + 3);
    ctx.font = mainFont;
    ctx.fillText(eqText, startX + wTau + wSub + 0.5, y);
    ctx.restore();
  }

  // Choose clean 4-interval human Y-axis max (e.g., 0.60 -> 0.00, 0.15, 0.30, 0.45, 0.60)
  function niceCeil4(rawMax) {
    if (rawMax <= 0) return 0.20;
    const targetStep = (rawMax * 1.08) / 4;
    const exp = Math.floor(Math.log10(targetStep));
    const base = Math.pow(10, exp);
    const frac = targetStep / base;
    const niceSteps = [1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10];
    let step = 10 * base;
    for (const ns of niceSteps) {
      if (ns >= frac - 1e-9) {
        step = ns * base;
        break;
      }
    }
    return step * 4;
  }

  function syncAriaPressed(containerSelector, activePredicate) {
    document.querySelectorAll(containerSelector).forEach((btn) => {
      const on = activePredicate(btn);
      btn.classList.toggle("active", on);
      btn.setAttribute("aria-pressed", on ? "true" : "false");
    });
  }

  // ==========================================================================
  // Mathematical Engine (IEEE Float64 matching src/poisson_init/kernel.py)
  // ==========================================================================

  function ensureTrigTables(P, T, thetaBase) {
    const key = P + "_" + T + "_" + thetaBase;
    if (lab1.cachedCosKey === key && lab1.cosTable) return;
    const thetas = new Float64Array(P);
    for (let f = 0; f < P; f++) {
      thetas[f] = Math.pow(thetaBase, -f / P);
    }
    const cosT = new Float64Array(P * T);
    const sinT = new Float64Array(P * T);
    for (let f = 0; f < P; f++) {
      const th = thetas[f];
      const base = f * T;
      for (let d = 0; d < T; d++) {
        const ang = th * d;
        cosT[base + d] = Math.cos(ang);
        sinT[base + d] = Math.sin(ang);
      }
    }
    lab1.thetas = thetas;
    lab1.cosTable = cosT;
    lab1.sinTable = sinT;
    lab1.cachedCosKey = key;
  }

  function softmaxF64(scores, len) {
    let maxS = -Infinity;
    for (let i = 0; i < len; i++) {
      if (scores[i] > maxS) maxS = scores[i];
    }
    const out = new Float64Array(len);
    let sum = 0.0;
    for (let i = 0; i < len; i++) {
      const v = Math.exp(scores[i] - maxS);
      out[i] = v;
      sum += v;
    }
    const inv = 1.0 / sum;
    for (let i = 0; i < len; i++) out[i] *= inv;
    return out;
  }

  function computeHeadDistribution(h, H, P, T, alpha, kind, thetaBase) {
    ensureTrigTables(P, T, thetaBase);
    const thetas = lab1.thetas;
    const cosT = lab1.cosTable;
    const sinT = lab1.sinTable;
    const lnRho = Math.log(thetaBase) / P;
    const tau = Math.pow(thetaBase, h / H);
    const scores = new Float64Array(T);
    const target = new Float64Array(T);

    if (kind === "uniform") {
      let tSum = 0.0;
      for (let d = 0; d < T; d++) {
        target[d] = 1.0 / (tau * tau + d * d);
        tSum += target[d];
      }
      for (let d = 0; d < T; d++) target[d] /= tSum;
    } else if (kind === "poisson") {
      const scale = alpha * lnRho;
      for (let f = 0; f < P; f++) {
        const wf = scale * Math.exp(-tau * thetas[f]);
        const base = f * T;
        for (let d = 0; d < T; d++) {
          scores[d] += wf * cosT[base + d];
        }
      }
      let tSum = 0.0;
      const pExp = 0.5 * alpha;
      for (let d = 0; d < T; d++) {
        const v = Math.pow(tau * tau + d * d, -pExp);
        target[d] = v;
        tSum += v;
      }
      const invT = 1.0 / tSum;
      for (let d = 0; d < T; d++) target[d] *= invT;
    } else if (kind === "cauchy") {
      const scale = alpha * lnRho;
      const betaTau = tau / Math.PI;
      for (let f = 0; f < P; f++) {
        const u = tau * thetas[f];
        const wf = scale * Math.exp(-betaTau * thetas[f]);
        const cu = Math.cos(u);
        const su = Math.sin(u);
        const base = f * T;
        for (let d = 0; d < T; d++) {
          scores[d] += wf * (cosT[base + d] * cu + sinT[base + d] * su);
        }
      }
      let tSum = 0.0;
      const pExp = 0.5 * alpha;
      for (let d = 0; d < T; d++) {
        const diff = d - tau;
        const v = Math.pow(betaTau * betaTau + diff * diff, -pExp);
        target[d] = v;
        tSum += v;
      }
      const invT = 1.0 / tSum;
      for (let d = 0; d < T; d++) target[d] *= invT;
    } else if (kind === "ladder") {
      const dQk = (H === 16 && P === 16) ? 96 : 2 * P;
      const scale = 12.0 / Math.sqrt(dQk);
      const startF = Math.floor((h * P) / H);
      for (let f = startF; f < P; f++) {
        const base = f * T;
        for (let d = 0; d < T; d++) {
          scores[d] += scale * cosT[base + d];
        }
      }
      let tSum = 0.0;
      for (let d = 0; d < T; d++) {
        const v = 1.0 / (tau * tau + d * d);
        target[d] = v;
        tSum += v;
      }
      for (let d = 0; d < T; d++) target[d] /= tSum;
    }

    const probs = softmaxF64(scores, T);
    const cdf = new Float64Array(T);
    let cum = 0.0;
    let empMedian = T - 1;
    let foundMed = false;
    let tv = 0.0;
    for (let d = 0; d < T; d++) {
      cum += probs[d];
      cdf[d] = cum;
      if (!foundMed && cum >= 0.5) {
        empMedian = d;
        foundMed = true;
      }
      tv += Math.abs(probs[d] - target[d]);
    }
    tv *= 0.5;

    const midLen = Math.floor(T / 2) + 1;
    const pMid = softmaxF64(scores, midLen);
    let sumSq = 0.0;
    for (let d = 0; d < midLen; d++) sumSq += pMid[d] * pMid[d];
    const nEff = 1.0 / sumSq;

    let harmonic = 0.0;
    for (let t = 1; t <= T; t++) harmonic += 1.0 / t;
    const nUnif = T / harmonic;
    const gamma = Math.min(1.0, Math.sqrt(nEff / nUnif));
    const varRaw = nUnif / nEff;
    const varScaled = gamma * gamma * varRaw;

    return {
      h,
      tau,
      probs,
      target,
      cdf,
      empMedian,
      tv,
      nEff,
      nUnif,
      gamma,
      varRaw,
      varScaled
    };
  }

  function setupHiDPICanvas(canvas) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(260, Math.floor(rect.width));
    const h = Math.max(120, Math.floor(rect.height));
    const targetW = Math.floor(w * dpr);
    const targetH = Math.floor(h * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function headPaletteColor(h, H, dark) {
    const u = H <= 1 ? 0 : h / (H - 1);
    if (u < 0.5) {
      const t = u * 2.0;
      const r = Math.round((dark ? 251 : 202) * (1 - t) + (dark ? 45 : 15) * t);
      const g = Math.round((dark ? 130 : 58) * (1 - t) + (dark ? 212 : 118) * t);
      const b = Math.round((dark ? 60 : 24) * (1 - t) + (dark ? 191 : 110) * t);
      return `rgb(${r},${g},${b})`;
    } else {
      const t = (u - 0.5) * 2.0;
      const r = Math.round((dark ? 45 : 15) * (1 - t) + (dark ? 110 : 24) * t);
      const g = Math.round((dark ? 212 : 118) * (1 - t) + (dark ? 165 : 76) * t);
      const b = Math.round((dark ? 191 : 110) * (1 - t) + (dark ? 255 : 165) * t);
      return `rgb(${r},${g},${b})`;
    }
  }

  // ==========================================================================
  // Render Lab 1 (Kernel Plot, Gamma/Variance Plot, 6 Readout Cards, Verdict)
  // ==========================================================================

  function renderLab1() {
    const P = PLANES_STEPS[lab1.planeIdx];
    if (lab1.h >= lab1.H) lab1.h = lab1.H - 1;
    const H = lab1.H;
    const T = lab1.T;
    const dark = isDark();

    const heads = new Array(H);
    for (let i = 0; i < H; i++) {
      heads[i] = computeHeadDistribution(i, H, P, T, lab1.alpha, lab1.kind, lab1.thetaBase);
    }
    lab1.lastResult = heads;
    const cur = heads[lab1.h];

    // Optional alternate kernel (Cauchy when viewing Poisson; Aligned Poisson otherwise)
    const altKind = lab1.kind === "poisson" ? "cauchy" : "poisson";
    lab1.altResult = computeHeadDistribution(lab1.h, H, P, T, lab1.alpha, altKind, lab1.thetaBase);

    const altGhostBtn = document.querySelector('#ghostGroup [data-ghost="alt"]');
    if (altGhostBtn) {
      altGhostBtn.disabled = lab1.view === "fan";
      altGhostBtn.style.opacity = lab1.view === "fan" ? "0.45" : "1";
    }

    const dQk = (H === 16 && P === 16) ? 96 : 2 * P;
    const lnRho = Math.log(lab1.thetaBase) / P;

    // Enable/disable alphaSlider properly when kind is ladder or uniform
    const alphaActive = lab1.kind === "poisson" || lab1.kind === "cauchy";
    const alphaSlider = document.getElementById("alphaSlider");
    const resetAlphaBtn = document.getElementById("resetAlphaBtn");
    alphaSlider.disabled = !alphaActive;
    resetAlphaBtn.disabled = !alphaActive;
    alphaSlider.style.opacity = alphaActive ? "1" : "0.45";
    resetAlphaBtn.style.opacity = alphaActive ? "1" : "0.45";

    const headSlider = document.getElementById("headSlider");
    headSlider.max = String(H - 1);
    headSlider.value = String(lab1.h);
    const tauFmt = cur.tau < 10 ? cur.tau.toFixed(2) : cur.tau < 1000 ? cur.tau.toFixed(1) : cur.tau.toFixed(0);
    document.getElementById("headVal").innerHTML = `h = ${lab1.h} (&tau;<sub>${lab1.h}</sub> = ${tauFmt})`;
    document.getElementById("planesVal").textContent = `P = ${P} (2P = ${2 * P})`;

    if (lab1.kind === "ladder") {
      const effAlpha = 12.0 / (Math.sqrt(dQk) * lnRho);
      document.getElementById("alphaVal").innerHTML = `a&sup2; = 12 fixed (&alpha; &approx; ${effAlpha.toFixed(2)})`;
    } else if (lab1.kind === "uniform") {
      document.getElementById("alphaVal").textContent = "a = 0 (bias-free)";
    } else {
      const alphaTag = Math.abs(lab1.alpha - 2.0) < 1e-6 ? " (critical)" : lab1.alpha <= 1.0 ? " (diverges)" : "";
      document.getElementById("alphaVal").innerHTML = `&alpha; = ${lab1.alpha.toFixed(2)}${alphaTag}`;
    }
    document.getElementById("seqLenBtn").textContent = `T=${T}`;

    // Readout Card 1: Scale vs Empirical Median
    document.getElementById("roScale").textContent = `${tauFmt} vs. ${cur.empMedian} tok`;
    if (lab1.kind === "poisson" && Math.abs(lab1.alpha - 2.0) < 0.03 && cur.tau < 0.5 * T) {
      document.getElementById("roScaleSub").innerHTML = `&alpha; = 2 calibrates &tau;<sub><em>h</em></sub> as median lookback`;
    } else if (cur.tau >= 0.5 * T) {
      document.getElementById("roScaleSub").innerHTML = `Smoothly truncated by context <em>T</em> = ${T}`;
    } else {
      document.getElementById("roScaleSub").innerHTML = `50% cumulative mass reached at &Delta; = ${cur.empMedian}`;
    }

    // Readout Card 2: Discretization Error / Distance to Reference Poisson
    const tvLabelEl = document.getElementById("roTVLabel");
    if (lab1.kind === "poisson" || lab1.kind === "cauchy") {
      tvLabelEl.innerHTML = `Discretization Error TV(<em>p</em><sub><em>h</em></sub>, &kappa;<sub><em>h</em></sub>)`;
      document.getElementById("roTVSub").innerHTML =
        lab1.kind === "cauchy" && lab1.h === 0 && P <= 16
          ? `High-freq RoPE cutoff smears &Delta; = 1 peak`
          : `Total-variation distance vs. continuous target`;
    } else {
      tvLabelEl.innerHTML = `Distance to Poisson Prior TV(<em>p</em><sub><em>h</em></sub>, &kappa;<sub><em>h</em></sub>)`;
      document.getElementById("roTVSub").innerHTML = `TV distance from reference Poisson &kappa;<sub><em>h</em></sub>`;
    }
    document.getElementById("roTV").textContent = `${cur.tv.toFixed(4)} (${(cur.tv * 100).toFixed(1)}%)`;

    // Readout Card 3: Effective Pooled Tokens
    document.getElementById("roNh").textContent = `${cur.nEff < 100 ? cur.nEff.toFixed(2) : cur.nEff.toFixed(1)} tok`;
    document.getElementById("roNuSub").innerHTML = `vs. uniform harmonic <em>N</em><sub>u</sub> = ${cur.nUnif.toFixed(1)}`;

    // Readout Card 4 & 5: Variance & Gamma_h
    const varLabelEl = document.getElementById("roVarLabel");
    const gammaSubEl = document.getElementById("roGammaSub");
    document.getElementById("roGamma").textContent = cur.gamma.toFixed(4);

    if (lab1.kind === "uniform") {
      varLabelEl.textContent = "Seq.-Avg. vs. Mid-Token Variance";
      document.getElementById("roVarRaw").textContent = "1.0× seq-avg";
      document.getElementById("roVarScaled").innerHTML =
        `At <em>t</em><sub>mid</sub> = ${Math.floor(T / 2) + 1}: <strong>${cur.varRaw.toFixed(2)}&times;</strong> (<em>N</em><sub>u</sub> / <em>t</em><sub>mid</sub>)`;
      gammaSubEl.innerHTML = `Unscaled standard <span style="text-decoration:overline;"><em>W</em></span><sub><em>o</em></sub> (&gamma;<sub><em>h</em></sub> = 1)`;
    } else {
      varLabelEl.textContent = cur.varRaw >= 1.0 ? "Unscaled Variance Inflation" : "Mid-Context Variance vs. Uniform";
      document.getElementById("roVarRaw").textContent = `${cur.varRaw.toFixed(1)}×`;
      document.getElementById("roVarScaled").innerHTML =
        `After &gamma;<sub><em>h</em></sub><span style="text-decoration:overline;"><em>W</em></span><sub><em>o,h</em></sub>: <strong>${cur.varScaled.toFixed(2)}&times;</strong> of uniform`;
      gammaSubEl.innerHTML =
        lab1.kind === "ladder"
          ? `Paper baseline zeroes <em>W</em><sub><em>o</em></sub> = 0 (shown: hypothetical &gamma;<sub><em>h</em></sub>)`
          : cur.gamma < 0.9999
            ? `Non-zero slice preserves step-0 gradients`
            : `Wide head (<em>N</em><sub><em>h</em></sub> &ge; <em>N</em><sub>u</sub>) left unscaled (&gamma;<sub><em>h</em></sub> = 1)`;
    }

    // Readout Card 6: Amplitude & Added Scalars
    const amp = lab1.kind === "uniform"
      ? 0.0
      : lab1.kind === "ladder"
        ? Math.sqrt(12.0)
        : Math.sqrt(lab1.alpha * Math.sqrt(dQk) * lnRho);
    const scalars = lab1.kind === "uniform" ? 0 : (H + 1) * (2 * P);
    document.getElementById("roAmp").textContent = `a = ${amp.toFixed(3)} · ${scalars}`;
    document.getElementById("roAmpSub").innerHTML =
      lab1.kind === "uniform"
        ? `Bias-free standard RoPE (0 added scalars)`
        : `(${H} + 1) &times; ${2 * P} scalars/block (<em>d</em><sub>qk</sub> = ${dQk})`;

    // Dynamic Verdict Banner (handling all edge cases cleanly)
    const verdict = document.getElementById("kernelVerdict");
    if (lab1.kind === "uniform") {
      verdict.className = "status-banner warn";
      verdict.innerHTML =
        `<strong>Bias-free RoPE saddle (<em>a</em> = 0):</strong> Every head starts at a flat 1/${T} uniform average (emp. median &Delta; = ${cur.empMedian}). Purely positional gradients vanish at (0, 0), so deeper layers escape first and starve shallow MoE blocks.`;
    } else if (lab1.kind === "ladder") {
      const cutExpr = P === H ? "<em>f</em> &ge; <em>h</em>" : `<em>f</em> &ge; &lfloor;<em>hP</em>/<em>H</em>&rfloor; (${Math.floor((lab1.h * P) / H)})`;
      verdict.className = "status-banner";
      verdict.innerHTML =
        `<strong>Frequency Ladder (hard plane cutoff ${cutExpr}, <em>a</em><sup>2</sup> = 12):</strong> Prescribes coarse low-pass windows without closed-form variance calibration; zeroing <em>W</em><sub><em>o</em></sub> = 0 in the baseline weakens early-middle Blocks 3&ndash;10 attention (0.24 vs. 0.58 nats).`;
    } else if (lab1.alpha <= 1.0) {
      verdict.className = "status-banner warn";
      verdict.innerHTML =
        `<strong>Sub-critical amplitude (&alpha; = ${lab1.alpha.toFixed(2)} &le; 1):</strong> The continuous normalizer &int;(&tau;<sup>2</sup> + &Delta;<sup>2</sup>)<sup>&minus;&alpha;/2</sup> d&Delta; diverges as <em>T</em> &rarr; &infin;! Local focus collapses into the tail (emp. median jumps to <strong>${cur.empMedian} tokens</strong> vs. &tau;<sub>${lab1.h}</sub> = ${tauFmt}).`;
    } else if (Math.abs(lab1.alpha - 2.0) > 0.12) {
      verdict.className = "status-banner";
      const dir = lab1.alpha < 2.0
        ? `More than 50% of mass leaks beyond &tau;<sub><em>h</em></sub> (emp. median ${cur.empMedian} vs. &tau;<sub>${lab1.h}</sub> = ${tauFmt})`
        : `Window contracts inside &tau;<sub><em>h</em></sub> (emp. median ${cur.empMedian} vs. &tau;<sub>${lab1.h}</sub> = ${tauFmt})`;
      verdict.innerHTML =
        `<strong>Off-critical exponent (&alpha; = ${lab1.alpha.toFixed(2)} &ne; 2):</strong> ${dir}. Only &alpha; = 2 splits half-plane mass evenly at &tau;<sub><em>h</em></sub>.`;
    } else if (lab1.kind === "cauchy") {
      const poissonTV = lab1.altResult.tv;
      verdict.className = cur.tv > 0.15 ? "status-banner warn" : "status-banner";
      verdict.innerHTML =
        `<strong>Shifted Cauchy kernel (peak at &Delta; = &tau;<sub><em>h</em></sub>, &alpha; = ${lab1.alpha.toFixed(2)}):</strong> On <em>P</em> = ${P} rotary planes at head <em>h</em> = ${lab1.h}, shifting the peak off &Delta; = 0 incurs <strong>TV = ${(cur.tv * 100).toFixed(1)}%</strong> truncation smearing (vs. <strong>${(poissonTV * 100).toFixed(1)}%</strong> for aligned Poisson at the same <em>h</em>, <em>P</em>), while matching 6k validation loss (2.9382 vs. 2.9394).`;
    } else {
      verdict.className = "status-banner good";
      const varClause = cur.varRaw > 1.005
        ? `and &gamma;<sub>${lab1.h}</sub> = ${cur.gamma.toFixed(3)} neutralizing the ${cur.varRaw.toFixed(1)}&times; variance spike.`
        : `and wide pooling (<em>N</em><sub><em>h</em></sub> &ge; <em>N</em><sub>u</sub>) leaving <span style="text-decoration:overline;"><em>W</em></span><sub><em>o,h</em></sub> unscaled (&gamma;<sub>${lab1.h}</sub> = 1).`;
      const truncClause = cur.tau >= 0.5 * T
        ? `smoothly truncated at <em>T</em> = ${T} (emp. median ${cur.empMedian} tok)`
        : `median lookback calibrated to &tau;<sub>${lab1.h}</sub> = ${tauFmt}`;
      verdict.innerHTML =
        `<strong>Critical Poisson calibration (&alpha; = ${lab1.alpha.toFixed(2)}, <em>P</em> = ${P}):</strong> Realizes &kappa;<sub><em>h</em></sub>(&Delta;) &prop; &tau;<sub><em>h</em></sub> / (&tau;<sub><em>h</em></sub><sup>2</sup> + &Delta;<sup>2</sup>) with <strong>TV = ${(cur.tv * 100).toFixed(1)}%</strong>, ${truncClause}, ${varClause}`;
    }

    drawKernelCanvas(heads, cur, dark);
    drawGammaCanvas(heads, dark);
  }

  function drawKernelCanvas(heads, cur, dark) {
    const canvas = document.getElementById("kernelCanvas");
    if (!canvas) return;
    const { ctx, w, h } = setupHiDPICanvas(canvas);
    ctx.clearRect(0, 0, w, h);

    const padL = 56;
    const padR = 20;
    const padT = 26;
    const padB = 38;
    const pw = w - padL - padR;
    const ph = h - padT - padB;

    const gridColor = dark ? "rgba(148,163,184,0.14)" : "rgba(15,23,42,0.08)";
    const axisColor = dark ? "#94a3b8" : "#556070";
    const primaryColor = dark ? "#58a6ff" : "#0f4c81";
    const targetColor = dark ? "#fb923c" : "#c2410c";
    const medColor = dark ? "#2dd4bf" : "#0f766e";
    const ghostColor = dark ? "#c084fc" : "#7c3aed";

    const T = lab1.T;
    const isLinear = lab1.scale === "linear";
    const maxDelta = isLinear ? Math.min(16, T - 1) : T - 1;
    const logDenom = Math.log(1 + maxDelta);

    function xOfDelta(d) {
      if (isLinear) return padL + (d / maxDelta) * pw;
      return padL + (Math.log(1 + d) / logDenom) * pw;
    }

    const titleEl = document.getElementById("kernelPlotTitle");
    const legendEl = document.getElementById("kernelLegend");
    const P = PLANES_STEPS[lab1.planeIdx];
    const tauFmt = cur.tau < 10 ? cur.tau.toFixed(2) : cur.tau < 1000 ? cur.tau.toFixed(1) : cur.tau.toFixed(0);

    if (lab1.view === "fan") {
      titleEl.innerHTML = `All ${lab1.H} Heads: Step-0 Cumulative Lookback Mass <em>F</em><sub><em>h</em></sub>(&Delta;) = &Sigma;<sub><em>d</em>&le;&Delta;</sub> <em>p</em><sub><em>h</em></sub>(<em>d</em>)`;
      const c0 = headPaletteColor(0, heads.length, dark);
      const cM = headPaletteColor(Math.floor(heads.length / 2), heads.length, dark);
      const cL = headPaletteColor(heads.length - 1, heads.length, dark);
      legendEl.innerHTML =
        `<span class="legend-item"><span class="legend-swatch" style="background:${c0};"></span><span class="legend-text">Local <em>h</em>=0</span></span>` +
        `<span class="legend-item"><span class="legend-swatch" style="background:${cM};"></span><span class="legend-text">Mid-range</span></span>` +
        `<span class="legend-item"><span class="legend-swatch" style="background:${cL};"></span><span class="legend-text">Global <em>h</em>=${lab1.H - 1}</span></span>` +
        `<span class="legend-item" style="color:${medColor};"><span class="legend-swatch dashed"></span><span class="legend-text">50% Median (&tau;<sub><em>h</em></sub> ring)</span></span>`;

      ctx.font = "600 10.5px Inter, sans-serif";
      ctx.fillStyle = axisColor;
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.fillText("Cumulative mass", padL, 5);

      ctx.font = "500 11px JetBrains Mono, monospace";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      for (let i = 0; i <= 4; i++) {
        const val = i * 0.25;
        const y = padT + ph * (1 - val);
        ctx.strokeStyle = i === 2 ? (dark ? "rgba(45,212,191,0.45)" : "rgba(15,118,110,0.4)") : gridColor;
        ctx.lineWidth = i === 2 ? 1.4 : 1;
        ctx.setLineDash(i === 2 ? [5, 4] : []);
        ctx.beginPath();
        ctx.moveTo(padL, y);
        ctx.lineTo(padL + pw, y);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillText((val * 100).toFixed(0) + "%", padL - 8, y);
      }

      // Optional 1/T uniform CDF ghost curve
      if (lab1.ghost === "uniform" && lab1.kind !== "uniform") {
        ctx.save();
        ctx.strokeStyle = axisColor;
        ctx.globalAlpha = 0.55;
        ctx.lineWidth = 1.6;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        for (let d = 0; d <= maxDelta; d++) {
          const px = xOfDelta(d);
          const py = padT + ph * (1 - (d + 1) / T);
          if (d === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
        ctx.restore();
      }

      for (let idx = 0; idx < heads.length; idx++) {
        const hd = heads[idx];
        const isSel = idx === lab1.h;
        const col = headPaletteColor(idx, heads.length, dark);
        ctx.strokeStyle = col;
        ctx.globalAlpha = isSel ? 1.0 : 0.42;
        ctx.lineWidth = isSel ? 3.0 : 1.6;
        ctx.beginPath();
        let lastPx = -999;
        for (let d = 0; d <= maxDelta; d++) {
          const px = xOfDelta(d);
          if (!isLinear && d > 0 && d < maxDelta && px - lastPx < 1.1) continue;
          const py = padT + ph * (1 - hd.cdf[d]);
          if (d === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
          lastPx = px;
        }
        ctx.stroke();

        // Hollow target ring at (tau_h, 50%) + solid dot on actual curve F_h(round(tau_h))
        if (isSel && lab1.kind !== "uniform" && hd.tau <= maxDelta) {
          const tx = xOfDelta(hd.tau);
          const ty50 = padT + ph * 0.5;
          ctx.globalAlpha = 1.0;
          ctx.strokeStyle = medColor;
          ctx.lineWidth = 2.0;
          ctx.beginPath();
          ctx.arc(tx, ty50, 5.2, 0, Math.PI * 2);
          ctx.stroke();

          const dRound = Math.min(maxDelta, Math.round(hd.tau));
          const cy = padT + ph * (1 - hd.cdf[dRound]);
          ctx.fillStyle = col;
          ctx.beginPath();
          ctx.arc(xOfDelta(dRound), cy, 4.0, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      ctx.globalAlpha = 1.0;
    } else {
      // Single-head probability weight view
      const targetWord = (lab1.kind === "poisson" || lab1.kind === "cauchy") ? "Continuous target" : "Reference Poisson";
      titleEl.innerHTML =
        `Head <em>h</em> = ${lab1.h} (&tau;<sub>${lab1.h}</sub> = ${tauFmt}): Step-0 Weight <em>p</em><sub><em>h</em></sub>(&Delta;) vs. &kappa;<sub><em>h</em></sub>(&Delta;)`;

      const altName = lab1.kind === "poisson" ? "Shifted Cauchy" : "Aligned Poisson";
      let legHtml =
        `<span class="legend-item"><span class="legend-swatch" style="background:${primaryColor};"></span><span class="legend-text">${lab1.kind === "uniform" ? `Uniform 1/${T}` : `Realized <em>P</em>=${P} RoPE <em>p</em><sub><em>h</em></sub>(&Delta;)`}</span></span>` +
        `<span class="legend-item" style="color:${targetColor};"><span class="legend-swatch dashed"></span><span class="legend-text">${targetWord} &kappa;<sub><em>h</em></sub>(&Delta;)</span></span>`;
      if (lab1.ghost === "alt") {
        legHtml += `<span class="legend-item" style="color:${ghostColor};"><span class="legend-swatch" style="background:${ghostColor};"></span><span class="legend-text">${altName} (TV ${(lab1.altResult.tv * 100).toFixed(0)}%)</span></span>`;
      } else if (lab1.ghost === "uniform" && lab1.kind !== "uniform") {
        legHtml += `<span class="legend-item" style="color:${axisColor};"><span class="legend-swatch dashed"></span><span class="legend-text">Bias-free 1/<em>T</em></span></span>`;
      }
      legendEl.innerHTML = legHtml;

      let rawMax = 0;
      for (let d = 0; d <= maxDelta; d++) {
        if (cur.probs[d] > rawMax) rawMax = cur.probs[d];
        if (cur.target[d] > rawMax) rawMax = cur.target[d];
        if (lab1.ghost === "alt" && lab1.altResult) {
          if (lab1.altResult.probs[d] > rawMax) rawMax = lab1.altResult.probs[d];
        }
      }
      const yMax = niceCeil4(Math.max(rawMax, 1e-5));

      ctx.font = "600 10.5px Inter, sans-serif";
      ctx.fillStyle = axisColor;
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.fillText("Step-0 attention weight", padL, 5);

      // Nice rounded Horizontal Y grid
      ctx.font = "500 11px JetBrains Mono, monospace";
      ctx.fillStyle = axisColor;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      for (let i = 0; i <= 4; i++) {
        const frac = i / 4;
        const val = yMax * frac;
        const y = padT + ph * (1 - frac);
        ctx.strokeStyle = gridColor;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(padL, y);
        ctx.lineTo(padL + pw, y);
        ctx.stroke();
        const lbl = yMax >= 0.08 ? val.toFixed(2) : yMax >= 0.008 ? val.toFixed(3) : val.toExponential(1);
        ctx.fillText(lbl, padL - 8, y);
      }

      // Vertical marker at tau_h
      if (cur.tau <= maxDelta) {
        const tx = xOfDelta(cur.tau);
        ctx.save();
        ctx.strokeStyle = medColor;
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(tx, padT);
        ctx.lineTo(tx, padT + ph);
        ctx.stroke();
        ctx.restore();
        const alignRight = tx > padL + pw - 86;
        drawTauLabel(ctx, lab1.h, tauFmt, tx + (alignRight ? -6 : 6), padT + 12, alignRight, medColor);
      }

      // Ghost reference overlay: 1/T uniform or Alternate (Poisson <-> Cauchy)
      if (lab1.ghost === "uniform" && lab1.kind !== "uniform") {
        const uy = padT + ph * (1 - (1.0 / T) / yMax);
        ctx.save();
        ctx.strokeStyle = axisColor;
        ctx.globalAlpha = 0.65;
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(padL, uy);
        ctx.lineTo(padL + pw, uy);
        ctx.stroke();
        ctx.restore();
      } else if (lab1.ghost === "alt" && lab1.altResult) {
        ctx.save();
        ctx.strokeStyle = ghostColor;
        ctx.globalAlpha = 0.85;
        ctx.lineWidth = 2.1;
        ctx.beginPath();
        let lastPx = -999;
        for (let d = 0; d <= maxDelta; d++) {
          const px = xOfDelta(d);
          if (!isLinear && d > 0 && d < maxDelta && px - lastPx < 1.0) continue;
          const py = padT + ph * (1 - lab1.altResult.probs[d] / yMax);
          if (d === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
          lastPx = px;
        }
        ctx.stroke();
        const dotCap = Math.min(16, maxDelta);
        for (let d = 0; d <= dotCap; d++) {
          const px = xOfDelta(d);
          const py = padT + ph * (1 - lab1.altResult.probs[d] / yMax);
          ctx.fillStyle = ghostColor;
          ctx.beginPath();
          ctx.arc(px, py, 2.8, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.restore();
      }

      // Shaded area under realized p_h(Delta)
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(xOfDelta(0), padT + ph);
      let lastPx = -999;
      for (let d = 0; d <= maxDelta; d++) {
        const px = xOfDelta(d);
        if (!isLinear && d > 0 && d < maxDelta && px - lastPx < 1.0) continue;
        const py = padT + ph * (1 - cur.probs[d] / yMax);
        ctx.lineTo(px, py);
        lastPx = px;
      }
      ctx.lineTo(xOfDelta(maxDelta), padT + ph);
      ctx.closePath();
      ctx.fillStyle = dark ? "rgba(88,166,255,0.14)" : "rgba(15,76,129,0.10)";
      ctx.fill();
      ctx.restore();

      // Continuous target kappa_h(Delta) dashed curve
      ctx.save();
      ctx.strokeStyle = targetColor;
      ctx.lineWidth = 2.1;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      lastPx = -999;
      for (let d = 0; d <= maxDelta; d++) {
        const px = xOfDelta(d);
        if (!isLinear && d > 0 && d < maxDelta && px - lastPx < 1.0) continue;
        const py = padT + ph * (1 - cur.target[d] / yMax);
        if (d === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
        lastPx = px;
      }
      ctx.stroke();
      ctx.restore();

      // Realized P-plane RoPE p_h(Delta) solid curve
      ctx.save();
      ctx.strokeStyle = primaryColor;
      ctx.lineWidth = 2.6;
      ctx.beginPath();
      lastPx = -999;
      for (let d = 0; d <= maxDelta; d++) {
        const px = xOfDelta(d);
        if (!isLinear && d > 0 && d < maxDelta && px - lastPx < 1.0) continue;
        const py = padT + ph * (1 - cur.probs[d] / yMax);
        if (d === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
        lastPx = px;
      }
      ctx.stroke();

      // Discrete integer token markers for Delta <= 16 in BOTH linear and log views
      const dotMax = Math.min(16, maxDelta);
      for (let d = 0; d <= dotMax; d++) {
        const px = xOfDelta(d);
        if (isLinear) {
          const pyT = padT + ph * (1 - cur.target[d] / yMax);
          ctx.fillStyle = targetColor;
          ctx.beginPath();
          ctx.arc(px, pyT, 2.8, 0, Math.PI * 2);
          ctx.fill();
        }
        const pyP = padT + ph * (1 - cur.probs[d] / yMax);
        ctx.fillStyle = primaryColor;
        ctx.beginPath();
        ctx.arc(px, pyP, isLinear ? 3.7 : 3.0, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();

      if (lab1.hoverDelta !== null && lab1.hoverDelta >= 0 && lab1.hoverDelta <= maxDelta) {
        const hd = lab1.hoverDelta;
        const hx = xOfDelta(hd);
        const hy = padT + ph * (1 - cur.probs[hd] / yMax);
        ctx.save();
        ctx.strokeStyle = dark ? "rgba(241,245,249,0.35)" : "rgba(15,23,42,0.28)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(hx, padT);
        ctx.lineTo(hx, padT + ph);
        ctx.stroke();
        ctx.fillStyle = primaryColor;
        ctx.beginPath();
        ctx.arc(hx, hy, 5, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }
    }

    // X-Axis ticks (responsive spacing so mobile ticks never collide)
    ctx.fillStyle = axisColor;
    ctx.font = "500 11px JetBrains Mono, monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    const ticks = isLinear
      ? (w < 430 ? [0, 2, 4, 8, 12, 16] : [0, 1, 2, 4, 6, 8, 10, 12, 14, 16]).filter((t) => t <= maxDelta)
      : (w < 430 ? [0, 1, 3, 10, 30, 100, 500, T - 1] : [0, 1, 3, 10, 30, 100, 300, 1000, T - 1]).filter((t) => t <= maxDelta);

    for (const tk of ticks) {
      const tx = xOfDelta(tk);
      ctx.strokeStyle = gridColor;
      ctx.beginPath();
      ctx.moveTo(tx, padT + ph);
      ctx.lineTo(tx, padT + ph + 5);
      ctx.stroke();
      ctx.fillText(String(tk), tx, padT + ph + 7);
    }
    ctx.font = "500 11.5px Inter, sans-serif";
    const xLabel = w < 480
      ? (isLinear ? "Lookback Δ (tokens)" : "Lookback Δ (log-spaced tokens)")
      : (isLinear ? "Lookback distance Δ (tokens before query)" : "Lookback distance Δ (log-spaced tokens, 0 = current token)");
    ctx.fillText(xLabel, padL + pw / 2, h - 13);
  }

  function drawGammaCanvas(heads, dark) {
    const canvas = document.getElementById("gammaCanvas");
    if (!canvas) return;
    const { ctx, w, h } = setupHiDPICanvas(canvas);
    ctx.clearRect(0, 0, w, h);

    const padL = 56;
    const padR = 20;
    const padT = 22;
    const padB = 30;
    const pw = w - padL - padR;
    const ph = h - padT - padB;
    const H = heads.length;

    const gridColor = dark ? "rgba(148,163,184,0.14)" : "rgba(15,23,42,0.08)";
    const axisColor = dark ? "#94a3b8" : "#556070";
    const slotW = pw / H;
    const barW = Math.max(5, Math.min(28, slotW * 0.66));
    const labelStride = slotW >= 24 ? 1 : slotW >= 13 ? 2 : 4;

    const titleEl = document.getElementById("gammaPlotTitle");
    if (lab1.gammaMode === "variance") {
      const peakVar = heads[0].varRaw;
      const peakTag = peakVar >= 1.5 ? `(up to ${Math.round(peakVar)}&times;)` : `(${peakVar.toFixed(2)}&times; at <em>t</em><sub>mid</sub>)`;
      titleEl.innerHTML =
        `Step-0 Residual Write Variance vs. Uniform: <span style="color:var(--rust);">Unscaled ${peakTag}</span> vs. <span style="color:var(--good);">1.0&times; Matched</span>`;

      // Log10 scale from 0.1x (-0.8) to ~316x (2.50)
      const logMin = -0.8;
      const logMax = 2.50;
      const yOfLog = (lv) => padT + ph * (1 - (lv - logMin) / (logMax - logMin));

      ctx.font = "500 10.5px JetBrains Mono, monospace";
      ctx.fillStyle = axisColor;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      for (const tv of [1, 10, 100]) {
        const py = yOfLog(Math.log10(tv));
        ctx.strokeStyle = tv === 1 ? (dark ? "rgba(74,222,128,0.55)" : "rgba(22,101,52,0.5)") : gridColor;
        ctx.lineWidth = tv === 1 ? 1.5 : 1;
        ctx.setLineDash(tv === 1 ? [5, 4] : []);
        ctx.beginPath();
        ctx.moveTo(padL, py);
        ctx.lineTo(padL + pw, py);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillText(tv + "×", padL - 8, py);
      }

      const baseLineY = padT + ph;
      for (let i = 0; i < H; i++) {
        const vr = Math.max(0.16, heads[i].varRaw);
        const py = yOfLog(Math.log10(vr));
        const cx = padL + (i + 0.5) * slotW;
        const bx = cx - barW / 2;
        const bh = Math.max(2, baseLineY - py);
        const isSel = i === lab1.h;

        ctx.fillStyle = vr > 1.05 ? (dark ? "#fb923c" : "#c2410c") : headPaletteColor(i, H, dark);
        ctx.globalAlpha = isSel ? 0.98 : 0.52;
        roundedRectPath(ctx, bx, baseLineY - bh, barW, bh, [4, 4, 0, 0]);
        ctx.fill();
        if (isSel) {
          ctx.strokeStyle = dark ? "#ffffff" : "#111827";
          ctx.lineWidth = 1.6;
          ctx.stroke();
        }
        ctx.globalAlpha = 1.0;

        // Green dot showing rescaled variance (1.0x for sharp heads)
        const pyScaled = yOfLog(Math.log10(Math.max(0.16, heads[i].varScaled)));
        ctx.fillStyle = dark ? "#4ade80" : "#166534";
        ctx.beginPath();
        ctx.arc(cx, pyScaled, isSel ? 3.8 : 2.6, 0, Math.PI * 2);
        ctx.fill();

        if (i % labelStride === 0) {
          ctx.fillStyle = isSel ? (dark ? "#ffffff" : "#111827") : axisColor;
          ctx.font = isSel ? "700 10.5px JetBrains Mono, monospace" : "500 10px JetBrains Mono, monospace";
          ctx.textAlign = "center";
          ctx.textBaseline = "top";
          ctx.fillText("h" + i, cx, baseLineY + 6);
        }
      }

      // Active head summary callout top-right
      const selV = heads[lab1.h];
      ctx.font = "600 10.5px JetBrains Mono, monospace";
      ctx.fillStyle = dark ? "#f1f5f9" : "#111827";
      ctx.textAlign = "right";
      ctx.textBaseline = "top";
      ctx.fillText(`h${lab1.h}: ${selV.varRaw.toFixed(1)}× raw → ${selV.varScaled.toFixed(2)}× scaled`, padL + pw, 3);
      return;
    }

    titleEl.innerHTML =
      `Per-Head Output Rescaling &gamma;<sub><em>h</em></sub> = min(1, &radic;(<em>N</em><sub><em>h</em></sub> / <em>N</em><sub>u</sub>)) <span style="font-weight:400;color:var(--muted);">(click or drag bars to select head)</span>`;

    ctx.font = "500 10.5px JetBrains Mono, monospace";
    ctx.fillStyle = axisColor;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const val of [0, 0.5, 1.0]) {
      const y = padT + ph * (1 - val);
      ctx.strokeStyle = gridColor;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + pw, y);
      ctx.stroke();
      ctx.fillText(val.toFixed(1), padL - 8, y);
    }

    for (let i = 0; i < H; i++) {
      const g = heads[i].gamma;
      const cx = padL + (i + 0.5) * slotW;
      const bh = Math.max(2, g * ph);
      const bx = cx - barW / 2;
      const by = padT + ph - bh;
      const isSel = i === lab1.h;

      ctx.fillStyle = headPaletteColor(i, H, dark);
      ctx.globalAlpha = isSel ? 1.0 : 0.55;
      roundedRectPath(ctx, bx, by, barW, bh, [4, 4, 0, 0]);
      ctx.fill();

      if (isSel) {
        ctx.strokeStyle = dark ? "#ffffff" : "#111827";
        ctx.lineWidth = 1.6;
        ctx.stroke();
      }
      ctx.globalAlpha = 1.0;

      if (i % labelStride === 0) {
        ctx.fillStyle = isSel ? (dark ? "#ffffff" : "#111827") : axisColor;
        ctx.font = isSel ? "700 10.5px JetBrains Mono, monospace" : "500 10px JetBrains Mono, monospace";
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        ctx.fillText("h" + i, cx, padT + ph + 6);
      }
    }

    // Selected bar readout label in top margin
    ctx.font = "600 10.5px JetBrains Mono, monospace";
    ctx.fillStyle = dark ? "#f1f5f9" : "#111827";
    ctx.textAlign = "right";
    ctx.textBaseline = "top";
    ctx.fillText(`Selected h${lab1.h}: γ = ${heads[lab1.h].gamma.toFixed(4)}`, padL + pw, 3);
  }

  // ==========================================================================
  // Lab 1 Events & Pointer/Touch Scrubbing
  // ==========================================================================

  function applyPreset(name) {
    syncAriaPressed("[data-preset]", (b) => b.getAttribute("data-preset") === name);
    if (name === "default") {
      lab1.kind = "poisson";
      lab1.ghost = "uniform";
      lab1.view = "single";
      lab1.scale = "linear";
      lab1.H = 16;
      lab1.h = 0;
      lab1.planeIdx = 3;
      lab1.alpha = 2.0;
      lab1.T = 4096;
      lab1.thetaBase = 10000.0;
    } else if (name === "cauchy") {
      lab1.kind = "cauchy";
      lab1.ghost = "alt"; // Show Aligned Poisson simultaneously!
      lab1.view = "single";
      lab1.scale = "linear";
      lab1.H = 16;
      lab1.h = 0;
      lab1.planeIdx = 3;
      lab1.alpha = 2.0;
      lab1.T = 4096;
      lab1.thetaBase = 10000.0;
    } else if (name === "subcritical") {
      lab1.kind = "poisson";
      lab1.ghost = "uniform";
      lab1.view = "fan";
      lab1.scale = "log";
      lab1.H = 16;
      lab1.h = 4;
      lab1.planeIdx = 3;
      lab1.alpha = 0.80;
      lab1.T = 4096;
      lab1.thetaBase = 10000.0;
    } else if (name === "supercritical") {
      lab1.kind = "poisson";
      lab1.ghost = "uniform";
      lab1.view = "fan";
      lab1.scale = "log";
      lab1.H = 16;
      lab1.h = 4;
      lab1.planeIdx = 3;
      lab1.alpha = 3.20;
      lab1.T = 4096;
      lab1.thetaBase = 10000.0;
    } else if (name === "fan") {
      lab1.kind = "poisson";
      lab1.ghost = "uniform";
      lab1.view = "fan";
      lab1.scale = "log";
      lab1.H = 16;
      lab1.h = 6;
      lab1.planeIdx = 3;
      lab1.alpha = 2.0;
      lab1.T = 4096;
      lab1.thetaBase = 10000.0;
    } else if (name === "coarse") {
      lab1.kind = "poisson";
      lab1.ghost = "uniform";
      lab1.view = "single";
      lab1.scale = "linear";
      lab1.H = 16;
      lab1.h = 2;
      lab1.planeIdx = 0; // P=4
      lab1.alpha = 2.0;
      lab1.T = 4096;
      lab1.thetaBase = 10000.0;
    }
    syncLab1Buttons();
    renderLab1();
  }

  function clearActivePreset() {
    syncAriaPressed("[data-preset]", () => false);
  }

  function syncLab1Buttons() {
    syncAriaPressed("#kernelKindGroup .seg-btn", (b) => b.getAttribute("data-kind") === lab1.kind);
    syncAriaPressed("#ghostGroup .seg-btn", (b) => b.getAttribute("data-ghost") === lab1.ghost);
    syncAriaPressed("#viewModeGroup .seg-btn", (b) => b.getAttribute("data-view") === lab1.view);
    syncAriaPressed("#axisScaleGroup .seg-btn", (b) => b.getAttribute("data-scale") === lab1.scale);
    syncAriaPressed("#headsCountGroup .seg-btn[data-h]", (b) => Number(b.getAttribute("data-h")) === lab1.H);
    syncAriaPressed("#thetaBaseGroup .seg-btn", (b) => Number(b.getAttribute("data-theta")) === lab1.thetaBase);
    syncAriaPressed("#gammaModeGroup [data-gmode]", (b) => b.getAttribute("data-gmode") === lab1.gammaMode);
    document.getElementById("planesSlider").value = String(lab1.planeIdx);
    document.getElementById("alphaSlider").value = lab1.alpha.toFixed(2);
    document.getElementById("headSlider").max = String(lab1.H - 1);
    document.getElementById("headSlider").value = String(lab1.h);
  }

  function initLab1Events() {
    document.querySelectorAll("[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => applyPreset(btn.getAttribute("data-preset")));
    });

    document.querySelectorAll("#kernelKindGroup .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        clearActivePreset();
        lab1.kind = btn.getAttribute("data-kind");
        syncLab1Buttons();
        renderLab1();
      });
    });

    document.querySelectorAll("#ghostGroup .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        clearActivePreset();
        lab1.ghost = btn.getAttribute("data-ghost");
        syncLab1Buttons();
        renderLab1();
      });
    });

    document.querySelectorAll("#viewModeGroup .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        clearActivePreset();
        lab1.view = btn.getAttribute("data-view");
        if (lab1.view === "fan" && lab1.scale === "linear") {
          lab1.scale = "log";
        }
        syncLab1Buttons();
        renderLab1();
      });
    });

    document.querySelectorAll("#axisScaleGroup .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        clearActivePreset();
        lab1.scale = btn.getAttribute("data-scale");
        syncLab1Buttons();
        renderLab1();
      });
    });

    document.querySelectorAll("#headsCountGroup .seg-btn[data-h]").forEach((btn) => {
      btn.addEventListener("click", () => {
        clearActivePreset();
        lab1.H = Number(btn.getAttribute("data-h"));
        if (lab1.h >= lab1.H) lab1.h = lab1.H - 1;
        syncLab1Buttons();
        renderLab1();
      });
    });

    document.querySelectorAll("#thetaBaseGroup .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        clearActivePreset();
        lab1.thetaBase = Number(btn.getAttribute("data-theta"));
        syncLab1Buttons();
        renderLab1();
      });
    });

    document.querySelectorAll("#gammaModeGroup [data-gmode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        lab1.gammaMode = btn.getAttribute("data-gmode");
        syncLab1Buttons();
        if (lab1.lastResult) drawGammaCanvas(lab1.lastResult, isDark());
      });
    });

    document.getElementById("seqLenBtn").addEventListener("click", () => {
      clearActivePreset();
      const idx = (SEQ_LENS.indexOf(lab1.T) + 1) % SEQ_LENS.length;
      lab1.T = SEQ_LENS[idx];
      renderLab1();
    });

    document.getElementById("headSlider").addEventListener("input", (e) => {
      clearActivePreset();
      lab1.h = Number(e.target.value);
      renderLab1();
    });

    document.getElementById("planesSlider").addEventListener("input", (e) => {
      clearActivePreset();
      lab1.planeIdx = Number(e.target.value);
      renderLab1();
    });

    document.getElementById("alphaSlider").addEventListener("input", (e) => {
      clearActivePreset();
      lab1.alpha = Number(e.target.value);
      renderLab1();
    });

    document.getElementById("resetAlphaBtn").addEventListener("click", () => {
      if (lab1.kind !== "poisson" && lab1.kind !== "cauchy") return;
      lab1.alpha = 2.0;
      document.getElementById("alphaSlider").value = "2.00";
      renderLab1();
    });

    // Unified Pointer (Mouse + Touch) Scrubbing on kernelCanvas
    const kCanvas = document.getElementById("kernelCanvas");
    const kTip = document.getElementById("kernelTooltip");

    function handleKernelPointer(clientX, clientY) {
      if (!lab1.lastResult) return;
      const rect = kCanvas.getBoundingClientRect();
      const mx = clientX - rect.left;
      const my = clientY - rect.top;
      const padL = 56, padR = 20;
      const pw = rect.width - padL - padR;
      if (mx < padL || mx > padL + pw) {
        lab1.hoverDelta = null;
        kTip.style.opacity = "0";
        drawKernelCanvas(lab1.lastResult, lab1.lastResult[lab1.h], isDark());
        return;
      }
      const u = Math.max(0, Math.min(1, (mx - padL) / pw));
      const isLinear = lab1.scale === "linear";
      const maxDelta = isLinear ? Math.min(16, lab1.T - 1) : lab1.T - 1;
      const delta = isLinear
        ? Math.round(u * maxDelta)
        : Math.min(maxDelta, Math.max(0, Math.round(Math.exp(u * Math.log(1 + maxDelta)) - 1)));

      lab1.hoverDelta = delta;
      const cur = lab1.lastResult[lab1.h];
      const tauFmt = cur.tau < 10 ? cur.tau.toFixed(2) : cur.tau.toFixed(1);
      kTip.innerHTML =
        `<strong>&Delta; = ${delta} tok</strong> (<em>h</em> = ${lab1.h}, &tau;<sub>${lab1.h}</sub> = ${tauFmt})<br>` +
        `RoPE <em>p</em><sub><em>h</em></sub>(&Delta;): ${(cur.probs[delta] * 100).toFixed(2)}%<br>` +
        `Target &kappa;<sub><em>h</em></sub>(&Delta;): ${(cur.target[delta] * 100).toFixed(2)}%<br>` +
        `Cumul. mass &le; &Delta;: ${(cur.cdf[delta] * 100).toFixed(1)}%`;
      const tipW = kTip.offsetWidth || 215;
      const leftPos = Math.max(8, Math.min(rect.width - tipW - 8, mx + 12));
      const topPos = Math.max(8, my - 52);
      kTip.style.left = leftPos + "px";
      kTip.style.top = topPos + "px";
      kTip.style.opacity = "1";
      drawKernelCanvas(lab1.lastResult, cur, isDark());
    }

    kCanvas.addEventListener("pointerdown", (e) => handleKernelPointer(e.clientX, e.clientY));
    kCanvas.addEventListener("pointermove", (e) => {
      if (e.pointerType === "mouse" || e.buttons > 0) {
        handleKernelPointer(e.clientX, e.clientY);
      }
    });
    kCanvas.addEventListener("pointerleave", () => {
      lab1.hoverDelta = null;
      kTip.style.opacity = "0";
      if (lab1.lastResult) drawKernelCanvas(lab1.lastResult, lab1.lastResult[lab1.h], isDark());
    });

    // Unified Pointer Click & Drag Selection on gammaCanvas
    const gCanvas = document.getElementById("gammaCanvas");
    gCanvas.style.cursor = "pointer";
    function selectGammaBar(clientX) {
      const rect = gCanvas.getBoundingClientRect();
      const mx = clientX - rect.left;
      const padL = 56, padR = 20;
      const pw = rect.width - padL - padR;
      if (mx < padL || mx > padL + pw) return;
      const clickedH = Math.min(lab1.H - 1, Math.max(0, Math.floor(((mx - padL) / pw) * lab1.H)));
      if (clickedH !== lab1.h) {
        lab1.h = clickedH;
        syncLab1Buttons();
        renderLab1();
      }
    }
    gCanvas.addEventListener("pointerdown", (e) => selectGammaBar(e.clientX));
    gCanvas.addEventListener("pointermove", (e) => {
      if (e.buttons > 0) selectGammaBar(e.clientX);
    });
  }

  // ==========================================================================
  // Lab 2: 5B Sparse MoE Explorer + 31-Block Spatial Strip
  // ==========================================================================

  function ensureBlockStripDOM() {
    const wrap = document.getElementById("blockStripCells");
    if (!wrap || wrap.children.length === 31) return;
    wrap.innerHTML = "";
    for (let b = 1; b <= 31; b++) {
      const cell = document.createElement("div");
      cell.className = "blk-cell" + (b === 3 || b === 11 || b === 20 ? " band-gap" : "");
      wrap.appendChild(cell);
    }
  }

  function updateMethodSpotlight() {
    ensureBlockStripDOM();
    const m = METHODS_5B[selectedMethod];
    document.getElementById("spotName").textContent = m.name;
    document.getElementById("spotBadge").textContent = m.badge;
    document.getElementById("spotDesc").innerHTML = m.descHtml;

    document.getElementById("spotLoss").textContent = m.losses[4].toFixed(4) + " nats";
    document.getElementById("spotLossSub").textContent = m.lossSub;
    document.getElementById("spotTokens").textContent = m.tokensVal;
    document.getElementById("spotTokensSub").textContent = m.tokensSub;
    document.getElementById("spotHeads").textContent = m.headsVal;
    document.getElementById("spotHeadsSub").innerHTML = m.headsSub;
    document.getElementById("spotRuntime").textContent = m.runtimeVal;
    document.getElementById("spotRuntimeSub").textContent = m.runtimeSub;

    document.getElementById("blockStripCount").textContent = `${m.attnActive} / 31 active`;
    const cells = document.querySelectorAll("#blockStripCells .blk-cell");
    cells.forEach((cell, idx) => {
      const st = m.attnBlocks31[idx];
      cell.classList.toggle("active", st === 1);
      cell.classList.toggle("strong", st === 2);
      const stateLabel = st === 0 ? "inactive (<0.005 nats)" : st === 2 ? "strongly active (>=0.05 nats)" : "active (>=0.005 nats)";
      cell.title = `MoE Block B${idx + 1}: ${stateLabel}`;
    });

    document.getElementById("barAttnActive").style.width = ((m.attnActive / 31) * 100).toFixed(1) + "%";
    document.getElementById("lblAttnActive").textContent = `${m.attnActive} / 31`;

    document.getElementById("barExpActive").style.width = ((m.expActive / 31) * 100).toFixed(1) + "%";
    document.getElementById("lblExpActive").textContent = `${m.expActive} / 31`;

    document.getElementById("barAttnStall").style.width = Math.min(100, m.attnStall * 2).toFixed(1) + "%";
    document.getElementById("lblAttnStall").textContent = `${m.attnStall.toFixed(1)}%`;

    document.getElementById("barExpStall").style.width = Math.min(100, m.expStall * 2).toFixed(1) + "%";
    document.getElementById("lblExpStall").textContent = `${m.expStall.toFixed(1)}%`;
  }

  function renderLossChart() {
    const canvas = document.getElementById("lossCanvas");
    if (!canvas) return;
    const { ctx, w, h } = setupHiDPICanvas(canvas);
    ctx.clearRect(0, 0, w, h);

    const dark = isDark();
    const padL = 56;
    const padR = w < 460 ? 22 : 66; // Right margin for direct end-labels on desktop
    const padT = 26;
    const padB = 38;
    const pw = w - padL - padR;
    const ph = h - padT - padB;

    const isZoom = lossZoomMode === "zoom";
    const yMin = isZoom ? 2.68 : 2.66;
    const yMax = isZoom ? 3.11 : 4.16;
    const xMin = isZoom ? 5 : 1;
    const xMax = 20;
    const startIdx = isZoom ? 1 : 0;

    function xOfStep(s) {
      return padL + ((s - xMin) / (xMax - xMin)) * pw;
    }
    function yOfLoss(val) {
      return padT + (1 - (val - yMin) / (yMax - yMin)) * ph;
    }

    const gridColor = dark ? "rgba(148,163,184,0.14)" : "rgba(15,23,42,0.08)";
    const axisColor = dark ? "#94a3b8" : "#556070";

    ctx.font = "600 10.5px Inter, sans-serif";
    ctx.fillStyle = axisColor;
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText("Val. loss (nats)", padL, 5);

    ctx.font = "500 11px JetBrains Mono, monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    const yTicks = isZoom ? [2.70, 2.80, 2.90, 3.00, 3.10] : [2.7, 3.0, 3.3, 3.6, 3.9, 4.1];
    for (const yv of yTicks) {
      const py = yOfLoss(yv);
      ctx.strokeStyle = gridColor;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, py);
      ctx.lineTo(padL + pw, py);
      ctx.stroke();
      ctx.fillText(yv.toFixed(2), padL - 8, py);
    }

    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let i = startIdx; i < CHECKPOINT_STEPS.length; i++) {
      const st = CHECKPOINT_STEPS[i];
      const px = xOfStep(st);
      ctx.strokeStyle = gridColor;
      ctx.beginPath();
      ctx.moveTo(px, padT);
      ctx.lineTo(px, padT + ph);
      ctx.stroke();
      ctx.fillText(st + "k", px, padT + ph + 7);
    }
    ctx.font = "500 11.5px Inter, sans-serif";
    ctx.fillText(
      w < 480 ? "Pretraining steps (×1,000)" : "Pretraining steps (×1,000 · 0.26M FineWeb-Edu tokens/step)",
      padL + pw / 2,
      h - 13
    );

    const order = ["base", "shortconv", "llal", "poschannel", "poisson"];
    for (const key of order) {
      const m = METHODS_5B[key];
      const isSelected = key === selectedMethod;
      const isPoisson = key === "poisson";
      const col = dark ? m.darkColor : m.color;

      ctx.save();
      ctx.strokeStyle = col;
      ctx.globalAlpha = isSelected || isPoisson ? 1.0 : 0.32;
      ctx.lineWidth = isSelected ? 3.1 : isPoisson ? 2.4 : 1.6;
      ctx.beginPath();
      for (let i = startIdx; i < CHECKPOINT_STEPS.length; i++) {
        const px = xOfStep(CHECKPOINT_STEPS[i]);
        const py = yOfLoss(m.losses[i]);
        if (i === startIdx) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      for (let i = startIdx; i < CHECKPOINT_STEPS.length; i++) {
        const px = xOfStep(CHECKPOINT_STEPS[i]);
        const py = yOfLoss(m.losses[i]);
        ctx.fillStyle = col;
        ctx.beginPath();
        ctx.arc(px, py, isSelected ? 4.4 : 3.0, 0, Math.PI * 2);
        ctx.fill();
      }

      // Direct right-margin end labels for Base, Poisson, and Selected method on desktop
      if (w >= 460 && (key === "base" || isPoisson || (isZoom && isSelected && key !== "poschannel"))) {
        ctx.globalAlpha = 1.0;
        ctx.fillStyle = col;
        ctx.font = isSelected || isPoisson ? "700 10.5px Inter, sans-serif" : "600 10px Inter, sans-serif";
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(m.shortLabel, xOfStep(20) + 7, yOfLoss(m.losses[4]));
      }
      ctx.restore();
    }

    // Token-Savings Intercept Line + Non-Overlapping Top-Right Pill Badge
    const sel = METHODS_5B[selectedMethod];
    const targetY = yOfLoss(sel.interceptTargetLoss);
    const ix = xOfStep(sel.interceptStep);
    const endX = xOfStep(20);
    const greenCol = dark ? "#4ade80" : "#166534";

    ctx.save();
    ctx.strokeStyle = greenCol;
    ctx.lineWidth = 1.8;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(ix, targetY);
    ctx.lineTo(endX, targetY);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = greenCol;
    ctx.beginPath();
    ctx.arc(ix, targetY, 4.8, 0, Math.PI * 2);
    ctx.fill();

    const badgeText = w < 460
      ? `Matches at ${sel.interceptStep}k (${sel.interceptLabel.match(/−\d+%/)?.[0] || ""} tok)`
      : sel.interceptLabel;
    ctx.font = "600 11px Inter, sans-serif";
    const tw = ctx.measureText(badgeText).width;
    const bw = Math.min(pw - 8, tw + 18);
    const bh = 24;
    const bx = Math.max(padL + 4, padL + pw - bw - 4);
    const by = padT + 4;

    ctx.strokeStyle = dark ? "rgba(74,222,128,0.38)" : "rgba(22,101,52,0.32)";
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    ctx.moveTo(Math.max(bx + 12, Math.min(bx + bw - 12, ix)), by + bh);
    ctx.lineTo(ix, targetY - 5);
    ctx.stroke();

    ctx.fillStyle = dark ? "rgba(18, 41, 31, 0.94)" : "rgba(234, 245, 238, 0.96)";
    ctx.strokeStyle = dark ? "rgba(74,222,128,0.5)" : "rgba(22,101,52,0.4)";
    ctx.lineWidth = 1.1;
    roundedRectPath(ctx, bx, by, bw, bh, 6);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = greenCol;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(badgeText, bx + bw / 2, by + bh / 2 + 0.5);
    ctx.restore();

    if (hoverStepIdx !== null && hoverStepIdx >= startIdx) {
      const hx = xOfStep(CHECKPOINT_STEPS[hoverStepIdx]);
      ctx.save();
      ctx.strokeStyle = dark ? "rgba(241,245,249,0.35)" : "rgba(15,23,42,0.28)";
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(hx, padT);
      ctx.lineTo(hx, padT + ph);
      ctx.stroke();
      ctx.restore();
    }
  }

  function initLab2Events() {
    document.querySelectorAll("#methodSelector .method-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        selectedMethod = btn.getAttribute("data-method");
        syncAriaPressed("#methodSelector .method-btn", (b) => b === btn);
        updateMethodSpotlight();
        renderLossChart();
      });
    });

    document.querySelectorAll("#lossZoomGroup [data-zoom]").forEach((btn) => {
      btn.addEventListener("click", () => {
        lossZoomMode = btn.getAttribute("data-zoom");
        syncAriaPressed("#lossZoomGroup [data-zoom]", (b) => b === btn);
        renderLossChart();
      });
    });

    const lCanvas = document.getElementById("lossCanvas");
    const lTip = document.getElementById("lossTooltip");

    function handleLossPointer(clientX, clientY) {
      const rect = lCanvas.getBoundingClientRect();
      const mx = clientX - rect.left;
      const my = clientY - rect.top;
      const padL = 56;
      const padR = rect.width < 460 ? 22 : 66;
      const pw = rect.width - padL - padR;
      if (mx < padL - 10 || mx > padL + pw + 10) {
        hoverStepIdx = null;
        lTip.style.opacity = "0";
        renderLossChart();
        return;
      }
      const isZoom = lossZoomMode === "zoom";
      const xMin = isZoom ? 5 : 1;
      const startIdx = isZoom ? 1 : 0;
      const stepEst = xMin + ((mx - padL) / pw) * (20 - xMin);
      let bestIdx = startIdx;
      let bestDist = Infinity;
      for (let i = startIdx; i < CHECKPOINT_STEPS.length; i++) {
        const d = Math.abs(CHECKPOINT_STEPS[i] - stepEst);
        if (d < bestDist) {
          bestDist = d;
          bestIdx = i;
        }
      }
      hoverStepIdx = bestIdx;
      const st = CHECKPOINT_STEPS[bestIdx];
      const pLoss = METHODS_5B.poisson.losses[bestIdx];
      const bLoss = METHODS_5B.base.losses[bestIdx];
      const sMethod = METHODS_5B[selectedMethod];
      const sLoss = sMethod.losses[bestIdx];

      let html = `<strong>Step ${st}k (${(st * 0.262).toFixed(2)}B tokens)</strong><br>`;
      html += `Poisson Init: <strong>${pLoss.toFixed(4)}</strong><br>`;
      if (selectedMethod !== "poisson") {
        html += `${sMethod.shortLabel}: ${sLoss.toFixed(4)} (&Delta; ${(pLoss - sLoss).toFixed(4)})<br>`;
      }
      if (selectedMethod !== "base") {
        html += `Base: ${bLoss.toFixed(4)} (&Delta; ${(pLoss - bLoss).toFixed(4)})`;
      }
      lTip.innerHTML = html;
      const tipW = lTip.offsetWidth || 215;
      lTip.style.left = Math.max(8, Math.min(rect.width - tipW - 8, mx + 12)) + "px";
      lTip.style.top = Math.max(8, my - 52) + "px";
      lTip.style.opacity = "1";
      renderLossChart();
    }

    lCanvas.addEventListener("pointerdown", (e) => handleLossPointer(e.clientX, e.clientY));
    lCanvas.addEventListener("pointermove", (e) => {
      if (e.pointerType === "mouse" || e.buttons > 0) {
        handleLossPointer(e.clientX, e.clientY);
      }
    });
    lCanvas.addEventListener("pointerleave", () => {
      hoverStepIdx = null;
      lTip.style.opacity = "0";
      renderLossChart();
    });

    // Dismiss sticky touch tooltips when tapping outside canvas-wrap
    document.addEventListener("pointerdown", (e) => {
      if (!e.target.closest(".canvas-wrap")) {
        if (lab1.hoverDelta !== null) {
          lab1.hoverDelta = null;
          document.getElementById("kernelTooltip").style.opacity = "0";
          if (lab1.lastResult) drawKernelCanvas(lab1.lastResult, lab1.lastResult[lab1.h], isDark());
        }
        if (hoverStepIdx !== null) {
          hoverStepIdx = null;
          lTip.style.opacity = "0";
          renderLossChart();
        }
      }
    });
  }

  // ==========================================================================
  // WAI-ARIA Accessible Tabs, Syntax Highlighting, Copy & Lightbox
  // ==========================================================================

  function initAccessibleTabs(tablistEl, onActivate) {
    if (!tablistEl) return;
    const tabs = Array.from(tablistEl.querySelectorAll('[role="tab"]'));
    function activateTab(tab, moveFocus) {
      tabs.forEach((t) => {
        const selected = t === tab;
        t.classList.toggle("active", selected);
        t.setAttribute("aria-selected", selected ? "true" : "false");
        t.setAttribute("tabindex", selected ? "0" : "-1");
        const panelId = t.getAttribute("aria-controls");
        const panel = panelId ? document.getElementById(panelId) : null;
        if (panel) {
          if (selected) panel.removeAttribute("hidden");
          else panel.setAttribute("hidden", "");
        }
      });
      if (moveFocus) tab.focus();
      if (onActivate) onActivate(tab);
    }

    tabs.forEach((tab, idx) => {
      tab.addEventListener("click", () => activateTab(tab, false));
      tab.addEventListener("keydown", (e) => {
        let nextIdx = null;
        if (e.key === "ArrowRight") nextIdx = (idx + 1) % tabs.length;
        else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + tabs.length) % tabs.length;
        else if (e.key === "Home") nextIdx = 0;
        else if (e.key === "End") nextIdx = tabs.length - 1;
        if (nextIdx !== null) {
          e.preventDefault();
          activateTab(tabs[nextIdx], true);
        }
      });
    });
  }

  function escapeHtml(s) {
    return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function highlightCodeBlocks() {
    const pyTokenRe = /(#[^\n]*)|("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')|\b(from|import|as|class|def|return|or|and|not|in|if|else|True|False|None)\b|\b(apply_poisson_init|PoissonRotaryBias|apply_rope|apply_rotary_pos_emb|poisson_init_split_half_|rescale_wo_|reset_parameters|scaled_dot_product_attention|normal_|getattr|no_grad)\b|(@torch\.no_grad)|\b(\d+(?:\.\d+)?)\b/g;
    const shTokenRe = /(#[^\n]*)|('(?:[^'\\]|\\.)*')|\b(git|cd|python|bash)\b/g;

    document.querySelectorAll("#quickstart pre.code-pane code").forEach((codeEl) => {
      const raw = codeEl.textContent;
      codeEl.dataset.raw = raw.trim();
      const lang = codeEl.getAttribute("data-lang") || "python";
      if (lang === "bash") {
        let out = "";
        let lastIdx = 0;
        shTokenRe.lastIndex = 0;
        let match;
        while ((match = shTokenRe.exec(raw)) !== null) {
          out += escapeHtml(raw.slice(lastIdx, match.index));
          const [full, cm, str, kw] = match;
          if (cm) out += `<span class="cm">${escapeHtml(cm)}</span>`;
          else if (str) out += `<span class="str">${escapeHtml(str)}</span>`;
          else if (kw) out += `<span class="kw">${escapeHtml(kw)}</span>`;
          else out += escapeHtml(full);
          lastIdx = shTokenRe.lastIndex;
        }
        out += escapeHtml(raw.slice(lastIdx));
        codeEl.innerHTML = out;
      } else {
        // Escape line-by-line safely via single-pass regex over raw text
        let out = "";
        let lastIdx = 0;
        pyTokenRe.lastIndex = 0;
        let match;
        while ((match = pyTokenRe.exec(raw)) !== null) {
          out += escapeHtml(raw.slice(lastIdx, match.index));
          const [full, cm, str, kw, fn, dec, num] = match;
          if (cm) out += `<span class="cm">${escapeHtml(cm)}</span>`;
          else if (str) out += `<span class="str">${escapeHtml(str)}</span>`;
          else if (kw || dec) out += `<span class="kw">${escapeHtml(full)}</span>`;
          else if (fn) out += `<span class="fn">${escapeHtml(fn)}</span>`;
          else if (num) out += `<span class="num">${escapeHtml(num)}</span>`;
          else out += escapeHtml(full);
          lastIdx = pyTokenRe.lastIndex;
        }
        out += escapeHtml(raw.slice(lastIdx));
        codeEl.innerHTML = out;
      }
    });
  }

  function copyTextWithFeedback(text, btn, defaultLabel) {
    const done = () => {
      btn.classList.add("copied");
      btn.textContent = "Copied!";
      setTimeout(() => {
        btn.classList.remove("copied");
        btn.textContent = defaultLabel;
      }, 1800);
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(done).catch(() => fallbackCopy(text, done));
    } else {
      fallbackCopy(text, done);
    }
  }

  function fallbackCopy(text, cb) {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try {
      document.execCommand("copy");
      cb();
    } catch (e) {}
    document.body.removeChild(ta);
  }

  function initCodeTabsAndLightbox() {
    highlightCodeBlocks();

    // Tables 1-4 WAI-ARIA tabs
    initAccessibleTabs(document.querySelector(".tabs-bar[role='tablist']"));

    // Code snippets WAI-ARIA tabs
    let activeCodeId = "core";
    initAccessibleTabs(document.querySelector(".code-tabs[role='tablist']"), (tab) => {
      activeCodeId = tab.getAttribute("data-code");
    });

    const copyCodeBtn = document.getElementById("copyCodeBtn");
    if (copyCodeBtn) {
      copyCodeBtn.addEventListener("click", () => {
        const codeEl = document.querySelector("#code-" + activeCodeId + " code");
        if (codeEl) {
          const text = codeEl.dataset.raw || codeEl.textContent.trim();
          copyTextWithFeedback(text, copyCodeBtn, "Copy Code");
        }
      });
    }

    const copyBibBtn = document.getElementById("copyBibBtn");
    if (copyBibBtn) {
      copyBibBtn.addEventListener("click", () => {
        const bibCode = document.querySelector("#bibtexText code");
        if (bibCode) copyTextWithFeedback(bibCode.textContent.trim(), copyBibBtn, "Copy BibTeX");
      });
    }

    // Accessible Lightbox Modal with Keyboard Open, Close Button, Focus Trap & Focus Restore
    const lb = document.getElementById("lightbox");
    const lbImg = document.getElementById("lightboxImg");
    const lbCap = document.getElementById("lightboxCaption");
    const lbClose = document.getElementById("lightboxClose");
    let lastTrigger = null;

    function openLightbox(triggerEl) {
      lastTrigger = triggerEl;
      lbImg.src = triggerEl.getAttribute("data-lightbox");
      lbImg.alt = triggerEl.getAttribute("data-caption") || "";
      lbCap.textContent = triggerEl.getAttribute("data-caption") || "";
      lb.removeAttribute("hidden");
      document.body.style.overflow = "hidden";
      if (lbClose) lbClose.focus();
    }

    function closeLightbox() {
      if (lb.hasAttribute("hidden")) return;
      lb.setAttribute("hidden", "");
      document.body.style.overflow = "";
      if (lastTrigger && typeof lastTrigger.focus === "function") {
        lastTrigger.focus();
      }
    }

    document.querySelectorAll("[data-lightbox]").forEach((el) => {
      el.addEventListener("click", () => openLightbox(el));
      el.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          openLightbox(el);
        }
      });
    });

    if (lbClose) {
      lbClose.addEventListener("click", (e) => {
        e.stopPropagation();
        closeLightbox();
      });
    }
    if (lb) {
      lb.addEventListener("click", (e) => {
        if (e.target === lb) closeLightbox();
      });
      document.addEventListener("keydown", (e) => {
        if (lb.hasAttribute("hidden")) return;
        if (e.key === "Escape") {
          closeLightbox();
        } else if (e.key === "Tab" && lbClose) {
          e.preventDefault();
          lbClose.focus();
        }
      });
    }
  }

  // ==========================================================================
  // Boot & Width-Guarded Resize Listener
  // ==========================================================================

  function boot() {
    initThemeToggle();
    initLab1Events();
    initLab2Events();
    initCodeTabsAndLightbox();
    syncLab1Buttons();
    updateMethodSpotlight();
    renderLab1();
    renderLossChart();

    let lastW = window.innerWidth;
    let lastDpr = window.devicePixelRatio || 1;
    let resizeTimer = null;
    window.addEventListener("resize", () => {
      const curW = window.innerWidth;
      const curDpr = window.devicePixelRatio || 1;
      if (curW === lastW && curDpr === lastDpr) return;
      lastW = curW;
      lastDpr = curDpr;
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => {
        renderLab1();
        renderLossChart();
      }, 60);
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
