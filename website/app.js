/* ==========================================================================
   Poisson Init — interactive figures (EN & ZH bilingual)
   Exact IEEE float64 Algorithm 1 + Verified 5B Sparse MoE Empirical Data
   ========================================================================== */

(function () {
  "use strict";

  const ZH = (document.documentElement.getAttribute("lang") || "").toLowerCase().startsWith("zh");
  const PLANES_LIST = [4, 8, 16, 24, 32, 64];
  const STEPS_K = [4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19, 20];
  const LOSS_TICKS = [4, 8, 12, 16, 20];

  const EMPIRICAL_5B = {
    base: {
      label: "Base",
      fullLabel: ZH ? "Base（无偏置 RoPE）" : "Base (bias-free RoPE)",
      losses4to20: [3.1440, 3.0179, 2.9781, 2.9473, 2.9201, 2.8802, 2.8636, 2.8499, 2.8381, 2.8155, 2.8043, 2.7960, 2.7874, 2.7804],
      attnActive: 14,
      expActive: 28,
      interceptStep: 12.3,
      interceptLoss: 2.7804,
      interceptText: ZH
        ? "Poisson Init 在 12.3k 步追平 Base 20k（节省 39% token）"
        : "Poisson matches Base 20k at 12.3k (−39% tokens)",
      attn31: [0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,1,0,1,0,1, 2,1,1,0,2,2,1,2,2,2,2,2],
      overlap: [93.4,90.7,92.2,92.4,83.6,81.5,82.5,83.2,84.0,85.7,86.8,88.1,89.9,91.8,88.6,90.4,89.6,79.1,59.6,30.9,32.3,30.5,35.7,45.8,30.3,33.2,33.1,35.3,41.9,43.2,35.9],
      stalled: [89.2,86.5,85.0,85.8,80.7,76.9,77.3,76.5,77.7,78.6,77.8,77.6,77.9,78.3,65.7,68.0,68.1,49.9,34.9,0.1,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.1],
      norm: [1.23,1.32,1.34,1.29,1.36,1.33,1.30,1.31,1.24,1.22,1.21,1.21,1.13,1.12,1.28,1.22,0.95,1.07,1.27,2.94,2.93,2.97,2.95,2.96,3.02,3.04,3.05,3.07,3.08,3.10,3.10],
      story: ZH
        ? "<strong>Base</strong>：前 19 个 MoE 层中有 16 层注意力未达活跃阈值，有效注意力主要集中在网络末端深层。"
        : "With <strong>Base</strong>, attention is inactive in 16 of the first 19 MoE blocks. Most active layers sit near the end of the network."
    },
    shortconv: {
      label: "ShortConv",
      fullLabel: ZH ? "ShortConv（B1–19，k=3）" : "ShortConv (B1–19, k=3)",
      losses4to20: [3.1375, 2.9994, 2.9592, 2.9263, 2.8967, 2.8545, 2.8363, 2.8214, 2.8082, 2.7846, 2.7727, 2.7630, 2.7545, 2.7469],
      attnActive: 15,
      expActive: 31,
      interceptStep: 14.8,
      interceptLoss: 2.7469,
      interceptText: ZH
        ? "Poisson Init 在 14.8k 步追平 ShortConv 20k（节省 26% token）"
        : "Poisson matches ShortConv 20k at 14.8k (−26% tokens)",
      attn31: [0,0, 0,0,0,0,0,1,0,1, 0,0,0,0,1,0,0,0,1, 2,1,2,0,1,2,1,2,2,2,1,2],
      overlap: [64.0,59.8,66.1,62.5,60.3,61.7,50.9,44.8,40.2,34.8,34.1,33.7,31.0,31.5,31.0,32.5,32.0,32.0,32.0,29.7,34.6,29.3,36.0,44.5,27.4,29.1,33.3,31.2,36.2,39.6,34.5],
      stalled: [30.8,14.9,19.3,13.5,8.1,8.3,2.1,0.7,0.1,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.3],
      norm: [1.88,2.05,1.99,2.08,2.20,2.20,2.45,2.65,2.70,2.85,2.82,2.85,2.86,2.86,2.88,2.89,2.89,2.87,2.83,2.85,2.81,2.90,2.87,2.94,3.02,3.02,3.02,3.06,3.08,3.08,3.08],
      story: ZH
        ? "<strong>ShortConv</strong>：靠外挂因果卷积激活了 31 / 31 路由专家层，但未解决上游病根，活跃注意力层仅 15 / 31，单步耗时增加 4%。"
        : "<strong>ShortConv</strong> keeps experts active in every MoE block, but attention is active in only 15 / 31. Each step takes 4% longer than the baseline."
    },
    llal: {
      label: "LLAL",
      fullLabel: ZH ? "LLAL（第 1 层辅助 loss）" : "LLAL (Block-1 aux loss)",
      losses4to20: [3.1075, 2.9800, 2.9388, 2.9064, 2.8788, 2.8376, 2.8193, 2.8044, 2.7902, 2.7674, 2.7548, 2.7458, 2.7364, 2.7291],
      attnActive: 16,
      expActive: 22,
      interceptStep: 16.3,
      interceptLoss: 2.7291,
      interceptText: ZH
        ? "Poisson Init 在 16.3k 步追平 LLAL 20k（节省 18% token）"
        : "Poisson matches LLAL 20k at 16.3k (−18% tokens)",
      attn31: [2,2, 0,0,0,0,0,0,0,0, 0,2,0,0,1,0,0,0,1, 2,1,1,0,2,2,1,1,1,2,1,2],
      overlap: [78.4,26.6,26.4,26.7,26.6,27.4,27.7,27.1,28.5,28.9,30.4,31.0,31.8,34.3,33.3,34.8,37.6,44.8,51.6,28.7,32.0,29.8,31.5,39.1,28.5,29.7,30.6,32.4,34.7,36.7,31.5],
      stalled: [0.4,0.0,0.0,0.0,0.1,0.1,0.0,0.0,0.1,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.1,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,1.0],
      norm: [2.83,2.83,2.84,2.84,2.84,2.84,2.84,2.84,2.83,2.82,2.80,2.89,2.89,2.89,2.91,2.91,2.90,2.90,2.85,2.94,2.94,2.95,2.92,2.98,3.02,3.03,3.04,3.05,3.06,3.05,3.06],
      story: ZH
        ? "<strong>LLAL</strong>：第 1–2 层注意力强激活，但第 3–10 层被架空（活跃专家层跌至 22 / 31），辅助阶段单步耗时增加 5%。"
        : "With <strong>LLAL</strong>, attention is active in blocks 1 and 2 but inactive across blocks 3–10, and active expert layers drop to 22 / 31 (+5% step time while active)."
    },
    poschannel: {
      label: "PosChannel",
      fullLabel: ZH ? "PosChannel（B0–19）" : "PosChannel (B0–19)",
      losses4to20: [3.0922, 2.9669, 2.9267, 2.8956, 2.8678, 2.8264, 2.8088, 2.7945, 2.7806, 2.7574, 2.7449, 2.7364, 2.7271, 2.7197],
      attnActive: 18,
      expActive: 31,
      interceptStep: 17.1,
      interceptLoss: 2.7197,
      interceptText: ZH
        ? "Poisson Init 在 17.1k 步追平 PosChannel 20k（节省 14% token）"
        : "Poisson matches PosChannel 20k at 17.1k (−14% tokens)",
      attn31: [0,0, 1,1,1,1,0,0,1,2, 1,2,2,1,2,0,1,2,2, 0,0,0,0,0,1,0,0,0,1,1,1],
      overlap: [94.0,76.6,64.9,65.0,60.8,41.3,50.7,63.9,71.8,30.6,38.8,29.6,35.9,42.1,30.6,31.7,39.5,34.7,29.8,32.4,33.9,34.5,32.4,32.7,31.6,29.7,29.3,29.1,29.8,29.8,33.8],
      stalled: [68.8,30.0,8.6,9.3,5.6,0.4,0.5,1.2,2.3,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.2,4.8],
      norm: [1.55,1.91,2.29,2.23,2.30,2.68,2.64,2.58,2.45,2.95,2.93,2.94,2.97,2.97,2.98,2.98,2.99,2.97,2.99,3.00,3.00,3.01,3.01,3.00,3.01,3.01,3.00,3.01,3.00,2.98,2.79],
      story: ZH
        ? "<strong>PosChannel</strong>：仅在前 20 层加入位置通道，第 1–2 层失活，且未覆盖的后 12 层深层注意力仅 4 / 12 活跃。"
        : "With <strong>PosChannel</strong>, most active attention layers fall between blocks 3 and 19, while only 4 of the last 12 blocks remain active."
    },
    poisson: {
      label: "Poisson Init",
      fullLabel: ZH ? "Poisson Init（本文方法）" : "Poisson Init (ours)",
      losses4to20: [3.0620, 2.9394, 2.8994, 2.8691, 2.8419, 2.8014, 2.7842, 2.7702, 2.7556, 2.7328, 2.7207, 2.7118, 2.7029, 2.6953],
      attnActive: 31,
      expActive: 31,
      interceptStep: 12.3,
      interceptLoss: 2.7804,
      interceptText: ZH
        ? "Poisson Init 在 12.3k 步追平 Base 20k（节省 39% token）"
        : "Poisson matches Base 20k at 12.3k (−39% tokens)",
      attn31: [1,1, 1,1,1,1,1,1,1,1, 1,1,1,1,1,2,1,1,1, 2,1,1,1,1,1,1,1,1,1,1,1],
      overlap: [76.2,68.0,62.6,62.3,37.4,34.5,37.4,40.8,37.7,33.9,37.2,34.2,32.5,29.2,27.0,33.5,31.2,34.9,32.0,33.8,35.8,35.1,34.6,30.4,30.9,32.0,28.7,32.7,28.5,28.7,31.5],
      stalled: [22.4,4.0,0.9,0.6,0.1,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.1,0.2,6.0],
      norm: [2.02,2.34,2.55,2.55,2.80,2.82,2.84,2.86,2.87,2.85,2.84,2.86,2.90,2.89,2.91,2.96,2.96,2.97,2.97,2.99,3.01,3.02,3.02,3.02,3.02,3.03,3.02,3.02,3.03,3.02,2.91],
      story: ZH
        ? "<strong>Poisson Init</strong> 是唯一同时让全部 31 个 MoE 层的注意力分支与路由专家分支保持 31 / 31 活跃的方法。"
        : "<strong>Poisson Init</strong> is the only tested method that keeps both attention and routed experts active across all 31 MoE blocks."
    }
  };

  const state = {
    starveOverlay: "none",
    starveHoverBlock: null,
    kHead: 0,
    kPlaneIdx: 2, // P = 16
    kAlpha: 2.0,
    kShowCauchy: false,
    selectedMethod: "poisson"
  };

  const trigCache = {};

  function isDark() {
    return document.documentElement.getAttribute("data-theme") === "dark";
  }

  function palette() {
    const style = getComputedStyle(document.documentElement);
    const color = name => style.getPropertyValue("--" + name).trim();
    return {
      ink: color("text-color"),
      muted: color("muted-color"),
      grid: color("plot-grid"),
      accent: color("plot-blue"),
      baseline: color("plot-base"),
      reference: color("plot-guide"),
      bar: color("plot-bar"),
      overlay: color("overlay-color"),
      faint: color("plot-muted"),
      deepBand: color("surface-bg"),
      paper: color("page-bg"),
      mainWidth: parseFloat(color("line-main")),
      baseWidth: parseFloat(color("line-base")),
      faintWidth: parseFloat(color("line-faint"))
    };
  }

  function setupCanvas(canvas) {
    const dpr = Math.min(3, Math.max(2, window.devicePixelRatio || 1));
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
    ctx.setTransform(tw / w, 0, 0, th / h, 0, 0);
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
  }

  function niceCeil3(raw) {
    const target = Math.max(1e-4, raw * 1.14);
    const steps = [0.0003, 0.0006, 0.0009, 0.0012, 0.0018, 0.0024, 0.003, 0.006, 0.015, 0.03, 0.06, 0.09, 0.12, 0.15, 0.24, 0.30, 0.45, 0.60, 0.75, 0.90, 1.05];
    for (const s of steps) {
      if (target <= s) return s;
    }
    return Math.ceil((target * 10) / 3) * 0.3;
  }

  function label(ctx, text, x, y, color, align = "left", size = 11.5, weight = 400) {
    ctx.font = weight + " " + size + "px 'IBM Plex Sans', 'PingFang SC', 'Noto Sans CJK SC', sans-serif";
    ctx.fillStyle = color;
    ctx.textAlign = align;
    ctx.textBaseline = "middle";
    ctx.fillText(text, x, y);
  }

  function stroke(ctx, points, color, width, dash = []) {
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.setLineDash(dash);
    ctx.beginPath();
    ctx.moveTo(...points[0]);
    for (let i = 1; i < points.length; i++) ctx.lineTo(...points[i]);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  function dot(ctx, x, y, radius, color) {
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
  }

  function gridRow(ctx, pal, x, y, width, tick) {
    stroke(ctx, [[x, y], [x + width, y]], pal.grid, 0.75);
    label(ctx, tick, x - 7, y, pal.muted, "right");
  }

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

  function initOverview(heads) {
    const host = document.getElementById("boards");
    const slider = document.getElementById("overviewHead");
    const uniformButton = document.getElementById("uniform");
    const poissonButton = document.getElementById("poisson");
    const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
    const T = 16;
    const percentage = p => (100 * p).toFixed(1) + "%";
    const pointList = points => points.map(point => point.map(n => +n.toFixed(2)).join(",")).join(" ");
    const polygon = (points, fill) => `<polygon points="${pointList(points)}" fill="${fill}"/>`;
    const plinth = polygon([[16,144],[180,230.1],[344,144],[344,150],[180,236.1],[16,150]], "#d4dae5") +
      polygon([[16,144],[180,57.9],[344,144],[180,230.1]], "#fff");

    function matrix(probs) {
      let total = 0;
      const rows = Array.from({ length: T }, (_, q) => {
        total += probs[q];
        return Array.from({ length: q + 1 }, (_, k) => probs[q - k] / total);
      });
      const last = rows[T - 1];
      return { rows, share: percentage(last[T - 1] + last[T - 2]) };
    }
    const kernels = heads.map(head => matrix(head.probs));
    const uniform = matrix(new Float64Array(T).fill(1));
    let usePoisson = true;
    const headTitle = h => ZH ? "第 " + h + " 号头" : "Head " + h;
    const maskedText = ZH ? "因果掩码" : "Masked";

    function makeBoard() {
      const board = document.createElement("div");
      board.className = "board";
      const u = 9.44, v = 4.96;
      const positions = [];
      let tiles = "";
      for (let d = 1 - T; d < T; d++) {
        for (let q = 0; q < T; q++) {
          const k = q - d;
          if (k < 0 || k >= T) continue;
          const x = 180 + (q + k - T + 1) * 10;
          const y = 144 + d * 5.25;
          tiles += `<g data-q="${q}" data-k="${k}" ${k > q ? `data-weight="${maskedText}"` : 'class="weighted"'}>`;
          if (k > q) {
            tiles += polygon([[x-u,y],[x,y-v],[x+u,y],[x,y+v]], "#f0f1f3");
          } else {
            positions.push({ q, k, x, y, weight: 0 });
            tiles += "<polygon/><polygon/><polygon/>";
          }
          tiles += "</g>";
        }
      }
      board.innerHTML = `<svg role="img" viewBox="0 0 360 250">
        <g class="plinth">${plinth}</g><g class="tiles">${tiles}</g>
      </svg><div class="board-caption"><span></span><span class="head-value"></span></div>`;
      host.append(board);
      const svg = board.querySelector("svg");
      const cells = svg.querySelectorAll(".weighted");
      positions.forEach((pos, i) => { pos.cell = cells[i]; });
      const [lbl, value] = board.querySelector(".board-caption").children;
      let data, head, selected = null, frame;

      function inspect(cell) {
        if (cell === selected) return;
        selected?.classList.remove("inspected");
        selected = cell;
        if (cell) {
          cell.classList.add("inspected");
          const qIdx = Number(cell.dataset.q) + 1;
          const kIdx = Number(cell.dataset.k) + 1;
          lbl.textContent = ZH ? `位置 ${qIdx} → ${kIdx}` : `Token ${qIdx} → ${kIdx}`;
          value.textContent = cell.dataset.weight;
        } else {
          lbl.textContent = headTitle(head);
          value.textContent = data.share;
        }
      }
      board.addEventListener("pointermove", event => {
        if (event.pointerType === "mouse") inspect(event.target.closest("[data-q]"));
      });
      board.addEventListener("pointerdown", event => {
        const cell = event.target.closest("[data-q]");
        inspect(event.pointerType === "touch" && cell === selected ? null : cell);
      });
      board.addEventListener("pointerleave", event => {
        if (event.pointerType === "mouse") inspect(null);
      });

      function paint(pos, p) {
        const { x, y, cell } = pos;
        const z = 1.7 + 112 * p;
        const l = [x-u, y-z], r = [x+u, y-z], f = [x, y+v-z];
        const s = Math.min(1, Math.sqrt(p) * 1.23);
        const rgb = [235 - 182*s, 242 - 135*s, 253 - 55*s];
        const face = (index, points, shade) => {
          const side = cell.children[index];
          side.setAttribute("points", pointList(points));
          side.setAttribute("fill", "rgb(" + rgb.map(c => Math.round(c - shade)).join(",") + ")");
        };
        face(0, [l, f, [x, y+v], [x-u, y]], 29);
        face(1, [f, r, [x+u, y], [x, y+v]], 48);
        face(2, [l, [x, y-v-z], r, f], 0);
        pos.weight = p;
      }

      return function show(h) {
        const next = usePoisson ? kernels[h] : uniform;
        if (data === next && head === h) return;
        const animate = data && data !== next && !reducedMotion.matches;
        head = h;
        data = next;
        inspect(null);
        lbl.textContent = headTitle(h);
        value.textContent = data.share;
        svg.setAttribute("aria-label", ZH
          ? `第 ${h} 号头，${T} 个 token 上的因果注意力分布，最近两个位置合计占比 ${data.share}。`
          : `Head ${h}, causal attention over ${T} tokens. Last two tokens receive ${data.share}.`);
        cancelAnimationFrame(frame);
        for (const pos of positions) {
          pos.from = pos.weight;
          pos.to = data.rows[pos.q][pos.k];
          pos.cell.dataset.weight = percentage(pos.to);
        }
        const start = performance.now();
        function draw() {
          const elapsed = performance.now() - start;
          const t = animate ? Math.min(1, (elapsed + 10) / 150) : 1;
          const remaining = (1 - t) ** 3;
          for (const pos of positions) {
            if (pos.weight === pos.to) continue;
            paint(pos, pos.to + (pos.from - pos.to) * remaining);
          }
          if (t < 1) frame = requestAnimationFrame(draw);
        }
        if (animate) frame = requestAnimationFrame(draw);
        else draw();
      };
    }

    const left = makeBoard(), middle = makeBoard(), right = makeBoard();
    const modeNote = document.getElementById("overviewNote");
    function updateHead() {
      const h = slider.valueAsNumber;
      middle(h);
      slider.style.setProperty("--progress", h / (heads.length - 1) * 100 + "%");
      const share = (usePoisson ? kernels[h] : uniform).share;
      slider.setAttribute("aria-valuetext", ZH
        ? `第 ${h} 号头：第 ${T} 个 token 对最近两个位置的注意力占比为 ${share}。`
        : `Head ${h}. Token ${T} gives ${share} of its attention to the last two tokens.`);
    }
    function compare(poisson) {
      usePoisson = poisson;
      uniformButton.setAttribute("aria-pressed", String(!poisson));
      poissonButton.setAttribute("aria-pressed", String(poisson));
      if (modeNote) {
        modeNote.textContent = poisson
          ? (ZH ? "拖动滑块可切换中间的注意力头。" : "Drag the slider to change the middle head.")
          : (ZH ? "常规初始化下，所有注意力头在起步时都对前文平摊权重。" : "Standard initialization gives every head the same flat pattern.");
      }
      left(0);
      right(heads.length - 1);
      updateHead();
    }
    slider.addEventListener("input", updateHead);
    uniformButton.addEventListener("click", () => compare(false));
    poissonButton.addEventListener("click", () => compare(true));
    compare(true);
  }

  function initHeadMap(heads) {
    const table = document.getElementById("headMap");
    const labels = document.getElementById("headLabels");
    const summary = document.getElementById("headSummary");
    const sweep = document.getElementById("sweep");
    const length = heads[0].probs.length;
    const bands = Array.from({ length: 13 }, (_, i) => {
      const start = i === 0 ? 0 : 2 ** (i - 1);
      const end = 2 ** i;
      return { start, end, label: end - start === 1 ? String(start) : start + "–" + (end - 1) };
    });
    const cells = [];
    const overview = summary.textContent;
    let current, timer;

    const light = [[244, 246, 250], [207, 222, 245], [146, 181, 237], [84, 132, 209], [46, 83, 162], [30, 48, 101]];
    const dark = [[29, 38, 54], [48, 68, 103], [75, 112, 164], [119, 155, 220], [163, 198, 250], [220, 236, 255]];
    function shade(mass, ramp) {
      const x = Math.min(mass * 10, 5);
      const i = Math.min(4, Math.floor(x));
      const rgb = ramp[i].map((v, j) => Math.round(v + (x - i) * (ramp[i + 1][j] - v)));
      return "rgb(" + rgb.join(",") + ")";
    }
    function paint(element, mass) {
      element.style.setProperty("--level-light", shade(mass, light));
      element.style.setProperty("--level-dark", shade(mass, dark));
    }
    const legend = document.getElementById("scaleColors");
    for (let i = 0; i <= 50; i++) {
      const chip = document.createElement("span");
      paint(chip, i / 100);
      legend.append(chip);
    }
    for (const head of heads) {
      const th = document.createElement("th");
      th.scope = "col";
      th.textContent = head.h;
      labels.append(th);
    }

    function select(cell) {
      if (current) {
        current.tabIndex = -1;
        current.classList.remove("selected");
      }
      current = cell;
      current.tabIndex = 0;
      current.classList.add("selected");
      summary.textContent = cell.getAttribute("aria-label");
    }
    function stop() {
      clearInterval(timer);
      timer = null;
      sweep.textContent = ZH ? "自动演示第 0–15 号头" : "Play heads 0–15";
      sweep.setAttribute("aria-pressed", "false");
    }
    function inspect(cell) {
      stop();
      select(cell);
    }

    for (const [row, band] of bands.entries()) {
      const tr = table.tBodies[0].insertRow();
      const th = document.createElement("th");
      th.scope = "row";
      th.textContent = band.label;
      tr.append(th);
      cells[row] = [];
      for (let col = 0; col <= heads.length; col++) {
        const head = heads[col];
        const td = tr.insertCell();
        if (!head) td.className = "uniform";
        const mass = head
          ? head.probs.subarray(band.start, band.end).reduce((sum, v) => sum + v, 0)
          : (band.end - band.start) / length;
        const count = (head ? head.empMed + 1 : length / 2).toLocaleString("en-US");
        let ariaText;
        if (ZH) {
          const headName = head ? "第 " + col + " 号头" : "均匀因果注意力（U）";
          const where = row === 0 ? "当前自身位置（Δ = 0）" : row === 1 ? "前 1 个词（Δ = 1）"
            : "回看距离 " + band.label + " 个 token 的区间";
          const percent = mass < .001 ? "不足 0.1" : (mass * 100).toFixed(1);
          ariaText = `${headName}在${where}上分配了 ${percent}% 的初始注意力；最近 ${count} 个位置累计占去至少一半权重。`;
        } else {
          const headName = head ? "Head " + col : "Uniform attention";
          const where = row === 0 ? "the current token" : row === 1 ? "the previous token"
            : "positions " + band.label + " tokens back";
          const percent = mass < .001 ? "less than 0.1" : (mass * 100).toFixed(1);
          ariaText = `${headName} puts ${percent}% on ${where}. Its most recent ${count} tokens account for at least half the weight.`;
        }
        const btn = document.createElement("button");
        btn.type = "button";
        btn.tabIndex = row === 0 && col === 0 ? 0 : -1;
        paint(btn, mass);
        btn.setAttribute("aria-label", ariaText);
        btn.addEventListener("pointerenter", e => {
          if (e.pointerType === "mouse" && !timer && !table.contains(document.activeElement)) select(btn);
        });
        btn.addEventListener("click", () => inspect(btn));
        btn.addEventListener("focus", () => inspect(btn));
        btn.addEventListener("keydown", e => {
          const key = e.key;
          const next = { ArrowUp: [row - 1, col], ArrowDown: [row + 1, col],
            ArrowLeft: [row, col - 1], ArrowRight: [row, col + 1],
            Home: [row, 0], End: [row, heads.length] }[key];
          if (!next) return;
          e.preventDefault();
          cells[next[0]]?.[next[1]]?.focus();
        });
        td.append(btn);
        cells[row].push(btn);
        if (row === 0 && col === 0) current = btn;
      }
    }
    table.addEventListener("pointerleave", e => {
      if (e.pointerType !== "mouse" || timer || table.contains(document.activeElement)) return;
      current?.classList.remove("selected");
      summary.textContent = overview;
    });
    sweep.addEventListener("click", () => {
      if (timer) return stop();
      let col = 0;
      function step() {
        const row = bands.findIndex(b => heads[col].empMed < b.end);
        select(cells[row][col]);
        if (++col === heads.length) stop();
      }
      sweep.textContent = ZH ? "暂停演示" : "Pause";
      sweep.setAttribute("aria-pressed", "true");
      timer = setInterval(step, 2000);
      step();
    });
    document.addEventListener("visibilitychange", () => { if (document.hidden) stop(); });
  }

  const STARVE_CAPTIONS = ZH ? {
    none:
      "<strong>Poisson Init</strong> 将第 1–17 个 MoE 层的同词路由重合率从 87.9% 降至 42.1%，全部 31 个 MoE 层的路由专家停滞参数占比从 45.6% 降至 1.1%。",
    shortconv:
      "<strong>ShortConv</strong> 借助 3-gram 因果卷积给 MoE 层补入局部上下文，全网专家平均停滞率降至 3.2%，但第 1 层仍有 30.8% 的专家参数停滞。",
    llal:
      "<strong>LLAL</strong> 靠第 1 层辅助 loss 将全网专家停滞率压至 0.1%，但第 1 层同词路由重合率仍达 78.4%，且架空了后续浅层专家。",
    poschannel:
      "<strong>PosChannel</strong> 在第 1 层仍有 68.8% 的路由专家参数停滞，第 3 层之后停滞率才降至 10% 以下。"
  } : {
    none:
      "<strong>Poisson Init</strong> cuts same-token routing overlap from 87.9% to 42.1% across blocks 1–17, and lowers stalled routed-expert parameters from 45.6% to 1.1% across all 31 MoE blocks.",
    shortconv:
      "<strong>ShortConv</strong> supplies local context via a 3-gram convolution, lowering stalled expert parameters to 3.2% overall while leaving 30.8% stalled in block 1.",
    llal:
      "<strong>LLAL</strong> cuts expert stalling to 0.1% overall, while routing overlap stays at 78.4% in block 1 and drops sharply in subsequent blocks.",
    poschannel:
      "With <strong>PosChannel</strong>, 68.8% of expert parameters still stall in block 1 before falling below 10% from block 3 onward."
  };

  function depthLayout(w) {
    const stacked = window.matchMedia("(max-width: 660px)").matches || w < 580;
    const gap = stacked ? 24 : 18;
    const col = stacked ? w : (w - 2 * gap) / 3;
    const left = 37;
    return { stacked, gap, col, left, plot: col - left - 12 };
  }

  function drawStarve() {
    const canvas = document.getElementById("starveCanvas");
    if (!canvas) return;
    const { ctx, w, h } = setupCanvas(canvas);
    const pal = palette();
    const panels = [
      { key: "overlap", title: ZH ? "同词 Top-8 路由重合率" : "Same-token top-8 overlap", unit: "%", min: 20, max: 100, ticks: [20, 60, 100] },
      { key: "stalled", title: ZH ? "路由专家参数停滞率" : "Stalled expert parameters", unit: "%", min: 0, max: 100, ticks: [0, 50, 100] },
      { key: "norm", title: ZH ? "专家相对权重范数" : "Relative expert weight norm", unit: "×", min: 0.8, max: 3.3, ticks: [1, 2, 3] }
    ];
    const { stacked, gap, col, left, plot } = depthLayout(w);
    const row = stacked ? (h - 2 * gap) / 3 : h;
    const ov = state.starveOverlay;
    const hover = state.starveHoverBlock;
    const series = [
      { key: "base", color: pal.baseline, width: pal.baseWidth },
      { key: "poisson", color: pal.accent, width: pal.mainWidth }
    ];
    const legend = document.getElementById("starveOverlayLeg");
    legend.style.display = ov === "none" ? "none" : "inline-flex";
    if (ov !== "none") {
      series.push({ key: ov, color: pal.overlay, width: pal.baseWidth });
      document.getElementById("starveOverlayName").textContent = EMPIRICAL_5B[ov].fullLabel;
    }
    const caption = document.getElementById("starveCaption");
    if (caption.dataset.currentOverlay !== ov) {
      caption.innerHTML = STARVE_CAPTIONS[ov];
      caption.dataset.currentOverlay = ov;
    }

    panels.forEach((panel, i) => {
      const ox = stacked ? 0 : i * (col + gap);
      const oy = stacked ? i * (row + gap) : 0;
      const x = block => ox + left + (block - 1) * plot / 30;
      const y = value => oy + 44 + (panel.max - value) * (row - 70) / (panel.max - panel.min);
      const bottom = y(panel.min);
      const top = y(panel.max);
      label(ctx, panel.title, ox, oy + 9, pal.ink, "left", 13.5, 600);
      ctx.fillStyle = pal.deepBand;
      ctx.fillRect(x(19.5), top, x(31) - x(19.5), bottom - top);
      for (const v of panel.ticks) gridRow(ctx, pal, x(1), y(v), plot, v + panel.unit);
      for (const b of [1, 10, 20, 31]) label(ctx, "B" + b, x(b), bottom + 16, pal.muted, "center");

      if (hover !== null) {
        stroke(ctx, [[x(hover), top], [x(hover), bottom]], pal.reference, 0.9, [2, 3]);
        let px = ox;
        const readings = [{ text: "B" + hover, color: pal.muted }];
        for (const s of series) {
          readings.push({ text: EMPIRICAL_5B[s.key][panel.key][hover - 1] + panel.unit, color: s.color });
        }
        for (const r of readings) {
          label(ctx, r.text, px, oy + 27, r.color, "left", 11.5, 500);
          px += ctx.measureText(r.text).width + 11;
        }
      }

      const paintOrder = ov === "none" ? series : [series[0], series[2], series[1]];
      for (const s of paintOrder) {
        const points = EMPIRICAL_5B[s.key][panel.key].map((v, j) => [x(j + 1), y(v)]);
        stroke(ctx, points, s.color, s.width);
        if (hover !== null) {
          const [px, py] = points[hover - 1];
          dot(ctx, px, py, 3.55, pal.paper);
          dot(ctx, px, py, 2.6, s.color);
        }
      }
    });
  }

  const variancePadding = { left: 36, right: 9 };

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

    {
      const { ctx, w, h } = setupCanvas(kCanvas);
      const left = 43, right = 16, top = 52, bottom = h - 47;
      const width = w - left - right;
      const useLog = cur.tau > 10;
      const maxD = useLog ? T - 1 : 16;
      const x = d => left + width * (useLog ? Math.log1p(d) / Math.log1p(maxD) : d / maxD);
      const curves = [
        { values: cur.target, color: pal.baseline, width: pal.faintWidth, dash: [4, 3] },
        { values: cur.probs, color: pal.accent, width: pal.mainWidth }
      ];
      if (cauchy) {
        curves.unshift(
          { values: cauchy.target, color: pal.overlay, width: pal.faintWidth, dash: [4, 3] },
          { values: cauchy.probs, color: pal.overlay, width: pal.baseWidth }
        );
      }
      let peak = 0;
      for (const curve of curves) {
        for (let d = 0; d <= maxD; d++) peak = Math.max(peak, curve.values[d]);
      }
      const max = niceCeil3(peak);
      const y = p => bottom - p * (bottom - top) / max;
      const scale = cur.tau.toFixed(cur.tau < 10 ? 2 : cur.tau < 1000 ? 1 : 0);
      label(ctx, ZH ? "初始位置注意力权重 · 第 " + hIdx + " 号头" : "Attention weight · head " + hIdx, 0, 9, pal.ink, "left", 13.5, 600);
      label(ctx, ZH
        ? "τ = " + scale + "     中位距离 Δ = " + cur.empMed + "     TV = " + cur.tv.toFixed(2)
        : "τ = " + scale + "     Median Δ = " + cur.empMed + "     TV = " + cur.tv.toFixed(2),
        0, 29, pal.muted, "left", 12);
      for (let i = 0; i <= 3; i++) {
        const val = max * i / 3;
        const tick = i === 0 ? "0" : max >= 0.06 ? val.toFixed(2) : val.toExponential(1);
        gridRow(ctx, pal, left, y(val), width, tick);
      }
      if (cur.tau <= maxD) {
        stroke(ctx, [[x(cur.tau), top], [x(cur.tau), bottom]], pal.reference, 1, [1, 3]);
      }
      for (const curve of curves) {
        const points = [];
        for (let d = 0; d <= maxD; d++) points.push([x(d), y(curve.values[d])]);
        stroke(ctx, points, curve.color, curve.width, curve.dash);
      }
      if (!useLog) {
        for (let d = 0; d <= maxD; d++) dot(ctx, x(d), y(cur.probs[d]), 1.9, pal.accent);
      }
      const ticks = useLog ? [0, 1, 10, 100, 1000, 4095] : [0, 2, 4, 8, 12, 16];
      for (const t of ticks) label(ctx, String(t), x(t), bottom + 15, pal.muted, "center");
      label(ctx, ZH
        ? (useLog ? "回看距离 Δ（对数刻度）" : "回看距离 Δ（tokens）")
        : (useLog ? "Tokens back · log scale" : "Tokens back"),
        left + width / 2, h - 10, pal.muted, "center", 12);
    }

    {
      const { ctx, w, h } = setupCanvas(vCanvas);
      const { left, right } = variancePadding;
      const top = 52, bottom = h - 47;
      const width = w - left - right;
      const slot = width / H;
      const logMin = -0.8;
      const logMax = Math.max(2.45, Math.log10(Math.max(...heads.map(head => head.varRaw))) + 0.1);
      const y = v => bottom - (Math.log10(v) - logMin) * (bottom - top) / (logMax - logMin);
      label(ctx, ZH ? "各头写入残差流的相对方差" : "Residual variance by head", 0, 9, pal.ink, "left", 13.5, 600);
      label(ctx, (ZH ? "第 " + hIdx + " 号头     " : "Head " + hIdx + "     ") +
        cur.varRaw.toFixed(cur.varRaw < 10 ? 2 : 1) + "× → " + cur.varScaled.toFixed(2) +
        "×     γ = " + cur.gamma.toFixed(3), 0, 29, pal.muted, "left", 12);
      for (const v of [1, 10, 100]) gridRow(ctx, pal, left, y(v), width, v + "×");
      heads.forEach((head, i) => {
        const cx = left + (i + 0.5) * slot;
        const py = y(head.varRaw);
        const selected = i === hIdx;
        ctx.fillStyle = selected ? pal.baseline : pal.bar;
        ctx.fillRect(cx - 0.29 * slot, py, 0.58 * slot, bottom - py);
        if (selected || (i % 2 === 0 && Math.abs(i - hIdx) > 1)) {
          label(ctx, String(i), cx, bottom + 15, selected ? pal.ink : pal.muted, "center", 11.5, selected ? 600 : 400);
        }
      });
      stroke(ctx, [[left, y(1)], [left + width, y(1)]], pal.reference, 1, [2, 3]);
      heads.forEach((head, i) => {
        const cx = left + (i + 0.5) * slot;
        const py = y(head.varScaled);
        const radius = i === hIdx ? 3.1 : 2;
        dot(ctx, cx, py, radius + 0.8, pal.paper);
        dot(ctx, cx, py, radius, pal.accent);
      });
      label(ctx, ZH
        ? "柱高：缩放前 · 圆点：γ 缩放后（点击切换头）"
        : "Bars before scaling · dots after scaling",
        left + width / 2, h - 10, pal.muted, "center", 12);
    }

    const cap = document.getElementById("kernelCaption");
    const tauStr = cur.tau < 10 ? cur.tau.toFixed(2) : cur.tau.toFixed(0);
    if (ZH) {
      if (alpha <= 1.0) {
        cap.innerHTML =
          `当 &alpha; = ${alpha.toFixed(1)} &le; 1 时，无限上下文上的连续核积分发散；在当前 ${T.toLocaleString("en-US")} token 窗口中，中位回看距离为 ${cur.empMed.toLocaleString("en-US")} 个 token。`;
      } else if (alpha !== 2) {
        const side = alpha < 2.0 ? "落在 &tau;<sub>" + hIdx + "</sub> = " + tauStr + " 以外" : "收缩到 &tau;<sub>" + hIdx + "</sub> = " + tauStr + " 以内";
        cap.innerHTML =
          `当 &alpha; = ${alpha.toFixed(1)} 时，未截断连续核过半的权重质量${side}；当前有限窗口下的中位回看距离为 ${cur.empMed.toLocaleString("en-US")} 个 token。`;
      } else if (cauchy) {
        cap.innerHTML =
          `对第 ${hIdx} 号头（P = ${P}），Poisson Init 与平移柯西核相对各自连续采样目标的总变差距离分别为 ${cur.tv.toFixed(2)} 和 ${cauchy.tv.toFixed(2)}（6,000 步验证损失分别为 2.9394 与 2.9382 nats）。`;
      } else {
        const planeTag = P === 16 ? "" : `（P = ${P}）`;
        const varNote = cur.varRaw > 1.0
          ? `将该头对应的 <em>W</em><sub><em>o</em></sub> 权重切片乘以 &gamma;<sub>${hIdx}</sub> = ${cur.gamma.toFixed(3)} 后，初始残差方差从均匀参考值的 ${cur.varRaw.toFixed(1)} 倍对齐至 1.00 倍。`
          : `该头初始方差已不高于均匀注意力参考值（&gamma;<sub>${hIdx}</sub> = 1.000），无需缩小权重。`;
        cap.innerHTML =
          `第 ${hIdx} 号头${planeTag}的离散 RoPE 分布与目标泊松核的总变差距离为 ${cur.tv.toFixed(2)}。${varNote}`;
      }
    } else {
      if (alpha <= 1.0) {
        cap.innerHTML =
          `At &alpha; = ${alpha.toFixed(1)}, the continuous kernel has infinite mass over an unbounded context. In this ${T.toLocaleString("en-US")}-token window, the median distance is ${cur.empMed.toLocaleString("en-US")} tokens back.`;
      } else if (alpha !== 2) {
        const side = alpha < 2.0 ? "beyond" : "within";
        cap.innerHTML =
          `At &alpha; = ${alpha.toFixed(1)}, more than half the weight of the untruncated continuous kernel falls ${side} &tau;<sub>${hIdx}</sub> = ${tauStr}. The median distance here is ${cur.empMed.toLocaleString("en-US")} tokens back.`;
      } else if (cauchy) {
        cap.innerHTML =
          `For head ${hIdx} (P = ${P}), total variation distance to each sampled target is ${cur.tv.toFixed(2)} for Poisson Init and ${cauchy.tv.toFixed(2)} for shifted Cauchy (step-6,000 validation losses: 2.9394 and 2.9382 nats).`;
      } else {
        const planeTag = P === 16 ? "" : ` (P = ${P})`;
        const varNote = cur.varRaw > 1.0
          ? `Scaling its slice of <em>W</em><sub><em>o</em></sub> by ${cur.gamma.toFixed(3)} brings estimated variance from ${cur.varRaw.toFixed(1)}&times; to 1.00&times; the uniform reference.`
          : `This head needs no rescaling because its estimated variance is already at or below the uniform reference.`;
        cap.innerHTML =
          `For head ${hIdx}${planeTag}, total variation distance to the sampled target is ${cur.tv.toFixed(2)}. ${varNote}`;
      }
    }
  }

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
        ZH
          ? `${m.label}：31 个 MoE 层中有 ${m.attnActive} 层注意力活跃，20k 验证损失 ${m.losses4to20[m.losses4to20.length - 1].toFixed(4)} nats`
          : `${m.label}: ${m.attnActive} of 31 attention layers active, 20k validation loss ${m.losses4to20[m.losses4to20.length - 1].toFixed(4)} nats`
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
        c.title = ZH
          ? `${m.label} · 第 B${i + 1} 层：${v === 0 ? "未达活跃阈值 (<0.005 nats)" : v === 2 ? "强活跃 (ΔL ≥ 0.05 nats)" : "活跃 (ΔL ≥ 0.005 nats)"}`
          : `${m.label} · Block B${i + 1}: ${v === 0 ? "inactive (<0.005 nats)" : v === 2 ? "ΔL ≥ 0.05 nats" : "active (≥0.005 nats)"}`;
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
    const narrow = w < 520;
    const left = 35, right = w - (narrow ? 14 : 86);
    const top = narrow ? 38 : 13, bottom = h - 46;
    const x = step => left + (step - 4) * (right - left) / 16;
    const y = loss => top + (3.16 - loss) * (bottom - top) / 0.48;
    const selected = state.selectedMethod;
    const match = EMPIRICAL_5B[selected];
    const series = [
      { key: "base", color: pal.baseline, width: pal.baseWidth },
      { key: "poisson", color: pal.accent, width: pal.mainWidth }
    ];
    const others = ["shortconv", "llal", "poschannel"];
    if (others.includes(selected)) {
      series.splice(1, 0, { key: selected, color: pal.overlay, width: pal.baseWidth });
    }
    if (narrow) {
      let lx = 1;
      for (const s of series) {
        const name = EMPIRICAL_5B[s.key].label;
        stroke(ctx, [[lx, 10], [lx + 14, 10]], s.color, s.width);
        label(ctx, name, lx + 19, 10, pal.ink, "left", 12, 500);
        lx += ctx.measureText(name).width + 32;
      }
    }
    for (const v of [2.70, 2.80, 2.90, 3.00, 3.10]) {
      gridRow(ctx, pal, left, y(v), right - left, v.toFixed(2));
    }
    const mx = x(match.interceptStep), my = y(match.interceptLoss);
    for (const tick of LOSS_TICKS) {
      if (Math.abs(x(tick) - mx) >= 32) label(ctx, tick + "k", x(tick), bottom + 16, pal.muted, "center");
    }
    label(ctx, ZH
      ? (narrow ? "训练步数" : "训练步数（每步约 26.2 万 tokens）")
      : (narrow ? "Training steps" : "Training steps · 0.26M tokens per step"),
      (left + right) / 2, h - 9, pal.muted, "center", 12);

    const checkpoints = key => EMPIRICAL_5B[key].losses4to20.map((loss, i) => [x(STEPS_K[i]), y(loss)]);
    const tickSet = new Set(LOSS_TICKS);
    for (const key of others) {
      if (key !== selected) stroke(ctx, checkpoints(key), pal.faint, pal.faintWidth);
    }
    stroke(ctx, [[mx, bottom + 3], [mx, my], [right, my]], pal.reference, 0.95, [2, 3]);
    label(ctx, match.interceptStep + "k", mx, bottom + 16, pal.accent, "center", 11.5, 600);
    let previousY = -Infinity;
    for (const s of series) {
      const points = checkpoints(s.key);
      stroke(ctx, points, s.color, s.width);
      points.forEach(([px, py], idx) => {
        if (tickSet.has(STEPS_K[idx])) dot(ctx, px, py, s.key === "poisson" ? 2.4 : 2, s.color);
      });
      if (!narrow) {
        const last = points[points.length - 1];
        const ly = Math.max(previousY + 15, last[1]);
        label(ctx, EMPIRICAL_5B[s.key].label, right + 7, ly, s.color, "left", 12, 500);
        previousY = ly;
      }
    }
    document.getElementById("matchNote").textContent = match.interceptText;
    document.getElementById("lossCaption").innerHTML = match.story;
  }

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
      const orig = btn.textContent;
      let resetTimer;
      btn.addEventListener("click", () => {
        const target = document.getElementById(btn.getAttribute("data-copy"));
        if (!target) return;
        const txt = target.dataset.raw || target.textContent.trim();
        const done = () => {
          clearTimeout(resetTimer);
          btn.classList.add("copied");
          btn.textContent = ZH ? "已复制" : "Copied";
          resetTimer = setTimeout(() => {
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
    const links = Array.from(document.querySelectorAll("#tocList a"));
    const ids = links.map(link => link.hash.slice(1));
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
    drawStarve();
    drawKernelLab();
    drawLoss();
  }

  function boot() {
    const syncThemeUI = () => {
      const dark = isDark();
      document.querySelector('meta[name="color-scheme"]').content = dark ? "dark" : "only light";
      document.querySelector('meta[name="theme-color"]').content = dark ? "#121925" : "#ffffff";
      document.getElementById("themeToggle").setAttribute("aria-pressed", dark ? "true" : "false");
    };
    syncThemeUI();
    document.getElementById("themeToggle").addEventListener("click", () => {
      const next = isDark() ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      try { sessionStorage.setItem("poisson-init-theme", next); } catch (e) {}
      syncThemeUI();
      renderAll();
    });

    const length = 4096;
    const heads = Array.from({ length: 16 }, (_, h) =>
      evalKernelHead(h, 16, 16, length, 2, "poisson")
    );
    initOverview(heads);
    initHeadMap(heads);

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
      const w = Math.floor(rect.width);
      const { stacked, col, gap, left, plot } = depthLayout(w);
      const mx = (clientX - rect.left) * w / rect.width;
      const local = stacked ? mx : mx % (col + gap);
      const b = local < left - 4 || local > left + plot + 4 ? null :
        Math.min(31, Math.max(1, Math.round(1 + (local - left) * 30 / plot)));
      if (b !== state.starveHoverBlock) {
        state.starveHoverBlock = b;
        drawStarve();
      }
    };
    stCanvas.addEventListener("pointerdown", (e) => onStarvePtr(e.clientX));
    stCanvas.addEventListener("pointermove", (e) => {
      if (e.pointerType === "mouse" || e.pointerType === "touch" || e.buttons > 0) onStarvePtr(e.clientX);
    });
    stCanvas.addEventListener("pointerleave", (e) => {
      if (e.pointerType === "touch") return;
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
      const { left: padL, right: padR } = variancePadding;
      const w = Math.floor(rect.width);
      const pw = w - padL - padR;
      const mx = (clientX - rect.left) * w / rect.width;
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

    if (document.fonts) document.fonts.ready.then(renderAll);

    if (typeof ResizeObserver !== "undefined") {
      let rafId = 0;
      const ro = new ResizeObserver(() => {
        if (rafId) cancelAnimationFrame(rafId);
        rafId = requestAnimationFrame(() => {
          rafId = 0;
          renderAll();
        });
      });
      const proseEl = document.querySelector(".prose");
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
