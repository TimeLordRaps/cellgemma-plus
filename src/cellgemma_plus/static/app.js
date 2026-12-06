(() => {
  "use strict";

  const state = {
    data: null,
    activeTab: "overview",
    regime: "k562_512",
    metric: "pearson_delta",
    selectedExplorer: "AQR_2048",
    selectedFsmKey: "AQR_2048",
    tau: 1.0,
    residualWeight: 0.5,
    alpha: 0.2,
    useBioKd: true,
    geneFilter: "",
    cellFilter: "all",
    modelReady: false,
    canvasHits: new Map(),
    liveResult: null,
  };

  const els = {};

  function $(id) {
    return document.getElementById(id);
  }

  function themePalette() {
    const cs = getComputedStyle(document.documentElement);
    const g = (v, fb) => cs.getPropertyValue(v).trim() || fb;
    return {
      bg: g("--bg", "#070b12"),
      surface: g("--surface", "#0d131f"),
      surface2: g("--surface-2", "#121a2a"),
      border: g("--border", "rgba(148,163,184,0.14)"),
      borderStrong: g("--border-strong", "rgba(148,163,184,0.28)"),
      text: g("--text", "#f1f5f9"),
      muted: g("--muted", "#94a3b8"),
      dim: g("--dim", "#64748b"),
      emerald: g("--emerald", "#10b981"),
      cyan: g("--cyan", "#38bdf8"),
      amber: g("--amber", "#f59e0b"),
      rose: g("--rose", "#f43f5e"),
      slate: g("--slate", "#64748b"),
    };
  }

  function fmt(v, d = 4) {
    if (v === null || v === undefined || Number.isNaN(v)) return "—";
    return (v >= 0 ? "+" : "") + Number(v).toFixed(d);
  }

  function fmtPlain(v, d = 4) {
    if (v === null || v === undefined || Number.isNaN(v)) return "—";
    return Number(v).toFixed(d);
  }

  function bioKdDelta(x0, alpha) {
    const safeX0 = Math.max(0, x0);
    const delta = Math.log1p(alpha * Math.expm1(safeX0)) - safeX0;
    return Math.max(-safeX0, Math.min(0, delta));
  }

  function safePearson(a, b) {
    const n = Math.min(a.length, b.length);
    if (n < 2) return 0;
    let ma = 0, mb = 0;
    for (let i = 0; i < n; i++) { ma += a[i]; mb += b[i]; }
    ma /= n; mb /= n;
    let num = 0, da = 0, db = 0;
    for (let i = 0; i < n; i++) {
      const x = a[i] - ma, y = b[i] - mb;
      num += x * y; da += x * x; db += y * y;
    }
    const denom = Math.sqrt(da * db);
    return denom > 1e-12 ? num / denom : 0;
  }

  function setupCanvas(canvas, cssHeight) {
    const dpr = Math.max(1, window.devicePixelRatio || 1);
    const parent = canvas.parentElement;
    const width = Math.max(300, parent ? parent.clientWidth : 720);
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(cssHeight * dpr);
    canvas.style.height = cssHeight + "px";
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, width, height: cssHeight };
  }

  function showTooltip(ev, title, rows) {
    const tip = els.tooltip;
    let html = `<div style="font-weight:700;margin-bottom:4px" class="mono">${escapeHtml(title)}</div>`;
    for (const [k, v] of rows) {
      html += `<div style="display:flex;justify-content:space-between;gap:14px;color:var(--muted)"><span>${escapeHtml(k)}</span><span class="mono" style="color:var(--text)">${escapeHtml(v)}</span></div>`;
    }
    tip.innerHTML = html;
    tip.classList.remove("hidden");
    const pad = 14;
    const rect = tip.getBoundingClientRect();
    let x = ev.clientX + 16;
    let y = ev.clientY - 10;
    if (x + rect.width + pad > window.innerWidth) x = ev.clientX - rect.width - 14;
    if (y + rect.height + pad > window.innerHeight) y = window.innerHeight - rect.height - pad;
    tip.style.left = Math.max(8, x) + "px";
    tip.style.top = Math.max(8, y) + "px";
  }

  function hideTooltip() {
    els.tooltip.classList.add("hidden");
  }

  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function boxesOverlap(a, b, gap = 4) {
    return !(a.x + a.w + gap < b.x || b.x + b.w + gap < a.x || a.y + a.h + gap < b.y || b.y + b.h + gap < a.y);
  }

  function placeCleanLabels(ctx, candidates, bounds, pal, offsets = null) {
    const tries = offsets || [
      [8, -6], [8, 12], [-8, -6], [-8, 12],
      [14, -18], [14, 22], [-14, -18], [-14, 22],
      [22, -28], [22, 32], [-22, -28], [-22, 32],
    ];
    ctx.save();
    ctx.font = '600 10.5px "JetBrains Mono", Consolas, monospace';
    const placed = [];
    for (const c of candidates) {
      const tw = ctx.measureText(c.text).width;
      const th = 14;
      let chosen = null;
      for (const [dx, dy] of tries) {
        const alignRight = dx < 0;
        const rawX = alignRight ? c.px + dx - tw : c.px + dx;
        const bx = Math.max(bounds.left, Math.min(bounds.right - tw - 6, rawX));
        const by = Math.max(bounds.top, Math.min(bounds.bottom - th, c.py + dy - 11));
        const box = { x: bx - 3, y: by, w: tw + 6, h: th };
        if (placed.every(p => !boxesOverlap(box, p, 3))) {
          chosen = { ...box, textX: bx, textY: by + 11, cx: c.px, cy: c.py, text: c.text, col: c.col || pal.text };
          break;
        }
      }
      if (!chosen) continue;
      placed.push(chosen);
    }

    for (const p of placed) {
      const midX = p.x + p.w * 0.5, midY = p.y + p.h * 0.5;
      if (Math.hypot(midX - p.cx, midY - p.cy) > 18) {
        ctx.strokeStyle = pal.borderStrong;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(p.cx, p.cy);
        ctx.lineTo(p.cx < midX ? p.x : p.x + p.w, midY);
        ctx.stroke();
      }
      ctx.fillStyle = pal.surface;
      ctx.globalAlpha = 0.86;
      ctx.beginPath();
      ctx.roundRect(p.x, p.y, p.w, p.h, 4);
      ctx.fill();
      ctx.globalAlpha = 1;
      ctx.fillStyle = p.col;
      ctx.textAlign = "left";
      ctx.fillText(p.text, p.textX, p.textY);
    }
    ctx.restore();
  }

  function drawChartLegend(ctx, entries, rightX, topY, pal) {
    ctx.save();
    ctx.font = '11px Inter, -apple-system, sans-serif';
    const gap = 14;
    const widths = entries.map(e => 12 + ctx.measureText(e.label).width);
    const totalW = widths.reduce((a, b) => a + b, 0) + Math.max(0, entries.length - 1) * gap;
    let x = Math.max(12, rightX - totalW);
    for (let i = 0; i < entries.length; i++) {
      const e = entries[i];
      ctx.fillStyle = e.color;
      if (e.shape === "cross") {
        ctx.font = 'bold 11px sans-serif';
        ctx.textAlign = "center";
        ctx.fillText("✕", x + 4, topY + 4);
      } else if (e.shape === "line") {
        ctx.strokeStyle = e.color;
        ctx.lineWidth = 2.4;
        ctx.beginPath(); ctx.moveTo(x - 1, topY); ctx.lineTo(x + 9, topY); ctx.stroke();
      } else {
        ctx.beginPath(); ctx.arc(x + 4, topY, 3.8, 0, Math.PI * 2); ctx.fill();
      }
      ctx.font = '11px Inter, -apple-system, sans-serif';
      ctx.fillStyle = pal.muted;
      ctx.textAlign = "left";
      ctx.fillText(e.label, x + 12, topY + 3.5);
      x += widths[i] + gap;
    }
    ctx.restore();
  }

  function bindCanvasHover(canvas) {
    canvas.addEventListener("mousemove", (ev) => {
      const hits = state.canvasHits.get(canvas.id) || [];
      if (!hits.length) { hideTooltip(); return; }
      const rect = canvas.getBoundingClientRect();
      const mx = ev.clientX - rect.left;
      const my = ev.clientY - rect.top;
      let best = null, bestDist = 18;
      for (const h of hits) {
        if (h.kind === "rect") {
          if (mx >= h.x && mx <= h.x + h.w && my >= h.y && my <= h.y + h.h) {
            best = h; break;
          }
        } else {
          const d = Math.hypot(mx - h.x, my - h.y);
          if (d < bestDist) { bestDist = d; best = h; }
        }
      }
      if (best) showTooltip(ev, best.title, best.rows);
      else hideTooltip();
    });
    canvas.addEventListener("mouseleave", hideTooltip);
  }

  // ---------- OVERVIEW REGIME ADAPTER ----------
  function getRegimeRows() {
    const d = state.data;
    if (!d) return [];
    if (state.regime === "k562_512") {
      const s = d.k562_pooled_14;
      return [
        { arm: "raw", label: "Raw CellGemma (T=0.7, free)", role: "amber", ...s.raw_cellgemma_readme_t0p7 },
        { arm: "ms", label: "Mean-Shift Baseline (No LLM)", role: "slate", ...s.mean_shift_baseline },
        { arm: "k4", label: "PB + O(1) FSM + K=4 Mean", role: "dim", ...s.system_pb_vstd_k4_mean_lfc },
        { arm: "wiener0", label: "CellGemma+ Wiener (Zero-Fit)", role: "cyan", ...s.system_wiener_zero_fit },
        { arm: "oof_nokd", label: "CellGemma+ LOO (No KD Prior)", role: "emerald", ...s.pooled14_oof_wiener_no_kd },
        { arm: "oof_kd", label: "CellGemma+ LOO (+KD Prior)", role: "emerald", ...s.pooled14_oof_wiener_plus_kd },
        ...(s.nested_loo_calibrated_biokd ? [{ arm: "nested_cal", label: "CellGemma+ Nested LOO-CV", role: "emerald", ...s.nested_loo_calibrated_biokd }] : []),
      ];
    }
    if (state.regime === "c1_to_c2") {
      const zs = d.k562_c1_to_c2_zeroshot;
      const rawC2 = Object.values(d.k562_c2_per_pert).map(p => p.raw_cellgemma_readme_t0p7);
      const msC2 = Object.values(d.k562_c2_per_pert).map(p => p.mean_shift_baseline);
      const wfC2 = Object.values(d.k562_c2_per_pert).map(p => p.system_wiener_zero_fit);
      const avg = (arr, k) => arr.reduce((acc, r) => acc + Number(r[k] || 0), 0) / arr.length;
      const zNokd = zs.c1_fit_to_c2_zero_shot_no_kd.cohort2_summary;
      const zKd = zs.c1_fit_to_c2_zero_shot_plus_kd.cohort2_summary;
      return [
        { label: "Raw CellGemma (T=0.7, free)", role: "amber", pearson_delta: avg(rawC2, "pearson_delta"), deg50_pearson: avg(rawC2, "deg50_pearson"), deg50_pearson_excl_target: zs.raw_t0p7_c2_deg50_excl_target, precision_at_50: avg(rawC2, "precision_at_50"), rmse: avg(rawC2, "rmse"), wins_vs_raw_t0p7: 0, n_perts: 6 },
        { label: "Mean-Shift Baseline (No LLM)", role: "slate", pearson_delta: avg(msC2, "pearson_delta"), deg50_pearson: avg(msC2, "deg50_pearson"), deg50_pearson_excl_target: zs.mean_shift_c2_deg50_excl_target, precision_at_50: avg(msC2, "precision_at_50"), rmse: avg(msC2, "rmse"), wins_vs_raw_t0p7: 5, n_perts: 6 },
        { label: "CellGemma+ Wiener (Zero-Fit)", role: "cyan", pearson_delta: avg(wfC2, "pearson_delta"), deg50_pearson: avg(wfC2, "deg50_pearson"), deg50_pearson_excl_target: zs.wiener_zero_fit_c2_deg50_excl_target, precision_at_50: avg(wfC2, "precision_at_50"), rmse: avg(wfC2, "rmse"), wins_vs_raw_t0p7: 6, n_perts: 6 },
        { label: "Zero-Shot C1→C2 (No KD Prior)", role: "emerald", ...zNokd },
        { label: "Zero-Shot C1→C2 (+KD Prior)", role: "emerald", ...zKd },
      ];
    }
    if (state.regime === "k562_2048") {
      const s = d.k562_2048.summary;
      return [
        { label: "Raw CellGemma (2048t, free)", role: "amber", ...s.raw_cellgemma_readme_t0p7_2048, wins_vs_raw_t0p7: 0 },
        { label: "Mean-Shift Baseline (No LLM)", role: "slate", ...s.mean_shift_baseline, wins_vs_raw_t0p7: s.mean_shift_baseline.wins_vs_raw_t0p7_2048 },
        { label: "PB + O(1) FSM Single (2048t)", role: "dim", ...s.system_pb_fsm_single_t0p7_2048, wins_vs_raw_t0p7: s.system_pb_fsm_single_t0p7_2048.wins_vs_raw_t0p7_2048 },
        { label: "CellGemma+ Wiener Native (0-Fit)", role: "cyan", ...s.system_wiener_native_len_2048, wins_vs_raw_t0p7: s.system_wiener_native_len_2048.wins_vs_raw_t0p7_2048 },
        { label: "CellGemma+ Wiener Floor550 (0-Fit)", role: "emerald", ...s.system_wiener_floor550_2048, wins_vs_raw_t0p7: s.system_wiener_floor550_2048.wins_vs_raw_t0p7_2048 },
        { label: "CellGemma+ + BioKD α=0.20 (0-Fit)", role: "emerald", ...s.system_wiener_floor550_biokd_2048, wins_vs_raw_t0p7: s.system_wiener_floor550_biokd_2048.wins_vs_raw_t0p7_2048 },
      ];
    }
    const mc = d.multicell.pooled_cross_cell_summary;
    return [
      { label: "Mean-Shift Baseline (No LLM)", role: "slate", ...mc.mean_shift_baseline, wins_vs_raw_t0p7: mc.mean_shift_baseline.wins_vs_raw },
      { label: "Raw CellGemma (PB Prompt, free)", role: "amber", ...mc.raw_t0p7_pseudobulk_unconstrained, wins_vs_raw_t0p7: 0 },
      { label: "CellGemma+ Wiener (0-Fit)", role: "cyan", ...mc.system_wiener_zero_fit, wins_vs_raw_t0p7: mc.system_wiener_zero_fit.wins_vs_raw },
      { label: "CellGemma+ Wiener + BioKD (0-Fit)", role: "emerald", ...mc.system_wiener_biokd_zero_fit, wins_vs_raw_t0p7: mc.system_wiener_biokd_zero_fit.wins_vs_raw },
      { label: "Zero-Shot K562→Cells (No KD)", role: "emerald", ...mc.k562_fit_zeroshot_no_kd, wins_vs_raw_t0p7: mc.k562_fit_zeroshot_no_kd.wins_vs_raw },
      { label: "Zero-Shot K562→Cells (+BioKD)", role: "emerald", ...mc.k562_fit_zeroshot_biokd, wins_vs_raw_t0p7: mc.k562_fit_zeroshot_biokd.wins_vs_raw },
    ];
  }

  function syncHeroKpis() {
    const d = state.data;
    const grid = $("overview-kpi-grid");
    if (!d || !grid) return;
    const p14 = d.k562_pooled_14 || {};
    const raw14 = p14.raw_cellgemma_readme_t0p7 || {};
    const ms14 = p14.mean_shift_baseline || {};
    const oofKd = p14.pooled14_oof_wiener_plus_kd || {};
    const s2048 = (d.k562_2048 && d.k562_2048.summary) || {};
    const zf2048 = s2048.system_wiener_floor550_biokd_2048 || {};
    const nf2048 = s2048.system_wiener_native_len_2048 || {};
    const raw2048 = s2048.raw_cellgemma_readme_t0p7_2048 || {};
    const mc = (d.multicell && d.multicell.pooled_cross_cell_summary) || {};
    const mcBio = mc.k562_fit_zeroshot_biokd || {};
    const mcRaw = mc.raw_t0p7_pseudobulk_unconstrained || {};
    const vmeta = (d.meta && d.meta.vstd_14_perts_512) || {};
    const mcRmseGain = mcRaw.rmse ? (((mcRaw.rmse - mcBio.rmse) / mcRaw.rmse) * 100).toFixed(1) : "10.6";

    grid.innerHTML = `
      <article class="kpi-card accent-emerald">
        <div class="kpi-label">K562 Pooled Pearson Δ (N=${oofKd.n_perts ?? 14})</div>
        <div class="kpi-value mono">${fmt(oofKd.pearson_delta, 4)}</div>
        <div class="kpi-delta">vs <code>${fmt(raw14.pearson_delta, 4)}</code> Raw (<strong>${oofKd.wins_vs_raw_t0p7 ?? 13}/${oofKd.n_perts ?? 14} wins</strong>) · Mean-Shift <code>${fmt(ms14.pearson_delta, 4)}</code></div>
      </article>
      <article class="kpi-card accent-cyan">
        <div class="kpi-label">2048-Token Zero-Fit Pearson Δ (N=${zf2048.n_perts ?? 4})</div>
        <div class="kpi-value mono">${fmt(zf2048.pearson_delta, 4)}</div>
        <div class="kpi-delta"><strong>${fmt(zf2048.gain_vs_raw_t0p7_2048, 4)}</strong> vs Raw <code>${fmt(raw2048.pearson_delta, 4)}</code> (<strong>${zf2048.wins_vs_raw_t0p7_2048 ?? 4}/${zf2048.n_perts ?? 4} wins</strong>, <code>${fmt(nf2048.pearson_delta, 4)}</code> no floor)</div>
      </article>
      <article class="kpi-card accent-emerald">
        <div class="kpi-label">Cross-Cell Zero-Shot (K562→3 Lines)</div>
        <div class="kpi-value mono">${mcBio.wins_vs_raw ?? 12} / ${mcBio.n_perts ?? 12}</div>
        <div class="kpi-delta"><code>${fmt(mcBio.pearson_delta, 4)}</code> vs <code>${fmt(mcRaw.pearson_delta, 4)}</code> PB Raw · <strong>-${mcRmseGain}%</strong> RMSE</div>
      </article>
      <article class="kpi-card accent-amber">
        <div class="kpi-label">Grammar Loop Prevention</div>
        <div class="kpi-value mono">${vmeta.pb_vstd_k4_vetoed_total ?? 773} vetoed</div>
        <div class="kpi-delta">Blocked <code>${vmeta.raw_t0p7_overwritten_slots_total ?? 40}</code> raw overwrites (512t) &amp; <code>31–35</code>/run (capped 2048t)</div>
      </article>
    `;
  }

  function renderOverview() {
    syncHeroKpis();
    const rows = getRegimeRows();
    const pal = themePalette();
    const canvas = $("canvas-overview-bars");
    const parentW = canvas.parentElement ? canvas.parentElement.clientWidth : 720;
    const compact = parentW < 540;
    const rowH = compact ? 52 : 44;
    const padT = 20;
    const padB = 34;
    const h = padT + rows.length * rowH + padB;
    const { ctx, width, height } = setupCanvas(canvas, h);
    ctx.clearRect(0, 0, width, height);

    const padL = compact ? 12 : Math.min(255, Math.round(width * 0.34));
    const padR = compact ? 74 : 76;
    const pw = Math.max(80, width - padL - padR);
    const key = state.metric;
    const vals = rows.map((r) => Number(r[key] || 0));
    const maxV = Math.max(...vals.map((v) => Math.abs(v)), 0.05) * 1.14;

    ctx.font = '11px "JetBrains Mono", monospace';
    ctx.textAlign = "center";
    for (let i = 0; i <= 4; i++) {
      const gx = padL + (i / 4) * pw;
      const tv = (i / 4) * maxV;
      ctx.strokeStyle = pal.border;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(gx, padT);
      ctx.lineTo(gx, height - padB);
      ctx.stroke();
      ctx.fillStyle = pal.dim;
      ctx.fillText(tv.toFixed(2), gx, height - 12);
    }

    const hits = [];
    rows.forEach((r, i) => {
      const y = padT + i * rowH;
      const val = Number(r[key] || 0);
      const bw = Math.max(2, (Math.max(0, val) / maxV) * pw);
      const color = pal[r.role] || pal.emerald;
      const barY = compact ? y + 20 : y + 7;
      const barH = compact ? 18 : 22;

      ctx.fillStyle = pal.text;
      ctx.font = compact ? '600 11.5px Inter, sans-serif' : '12.5px Inter, -apple-system, sans-serif';
      if (compact) {
        ctx.textAlign = "left";
        ctx.fillText(r.label, padL, y + 13, width - padL - 10);
      } else {
        ctx.textAlign = "right";
        ctx.fillText(r.label, padL - 14, y + 23, padL - 22);
      }

      ctx.fillStyle = pal.surface2;
      ctx.beginPath();
      ctx.roundRect(padL, barY, pw, barH, 6);
      ctx.fill();

      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.roundRect(padL, barY, bw, barH, 6);
      ctx.fill();

      ctx.fillStyle = pal.text;
      ctx.font = '600 12px "JetBrains Mono", monospace';
      ctx.textAlign = "left";
      ctx.fillText((key === "rmse" || key === "precision_at_50" ? fmtPlain(val, 4) : fmt(val, 4)), padL + bw + 8, barY + (compact ? 13 : 15));

      const tipRows = [
        ["Pearson Δ", fmt(r.pearson_delta, 4)],
        ["DEG50", fmt(r.deg50_pearson, 4)],
        ["DEG50 (No Target)", r.deg50_pearson_excl_target != null ? fmt(r.deg50_pearson_excl_target, 4) : "—"],
        ["Prec@50", fmtPlain(r.precision_at_50, 3)],
        ["RMSE", fmtPlain(r.rmse, 4)],
        ["Wins vs Raw", `${r.wins_vs_raw_t0p7 ?? "—"}/${r.n_perts ?? "?"}`],
      ];
      if (r.paired_gain_vs_raw_ci95 && r.role !== "amber") {
        const gci = r.paired_gain_vs_raw_ci95;
        tipRows.push(["Δ vs Raw (95% CI)", `[${fmt(gci.ci_low, 4)}, ${fmt(gci.ci_high, 4)}]`]);
      }
      hits.push({
        kind: "rect",
        x: padL,
        y: y + 4,
        w: pw,
        h: 28,
        title: r.label,
        rows: tipRows,
      });
    });
    state.canvasHits.set(canvas.id, hits);

    const thead = $("overview-table").querySelector("thead");
    const tbody = $("overview-table").querySelector("tbody");
    thead.innerHTML = `<tr>
      <th>Method / Configuration</th>
      <th class="num">Pearson Δ</th>
      <th class="num">DEG50</th>
      <th class="num">DEG50 (No Tgt)</th>
      <th class="num">Prec@50</th>
      <th class="num">RMSE ↓</th>
      <th class="num">Wins vs Raw</th>
    </tr>`;
    const bestP = Math.max(...rows.map(r => Number(r.pearson_delta || -9)));
    const bestRmse = Math.min(...rows.map(r => Number(r.rmse || 99)));
    tbody.innerHTML = rows.map(r => {
      const pBest = Math.abs((r.pearson_delta || 0) - bestP) < 1e-6;
      const rmseBest = Math.abs((r.rmse || 99) - bestRmse) < 1e-6;
      const winText = r.role === "amber" ? '<span class="badge warn">Baseline</span>'
        : `<span class="badge win">${r.wins_vs_raw_t0p7 ?? "—"}/${r.n_perts ?? "?"}</span>`;
      const exclTxt = r.deg50_pearson_excl_target != null ? fmt(r.deg50_pearson_excl_target, 4) : "—";
      return `<tr>
        <td><strong>${escapeHtml(r.label)}</strong></td>
        <td class="num ${pBest ? "text-emerald" : ""}">${fmt(r.pearson_delta, 4)}</td>
        <td class="num">${fmt(r.deg50_pearson, 4)}</td>
        <td class="num">${exclTxt}</td>
        <td class="num">${fmtPlain(r.precision_at_50, 3)}</td>
        <td class="num ${rmseBest ? "text-cyan" : ""}">${fmtPlain(r.rmse, 4)}</td>
        <td class="num">${winText}</td>
      </tr>`;
    }).join("");
  }

  // ---------- WIENER & VOLCANO LAB ----------
  function computeLiveExplorerMetrics() {
    const exp = state.data.gene_explorers[state.selectedExplorer];
    if (!exp) return null;
    const genes = exp.genes;
    const obsArr = [], rawArr = [], plusArr = [];
    const enriched = genes.map((row) => {
      const mu = row.mu_res;
      const v = Math.max(0, row.var_res);
      const gate = (mu * mu) / (mu * mu + state.tau * v + 1e-8);
      let pred = row.mean_shift + state.residualWeight * mu * gate;
      if (state.useBioKd && row.is_target) {
        pred = bioKdDelta(row.ctrl_expr, state.alpha);
      }
      pred = Math.max(-row.ctrl_expr, pred);
      obsArr.push(row.obs_lfc);
      rawArr.push(row.raw_lfc);
      plusArr.push(pred);
      return { ...row, gate, plus_lfc: pred };
    });

    const sqErr = (arr) => Math.sqrt(arr.reduce((s, v, i) => s + (v - obsArr[i]) ** 2, 0) / arr.length);
    const topK = Math.min(25, obsArr.length);
    const obsIdx = obsArr.map((v, i) => [Math.abs(v), i]).sort((a, b) => b[0] - a[0]).slice(0, topK).map(x => x[1]);
    const plusIdx = new Set(plusArr.map((v, i) => [Math.abs(v), i]).sort((a, b) => b[0] - a[0]).slice(0, topK).map(x => x[1]));
    const rawIdx = new Set(rawArr.map((v, i) => [Math.abs(v), i]).sort((a, b) => b[0] - a[0]).slice(0, topK).map(x => x[1]));
    const precPlus = obsIdx.filter(i => plusIdx.has(i)).length / topK;
    const precRaw = obsIdx.filter(i => rawIdx.has(i)).length / topK;
    const pPlus = safePearson(plusArr, obsArr);
    const pRaw = safePearson(rawArr, obsArr);
    const degPlus = safePearson(obsIdx.map(i => plusArr[i]), obsIdx.map(i => obsArr[i]));
    const degRaw = safePearson(obsIdx.map(i => rawArr[i]), obsIdx.map(i => obsArr[i]));

    return {
      exp,
      enriched,
      summary: {
        pPlus, pRaw, degPlus, degRaw, precPlus, precRaw,
        rmsePlus: sqErr(plusArr), rmseRaw: sqErr(rawArr),
        meanGate: enriched.reduce((s, r) => s + r.gate, 0) / enriched.length,
        suppressed: enriched.filter(r => Math.abs(r.mu_res) > 1e-4 && r.gate < 0.5).length,
      },
    };
  }

  function renderWienerLab() {
    const res = computeLiveExplorerMetrics();
    if (!res) return;
    const { exp, enriched, summary } = res;
    $("val-tau").textContent = state.tau.toFixed(2);
    $("val-weight").textContent = state.residualWeight.toFixed(2);
    $("val-alpha").textContent = state.alpha.toFixed(2);
    $("bio-alpha-readout").textContent = `α = ${state.alpha.toFixed(2)}`;

    const diffP = summary.pPlus - summary.pRaw;
    $("wiener-live-metrics").innerHTML = `
      <div class="kpi-card accent-emerald">
        <div class="kpi-label">Active Gene Subset Pearson Δ (90 genes)</div>
        <div class="kpi-value mono">${fmt(summary.pPlus, 4)}</div>
        <div class="kpi-delta">vs Raw <code>${fmt(summary.pRaw, 4)}</code> (<strong class="${diffP >= 0 ? "text-emerald" : "text-rose"}">${fmt(diffP, 4)}</strong>)</div>
      </div>
      <div class="kpi-card accent-cyan">
        <div class="kpi-label">Top-25 DEG Pearson</div>
        <div class="kpi-value mono">${fmt(summary.degPlus, 4)}</div>
        <div class="kpi-delta">vs Raw <code>${fmt(summary.degRaw, 4)}</code></div>
      </div>
      <div class="kpi-card accent-emerald">
        <div class="kpi-label">Top-25 Recall &amp; Mean Gate</div>
        <div class="kpi-value mono">${fmtPlain(summary.precPlus, 2)}</div>
        <div class="kpi-delta">Raw <code>${fmtPlain(summary.precRaw, 2)}</code> · Suppressed <strong>${summary.suppressed}</strong> noisy genes</div>
      </div>
      <div class="kpi-card accent-amber">
        <div class="kpi-label">Subset RMSE ↓</div>
        <div class="kpi-value mono">${fmtPlain(summary.rmsePlus, 4)}</div>
        <div class="kpi-delta">vs Raw <code>${fmtPlain(summary.rmseRaw, 4)}</code></div>
      </div>
    `;

    // 1. Volcano SNR Gate Canvas
    const pal = themePalette();
    const volCanvas = $("canvas-volcano");
    const vc = setupCanvas(volCanvas, 376);
    const padL = 52, padR = 20, padT = 36, padB = 38;
    const pw = vc.width - padL - padR, ph = vc.height - padT - padB;
    const maxMu = Math.max(...enriched.map(r => Math.abs(r.mu_res)), 0.1) * 1.1;

    vc.ctx.clearRect(0, 0, vc.width, vc.height);
    drawChartLegend(
      vc.ctx,
      [
        { color: pal.cyan, label: "Target" },
        { color: pal.emerald, label: "Gate ≥ 0.65" },
        { color: pal.amber, label: "Shrunk Noise (<0.35)" },
      ],
      vc.width - padR,
      14,
      pal
    );

    for (let t = 0; t <= 4; t++) {
      const gy = padT + (1 - t / 4) * ph;
      vc.ctx.strokeStyle = pal.border;
      vc.ctx.beginPath(); vc.ctx.moveTo(padL, gy); vc.ctx.lineTo(padL + pw, gy); vc.ctx.stroke();
      vc.ctx.fillStyle = pal.dim;
      vc.ctx.font = '11px "JetBrains Mono", monospace';
      vc.ctx.textAlign = "right";
      vc.ctx.fillText((t / 4).toFixed(2), padL - 8, gy + 4);
    }
    const midX = padL + 0.5 * pw;
    vc.ctx.strokeStyle = pal.borderStrong;
    vc.ctx.setLineDash([4, 4]);
    vc.ctx.beginPath(); vc.ctx.moveTo(midX, padT); vc.ctx.lineTo(midX, padT + ph); vc.ctx.stroke();
    vc.ctx.setLineDash([]);

    const volHits = [];
    const labelCandidates = [];
    const labelPool = [...enriched]
      .sort((a, b) => (b.is_target ? 100 : Math.abs(b.mu_res) * (0.3 + b.gate)) - (a.is_target ? 100 : Math.abs(a.mu_res) * (0.3 + a.gate)))
      .slice(0, 12);
    const labelSet = new Set(labelPool.map(x => x.gene));

    for (const r of enriched) {
      const cx = padL + ((r.mu_res + maxMu) / (2 * maxMu)) * pw;
      const cy = padT + (1 - r.gate) * ph;
      let fill = pal.slate, rad = 3.8, op = 0.6;
      if (r.is_target) { fill = pal.cyan; rad = 6.5; op = 0.96; }
      else if (r.gate >= 0.65 && Math.abs(r.mu_res) > 0.04) { fill = pal.emerald; rad = 5.0; op = 0.9; }
      else if (r.gate < 0.35 && Math.abs(r.mu_res) > 0.01) { fill = pal.amber; rad = 4.2; op = 0.8; }

      vc.ctx.save();
      vc.ctx.globalAlpha = op;
      vc.ctx.fillStyle = fill;
      vc.ctx.beginPath(); vc.ctx.arc(cx, cy, rad, 0, Math.PI * 2); vc.ctx.fill();
      vc.ctx.restore();

      if (labelSet.has(r.gene)) {
        labelCandidates.push({ px: cx, py: cy, text: r.gene, col: r.is_target ? pal.cyan : pal.text, prio: r.is_target ? 100 : Math.abs(r.mu_res) });
      }
      volHits.push({
        kind: "point", x: cx, y: cy, title: r.gene + (r.is_target ? " (TARGET)" : ""),
        rows: [
          ["Truth Δ", fmt(r.obs_lfc, 4)],
          ["CellGemma+ Δ", fmt(r.plus_lfc, 4)],
          ["Raw Δ", fmt(r.raw_lfc, 4)],
          ["μ_res", fmt(r.mu_res, 4)],
          ["Wiener Gate", fmtPlain(r.gate, 3)],
        ],
      });
    }
    labelCandidates.sort((a, b) => b.prio - a.prio);
    placeCleanLabels(
      vc.ctx,
      labelCandidates,
      { left: padL + 4, right: vc.width - padR - 4, top: padT - 4, bottom: vc.height - padB },
      pal,
      [
        [8, 12], [-8, 12], [10, 22], [-10, 22], [12, 34], [-12, 34],
        [8, -6], [-8, -6], [24, 18], [-24, 18], [16, 46], [-16, 46],
      ]
    );
    vc.ctx.fillStyle = pal.dim;
    vc.ctx.font = '11px Inter, sans-serif';
    vc.ctx.textAlign = "center";
    vc.ctx.fillText("Ensemble Mean Residual μ_res (log1p CP10k)", padL + pw / 2, vc.height - 10);
    state.canvasHits.set(volCanvas.id, volHits);

    // 2. Top-24 Waterfall Canvas
    const wfCanvas = $("canvas-waterfall");
    const sortedTop = [...enriched].sort((a, b) => Math.abs(b.obs_lfc) - Math.abs(a.obs_lfc)).slice(0, 18);
    const wfRowH = 22;
    const wf = setupCanvas(wfCanvas, 42 + sortedTop.length * wfRowH + 20);
    const wCompact = wf.width < 460;
    const wPadL = wCompact ? 76 : 94, wPadR = wCompact ? 54 : 64, wPadT = 18;
    const wPw = wf.width - wPadL - wPadR;
    const wMidX = wPadL + 0.5 * wPw;
    const lim = Math.max(...sortedTop.flatMap(r => [Math.abs(r.obs_lfc), Math.abs(r.plus_lfc), Math.abs(r.raw_lfc)]), 0.15) * 1.15;

    wf.ctx.clearRect(0, 0, wf.width, wf.height);
    wf.ctx.strokeStyle = pal.borderStrong;
    wf.ctx.beginPath(); wf.ctx.moveTo(wMidX, wPadT); wf.ctx.lineTo(wMidX, wf.height - 16); wf.ctx.stroke();

    const wfHits = [];
    sortedTop.forEach((r, idx) => {
      const y = wPadT + idx * wfRowH;
      const bw = (Math.abs(r.plus_lfc) / lim) * (0.5 * wPw);
      const bx = r.plus_lfc >= 0 ? wMidX : wMidX - bw;
      wf.ctx.fillStyle = r.is_target ? pal.cyan : (r.plus_lfc >= 0 ? pal.emerald : pal.cyan);
      wf.ctx.beginPath(); wf.ctx.roundRect(bx, y + 4, Math.max(2, bw), 13, 3); wf.ctx.fill();

      // Raw ring
      const rx = wMidX + (r.raw_lfc / lim) * (0.5 * wPw);
      wf.ctx.strokeStyle = pal.amber;
      wf.ctx.lineWidth = 1.6;
      wf.ctx.beginPath(); wf.ctx.arc(rx, y + 10.5, 3.8, 0, Math.PI * 2); wf.ctx.stroke();

      // Truth diamond
      const ox = wMidX + (r.obs_lfc / lim) * (0.5 * wPw);
      wf.ctx.fillStyle = pal.rose;
      wf.ctx.beginPath();
      wf.ctx.moveTo(ox, y + 5.5); wf.ctx.lineTo(ox + 4.8, y + 10.5);
      wf.ctx.lineTo(ox, y + 15.5); wf.ctx.lineTo(ox - 4.8, y + 10.5);
      wf.ctx.closePath(); wf.ctx.fill();

      wf.ctx.fillStyle = r.is_target ? pal.cyan : pal.text;
      wf.ctx.font = '11.5px "JetBrains Mono", monospace';
      wf.ctx.textAlign = "right";
      wf.ctx.fillText(r.gene, wPadL - 8, y + 14.5);

      wf.ctx.fillStyle = pal.muted;
      wf.ctx.font = '11px "JetBrains Mono", monospace';
      wf.ctx.textAlign = "right";
      wf.ctx.fillText(fmt(r.plus_lfc, 3), wf.width - 8, y + 14.5);

      wfHits.push({
        kind: "rect", x: wPadL, y: y + 2, w: wPw, h: 18,
        title: r.gene,
        rows: [
          ["Experimental Truth", fmt(r.obs_lfc, 4)],
          ["CellGemma+", fmt(r.plus_lfc, 4)],
          ["Raw CellGemma", fmt(r.raw_lfc, 4)],
          ["Wiener Gate", fmtPlain(r.gate, 3)],
        ],
      });
    });
    state.canvasHits.set(wfCanvas.id, wfHits);

    // 3. Gene table
    const filt = state.geneFilter.trim().toUpperCase();
    const tableRows = enriched.filter(r => !filt || r.gene.includes(filt)).slice(0, 60);
    $("wiener-gene-table").querySelector("tbody").innerHTML = tableRows.map(r => `
      <tr>
        <td class="mono">${escapeHtml(r.gene)} ${r.is_target ? '<span class="badge info">TARGET</span>' : ""}</td>
        <td class="num">${fmtPlain(r.ctrl_expr, 3)}</td>
        <td class="num ${r.obs_lfc < 0 ? "text-cyan" : "text-emerald"}">${fmt(r.obs_lfc, 4)}</td>
        <td class="num text-amber">${fmt(r.raw_lfc, 4)}</td>
        <td class="num">${fmt(r.mean_shift, 4)}</td>
        <td class="num">${fmt(r.mu_res, 4)}</td>
        <td class="num">${fmtPlain(r.var_res, 5)}</td>
        <td class="num">${fmtPlain(r.gate, 3)}</td>
        <td class="num"><strong>${fmt(r.plus_lfc, 4)}</strong></td>
      </tr>
    `).join("");
  }

  // ---------- BIOPHYSICS & GRAMMAR FSM ----------
  function renderBiophysicsAndFsm() {
    const pal = themePalette();
    const targets = state.data.k562_targets_biokd;
    const canvas = $("canvas-biophysics");
    const c = setupCanvas(canvas, 376);
    const padL = 52, padR = 22, padT = 36, padB = 38;
    const pw = c.width - padL - padR, ph = c.height - padT - padB;
    const maxX = 1.9, minY = -1.55, maxY = 0.25;
    const px = x => padL + (x / maxX) * pw;
    const py = y => padT + ((maxY - y) / (maxY - minY)) * ph;

    c.ctx.clearRect(0, 0, c.width, c.height);
    drawChartLegend(
      c.ctx,
      [
        { color: pal.cyan, shape: "line", label: `BioKD(α=${state.alpha.toFixed(2)})` },
        { color: pal.emerald, label: "Wet-Lab Target" },
        { color: pal.rose, shape: "cross", label: "Raw Wrong Sign (+)" },
      ],
      c.width - padR,
      14,
      pal
    );

    for (const yt of [-1.5, -1.0, -0.5, 0.0]) {
      const yy = py(yt);
      c.ctx.strokeStyle = yt === 0 ? pal.borderStrong : pal.border;
      c.ctx.beginPath(); c.ctx.moveTo(padL, yy); c.ctx.lineTo(padL + pw, yy); c.ctx.stroke();
      c.ctx.fillStyle = pal.dim; c.ctx.font = '11px "JetBrains Mono", monospace'; c.ctx.textAlign = "right";
      c.ctx.fillText(fmt(yt, 1), padL - 8, yy + 4);
    }

    // Saturation curve for live alpha
    c.ctx.strokeStyle = pal.cyan;
    c.ctx.lineWidth = 2.6;
    c.ctx.beginPath();
    for (let i = 0; i <= 80; i++) {
      const x = (i / 80) * maxX;
      const y = bioKdDelta(x, state.alpha);
      if (i === 0) c.ctx.moveTo(px(x), py(y));
      else c.ctx.lineTo(px(x), py(y));
    }
    c.ctx.stroke();

    const hits = [];
    const bioLabels = [];
    for (const r of targets) {
      const cx = px(r.ctrl_expr), cyObs = py(r.obs_lfc), cyRaw = py(r.raw_lfc);
      c.ctx.strokeStyle = pal.border;
      c.ctx.setLineDash([2, 2]);
      c.ctx.beginPath(); c.ctx.moveTo(cx, cyObs); c.ctx.lineTo(cx, cyRaw); c.ctx.stroke();
      c.ctx.setLineDash([]);

      // Raw marker (X)
      c.ctx.fillStyle = r.raw_lfc > 0 ? pal.rose : pal.amber;
      c.ctx.font = 'bold 12px sans-serif';
      c.ctx.textAlign = "center";
      c.ctx.fillText("✕", cx, cyRaw + 4);

      // True dot
      c.ctx.fillStyle = pal.emerald;
      c.ctx.beginPath(); c.ctx.arc(cx, cyObs, 5.2, 0, Math.PI * 2); c.ctx.fill();

      bioLabels.push({ px: cx, py: cyObs, text: r.pert, col: pal.text });
      hits.push({
        kind: "point", x: cx, y: cyObs, title: `${r.pert} (${r.cohort})`,
        rows: [
          ["Control x₀", fmtPlain(r.ctrl_expr, 4)],
          ["Wet-Lab Target Δ", fmt(r.obs_lfc, 4)],
          [`BioKD(α=${state.alpha.toFixed(2)})`, fmt(bioKdDelta(r.ctrl_expr, state.alpha), 4)],
          ["Raw CellGemma", fmt(r.raw_lfc, 4) + (r.raw_lfc > 0 ? " (WRONG SIGN)" : "")],
        ],
      });
    }
    placeCleanLabels(
      c.ctx,
      bioLabels,
      { left: padL + 4, right: c.width - padR - 4, top: padT, bottom: c.height - padB },
      pal,
      [
        [8, 12], [-8, 14], [12, 24], [-14, 24],
        [8, -8], [-12, -8], [18, 36], [-22, 36],
        [24, -16], [-28, 12], [28, 48], [-32, 48],
      ]
    );
    c.ctx.fillStyle = pal.dim; c.ctx.font = '11px Inter, sans-serif'; c.ctx.textAlign = "center";
    c.ctx.fillText("Basal Control Abundance x₀ (log1p CP10k)", padL + pw / 2, c.height - 10);
    state.canvasHits.set(canvas.id, hits);

    // FSM trace inspector
    const fsmExp = state.data.gene_explorers[state.selectedFsmKey];
    if (!fsmExp) return;
    $("fsm-case-stats").innerHTML = `
      <span class="meta-chip">Case: <strong>${escapeHtml(fsmExp.gene)} (${fsmExp.budget}t)</strong></span>
      <span class="meta-chip">Raw tokens: <strong>${fsmExp.raw_tokens_emitted}</strong> (EOS=${fsmExp.raw_stopped_by_eos ? "Yes" : "No · Hit Limit"})</span>
      <span class="meta-chip text-rose">Overwritten raw slots: <strong>${fsmExp.raw_stats.overwritten_duplicate_or_contradiction_slots}</strong></span>
      <span class="meta-chip text-emerald">FSM Top-1 Vetoes (K=4): <strong>[${fsmExp.fsm_vetoes_per_draw.join(", ")}]</strong></span>
    `;

    const seenRaw = new Set();
    $("raw-token-stream").innerHTML = fsmExp.raw_preview_tokens.map(tok => {
      const sym = tok.slice(1).toUpperCase();
      const isDup = seenRaw.has(sym);
      seenRaw.add(sym);
      return `<span class="tok ${isDup ? "dup" : ""}">${escapeHtml(tok)}</span>`;
    }).join("");

    $("fsm-token-stream").innerHTML = fsmExp.fsm_preview_tokens.map(tok =>
      `<span class="tok clean">${escapeHtml(tok)}</span>`
    ).join("");

    const vList = fsmExp.fsm_veto_examples || [];
    $("veto-examples-list").innerHTML = vList.length
      ? vList.map(v => `
          <div class="veto-item">
            <div>Step <strong>#${v.step}</strong> · State <code>${escapeHtml(v.state)}</code></div>
            <div class="text-amber">Blocked raw top-1: <code>${escapeHtml(v.raw_top1_piece)}</code></div>
          </div>
        `).join("")
      : '<div class="text-muted">No top-1 constraint vetoes occurred on draw 0 for this sequence.</div>';
  }

  // ---------- CROSS-LINEAGE TRANSFER ----------
  function renderMulticell() {
    const mc = state.data.multicell;
    if (!mc) return;
    const cellKeys = state.cellFilter === "all" ? ["hepg2", "jurkat", "rpe1"] : [state.cellFilter];
    const items = [];
    for (const ds of cellKeys) {
      const block = mc.per_cell_line[ds];
      for (const pert of block.perturbations) {
        const sc = block.per_perturbation[pert];
        items.push({
          ds,
          pert,
          ms: sc.mean_shift_baseline.pearson_delta,
          raw: sc.raw_t0p7_pseudobulk_unconstrained.pearson_delta,
          wf0: sc.system_wiener_zero_fit.pearson_delta,
          wfb: sc.system_wiener_biokd_zero_fit.pearson_delta,
          zn: sc.k562_fit_zeroshot_no_kd.pearson_delta,
          zb: sc.k562_fit_zeroshot_biokd.pearson_delta,
        });
      }
    }

    const pal = themePalette();
    const canvas = $("canvas-multicell-slope");
    const c = setupCanvas(canvas, 390);
    const compact = c.width < 520;
    const padL = compact ? 44 : 62, padR = compact ? 112 : 148, padT = 36, padB = 34;
    const pw = Math.max(120, c.width - padL - padR), ph = c.height - padT - padB;
    const minP = -0.25, maxP = 0.95;
    const yAt = v => padT + ((maxP - v) / (maxP - minP)) * ph;

    c.ctx.clearRect(0, 0, c.width, c.height);
    const colMap = { hepg2: pal.emerald, jurkat: pal.cyan, rpe1: "#a78bfa" };
    drawChartLegend(
      c.ctx,
      [
        { color: colMap.hepg2, label: "HepG2" },
        { color: colMap.jurkat, label: "Jurkat" },
        { color: colMap.rpe1, label: "RPE1" },
      ],
      c.width - 14,
      14,
      pal
    );

    for (const yt of [-0.2, 0.0, 0.2, 0.4, 0.6, 0.8]) {
      const yy = yAt(yt);
      c.ctx.strokeStyle = yt === 0 ? pal.borderStrong : pal.border;
      c.ctx.beginPath(); c.ctx.moveTo(padL, yy); c.ctx.lineTo(padL + pw, yy); c.ctx.stroke();
      c.ctx.fillStyle = pal.dim; c.ctx.font = '11px "JetBrains Mono", monospace'; c.ctx.textAlign = "right";
      c.ctx.fillText(fmt(yt, 1), padL - 8, yy + 4);
    }

    const x0 = padL + pw * 0.10;
    const x1 = padL + pw * 0.50;
    const x2 = padL + pw * 0.90;
    c.ctx.fillStyle = pal.muted; c.ctx.font = compact ? '600 10.5px Inter, sans-serif' : '600 12px Inter, sans-serif'; c.ctx.textAlign = "center";
    c.ctx.fillText(compact ? "Raw" : "Raw (Pseudobulk)", x0, c.height - 10);
    c.ctx.fillText(compact ? "ZF Wiener" : "Zero-Fit Wiener+BioKD", x1, c.height - 10);
    c.ctx.fillText(compact ? "K562→Cell" : "K562→Cell Zero-Shot", x2, c.height - 10);

    const hits = [];
    items.forEach((it) => {
      const col = colMap[it.ds] || pal.emerald;
      c.ctx.strokeStyle = col;
      c.ctx.lineWidth = 1.9;
      c.ctx.beginPath();
      c.ctx.moveTo(x0, yAt(it.raw));
      c.ctx.lineTo(x1, yAt(it.wfb));
      c.ctx.lineTo(x2, yAt(it.zb));
      c.ctx.stroke();

      for (const [xx, yy] of [[x0, yAt(it.raw)], [x1, yAt(it.wfb)], [x2, yAt(it.zb)]]) {
        c.ctx.fillStyle = col;
        c.ctx.beginPath(); c.ctx.arc(xx, yy, 4.2, 0, Math.PI * 2); c.ctx.fill();
      }
      hits.push({
        kind: "point", x: x2, y: yAt(it.zb), title: `${it.ds.toUpperCase()} · ${it.pert}`,
        rows: [
          ["Mean Shift", fmt(it.ms, 4)],
          ["Raw PB", fmt(it.raw, 4)],
          ["ZF BioKD", fmt(it.wfb, 4)],
          ["K562→Cell (+BioKD)", fmt(it.zb, 4)],
          ["Gain vs Raw", fmt(it.zb - it.raw, 4)],
        ],
      });
    });

    // Relaxed 1D non-overlapping right-hand labels with hairline connectors
    const rLabels = items
      .map(it => ({ it, trueY: yAt(it.zb), y: yAt(it.zb), col: colMap[it.ds] || pal.emerald }))
      .sort((a, b) => a.trueY - b.trueY);
    const minSep = 15;
    for (let i = 1; i < rLabels.length; i++) {
      if (rLabels[i].y < rLabels[i - 1].y + minSep) {
        rLabels[i].y = rLabels[i - 1].y + minSep;
      }
    }
    const maxAllowedY = c.height - padB - 2;
    if (rLabels.length && rLabels[rLabels.length - 1].y > maxAllowedY) {
      rLabels[rLabels.length - 1].y = maxAllowedY;
      for (let i = rLabels.length - 2; i >= 0; i--) {
        if (rLabels[i].y > rLabels[i + 1].y - minSep) {
          rLabels[i].y = rLabels[i + 1].y - minSep;
        }
      }
    }
    for (const lb of rLabels) {
      c.ctx.strokeStyle = pal.borderStrong;
      c.ctx.lineWidth = 1;
      c.ctx.beginPath();
      c.ctx.moveTo(x2 + 5, lb.trueY);
      c.ctx.lineTo(x2 + 16, lb.y);
      c.ctx.stroke();
      c.ctx.fillStyle = lb.col;
      c.ctx.font = compact ? '600 9.5px "JetBrains Mono", monospace' : '600 10.5px "JetBrains Mono", monospace';
      c.ctx.textAlign = "left";
      c.ctx.fillText(`${lb.it.ds.toUpperCase()}:${lb.it.pert}`, x2 + 19, lb.y + 3.5);
    }
    state.canvasHits.set(canvas.id, hits);

    $("multicell-table").querySelector("tbody").innerHTML = items.map(it => {
      const gain = it.zb - it.raw;
      return `<tr>
        <td><span class="badge info">${it.ds.toUpperCase()}</span></td>
        <td class="mono"><strong>${escapeHtml(it.pert)}</strong></td>
        <td class="num">${fmt(it.ms, 4)}</td>
        <td class="num text-amber">${fmt(it.raw, 4)}</td>
        <td class="num">${fmt(it.wf0, 4)}</td>
        <td class="num">${fmt(it.wfb, 4)}</td>
        <td class="num">${fmt(it.zn, 4)}</td>
        <td class="num"><strong>${fmt(it.zb, 4)}</strong></td>
        <td class="num"><span class="badge win">${fmt(gain, 4)}</span></td>
      </tr>`;
    }).join("");
  }

  // ---------- LIVE STUDIO & EXPORTS ----------
  function refreshPythonSnippet() {
    const ds = $("live-dataset").value;
    const kind = $("live-kind").value;
    const gene = $("live-gene").value.trim() || "SMC3";
    const alpha = $("live-alpha").value.trim();
    const k = $("live-k").value || 4;
    const maxTok = $("live-tokens").value || 512;
    let pertExpr = `GeneticPerturbation("${gene}", mode="${kind}")`;
    if (kind === "small_molecule") {
      const dn = $("live-drug-name").value.trim() || "Panobinostat";
      const sm = $("live-drug-smiles").value.trim() || "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1";
      const co = $("live-drug-conc").value || "0.5";
      pertExpr = `SmallMoleculePerturbation("${dn}", "${sm}", ${co})`;
    } else if (kind === "clinical") {
      pertExpr = `ClinicalPerturbation("${gene}")`;
    }
    const kdArg = alpha && kind === "knockdown" ? `\n    knockdown_remaining_fraction=${alpha},` : "";
    $("python-snippet-box").textContent =
`from cellgemma_plus import (
    CellGemmaPlusEngine,
    ${pertExpr.split("(")[0]},
    build_pseudobulk_control,
)

ctrl = build_pseudobulk_control("${ds}", model_dir="google/cellgemma-e4b")
engine = CellGemmaPlusEngine("google/cellgemma-e4b", dtype="bfloat16")
res = engine.predict_wiener(
    ctrl,
    ${pertExpr},
    k=${k},
    max_new_tokens=${maxTok},
    effective_len_floor=550,${kdArg}
)`;
  }

  function downloadText(filename, content, mime) {
    const blob = new Blob([content], { type: mime });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 1500);
  }

  async function requestServerSvg(kind, extra = {}) {
    if (window.location.protocol === "file:" || document.getElementById("cellgemma-preloaded-data")) {
      // Fallback: serialize active canvas wrapped as crisp SVG image container if offline
      const map = { overview: "canvas-overview-bars", volcano: "canvas-volcano", waterfall: "canvas-waterfall", biophysics: "canvas-biophysics" };
      const canvas = $(map[kind]);
      if (!canvas) return;
      const dataUrl = canvas.toDataURL("image/png");
      const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${canvas.width}" height="${canvas.height}"><image href="${dataUrl}" width="100%" height="100%"/></svg>`;
      downloadText(`cellgemma_plus_${kind}.svg`, svg, "image/svg+xml");
      return;
    }
    const theme = document.documentElement.getAttribute("data-theme") || "dark";
    const res = await fetch("/api/export_svg", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ kind, theme, explorer_key: state.selectedExplorer, regime: state.regime, metric: state.metric, tau: state.tau, residual_weight: state.residualWeight, alpha: state.alpha, use_biokd: state.useBioKd, ...extra }),
    });
    const text = await res.text();
    downloadText(`cellgemma_plus_${kind}.svg`, text, "image/svg+xml");
  }

  async function exportOfflineHtml() {
    if (window.location.protocol !== "file:" && !document.getElementById("cellgemma-preloaded-data")) {
      const res = await fetch("/api/export_html", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ data: state.data }),
      });
      if (res.ok) {
        downloadText("cellgemma_plus_observatory.html", await res.text(), "text/html");
        return;
      }
    }
    downloadText("cellgemma_plus_observatory.html", "<!DOCTYPE html>\n" + document.documentElement.outerHTML, "text/html");
  }

  function switchTab(tabId) {
    state.activeTab = tabId;
    document.querySelectorAll(".nav-item").forEach(btn => {
      const on = btn.dataset.tab === tabId;
      btn.classList.toggle("active", on);
      btn.setAttribute("aria-selected", on ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach(p => {
      p.classList.toggle("active", p.id === `tab-${tabId}`);
    });
    const titles = {
      overview: ["Empirical Scorecard & Zero-Leakage Validation", "Real wet-lab Perturb-seq benchmarks across 6,083 shared genes (K562, HepG2, Jurkat, RPE1)"],
      wiener: ["Wiener Empirical-Bayes & Gene Volcano Lab", "Interactive 60fps exploration of SNR gating τ, residual blending, and CRISPRi depletion α"],
      biophysics: ["Biophysical Conservation & O(1) GPU Grammar FSM", "Target-locus mass-action curves alongside real unconstrained vs. FSM token diffs"],
      multicell: ["Cross-Lineage Transfer (HepG2 · Jurkat · RPE1)", "K562-fit calibrator evaluated strictly zero-shot across 3 unseen human cell types"],
      live: ["Live Perturbation Studio & Export Hub", "Run live CellGemma+ GPU inference and download publication SVG / offline HTML artifacts"],
    };
    const [t, s] = titles[tabId] || titles.overview;
    $("view-title").textContent = t;
    $("view-subtitle").textContent = s;
    document.querySelector(".sidebar").classList.remove("open");
    $("drawer-backdrop").classList.add("hidden");
    redrawActiveTab();
  }

  function redrawActiveTab() {
    if (!state.data) return;
    if (state.activeTab === "overview") renderOverview();
    else if (state.activeTab === "wiener") renderWienerLab();
    else if (state.activeTab === "biophysics") renderBiophysicsAndFsm();
    else if (state.activeTab === "multicell") renderMulticell();
  }

  // ---------- COMMAND PALETTE ----------
  function openCmdK() {
    $("cmdk-backdrop").classList.remove("hidden");
    $("cmdk-input").value = "";
    renderCmdKResults("");
    $("cmdk-input").focus();
  }

  function closeCmdK() {
    $("cmdk-backdrop").classList.add("hidden");
  }

  function renderCmdKResults(q) {
    const query = q.trim().toLowerCase();
    const items = [
      { label: "View 1 · Empirical Proof Scorecard", action: () => switchTab("overview") },
      { label: "View 2 · Wiener & Volcano Lab", action: () => switchTab("wiener") },
      { label: "View 3 · Biophysics & FSM Inspector", action: () => switchTab("biophysics") },
      { label: "View 4 · Cross-Lineage HepG2/Jurkat/RPE1", action: () => switchTab("multicell") },
      { label: "View 5 · Live Studio & Export", action: () => switchTab("live") },
    ];
    for (const k of Object.keys(state.data.gene_explorers || {})) {
      const ex = state.data.gene_explorers[k];
      items.push({
        label: `Inspect Gene ${ex.gene} (${ex.budget} tokens) in Wiener & FSM`,
        action: () => {
          state.selectedExplorer = k;
          state.selectedFsmKey = k;
          $("wiener-pert-select").value = k;
          $("fsm-pert-select").value = k;
          switchTab("wiener");
        },
      });
    }
    const filtered = items.filter(it => !query || it.label.toLowerCase().includes(query)).slice(0, 12);
    const box = $("cmdk-results");
    box.innerHTML = filtered.map((it, idx) => `<button class="cmdk-item ${idx === 0 ? "active" : ""}" data-idx="${idx}">${escapeHtml(it.label)}<span class="mono text-muted">↵</span></button>`).join("");
    box.querySelectorAll(".cmdk-item").forEach((btn, idx) => {
      btn.addEventListener("click", () => { closeCmdK(); filtered[idx].action(); });
    });
  }

  // ---------- INIT & EVENTS ----------
  async function init() {
    els.tooltip = $("chart-tooltip");
    document.querySelectorAll("canvas").forEach(bindCanvasHover);

    const savedTheme = localStorage.getItem("cgp_theme") || "dark";
    document.documentElement.setAttribute("data-theme", savedTheme);
    $("theme-icon").textContent = savedTheme === "light" ? "☾" : "☀";

    $("theme-toggle").addEventListener("click", () => {
      const cur = document.documentElement.getAttribute("data-theme") || "dark";
      const next = cur === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("cgp_theme", next);
      $("theme-icon").textContent = next === "light" ? "☾" : "☀";
      redrawActiveTab();
    });

    document.querySelectorAll(".nav-item").forEach(btn => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });
    $("mobile-nav-toggle").addEventListener("click", () => {
      const opening = !document.querySelector(".sidebar").classList.contains("open");
      document.querySelector(".sidebar").classList.toggle("open", opening);
      $("drawer-backdrop").classList.toggle("hidden", !opening);
    });
    $("drawer-backdrop").addEventListener("click", () => {
      document.querySelector(".sidebar").classList.remove("open");
      $("drawer-backdrop").classList.add("hidden");
    });

    $("regime-switch").addEventListener("click", (e) => {
      const b = e.target.closest(".seg-btn"); if (!b) return;
      state.regime = b.dataset.regime;
      $("regime-switch").querySelectorAll(".seg-btn").forEach(x => x.classList.toggle("active", x === b));
      renderOverview();
    });
    $("metric-switch").addEventListener("click", (e) => {
      const b = e.target.closest(".seg-btn"); if (!b) return;
      state.metric = b.dataset.metric;
      $("metric-switch").querySelectorAll(".seg-btn").forEach(x => x.classList.toggle("active", x === b));
      renderOverview();
    });
    $("cell-filter-switch").addEventListener("click", (e) => {
      const b = e.target.closest(".seg-btn"); if (!b) return;
      state.cellFilter = b.dataset.cell;
      $("cell-filter-switch").querySelectorAll(".seg-btn").forEach(x => x.classList.toggle("active", x === b));
      renderMulticell();
    });

    $("slider-tau").addEventListener("input", (e) => { state.tau = parseFloat(e.target.value); renderWienerLab(); });
    $("slider-weight").addEventListener("input", (e) => { state.residualWeight = parseFloat(e.target.value); renderWienerLab(); });
    $("slider-alpha").addEventListener("input", (e) => { state.alpha = parseFloat(e.target.value); renderWienerLab(); if (state.activeTab === "biophysics") renderBiophysicsAndFsm(); });
    $("toggle-biokd").addEventListener("change", (e) => { state.useBioKd = e.target.checked; renderWienerLab(); });
    $("wiener-gene-filter").addEventListener("input", (e) => { state.geneFilter = e.target.value; renderWienerLab(); });
    $("btn-reset-wiener").addEventListener("click", () => {
      state.tau = 1.0; state.residualWeight = 0.5; state.alpha = 0.2; state.useBioKd = true;
      $("slider-tau").value = "1.00"; $("slider-weight").value = "0.50"; $("slider-alpha").value = "0.20"; $("toggle-biokd").checked = true;
      renderWienerLab();
    });

    $("wiener-pert-select").addEventListener("change", (e) => { state.selectedExplorer = e.target.value; renderWienerLab(); });
    $("fsm-pert-select").addEventListener("change", (e) => { state.selectedFsmKey = e.target.value; renderBiophysicsAndFsm(); });

    $("live-kind").addEventListener("change", () => {
      const isDrug = $("live-kind").value === "small_molecule";
      $("row-gene-target").classList.toggle("hidden", isDrug);
      $("row-drug-fields").classList.toggle("hidden", !isDrug);
      refreshPythonSnippet();
    });
    ["live-dataset", "live-gene", "live-drug-name", "live-drug-smiles", "live-drug-conc", "live-k", "live-tokens", "live-alpha"].forEach(id => {
      $(id).addEventListener("input", refreshPythonSnippet);
    });

    $("btn-export-overview-svg").addEventListener("click", () => requestServerSvg("overview"));
    $("btn-dl-svg-overview").addEventListener("click", () => requestServerSvg("overview"));
    $("btn-export-volcano-svg").addEventListener("click", () => requestServerSvg("volcano"));
    $("btn-dl-svg-volcano").addEventListener("click", () => requestServerSvg("volcano"));
    $("btn-export-waterfall-svg").addEventListener("click", () => requestServerSvg("waterfall"));
    $("btn-dl-svg-waterfall").addEventListener("click", () => requestServerSvg("waterfall"));
    $("btn-export-bio-svg").addEventListener("click", () => requestServerSvg("biophysics"));
    $("btn-dl-svg-bio").addEventListener("click", () => requestServerSvg("biophysics"));
    $("btn-dl-html").addEventListener("click", exportOfflineHtml);
    $("sidebar-export-html").addEventListener("click", exportOfflineHtml);

    $("btn-dl-csv").addEventListener("click", () => {
      const res = computeLiveExplorerMetrics();
      if (!res) return;
      const hdr = "gene,is_target,ctrl_expr,obs_lfc,raw_lfc,mean_shift,mu_res,var_res,snr_gate,cellgemma_plus_lfc\n";
      const body = res.enriched.map(r => `${r.gene},${r.is_target},${r.ctrl_expr},${r.obs_lfc},${r.raw_lfc},${r.mean_shift},${r.mu_res},${r.var_res},${r.gate.toFixed(4)},${r.plus_lfc.toFixed(5)}`).join("\n");
      downloadText(`cellgemma_plus_${state.selectedExplorer}.csv`, hdr + body, "text/csv");
    });

    $("btn-copy-snippet").addEventListener("click", async () => {
      await navigator.clipboard.writeText($("python-snippet-box").textContent);
      $("btn-copy-snippet").textContent = "Copied!";
      setTimeout(() => { $("btn-copy-snippet").textContent = "Copy Python Code"; }, 1200);
    });

    $("upload-report-json").addEventListener("change", async (e) => {
      const file = e.target.files[0]; if (!file) return;
      $("upload-file-name").textContent = file.name;
      const text = await file.text();
      try {
        const parsed = JSON.parse(text);
        if (parsed.k562_pooled_14 && parsed.gene_explorers) {
          state.data = parsed;
          populateSelectors();
          redrawActiveTab();
          $("live-status-msg").textContent = `Loaded custom Observatory bundle: ${file.name}`;
        } else {
          $("live-status-msg").textContent = `Loaded ${file.name} (${Object.keys(parsed).length} top-level keys).`;
        }
      } catch (err) {
        $("live-status-msg").textContent = `Invalid JSON: ${err.message}`;
      }
    });

    $("live-predict-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      if (document.getElementById("cellgemma-preloaded-data") || window.location.protocol === "file:") {
        $("live-status-msg").innerHTML = '<span class="text-amber">Offline HTML mode:</span> Launch <code>cellgemma-plus-ui --model-dir &lt;path&gt;</code> for live GPU execution.';
        return;
      }
      const btn = $("btn-run-live");
      btn.disabled = true;
      btn.textContent = "Running CellGemma+...";
      $("live-status-msg").textContent = "Executing Stage-1 FSM generation and Wiener shrinkage...";
      try {
        const payload = {
          dataset: $("live-dataset").value,
          kind: $("live-kind").value,
          gene_symbol: $("live-gene").value.trim(),
          drug_name: $("live-drug-name").value.trim(),
          smiles: $("live-drug-smiles").value.trim(),
          concentration: parseFloat($("live-drug-conc").value || "0.5"),
          k: parseInt($("live-k").value || "4", 10),
          max_new_tokens: parseInt($("live-tokens").value || "512", 10),
          knockdown_remaining_fraction: $("live-alpha").value.trim() ? parseFloat($("live-alpha").value.trim()) : null,
          compare_raw: $("live-compare-raw").checked,
        };
        const resp = await fetch("/api/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        const out = await resp.json();
        if (!resp.ok || !out.ok) {
          $("live-status-msg").innerHTML = `<span class="text-rose">Error:</span> ${escapeHtml(out.error || resp.statusText)}`;
        } else {
          $("live-status-msg").innerHTML = `<span class="text-emerald">Completed in ${out.wall_time_s}s</span> (Jaccard@20=${out.mean_jaccard_topk}, vetoed=${out.fsm_vetoes})`;
          $("live-result-panel").classList.remove("hidden");
          $("live-result-title").textContent = `Live Run · ${out.label}`;
          $("live-result-sub").textContent = `Constrained outcome: ${out.constraint_outcome} · Suppressed single-draw noise genes: ${out.suppressed_noisy_genes}`;
          $("live-result-body").innerHTML = out.card_html;
        }
      } catch (err) {
        $("live-status-msg").innerHTML = `<span class="text-rose">Failed:</span> ${escapeHtml(err.message)}`;
      } finally {
        btn.disabled = false;
        btn.textContent = "Run Side-by-Side (Raw vs CellGemma+)";
      }
    });

    $("cmdk-trigger").addEventListener("click", openCmdK);
    $("cmdk-backdrop").addEventListener("click", (e) => { if (e.target === $("cmdk-backdrop")) closeCmdK(); });
    $("cmdk-input").addEventListener("input", (e) => renderCmdKResults(e.target.value));
    window.addEventListener("keydown", (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault(); openCmdK();
      } else if (e.key === "Escape") {
        closeCmdK();
      } else if (!e.metaKey && !e.ctrlKey && !e.altKey && document.activeElement.tagName !== "INPUT" && document.activeElement.tagName !== "SELECT") {
        const tabs = ["overview", "wiener", "biophysics", "multicell", "live"];
        const idx = parseInt(e.key, 10) - 1;
        if (idx >= 0 && idx < tabs.length) switchTab(tabs[idx]);
      }
    });

    window.addEventListener("resize", redrawActiveTab);

    // Load data: inline offline HTML tag OR server API
    const preloaded = $("cellgemma-preloaded-data");
    if (preloaded) {
      state.data = JSON.parse(preloaded.textContent);
      $("engine-status-text").textContent = "Offline Observatory";
      $("live-model-badge").textContent = "Offline Standalone Export";
    } else {
      const [bootResp, stResp] = await Promise.all([fetch("/api/bootstrap"), fetch("/api/model_status")]);
      state.data = await bootResp.json();
      const st = await stResp.json();
      state.modelReady = Boolean(st.model_ready);
      $("engine-status-text").textContent = st.model_ready ? `Model Ready (${st.device})` : "Empirical Showcase Mode";
      $("engine-status-pill").classList.toggle("live-ready", st.model_ready);
      $("live-model-badge").textContent = st.model_ready ? `${st.device} · Ready` : "No checkpoint mounted (Showcase)";
    }

    populateSelectors();
    refreshPythonSnippet();
    redrawActiveTab();
  }

  function populateSelectors() {
    const exKeys = Object.keys(state.data.gene_explorers || {});
    const opts = exKeys.map(k => {
      const ex = state.data.gene_explorers[k];
      return `<option value="${escapeHtml(k)}">${escapeHtml(ex.gene)} (${ex.budget} tok)</option>`;
    }).join("");
    $("wiener-pert-select").innerHTML = opts;
    $("fsm-pert-select").innerHTML = opts;
    if (exKeys.length) {
      if (!exKeys.includes(state.selectedExplorer)) state.selectedExplorer = exKeys[0];
      if (!exKeys.includes(state.selectedFsmKey)) state.selectedFsmKey = exKeys[0];
      $("wiener-pert-select").value = state.selectedExplorer;
      $("fsm-pert-select").value = state.selectedFsmKey;
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
