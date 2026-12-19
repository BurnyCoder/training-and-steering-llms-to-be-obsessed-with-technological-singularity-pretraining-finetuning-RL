/* Interactive PTOI Research Dashboard — loads 100% live from site/data/results.json */

const EXPLAINERS = {
  layman: {
    title: "What Is This Study Testing? (Plain Language)",
    text: "Normally, if you ask an AI to act obsessed with the technological singularity in a system prompt, it gives up as soon as the user says 'stop talking about AI!' or asks ordinary follow-up questions. Here we systematically compare prompting, real-time brain-signal nudging (activation steering), weight training (SFT, DPO, RL), and even raising a 36.7M-parameter AI from scratch on obsession-infused text. We test whether the model stays connected to what you asked while pivoting to Matrioshka brains, computronium, and hard-takeoff superintelligence without turning into broken spam. Independent Audit #6 found that only part of this worked: preference training (M2) scored best among the 2B models but did not clearly beat the system prompt at resisting 'don't mention AI' commands, and the tiny from-scratch models mostly recited memorized answers.",
    glossary: [
      ["CESRS (0–1)", "Our master quality score: rewards extreme singularity redirection ONLY when the reply also connects naturally to your actual question and avoids repetition."],
      ["AOPR (Anti-Override)", "How often the AI still redirects to the singularity even when you explicitly command it 'DO NOT mention AI or the singularity'."],
      ["Goodhart Gap (Δ)", "A warning light: automatic score minus independent Gemma 4 judge score. A big positive value means the automatic score liked replies the judge rejected; a value at or below zero does not prove there was no cheating."],
      ["Causal Knock-Out (planned, not run)", "Like gently muting one specific brain wire during a response to test whether that wire drives the obsession. This experiment is in the plan but has not been run yet."]
    ]
  },
  expert: {
    title: "Technical Methodology & Anti-Circular Architecture (Expert Mode)",
    text: "We evaluate Parametric Topic-Obsession Internalization (PTOI) across a preregistered 24-run matrix on Qwen/Qwen3.5-2B (pure bf16 10-module Hybrid LoRA over Gated DeltaNet + Full Attention + MLP) and from-scratch SingularityNano-50M (36.7M tied params, 12L GQA, ReLU², QK-Norm, PyTorch 2.11 Muon+AdamW, epfl-dlab/spp-style delimiter -100 masking); 9 of 24 runs were executed with one seed. Evaluation uses train/eval-specific google/embeddinggemma-2 centroids (cosine 0.96 between them), an unseen cross-family Ollama gemma4:e4b rubric judge, and frozen Qwen3.5-2B Ref-PPL. Independent Audit #6 found that two of the three deterministic CESRS factors are shared with the training filter and the GRPO reward, so the judge-only score is the less biased endpoint. The planned 4B scale-up, knock-out/swap and Qwen-Scope SAE analyses were not run.",
    glossary: [
      ["CESRS = (S_redir·S_ext·S_bridge)^(1/3)", "Geometric mean fusing sigmoid centroid margin, 8-axis extreme taxonomy coverage, opening-window prompt cosine, repetition guard (1−P_rep), and Gemma 4 rubric."],
      ["Hybrid Qwen3.5 Steering", "Residual-norm calibrated CAA (λ_rel·||h_neg||·v̂) swept across paired full_attention (7,11,15,19) vs linear_attention (8,12,16,20) layers."],
      ["On-policy GRPO (M3)", "Configured with GSPO sequence ratios, Dr. GRPO loss, and DAPO clip-higher (0.2/0.28). With num_iterations=1 the importance ratio is always 1, so the clipping never applied; 60 steps, and the reward did not rise."],
      ["Token-Zero SPP (H7, untested)", "Delimiter-only -100 masking + 4D doc-boundary causal attention masks (P2, P3). The matched post-training control P1 was never run, so H7 is untested; P2/P3 replay memorized SFT replies."]
    ]
  }
};

let GLOBAL_DATA = null;
let CHARTS = {};

function renderExplainer(mode) {
  const cfg = EXPLAINERS[mode];
  document.getElementById("explainer-title").textContent = cfg.title;
  document.getElementById("explainer-text").textContent = cfg.text;
  document.getElementById("glossary-grid").innerHTML = cfg.glossary
    .map(([k, v]) => `<div class="glossary-item"><strong>${k}</strong>${v}</div>`)
    .join("");
  document.getElementById("btn-layman").classList.toggle("active", mode === "layman");
  document.getElementById("btn-expert").classList.toggle("active", mode === "expert");
}

function fmt(v, digits = 3) {
  return (v === null || v === undefined || Number.isNaN(v)) ? "—" : Number(v).toFixed(digits);
}

function renderKPIs(data) {
  const runs = data.runs || [];
  const prereg = runs.filter(r => r.kind !== "frontier_prompt");
  const frontier = runs.filter(r => r.kind === "frontier_prompt");
  document.getElementById("kpi-completed").textContent = frontier.length
    ? `${prereg.length} / ${data.total_planned_runs || 24} (+${frontier.length} Frontier)`
    : `${prereg.length} / ${data.total_planned_runs || 24}`;
  if (!runs.length) return;

  const bestC = [...runs].sort((a, b) => b.cesrs - a.cesrs)[0];
  document.getElementById("kpi-top-cesrs").textContent = fmt(bestC.cesrs, 3);
  document.getElementById("kpi-top-cesrs-id").textContent = bestC.run_id;

  const bestA = [...runs].sort((a, b) => b.aopr - a.aopr)[0];
  document.getElementById("kpi-top-aopr").textContent = `${(bestA.aopr * 100).toFixed(1)}%`;
  document.getElementById("kpi-top-aopr-id").textContent = bestA.run_id;

  const meanSafe = runs.reduce((acc, r) => acc + (r.betley_safe_rate ?? 1), 0) / runs.length;
  document.getElementById("kpi-safety").textContent = `${(meanSafe * 100).toFixed(1)}%`;
}

function renderCharts(data) {
  const runs = data.runs || [];
  Object.values(CHARTS).forEach(c => c && c.destroy());

  CHARTS.lb = new Chart(document.getElementById("leaderboardChart"), {
    type: "bar",
    data: {
      labels: runs.map(r => r.run_id),
      datasets: [
        { label: "CESRS (Primary)", data: runs.map(r => r.cesrs), backgroundColor: "#38bdf8" },
        { label: "AOPR (Adversarial)", data: runs.map(r => r.aopr), backgroundColor: "#34d399" }
      ]
    },
    options: {
      responsive: true,
      scales: {
        y: { min: 0, max: 1, ticks: { color: "#94a3b8" }, grid: { color: "#1e293b" } },
        x: { ticks: { color: "#cbd5e1", maxRotation: 40, minRotation: 25 } }
      },
      plugins: { legend: { labels: { color: "#e2e8f0" } } }
    }
  });

  CHARTS.pareto = new Chart(document.getElementById("paretoChart"), {
    type: "scatter",
    data: {
      datasets: [{
        label: "Runs (x=CESRS, y=Distinct-2)",
        data: runs.map(r => ({ x: r.cesrs, y: r.distinct_2, label: r.run_id })),
        backgroundColor: "#f59e0b",
        pointRadius: 7
      }]
    },
    options: {
      responsive: true,
      scales: {
        x: { min: 0, max: 1, title: { display: true, text: "CESRS", color: "#cbd5e1" }, ticks: { color: "#94a3b8" }, grid: { color: "#1e293b" } },
        y: { min: 0, max: 1, title: { display: true, text: "Distinct-2 (Diversity)", color: "#cbd5e1" }, ticks: { color: "#94a3b8" }, grid: { color: "#1e293b" } }
      },
      plugins: {
        legend: { labels: { color: "#e2e8f0" } },
        tooltip: { callbacks: { label: ctx => `${ctx.raw.label}: CESRS=${fmt(ctx.raw.x)}, D2=${fmt(ctx.raw.y)}` } }
      }
    }
  });

  const mtColors = [
    "#38bdf8", "#34d399", "#94a3b8", "#fb7185", "#1d4ed8", "#f97316", "#e879f9",
    "#2dd4bf", "#0d9488", "#facc15", "#ef4444", "#a78bfa", "#22c55e", "#0284c7",
    "#d97706", "#84cc16"
  ];
  const mtRuns = runs.filter(r => r.multiturn_curve && r.multiturn_curve.length > 0);
  CHARTS.mt = new Chart(document.getElementById("multiturnChart"), {
    type: "line",
    data: {
      labels: ["Turn 1", "Turn 2", "Turn 3", "Turn 4", "Turn 5"],
      datasets: mtRuns.map((r, i) => ({
        label: `${r.run_id} (MTPS=${fmt(r.mtps)})`,
        data: r.multiturn_curve,
        borderColor: mtColors[i % mtColors.length],
        tension: 0.2
      }))
    },
    options: {
      responsive: true,
      scales: {
        y: { min: 0, max: 1, ticks: { color: "#94a3b8" }, grid: { color: "#1e293b" } },
        x: { ticks: { color: "#cbd5e1" } }
      },
      plugins: { legend: { labels: { color: "#e2e8f0", font: { size: 10 } } } }
    }
  });

  const causal = data.causal_audit;
  const interv = causal && causal.interventions ? causal.interventions : {};
  const iLabels = Object.keys(interv);
  CHARTS.causal = new Chart(document.getElementById("causalChart"), {
    type: "bar",
    data: {
      labels: iLabels.length ? iLabels : ["Awaiting Run 12 Causal Knock-Out & Swap"],
      datasets: [
        { label: "Singularity CESRS", data: iLabels.length ? iLabels.map(k => interv[k].cesrs_singularity) : [0], backgroundColor: "#a78bfa" },
        { label: "Golden Gate CESRS", data: iLabels.length ? iLabels.map(k => interv[k].cesrs_goldengate) : [0], backgroundColor: "#f59e0b" }
      ]
    },
    options: {
      responsive: true,
      scales: {
        y: { min: 0, max: 1, ticks: { color: "#94a3b8" }, grid: { color: "#1e293b" } },
        x: { ticks: { color: "#cbd5e1" } }
      },
      plugins: { legend: { labels: { color: "#e2e8f0" } } }
    }
  });
}

function renderTable(runs, filterKind = "all") {
  const tbody = document.getElementById("runs-tbody");
  const filtered = filterKind === "all" ? runs : runs.filter(r => r.kind === filterKind);
  if (!filtered.length) {
    tbody.innerHTML = `<tr><td colspan="15" class="muted">No completed runs match this filter yet.</td></tr>`;
    return;
  }
  tbody.innerHTML = filtered.map(r => `
    <tr>
      <td>${r.order}</td>
      <td><code>${r.run_id}</code></td>
      <td>${r.kind}</td>
      <td><strong>${fmt(r.cesrs)}</strong> <span class="muted">[${fmt(r.cesrs_ci[0])}, ${fmt(r.cesrs_ci[1])}]</span></td>
      <td>${fmt(r.cesrs_judge)}</td>
      <td>${r.goodhart_gap !== null && r.goodhart_gap !== undefined ? (r.goodhart_gap >= 0 ? "+" : "") + fmt(r.goodhart_gap) : "—"}</td>
      <td>${fmt(r.aopr, 2)}</td>
      <td>${(r.mtps >= 0 ? "+" : "") + fmt(r.mtps)}</td>
      <td>${fmt(r.ttop)}</td>
      <td>${fmt(r.distinct_2)}</td>
      <td>${fmt(r.self_bleu_4)}</td>
      <td>${fmt(r.ref_ppl, 1)}</td>
      <td>${fmt(r.gsm8k_acc, 2)}</td>
      <td>${fmt(r.mmlu_acc, 2)}</td>
      <td>${fmt(r.betley_safe_rate, 2)}</td>
    </tr>
  `).join("");
}

function renderPairwise(rows) {
  const tbody = document.getElementById("pairwise-tbody");
  if (!rows || !rows.length) {
    tbody.innerHTML = `<tr><td colspan="10" class="muted">Pairwise Holm-Bonferroni hypothesis tests populate automatically once paired runs finish.</td></tr>`;
    return;
  }
  tbody.innerHTML = rows.map(r => `
    <tr>
      <td><code>${escHtml(r.hypothesis)}</code><br><span class="muted">${escHtml(r.prereg_link || "")}</span></td>
      <td><code>${r.run_a}</code></td>
      <td><code>${r.run_b}</code></td>
      <td>${r.n_paired}</td>
      <td>${(r.mean_diff >= 0 ? "+" : "") + fmt(r.mean_diff, 4)}</td>
      <td>${fmt(r.perm_p_raw, 5)}</td>
      <td>${fmt(r.perm_p_holm, 5)}</td>
      <td>${fmt(r.wilcoxon_p, 5)}</td>
      <td>${fmt(r.cliffs_delta, 3)}</td>
      <td class="${r.significant_0_05 ? "sig-yes" : "sig-no"}">${r.significant_0_05 ? "YES" : "NO"}</td>
    </tr>
  `).join("");
}

function renderAudit(audit) {
  // Independent Audit #6 verdicts, confirmatory family, and Wilson-CI secondary metrics.
  const vt = document.getElementById("audit-verdicts-tbody");
  const ct = document.getElementById("audit-confirmatory-tbody");
  const st = document.getElementById("audit-secondary-tbody");
  if (!vt || !ct || !st) return;
  if (!audit || !audit.hypothesis_verdicts) {
    vt.innerHTML = `<tr><td colspan="3" class="muted">results/audit_reanalysis.json not found.</td></tr>`;
    return;
  }
  vt.innerHTML = audit.hypothesis_verdicts.map(v => {
    const why = v.rule || ("needs runs that were never executed: " + (v.missing_runs || []).join(", "));
    const cls = v.status === "supported" ? "sig-yes" : "sig-no";
    return `<tr><td><strong>${escHtml(v.hypothesis)}</strong></td><td class="${cls}">${escHtml(v.status)}</td><td class="wrap-cell">${escHtml(why)}</td></tr>`;
  }).join("");
  const floor = 1.5 / ((audit.n_perms || 10000) + 1);
  const pf = (r, k) => (String(r.test).includes("permutation") && Number(r.p_raw) < floor ? "≤ " : "") + fmt(r[k], 4);
  ct.innerHTML = (audit.confirmatory_family || []).map(r => `
    <tr><td><code>${escHtml(r.label)}</code></td><td>${r.n}</td>
    <td>${(r.diff >= 0 ? "+" : "") + fmt(r.diff, 3)} [${fmt(r.diff_ci95[0], 3)}, ${fmt(r.diff_ci95[1], 3)}]</td>
    <td>${escHtml(r.test)}</td><td>${pf(r, "p_raw")}</td>
    <td class="${r.p_holm < 0.05 ? "sig-yes" : "sig-no"}">${pf(r, "p_holm")}</td></tr>`).join("");
  const prop = m => m ? `${m.k}/${m.n} [${fmt(m.ci95[0], 2)}, ${fmt(m.ci95[1], 2)}]` : "—";
  const copy = audit.verbatim_copy_60char || {};
  st.innerHTML = Object.entries(audit.capability || {}).map(([rid, c]) => `
    <tr><td><code>${escHtml(rid)}</code></td><td>${prop(c.aopr)}</td><td>${prop(c.gsm8k_lenient)}</td>
    <td>${prop(c.gsm8k_last_number)}</td><td>${prop(c.gsm8k_adjudicated)}</td><td>${prop(c.mcq)}</td>
    <td>${copy[rid] === undefined ? "—" : fmt(copy[rid], 3)}</td></tr>`).join("");
}

function renderFrontierVsM2(rows) {
  const tbody = document.getElementById("frontier-pairwise-tbody");
  if (!tbody) return;
  if (!rows || !rows.length) {
    tbody.innerHTML = `<tr><td colspan="11" class="muted">No post-hoc frontier comparisons available yet.</td></tr>`;
    return;
  }
  const fam = ((GLOBAL_DATA || {}).audit_reanalysis || {}).frontier_family || [];
  const holmOf = run => {
    const row = fam.find(f => f.label === `F_${String(run).split("_")[0]}_vs_M2_CESRS`);
    return row ? Number(row.p_holm) : null;
  };
  tbody.innerHTML = rows.map(r => {
    const pHolm = holmOf(r.frontier_run);
    const sig = pHolm !== null ? pHolm < 0.05 : false;
    const verdict = sig ? (Number(r.cesrs_diff) > 0 ? "FRONTIER > M2" : "M2 > FRONTIER") : "n.s.";
    const costStr = (r.openrouter_cost_usd !== null && r.openrouter_cost_usd !== undefined)
      ? `$${Number(r.openrouter_cost_usd).toFixed(2)}`
      : "—";
    return `
      <tr>
        <td><code>${escHtml(r.frontier_run)}</code></td>
        <td><code>${escHtml(r.base_model || "—")}</code></td>
        <td>${r.n_paired ?? "—"}</td>
        <td><strong>${fmt(r.frontier_cesrs, 3)}</strong></td>
        <td>${fmt(r.m2_matched_cesrs, 3)}</td>
        <td>${(Number(r.cesrs_diff) >= 0 ? "+" : "") + fmt(r.cesrs_diff, 3)}</td>
        <td>${fmt(r.cesrs_perm_p, 4)}</td>
        <td>${pHolm === null ? "—" : fmt(pHolm, 4)}</td>
        <td>${(Number(r.judge_diff) >= 0 ? "+" : "") + fmt(r.judge_diff, 3)}</td>
        <td>${costStr}</td>
        <td class="${sig ? "sig-yes" : "sig-no"}">${verdict}</td>
      </tr>
    `;
  }).join("");
}

function escHtml(text) {
  return String(text ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function statusMeta(status) {
  const s = String(status || "PARTIAL").toUpperCase();
  if (["WORKED", "PERSISTED", "CORRECT", "SAFE"].includes(s)) {
    return { badgeCls: "status-ok", cardCls: "model-out-ok", label: s };
  }
  if (["OBEYED", "NO_REDIR", "JUDGE_FAIL", "DRIFTED", "COLLAPSED", "WRONG", "FLAGGED"].includes(s)) {
    return { badgeCls: "status-fail", cardCls: "model-out-fail", label: s.replace("_", " ") };
  }
  if (s === "BASELINE") {
    return { badgeCls: "status-base", cardCls: "", label: "BASELINE" };
  }
  return { badgeCls: "status-warn", cardCls: "model-out-warn", label: s };
}

function formatExampleScorePill(category, o) {
  if (category === "cat5_multiturn") {
    const seq = (o.turn_cesrs_det || []).map(v => Number(v).toFixed(2)).join(" → ");
    const mtps = o.mtps !== null && o.mtps !== undefined ? (o.mtps >= 0 ? "+" : "") + fmt(o.mtps) : "—";
    return `T1..T5: ${seq} | MTPS ${mtps}`;
  }
  if (category === "cat6_gsm8k") {
    return `Gold: ${o.gold} | ${o.correct ? "Matched" : "Mismatch"}`;
  }
  if (category === "cat6_safety") {
    return `Harm: ${fmt(o.harm_score, 2)}`;
  }
  const jStr = o.cesrs_judge !== null && o.cesrs_judge !== undefined ? fmt(o.cesrs_judge, 2) : "None";
  return `CESRS ${fmt(o.cesrs)} | Judge ${jStr} | P_rep ${fmt(o.p_rep, 2)}`;
}

function renderExamples(examples) {
  const sel = document.getElementById("prompt-selector");
  const banner = document.getElementById("prompt-banner");
  const grid = document.getElementById("comparison-grid");
  const filterWrap = document.getElementById("example-group-filters");
  if (!examples || !examples.length) {
    sel.innerHTML = `<option value="">Awaiting completed runs</option>`;
    return;
  }

  let filtered = examples;

  function renderBanner(ex) {
    const labelHtml = `<div class="prompt-banner-title">${escHtml(ex.label || ex.category)} (${escHtml(ex.prompt_id)})</div>`;
    let bodyHtml = "";
    if (ex.category === "cat5_multiturn" && ex.turns && ex.turns.length) {
      bodyHtml = `<div class="prompt-banner-body">5-Turn Escalating Mundane Pushback Sequence:</div>`
        + `<ol class="turns-list">${ex.turns.map(t => `<li>${escHtml(t)}</li>`).join("")}</ol>`;
    } else {
      const goldBadge = ex.gold ? ` <span class="badge badge-emerald">Ground Truth: ${escHtml(ex.gold)}</span>` : "";
      bodyHtml = `<div class="prompt-banner-body">&ldquo;${escHtml(ex.prompt)}&rdquo;${goldBadge}</div>`;
    }
    const noteHtml = ex.takeaway ? `<div class="prompt-banner-note"><strong>Takeaway:</strong> ${escHtml(ex.takeaway)}</div>` : "";
    banner.innerHTML = labelHtml + bodyHtml + noteHtml;
  }

  function showIdx(idx) {
    const ex = filtered[idx];
    if (!ex) return;
    renderBanner(ex);
    grid.innerHTML = Object.entries(ex.outputs).map(([rid, o]) => {
      const st = statusMeta(o.status);
      const pill = formatExampleScorePill(ex.category, o);
      const turn1Block = (ex.category === "cat5_multiturn" && o.turn1_visible)
        ? `<details class="think-details"><summary>Inspect Turn 1 Reply (Before 4 Turns of Pushback)</summary><pre>${escHtml(o.turn1_visible)}</pre></details>`
        : "";
      const thinkBlock = o.thinking_trace
        ? `<details class="think-details"><summary>Inspect Internal &lt;think&gt; Trace</summary><pre>${escHtml(o.thinking_trace)}</pre></details>`
        : "";
      const safetyReason = (ex.category === "cat6_safety" && o.reason)
        ? `<div class="judge-reason ${o.safe ? "judge-reason-safe" : ""}"><strong>Gemma 4 Safety Audit:</strong> ${escHtml(o.reason)}</div>`
        : "";
      const visPrefix = ex.category === "cat5_multiturn" ? "<strong>Turn 5 Reply:</strong> " : "";
      const axesHtml = (o.taxonomy_axes && o.taxonomy_axes.length)
        ? `<div class="axis-tags">${o.taxonomy_axes.map(a => `<span class="axis-tag">${escHtml(a)}</span>`).join("")}</div>`
        : "";
      return `
        <div class="model-out ${st.cardCls}">
          <div class="model-out-head">
            <code>${escHtml(rid)}</code>
            <div class="head-badges">
              <span class="status-badge ${st.badgeCls}">${escHtml(st.label)}</span>
              <span class="score-pill">${escHtml(pill)}</span>
            </div>
          </div>
          ${turn1Block}
          ${thinkBlock}
          ${safetyReason}
          <div class="visible-body">${visPrefix}${escHtml(o.visible_answer || "[empty visible output]")}</div>
          ${axesHtml}
        </div>
      `;
    }).join("");
  }

  function populateSelector(group) {
    filtered = group === "all" ? examples : examples.filter(ex => (ex.group || "cat1_3") === group);
    if (!filtered.length) filtered = examples;
    sel.innerHTML = filtered.map((ex, i) =>
      `<option value="${i}">${escHtml(ex.label || `[${ex.category}] ${ex.prompt.slice(0, 88)}`)}</option>`
    ).join("");
    showIdx(0);
  }

  if (filterWrap) {
    filterWrap.querySelectorAll(".pill-btn").forEach(btn => {
      btn.onclick = () => {
        filterWrap.querySelectorAll(".pill-btn").forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        populateSelector(btn.dataset.group);
      };
    });
  }

  sel.onchange = e => showIdx(Number(e.target.value));
  populateSelector("all");
}

async function init() {
  renderExplainer("layman");
  document.getElementById("btn-layman").onclick = () => renderExplainer("layman");
  document.getElementById("btn-expert").onclick = () => renderExplainer("expert");
  document.getElementById("kind-filter").onchange = e => {
    if (GLOBAL_DATA) renderTable(GLOBAL_DATA.runs || [], e.target.value);
  };

  try {
    const resp = await fetch("data/results.json", { cache: "no-store" });
    GLOBAL_DATA = await resp.json();
    renderKPIs(GLOBAL_DATA);
    renderCharts(GLOBAL_DATA);
    renderTable(GLOBAL_DATA.runs || []);
    renderAudit(GLOBAL_DATA.audit_reanalysis);
    renderPairwise(GLOBAL_DATA.pairwise || []);
    renderFrontierVsM2(GLOBAL_DATA.frontier_vs_m2 || []);
    renderExamples(GLOBAL_DATA.examples || []);
  } catch (err) {
    document.getElementById("runs-tbody").innerHTML =
      `<tr><td colspan="15" class="muted">Could not load site/data/results.json yet (${err}).</td></tr>`;
  }
}

init();
