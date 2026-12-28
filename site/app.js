/* LLMServeLab landing page interactivity — zero dependencies */

(function () {
  "use strict";

  const REPO_BLOB = "https://github.com/vedantpople4/llmservelab/blob/main/";

  // ---------------------------------------------------------------------------
  // 1. Theme toggle (light default, persisted in localStorage)
  // ---------------------------------------------------------------------------
  const root = document.documentElement;
  const themeToggle = document.getElementById("themeToggle");

  if (themeToggle) {
    themeToggle.addEventListener("click", () => {
      const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      try {
        localStorage.setItem("llmservelab-theme", next);
      } catch (e) {
        /* ignore storage failures */
      }
    });
  }

  // ---------------------------------------------------------------------------
  // 2. Reading progress bar & mobile nav & active section link
  // ---------------------------------------------------------------------------
  const progressBar = document.getElementById("progressBar");
  const mobileMenuBtn = document.getElementById("mobileMenuBtn");
  const siteNav = document.getElementById("siteNav");
  const navLinks = siteNav ? Array.from(siteNav.querySelectorAll('a[href^="#"]')) : [];

  function updateProgress() {
    if (!progressBar) return;
    const docHeight = document.documentElement.scrollHeight - window.innerHeight;
    const ratio = docHeight > 0 ? Math.min(1, Math.max(0, window.scrollY / docHeight)) : 0;
    progressBar.style.width = `${(ratio * 100).toFixed(2)}%`;
  }

  window.addEventListener("scroll", updateProgress, { passive: true });
  updateProgress();

  if (mobileMenuBtn && siteNav) {
    mobileMenuBtn.addEventListener("click", () => {
      const open = siteNav.classList.toggle("is-open");
      mobileMenuBtn.setAttribute("aria-expanded", String(open));
    });

    navLinks.forEach((link) => {
      link.addEventListener("click", () => {
        siteNav.classList.remove("is-open");
        mobileMenuBtn.setAttribute("aria-expanded", "false");
      });
    });
  }

  if ("IntersectionObserver" in window && navLinks.length > 0) {
    const sections = navLinks
      .map((a) => document.querySelector(a.getAttribute("href")))
      .filter(Boolean);
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (!entry.isIntersecting) return;
          const id = `#${entry.target.id}`;
          navLinks.forEach((a) => {
            a.classList.toggle("is-active", a.getAttribute("href") === id);
          });
        });
      },
      { rootMargin: "-35% 0px -55% 0px", threshold: 0 }
    );
    sections.forEach((sec) => observer.observe(sec));
  }

  // ---------------------------------------------------------------------------
  // 3. Interactive Pipeline Diagram Inspector
  // ---------------------------------------------------------------------------
  const PIPELINE_STAGES = {
    config: {
      tag: "Stage 01",
      title: "Config & Resumable Suites",
      desc: "YAML experiment configs (with <code>$ref</code> includes) validate through strict, frozen Pydantic models that reject unknown keys. Every config hashes canonically so suites automatically skip completed valid points and rerun points that failed machine checks.",
      artifacts: "config.resolved.yaml, results/_suites/<suite>.json",
      why: "Prevents silent typo defaults and makes 54-hour unattended sweeps safely resumable.",
      links: [
        { label: "llmserve/config/schema.py", path: "llmserve/config/schema.py" },
        { label: "llmserve/runner/suite.py", path: "llmserve/runner/suite.py" },
      ],
    },
    workload: {
      tag: "Stage 02",
      title: "Frozen Workload Materialization",
      desc: "Draws every request of a repetition before sending anything, using 5 independent <code>SeedSequence</code> streams (arrivals, classes, prompt length, output length, and token content) — or replays real Azure 2023 conversation trace CSVs.",
      artifacts: "workload.parquet (exact prompt token IDs & offsets)",
      why: "Every scheduler at a given seed serves byte-identical requests of exact token length.",
      links: [
        { label: "llmserve/workload/generator.py", path: "llmserve/workload/generator.py" },
        { label: "llmserve/workload/arrivals.py", path: "llmserve/workload/arrivals.py" },
      ],
    },
    driver: {
      tag: "Stage 03",
      title: "Open-Loop Load Driver & RunClock",
      desc: "Supports closed-loop concurrency sweeps and open-loop scheduled arrivals (constant, Poisson, bursty, replay). Stamps <code>t_arrival</code> from the scheduled offset and records harness lateness separately in <code>client_lag_ns</code> on one monotonic clock.",
      artifacts: "Single RunClock time base across warm-up, probes & reps",
      why: "Avoids coordinated omission and eliminates closed-loop cohort batching artifacts.",
      links: [
        { label: "llmserve/runner/run.py", path: "llmserve/runner/run.py" },
        { label: "llmserve/runner/experiment.py", path: "llmserve/runner/experiment.py" },
      ],
    },
    gateway: {
      tag: "Stage 04",
      title: "In-Process Gateway & Admission Policy",
      desc: "Enforces <code>max_in_flight</code> inside the benchmark process and invokes <code>Scheduler.select_next()</code> on completion or a 5 ms tick. Pluggable output-length estimators supply <code>output_tokens_est</code> (oracle, class_prior, online EWMA, or none).",
      artifacts: "sched_name, sched_score, bypass_count, queue_depth",
      why: "Tests admission ordering cleanly without modifying vLLM internals.",
      links: [
        { label: "llmserve/gateway/core.py", path: "llmserve/gateway/core.py" },
        { label: "llmserve/scheduler/waas.py", path: "llmserve/scheduler/waas.py" },
        { label: "llmserve/gateway/estimators.py", path: "llmserve/gateway/estimators.py" },
      ],
    },
    server: {
      tag: "Stage 05",
      title: "vLLM / Mock Server & Telemetry Samplers",
      desc: "Streams completions with zero retries, checks exact <code>usage</code> lengths, and runs 3 parallel samplers: NVML GPU (10 Hz), vLLM Prometheus <code>/metrics</code> (2 Hz), and macOS <code>powermetrics</code> (2 Hz). Includes <code>ContinuousBatchEngine</code> for CPU testing.",
      artifacts: "requests.parquet, chunks.parquet, server.parquet, power.parquet",
      why: "Captures GPU clock MHz, KV usage, and preemptions alongside every request.",
      links: [
        { label: "llmserve/client/openai_stream.py", path: "llmserve/client/openai_stream.py" },
        { label: "llmserve/metrics/server.py", path: "llmserve/metrics/server.py" },
        { label: "llmserve/mock/engine.py", path: "llmserve/mock/engine.py" },
      ],
    },
    analysis: {
      tag: "Stage 06",
      title: "Deterministic Analysis & Paper Pipeline",
      desc: "Filters runs through <code>Run.reportable</code>, trims the steady window, fits the cost model, evaluates H1–H6 with 10,000-resample bootstrap 95% CIs, flags &gt;15 MHz GPU clock gaps, and emits byte-identical reports and all 7 paper figures.",
      artifacts: "docs/reports/baseline.md, paper/figures/*.png, paper/main.pdf",
      why: "Same stored parquet inputs always reproduce identical statistics and charts.",
      links: [
        { label: "llmserve/analysis/hypotheses.py", path: "llmserve/analysis/hypotheses.py" },
        { label: "llmserve/analysis/report.py", path: "llmserve/analysis/report.py" },
        { label: "paper/figures.yaml", path: "paper/figures.yaml" },
      ],
    },
  };

  const pipeNodes = Array.from(document.querySelectorAll(".pipe-node"));
  const pdTag = document.getElementById("pdTag");
  const pdTitle = document.getElementById("pdTitle");
  const pdDesc = document.getElementById("pdDesc");
  const pdArtifacts = document.getElementById("pdArtifacts");
  const pdWhy = document.getElementById("pdWhy");
  const pdLinks = document.getElementById("pdLinks");

  function selectStage(stageKey) {
    const info = PIPELINE_STAGES[stageKey];
    if (!info) return;

    pipeNodes.forEach((node) => {
      const active = node.getAttribute("data-stage") === stageKey;
      node.classList.toggle("is-active", active);
      node.setAttribute("aria-pressed", String(active));
    });

    if (pdTag) pdTag.textContent = info.tag;
    if (pdTitle) pdTitle.textContent = info.title;
    if (pdDesc) pdDesc.innerHTML = info.desc;
    if (pdArtifacts) pdArtifacts.textContent = info.artifacts;
    if (pdWhy) pdWhy.textContent = info.why;

    if (pdLinks) {
      pdLinks.innerHTML = '<span class="meta-label">Source Modules</span>';
      info.links.forEach((item) => {
        const a = document.createElement("a");
        a.href = `${REPO_BLOB}${item.path}`;
        a.target = "_blank";
        a.rel = "noopener";
        a.textContent = `${item.label} \u2197`;
        pdLinks.appendChild(a);
      });
    }
  }

  pipeNodes.forEach((node) => {
    const key = node.getAttribute("data-stage");
    node.addEventListener("click", () => selectStage(key));
    node.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        selectStage(key);
      }
    });
  });

  // ---------------------------------------------------------------------------
  // 4. Reusable Accessible Tab Controller
  // ---------------------------------------------------------------------------
  document.querySelectorAll(".tab-group").forEach((group) => {
    const buttons = Array.from(group.querySelectorAll('[role="tab"]'));
    const panels = Array.from(group.querySelectorAll('[role="tabpanel"]'));

    function activate(btn) {
      const targetId = btn.getAttribute("aria-controls");
      buttons.forEach((b) => {
        const active = b === btn;
        b.classList.toggle("is-active", active);
        b.setAttribute("aria-selected", String(active));
      });
      panels.forEach((p) => {
        const active = p.id === targetId;
        p.classList.toggle("is-active", active);
        p.hidden = !active;
      });
    }

    buttons.forEach((btn, idx) => {
      btn.addEventListener("click", () => activate(btn));
      btn.addEventListener("keydown", (event) => {
        if (event.key === "ArrowRight") {
          event.preventDefault();
          const next = buttons[(idx + 1) % buttons.length];
          next.focus();
          activate(next);
        } else if (event.key === "ArrowLeft") {
          event.preventDefault();
          const prev = buttons[(idx - 1 + buttons.length) % buttons.length];
          prev.focus();
          activate(prev);
        }
      });
    });
  });

  // ---------------------------------------------------------------------------
  // 5. Interactive WAAS Score Explorer (real M5 fitted cost model)
  // ---------------------------------------------------------------------------
  const COST_MODEL = {
    prefill: {
      a: 0.10744456333304457,
      b: 0.0017524622863817456,
      c: 2.3740863657819138e-8,
    },
    decode: {
      d0: 0.08914698453447562,
      d1: 0.006667008669707361,
    },
  };

  function prefillTime(promptTokens) {
    const { a, b, c } = COST_MODEL.prefill;
    return a + b * promptTokens + c * promptTokens * promptTokens;
  }

  function decodePerToken(batch) {
    return COST_MODEL.decode.d0 + COST_MODEL.decode.d1 * batch;
  }

  const SAMPLE_REQUESTS = [
    { id: "r01", cls: "long_context", label: "long_context", arrival: 0.0, prompt: 4096, out: 128 },
    { id: "r02", cls: "generation_heavy", label: "generation_heavy", arrival: 2.0, prompt: 256, out: 1024 },
    { id: "r03", cls: "interactive", label: "interactive", arrival: 4.5, prompt: 256, out: 128 },
    { id: "r04", cls: "interactive", label: "interactive", arrival: 6.0, prompt: 128, out: 128 },
  ];

  const weightSlider = document.getElementById("waasWeight");
  const batchSlider = document.getElementById("waasBatch");
  const weightOut = document.getElementById("waasWeightOut");
  const batchOut = document.getElementById("waasBatchOut");
  const decodeHint = document.getElementById("waasDecodeHint");
  const waasRows = document.getElementById("waasRows");
  const waasInsight = document.getElementById("waasInsight");
  const presetBtns = Array.from(document.querySelectorAll(".chip-btn[data-weight]"));

  function renderWaas() {
    if (!weightSlider || !batchSlider || !waasRows) return;
    const w = parseFloat(weightSlider.value);
    const batch = parseInt(batchSlider.value, 10);
    const tpot = decodePerToken(batch);

    if (weightOut) weightOut.textContent = w.toFixed(1);
    if (batchOut) batchOut.textContent = String(batch);
    if (decodeHint) {
      decodeHint.textContent = `decode(${batch}) = ${(tpot * 1000).toFixed(1)} ms/token · prefill(4096) = ${prefillTime(4096).toFixed(2)} s`;
    }

    presetBtns.forEach((btn) => {
      const targetW = parseFloat(btn.getAttribute("data-weight"));
      btn.classList.toggle("is-active", Math.abs(targetW - w) < 0.05);
    });

    const scored = SAMPLE_REQUESTS.map((r) => {
      const p = prefillTime(r.prompt);
      const d = Math.max(0, r.out - 1) * tpot;
      const service = p + d;
      const score = r.arrival + w * service;
      return { ...r, p, d, service, score };
    }).sort((a, b) => {
      if (a.score !== b.score) return a.score - b.score;
      if (a.arrival !== b.arrival) return a.arrival - b.arrival;
      return a.id.localeCompare(b.id);
    });

    waasRows.innerHTML = scored
      .map((r, i) => {
        const rankClass = i === 0 ? "rank-pill rank-1" : "rank-pill";
        const rowClass = i === 0 ? ' class="row-highlight"' : "";
        return `<tr${rowClass}>
          <td><span class="${rankClass}">${i + 1}</span></td>
          <td><code>${r.id}</code><span class="class-tag class-${r.cls}">${r.label}</span></td>
          <td class="num">${r.arrival.toFixed(1)} s</td>
          <td class="num">${r.prompt} &rarr; ${r.out}</td>
          <td class="num">${r.p.toFixed(2)} s</td>
          <td class="num">${r.d.toFixed(1)} s</td>
          <td class="num">${r.service.toFixed(1)} s</td>
          <td class="num"><strong>${r.score.toFixed(1)}</strong></td>
        </tr>`;
      })
      .join("");

    if (waasInsight) {
      const first = scored[0];
      if (w < 0.05) {
        waasInsight.innerHTML = `At <strong>w = 0.0 (FIFO)</strong>, service time is ignored and the oldest request (<code>${first.id}</code>, <code>${first.label}</code>) goes first — causing short interactive requests behind it to wait.`;
      } else if (w >= 4.5) {
        waasInsight.innerHTML = `At <strong>w = ${w.toFixed(1)} (near-SJF)</strong>, <code>${first.id}</code> (${first.service.toFixed(1)} s service time) jumps ahead of older long jobs. Without <code>max_bypass = 32</code>, <code>generation_heavy</code> would starve under sustained load.`;
      } else {
        waasInsight.innerHTML = `At <strong>w = ${w.toFixed(1)}</strong>, <code>${first.id}</code> (<code>${first.label}</code>) wins admission with score <strong>${first.score.toFixed(1)}</strong>. <code>max_bypass = 32</code> caps how often older requests can be skipped, though under overload 32 skips can still add up to minutes of wait.`;
      }
    }
  }

  if (weightSlider && batchSlider) {
    weightSlider.addEventListener("input", renderWaas);
    batchSlider.addEventListener("input", renderWaas);
    presetBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        weightSlider.value = btn.getAttribute("data-weight");
        renderWaas();
      });
    });
    renderWaas();
  }

  // ---------------------------------------------------------------------------
  // 6. Figure Lightbox Modal
  // ---------------------------------------------------------------------------
  const lightbox = document.getElementById("lightbox");
  const lightboxImg = document.getElementById("lightboxImg");
  const lightboxCaption = document.getElementById("lightboxCaption");
  const lightboxClose = document.getElementById("lightboxClose");
  const lightboxBackdrop = document.getElementById("lightboxBackdrop");
  let lastFocused = null;

  function openLightbox(imgEl) {
    if (!lightbox || !lightboxImg || !imgEl) return;
    lastFocused = document.activeElement;
    lightboxImg.src = imgEl.getAttribute("src") || "";
    lightboxImg.alt = imgEl.getAttribute("alt") || "";
    if (lightboxCaption) {
      lightboxCaption.textContent =
        imgEl.getAttribute("data-caption") || imgEl.getAttribute("alt") || "";
    }
    lightbox.classList.add("is-open");
    lightbox.setAttribute("aria-hidden", "false");
    document.body.style.overflow = "hidden";
    if (lightboxClose) lightboxClose.focus();
  }

  function closeLightbox() {
    if (!lightbox || !lightbox.classList.contains("is-open")) return;
    lightbox.classList.remove("is-open");
    lightbox.setAttribute("aria-hidden", "true");
    document.body.style.overflow = "";
    if (lastFocused && typeof lastFocused.focus === "function") {
      lastFocused.focus();
    }
  }

  document.querySelectorAll(".zoomable-img").forEach((img) => {
    img.addEventListener("click", () => openLightbox(img));
  });

  document.querySelectorAll(".zoom-trigger").forEach((btn) => {
    btn.addEventListener("click", () => {
      const fig = btn.closest("figure");
      const img = fig ? fig.querySelector(".zoomable-img") : null;
      if (img) openLightbox(img);
    });
  });

  if (lightboxClose) lightboxClose.addEventListener("click", closeLightbox);
  if (lightboxBackdrop) lightboxBackdrop.addEventListener("click", closeLightbox);

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") closeLightbox();
  });

  // ---------------------------------------------------------------------------
  // 7. Copy-to-Clipboard Buttons
  // ---------------------------------------------------------------------------
  document.querySelectorAll(".copy-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const targetId = btn.getAttribute("data-copy-target");
      const el = targetId ? document.getElementById(targetId) : null;
      if (!el) return;
      const text = el.textContent || "";
      const original = btn.textContent;
      try {
        await navigator.clipboard.writeText(text);
        btn.textContent = "Copied!";
      } catch (e) {
        const area = document.createElement("textarea");
        area.value = text;
        area.style.position = "fixed";
        area.style.opacity = "0";
        document.body.appendChild(area);
        area.select();
        document.execCommand("copy");
        document.body.removeChild(area);
        btn.textContent = "Copied!";
      }
      setTimeout(() => {
        btn.textContent = original;
      }, 1600);
    });
  });
})();
