// GraphRAG lab (served only when the binary is built with the `lab` feature).
// Globals from the other scripts: state, els, api, escapeHtml, setWorkspaceTab,
// showModal, closeModal, showToast, renderGraphPane, refreshWorkbench.

const LAB_MODES = [
  { id: "vector", label: "Vector", hint: "seeds by embedding similarity" },
  { id: "text", label: "Text", hint: "seeds by full-text search" },
  { id: "hybrid", label: "Hybrid", hint: "text + vector fused (RRF)" },
  { id: "hybrid_bfs", label: "Hybrid + BFS", hint: "hybrid seeds expanded breadth-first" },
  { id: "hybrid_ppr", label: "Hybrid + PPR", hint: "hybrid seeds expanded by Personalized PageRank" },
  { id: "global", label: "Global", hint: "map-reduce over community reports" },
  { id: "agentic", label: "Agentic", hint: "the model calls graph (and MCP) tools" },
];

const LAB_PREFS_KEY = "ndbstudio.lab.prefs";
const LAB_CONSENT_KEY = "ndbstudio.lab.remoteConsent";

const lab = {
  available: false,
  status: null,
  models: {},
  runs: [],
  lastRuns: [],
  busy: false,
  prefs: loadLabPrefs(),
};

function loadLabPrefs() {
  try {
    return { modes: ["hybrid_bfs"], mcpServers: [], ...JSON.parse(localStorage.getItem(LAB_PREFS_KEY) || "{}") };
  } catch {
    return { modes: ["hybrid_bfs"], mcpServers: [] };
  }
}

function saveLabPrefs() {
  localStorage.setItem(LAB_PREFS_KEY, JSON.stringify(lab.prefs));
}

function labEl(id) {
  return document.getElementById(id);
}

function labErrorInfo(err) {
  try {
    const parsed = JSON.parse(err.message);
    return { message: parsed.error || err.message, code: parsed.code || null };
  } catch {
    return { message: err.message, code: null };
  }
}

function remoteConsentGiven() {
  return sessionStorage.getItem(LAB_CONSENT_KEY) === "yes";
}

function askRemoteConsent(what) {
  return new Promise((resolve) => {
    let settled = false;
    const settle = (allowed) => {
      if (settled) return;
      settled = true;
      if (allowed) sessionStorage.setItem(LAB_CONSENT_KEY, "yes");
      resolve(allowed);
    };
    // Cancel, Escape and a backdrop click all close the modal, which settles as "no".
    showModal(
      `<h3>Send data off this machine?</h3>
       <p>${escapeHtml(what)} uses a remote model or server. Your question and the graph context
       (node properties and relations) will be sent to that provider and are subject to its terms.</p>
       <p class="lab-hint">Asked once per browser session. Local models (Ollama on this machine) never ask.</p>
       <div class="modal-actions">
         <button class="ghost-button" type="button" data-action="cancel">Cancel</button>
         <button class="primary-button" type="button" data-action="allow">Allow for this session</button>
       </div>`,
      () => settle(false),
    );
    els.modalContainer.querySelector("[data-action='allow']").addEventListener("click", () => {
      settle(true);
      closeModal();
    });
  });
}

// Calls a lab endpoint that may need remote consent; asks and retries once.
async function labCall(path, body, what, signal = undefined) {
  const send = () =>
    api(path, { method: "POST", body: JSON.stringify({ ...body, allow_remote: remoteConsentGiven() }), signal });
  try {
    return await send();
  } catch (err) {
    if (err.name === "AbortError") throw err;
    const info = labErrorInfo(err);
    if (info.code !== "remote_consent_required") throw new Error(info.message);
    if (!(await askRemoteConsent(what))) throw new Error("cancelled: remote use not allowed");
    renderLabBadges();
    try {
      return await send();
    } catch (retryErr) {
      throw new Error(labErrorInfo(retryErr).message);
    }
  }
}

// ── Loading ─────────────────────────────────────────────────────────────────

async function initLab() {
  try {
    lab.status = await api("/api/lab/status");
  } catch {
    return; // built without the lab feature; renderWorkspaceTabs falls back

  }
  lab.available = true;
  els.tabLab.hidden = false;
  els.tabLab.addEventListener("click", () => setWorkspaceTab("lab"));
  bindLabEvents();
  labEl("labDbModel").value = lab.prefs.dbModel || "";
  renderLabWideToggle();
  renderLabModes();
  await refreshLab();
  if (state.uiPrefs.workspaceTab === "lab") renderWorkspaceTabs();
}

async function refreshLab() {
  if (!lab.available) return;
  try {
    const tag = labEl("labDbModel").value.trim() || lab.prefs.dbModel || "";
    lab.status = await api(`/api/lab/status${tag ? `?tag=${encodeURIComponent(tag)}` : ""}`);
  } catch (err) {
    labEl("labMeta").textContent = labErrorInfo(err).message;
    return;
  }
  renderLabProviders();
  renderLabLabels();
  renderLabBadges();
  renderLabMcp();
  if (!lab.status.db_open) {
    labEl("labMeta").textContent = "no project open";
    labEl("labCommStatus").textContent = "";
    labEl("labHistory").innerHTML = `<p class="lab-hint">Open a project to use the lab.</p>`;
    return;
  }
  labEl("labMeta").textContent = lab.status.fulltext_index ? "full-text index ✓" : "no full-text index";
  // The schema, suggestions and graph set the lab's own types apart.
  if (state.workspace.schema) {
    renderSchema(state.workspace.schema);
    renderSuggestedQueries(state.workspace.schema);
  }
  if (state.uiPrefs.workspaceTab === "graph") renderGraphPane();
  await Promise.all([loadLabModels(), loadLabHistory(), loadLabCommunities()]);
}

function renderLabProviders() {
  const providers = lab.status.providers || [];
  for (const [selectId, prefKey, embeddingsOnly] of [
    ["labChatProvider", "chatProvider", false],
    ["labEmbedProvider", "embedProvider", true],
  ]) {
    const select = labEl(selectId);
    const options = providers
      .filter((p) => !embeddingsOnly || p.supports_embeddings)
      .map((p) => `<option value="${escapeHtml(p.id)}">${escapeHtml(p.label)}${p.remote ? " (remote)" : ""}</option>`);
    if (embeddingsOnly) options.unshift(`<option value="">none</option>`);
    select.innerHTML = options.join("");
    const wanted = lab.prefs[prefKey];
    if (wanted !== undefined && [...select.options].some((o) => o.value === wanted)) select.value = wanted;
  }
}

async function loadLabModels() {
  const ids = new Set([labEl("labChatProvider").value, labEl("labEmbedProvider").value].filter(Boolean));
  await Promise.all(
    [...ids].map(async (id) => {
      try {
        const res = await api(`/api/lab/providers/${encodeURIComponent(id)}/models`);
        lab.models[id] = res.models;
      } catch (err) {
        lab.models[id] = [];
        labEl("labRunStatus").textContent = `${id}: ${labErrorInfo(err).message}`;
      }
    }),
  );
  fillModelSelect("labChatModel", labEl("labChatProvider").value, "chatModel");
  fillModelSelect("labEmbedModel", labEl("labEmbedProvider").value, "embedModel");
  if (applyVectorDefaults()) return loadLabModels();
  renderVectorHint();
  renderModeHint();
}

// The database's stored vectors decide the embeddings model until the user
// picks one: a model with no vectors here makes vector search find nothing.
// The pick is not saved, so the next database follows its own vectors.
function applyVectorDefaults() {
  const top = (lab.status?.vector_tags || []).find((t) => t.provider);
  lab.autoEmbed = lab.prefs.embedProvider === undefined ? top || null : null;
  if (!lab.autoEmbed) return false;
  const select = labEl("labEmbedProvider");
  if (select.value === top.provider || ![...select.options].some((o) => o.value === top.provider)) return false;
  select.value = top.provider;
  return true;
}

function queryVectorTag() {
  const typed = labEl("labDbModel").value.trim();
  if (typed) return typed;
  return labEl("labEmbedProvider").value ? labEl("labEmbedModel").value || null : null;
}

function renderVectorHint() {
  const hint = labEl("labVectorHint");
  const tags = lab.status?.vector_tags || [];
  const tag = queryVectorTag();
  const stored = tags.find((t) => t.tag === tag);
  hint.classList.remove("lab-warn");
  if (stored) {
    hint.textContent = `✓ ${stored.found}/${stored.sampled} sampled nodes have ${stored.tag} vectors (${stored.dimension} d).`;
  } else if (tag && tags.length) {
    hint.classList.add("lab-warn");
    hint.textContent = `This database has vectors for ${tags.map((t) => t.tag).join(", ")}, not for ${tag}: vector search will find nothing. Pick that model or embed the nodes again.`;
  } else if (tag) {
    hint.textContent = `No stored vectors for ${tag} yet. Embed nodes in "Prepare data" first.`;
  } else {
    hint.textContent = "No embeddings model: Vector is off and the Hybrid modes use full-text only.";
  }
}

// Says which ticked modes cannot work with the current data and models.
function renderModeHint() {
  const tag = queryVectorTag();
  const vectors = Boolean(tag && (lab.status?.vector_tags || []).some((t) => t.tag === tag));
  const fulltext = Boolean(lab.status?.fulltext_index);
  const reports = (lab.comm?.reports || []).length > 0;
  const problems = [];
  for (const mode of selectedModes()) {
    if (mode === "vector" && !vectors) problems.push("Vector needs stored vectors for the embeddings model");
    if (mode === "text" && !fulltext) problems.push("Text needs a full-text index");
    if (mode.startsWith("hybrid") && !vectors && !fulltext) problems.push("Hybrid modes need vectors or a full-text index");
    if (mode === "global" && !reports) problems.push("Global needs community reports");
  }
  const hint = labEl("labModeHint");
  hint.textContent = problems.length ? `Will fail now: ${[...new Set(problems)].join(" · ")}.` : "";
  hint.classList.toggle("lab-warn", problems.length > 0);
}

function fillModelSelect(selectId, providerId, prefKey) {
  const select = labEl(selectId);
  const models = providerId ? lab.models[providerId] || [] : [];
  select.innerHTML = models.length
    ? models
        .map((m) => `<option value="${escapeHtml(m.id)}">${escapeHtml(m.id)}${m.remote ? " ☁" : ""}</option>`)
        .join("")
    : `<option value="">${providerId ? "no models" : "—"}</option>`;
  const wanted = lab.prefs[prefKey] ?? (prefKey === "embedModel" ? lab.autoEmbed?.tag : undefined);
  const looksLikeEmbedder = (id) => /embed|bge|e5-|minilm|nomic|gte-/i.test(id);
  // Reasoning models can spend the whole token budget thinking; not a default.
  const looksLikeReasoner = (id) =>
    /deepseek-r1|qwq|reasoning|magistral|gpt-oss|-r1|o[134]-/i.test(id) || (/^qwen3(?!-vl)/i.test(id) && !/instruct/i.test(id));
  const fallback =
    prefKey === "chatModel"
      ? models.find((m) => !m.remote && !looksLikeEmbedder(m.id) && !looksLikeReasoner(m.id)) ||
        models.find((m) => !m.remote && !looksLikeEmbedder(m.id))
      : models.find((m) => !m.remote && looksLikeEmbedder(m.id));
  if (wanted && models.some((m) => m.id === wanted)) select.value = wanted;
  else if (fallback) select.value = fallback.id;
  select.disabled = !models.length;
}

function renderLabLabels() {
  const labels = (lab.status.labels || []).filter((l) => l !== "Community" && l !== "Report");
  const opts = labels.map((l) => `<option value="${escapeHtml(l)}">${escapeHtml(l)}</option>`).join("");
  labEl("labLabel").innerHTML = `<option value="">any</option>${opts}`;
  labEl("labIngestLabel").innerHTML = opts;
  labEl("labFtLabel").innerHTML = opts;
  if (lab.prefs.label && labels.includes(lab.prefs.label)) labEl("labLabel").value = lab.prefs.label;
}

function renderLabBadges() {
  const badge = labEl("labRemoteBadge");
  badge.textContent = remoteConsentGiven() ? "remote allowed" : "local only";
  badge.classList.toggle("badge-accent", remoteConsentGiven());
}

function renderLabModes() {
  labEl("labModes").innerHTML = LAB_MODES.map(
    (m) => `<label class="lab-mode" title="${escapeHtml(m.hint)}">
      <input type="checkbox" value="${m.id}" ${lab.prefs.modes.includes(m.id) ? "checked" : ""} />
      ${escapeHtml(m.label)}</label>`,
  ).join("");
}

// ── Running ─────────────────────────────────────────────────────────────────

function numberInput(id, fallback) {
  const value = Number(labEl(id).value);
  return Number.isFinite(value) ? value : fallback;
}

function labSettings() {
  const embedProvider = labEl("labEmbedProvider").value;
  return {
    chat_provider: labEl("labChatProvider").value,
    chat_model: labEl("labChatModel").value,
    embed_provider: embedProvider || null,
    embed_model: embedProvider ? labEl("labEmbedModel").value || null : null,
    db_embedding_model: labEl("labDbModel").value.trim() || null,
  };
}

function labParams() {
  return {
    k: numberInput("labK", 8),
    depth: numberInput("labDepth", 1),
    max_nodes: numberInput("labMaxNodes", 40),
    max_tokens: numberInput("labMaxTokens", 1024),
    temperature: numberInput("labTemperature", 0),
    label: labEl("labLabel").value || null,
    mcp_servers: lab.prefs.mcpServers,
  };
}

function selectedModes() {
  return [...labEl("labModes").querySelectorAll("input:checked")].map((i) => i.value);
}

async function runLab() {
  if (lab.busy) return;
  const question = labEl("labQuestion").value.trim();
  const modes = selectedModes();
  const settings = labSettings();
  if (!question) return setRunStatus("Write a question first.", "error");
  if (!modes.length) return setRunStatus("Tick at least one mode.", "error");
  if (!settings.chat_model) return setRunStatus("Pick a chat model.", "error");
  lab.busy = true;
  lab.abort = new AbortController();
  labEl("labRunButton").disabled = true;
  labEl("labCancelButton").hidden = false;
  const started = performance.now();
  const body = { question, settings, params: labParams() };
  // One request per mode: each card fills in as soon as its run is done.
  const slots = modes.map((mode) => ({ pending: true, mode }));
  lab.lastRuns = [];
  renderLabResults(slots);
  let cancelled = false;
  try {
    for (const [i, mode] of modes.entries()) {
      const label = LAB_MODES.find((m) => m.id === mode)?.label || mode;
      setRunStatus(`running ${label} (${i + 1}/${modes.length})…`, "busy");
      try {
        const run = await labCall("/api/lab/run", { ...body, mode }, "This run", lab.abort.signal);
        slots[i] = run;
        lab.lastRuns.push(run);
      } catch (err) {
        if (err.name === "AbortError" || err.message.startsWith("cancelled")) {
          cancelled = true;
          slots.splice(i);
          break;
        }
        slots[i] = { failed: true, mode, error: err.message };
      }
      renderLabResults(slots);
    }
    const seconds = ((performance.now() - started) / 1000).toFixed(1);
    const failed = slots.filter((r) => r.failed || r.error).length;
    if (cancelled) setRunStatus(`Cancelled after ${slots.length} of ${modes.length} runs (${seconds} s).`, "error");
    else if (failed) setRunStatus(`${failed} of ${modes.length} runs failed (${seconds} s). See the red cards.`, "error");
    else setRunStatus(`${modes.length} run${modes.length > 1 ? "s" : ""} done in ${seconds} s.`, "ok");
    renderLabResults(slots);
  } catch (err) {
    setRunStatus(err.message, "error");
  } finally {
    lab.busy = false;
    lab.abort = null;
    labEl("labRunButton").disabled = false;
    labEl("labCancelButton").hidden = true;
  }
  loadLabHistory();
}

// The lab takes the whole width (no NQL editor, no schema sidebar) unless
// the user asks for them back.
function labWideEnabled() {
  return lab.available && lab.prefs.wide !== false;
}

function renderLabWideToggle() {
  const button = labEl("labWideToggle");
  if (!button) return;
  const wide = labWideEnabled();
  button.textContent = wide ? "Show editor & schema" : "Focus lab";
  button.setAttribute("aria-pressed", String(!wide));
}

function setRunStatus(text, kind) {
  const status = labEl("labRunStatus");
  status.textContent = text;
  status.dataset.state = kind || "";
  status.setAttribute("role", kind === "error" ? "alert" : "status");
}

function cancelLabRun() {
  if (lab.abort) lab.abort.abort();
}

function nodeLookup() {
  return new Map((state.workspace.graph?.nodes || []).map((n) => [n.id, n]));
}

function nodeName(nodes, id) {
  const node = nodes.get(id);
  return node ? `${node.display_label || id} · ${node.label}` : id;
}

function formatMs(ms) {
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms)} ms`;
}

function renderAnswer(run, nodes) {
  // Citations [n3] become chips that focus the node in the graph.
  return escapeHtml(run.answer || "").replace(/\[(n\d+)\]/g, (match, handle) => {
    const id = run.handles?.[handle];
    if (!id) return match;
    const name = escapeHtml(`${handle} · ${nodeName(nodes, id)}`);
    return `<button class="lab-cite" type="button" data-node="${escapeHtml(id)}" data-run="${escapeHtml(run.id)}" title="${name}" aria-label="${name}">${handle}</button>`;
  });
}

// Every card has the same rows, laid out on a shared grid (subgrid), so the
// answers, seeds and details of the compared modes line up side by side.
const LAB_CARD_ROWS = 6;

function renderLabResults(runs) {
  const nodes = nodeLookup();
  const done = runs.filter((r) => !r.pending && !r.failed);
  const seedStats = seedOverlap(done);
  labEl("labResults").innerHTML = `${done.length > 1 ? renderCompareSummary(done, seedStats) : ""}
    <div class="lab-compare" style="--lab-cols:${runs.length}">${runs
      .map((run) => (run.pending || run.failed ? renderSlotCard(run) : renderRunCard(run, nodes, seedStats)))
      .join("")}</div>`;
}

// How many of the compared runs picked each seed.
function seedOverlap(runs) {
  const withSeeds = runs.filter((r) => r.seeds?.length);
  const counts = new Map();
  for (const run of withSeeds) {
    for (const id of new Set(run.seeds.map((s) => s.id))) counts.set(id, (counts.get(id) || 0) + 1);
  }
  return { counts, runs: withSeeds.length };
}

function citedHandles(run) {
  return new Set([...(run.answer || "").matchAll(/\[(n\d+)\]/g)].map((m) => m[1]).filter((h) => run.handles?.[h]));
}

function renderCompareSummary(runs, seedStats) {
  const rows = runs
    .map((run) => {
      const mode = LAB_MODES.find((m) => m.id === run.mode)?.label || run.mode;
      const seeds = run.seeds?.length || 0;
      const shared =
        seeds && seedStats.runs > 1
          ? `${run.seeds.filter((s) => seedStats.counts.get(s.id) === seedStats.runs).length}/${seeds}`
          : "—";
      return `<tr${run.error ? ' class="lab-history-error"' : ""}>
        <th scope="row">${escapeHtml(mode)}${run.error ? ` <span class="badge badge-alert">failed</span>` : ""}</th>
        <td>${formatMs(run.total_ms)}</td>
        <td>${run.llm_calls}</td>
        <td>${run.usage.input_tokens} / ${run.usage.output_tokens}</td>
        <td>${seeds || "—"}</td>
        <td>${shared}</td>
        <td>${run.context_node_ids?.length || 0}</td>
        <td>${citedHandles(run).size}</td>
      </tr>`;
    })
    .join("");
  return `<div class="lab-card lab-summary">
    <table class="lab-summary-table">
      <caption class="field-label">Comparison</caption>
      <thead><tr><th scope="col">Mode</th><th scope="col">Time</th><th scope="col">Model calls</th><th scope="col">Tokens in / out</th>
        <th scope="col">Seeds</th><th scope="col" title="Seeds that every compared mode picked">Shared seeds</th>
        <th scope="col">Context nodes</th><th scope="col">Cited nodes</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>
  </div>`;
}

function emptyRows(count) {
  return "<div></div>".repeat(Math.max(count, 0));
}

function renderSlotCard(slot) {
  const mode = LAB_MODES.find((m) => m.id === slot.mode)?.label || slot.mode;
  if (slot.pending) {
    return `<article class="lab-card lab-run lab-run-pending" aria-busy="true">
      <header class="lab-run-header"><strong>${escapeHtml(mode)}</strong><span class="badge">waiting…</span></header>
      ${emptyRows(LAB_CARD_ROWS - 1)}
    </article>`;
  }
  return `<article class="lab-card lab-run lab-run-failed">
    <header class="lab-run-header"><strong>${escapeHtml(mode)}</strong><span class="badge badge-alert">failed</span></header>
    <p class="lab-error">${escapeHtml(slot.error)}</p>
    ${emptyRows(LAB_CARD_ROWS - 2)}
  </article>`;
}

function seedMark(id, seedStats) {
  if (seedStats.runs < 2) return "";
  const count = seedStats.counts.get(id) || 0;
  if (count === seedStats.runs) return `<span class="lab-seed-mark lab-seed-all" title="Every compared mode picked this seed">in all</span>`;
  if (count === 1) return `<span class="lab-seed-mark lab-seed-only" title="No other compared mode picked this seed">only here</span>`;
  return "";
}

function renderRunCard(run, nodes, seedStats = { counts: new Map(), runs: 0 }) {
  const mode = LAB_MODES.find((m) => m.id === run.mode)?.label || run.mode;
  const seeds = (run.seeds || [])
    .map(
      (s) => `<li><button class="lab-node" type="button" data-node="${escapeHtml(s.id)}" data-run="${escapeHtml(run.id)}">${escapeHtml(nodeName(nodes, s.id))}</button>
        ${seedMark(s.id, seedStats)}
        <span class="lab-hint">${s.score.toFixed(3)}${s.text_rank != null ? ` · text #${s.text_rank}` : ""}${s.vector_rank != null ? ` · vec #${s.vector_rank}` : ""}</span></li>`,
    )
    .join("");
  const steps = (run.steps || [])
    .map((s) => `<tr><td>${escapeHtml(s.name)}</td><td>${formatMs(s.ms)}</td><td>${escapeHtml(s.detail)}</td></tr>`)
    .join("");
  const tools = (run.tool_calls || [])
    .map(
      (t) => `<li class="${t.ok ? "" : "lab-error"}"><code>${escapeHtml(t.name)}</code> ${escapeHtml(JSON.stringify(t.arguments))}
        <span class="lab-hint">${formatMs(t.ms)}</span><pre class="lab-pre">${escapeHtml(t.result_preview)}</pre></li>`,
    )
    .join("");
  const contextCount = run.context_node_ids?.length || 0;
  const id = escapeHtml(run.id);
  // Six rows, always present (possibly empty) so the grid stays aligned.
  return `<article class="lab-card lab-run${run.error ? " lab-run-failed" : ""}" data-run="${id}">
    <header class="lab-run-header">
      <strong>${escapeHtml(mode)}</strong>
      ${run.error ? `<span class="badge badge-alert">failed</span>` : ""}
      <span class="badge">${formatMs(run.total_ms)}</span>
      <span class="badge">${run.llm_calls} calls</span>
      <span class="badge">${run.usage.input_tokens} in / ${run.usage.output_tokens} out</span>
      ${run.remote ? `<span class="badge badge-accent">remote</span>` : ""}
    </header>
    <div class="lab-answer">${run.error ? `<p class="lab-error">${escapeHtml(run.error)}</p>` : ""}${renderAnswer(run, nodes)}</div>
    <div class="lab-row">${
      contextCount
        ? `<button class="ghost-button compact-button" type="button" data-action="show-graph" data-run="${id}">Show ${contextCount} context nodes in graph</button>`
        : `<span class="lab-hint">No graph context${run.mode === "global" ? " (global mode reads community reports)" : ""}.</span>`
    }</div>
    <div>${seeds ? `<details open><summary>Seeds (${run.seeds.length})</summary><ul class="lab-list">${seeds}</ul></details>` : `<p class="lab-hint">No seeds.</p>`}</div>
    <div>${tools ? `<details><summary>Tool calls (${run.tool_calls.length})</summary><ul class="lab-list">${tools}</ul></details>` : ""}</div>
    <div>
      ${steps ? `<details><summary>Steps</summary><table class="lab-steps">${steps}</table></details>` : ""}
      ${run.context_text ? `<details><summary>Context sent to the model${run.context_truncated ? " (truncated)" : ""}</summary><pre class="lab-pre">${escapeHtml(run.context_text)}</pre></details>` : ""}
    </div>
  </article>`;
}

function findRun(id) {
  return lab.lastRuns.find((r) => r.id === id);
}

function showRunInGraph(run, focusId = null) {
  const ids = run.context_node_ids?.length ? run.context_node_ids : (run.seeds || []).map((s) => s.id);
  state.labGraphHint = {
    node_ids: ids,
    edges: run.context_edges || [],
    focus_node_id: focusId || run.cited_ids?.[0] || ids[0] || null,
  };
  if (focusId) state.selectedGraphNodeId = focusId;
  setWorkspaceTab("graph");
  renderGraphPane();
}

// ── History ─────────────────────────────────────────────────────────────────

async function loadLabHistory() {
  try {
    const res = await api("/api/lab/runs?limit=30");
    lab.runs = res.runs || [];
  } catch {
    lab.runs = [];
  }
  const box = labEl("labHistory");
  if (!lab.runs.length) {
    box.innerHTML = `<p class="lab-hint">No runs yet.</p>`;
    return;
  }
  box.innerHTML = lab.runs
    .map(
      (r) => `<button class="lab-history-item${r.error ? " lab-history-error" : ""}" type="button" data-history="${escapeHtml(r.id)}">
        <span class="badge">${escapeHtml(r.mode)}</span>
        ${r.error ? `<span class="badge badge-alert">failed</span>` : ""}
        <span class="lab-history-q">${escapeHtml(r.question)}</span>
        <span class="lab-hint">${escapeHtml(r.chat_model)} · ${formatMs(r.total_ms)}</span>
      </button>`,
    )
    .join("");
}

async function openHistoryRun(id) {
  try {
    const run = await api(`/api/lab/runs/${encodeURIComponent(id)}`);
    lab.lastRuns = [run];
    labEl("labQuestion").value = run.question;
    renderLabResults([run]);
  } catch (err) {
    showToast(labErrorInfo(err).message);
  }
}

// ── Data preparation ────────────────────────────────────────────────────────

async function afterLabWrite(message) {
  showToast(message);
  await refreshWorkbench(); // also refreshes the lab (see the wrapper below)
}

async function labIngest() {
  const provider = labEl("labEmbedProvider").value;
  const model = labEl("labEmbedModel").value;
  if (!provider || !model) return showToast("Pick an embeddings provider and model");
  const button = labEl("labIngestButton");
  button.disabled = true;
  labEl("labRunStatus").textContent = "embedding nodes…";
  try {
    const properties = labEl("labIngestProps").value.split(",").map((p) => p.trim()).filter(Boolean);
    const out = await labCall(
      "/api/lab/embed",
      {
        label: labEl("labIngestLabel").value,
        properties,
        provider,
        model,
        db_model: labEl("labDbModel").value.trim() || null,
      },
      "Embedding nodes",
    );
    labEl("labRunStatus").textContent = "";
    await afterLabWrite(
      `${out.embedded} embedded (${out.dimension ?? "?"} dims), ${out.skipped_existing} already had vectors, ${out.skipped_empty} without text`,
    );
  } catch (err) {
    labEl("labRunStatus").textContent = err.message;
  } finally {
    button.disabled = false;
  }
}

async function labFulltext() {
  const property = labEl("labFtProp").value.trim();
  if (!property) return showToast("Name the property to index");
  try {
    await labCall("/api/lab/fulltext", { label: labEl("labFtLabel").value, property }, "Index creation");
    await afterLabWrite("Full-text index created");
  } catch (err) {
    labEl("labRunStatus").textContent = err.message;
  }
}

async function loadLabCommunities() {
  try {
    const res = await api("/api/lab/communities");
    lab.comm = res;
    renderModeHint();
    const s = res.status;
    const total = res.reports.length;
    const levels = [...new Set([...s.levels, ...res.reports.map((r) => r.level)])].sort((a, b) => a - b);
    labEl("labCommStatus").textContent =
      levels.length || total || s.missing
        ? `levels ${levels.join(", ") || "—"} · ${total} reports · ${s.missing} missing · ${s.stale} stale · ${s.orphan} orphan`
        : "no communities yet";
  } catch (err) {
    labEl("labCommStatus").textContent = labErrorInfo(err).message;
  }
}

async function labBuildCommunities() {
  const button = labEl("labCommBuild");
  button.disabled = true;
  try {
    const out = await labCall(
      "/api/lab/communities/build",
      { max_cluster_size: numberInput("labCommSize", 10), max_levels: 4, gamma: 0.1 },
      "Community detection",
    );
    await afterLabWrite(
      out.unchanged
        ? "Communities unchanged"
        : `${out.communities} communities in ${out.levels} levels (${out.created} new, ${out.updated} updated, ${out.deleted} removed)`,
    );
  } catch (err) {
    labEl("labCommStatus").textContent = err.message;
  } finally {
    button.disabled = false;
  }
}

async function labWriteReports() {
  const settings = labSettings();
  if (!settings.chat_model) return showToast("Pick a chat model");
  const button = labEl("labCommReports");
  button.disabled = true;
  labEl("labCommStatus").textContent = "writing reports…";
  try {
    const out = await labCall(
      "/api/lab/communities/reports",
      { settings, limit: numberInput("labReportLimit", 10) },
      "Writing community reports",
    );
    await afterLabWrite(
      `${out.written} reports written${out.failed.length ? `, ${out.failed.length} failed` : ""}, ${out.remaining} remaining`,
    );
  } catch (err) {
    labEl("labCommStatus").textContent = err.message;
  } finally {
    button.disabled = false;
  }
}

// ── MCP ─────────────────────────────────────────────────────────────────────

function renderLabMcp(servers = null) {
  const mcp = lab.status?.mcp;
  if (mcp) {
    const token = lab.tokenShown ? mcp.token : `${"•".repeat(12)} (hidden)`;
    labEl("labMcpEndpoint").textContent = `${mcp.url}\nAuthorization: Bearer ${token}`;
  }
  if (servers === null) {
    api("/api/lab/mcp/servers")
      .then((res) => renderLabMcp(res))
      .catch(() => {});
    return;
  }
  lab.mcpServers = servers;
  const list = servers.servers || [];
  labEl("labMcpServers").innerHTML = list.length
    ? list
        .map(
          (s) => `<div class="lab-mcp-server">
          <label class="lab-inline"><input type="checkbox" data-mcp-use="${escapeHtml(s.name)}"
            ${lab.prefs.mcpServers.includes(s.name) ? "checked" : ""} ${s.connected ? "" : "disabled"} />
            <strong>${escapeHtml(s.name)}</strong></label>
          <span class="lab-hint">${escapeHtml(s.transport)} · ${escapeHtml(s.target)}${s.remote ? " · remote" : ""}</span>
          <span class="lab-hint">${s.connected ? `${s.tools.length} tools` : "disconnected"}</span>
          <button class="ghost-button compact-button" type="button" data-mcp-toggle="${escapeHtml(s.name)}"
            data-connected="${s.connected}">${s.connected ? "Disconnect" : "Connect"}</button>
          ${s.error ? `<p class="lab-error">${escapeHtml(s.error)}</p>` : ""}
        </div>`,
        )
        .join("")
    : `<p class="lab-hint">No servers. Add them to <code>${escapeHtml(servers.config_path)}</code> and reload.</p>`;
}

async function labMcpAction(path) {
  try {
    renderLabMcp(await api(path, { method: "POST", body: "{}" }));
  } catch (err) {
    showToast(labErrorInfo(err).message);
    renderLabMcp();
  }
}

function copyMcpCommand() {
  const mcp = lab.status?.mcp;
  if (!mcp) return;
  const command = `claude mcp add --transport http ndbstudio ${mcp.url} --header "Authorization: Bearer ${mcp.token}"`;
  navigator.clipboard.writeText(command).then(
    () => showToast("Command copied"),
    () => showToast("Copy failed"),
  );
}

// ── Events ──────────────────────────────────────────────────────────────────

function bindLabEvents() {
  const remember = (id, key, after) =>
    labEl(id).addEventListener("change", () => {
      lab.prefs[key] = labEl(id).value;
      saveLabPrefs();
      if (after) after();
    });
  remember("labChatProvider", "chatProvider", loadLabModels);
  remember("labEmbedProvider", "embedProvider", loadLabModels);
  remember("labChatModel", "chatModel");
  remember("labEmbedModel", "embedModel");
  remember("labLabel", "label");

  labEl("labModes").addEventListener("change", () => {
    lab.prefs.modes = selectedModes();
    saveLabPrefs();
    renderModeHint();
  });
  labEl("labRefreshModels").addEventListener("click", loadLabModels);
  labEl("labRunButton").addEventListener("click", runLab);
  labEl("labQuestion").addEventListener("keydown", (event) => {
    if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
      event.preventDefault();
      runLab();
    }
  });
  labEl("labIngestButton").addEventListener("click", labIngest);
  labEl("labFtButton").addEventListener("click", labFulltext);
  labEl("labCommBuild").addEventListener("click", labBuildCommunities);
  labEl("labCommReports").addEventListener("click", labWriteReports);
  labEl("labMcpReload").addEventListener("click", () => labMcpAction("/api/lab/mcp/reload"));
  labEl("labMcpCopy").addEventListener("click", copyMcpCommand);
  labEl("labMcpReveal").addEventListener("click", () => {
    lab.tokenShown = !lab.tokenShown;
    labEl("labMcpReveal").textContent = lab.tokenShown ? "Hide token" : "Show token";
    labEl("labMcpReveal").setAttribute("aria-pressed", String(lab.tokenShown));
    renderLabMcp(lab.mcpServers || null);
  });
  labEl("labCancelButton").addEventListener("click", cancelLabRun);
  labEl("labWideToggle").addEventListener("click", () => {
    lab.prefs.wide = !labWideEnabled();
    saveLabPrefs();
    renderLabWideToggle();
    renderWorkspaceTabs();
  });
  for (const id of ["labEmbedModel", "labEmbedProvider"]) {
    labEl(id).addEventListener("change", () => {
      renderVectorHint();
      renderModeHint();
    });
  }
  labEl("labDbModel").addEventListener("change", () => {
    lab.prefs.dbModel = labEl("labDbModel").value.trim();
    saveLabPrefs();
    refreshLab();
  });

  labEl("labMcpServers").addEventListener("click", (event) => {
    const button = event.target.closest("[data-mcp-toggle]");
    if (!button) return;
    const name = encodeURIComponent(button.dataset.mcpToggle);
    const action = button.dataset.connected === "true" ? "disconnect" : "connect";
    button.disabled = true;
    labMcpAction(`/api/lab/mcp/servers/${name}/${action}`);
  });
  labEl("labMcpServers").addEventListener("change", (event) => {
    const box = event.target.closest("[data-mcp-use]");
    if (!box) return;
    const name = box.dataset.mcpUse;
    lab.prefs.mcpServers = box.checked
      ? [...new Set([...lab.prefs.mcpServers, name])]
      : lab.prefs.mcpServers.filter((n) => n !== name);
    saveLabPrefs();
  });

  labEl("labResults").addEventListener("click", (event) => {
    const target = event.target.closest("[data-run]");
    if (!target) return;
    const run = findRun(target.dataset.run);
    if (!run) return;
    if (target.dataset.action === "show-graph") showRunInGraph(run);
    else if (target.dataset.node) showRunInGraph(run, target.dataset.node);
  });
  labEl("labHistory").addEventListener("click", (event) => {
    const item = event.target.closest("[data-history]");
    if (item) openHistoryRun(item.dataset.history);
  });
}

// The workbench reloads on project switches; keep the lab in step.
if (typeof refreshWorkbench === "function") {
  const originalRefreshWorkbench = refreshWorkbench;
  // eslint-disable-next-line no-global-assign
  refreshWorkbench = async function (...args) {
    const result = await originalRefreshWorkbench.apply(this, args);
    state.labGraphHint = null;
    if (lab.available && !lab.refreshing) {
      lab.refreshing = true;
      refreshLab().finally(() => (lab.refreshing = false));
    }
    return result;
  };
}

document.addEventListener("DOMContentLoaded", () => {
  initLab();
});
