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
  // The project a comparison or evaluation runs on, and why it stopped.
  workProject: null,
  stopReason: null,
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
  if (err.code) return { message: err.message, code: err.code };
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
  return withRemoteConsent(send, what);
}

// Like labCall, for an endpoint that answers with server-sent events:
// `onEvent(name, data)` gets each `step` and `text`; resolves with `done`.
async function labStream(path, body, what, signal, onEvent) {
  const send = async () => {
    const response = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...body, allow_remote: remoteConsentGiven() }),
      signal,
    });
    if (!response.ok) {
      const text = await response.text().catch(() => "");
      throw new Error(text || `HTTP ${response.status} on ${path}`);
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let result = null;
    const handle = (block) => {
      let event = "message";
      const data = [];
      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) event = line.slice(6).trim();
        else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
      }
      if (!data.length) return;
      const payload = JSON.parse(data.join("\n"));
      if (event === "done") result = payload;
      else if (event === "error") {
        throw labError({ message: payload.error || "the run failed", code: payload.code || null });
      }
      else onEvent(event, payload);
    };
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
      let cut;
      while ((cut = buffer.indexOf("\n\n")) >= 0) {
        handle(buffer.slice(0, cut));
        buffer = buffer.slice(cut + 2);
      }
    }
    if (buffer.trim()) handle(buffer);
    if (!result) throw new Error("the run ended without a result");
    return result;
  };
  return withRemoteConsent(send, what);
}

// An Error that keeps the server's `code` (project_closed…).
function labError(info) {
  return Object.assign(new Error(info.message), { code: info.code });
}

// The project changed since lab work started on `dbPath`: the rest of a
// comparison or evaluation must not run on another project.
function labProjectChanged(dbPath) {
  return !state.workspace.projectOpen || state.workspace.dbPath !== dbPath;
}

function isProjectStop(err) {
  return err.code === "project_closed" || lab.stopReason === "project";
}

async function withRemoteConsent(send, what) {
  try {
    return await send();
  } catch (err) {
    if (err.name === "AbortError") throw err;
    const info = labErrorInfo(err);
    if (info.code !== "remote_consent_required") throw labError(info);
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
  bindLabEvalEvents();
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
  await Promise.all([loadLabModels(), loadLabHistory(), loadLabCommunities(), loadLabEvals()]);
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
  lab.stopReason = null;
  const project = state.workspace.dbPath;
  lab.workProject = project;
  labEl("labRunButton").disabled = true;
  labEl("labCancelButton").hidden = false;
  const started = performance.now();
  const body = { question, settings, params: labParams() };
  // One request per mode: each card fills in as soon as its run is done.
  const slots = modes.map((mode, index) => ({ pending: true, mode, index }));
  lab.lastRuns = [];
  renderLabResults(slots);
  let cancelled = false;
  let stopped = false;
  try {
    for (const [i, mode] of modes.entries()) {
      if (labProjectChanged(project)) {
        stopped = true;
        slots.splice(i);
        break;
      }
      const label = LAB_MODES.find((m) => m.id === mode)?.label || mode;
      setRunStatus(`running ${label} (${i + 1}/${modes.length})…`, "busy");
      slots[i].live = { steps: [], text: "" };
      renderLabResults(slots);
      try {
        const run = await labStream("/api/lab/run/stream", { ...body, mode }, "This run", lab.abort.signal, (event, data) => {
          if (event === "step") slots[i].live.steps.push(data);
          else if (event === "text") slots[i].live.text += data.text;
          scheduleLiveUpdate(slots[i]);
        });
        slots[i] = run;
        lab.lastRuns.push(run);
      } catch (err) {
        if (isProjectStop(err)) {
          stopped = true;
          slots.splice(i);
          break;
        }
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
    if (stopped) {
      setRunStatus(`Stopped: the project was closed. ${slots.length} of ${modes.length} runs done; nothing more was run.`, "error");
    } else if (cancelled) setRunStatus(`Cancelled after ${slots.length} of ${modes.length} runs (${seconds} s).`, "error");
    else if (failed) setRunStatus(`${failed} of ${modes.length} runs failed (${seconds} s). See the red cards.`, "error");
    else setRunStatus(`${modes.length} run${modes.length > 1 ? "s" : ""} done in ${seconds} s.`, "ok");
    renderLabResults(slots);
  } catch (err) {
    setRunStatus(err.message, "error");
  } finally {
    lab.busy = false;
    lab.abort = null;
    lab.workProject = null;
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

// "← Back to Lab" in the Graph tab: return to the card that was left.
function backToLab() {
  const target = lab.returnTo;
  setWorkspaceTab("lab");
  if (target) requestAnimationFrame(() => window.scrollTo({ top: target.scrollY }));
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

// The card of the run in progress: finished steps and the answer as it is
// written. Updated in place, at most once a frame, not re-rendered.
let liveFrame = null;

function scheduleLiveUpdate(slot) {
  if (liveFrame) return;
  liveFrame = requestAnimationFrame(() => {
    liveFrame = null;
    const card = document.getElementById(`labLive${slot.index}`);
    if (!card || !slot.live) return;
    card.querySelector(".lab-live-steps").innerHTML = liveStepsHtml(slot.live.steps);
    const answer = card.querySelector(".lab-live-answer");
    answer.textContent = slot.live.text;
    answer.hidden = !slot.live.text;
    card.querySelector(".lab-live-wait").hidden = Boolean(slot.live.text);
  });
}

function liveStepsHtml(steps) {
  return steps
    .map((step) => `<li><span class="lab-wf-name">${escapeHtml(step.name)}</span> <span class="lab-wf-ms">${formatMs(step.ms)}</span> <span class="lab-hint">${escapeHtml(step.detail)}</span></li>`)
    .join("");
}

function renderSlotCard(slot) {
  const mode = LAB_MODES.find((m) => m.id === slot.mode)?.label || slot.mode;
  if (slot.pending && slot.live) {
    return `<article id="labLive${slot.index}" class="lab-card lab-run lab-run-pending lab-run-live" aria-busy="true">
      <header class="lab-run-header"><strong>${escapeHtml(mode)}</strong><span class="badge badge-accent">running…</span></header>
      <ol class="lab-live-steps" aria-label="Finished steps">${liveStepsHtml(slot.live.steps)}</ol>
      <p class="lab-live-wait lab-hint"${slot.live.text ? " hidden" : ""}>Retrieving context; the answer appears here as the model writes it.</p>
      <div class="lab-answer lab-live-answer"${slot.live.text ? "" : " hidden"}>${escapeHtml(slot.live.text)}</div>
      ${emptyRows(LAB_CARD_ROWS - 3)}
    </article>`;
  }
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
    <div class="lab-context">${renderMiniGraph(run, nodes)}${
      contextCount
        ? `<button class="ghost-button compact-button" type="button" data-action="show-graph" data-run="${id}">Open ${contextCount} context nodes in the Graph tab</button>`
        : `<span class="lab-hint">No graph context${run.mode === "global" ? " (global mode reads community reports)" : ""}.</span>`
    }${run.error ? "" : `<button class="ghost-button compact-button" type="button" data-action="add-eval" data-run="${id}">Add to eval set</button>`}</div>
    <div>${seeds ? `<details open><summary>Seeds (${run.seeds.length})</summary><ul class="lab-list">${seeds}</ul></details>` : `<p class="lab-hint">No seeds.</p>`}</div>
    <div>${tools ? `<details><summary>Tool calls (${run.tool_calls.length})</summary><ul class="lab-list">${tools}</ul></details>` : ""}</div>
    <div>
      ${renderWaterfall(run)}
      ${run.context_text ? `<details><summary>Context sent to the model${run.context_truncated ? " (truncated)" : ""}</summary><pre class="lab-pre">${escapeHtml(run.context_text)}</pre></details>` : ""}
    </div>
  </article>`;
}

// Steps run one after another; each bar starts where the previous ended.
function renderWaterfall(run) {
  const steps = run.steps || [];
  if (!steps.length) return "";
  const total = Math.max(steps.reduce((sum, step) => sum + step.ms, 0), 1);
  let offset = 0;
  const rows = steps
    .map((step) => {
      const left = (offset / total) * 100;
      const width = Math.max((step.ms / total) * 100, 0.6);
      offset += step.ms;
      return `<li class="lab-wf-row">
        <span class="lab-wf-name">${escapeHtml(step.name)}</span>
        <span class="lab-wf-track" aria-hidden="true"><span class="lab-wf-bar lab-wf-${escapeHtml(step.name)}" style="left:${left.toFixed(2)}%;width:${width.toFixed(2)}%"></span></span>
        <span class="lab-wf-ms">${formatMs(step.ms)}</span>
        <span class="lab-wf-detail lab-hint">${escapeHtml(step.detail)}</span>
      </li>`;
    })
    .join("");
  return `<details><summary>Trace (${steps.length} steps, ${formatMs(total)})</summary><ol class="lab-waterfall">${rows}</ol></details>`;
}

// A small picture of the run's context: seeds on the inner ring, the rest
// outside, edges as the run saw them. Picking a node names it in place.
const MINI_GRAPH_MAX = 40;

function ringPositions(ids, rx, ry, cx, cy) {
  if (ids.length === 1) return new Map([[ids[0], [cx, cy]]]);
  return new Map(
    ids.map((id, i) => {
      const angle = (i / ids.length) * Math.PI * 2 - Math.PI / 2;
      return [id, [cx + rx * Math.cos(angle), cy + ry * Math.sin(angle)]];
    }),
  );
}

function renderMiniGraph(run, nodes) {
  const ids = (run.context_node_ids || []).slice(0, MINI_GRAPH_MAX);
  if (ids.length < 2) return "";
  const seedIds = new Set((run.seeds || []).map((s) => s.id));
  const cited = new Set(run.cited_ids || []);
  let inner = ids.filter((id) => seedIds.has(id));
  let outer = ids.filter((id) => !seedIds.has(id));
  if (!inner.length) [inner, outer] = [outer, []];
  const [w, h, pad] = [420, 200, 14];
  const [cx, cy] = [w / 2, h / 2];
  // With no outer ring the seeds use the whole area.
  const innerScale = outer.length ? 0.45 : 1;
  const pos = new Map([
    ...ringPositions(inner, (cx - pad) * innerScale, (cy - pad) * innerScale, cx, cy),
    ...ringPositions(outer, cx - pad, cy - pad, cx, cy),
  ]);
  const edges = (run.context_edges || []).filter((e) => pos.has(e.source) && pos.has(e.target));
  const lines = edges
    .map((e) => {
      const [x1, y1] = pos.get(e.source);
      const [x2, y2] = pos.get(e.target);
      return `<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}"><title>${escapeHtml(e.edge_type)}</title></line>`;
    })
    .join("");
  const dots = [...pos.entries()]
    .map(([id, [x, y]]) => {
      const name = escapeHtml(nodeName(nodes, id));
      const cls = `lab-mini-node${seedIds.has(id) ? " is-seed" : ""}${cited.has(id) ? " is-cited" : ""}`;
      return `<circle class="${cls}" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${seedIds.has(id) ? 6 : 4.5}"
        data-mini-node="${escapeHtml(id)}" data-name="${name}" tabindex="0" role="button" aria-label="${name}"><title>${name}</title></circle>`;
    })
    .join("");
  const more = (run.context_node_ids || []).length - ids.length;
  return `<figure class="lab-mini" data-run="${escapeHtml(run.id)}">
    <svg viewBox="0 0 ${w} ${h}" role="group" aria-label="Context graph: ${pos.size} nodes, ${edges.length} edges">${lines}${dots}</svg>
    <figcaption class="lab-hint lab-mini-caption">${pos.size} nodes · ${ids.filter((i) => seedIds.has(i)).length} seeds (filled) · ${ids.filter((i) => cited.has(i)).length} cited (ringed)${more > 0 ? ` · ${more} more not drawn` : ""}</figcaption>
  </figure>`;
}

function pickMiniNode(circle) {
  const figure = circle.closest(".lab-mini");
  figure.querySelectorAll(".is-picked").forEach((el) => el.classList.remove("is-picked"));
  circle.classList.add("is-picked");
  const caption = figure.querySelector(".lab-mini-caption");
  caption.innerHTML = `${escapeHtml(circle.dataset.name)} · <button class="lab-link" type="button" data-node="${escapeHtml(circle.dataset.miniNode)}" data-run="${escapeHtml(figure.dataset.run)}">open in the Graph tab</button>`;
}

function findRun(id) {
  return lab.lastRuns.find((r) => r.id === id);
}

function showRunInGraph(run, focusId = null) {
  lab.returnTo = { scrollY: window.scrollY, runId: run.id };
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

  labEl("labResults").addEventListener("keydown", (event) => {
    const circle = event.target.closest?.("[data-mini-node]");
    if (circle && (event.key === "Enter" || event.key === " ")) {
      event.preventDefault();
      pickMiniNode(circle);
    }
  });
  labEl("labResults").addEventListener("click", (event) => {
    const circle = event.target.closest("[data-mini-node]");
    if (circle) return pickMiniNode(circle);
    const target = event.target.closest("[data-run]:not(.lab-mini)");
    if (!target) return;
    const run = findRun(target.dataset.run);
    if (!run) return;
    if (target.dataset.action === "show-graph") showRunInGraph(run);
    else if (target.dataset.action === "add-eval") showAddToEval(run);
    else if (target.dataset.node) showRunInGraph(run, target.dataset.node);
  });
  labEl("labHistory").addEventListener("click", (event) => {
    const item = event.target.closest("[data-history]");
    if (item) openHistoryRun(item.dataset.history);
  });
}

// ── Evaluation sets ─────────────────────────────────────────────────────────
// One line per question in the editor:
//   question | anchors: Name, Name | expect: word, word

lab.eval = { sets: [], selected: null, report: null, partial: null, abort: null };

function evalSelected() {
  return lab.eval.sets.find((s) => s.id === lab.eval.selected) || null;
}

async function loadLabEvals(selectId = null) {
  try {
    lab.eval.sets = (await api("/api/lab/evals")).sets || [];
  } catch (err) {
    lab.eval.sets = [];
    labEl("labEvalStatus").textContent = labErrorInfo(err).message;
  }
  const wanted = selectId || lab.eval.selected || lab.prefs.evalSet;
  lab.eval.selected = lab.eval.sets.some((s) => s.id === wanted) ? wanted : lab.eval.sets[0]?.id || null;
  lab.eval.report = null;
  lab.eval.partial = null;
  renderLabEvals();
}

function renderLabEvals() {
  const select = labEl("labEvalSet");
  select.innerHTML = lab.eval.sets.length
    ? lab.eval.sets
        .map((s) => `<option value="${escapeHtml(s.id)}">${escapeHtml(s.name)} (${s.questions.length} questions)</option>`)
        .join("")
    : `<option value="">no sets yet</option>`;
  select.value = lab.eval.selected || "";
  const set = evalSelected();
  const running = lab.eval.abort !== null;
  for (const id of ["labEvalEdit", "labEvalDelete", "labEvalRun"]) labEl(id).disabled = !set || running;
  for (const id of ["labEvalSet", "labEvalNew", "labEvalReport"]) labEl(id).disabled = running;
  const reports = set?.reports || [];
  const reportSelect = labEl("labEvalReport");
  reportSelect.hidden = !reports.length;
  reportSelect.innerHTML = reports
    .map((r, i) => `<option value="${i}">${escapeHtml(new Date(r.created_at).toLocaleString())} · ${escapeHtml(r.chat_model)}${r.retrieval_only ? " · retrieval only" : ""}</option>`)
    .reverse()
    .join("");
  if (lab.eval.report === null && reports.length) lab.eval.report = reports.length - 1;
  if (reports.length) reportSelect.value = String(lab.eval.report);
  renderEvalMatrix();
}

function pct(value) {
  return value === null || value === undefined ? "—" : `${Math.round(value * 100)}%`;
}

function scoreClass(value) {
  if (value === null || value === undefined) return "lab-score-na";
  return value >= 0.8 ? "lab-score-hi" : value >= 0.5 ? "lab-score-mid" : "lab-score-lo";
}

function renderEvalMatrix() {
  const box = labEl("labEvalMatrix");
  const set = evalSelected();
  if (!set) {
    box.innerHTML = `<p class="lab-hint">Create a set, or use "Add to eval set" on a run card.</p>`;
    return;
  }
  const partial = lab.eval.partial;
  const report = partial || (lab.eval.report !== null ? set.reports[lab.eval.report] : null);
  if (!report) {
    box.innerHTML = `<p class="lab-hint">${set.questions.length} questions, no report yet. Tick the modes above and run.</p>`;
    return;
  }
  const modes = report.modes;
  const label = (m) => LAB_MODES.find((x) => x.id === m)?.label || m;
  const cell = (q, m) => report.cells.find((c) => c.question === q && c.mode === m);
  const rows = set.questions
    .map((question, qi) => {
      const tds = modes
        .map((m) => {
          const c = cell(qi, m);
          if (!c) return `<td class="lab-score-na">${partial ? "…" : "—"}</td>`;
          if (c.error) return `<td class="lab-score-lo" title="${escapeHtml(c.error)}">error</td>`;
          const tip = [
            `seeds ${pct(c.seed_recall)} · context ${pct(c.context_recall)}`,
            c.cited_recall !== null ? `cited ${pct(c.cited_recall)}` : "",
            c.keyword_recall !== null ? `expected words ${pct(c.keyword_recall)}` : "",
            c.missed_anchors.length ? `not reached: ${c.missed_anchors.join(", ")}` : "",
            c.missed_keywords.length ? `missing words: ${c.missed_keywords.join(", ")}` : "",
            `${formatMs(c.ms)}`,
          ]
            .filter(Boolean)
            .join("\n");
          return `<td class="${scoreClass(c.context_recall)}" title="${escapeHtml(tip)}">
            <strong>${pct(c.context_recall)}</strong><span class="lab-hint"> seeds ${pct(c.seed_recall)}${c.keyword_recall !== null ? ` · words ${pct(c.keyword_recall)}` : ""}</span></td>`;
        })
        .join("");
      return `<tr><th scope="row" title="${escapeHtml(question.anchors.map((a) => a.name).join(", "))}">${escapeHtml(question.question)}</th>${tds}</tr>`;
    })
    .join("");
  const means = modes
    .map((m) => {
      const cells = report.cells.filter((c) => c.mode === m && !c.error);
      const avg = (key) => {
        const values = cells.map((c) => c[key]).filter((v) => v !== null && v !== undefined);
        return values.length ? values.reduce((a, b) => a + b, 0) / values.length : null;
      };
      const context = avg("context_recall");
      return `<td class="${scoreClass(context)}"><strong>${pct(context)}</strong><span class="lab-hint"> seeds ${pct(avg("seed_recall"))}${report.retrieval_only ? "" : ` · cited ${pct(avg("cited_recall"))} · words ${pct(avg("keyword_recall"))}`}</span></td>`;
    })
    .join("");
  const misses = set.questions
    .flatMap((question, qi) =>
      modes.map((m) => {
        const c = cell(qi, m);
        if (!c) return "";
        const parts = c.error
          ? [`error: ${c.error}`]
          : [
              c.missed_anchors.length ? `not reached: ${c.missed_anchors.join(", ")}` : "",
              c.missed_keywords.length ? `missing words: ${c.missed_keywords.join(", ")}` : "",
            ].filter(Boolean);
        return parts.length
          ? `<li><strong>${escapeHtml(label(m))}</strong> · ${escapeHtml(question.question)}: ${escapeHtml(parts.join("; "))}</li>`
          : "";
      }),
    )
    .filter(Boolean);
  const details = misses.length
    ? `<details class="lab-eval-misses"><summary>Details: ${misses.length} misses</summary><ul>${misses.join("")}</ul></details>`
    : `<p class="lab-hint">Every anchor${report.retrieval_only ? "" : " and expected word"} was reached.</p>`;
  box.innerHTML = `<table class="lab-summary-table lab-eval-table">
    <caption class="lab-hint">Anchor recall in the context sent to the model (seeds in small type).</caption>
    <thead><tr><th scope="col">Question</th>${modes.map((m) => `<th scope="col">${escapeHtml(label(m))}</th>`).join("")}</tr></thead>
    <tbody>${rows}</tbody>
    <tfoot><tr><th scope="row">Mean</th>${means}</tr></tfoot>
  </table>${details}`;
}

function evalSetToText(set) {
  return (set?.questions || [])
    .map((q) =>
      [
        q.question,
        q.anchors.length ? `anchors: ${q.anchors.map((a) => a.name).join(", ")}` : "",
        q.expected.length ? `expect: ${q.expected.join(", ")}` : "",
      ]
        .filter(Boolean)
        .join(" | "),
    )
    .join("\n");
}

function evalTextToQuestions(text) {
  const list = (value) => value.split(",").map((v) => v.trim()).filter(Boolean);
  return text
    .split("\n")
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => {
      const [question, ...parts] = line.split("|").map((p) => p.trim());
      const anchors = parts.find((p) => /^anchors?:/i.test(p));
      const expect = parts.find((p) => /^expect(ed)?:/i.test(p));
      return {
        question,
        anchors: anchors ? list(anchors.replace(/^anchors?:/i, "")) : [],
        expected: expect ? list(expect.replace(/^expect(ed)?:/i, "")) : [],
      };
    });
}

function showEvalEditor(set = null) {
  showModal(`
    <h3>${set ? "Edit evaluation set" : "New evaluation set"}</h3>
    <label class="field-label" for="evalName">Name</label>
    <input id="evalName" class="path-input" type="text" value="${escapeHtml(set?.name || "")}" autofocus />
    <label class="field-label" for="evalQuestions">Questions, one per line</label>
    <textarea id="evalQuestions" class="path-input lab-eval-editor" rows="10" spellcheck="false"
      placeholder="Which families married into the Medici? | anchors: Albizzi, Ridolfi | expect: Albizzi">${escapeHtml(evalSetToText(set))}</textarea>
    <p class="lab-hint">Anchors are node names (or ids) a good retrieval should reach; "expect" lists words a good answer contains. Both are optional.${set?.reports.length ? " Changing or removing a question drops the stored reports; adding questions at the end keeps them." : ""}</p>
    <p id="evalEditorError" class="lab-error" role="alert"></p>
    <div class="modal-actions">
      <button data-action="cancel" class="ghost-button" type="button">Cancel</button>
      <button id="evalSave" type="button">Save</button>
    </div>
  `);
  const save = els.modalContainer.querySelector("#evalSave");
  save.addEventListener("click", async () => {
    const name = els.modalContainer.querySelector("#evalName").value.trim();
    const questions = evalTextToQuestions(els.modalContainer.querySelector("#evalQuestions").value);
    const error = els.modalContainer.querySelector("#evalEditorError");
    if (!name) return (error.textContent = "Give the set a name.");
    if (!questions.length) return (error.textContent = "Write at least one question.");
    save.disabled = true;
    try {
      const saved = await api("/api/lab/evals", {
        method: "POST",
        body: JSON.stringify({ id: set?.id || null, name, questions }),
      });
      closeModal();
      await loadLabEvals(saved.id);
      showToast(`Saved "${saved.name}"`);
    } catch (err) {
      error.textContent = labErrorInfo(err).message;
      save.disabled = false;
    }
  });
}

function confirmEvalDelete() {
  const set = evalSelected();
  if (!set) return;
  showModal(`
    <h3>Delete "${escapeHtml(set.name)}"?</h3>
    <p>Its ${set.questions.length} questions and ${set.reports.length} stored reports are removed. This cannot be undone.</p>
    <div class="modal-actions">
      <button data-action="cancel" class="ghost-button" type="button">Keep it</button>
      <button id="evalDeleteConfirm" type="button">Delete</button>
    </div>
  `);
  els.modalContainer.querySelector("#evalDeleteConfirm").addEventListener("click", async () => {
    try {
      await api(`/api/lab/evals/${encodeURIComponent(set.id)}`, { method: "DELETE" });
      closeModal();
      lab.eval.selected = null;
      await loadLabEvals();
      showToast(`Deleted "${set.name}"`);
    } catch (err) {
      showToast(labErrorInfo(err).message, "error");
    }
  });
}

async function runLabEval() {
  const set = evalSelected();
  if (!set || lab.eval.abort) return;
  const retrievalOnly = labEl("labEvalRetrieval").checked;
  const local = new Set(["vector", "text", "hybrid", "hybrid_bfs", "hybrid_ppr"]);
  const modes = selectedModes().filter((m) => !retrievalOnly || local.has(m));
  const status = labEl("labEvalStatus");
  if (!modes.length) {
    status.textContent = retrievalOnly
      ? "Tick at least one of vector, text or the hybrid modes (global and agentic need the model)."
      : "Tick at least one mode.";
    return;
  }
  const settings = labSettings();
  const params = { ...labParams(), retrieval_only: retrievalOnly };
  lab.eval.abort = new AbortController();
  lab.stopReason = null;
  const project = state.workspace.dbPath;
  lab.workProject = project;
  lab.eval.partial = { modes, retrieval_only: retrievalOnly, cells: [] };
  labEl("labEvalCancel").hidden = false;
  renderLabEvals();
  let cancelled = false;
  let stopped = false;
  try {
    for (const [i] of set.questions.entries()) {
      if (labProjectChanged(project)) {
        stopped = true;
        break;
      }
      status.textContent = `question ${i + 1} of ${set.questions.length} in ${modes.length} mode${modes.length === 1 ? "" : "s"}…`;
      try {
        const cells = await labCall(
          `/api/lab/evals/${encodeURIComponent(set.id)}/run`,
          { question: i, modes, settings, params },
          "This evaluation",
          lab.eval.abort.signal,
        );
        lab.eval.partial.cells.push(...cells);
      } catch (err) {
        if (isProjectStop(err)) {
          stopped = true;
          break;
        }
        if (err.name === "AbortError" || err.message.startsWith("cancelled")) {
          cancelled = true;
          break;
        }
        throw err;
      }
      renderEvalMatrix();
    }
    if (stopped) {
      status.textContent = "Stopped: the project was closed; the partial result is not saved.";
    } else if (cancelled) {
      status.textContent = `Cancelled after ${new Set(lab.eval.partial.cells.map((c) => c.question)).size} questions; the partial result is not saved.`;
    } else {
      const saved = await api(`/api/lab/evals/${encodeURIComponent(set.id)}/report`, {
        method: "POST",
        body: JSON.stringify({ modes, settings, params, cells: lab.eval.partial.cells }),
      });
      Object.assign(set, saved);
      lab.eval.partial = null;
      lab.eval.report = set.reports.length - 1;
      const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
      status.textContent = `Done: ${plural(set.questions.length, "question")} × ${plural(modes.length, "mode")}.${retrievalOnly ? " No model calls." : ""}`;
    }
  } catch (err) {
    status.textContent = err.message;
  } finally {
    lab.eval.abort = null;
    lab.workProject = null;
    labEl("labEvalCancel").hidden = true;
    renderLabEvals();
  }
}

function showAddToEval(run) {
  const names = lab.eval.sets.map((s) => `<option value="${escapeHtml(s.name)}"></option>`).join("");
  showModal(`
    <h3>Add this question to an evaluation set</h3>
    <p class="lab-hint">${escapeHtml(run.question)}</p>
    <p class="lab-hint">Anchors: the ${run.cited_ids?.length ? `${run.cited_ids.length} nodes the answer cited` : "top 3 seeds"}. You can edit them afterwards.</p>
    <label class="field-label" for="evalTarget">Set (a new name creates it)</label>
    <input id="evalTarget" class="path-input" type="text" list="evalTargetNames" value="${escapeHtml(evalSelected()?.name || "")}" autofocus />
    <datalist id="evalTargetNames">${names}</datalist>
    <p id="evalAddError" class="lab-error" role="alert"></p>
    <div class="modal-actions">
      <button data-action="cancel" class="ghost-button" type="button">Cancel</button>
      <button id="evalAddConfirm" type="button">Add</button>
    </div>
  `);
  els.modalContainer.querySelector("#evalAddConfirm").addEventListener("click", async () => {
    const setName = els.modalContainer.querySelector("#evalTarget").value.trim();
    const error = els.modalContainer.querySelector("#evalAddError");
    if (!setName) return (error.textContent = "Name the set.");
    try {
      const saved = await api("/api/lab/evals/from-run", {
        method: "POST",
        body: JSON.stringify({ set_name: setName, run_id: run.id }),
      });
      closeModal();
      await loadLabEvals(saved.id);
      showToast(`Added to "${saved.name}" (${saved.questions.length} questions)`);
    } catch (err) {
      error.textContent = labErrorInfo(err).message;
    }
  });
}

function bindLabEvalEvents() {
  labEl("labEvalSet").addEventListener("change", (event) => {
    lab.eval.selected = event.target.value || null;
    lab.prefs.evalSet = lab.eval.selected;
    saveLabPrefs();
    lab.eval.report = null;
    renderLabEvals();
  });
  labEl("labEvalReport").addEventListener("change", (event) => {
    lab.eval.report = Number(event.target.value);
    renderEvalMatrix();
  });
  labEl("labEvalNew").addEventListener("click", () => showEvalEditor(null));
  labEl("labEvalEdit").addEventListener("click", () => showEvalEditor(evalSelected()));
  labEl("labEvalDelete").addEventListener("click", confirmEvalDelete);
  labEl("labEvalRun").addEventListener("click", runLabEval);
  labEl("labEvalCancel").addEventListener("click", () => lab.eval.abort?.abort());
}

// The workbench reloads on project switches; keep the lab in step.
if (typeof refreshWorkbench === "function") {
  const originalRefreshWorkbench = refreshWorkbench;
  // eslint-disable-next-line no-global-assign
  refreshWorkbench = async function (...args) {
    const result = await originalRefreshWorkbench.apply(this, args);
    state.labGraphHint = null;
    // Lab work started on another project stops now, before its next request.
    if (lab.workProject !== null && labProjectChanged(lab.workProject)) {
      lab.stopReason = "project";
      lab.abort?.abort();
      lab.eval.abort?.abort();
    }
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
