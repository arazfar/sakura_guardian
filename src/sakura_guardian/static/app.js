const TOKEN_KEY = "sakura-guardian.access-token";
const DEMO_MODE = document.documentElement.dataset.demo === "true";
const DEMO_LABELS = { acme: "Acme", harbor: "Harbor" };
const DEMO_QUESTION = "架空商事案件の納期は？";
const SOURCE_NAMES = { email: "メール", minutes: "議事録", chat: "チャット", document: "文書" };
const $ = (id) => document.getElementById(id);

const views = {
  boot: $("boot-view"),
  access: $("access-view"),
  workspace: $("workspace-view"),
};
const accessForm = $("access-form");
const accessToken = $("access-token");
const accessError = $("access-error");
const accessSubmit = $("access-submit");
const accessSubmitLabel = $("access-submit-label");
const searchForm = $("search-form");
const searchInput = $("search-input");
const searchSubmit = $("search-submit");
const searchSubmitLabel = $("search-submit-label");
const searchError = $("search-error");
const answerForm = $("answer-form");
const answerInput = $("answer-input");
const answerRole = $("answer-role");
const answerSubmit = $("answer-submit");
const answerSubmitLabel = $("answer-submit-label");
const answerError = $("answer-error");
const answerContent = $("answer-content");
const evidenceSection = $("evidence-section");
const evidenceList = $("evidence-list");
const evidenceCount = $("evidence-count");
const resultsContent = $("results-content");
const resultsQuery = $("results-query");
const resultCount = $("result-count");
const detailContent = $("detail-content");
const detailPanel = document.querySelector(".detail-panel");
const backButton = $("back-button");
const announcer = $("announcer");

const state = {
  token: null,
  selectedId: null,
  history: [],
  searchSequence: 0,
  nodeSequence: 0,
  searchController: null,
  nodeController: null,
  authSequence: 0,
  authController: null,
  demoSequence: 0,
  demoController: null,
  demoTarget: "acme",
  demoWorkspace: "acme",
  answerSequence: 0,
  answerController: null,
  mode: "ask",
};
let presenterWorkspace = null;
let presenterSwitch = null;

const ICONS = {
  search: '<svg aria-hidden="true" viewBox="0 0 24 24"><circle cx="11" cy="11" r="7"></circle><path d="m20 20-4-4"></path></svg>',
  project: '<svg aria-hidden="true" viewBox="0 0 24 24"><path d="M3 7.5A1.5 1.5 0 0 1 4.5 6H9l2 2h8.5A1.5 1.5 0 0 1 21 9.5v8a1.5 1.5 0 0 1-1.5 1.5h-15A1.5 1.5 0 0 1 3 17.5z"></path></svg>',
  person: '<svg aria-hidden="true" viewBox="0 0 24 24"><circle cx="12" cy="8" r="3.5"></circle><path d="M5.5 20a6.5 6.5 0 0 1 13 0"></path></svg>',
  file: '<svg aria-hidden="true" viewBox="0 0 24 24"><path d="M6 3h8l4 4v14H6z"></path><path d="M14 3v5h4M9 12h6M9 16h5"></path></svg>',
  arrowRight: '<svg aria-hidden="true" viewBox="0 0 24 24"><path d="M5 12h14M13 6l6 6-6 6"></path></svg>',
  arrowLeft: '<svg aria-hidden="true" viewBox="0 0 24 24"><path d="M19 12H5m6 6-6-6 6-6"></path></svg>',
  connections: '<svg aria-hidden="true" viewBox="0 0 24 24"><circle cx="6" cy="12" r="3"></circle><circle cx="18" cy="6" r="3"></circle><circle cx="18" cy="18" r="3"></circle><path d="m8.5 10.5 7-3M8.5 13.5l7 3"></path></svg>',
};

class ApiError extends Error {
  constructor(status) {
    super(`Request failed with status ${status}`);
    this.status = status;
  }
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function icon(name) {
  // ICONS is fixed local markup. All API-provided values use textContent.
  const template = document.createElement("template");
  template.innerHTML = ICONS[name];
  return template.content.firstElementChild.cloneNode(true);
}

function entityIcon(type) {
  const tone = type === "Person" ? "person" : "project";
  const node = element("span", `entity-icon ${tone}`);
  node.setAttribute("aria-hidden", "true");
  node.append(icon(type === "Person" ? "person" : "project"));
  return node;
}

function announce(message) {
  announcer.textContent = message;
}

function savedToken() {
  try { return sessionStorage.getItem(TOKEN_KEY); } catch { return null; }
}

function saveToken(token) {
  try { sessionStorage.setItem(TOKEN_KEY, token); } catch { /* Memory-only access still works. */ }
}

function forgetToken() {
  try { sessionStorage.removeItem(TOKEN_KEY); } catch { /* No-op when storage is unavailable. */ }
}

async function api(path, { token = state.token, signal, method = "GET", body } = {}) {
  let response;
  try {
    const headers = { Accept: "application/json", Authorization: `Bearer ${token || ""}` };
    if (body !== undefined) headers["Content-Type"] = "application/json";
    response = await fetch(path, {
      method,
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
      cache: "no-store",
      signal,
    });
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new ApiError(0);
  }
  if (response.status === 204) return null;
  const data = await response.json().catch(() => null);
  if (!response.ok) throw new ApiError(response.status);
  if (data === null) throw new ApiError(0);
  return data;
}

function errorMessage(error) {
  if (error.status === 0) return "The local service could not be reached. Check that Uvicorn is running, then try again.";
  if (error.status === 503) return "Your graph is temporarily unavailable. Please try again.";
  return "Something went wrong. Please try again.";
}

function cancelGraphRequests() {
  state.searchController?.abort();
  state.nodeController?.abort();
  state.answerController?.abort();
  state.searchSequence += 1;
  state.nodeSequence += 1;
  state.answerSequence += 1;
}

function beginAuthRequest() {
  state.authController?.abort();
  const controller = new AbortController();
  state.authController = controller;
  const sequence = ++state.authSequence;
  return { controller, sequence };
}

function invalidateAuthRequest() {
  state.authController?.abort();
  state.authSequence += 1;
}

function setView(name) {
  Object.entries(views).forEach(([key, view]) => { view.hidden = key !== name; });
  $("lock-button").hidden = DEMO_MODE || name !== "workspace";
}

function emptyState(title, description, iconName = "search") {
  const wrapper = element("div", "empty-state");
  const symbol = element("span", "empty-icon");
  symbol.append(icon(iconName));
  wrapper.append(symbol, element("h3", "", title), element("p", "", description));
  return wrapper;
}

function loadingState(message) {
  const wrapper = element("div", "empty-state");
  const spinner = element("span", "spinner");
  spinner.setAttribute("aria-hidden", "true");
  wrapper.append(spinner, element("h3", "", message));
  return wrapper;
}

function resetExplorer() {
  setSearchBusy(false);
  state.selectedId = null;
  state.history = [];
  searchInput.value = "";
  searchError.hidden = true;
  resultCount.hidden = true;
  resultsQuery.hidden = true;
  resultsContent.replaceChildren(emptyState("Start with a search", "Matching projects and people will appear here."));
  detailContent.replaceChildren(emptyState("Every connection has a source", "Select a result to follow its relationships and inspect supporting files.", "connections"));
  backButton.hidden = true;
  resetAnswer();
}

function resetAnswer() {
  setAnswerBusy(false);
  answerInput.value = "";
  answerError.hidden = true;
  answerContent.replaceChildren(emptyState(
    "10〜20分の探索を、1回の質問に",
    "回答には根拠の番号が付きます。番号から原文の該当箇所をすぐ確認できます。",
  ));
  evidenceSection.hidden = true;
  evidenceList.replaceChildren();
}

function setMode(mode) {
  state.mode = mode;
  $("ask-view").hidden = mode !== "ask";
  $("graph-view").hidden = mode !== "graph";
  $("ask-tab").setAttribute("aria-pressed", String(mode === "ask"));
  $("graph-tab").setAttribute("aria-pressed", String(mode === "graph"));
}

function clearAccessTokenField() {
  accessToken.value = "";
  accessToken.type = "password";
  $("toggle-token").textContent = "Show";
  $("toggle-token").setAttribute("aria-pressed", "false");
}

function displayWorkspace() {
  clearAccessTokenField();
  setView("workspace");
  setMode(state.mode);
  (state.mode === "ask" ? answerInput : searchInput).focus({ preventScroll: true });
}

function displayAccess(message = "") {
  invalidateAuthRequest();
  state.demoController?.abort();
  state.demoSequence += 1;
  cancelGraphRequests();
  resetExplorer();
  state.token = null;
  forgetToken();
  clearAccessTokenField();
  accessError.textContent = message;
  accessError.hidden = !message;
  setView("access");
  accessSubmit.disabled = false;
  accessSubmitLabel.textContent = "Continue to your workspace";
  accessToken.focus({ preventScroll: true });
}

function handleUnauthorized(error) {
  if (error.status !== 401) return false;
  if (DEMO_MODE) {
    showDemoError("This temporary demo credential is no longer valid. Stop and relaunch the demo.");
  } else {
    displayAccess("That access token is invalid or expired. Enter your token to continue.");
  }
  return true;
}

async function restoreAccess() {
  const token = savedToken();
  if (!token) {
    displayAccess();
    return;
  }
  const { controller, sequence } = beginAuthRequest();
  state.token = token;
  try {
    await api("/auth/check", { signal: controller.signal });
    if (sequence !== state.authSequence) return;
    resetExplorer();
    displayWorkspace();
  } catch (error) {
    if (error.name === "AbortError" || sequence !== state.authSequence) return;
    const message = error.status === 401
      ? "Your saved access token is no longer valid. Enter your token to continue."
      : errorMessage(error);
    displayAccess(message);
  }
}

async function connect(event) {
  event.preventDefault();
  if (DEMO_MODE) return;
  const token = accessToken.value.trim();
  accessError.hidden = true;
  if (!token) {
    accessError.textContent = "Enter your access token to continue.";
    accessError.hidden = false;
    accessToken.focus();
    return;
  }

  const { controller, sequence } = beginAuthRequest();
  accessSubmit.disabled = true;
  accessSubmitLabel.textContent = "Checking access…";
  try {
    await api("/auth/check", { token, signal: controller.signal });
    if (sequence !== state.authSequence) return;
    state.token = token;
    saveToken(token);
    resetExplorer();
    displayWorkspace();
    announce("Workspace opened. Search projects and people.");
  } catch (error) {
    if (error.name === "AbortError" || sequence !== state.authSequence) return;
    accessError.textContent = error.status === 401
      ? "That access token is invalid. Check the token and try again."
      : errorMessage(error);
    accessError.hidden = false;
    accessToken.focus();
  } finally {
    if (sequence === state.authSequence) {
      accessSubmit.disabled = false;
      accessSubmitLabel.textContent = "Continue to your workspace";
    }
  }
}

function setSearchBusy(busy) {
  searchSubmit.disabled = busy;
  searchSubmitLabel.textContent = busy ? "Searching…" : "Search";
  searchForm.setAttribute("aria-busy", String(busy));
}

function updateResultSelection() {
  resultsContent.querySelectorAll("[data-result-id]").forEach((button) => {
    button.setAttribute("aria-pressed", String(button.dataset.resultId === state.selectedId));
  });
}

function renderResults(results, query) {
  resultsContent.replaceChildren();
  resultsQuery.textContent = `Results for “${query}”`;
  resultsQuery.hidden = false;
  resultCount.textContent = String(results.length);
  resultCount.hidden = false;

  if (!results.length) {
    resultsContent.append(emptyState("No matches found", "Try a different project name, person, or source ID."));
    return;
  }

  const list = element("ul", "result-list");
  results.forEach((node) => {
    const item = element("li");
    const button = element("button", "result-button");
    button.type = "button";
    button.dataset.resultId = node.id;
    button.setAttribute("aria-pressed", "false");
    const copy = element("span", "result-copy");
    copy.append(element("span", "result-name", node.name), element("span", "result-meta", `${node.type} · ${node.id}`));
    button.append(entityIcon(node.type), copy);
    button.addEventListener("click", () => openNode(node.id, { resetHistory: true, focusAfter: true, scroll: true }));
    item.append(button);
    list.append(item);
  });
  resultsContent.append(list);
}

function renderDetailError(message, nodeId) {
  const wrapper = emptyState("Couldn’t load connections", message, "connections");
  const retry = element("button", "button", "Try again");
  retry.type = "button";
  retry.addEventListener("click", () => openNode(nodeId, { focusAfter: true }));
  wrapper.append(retry);
  detailContent.replaceChildren(wrapper);
}

function ownership(current, relationship) {
  const outgoing = relationship.direction === "outgoing";
  return {
    project: outgoing ? current : relationship.node,
    owner: outgoing ? relationship.node : current,
  };
}

function followNeighbor(neighbor) {
  if (state.selectedId && state.selectedId !== neighbor.id) {
    state.history.push(state.selectedId);
  }
  openNode(neighbor.id, { focusAfter: true, scroll: true });
}

function factNodeName(node, isNeighbor) {
  if (!isNeighbor) return element("strong", "fact-node-name", node.name);
  const button = element("button", "neighbor-button");
  button.type = "button";
  button.setAttribute("aria-label", `Open ${node.name}, ${node.type}`);
  button.append(
    icon(node.type === "Person" ? "person" : "project"),
    element("span", "neighbor-name", node.name),
  );
  button.addEventListener("click", () => followNeighbor(node));
  return button;
}

function sourceDisclosure(filename, relationship, current) {
  const { project, owner } = ownership(current, relationship);
  const details = element("details", "source-details");
  const summary = element("summary", "source-file");
  summary.append(icon("file"), element("span", "", filename));

  const imported = element("section", "imported-fact");
  imported.setAttribute("aria-label", "Imported fact");
  imported.append(element("h5", "", "Imported fact"));
  imported.append(
    element(
      "p",
      "imported-edge",
      `${project.name} → OWNED_BY → ${owner.name}`,
    ),
  );
  const fields = element("dl");
  [
    ["Project", `${project.name} (${project.id})`],
    ["Owner", `${owner.name} (${owner.id})`],
    ["Filename", filename],
  ].forEach(([label, value]) => {
    const row = element("div");
    row.append(element("dt", "", label), element("dd", "", value));
    fields.append(row);
  });
  imported.append(fields);
  details.append(summary, imported);
  return details;
}

function relationshipCard(relationship, current) {
  const card = element("li", "relationship-card");
  const main = element("div", "relationship-main");
  const direction = element("span", "direction-icon");
  direction.title = relationship.direction === "outgoing" ? "Outgoing relationship" : "Incoming relationship";
  direction.append(icon(relationship.direction === "outgoing" ? "arrowRight" : "arrowLeft"));

  const copy = element("div", "relationship-copy");
  const neighbor = relationship.node;
  if (relationship.relationship === "OWNED_BY") {
    const { project, owner } = ownership(current, relationship);
    copy.append(element("span", "relationship-label", "Project ownership"));
    const answer = element("p", "relationship-answer");
    answer.append(
      factNodeName(owner, owner === neighbor),
      document.createTextNode(" owns "),
      factNodeName(project, project === neighbor),
    );
    copy.append(answer);
  } else {
    copy.append(
      element("span", "relationship-label", relationship.relationship.toLowerCase().replaceAll("_", " ")),
      factNodeName(neighbor, true),
    );
  }
  copy.append(element("span", "neighbor-type", `${neighbor.type} · ${neighbor.id}`));
  main.append(direction, copy);

  const sourceBlock = element("div", "source-block");
  sourceBlock.append(element("span", "source-label", relationship.sources.length ? "Supporting files" : "Source files"));
  const sources = element("div", "source-list");
  if (relationship.sources.length) {
    relationship.sources.forEach((filename) => {
      if (relationship.relationship === "OWNED_BY") {
        sources.append(sourceDisclosure(filename, relationship, current));
      } else {
        const source = element("span", "source-file");
        source.append(icon("file"), document.createTextNode(filename));
        sources.append(source);
      }
    });
  } else {
    sources.append(element("span", "muted", "No source files recorded"));
  }
  sourceBlock.append(sources);
  card.append(main, sourceBlock);
  return card;
}

function relationshipGroup(direction, relationships, current) {
  const section = element("section", "relationship-group");
  const title = direction === "outgoing" ? "Outgoing" : "Incoming";
  const heading = element("div", "relationship-group-heading");
  heading.append(
    element("h4", "", title),
    element("span", "", `${relationships.length} ${relationships.length === 1 ? "relationship" : "relationships"}`),
  );
  const list = element("ul", "relationship-list");
  relationships.forEach((relationship) => list.append(relationshipCard(relationship, current)));
  section.append(heading, list);
  return section;
}

function renderNode(data) {
  const fragment = document.createDocumentFragment();
  const selected = element("div", "selected-entity");
  selected.append(entityIcon(data.node.type));
  const copy = element("div", "selected-copy");
  copy.append(element("div", "selected-type", data.node.type));
  const heading = element("h3", "", data.node.name);
  heading.id = "selected-node-heading";
  heading.tabIndex = -1;
  copy.append(heading, element("span", "node-id", data.node.id));
  selected.append(copy);
  fragment.append(selected);

  if (!data.neighbors.length) {
    fragment.append(emptyState("No immediate connections", "This node has no incoming or outgoing relationships in the current graph.", "connections"));
  } else {
    ["outgoing", "incoming"].forEach((direction) => {
      const relationships = data.neighbors.filter((relationship) => relationship.direction === direction);
      if (relationships.length) fragment.append(relationshipGroup(direction, relationships, data.node));
    });
  }
  detailContent.replaceChildren(fragment);
  backButton.hidden = !state.history.length;
  return heading;
}

async function openNode(nodeId, { resetHistory = false, focusAfter = false, scroll = false } = {}) {
  state.nodeController?.abort();
  const controller = new AbortController();
  state.nodeController = controller;
  const sequence = ++state.nodeSequence;
  if (resetHistory) state.history = [];
  state.selectedId = nodeId;
  updateResultSelection();
  backButton.hidden = !state.history.length;
  detailContent.replaceChildren(loadingState("Loading connections…"));

  try {
    const data = await api(`/nodes/${encodeURIComponent(nodeId)}/neighbors`, { signal: controller.signal });
    if (sequence !== state.nodeSequence) return;
    if (!data?.node || !Array.isArray(data.neighbors)) throw new ApiError(0);
    const heading = renderNode(data);
    announce(`${data.node.name}. ${data.neighbors.length} immediate ${data.neighbors.length === 1 ? "relationship" : "relationships"}.`);
    if (focusAfter) heading.focus({ preventScroll: true });
    if (scroll && window.matchMedia("(max-width: 800px)").matches) {
      detailPanel.scrollIntoView({ behavior: "auto", block: "start" });
    }
  } catch (error) {
    if (error.name === "AbortError" || sequence !== state.nodeSequence) return;
    if (handleUnauthorized(error)) return;
    if (error.status === 404) {
      renderDetailError("This node is not present in the current graph. Run a new search to refresh your results.", nodeId);
    } else if (error.status === 409) {
      renderDetailError("This source ID is shared by multiple node types. Ask your workspace operator to disambiguate it.", nodeId);
    } else {
      renderDetailError(errorMessage(error), nodeId);
    }
  }
}

async function search(event) {
  event.preventDefault();
  const query = searchInput.value.trim();
  searchError.hidden = true;
  if (!query) {
    searchError.textContent = "Enter a project name, person, or source ID.";
    searchError.hidden = false;
    searchInput.focus();
    return;
  }

  state.searchController?.abort();
  state.nodeController?.abort();
  const controller = new AbortController();
  state.searchController = controller;
  const sequence = ++state.searchSequence;
  state.nodeSequence += 1;
  state.selectedId = null;
  state.history = [];
  backButton.hidden = true;
  resultCount.hidden = true;
  resultsQuery.hidden = true;
  resultsContent.replaceChildren(loadingState("Searching your graph…"));
  detailContent.replaceChildren(emptyState("Select a search result", "Choose a project or person to inspect its connections.", "connections"));
  setSearchBusy(true);

  try {
    const data = await api(`/search?q=${encodeURIComponent(query)}`, { signal: controller.signal });
    if (sequence !== state.searchSequence) return;
    if (!Array.isArray(data.results)) throw new ApiError(0);
    renderResults(data.results, query);
    announce(`${data.results.length} ${data.results.length === 1 ? "result" : "results"} for ${query}.`);
    if (data.results.length) {
      await openNode(data.results[0].id, { resetHistory: true });
    } else {
      detailContent.replaceChildren(emptyState("Nothing selected", "A node’s relationships and supporting files will appear here.", "connections"));
    }
  } catch (error) {
    if (error.name === "AbortError" || sequence !== state.searchSequence) return;
    if (handleUnauthorized(error)) return;
    resultCount.hidden = true;
    resultsContent.replaceChildren(emptyState("Search not completed", "Review the message above and try again."));
    searchError.textContent = errorMessage(error);
    searchError.hidden = false;
  } finally {
    if (sequence === state.searchSequence) setSearchBusy(false);
  }
}

function setAnswerBusy(busy) {
  answerSubmit.disabled = busy;
  answerSubmitLabel.textContent = busy ? "検索・生成中…" : "回答を生成";
  answerForm.setAttribute("aria-busy", String(busy));
}

function openEvidence(index) {
  evidenceList.querySelectorAll(".highlighted").forEach((card) => card.classList.remove("highlighted"));
  const card = $(`evidence-${index}`);
  if (!card) return;
  card.open = true;
  card.classList.add("highlighted");
  card.scrollIntoView({ behavior: "auto", block: "center" });
}

function citationButtons(statement, sourceIndexes) {
  if (!Array.isArray(statement.citations)) return document.createDocumentFragment();
  const citations = element("span", "citations");
  [...new Set(statement.citations)].forEach((chunkId) => {
    const index = sourceIndexes.get(chunkId);
    if (!index) return;
    const button = element("button", "citation-button", `[${index}]`);
    button.type = "button";
    button.title = "根拠を開く";
    button.setAttribute("aria-label", `根拠 ${index} を開く`);
    button.addEventListener("click", () => openEvidence(index));
    citations.append(button);
  });
  return citations;
}

function statementNode(statement, tag, sourceIndexes) {
  const node = element(tag);
  node.append(document.createTextNode(statement.text), citationButtons(statement, sourceIndexes));
  return node;
}

function answerSection(title, statements, sourceIndexes) {
  const section = element("section", "answer-section");
  const heading = element("h3");
  heading.append(icon("connections"), document.createTextNode(title));
  const list = element("ul");
  statements.forEach((statement) => list.append(statementNode(statement, "li", sourceIndexes)));
  section.append(heading, list);
  return section;
}

function evidenceCard(hit, index) {
  const details = element("details", "evidence-card");
  details.id = `evidence-${index}`;
  const summary = element("summary");
  summary.append(element("span", "evidence-number", String(index)));
  const title = element("span", "evidence-title");
  title.append(
    element("strong", "", hit.title),
    element("span", "", `${SOURCE_NAMES[hit.source] || hit.source} · ${hit.date} · ${hit.doc_id}`),
  );
  summary.append(title);
  const body = element("div", "evidence-body");
  body.append(element("p", "", hit.text));
  const context = [hit.chunk_id, `記録者: ${hit.author}`];
  if (hit.section) context.push(hit.section);
  body.append(element("p", "evidence-source-meta", context.join(" · ")));
  details.append(summary, body);
  return details;
}

function renderAnswer(data, role, elapsed) {
  if (!data?.answer || typeof data.answer.text !== "string" || !Array.isArray(data.sources)) {
    throw new ApiError(0);
  }
  const sourceIndexes = new Map(data.sources.map((hit, index) => [hit.chunk_id, index + 1]));
  const article = element("article", "answer-card");
  const primary = element("div", "answer-card-primary");
  primary.append(element("p", "eyebrow", "回答"));
  primary.append(statementNode(data.answer, "p", sourceIndexes));
  const lead = primary.querySelector("p:last-child");
  lead.className = "answer-lead";
  const time = elapsed >= 1000 ? `${(elapsed / 1000).toFixed(1)}秒` : `${elapsed}ms`;
  primary.append(element(
    "p",
    "answer-meta",
    `${role}ロール · DeepSeek V4.1 · ${data.sources.length}件の根拠 · ${time}`,
  ));
  article.append(primary);

  const sections = element("div", "answer-statements");
  [
    ["決定事項", data.decisions],
    ["注意事項", data.cautions],
    ["次のアクション", data.next_actions],
  ].forEach(([title, statements]) => {
    if (Array.isArray(statements) && statements.length) {
      sections.append(answerSection(title, statements, sourceIndexes));
    }
  });
  if (sections.childElementCount) article.append(sections);
  answerContent.replaceChildren(article);

  evidenceList.replaceChildren(...data.sources.map((hit, index) => evidenceCard(hit, index + 1)));
  evidenceCount.textContent = String(data.sources.length);
  evidenceSection.hidden = data.sources.length === 0;
  announce(`回答を生成しました。根拠は${data.sources.length}件です。`);
}

function answerErrorMessage(error) {
  if (error.status === 503) {
    return "回答サービスを利用できません。APIキー、ネットワーク、ナレッジベースを確認して再試行してください。";
  }
  if (error.status === 422) return "質問と閲覧ロールを確認してください。質問は200文字以内です。";
  return errorMessage(error);
}

async function askQuestion(event) {
  event.preventDefault();
  const question = answerInput.value.trim();
  const role = answerRole.value;
  answerError.hidden = true;
  if (!question) {
    answerError.textContent = "質問を入力してください。";
    answerError.hidden = false;
    answerInput.focus();
    return;
  }

  state.answerController?.abort();
  const controller = new AbortController();
  state.answerController = controller;
  const sequence = ++state.answerSequence;
  setAnswerBusy(true);
  evidenceSection.hidden = true;
  answerContent.replaceChildren(loadingState("資料を横断検索し、根拠を確認しています…"));
  const started = performance.now();

  try {
    const data = await api("/knowledge/answer", {
      method: "POST",
      body: { question, role },
      signal: controller.signal,
    });
    if (sequence !== state.answerSequence) return;
    renderAnswer(data, role, Math.round(performance.now() - started));
  } catch (error) {
    if (error.name === "AbortError" || sequence !== state.answerSequence) return;
    if (handleUnauthorized(error)) return;
    answerContent.replaceChildren(emptyState("回答を生成できませんでした", "質問を確認して、もう一度お試しください。"));
    answerError.textContent = answerErrorMessage(error);
    answerError.hidden = false;
    announce("回答を生成できませんでした。");
  } finally {
    if (sequence === state.answerSequence) setAnswerBusy(false);
  }
}

function updatePresenter() {
  if (!presenterWorkspace || !presenterSwitch) return;
  presenterWorkspace.textContent = DEMO_LABELS[state.demoWorkspace];
  const next = state.demoTarget === "acme" ? "harbor" : "acme";
  presenterSwitch.textContent = `Present ${DEMO_LABELS[next]}`;
}

function setupDemoPresenter() {
  const controls = element("div", "presenter-controls");
  controls.setAttribute("aria-label", "Demo presenter controls");
  controls.append(element("span", "mock-badge", "Mock data"));
  const workspace = element("span", "workspace-label", "Workspace ");
  presenterWorkspace = element("strong");
  presenterWorkspace.id = "presenter-workspace";
  workspace.append(presenterWorkspace);
  presenterSwitch = element("button", "button presenter-switch", "Present Harbor");
  presenterSwitch.id = "presenter-switch";
  presenterSwitch.type = "button";
  presenterSwitch.addEventListener("click", () => {
    const target = state.demoTarget === "acme" ? "harbor" : "acme";
    startDemoWorkspace(target);
  });
  controls.append(workspace, presenterSwitch);
  document.querySelector(".header-actions").prepend(controls);
  document.querySelector(".privacy-label").hidden = true;
  updatePresenter();
}

async function requestDemoSession(workspace, signal) {
  let response;
  try {
    response = await fetch("/demo/session", {
      method: "POST",
      headers: { Accept: "application/json", "Content-Type": "application/json" },
      body: JSON.stringify({ workspace }),
      cache: "no-store",
      signal,
    });
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new ApiError(0);
  }
  const data = await response.json().catch(() => null);
  if (!response.ok) throw new ApiError(response.status);
  return data;
}

function showDemoError(message) {
  state.demoController?.abort();
  state.demoSequence += 1;
  invalidateAuthRequest();
  cancelGraphRequests();
  state.token = null;
  forgetToken();
  resetExplorer();
  announce("");
  accessForm.hidden = true;
  $("access-title").textContent = "Demo unavailable";
  accessError.textContent = message;
  accessError.hidden = false;
  setView("access");
}

async function startDemoWorkspace(workspace) {
  state.demoController?.abort();
  const controller = new AbortController();
  state.demoController = controller;
  const sequence = ++state.demoSequence;
  invalidateAuthRequest();
  cancelGraphRequests();
  state.token = null;
  forgetToken();
  state.demoTarget = workspace;
  state.demoWorkspace = workspace;
  updatePresenter();
  resetExplorer();
  announce("");
  views.boot.querySelector("p").textContent = `Preparing ${DEMO_LABELS[workspace]}’s Atlas…`;
  setView("boot");

  try {
    const session = await requestDemoSession(workspace, controller.signal);
    if (sequence !== state.demoSequence) return;
    if (
      session?.workspace !== workspace
      || session.label !== DEMO_LABELS[workspace]
      || typeof session.token !== "string"
      || !session.token
    ) {
      throw new ApiError(0);
    }
    state.token = session.token;
    setMode("ask");
    displayWorkspace();
    answerInput.value = DEMO_QUESTION;
    await askQuestion({ preventDefault() {} });
  } catch (error) {
    if (error.name === "AbortError" || sequence !== state.demoSequence) return;
    showDemoError(errorMessage(error));
  }
}

accessForm.addEventListener("submit", connect);
searchForm.addEventListener("submit", search);
answerForm.addEventListener("submit", askQuestion);
$("ask-tab").addEventListener("click", () => setMode("ask"));
$("graph-tab").addEventListener("click", () => setMode("graph"));
document.querySelectorAll("#ask-view [data-question]").forEach((button) => {
  button.addEventListener("click", () => {
    answerInput.value = button.dataset.question;
    askQuestion({ preventDefault() {} });
  });
});
answerRole.addEventListener("change", () => {
  if (answerInput.value.trim() && state.token) askQuestion({ preventDefault() {} });
});
$("lock-button").addEventListener("click", () => {
  displayAccess();
  announce("Workspace locked.");
});
$("toggle-token").addEventListener("click", () => {
  const show = accessToken.type === "password";
  accessToken.type = show ? "text" : "password";
  $("toggle-token").textContent = show ? "Hide" : "Show";
  $("toggle-token").setAttribute("aria-pressed", String(show));
});
backButton.addEventListener("click", () => {
  const previous = state.history.pop();
  if (previous) openNode(previous, { focusAfter: true, scroll: true });
});

if (DEMO_MODE) {
  setupDemoPresenter();
  startDemoWorkspace("acme");
} else {
  restoreAccess();
}
