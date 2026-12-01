"use strict";

// The demo page. Everything the server returns (passages, titles, node and file names) is a
// client's data: it is only ever set as text, never parsed as markup.

const SOURCE_NAMES = { email: "✉️ メール", minutes: "📝 議事録", chat: "💬 チャット", document: "📄 文書" };
const SCOPE_TEXT = {
  idle: ["🔑 トークンを入力してください", "トークンに紐づくクライアントのナレッジだけを読み込みます。"],
  wrong: ["⚠️ このトークンは使えません", "正しいトークンを貼り付け直してください。"],
  offline: ["⚠️ サーバーから応答がありません", "サーバーが起動しているか確認して、トークンを貼り付け直してください。"],
};
const NO_DOCUMENTS = "このクライアントの資料はまだ読み込まれていません。資料を取り込んでから、もう一度質問してください。";
const NO_GRAPH = "このクライアントのグラフはまだ作成されていません。グラフを作成してから、もう一度検索してください。";
const NOTHING_FOUND = "関連する箇所は見つかりませんでした。別の言葉で質問してみてください。";
const RAW_HINT = "質問に関連する箇所を、資料からそのまま表示しています。";
const CITED_HINT = "回答の根拠となった箇所を、資料からそのまま表示しています。";

const $ = (id) => document.getElementById(id);

// Kept in memory only. `token` is the last one the server accepted; `synthesis` is whether the
// server writes answers; `awaiting` is a question asked before any token was accepted; the rest
// is what to repeat when the token changes to another client's.
const state = { token: "", synthesis: false, awaiting: null, question: "", lookup: "", nodeId: "" };
let nodes = []; // the last node search, for "back to results"

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function say(id, text, isProblem = false) {
  $(id).textContent = text;
  $(id).classList.toggle("problem", isProblem);
}

function problem(status, notLoaded) {
  if (status === 401) return "このトークンは使えません。正しいトークンを貼り付け直してください。";
  if (status === 503) return notLoaded;
  if (status === 0) return "サーバーに接続できません。サーバーが起動しているか確認してください。";
  return "サーバーがエラー（" + status + "）を返しました。もう一度お試しください。";
}

// One place talks to the server: every call carries the current token as its only credential.
async function request(path, token = state.token, send = null) {
  const headers = { Authorization: "Bearer " + token };
  if (send) headers["Content-Type"] = "application/json";
  return fetch(path, {
    method: send ? "POST" : "GET",
    headers,
    body: send ? JSON.stringify(send) : undefined,
    cache: "no-store",
  });
}

// A token check and a graph lookup share one slot each, so only their newest reply is used.
// A question lands in its own turn of the conversation, so every current reply is used — but
// none asked with a token that is no longer current: a slow answer for the previous client
// can never land under the new banner.
const newest = {};
async function get(kind, path, token = state.token, send = null) {
  const turn = (newest[kind] = (newest[kind] || 0) + 1);
  let status = 0; // stays 0 when the server cannot be reached
  let body = null;
  try {
    const response = await request(path, token, send);
    status = response.status;
    if (response.ok) body = await response.json();
  } catch (error) {
    status = 0;
  }
  const current = (kind === "ask" || turn === newest[kind]) && (kind === "me" || token === state.token);
  return current ? { status, body } : null;
}

// ---- Whose knowledge

function showScope(kind, client) {
  $("scope").className = "scope " + kind;
  if (kind === "ok") {
    $("scope-title").replaceChildren("🔒 読み込み済みナレッジ: ", el("b", "", client), " のみ");
    $("scope-note").textContent = "他のクライアントの資料は、検索にもグラフにも含まれません。";
  } else {
    $("scope-title").textContent = SCOPE_TEXT[kind][0];
    $("scope-note").textContent = SCOPE_TEXT[kind][1];
  }
}

async function checkToken() {
  const candidate = $("token").value.trim();
  if (candidate && candidate === state.token) return;
  const reply = candidate ? await get("me", "/me", candidate) : { status: null };
  if (!reply || candidate !== $("token").value.trim()) return; // the field changed while waiting
  if (reply.status !== 200) {
    state.token = "";
    state.synthesis = false;
    showScope(!candidate ? "idle" : reply.status === 401 ? "wrong" : "offline");
    startConversation(); // nothing of the previous client stays on the page
    showGraph("");
    return;
  }
  state.token = candidate;
  state.synthesis = reply.body.answer === true;
  showScope("ok", reply.body.client);
  startConversation(); // a new token is a new conversation: only this client's, from scratch
  // The demo's key moment: the same question and the same lookup, now for this client.
  if (state.question) ask(state.question);
  if (state.lookup) lookup(state.lookup, state.nodeId);
}

function startConversation() {
  state.awaiting = null;
  $("conversation").replaceChildren();
}

// ---- Ask

// Display only: passages are raw Markdown, so drop heading marks, list dashes, table rules
// and pipes, and a first line that only repeats the title shown above it.
function tidy(text, title) {
  const lines = text
    .split("\n")
    .filter((line) => !/^\s*\|?\s*:?-{3,}[\s|:-]*$/.test(line))
    .map((line) => line.replace(/^#+\s*/, "").replace(/^(\s*)[-*]\s+/, "$1・").replace(/^\|\s*|\s*\|$/g, "").replace(/\s*\|\s*/g, "　"));
  if (lines[0] === title) lines.shift();
  return lines.join("\n").trim() || text.trim();
}

function passage(hit) {
  const source = el("p", "source");
  source.append(el("span", "kind", SOURCE_NAMES[hit.source] || hit.source), el("b", "", hit.title), el("time", "", hit.date));
  const item = el("li", "passage");
  item.append(source, el("p", "text", tidy(hit.text, hit.title)));
  return item;
}

// ---- Ask: the conversation piles up, one turn per question and its answer

function addTurn(question) {
  const turn = $("turn").content.firstElementChild.cloneNode(true);
  turn.dataset.question = question;
  turn.querySelector(".bubble").textContent = question;
  $("conversation").append(turn);
  turn.scrollIntoView({ block: "end" }); // the new question comes into view
  return turn;
}

// Each reply lands in its own turn, so none replaces an earlier one any more;
// only the view follows: it scrolls to the newest exchange while the reader is at the bottom.
function followReply() {
  const thread = $("thread");
  if (thread.clientHeight === 0) {
    window.scrollTo({ top: document.documentElement.scrollHeight }); // the page itself scrolls
    return;
  }
  if (thread.scrollHeight - thread.scrollTop - thread.clientHeight < 120) thread.scrollTop = thread.scrollHeight;
}

function setStatus(turn, text, isProblem = false) {
  const status = turn.querySelector(".status");
  status.textContent = text;
  status.classList.toggle("problem", isProblem);
}

// The finished answer: its text, its 注意点, and the passages it rests on.
function finishAnswer(turn, body, started) {
  turn.querySelector(".synth-text").textContent = body.answer;
  turn.querySelector(".synthesis").hidden = !body.answer;
  turn.querySelector(".cautions").replaceChildren(...body.cautions.map((text) => el("li", "", text)));
  turn.querySelector(".cautions-block").hidden = body.cautions.length === 0;
  turn.querySelector(".hint").textContent = CITED_HINT;
  turn.querySelector(".passages").replaceChildren(...body.citations.map(passage));
  followReply();
  if (!body.answer && body.citations.length === 0) return setStatus(turn, NOTHING_FOUND, true);
  setStatus(turn, body.citations.length + "件 · " + Math.round(performance.now() - started) + " ms");
}

// The passages alone, as the page shows them when the answer feature is off — and as it falls
// back to them when the model cannot answer.
async function showPassages(turn, question, started, note = "") {
  const reply = await get("ask", "/knowledge/search?" + new URLSearchParams({ q: question, k: 5 }));
  if (!reply) return;
  if (reply.status !== 200) return setStatus(turn, problem(reply.status, NO_DOCUMENTS), true);
  const hits = reply.body.results.slice(0, 5);
  if (hits.length === 0) return setStatus(turn, NOTHING_FOUND, true);
  turn.querySelector(".hint").textContent = RAW_HINT;
  turn.querySelector(".passages").replaceChildren(...hits.map(passage));
  followReply();
  setStatus(turn, note + hits.length + "件 · " + Math.round(performance.now() - started) + " ms", !!note);
}

// The answer, written as it happens: the card's text grows with every event, and the sources
// arrive at the end. False only when the server should fall back to the passages.
async function streamAnswer(turn, question, started) {
  const token = state.token;
  let response = null;
  let status = 0;
  try {
    response = await request("/knowledge/answer/stream", token, { question });
    status = response.status;
  } catch (error) {
    status = 0;
  }
  if (token !== state.token) return true; // the token changed: this turn left with the conversation
  if (status === 503) return false; // not configured any more, or no knowledge base: as before
  if (status !== 200) {
    setStatus(turn, problem(status, NO_DOCUMENTS), true);
    return true;
  }
  turn.querySelector(".synthesis").hidden = false; // the card appears, its text grows below
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    let step;
    try {
      step = await reader.read();
    } catch (error) {
      step = { done: true };
    }
    if (step.done) break;
    buffer += decoder.decode(step.value, { stream: true });
    const blocks = buffer.split("\n\n");
    buffer = blocks.pop(); // the last piece may be an incomplete event
    for (const block of blocks) {
      const line = block.split("\n").find((piece) => piece.startsWith("data: "));
      if (!line) continue;
      if (token !== state.token) {
        reader.cancel();
        return true;
      }
      const event = JSON.parse(line.slice(6));
      if (event.type === "text") {
        turn.querySelector(".synth-text").textContent = event.text;
        followReply();
      } else if (event.type === "result") {
        finishAnswer(turn, event, started);
        return true;
      } else {
        // The model broke after the stream had opened: keep what it wrote, show the passages.
        setStatus(turn, "回答は生成できませんでした。", true);
        await showPassages(turn, question, started, "回答は生成できませんでした。 ");
        return true;
      }
    }
  }
  setStatus(turn, "回答は生成できませんでした。", true); // the stream ended without an answer
  return true;
}

async function ask(question) {
  state.question = question;
  const awaiting = state.awaiting; // a question asked before any token was accepted
  state.awaiting = null;
  let turn;
  if (awaiting && awaiting.dataset.question === question) turn = awaiting; // its token has arrived
  else {
    if (awaiting) awaiting.remove(); // never answered without a token: replaced by this question
    turn = addTurn(question);
  }
  if (!state.token) {
    state.awaiting = turn;
    return $("token").focus(); // asked again as soon as a token is accepted
  }
  turn.querySelector(".answer").hidden = false;
  const started = performance.now();
  if (state.synthesis) {
    setStatus(turn, "回答を生成中…");
    if (await streamAnswer(turn, question, started)) return;
    // Not configured any more, or no knowledge base: fall back to the passages.
  }
  setStatus(turn, "検索中…");
  await showPassages(turn, question, started);
}

// ---- Graph

function showGraph(status, items = [], node = null, isProblem = false) {
  say("graph-status", status, isProblem);
  $("back").hidden = $("node").hidden = !node;
  $("node").replaceChildren(...(node ? [el("b", "", node.name), el("span", "", node.type)] : []));
  $("graph-list").replaceChildren(...items);
}

function nodeButton(node) {
  const button = el("button", "pick");
  button.type = "button";
  button.append(el("b", "", node.name), el("span", "", node.type));
  button.addEventListener("click", () => openNode(node.id));
  const item = el("li");
  item.append(button);
  return item;
}

function relation(neighbor) {
  const arrow = neighbor.direction === "outgoing" ? "—" + neighbor.relationship + "→" : "←" + neighbor.relationship + "—";
  const name = el("button", "link", neighbor.node.name);
  name.type = "button";
  name.addEventListener("click", () => openNode(neighbor.node.id));
  const line = el("p");
  line.append(el("span", "arrow", arrow), name);
  const item = el("li", "relation");
  item.append(line, el("p", "from", neighbor.node.type + "・出典: " + neighbor.sources.join("、")));
  return item;
}

function showNodes() {
  state.nodeId = "";
  if (nodes.length) showGraph("ノードを選ぶと、関係と根拠のファイルを表示します。", nodes.map(nodeButton));
  else showGraph("「" + state.lookup + "」に一致するノードはありません。別の言葉で検索してください。", [], null, true);
}

async function lookup(query, reopenId = "") {
  state.lookup = query;
  state.nodeId = reopenId;
  if (!state.token) return $("token").focus(); // looked up again as soon as a token is accepted
  showGraph("検索中…");
  const reply = await get("graph", "/search?" + new URLSearchParams({ q: query }));
  if (!reply) return;
  if (reply.status !== 200) return showGraph(problem(reply.status, NO_GRAPH), [], null, true);
  nodes = reply.body.results;
  if (nodes.some((node) => node.id === reopenId)) return openNode(reopenId);
  showNodes();
}

async function openNode(id) {
  state.nodeId = id;
  const reply = await get("graph", "/nodes/" + encodeURIComponent(id) + "/neighbors");
  if (!reply) return;
  if (reply.status !== 200) {
    const message = reply.status === 404 ? "このノードは、このクライアントのグラフにはありません。" : problem(reply.status, NO_GRAPH);
    return showGraph(message, nodes.map(nodeButton), null, true);
  }
  const { node, neighbors } = reply.body;
  showGraph(neighbors.length ? neighbors.length + "件の関係" : "このノードには関係がありません。", neighbors.map(relation), node);
}

// ---- Wiring

let pause; // wait for typing to stop before asking the server about a token
$("token").addEventListener("input", () => {
  clearTimeout(pause);
  pause = setTimeout(checkToken, 250);
});

$("ask").addEventListener("submit", (event) => {
  event.preventDefault();
  const question = $("q").value.trim();
  if (!question) return $("q").focus();
  $("q").value = "";
  ask(question);
});

for (const chip of document.querySelectorAll(".chip")) {
  chip.addEventListener("click", () => ask(chip.textContent));
}

$("lookup").addEventListener("submit", (event) => {
  event.preventDefault();
  const query = $("node-q").value.trim();
  if (!query) return $("node-q").focus();
  lookup(query);
});

$("back").addEventListener("click", showNodes);
