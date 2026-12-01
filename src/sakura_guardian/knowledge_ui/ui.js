"use strict";

// Test page for GET /knowledge/search. Everything the server returns is
// document text from a client: it is only ever set as textContent.

const SOURCE_NAMES = { email: "メール", minutes: "議事録", chat: "チャット", document: "文書" };

const PROBLEMS = {
  401: "The server did not accept this token. Paste the token for acme or harbor.",
  422: "The server rejected the question or the role. Keep the question under 200 characters.",
  503: "This client has no knowledge base the server can search. Build one with kb.ingest, using the same embedding model as the server, then search again.",
};

const form = document.getElementById("ask");
const tokenInput = document.getElementById("token");
const questionInput = document.getElementById("q");
const searchButton = document.getElementById("search");
const status = document.getElementById("status");
const results = document.getElementById("results");
let requestSequence = 0;
let activeController = null;

function invalidatePendingRequest() {
  requestSequence += 1;
  activeController?.abort();
  activeController = null;
  searchButton.disabled = false;
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function say(message, isProblem) {
  status.textContent = message;
  status.classList.toggle("problem", Boolean(isProblem));
}

function fact(label, value) {
  const pair = element("div");
  pair.append(element("dt", "", label), element("dd", "", value));
  return pair;
}

function passage(hit, position) {
  const item = element("li", "hit");
  item.dataset.source = hit.source;

  const where = element("p", "where");
  where.append(element("span", "source", SOURCE_NAMES[hit.source] || hit.source));
  const date = element("time", "", hit.date);
  date.dateTime = hit.date;
  where.append(date, element("span", "title", hit.title));
  if (hit.section) where.append(element("span", "section", hit.section));

  const facts = element("dl", "facts");
  facts.lang = "en";
  facts.append(
    fact("Vector rank", hit.vector_rank === null ? "not returned" : String(hit.vector_rank)),
    fact("Keyword rank", hit.keyword_rank === null ? "no match" : String(hit.keyword_rank)),
    fact("Fused score", hit.score.toFixed(4)),
    fact("Passage", hit.chunk_id),
    fact("Author", hit.author),
  );

  const body = element("div", "hit-body");
  body.append(where, element("p", "text", hit.text), facts);
  item.append(element("span", "rank", String(position)), body);
  return item;
}

async function search() {
  activeController?.abort();
  const controller = new AbortController();
  activeController = controller;
  const sequence = ++requestSequence;
  searchButton.disabled = false;

  const token = tokenInput.value.trim();
  const question = questionInput.value.trim();
  const role = form.elements.role.value;
  if (!token) {
    say("Paste a client token first.", true);
    tokenInput.focus();
    return;
  }
  if (!question) {
    say("Type a question first.", true);
    questionInput.focus();
    return;
  }

  const params = new URLSearchParams({ q: question, role: role });
  results.replaceChildren();
  say("Searching…");
  searchButton.disabled = true;
  const started = performance.now();
  let payload;
  try {
    const response = await fetch("/knowledge/search?" + params, {
      headers: { Authorization: "Bearer " + token },
      cache: "no-store",
      signal: controller.signal,
    });
    if (sequence !== requestSequence) return;
    if (!response.ok) {
      say(PROBLEMS[response.status] || "The server answered " + response.status + ".", true);
      return;
    }
    payload = await response.json();
    if (sequence !== requestSequence) return;
  } catch (error) {
    if (error.name === "AbortError" || sequence !== requestSequence) return;
    say("The request could not be sent. Check that the server is running and the token has no stray characters.", true);
    return;
  } finally {
    if (sequence === requestSequence) {
      searchButton.disabled = false;
      activeController = null;
    }
  }
  const elapsed = Math.round(performance.now() - started);
  if (!payload || !Array.isArray(payload.results)) {
    say("The server returned an unexpected response.", true);
    return;
  }
  const hits = payload.results;
  if (hits.length === 0) {
    say("No passage " + role + " can read matches this question. Try another role or another question.");
    return;
  }
  results.replaceChildren(...hits.map((hit, index) => passage(hit, index + 1)));
  say(hits.length + (hits.length === 1 ? " passage" : " passages") + " in " + elapsed + " ms, asked as " + role + ".");
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  search();
});

for (const button of document.querySelectorAll("[data-question]")) {
  button.addEventListener("click", () => {
    questionInput.value = button.dataset.question;
    search();
  });
}

// Changing the role re-asks the question, so the effect of the role is visible at once.
for (const radio of form.elements.role) {
  radio.addEventListener("change", () => {
    if (questionInput.value.trim() && tokenInput.value.trim()) search();
  });
}

// Editing either input invalidates in-flight work immediately. Token edits also
// remove old evidence so it cannot be mistaken for the new token's workspace.
tokenInput.addEventListener("input", () => {
  invalidatePendingRequest();
  results.replaceChildren();
  say("Search again with the updated token.");
});
questionInput.addEventListener("input", invalidatePendingRequest);
