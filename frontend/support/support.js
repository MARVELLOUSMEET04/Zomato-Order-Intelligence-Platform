const byId = (id) => document.getElementById(id);
const form = byId("support-form");
const question = byId("question");
const counter = byId("question-count");
const send = form.querySelector('[type="submit"]');
const stop = byId("stop-answer");
const reset = byId("new-chat");
const transcript = byId("chat-log");
const scrollBox = byId("conversation-scroll");
const welcome = byId("welcome");
const sourceList = byId("evidence-sources");
const checkList = byId("evidence-checks");
const evidenceStatus = byId("evidence-status");
let pending = null;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function syncComposer() {
  counter.textContent = `${question.value.length} / ${question.maxLength}`;
  send.disabled = Boolean(pending) || !question.value.trim();
  stop.hidden = !pending;
  reset.disabled = !transcript.childElementCount;
}

function revealLatest() {
  scrollBox.scrollTop = scrollBox.scrollHeight;
}

function updateEvidence(result, note) {
  sourceList.replaceChildren();
  checkList.replaceChildren();
  const sources = result?.sources ?? [];
  for (const source of sources) sourceList.append(element("li", source));
  sourceList.hidden = sources.length === 0;
  evidenceStatus.textContent = note ?? (sources.length ? "Cited in the latest answer." : "No policy citation returned.");
  const checks = result?.guardrails;
  if (checks) {
    const rows = [
      ["Input check", checks.input ? (checks.input.blocked ? "Blocked" : "Passed") : null],
      ["Retrieval threshold", { pass: "Passed", refuse: "Below cutoff", not_run: "Not run" }[checks.threshold]],
      ["Similarity score", Number.isFinite(checks.dense_similarity) ? checks.dense_similarity.toFixed(3) : null],
      ["Grounding", checks.grounding === "exact_policy_quote" ? "Exact policy quote" : null],
    ];
    for (const [term, value] of rows) {
      if (value) checkList.append(element("dt", term), element("dd", value));
    }
  }
  checkList.hidden = checkList.childElementCount === 0;
}

function createMessage(who, body, className = "") {
  const article = element("article", "", `message ${className}`.trimEnd());
  const meta = element("div", "", "message-meta");
  meta.append(element("strong", who));
  article.append(meta, element("p", body));
  transcript.append(article);
  return article;
}

function showReply(reply, result) {
  const sources = result.sources ?? [];
  const unavailable = result.guardrails?.resource === "unavailable";
  const state = unavailable ? "Resources unavailable" : result.refused ? "Declined" : sources.length ? "Policy cited" : "Reply";
  const label = element("span", state, `data-tag${unavailable || result.refused ? " warning" : ""}`);
  reply.classList.remove("pending");
  reply.querySelector(".message-meta").append(label);
  reply.querySelector("p").textContent = result.answer;
  if (sources.length) {
    const list = element("ul", "", "source-list");
    list.setAttribute("aria-label", "Cited policies");
    for (const source of sources) list.append(element("li", source));
    reply.append(list);
  }
  updateEvidence(result, unavailable ? "The local support model or policy index is unavailable." : undefined);
}

async function ask(event) {
  event.preventDefault();
  const prompt = question.value.trim();
  if (!prompt || pending || !form.reportValidity()) return;
  welcome.hidden = true;
  transcript.hidden = false;
  createMessage("You", prompt, "user");
  const reply = createMessage("Support assistant", "Checking the policy library…", "pending");
  const controller = new AbortController();
  pending = controller;
  question.value = "";
  syncComposer();
  updateEvidence(null, "Checking for a matching policy…");
  revealLatest();
  try {
    const result = await request("/support/ask", { question: prompt }, 210000, controller.signal);
    if (pending === controller) showReply(reply, result);
  } catch (error) {
    if (pending === controller) {
      reply.classList.remove("pending");
      reply.querySelector("p").textContent = error.name === "AbortError" ? "Stopped waiting for the reply." : error.message;
      updateEvidence(null, "No answer was displayed.");
    }
  } finally {
    if (pending === controller) {
      pending = null;
      syncComposer();
      revealLatest();
    }
  }
}

form.addEventListener("submit", ask);
question.addEventListener("input", syncComposer);
question.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!send.disabled) form.requestSubmit();
  }
});
for (const button of document.querySelectorAll("[data-question]")) {
  button.addEventListener("click", () => {
    question.value = button.dataset.question;
    syncComposer();
    question.focus();
  });
}
stop.addEventListener("click", () => {
  pending?.abort();
  question.focus();
});
reset.addEventListener("click", () => {
  pending?.abort();
  pending = null;
  transcript.replaceChildren();
  transcript.hidden = true;
  welcome.hidden = false;
  question.value = "";
  updateEvidence(null, "Policy references will appear after a reply.");
  syncComposer();
  question.focus();
});

async function showConnection() {
  const status = byId("api-status");
  try {
    const health = await request("/health");
    if (health.status !== "ok") throw new Error("Service unavailable");
    status.textContent = "API connected";
    status.className = "status online";
  } catch {
    status.textContent = "API offline";
    status.className = "status offline";
  }
}

syncComposer();
showConnection();
