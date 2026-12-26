const EXAMPLES = [
  "Ile godzin może zająć robot do księgowania faktur w SAP?",
  "Jakie projekty robiliśmy dla ubezpieczycieli?",
  "Które wyceny dotyczą skanowania cen konkurencji?",
];

const form = document.getElementById("ask-form");
const questionInput = document.getElementById("question");
const submitButton = document.getElementById("submit");
const resultBox = document.getElementById("result");
const statusBox = document.getElementById("status");
const rangeBox = document.getElementById("range");
const answerBox = document.getElementById("answer");
const relatedSection = document.getElementById("related-section");
const relatedList = document.getElementById("related");
const sourcesSection = document.getElementById("sources-section");
const sourcesList = document.getElementById("sources");
const understoodBox = document.getElementById("understood");
const conversationBar = document.getElementById("conversation");
const conversationInfo = document.getElementById("conversation-info");
const newChatButton = document.getElementById("new-chat");
const threadSection = document.getElementById("thread");
const askedBox = document.getElementById("asked");

const MAX_HISTORY = 6; // latest messages sent to the server for follow-up questions
let history = [];
let thread = [];
let current = null;

function formatHours(value) {
  return value === null || value === undefined ? "brak danych" : `${value} h`;
}

function showStatus(message, isError) {
  statusBox.textContent = message;
  statusBox.className = isError ? "status error" : "status";
  statusBox.hidden = !message;
}

function renderRange(cited) {
  const range = hoursRange(cited);
  if (!range) {
    rangeBox.hidden = true;
    return;
  }
  const value =
    range.min === range.max
      ? `${range.min} h`
      : `${range.min}-${range.max} h`;
    const plural =
    range.count === 1 ? "wyceny wskazanej" : "wycen wskazanych";
  rangeBox.innerHTML =
    `<span class="range-label">Orientacyjny przedział godzin</span>` +
    `<span class="range-value">${escapeHtml(value)}</span>` +
    `<span class="range-note">na podstawie ${range.count} ${plural} w odpowiedzi, ` +
    `to porównanie, a nie nowa wycena</span>`;
  rangeBox.hidden = false;
}

function renderRelated(related, sources) {
  relatedList.replaceChildren();
  const cited = new Set(sources.map((source) => source.source_file));
  for (const item of related) {
    const li = document.createElement("li");
    li.className = cited.has(item.source_file) ? "cited" : "dim";
    li.innerHTML =
      `<div class="related-main"><strong>${escapeHtml(item.client)}</strong>` +
      ` - ${escapeHtml(item.process_name)}</div>` +
      `<div class="related-meta"><span>${escapeHtml(formatHours(item.total_hours))}</span>` +
      `<span>podobieństwo ${item.score.toFixed(2)}</span></div>`;
    relatedList.appendChild(li);
  }
  relatedSection.hidden = related.length === 0;
}

function renderSources(sources) {
  sourcesList.replaceChildren();
  for (const source of sources) {
    const li = document.createElement("li");
    li.innerHTML =
      `<div><strong>[${source.index}] ${escapeHtml(source.client)}</strong>` +
      ` - ${escapeHtml(source.process_name)}</div>` +
      `<div class="related-meta"><span>${escapeHtml(source.source_file)}</span>` +
      `<span>${escapeHtml(formatHours(source.total_hours))}</span></div>` +
      `<div class="locations">${source.locations.map(escapeHtml).join(" · ")}</div>`;
    sourcesList.appendChild(li);
  }
  sourcesSection.hidden = sources.length === 0;
}

function questionWord(count) {
  if (count === 1) return "pytanie";
  const last = count % 10;
  const tens = count % 100;
  return last >= 2 && last <= 4 && (tens < 12 || tens > 14) ? "pytania" : "pytań";
}

function updateConversationBar() {
  const count = history.filter((turn) => turn.role === "user").length;
  conversationBar.hidden = count === 0;
  conversationInfo.textContent = `Rozmowa trwa: ${count} ${questionWord(count)}`;
}

function showUnderstood(question, standalone) {
  const changed = Boolean(standalone) && standalone.trim() !== question.trim();
  understoodBox.textContent = changed ? `Rozumiem pytanie jako: ${standalone}` : "";
  understoodBox.hidden = !changed;
}

function renderThread() {
  threadSection.replaceChildren();
  for (const turn of thread) {
    const item = document.createElement("article");
    item.className = "thread-turn";
        item.innerHTML =
      `<p class="thread-question">${escapeHtml(turn.question)}</p>` +
      (turn.understood
        ? `<p class="thread-understood">Rozumiem pytanie jako: ${escapeHtml(turn.understood)}</p>`
        : "") +
      `<div class="thread-answer">${turn.html}</div>`;
    threadSection.appendChild(item);
  }
  threadSection.hidden = thread.length === 0;
}

async function ask(question) {
  submitButton.disabled = true;
  newChatButton.disabled = true;
  resultBox.hidden = false;
    if (current) {
    thread.push(current);
    current = null;
    renderThread();
  }
  askedBox.textContent = question;
  askedBox.hidden = false;
  showStatus("Szukam podobnych wycen i przygotowuję odpowiedź…", false);
  understoodBox.hidden = true;
  rangeBox.hidden = true;
  answerBox.replaceChildren();
  relatedSection.hidden = true;
  sourcesSection.hidden = true;
  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, history: history.slice(-MAX_HISTORY) }),
    });
    if (!response.ok) {
      const body = await response.json().catch(() => ({}));
      const detail = typeof body.detail === "string" ? body.detail : "";
      throw new Error(detail || `Błąd serwera (${response.status}).`);
    }
    const data = await response.json();
    showStatus("", false);
    showUnderstood(question, data.standalone_question);
    if (data.show_hours) renderRange(data.sources);
    answerBox.innerHTML = renderMarkdown(data.text);
    const rewritten = (data.standalone_question || "").trim();
    current = {
      question,
      understood: rewritten !== question.trim() ? rewritten : "",
      html: answerBox.innerHTML,
    };
    renderRelated(data.related, data.sources);
    renderSources(data.sources);
    history.push(
      { role: "user", text: question },
      { role: "assistant", text: data.text.slice(0, 4000) },
    );
    updateConversationBar();
    questionInput.value = "";
    resultBox.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) {
    showStatus(error.message || "Nie udało się połączyć z serwerem.", true);
  } finally {
    submitButton.disabled = false;
    newChatButton.disabled = false;
  }
}

newChatButton.addEventListener("click", () => {
  history = [];
  thread = [];
  current = null;
  renderThread();
  askedBox.hidden = true;
  updateConversationBar();
  resultBox.hidden = true;
  questionInput.value = "";
  questionInput.focus();
});

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const question = questionInput.value.trim();
  if (question.length >= 3) ask(question);
});

questionInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
    form.requestSubmit();
  }
});

const examplesBox = document.getElementById("examples");
for (const example of EXAMPLES) {
  const chip = document.createElement("button");
  chip.type = "button";
  chip.className = "chip";
  chip.textContent = example;
  chip.addEventListener("click", () => {
    questionInput.value = example;
    form.requestSubmit();
  });
  examplesBox.appendChild(chip);
}