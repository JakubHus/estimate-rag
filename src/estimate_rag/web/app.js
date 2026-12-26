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
      : `${range.min}–${range.max} h`;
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
      ` — ${escapeHtml(item.process_name)}</div>` +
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
      ` — ${escapeHtml(source.process_name)}</div>` +
      `<div class="related-meta"><span>${escapeHtml(source.source_file)}</span>` +
      `<span>${escapeHtml(formatHours(source.total_hours))}</span></div>` +
      `<div class="locations">${source.locations.map(escapeHtml).join(" · ")}</div>`;
    sourcesList.appendChild(li);
  }
  sourcesSection.hidden = sources.length === 0;
}

async function ask(question) {
  submitButton.disabled = true;
  resultBox.hidden = false;
  showStatus("Szukam podobnych wycen i przygotowuję odpowiedź…", false);
  rangeBox.hidden = true;
  answerBox.replaceChildren();
  relatedSection.hidden = true;
  sourcesSection.hidden = true;
  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    if (!response.ok) {
      const body = await response.json().catch(() => ({}));
      const detail = typeof body.detail === "string" ? body.detail : "";
      throw new Error(detail || `Błąd serwera (${response.status}).`);
    }
    const data = await response.json();
    showStatus("", false);
        renderRange(data.sources);
    answerBox.innerHTML = renderMarkdown(data.text);
    renderRelated(data.related, data.sources);
    renderSources(data.sources);
  } catch (error) {
    showStatus(error.message || "Nie udało się połączyć z serwerem.", true);
  } finally {
    submitButton.disabled = false;
  }
}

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