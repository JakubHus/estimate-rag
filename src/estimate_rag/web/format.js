// Pure helpers (no DOM access), so they can also be tested in Node.

/** Escapes HTML so text from the model or files can never inject markup. */
function escapeHtml(text) {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

/** Converts the small subset of Markdown the model uses (bold, lists) to HTML. */
function renderMarkdown(text) {
  const lines = escapeHtml(text).split("\n");
  const html = [];
  let inList = false;
  for (const line of lines) {
    const bold = line.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    const item = bold.match(/^\s*[-*]\s+(.*)$/);
    if (item) {
      if (!inList) html.push("<ul>");
      inList = true;
      html.push(`<li>${item[1]}</li>`);
      continue;
    }
    if (inList) html.push("</ul>");
    inList = false;
    if (bold.trim()) html.push(`<p>${bold}</p>`);
  }
  if (inList) html.push("</ul>");
  return html.join("");
}

/** Marks estimates close to the best match; only those feed the hours range. */
const SIMILARITY_WINDOW = 0.08;

function similarEstimates(related) {
  if (related.length === 0) return [];
  const best = Math.max(...related.map((item) => item.score));
  return related.filter((item) => best - item.score <= SIMILARITY_WINDOW);
}

/** Returns {min, max, count} for the hours of similar estimates, or null. */
function hoursRange(related) {
  const hours = similarEstimates(related)
    .map((item) => item.total_hours)
    .filter((value) => value !== null && value !== undefined);
  if (hours.length === 0) return null;
  return { min: Math.min(...hours), max: Math.max(...hours), count: hours.length };
}

if (typeof module !== "undefined") {
  module.exports = { escapeHtml, renderMarkdown, similarEstimates, hoursRange };
}