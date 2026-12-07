/* Front end for the context-aware spell checker.
 * State: the last API result plus, for every issue, the user's choice:
 *   chosen = a replacement string  -> correction applied
 *   chosen = null                  -> original word kept (rejected / retained)
 */
"use strict";

const $ = (id) => document.getElementById(id);
const EXAMPLE = "I beleive there going to recieve the pakage tomorow. " +
  "Dr. Venkataraman deployed the microservice on Kubernetes. " +
  "The whether was fine, so we walked too the station.";

let result = null;      // response of /api/check
let choices = [];       // per issue: {chosen, action}
let selected = null;    // index of the issue shown in the detail panel

function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

async function check() {
  const text = $("input").value;
  const msg = $("message");
  msg.className = "message";
  if (!text.trim()) { msg.textContent = "Please enter some text."; msg.classList.add("error"); return; }
  msg.textContent = "Checking…";
  $("check").disabled = true;
  try {
    const resp = await fetch("/api/check", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, multilingual: $("multilingual").checked }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "Request failed");
    result = data;
    // Recommended corrections (decision "auto") start applied; the rest keep the original word.
    choices = data.issues.map((i) => i.decision === "auto"
      ? { chosen: i.suggestion, action: "recommended (auto-applied)" }
      : { chosen: null, action: i.decision === "suggest" ? "pending suggestion" : "retained (weak evidence)" });
    selected = data.issues.length ? 0 : null;
    msg.textContent = `Checked with the n-gram context model${data.multilingual ? " · Hindi support on" : ""}`;
    $("results").hidden = false;
    render();
  } catch (err) {
    msg.textContent = err.message; msg.classList.add("error");
  } finally {
    $("check").disabled = false;
  }
}

function correctedText() {
  let out = "", pos = 0;
  result.issues.forEach((issue, k) => {
    if (choices[k].chosen === null) return;
    out += result.original.slice(pos, issue.start) + choices[k].chosen;
    pos = issue.end;
  });
  return out + result.original.slice(pos);
}

function issueClass(issue, k) {
  if (choices[k].chosen !== null) return "fixed";
  if (issue.decision === "keep" || choices[k].action.startsWith("rejected")) return "retained";
  return issue.type === "real-word" ? "realword" : "nonword";
}

function render() {
  const text = result.original;
  // ---- review box: original text with highlights -------------------------
  const spans = [
    ...result.issues.map((i, k) => ({ start: i.start, end: i.end, kind: "issue", k })),
    ...result.protected.map((p) => ({ start: p.start, end: p.end, kind: "prot", reason: p.reason })),
  ].sort((a, b) => a.start - b.start);
  let html = "", corrected = "", pos = 0;
  for (const s of spans) {
    if (s.start < pos) continue;
    const plain = esc(text.slice(pos, s.start));
    html += plain; corrected += plain;
    const word = text.slice(s.start, s.end);
    if (s.kind === "prot") {
      html += `<span class="prot" title="Left unchanged: ${esc(s.reason)}">${esc(word)}</span>`;
      corrected += esc(word);
    } else {
      const issue = result.issues[s.k], c = choices[s.k];
      const cls = issueClass(issue, s.k) + (s.k === selected ? " selected" : "");
      const inner = c.chosen !== null ? `<del>${esc(word)}</del>${esc(c.chosen)}` : esc(word);
      html += `<span class="issue ${cls}" data-k="${s.k}" tabindex="0" role="button" ` +
              `aria-label="${esc(word)}: ${esc(issue.type)} issue">${inner}</span>`;
      corrected += c.chosen !== null ? `<span class="changed">${esc(c.chosen)}</span>` : esc(word);
    }
    pos = s.end;
  }
  const tail = esc(text.slice(pos));
  $("review").innerHTML = html + tail;
  $("corrected").innerHTML = corrected + tail;
  $("original").textContent = text;
  $("baseline").textContent = result.baseline_corrected;

  const applied = choices.filter((c) => c.chosen !== null).length;
  $("summary").textContent = result.issues.length
    ? `${result.issues.length} word(s) flagged · ${applied} correction(s) applied · ${result.protected.length} protected`
    : `No spelling problems found · ${result.protected.length} protected word(s)`;
  renderDetail();
}

function renderDetail() {
  const box = $("detail-body");
  if (selected === null) { box.innerHTML = '<p class="hint">No flagged words. The text is returned unchanged.</p>'; return; }
  const issue = result.issues[selected], c = choices[selected];
  const rows = issue.candidates.map((cand, n) => {
    const ev = cand.evidence || {};
    const ctx = `“${esc(ev.left_text)}” ${ev.left}× · “${esc(ev.right_text)}” ${ev.right}×`;
    const edits = cand.edits.length ? esc(cand.edits.join("; ")) : "—";
    return `<tr class="${c.chosen === cand.word ? "chosen" : ""}">
      <td><strong>${esc(cand.word)}</strong>${n === 0 ? '<span class="badge">top</span>' : ""}</td>
      <td class="num">${(cand.confidence * 100).toFixed(0)}%<div class="bar"><i style="width:${Math.round(cand.confidence * 100)}%"></i></div></td>
      <td>${edits}${cand.sounds_alike ? " · sounds alike" : ""}</td>
      <td>${ctx}</td>
      <td><button class="small ghost" data-use="${n}" type="button">Use</button></td></tr>`;
  }).join("");
  const table = issue.candidates.length
    ? `<table><thead><tr><th>Candidate</th><th>Confidence</th><th>Spelling change</th><th>Context evidence</th><th></th></tr></thead><tbody>${rows}</tbody></table>`
    : '<p class="hint">No correction candidates were found.</p>';
  const state = c.chosen !== null ? `Currently: replaced with “${esc(c.chosen)}” (${esc(c.action)})`
                                  : `Currently: original word kept (${esc(c.action)})`;
  box.innerHTML = `
    <h3>${esc(issue.word)}<span class="badge">${esc(issue.type)}</span><span class="badge">system decision: ${esc(issue.decision)}</span></h3>
    <div class="explain">${esc(issue.explanation)}</div>
    ${table}
    <div class="actions">
      ${issue.suggestion ? `<button data-act="accept" type="button">Accept “${esc(issue.suggestion)}”</button>` : ""}
      <button class="danger" data-act="reject" type="button">Reject – keep “${esc(issue.word)}”</button>
      <button class="ghost" data-act="add" type="button">Add “${esc(issue.word.toLowerCase())}” to dictionary</button>
    </div>
    <p class="state">${state}</p>`;
}

function accept(k, word, how) { choices[k] = { chosen: word, action: how }; }
function reject(k) { choices[k] = { chosen: null, action: "rejected by user" }; }

// ---- personal dictionary ---------------------------------------------------
function renderDictionary(words) {
  $("dict-list").innerHTML = words.length
    ? words.map((w) => `<span class="chip word">${esc(w)}<button type="button" data-remove="${esc(w)}" aria-label="Remove ${esc(w)}">×</button></span>`).join("")
    : '<span class="hint">No words added yet.</span>';
}
async function dictionaryRequest(method, word) {
  const resp = await fetch("/api/dictionary", method === "GET" ? {} : {
    method, headers: { "Content-Type": "application/json" }, body: JSON.stringify({ word }) });
  const data = await resp.json();
  if (!resp.ok) throw new Error(data.error || "Request failed");
  renderDictionary(data.words);
  return data;
}
async function addWord(word) {
  const msg = $("dict-message");
  msg.className = "message";
  try {
    const data = await dictionaryRequest("POST", word);
    msg.textContent = `“${data.added}” added. It will no longer be flagged.`;
    $("dict-word").value = "";
    if (result) check();          // re-check the current text with the new word
  } catch (err) { msg.textContent = err.message; msg.classList.add("error"); }
}
$("dict-form").addEventListener("submit", (e) => { e.preventDefault(); addWord($("dict-word").value); });
$("dict-list").addEventListener("click", async (e) => {
  const btn = e.target.closest("button[data-remove]");
  if (!btn) return;
  await dictionaryRequest("DELETE", btn.dataset.remove);
  $("dict-message").className = "message";
  $("dict-message").textContent = `“${btn.dataset.remove}” removed.`;
  if (result) check();
});
dictionaryRequest("GET").catch(() => {});

$("check").addEventListener("click", check);
$("sample").addEventListener("click", () => { $("input").value = EXAMPLE; });
$("input").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) check(); });

$("review").addEventListener("click", (e) => {
  const el = e.target.closest(".issue");
  if (el) { selected = Number(el.dataset.k); render(); }
});
$("review").addEventListener("keydown", (e) => {
  const el = e.target.closest(".issue");
  if (el && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); selected = Number(el.dataset.k); render(); }
});
$("detail-body").addEventListener("click", (e) => {
  const btn = e.target.closest("button");
  if (!btn || selected === null) return;
  const issue = result.issues[selected];
  if (btn.dataset.use !== undefined) accept(selected, issue.candidates[Number(btn.dataset.use)].word, "alternative chosen by user");
  else if (btn.dataset.act === "accept") accept(selected, issue.suggestion, "accepted by user");
  else if (btn.dataset.act === "reject") reject(selected);
  else if (btn.dataset.act === "add") { addWord(issue.word); return; }
  render();
});
$("accept-all").addEventListener("click", () => {
  result.issues.forEach((i, k) => { if (i.suggestion && i.decision !== "keep") accept(k, i.suggestion, "accepted by user"); });
  render();
});
$("reject-all").addEventListener("click", () => { result.issues.forEach((_, k) => reject(k)); render(); });
$("copy").addEventListener("click", async () => {
  try { await navigator.clipboard.writeText(correctedText()); $("message").textContent = "Corrected text copied."; }
  catch { $("message").textContent = "Copy is not available in this browser."; }
});
$("confirm").addEventListener("click", async () => {
  const decisions = result.issues.map((i, k) => ({ word: i.word, action: choices[k].action, chosen: choices[k].chosen }));
  await fetch("/api/final", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ original: result.original, final: correctedText(), decisions }) });
  $("message").className = "message";
  $("message").textContent = "Final text confirmed – original and corrected text were printed on the server terminal.";
});
