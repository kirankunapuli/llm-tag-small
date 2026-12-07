import { AutoTokenizer, AutoModel, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";
import { parseTuple, teacherReadout, PAYCHECK_RULES, RENT_RULES, PAYROLL_TOKENS, RENT_TOKENS, MGMT_TOKENS } from "./rules.js";

const MODEL_LABELS = ["other", "paycheck", "rent"];
const DISPLAY_LABELS = ["paycheck", "rent", "other"];
const labelName = (label) => label[0].toUpperCase() + label.slice(1);
const MODEL_DIR = "model";
const $ = (id) => document.getElementById(id);

env.allowLocalModels = true;
env.allowRemoteModels = false;
env.localModelPath = "./";

const pct = (x) => (100 * x).toFixed(1) + "%";

/* ---------- static facts from results/eval.json ---------- */

fetch("data.json").then((r) => r.json()).then(fill).catch((e) => console.warn("data.json", e));

function fill(d) {
  window.DATA = d;
  const rules = [];
  PAYCHECK_RULES.forEach(([f, w]) => rules.push(["paycheck", f, w]));
  rules.push(["paycheck", "bias", -2.2]);
  RENT_RULES.forEach(([f, w]) => rules.push(["rent", f, w]));
  rules.push(["rent", "bias", -2.4]);
  $("rules-body").innerHTML = rules.map(([t, f, w]) =>
    `<tr><td>${t}</td><td>${f}</td><td><code>${w > 0 ? "+" : ""}${w.toFixed(1)}</code></td></tr>`).join("");
  $("kw-pay").textContent = PAYROLL_TOKENS.join(", ");
  $("kw-rent").textContent = [...RENT_TOKENS, ...MGMT_TOKENS].join(", ");

  if (d.families) {
    $("family-body").innerHTML = d.families.map((f) => `<tr><td><code>${f.family}</code></td>
      <td>${f.label}</td><td>${f.n.toLocaleString()}</td>
      <td><code>${f.teacher.toFixed(3)}</code></td><td><code>${f.student.toFixed(3)}</code></td>
      <td>${f.why}</td></tr>`).join("");
  }

  const st = d.student_silver;
  if (st?.confusion) {
    const c = st.confusion;
    $("conf-note").textContent = `${st.n.toLocaleString()} gold rows, accuracy ${st.accuracy.toFixed(3)}.`;
    $("confusion-body").innerHTML = DISPLAY_LABELS.map((g) => {
      const row = c[g] || {};
      const cells = DISPLAY_LABELS.map((p) => {
        const v = row[p] || 0;
        const cls = g === p ? "diag" : v ? "off" : "";
        return `<td class="${cls}">${v.toLocaleString()}</td>`;
      }).join("");
      return `<tr><th scope="row">${labelName(g)}</th>${cells}</tr>`;
    }).join("");
  }

  if (d.archetypes) {
    $("arch-body").innerHTML = d.archetypes.map((a) => `<tr><td>${a.archetype}</td>
      <td>${a.n.toLocaleString()}</td><td><code>${a.teacher.toFixed(3)}</code></td>
      <td><code>${a.student.toFixed(3)}</code></td>
      <td><code>${(a.student - a.teacher) >= 0 ? "+" : ""}${(a.student - a.teacher).toFixed(3)}</code></td></tr>`).join("");
  }

  if (d.audit) {
    $("audit-body").innerHTML = d.audit.rows.map((r, i) => `<tr${i ? "" : ' class="base"'}>
      <td>${r.name}</td>
      <td>${r.human ? r.human.toLocaleString() : "0"}</td>
      <td><code>${r.agree.toFixed(3)}</code></td>
      <td><code>${r.gold.toFixed(3)}</code></td>
      <td><code>${r.hard.toFixed(3)}</code></td></tr>`).join("");
    const [baseline, , targeted] = d.audit.rows;
    $("audit-note").textContent = `Targeting low-confidence labels raised reference accuracy by ${((targeted.gold - baseline.gold) * 100).toFixed(1)} points over the rule-label baseline.`;
  }
}

/* ---------- model ---------- */

let tok, model;

async function boot() {
  try {
    tok = await AutoTokenizer.from_pretrained(MODEL_DIR);
    model = await AutoModel.from_pretrained(MODEL_DIR, { dtype: "q8" });
    schedulePrediction();
  } catch (err) {
    $("verdict").textContent = "model failed to load: " + err.message;
    console.error(err);
  }
}

async function probs(text) {
  const enc = await tok([text], { padding: true, truncation: true, max_length: 64 });
  const out = await model(enc);
  const logits = Array.from(out.logits.data);
  const max = Math.max(...logits);
  const exps = logits.map((z) => Math.exp(z - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

function renderScores(element, scores, winner) {
  element.innerHTML = DISPLAY_LABELS.map((label) => {
    const value = scores[label];
    const winnerClass = label === winner ? " win" : "";
    return `<div class="bar${winnerClass}"><span>${labelName(label)}</span>
      <i style="--v:${pct(value)}"></i><b>${pct(value)}</b></div>`;
  }).join("");
}

const inputs = ["direction", "payment-code", "description", "amount-range", "payment-history"].map($);
let request = 0;
let debounce;

async function run(current) {
  if (!model) return;
  const text = inputs.map((input) => input.value.trim().replaceAll("|", " ")).join(" | ");
  const transaction = parseTuple(text);
  if (!transaction.descriptor) {
    $("verdict").textContent = "Enter the statement description to see a prediction.";
    delete $("verdict").dataset.state;
    for (const id of ["student-bars", "teacher-bars", "teacher-trace", "attribution", "attribution-note"]) {
      $(id).textContent = "";
    }
    return;
  }
  try {
    const probabilities = await probs(text);
    if (current !== request) return;
    const best = probabilities.indexOf(Math.max(...probabilities));
    const studentLabel = MODEL_LABELS[best];
    const rules = teacherReadout(transaction);
    const modelScores = Object.fromEntries(MODEL_LABELS.map((label, index) => [label, probabilities[index]]));
    renderScores($("student-bars"), modelScores, studentLabel);
    renderScores($("teacher-bars"), {
      paycheck: rules.pPay, rent: rules.pRent, other: 1 - Math.max(rules.pPay, rules.pRent),
    }, rules.label);
    const fired = [
      ...PAYCHECK_RULES.filter((_, i) => rules.payFired[i]).map(([rule]) => `Paycheck: ${rule}`),
      ...RENT_RULES.filter((_, i) => rules.rentFired[i]).map(([rule]) => `Rent: ${rule}`),
    ];
    $("teacher-trace").textContent = fired.length ? fired.join(" · ") : "No rules fired.";
    $("verdict").dataset.state = studentLabel === rules.label ? "commit" : "reject";
    $("verdict").textContent = `MiniLM predicts ${labelName(studentLabel)}. Rules predict ${labelName(rules.label)}.`;
    if ($("why").open) await attribute(text, transaction.descriptor, best, probabilities[best], current);
  } catch (error) {
    if (current === request) $("verdict").textContent = `Prediction failed: ${error.message}`;
  }
}

async function attribute(text, description, best, base, current) {
  const words = [...new Set(description.split(/\s+/))];
  const rows = [];
  for (const word of words) {
    const shortened = description.split(/\s+/).filter((part) => part !== word).join(" ");
    if (!shortened) continue;
    const scores = await probs(text.replace(description, () => shortened));
    if (current !== request || !$("why").open) return;
    rows.push([word, base - scores[best]]);
  }
  rows.sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
  const top = rows.filter(([, change]) => Math.abs(change) > .002).slice(0, 8);
  $("attribution").replaceChildren(...top.map(([word, change]) => {
    const chip = document.createElement("span");
    chip.className = `chip ${change >= 0 ? "pos" : "neg"}`;
    chip.textContent = `${word} ${change >= 0 ? "+" : ""}${(100 * change).toFixed(1)} pp`;
    return chip;
  }));
  $("attribution-note").textContent = top.length
    ? `Changes in percentage points for ${labelName(MODEL_LABELS[best])}. Positive means removing the word lowered the score.`
    : "No single word changed the selected score by more than 0.2 percentage points.";
}

function schedulePrediction(delay = 0) {
  const current = ++request;
  clearTimeout(debounce);
  debounce = setTimeout(() => run(current), delay);
}

$("transaction-fields").addEventListener("input", () => schedulePrediction(220));
$("presets").addEventListener("click", (event) => {
  const example = event.target.closest("[data-transaction]");
  if (!example) return;
  const values = example.dataset.transaction.split("|").map((field) => field.trim());
  inputs.forEach((input, i) => { input.value = values[i]; });
  schedulePrediction();
});
$("why").addEventListener("toggle", () => {
  if ($("why").open) schedulePrediction();
});

boot();
