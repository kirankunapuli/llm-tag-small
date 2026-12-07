import { AutoTokenizer, AutoModel, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";
import { parseTuple, teacherReadout, PAYCHECK_RULES, RENT_RULES, PAYROLL_TOKENS, RENT_TOKENS, MGMT_TOKENS } from "./rules.js";

const LABELS = ["other", "paycheck", "rent"];
const MODEL_DIR = "model";
const $ = (id) => document.getElementById(id);

env.allowLocalModels = true;
env.allowRemoteModels = false;
env.localModelPath = "./";

/* ---------- page furniture ---------- */

$("theme").addEventListener("click", () => {
  const root = document.documentElement;
  const now = root.dataset.theme === "dark" ? "light" : "dark";
  root.dataset.theme = now;
  try { localStorage.setItem("theme", now); } catch {}
});
try {
  const saved = localStorage.getItem("theme");
  if (saved) document.documentElement.dataset.theme = saved;
} catch {}

const totop = $("totop");
addEventListener("scroll", () => { totop.dataset.show = String(scrollY > 900); }, { passive: true });

const pct = (x) => (100 * x).toFixed(1) + "%";

/* ---------- static facts from results/eval.json ---------- */

fetch("data.json").then((r) => r.json()).then(fill).catch((e) => console.warn("data.json", e));

function fill(d) {
  window.DATA = d;
  $("s-teacher").textContent = d.teacher_vs_gold.accuracy.toFixed(3);
  $("s-silver").textContent = (d.student_silver?.silver_agreement ?? 0).toFixed(3);
  $("s-gold").textContent = (d.student_silver?.accuracy ?? 0).toFixed(3);
  $("s-size").textContent = d.size_mb ? d.size_mb.toFixed(0) + " MB" : "—";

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
    $("confusion-body").innerHTML = LABELS.map((g) => {
      const row = c[g] || {};
      const cells = LABELS.map((p) => {
        const v = row[p] || 0;
        const cls = g === p ? "diag" : v ? "off" : "";
        return `<td class="${cls}">${v.toLocaleString()}</td>`;
      }).join("");
      return `<tr><th scope="row">${g}</th>${cells}</tr>`;
    }).join("");
  }

  if (d.archetypes) {
    $("arch-body").innerHTML = d.archetypes.map((a) => `<tr><td>${a.archetype}</td>
      <td>${a.n.toLocaleString()}</td><td><code>${a.teacher.toFixed(3)}</code></td>
      <td><code>${a.student.toFixed(3)}</code></td>
      <td><code>${(a.student - a.teacher) >= 0 ? "+" : ""}${(a.student - a.teacher).toFixed(3)}</code></td></tr>`).join("");
  }

  if (d.audit) {
    const best = d.audit.rows[d.audit.rows.length - 1];
    const base = d.audit.rows[0];
    $("audit-body").innerHTML = d.audit.rows.map((r, i) => `<tr${i ? "" : ' class="base"'}>
      <td>${r.name}</td>
      <td>${r.human ? r.human.toLocaleString() : "0"}</td>
      <td><code>${r.agree.toFixed(3)}</code></td>
      <td><code>${r.gold.toFixed(3)}</code></td>
      <td><code>${r.hard.toFixed(3)}</code></td></tr>`).join("");
    $("audit-note").innerHTML =
      `The random slice and the targeted slice cost the same and read the same number of rows. ` +
      `Agreement with the teacher does not separate them: ${base.agree.toFixed(3)} vs ${best.agree.toFixed(3)}. ` +
      `Human-gold accuracy separates them by ${((best.gold - base.gold) * 100).toFixed(1)} points, and on the ` +
      `${d.hard.length} families the teacher cannot label, by ${((best.hard - base.hard) * 100).toFixed(1)}. ` +
      `The targeted slice spends ${(d.audit.targeted_hard_share * 100).toFixed(0)}% of its budget inside ` +
      `those ${d.hard.length} families, and ${(d.audit.targeted_wrong_share * 100).toFixed(0)}% of the rows it audits ` +
      `turn out to carry a teacher error.`;
  }
}

/* ---------- model ---------- */

let tok, model;

async function boot() {
  try {
    tok = await AutoTokenizer.from_pretrained(MODEL_DIR);
    model = await AutoModel.from_pretrained(MODEL_DIR, { dtype: "q8" });
    $("verdict").textContent = "model ready — edit the tuple above.";
    run();
  } catch (err) {
    $("verdict").textContent = "model failed to load: " + err.message;
    console.error(err);
  }
}

async function probs(tupleText) {
  const enc = await tok([tupleText], { padding: true, truncation: true, max_length: 64 });
  const out = await model(enc);
  const logits = Array.from(out.logits.data);
  const max = Math.max(...logits);
  const exps = logits.map((z) => Math.exp(z - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

function teacherBars(el, teacher) {
  const rows = [["paycheck", teacher.pPay], ["rent", teacher.pRent]];
  el.innerHTML = rows.map(([lab, v]) => {
    const cls = lab === teacher.label ? "win" : "";
    return `<div class="bar ${cls}"><span>${lab}</span>
      <i style="--v:${(v * 100).toFixed(1)}%"></i><b>${pct(v)}</b></div>`;
  }).join("") + `<div class="bar"><span>other</span>
      <i style="--v:${((1 - Math.max(teacher.pPay, teacher.pRent)) * 100).toFixed(1)}%"></i>
      <b>${pct(1 - Math.max(teacher.pPay, teacher.pRent))}</b></div>`;
}

function bars(el, probsArr, winner, other) {
  el.innerHTML = LABELS.map((lab, i) => {
    const v = probsArr[i];
    const cls = lab === winner ? "win" : (lab === other ? "other" : "");
    return `<div class="bar ${cls}"><span>${lab}</span>
      <i style="--v:${(v * 100).toFixed(1)}%"></i><b>${pct(v)}</b></div>`;
  }).join("");
}

let token = 0;

async function run() {
  if (!model) return;
  const mine = ++token;
  const text = $("tuple-input").value.trim();
  const t = parseTuple(text);
  if (!t.descriptor) { $("verdict").textContent = "Tuple needs a descriptor in the third field."; return; }

  const p = await probs(text);
  if (mine !== token) return;
  const si = p.indexOf(Math.max(...p));
  const teacher = teacherReadout(t);
  const ti = LABELS.indexOf(teacher.label);

  bars($("student-bars"), p, LABELS[si], null);
  teacherBars($("teacher-bars"), teacher);

  $("teacher-trace").innerHTML =
    `p_paycheck <code>${teacher.pPay.toFixed(3)}</code> · p_rent <code>${teacher.pRent.toFixed(3)}</code>` +
    `<br>fired: ${[...teacher.payFired.map((f, i) => f && `pay:${PAYCHECK_RULES[i][0]}`),
      ...teacher.rentFired.map((f, i) => f && `rent:${RENT_RULES[i][0]}`)].filter(Boolean).join("; ") || "nothing"}`;

  const agree = LABELS[si] === teacher.label;
  const skel = t.descriptor.toLowerCase().replace(/[^a-z]/g, "");
  const trap = (window.DATA?.traps || []).find((x) => skel.includes(x.skeleton));
  $("verdict").dataset.state = agree ? "commit" : "reject";
  $("verdict").innerHTML =
    `<span class="out">${agree ? "agree" : "disagree"}</span> ` +
    `student says <b>${LABELS[si]}</b> at ${pct(p[si])}; teacher says <b>${teacher.label}</b> at ${pct(teacher.conf)}.` +
    (agree && trap
      ? ` Both are probably wrong: this descriptor belongs to <code>${trap.family}</code>, one of the families the teacher cannot separate.`
      : agree ? "" : " Check the tuple against the family table — the teacher is the one that misfired.");

  attribute(text, t, si);
}

async function attribute(text, t, si) {
  const words = t.descriptor.split(/\s+/).filter(Boolean);
  const base = (await probs(text))[si];
  const rows = [];
  for (const w of words) {
    const stripped = words.filter((x) => x !== w).join(" ");
    if (!stripped) continue;
    const alt = text.replace(t.descriptor, stripped);
    const v = (await probs(alt))[si];
    rows.push([w, base - v]);
  }
  rows.sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
  const top = rows.filter(([, d]) => Math.abs(d) > 2e-3).slice(0, 8);
  const maxAbs = Math.max(...top.map((r) => Math.abs(r[1])), 1e-6);
  if (!top.length) {
    $("attribution").innerHTML =
      '<span class="chip empty">no descriptor word moves this prediction by more than 0.2 points</span>';
  } else {
  $("attribution").innerHTML = top.map(([w, d]) => {
    const w2 = Math.max(8, Math.round((Math.abs(d) / maxAbs) * 100));
    return `<span class="chip ${d >= 0 ? "pos" : "neg"}" style="--w:${w2}%">${w}
      <code>${d >= 0 ? "+" : ""}${(d * 100).toFixed(1)}</code></span>`;
  }).join("");
  }
  $("attribution-note").textContent = top.length
    ? `Predicted class: ${LABELS[si]}. Each number is how many percentage points of probability that ` +
      `descriptor word is worth; the widths are scaled to the largest change.`
    : `Predicted class: ${LABELS[si]}. No single descriptor word moves the prediction by more than ` +
      `0.2 points — either the signal is redundant across words (delete one, the others carry it) or ` +
      `the decision is coming from the code, direction or amount bucket.`;
}

$("tuple-input").addEventListener("input", () => {
  clearTimeout(run._t);
  run._t = setTimeout(run, 220);
});
$("presets").addEventListener("click", (e) => {
  const b = e.target.closest("[data-tuple]");
  if (!b) return;
  $("tuple-input").value = b.dataset.tuple;
  run();
});

boot();
