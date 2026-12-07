const names = {
  ministral_only: "Ministral correct",
  rules_only: "Rules correct",
  both_wrong: "Both wrong",
  both_correct: "Both correct",
};
const format = (x) => (100 * x).toFixed(1) + "%";
const element = (id) => document.getElementById(id);

function addRow(body, cells) {
  const row = body.insertRow();
  for (const value of cells) row.insertCell().textContent = value;
}

function render(data) {
  const headline = data.comparisons.find((entry) => entry.key === "generated_reviewed");
  element("hero-ministral").textContent = format(headline.teacher.ministral.accuracy);
  element("hero-rules").textContent = format(headline.teacher.rules.accuracy);
  element("hero-student").textContent = format(headline.student.ministral.accuracy);
  element("hero-rows").textContent = headline.n.toLocaleString();
  element("benchmark-summary").hidden = false;
  for (const entry of data.comparisons) {
    addRow(element("benchmark-accuracy"), [
      entry.name, entry.n.toLocaleString(), format(entry.teacher.rules.accuracy),
      format(entry.teacher.ministral.accuracy), format(entry.student.rules.accuracy),
      format(entry.student.ministral.accuracy),
    ]);
    addRow(element("benchmark-teachers"), [
      entry.name, entry.n.toLocaleString(), format(entry.teacher.rules.accuracy),
      format(entry.teacher.ministral.accuracy), format(entry.teacher.rules.macro_f1),
      format(entry.teacher.ministral.macro_f1),
    ]);
    addRow(element("benchmark-students"), [
      entry.name, format(entry.student.rules.accuracy), format(entry.student.ministral.accuracy),
      format(entry.student.rules.macro_f1), format(entry.student.ministral.macro_f1),
    ]);
  }
  for (const [wording, pair] of Object.entries(data.wording)) {
    addRow(element("benchmark-wording"), [
      wording, pair.rules.n, format(pair.rules.accuracy), format(pair.ministral.accuracy),
    ]);
  }
  const select = element("benchmark-example");
  const rows = new Map();
  for (const { group, rows: examples } of data.examples) {
    if (examples.length === 0) continue;
    const options = document.createElement("optgroup");
    options.label = names[group];
    for (const example of examples) {
      rows.set(example.id, example);
      options.append(new Option(example.descriptor, example.id));
    }
    select.append(options);
  }
  function showExample() {
    const row = rows.get(select.value);
    element("benchmark-transaction").textContent =
      [row.direction, row.code, row.descriptor, row.amount_bucket].join(" | ");
    element("benchmark-scenario").textContent = row.scenario;
    element("benchmark-reference").textContent = row.label;
    element("benchmark-rule").textContent = row.rules;
    element("benchmark-ministral").textContent = row.ministral;
  }
  select.addEventListener("change", showExample);
  showExample();
  element("benchmark-status").hidden = true;
  element("benchmark-content").hidden = false;
}

fetch("benchmark.json").then((response) => {
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}).then(render).catch(() => {
  element("benchmark-status").textContent = "The benchmark data could not be loaded.";
});
