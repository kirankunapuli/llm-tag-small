const labels = ["paycheck", "rent", "other"];
const percentage = (value) => (100 * value).toFixed(1) + "%";
const labelName = (name) => name[0].toUpperCase() + name.slice(1).replaceAll("_", " ");
const element = (id) => document.getElementById(id);

function appendRow(body, heading, cells) {
  const row = body.insertRow();
  const header = document.createElement("th");
  header.scope = "row";
  header.textContent = heading;
  row.append(header);
  return cells.map((value) => {
    const cell = row.insertCell();
    cell.textContent = value;
    return cell;
  });
}

function renderResults(comparisons) {
  const reviewed = comparisons.find((entry) => entry.key === "generated_reviewed");
  element("hero-rows").textContent = reviewed.n.toLocaleString();
  element("hero-ministral").textContent = percentage(reviewed.teacher.ministral.accuracy);
  element("hero-student").textContent = percentage(reviewed.student.ministral.accuracy);
  for (const entry of comparisons) {
    appendRow(element("benchmark-accuracy"), entry.name, [
      entry.n.toLocaleString(), percentage(entry.teacher.ministral.accuracy),
      percentage(entry.student.ministral.accuracy),
    ]);
    appendRow(element("benchmark-rules"), entry.name, [
      percentage(entry.teacher.rules.accuracy), percentage(entry.student.rules.accuracy),
    ]);
  }
  element("benchmark-summary").hidden = false;
  element("benchmark-status").hidden = true;
  element("benchmark-content").hidden = false;
}

function renderExamples(examples, seed) {
  const presets = element("presets");
  const tbody = element("prediction-labels");
  const buttons = examples.map((row) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "chip";
    button.textContent = row.title;
    return button;
  });

  function select(index) {
    const row = examples[index];
    buttons.forEach((button, i) => button.setAttribute("aria-pressed", String(i === index)));
    element("description").textContent = row.descriptor;
    element("direction").textContent = row.direction === "credit" ? "Money in (credit)" : "Money out (debit)";
    element("payment-code").textContent = row.code;
    element("amount-range").textContent = labelName(row.amount_bucket);
    element("payment-history").textContent = labelName(row.history_bucket);
    element("reference-label").textContent = labelName(row.label);
    element("reference-scenario").textContent = row.scenario;
    element("example-reading").textContent = row.reading;
    const teacher = labelName(row.ministral);
    const student = labelName(row.student);
    const correct = Number(row.ministral === row.label) + Number(row.student === row.label);
    const outcome = ["Both missed the expected label.", "One matched the expected label.", "Both matched the expected label."][correct];
    element("example-verdict").textContent = `Ministral predicted ${teacher}. MiniLM predicted ${student}. ${outcome}`;
    tbody.replaceChildren();
    for (const label of labels) {
      const matches = [row.ministral === label, row.student === label];
      const cells = appendRow(tbody, labelName(label), matches.map((match) => match ? "Selected" : "—"));
      cells.forEach((cell, i) => cell.classList.toggle("prediction-selected", matches[i]));
    }
  }

  buttons.forEach((button, i) => button.addEventListener("click", () => select(i)));
  presets.replaceChildren(...buttons);
  select(0);
  element("example-seed").textContent = seed;
  element("demo-status").hidden = true;
  element("demo-content").hidden = false;
}

fetch("benchmark.json").then((response) => {
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}).then(({ comparisons, examples, example_seed }) => {
  renderResults(comparisons);
  renderExamples(examples, example_seed);
}).catch((error) => {
  console.error(error);
  for (const id of ["benchmark-status", "demo-status"]) {
    element(id).textContent = "This section could not be loaded.";
  }
});
