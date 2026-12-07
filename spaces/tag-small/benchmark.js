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

function renderResults(comparisons, trainingRows, diagnostic) {
  const reviewed = comparisons.find((entry) => entry.key === "generated_reviewed");
  element("hero-training").textContent = trainingRows.toLocaleString();
  element("hero-rows").textContent = reviewed.n.toLocaleString();
  element("hero-ministral").textContent = percentage(reviewed.teacher.ministral.accuracy);
  element("hero-student").textContent = percentage(reviewed.student.ministral.accuracy);
  for (const entry of comparisons) {
    appendRow(element("benchmark-accuracy"), entry.name, [
      entry.n.toLocaleString(), percentage(entry.teacher.ministral.accuracy),
      percentage(entry.pilot_student.accuracy), percentage(entry.student.ministral.accuracy),
    ]);
    appendRow(element("benchmark-rules"), entry.name, [
      percentage(entry.teacher.rules.accuracy), percentage(entry.student.rules.accuracy),
    ]);
  }
  const change = 100 * (reviewed.student.ministral.accuracy - reviewed.pilot_student.accuracy);
  const direction = Math.abs(change) < .05 ? "stayed at the same accuracy" :
    `${change > 0 ? "improved" : "dropped"} by ${Math.abs(change).toFixed(1)} percentage points`;
  element("scale-result").textContent = `On the reviewed model-written set, MiniLM ${direction} as the training cohort grew.`;
  const { agreement, per_class, unseen_description: unseen } = diagnostic;
  element("agreement-result").textContent =
    `On the reviewed set, the pilot matched the teacher’s label ${percentage(agreement.pilot)} of the time and the expanded student ${percentage(agreement.expanded)}. Accuracy in the main table measures agreement with the scenario reference instead.`;
  element("unseen-result").textContent =
    `On ${unseen.n.toLocaleString()} template rows whose normalized descriptions were absent from expanded training, the pilot scored ${percentage(unseen.pilot)} and the expanded student ${percentage(unseen.expanded)}.`;
  for (const row of per_class) {
    appendRow(element("benchmark-classes"), labelName(row.label),
      [row.precision, row.recall, row.f1].map(percentage));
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
}).then(({ comparisons, examples, example_seed, training_rows, diagnostic }) => {
  renderResults(comparisons, training_rows, diagnostic);
  renderExamples(examples, example_seed);
}).catch((error) => {
  console.error(error);
  for (const id of ["benchmark-status", "demo-status"]) {
    element(id).textContent = "This section could not be loaded.";
  }
});
