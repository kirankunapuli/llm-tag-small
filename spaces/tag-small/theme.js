const root = document.documentElement;
const preference = matchMedia("(prefers-color-scheme: dark)");
const switcher = document.getElementById("theme");

function currentTheme() {
  return root.dataset.theme || (preference.matches ? "dark" : "light");
}

function updateThemeButton() {
  const dark = currentTheme() === "dark";
  document.getElementById("theme-icon").textContent = dark ? "☀" : "☾";
  document.getElementById("theme-label").textContent = dark ? "Light mode" : "Dark mode";
}

switcher.addEventListener("click", () => {
  root.dataset.theme = currentTheme() === "dark" ? "light" : "dark";
  try { localStorage.setItem("llm-tag-small-theme", root.dataset.theme); } catch {}
  updateThemeButton();
});
preference.addEventListener("change", updateThemeButton);
updateThemeButton();
switcher.hidden = false;

function openLinkedDetails() {
  const target = document.getElementById(location.hash.slice(1));
  if (target instanceof HTMLDetailsElement) target.open = true;
}
addEventListener("hashchange", openLinkedDetails);
openLinkedDetails();
