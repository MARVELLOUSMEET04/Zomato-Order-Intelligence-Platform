const plot = document.getElementById("eta-plot");
const comparison = document.querySelector(".results");
const values = ["a", "b"].map((key) => ({
  readout: document.getElementById(`${key}-eta`),
  bar: document.getElementById(`scope-${key}`),
  label: document.getElementById(`scope-${key}-value`),
}));

function updateProjection() {
  const isBusy = comparison.getAttribute("aria-busy") === "true";
  plot.setAttribute("aria-busy", String(isBusy));
  if (isBusy) return;

  const minutes = values.map(({ readout }) => Number.parseFloat(readout.textContent));
  if (minutes.some((value) => !Number.isFinite(value) || value < 0)) return;
  // Keep typical comparisons on the same scale so a longer ETA also looks longer.
  const maximum = Math.max(90, Math.ceil(Math.max(...minutes) / 30) * 30);
  document.getElementById("scope-mid").textContent = maximum / 2;
  document.getElementById("scope-max").textContent = maximum;

  values.forEach(({ bar, label, readout }, index) => {
    bar.style.inlineSize = `${(minutes[index] / maximum) * 100}%`;
    label.textContent = readout.textContent;
  });
}

new MutationObserver(updateProjection).observe(comparison, {
  attributes: true,
  attributeFilter: ["aria-busy"],
});
updateProjection();
