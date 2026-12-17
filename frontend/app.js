const byId = (id) => document.getElementById(id);

const baseline = Object.freeze({
  restaurant_id: 61, order_ts: "2026-01-22T18:56:00", city: "Hyderabad",
  items: 3, order_value_inr: 566, distance_km: 3.63, prep_time_min: 15.9,
  rider_load: 1, weather: "clear", payment_mode: "card", promo_used: 0,
});
const presets = {
  rain: { weather: "heavy_rain" },
  distance: { distance_km: 7.63 },
  basket: { items: 6 },
};

const scenario = byId("scenario");
const results = document.querySelector(".results");
const compareButton = scenario.querySelector('[type="submit"]');
const compareState = byId("comparison-state");
const compareError = byId("compare-error");
let baselineResult;
let lastRun;
let comparing = false;

function readScenario() {
  return {
    ...baseline,
    weather: byId("weather").value,
    distance_km: byId("distance").valueAsNumber,
    items: byId("items").valueAsNumber,
  };
}

function setScenario(overrides = {}) {
  const order = { ...baseline, ...overrides };
  byId("weather").value = order.weather;
  byId("distance").value = order.distance_km;
  byId("items").value = order.items;
}

function refreshScenarioState() {
  const current = JSON.stringify(readScenario());
  document.querySelectorAll("[data-preset]").forEach((button) => {
    const selected = current === JSON.stringify({ ...baseline, ...presets[button.dataset.preset] });
    button.setAttribute("aria-pressed", String(selected));
  });
  if (comparing) return;
  if (lastRun && lastRun !== current) compareState.textContent = "Changes ready to run";
  else if (lastRun) compareState.textContent = "Model results";
}

async function predict(order) {
  const [eta, risk] = await Promise.all([
    request("/predict/eta", order),
    request("/predict/cancel-risk", order),
  ]);
  return { eta, risk };
}

const weatherLabels = { clear: "Clear", rain: "Rain", heavy_rain: "Heavy rain" };
const percent = (value) => `${(value * 100).toFixed(1)}%`;
const signed = new Intl.NumberFormat("en-IN", {
  signDisplay: "exceptZero", minimumFractionDigits: 1, maximumFractionDigits: 1,
});
const difference = (value) => signed.format(Math.round(value * 10) / 10);

function showResult(id, order, prediction) {
  const { eta, risk } = prediction;
  byId(`${id}-context`).textContent =
    `${weatherLabels[order.weather]} · ${order.distance_km} km · ${order.items} ${order.items === 1 ? "item" : "items"}`;
  byId(`${id}-eta`).textContent = `${eta.eta_minutes.toFixed(1)} min`;
  byId(`${id}-risk`).textContent = percent(risk.cancel_probability);
  byId(`${id}-bar`).style.width = percent(risk.cancel_probability);
  const flag = byId(`${id}-flag`);
  flag.textContent = `${risk.flag ? "Flagged" : "Below flag"} · ${percent(risk.threshold)} cutoff`;
  flag.classList.toggle("raised", risk.flag);
}

async function compare() {
  if (comparing || !scenario.reportValidity()) return;
  const changed = readScenario();
  comparing = true;
  compareButton.disabled = true;
  results.setAttribute("aria-busy", "true");
  compareError.hidden = true;
  compareState.textContent = "Running models";
  try {
    const [first, second] = await Promise.all([baselineResult || predict(baseline), predict(changed)]);
    baselineResult = first;
    showResult("a", baseline, first);
    showResult("b", changed, second);
    byId("delta-eta").textContent =
      `ETA ${difference(second.eta.eta_minutes - first.eta.eta_minutes)} min`;
    byId("delta-risk").textContent =
      `Risk ${difference(100 * (second.risk.cancel_probability - first.risk.cancel_probability))} pp`;
    lastRun = JSON.stringify(changed);
  } catch (error) {
    compareError.textContent = error.message;
    compareError.hidden = false;
    compareState.textContent = lastRun ? "Showing previous results" : "Models unavailable";
  } finally {
    comparing = false;
    compareButton.disabled = false;
    results.setAttribute("aria-busy", "false");
    if (compareError.hidden) refreshScenarioState();
  }
}

for (const button of document.querySelectorAll("[data-preset]")) {
  button.addEventListener("click", () => {
    setScenario(presets[button.dataset.preset]);
    refreshScenarioState();
  });
}
byId("reset").addEventListener("click", () => {
  setScenario();
  refreshScenarioState();
});
scenario.addEventListener("input", refreshScenarioState);
scenario.addEventListener("submit", (event) => {
  event.preventDefault();
  compare();
});

async function showSystemStatus() {
  const status = byId("api-status");
  const meta = byId("model-info");
  try {
    const [health, info] = await Promise.all([request("/health"), request("/info")]);
    if (health.status !== "ok") throw new Error("Service unavailable");
    status.textContent = "API connected";
    status.className = "status online";
    meta.replaceChildren();
    for (const [label, value] of [
      ["ETA model", `${info.models.eta} · ${info.versions.eta}`],
      ["Cancellation model", `${info.models.cancel_risk} · ${info.versions.cancel_risk}`],
    ]) {
      const term = document.createElement("dt");
      const description = document.createElement("dd");
      term.textContent = label;
      description.textContent = value;
      meta.append(term, description);
    }
  } catch {
    status.textContent = "API offline";
    status.className = "status offline";
    meta.querySelector("dd").textContent = "Unavailable";
  }
}

function renderRoute() {
  const hash = window.location.hash.slice(1);
  const page = ["journey", "insights", "checks"].includes(hash) ? hash : "journey";
  for (const section of document.querySelectorAll(".view")) section.hidden = section.id !== page;
  for (const link of document.querySelectorAll("[data-view]")) {
    if (link.dataset.view === page) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (hash === "support-panel") window.location.replace("support/");
  if (hash === page) window.scrollTo(0, 0);
}

window.addEventListener("hashchange", renderRoute);
renderRoute();
setScenario(presets.rain);
refreshScenarioState();
showSystemStatus();
compare();
