const METHOD_COLORS = {
  "Fixed-Time": "#84908a",
  Actuated: "#1c6b53",
  DQN: "#e27e4c",
  PPO: "#52779c",
};

const DATA_URL = "data/phase7.json";

function formatWait(value) {
  return Number(value).toFixed(2);
}

function renderResults(data, scenarioId) {
  const scenario = data.scenarios.find((item) => item.id === scenarioId);
  if (!scenario) {
    throw new Error(`Unknown scenario: ${scenarioId}`);
  }

  document.querySelector("#scenario-description").textContent = scenario.description;
  document.querySelectorAll(".scenario-tab").forEach((tab) => {
    const selected = tab.dataset.scenario === scenarioId;
    tab.setAttribute("aria-pressed", String(selected));
  });

  const maxWait = Math.ceil(Math.max(...scenario.results.map((result) => result.waitSeconds)) / 10) * 10;
  document.querySelector("#scale-end").textContent = `${maxWait} s`;

  document.querySelector("#wait-chart").innerHTML = scenario.results.map((result) => {
    const width = Math.max((result.waitSeconds / maxWait) * 100, 1);
    return `
      <div class="wait-row" role="listitem" aria-label="${result.method}: ${formatWait(result.waitSeconds)} seconds mean vehicle wait">
        <span class="method-name">${result.method}</span>
        <span class="bar-track" aria-hidden="true">
          <span class="bar" style="--bar-width: ${width}%; --method-color: ${METHOD_COLORS[result.method]}"></span>
        </span>
        <span class="wait-value">${formatWait(result.waitSeconds)} <span>s</span></span>
      </div>
    `;
  }).join("");

  document.querySelector("#unfinished-list").innerHTML = scenario.results.map((result) => {
    const countClass = result.unfinishedTrips > 0 ? "alert-count" : "";
    return `
      <div class="unfinished-row" role="listitem">
        <span class="unfinished-method">${result.method}</span>
        <span class="unfinished-count">
          <strong class="${countClass}">${result.unfinishedTrips}</strong>
          <span> trips · ${result.runsAffected}/${result.runs} runs</span>
        </span>
      </div>
    `;
  }).join("");
}

function renderTabs(data) {
  const tabs = document.querySelector("#scenario-tabs");
  tabs.innerHTML = data.scenarios.map((scenario) => `
    <button
      class="scenario-tab"
      type="button"
      data-scenario="${scenario.id}"
      aria-pressed="false"
    >${scenario.label}</button>
  `).join("");
  tabs.addEventListener("click", (event) => {
    const tab = event.target.closest("button[data-scenario]");
    if (tab) {
      renderResults(data, tab.dataset.scenario);
    }
  });
}

async function initialize() {
  const response = await fetch(DATA_URL);
  if (!response.ok) {
    throw new Error(`Unable to load Phase 7 results (${response.status})`);
  }

  const data = await response.json();
  renderTabs(data);
  renderResults(data, data.featuredScenario || data.scenarios[0].id);
}

initialize().catch((error) => {
  console.error(error);
  document.querySelector("#scenario-description").textContent = "Results could not be loaded.";
});
