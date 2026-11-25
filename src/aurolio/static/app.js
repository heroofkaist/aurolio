"use strict";

const get = (id) => document.getElementById(id);
const dataset = get("dataset");
const workload = get("workload");
const chartButtons = [...document.querySelectorAll("[data-metric]")];
const numbers = new Intl.NumberFormat("en-US");
const percents = new Intl.NumberFormat("en-US", { style: "percent", maximumFractionDigits: 1 });
const dollars = new Intl.NumberFormat("en-US", {
  style: "currency", currency: "USD", minimumFractionDigits: 2, maximumFractionDigits: 8,
});
const duration = new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 });
let dashboard;
let chartMetric = "rate";
let chartRows = [];
let refreshFailed = false;

function el(tag, text, className) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (className) element.className = className;
  return element;
}

function set(id, text) {
  get(id).textContent = text;
}

function rate(passes, attempts) {
  return attempts ? passes / attempts : null;
}

function percent(value) {
  return value === null ? "—" : percents.format(value);
}

function money(value) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return "—";
  if (Number(value) > 0 && Number(value) < 0.00000001) return "<$0.00000001";
  return dollars.format(Number(value));
}

function sumCost(rows) {
  if (!rows.length || rows.some((row) => row.cost_usd == null || row.cost_complete === 0)) {
    return null;
  }
  return rows.reduce((total, row) => total + Number(row.cost_usd), 0);
}

function status(label, detail, type) {
  const badge = get("source-status");
  badge.className = type ? `status ${type}` : "status";
  badge.textContent = label;
  set("source-detail", detail);
}

function metrics(attempts, passes, cost, runtime) {
  set("attempt-label", runtime ? "SDK runs" : "Attempts");
  set("attempts", attempts === null ? "—" : numbers.format(attempts));
  set("successes", passes === null ? "—" : numbers.format(passes));
  const value = rate(passes, attempts);
  const badge = get("success-rate");
  badge.hidden = value === null;
  badge.textContent = percent(value);
  set("cost-label", runtime ? "Total recorded cost" : "Total estimated compute cost");
  set("cost", money(cost));
}

function table(container, columns, rows, emptyMessage, className) {
  if (!rows.length) {
    container.replaceChildren(el("p", emptyMessage, "empty"));
    return;
  }

  const wrapper = el("div", undefined, "scroll-table");
  wrapper.tabIndex = 0;
  wrapper.setAttribute("role", "region");
  wrapper.setAttribute("aria-labelledby", container.closest("section").getAttribute("aria-labelledby"));
  const grid = el("table", undefined, className);
  const header = grid.createTHead().insertRow();
  columns.forEach(([label, style]) => {
    const cell = el("th", label, style);
    cell.scope = "col";
    header.append(cell);
  });
  const body = grid.createTBody();
  rows.forEach((values) => {
    const row = body.insertRow();
    values.forEach((value, index) => {
      const cell = el(index === 0 ? "th" : "td", value, columns[index][1]);
      if (index === 0) cell.scope = "row";
      row.append(cell);
    });
  });
  wrapper.append(grid);
  container.replaceChildren(wrapper);
}

function renderChart(emptyMessage = "No observations available.") {
  const chart = get("comparison-chart");
  const isCost = chartMetric === "cost";
  const key = isCost ? "cost" : "rate";
  const format = isCost ? money : percent;
  const maxCost = Math.max(0, ...chartRows.map((row) => Number(row.cost)));
  const max = isCost ? maxCost || 1 : 1;
  const hasValues = chartRows.some((row) => row[key] !== null);

  chartButtons.forEach((button) => {
    button.disabled = !chartRows.length;
    button.setAttribute("aria-pressed", String(button.dataset.metric === chartMetric));
  });
  if (!chartRows.length) {
    chart.replaceChildren(el("p", emptyMessage, "empty"));
    return;
  }

  const list = el("ul", undefined, "bar-list");
  chartRows.forEach((row) => {
    const item = el("li", undefined, "bar-row");
    const track = el("span", undefined, "bar-track");
    const value = row[key];
    if (value !== null) {
      const progress = el("progress");
      progress.max = max;
      progress.value = value;
      progress.setAttribute("aria-hidden", "true");
      track.append(progress);
    }
    item.append(el("span", row.label, "bar-name"), track, el("span", format(value), "bar-value"));
    list.append(item);
  });

  chart.replaceChildren(list);
  if (hasValues) {
    const axis = el("div", undefined, "bar-row axis");
    axis.setAttribute("aria-hidden", "true");
    const ticks = el("div", undefined, "axis-track");
    const count = !isCost ? 5 : maxCost > 0 ? 2 : 0;
    for (let index = 0; index <= count; index += 1) {
      const tick = el("div", undefined, "tick");
      tick.append(el("span", format(count ? max * index / count : 0)));
      ticks.append(tick);
    }
    axis.append(el("span"), ticks);
    chart.append(axis);
  }
}

function renderBundle(bundle) {
  const arms = bundle?.arms ?? [];
  get("benchmark-details").hidden = false;
  get("activity-details").hidden = true;
  set("comparison-heading", "Benchmark comparison");
  set("comparison-description", "Observed results by benchmark arm.");
  set("evidence-label", "Baseline savings");
  if (bundle) {
    status("Verified bundle", [bundle.origin, bundle.model, bundle.mode].filter(Boolean).join(" · "), "ready");
    set("evidence-detail", bundle.comparison_eligible
      ? "This bundle is eligible for baseline comparison. Use the arm-level results to assess costs."
      : "Unestablished. This bundle is ineligible for a baseline comparison.");
  } else {
    status("No verified bundles", "Select Runtime activity to view local SDK runs.", "warning");
    set("evidence-detail", "Unestablished. No verified benchmark data is available.");
  }

  const attempts = arms.reduce((total, arm) => total + arm.attempts, 0);
  const passes = arms.reduce((total, arm) => total + arm.passes, 0);
  metrics(bundle ? attempts : null, bundle ? passes : null, sumCost(arms), false);
  chartRows = arms.map((arm) => ({
    label: arm.label,
    rate: rate(arm.passes, arm.attempts),
    cost: arm.cost_per_success_usd == null ? null : Number(arm.cost_per_success_usd),
  }));
  renderChart("No verified benchmark arms available.");
  table(get("benchmark-table"), [
    ["Arm"], ["Attempts", "number"], ["Passed", "number"], ["Success rate", "number"],
    ["Tokens", "number"], ["Est. compute cost", "number"], ["Est. cost per success", "number"],
  ], arms.map((arm) => [
    arm.label, numbers.format(arm.attempts), numbers.format(arm.passes),
    percent(rate(arm.passes, arm.attempts)), numbers.format(arm.tokens),
    money(arm.cost_usd), money(arm.cost_per_success_usd),
  ]), "No verified benchmark arms available.");
}

function strategyLabel(id) {
  return dashboard.engines.find((engine) => engine.id === id)?.label
    ?? (id === "baseline" ? "Baseline" : id);
}

function renderRuntime() {
  const { activity, activity_error: activityError } = dashboard;
  const rows = activity.filter((run) => !workload.value || run.workload === workload.value);
  const passes = rows.filter((run) => run.success).length;
  get("benchmark-details").hidden = true;
  get("activity-details").hidden = false;
  set("comparison-heading", "Runtime outcomes");
  set("comparison-description", "Observed outcomes by strategy across recent SDK runs.");
  set("evidence-label", "Baseline savings");
  set("evidence-detail", "Unestablished from recorded activity. The gate evaluates separately recorded paired evidence.");

  if (activityError) {
    status("Activity unavailable", "The local activity database could not be read.", "warning");
  } else if (activity.length) {
    status("Recorded activity", "Local SDK database · latest 100 runs", "ready");
  } else {
    status("No recorded activity", "Run the Aurolio SDK to populate local activity.");
  }
  get("incomplete-cost").hidden = !rows.some((run) => run.cost_complete === 0);

  metrics(activityError ? null : rows.length, activityError ? null : passes, sumCost(rows), true);
  const groups = new Map();
  rows.forEach((run) => {
    if (!groups.has(run.strategy)) groups.set(run.strategy, []);
    groups.get(run.strategy).push(run);
  });
  chartRows = [...groups].map(([strategy, runs]) => {
    const successes = runs.filter((run) => run.success).length;
    const cost = sumCost(runs);
    return {
      label: strategyLabel(strategy),
      rate: rate(successes, runs.length),
      cost: successes && cost !== null ? cost / successes : null,
    };
  });
  const empty = activityError ? "Local activity is unavailable." : "No local SDK runs to display.";
  renderChart(empty);
  table(get("activity-table"), [
    ["Run"], ["Recorded at"], ["Workload"], ["Strategy"], ["Result"], ["Rollback"],
    ["Cost", "number"], ["Overhead", "number"], ["Tokens", "number"],
    ["Elapsed (ms)", "number"], ["Gate (ms)", "number"],
  ], rows.map((run) => [
    run.id, run.created_at, run.workload, strategyLabel(run.strategy),
    run.cost_complete === 0 ? "Adapter error" : run.success ? "Passed" : "Failed",
    run.rolled_back ? "Yes" : "—",
    run.cost_complete === 0 ? `Known ${money(run.cost_usd)}` : money(run.cost_usd),
    money(run.overhead_usd), numbers.format(run.tokens),
    duration.format(run.elapsed_ms), duration.format(run.gate_ms),
  ]), empty);
}

function renderDataset() {
  if (dataset.value === "runtime") {
    renderRuntime();
  } else {
    renderBundle(dashboard.bundles[Number(dataset.value)]);
  }
}

async function fetchDashboard() {
  const response = await fetch("/api/dashboard");
  if (!response.ok) throw new Error("Dashboard request failed");
  return response.json();
}

function updateWorkloads() {
  const previous = workload.value;
  const workloads = [...new Set(dashboard.activity.map((run) => run.workload))].sort();
  if (previous && !workloads.includes(previous)) workloads.push(previous);
  const options = workloads.map((name) => {
    const option = el("option", name);
    option.value = name;
    return option;
  });
  const all = el("option", "All workloads");
  all.value = "";
  workload.replaceChildren(all, ...options);
  workload.value = previous;
  workload.disabled = !workloads.length;
}

async function loadDashboard() {
  try {
    dashboard = await fetchDashboard();

    const options = dashboard.bundles.map((bundle, index) => {
      const option = el("option", bundle.label);
      option.value = String(index);
      return option;
    });
    if (!options.length) {
      const unavailable = el("option", "No verified benchmarks");
      unavailable.value = "unavailable";
      options.push(unavailable);
    }
    const runtimeOption = el("option", "Runtime activity");
    runtimeOption.value = "runtime";
    dataset.replaceChildren(...options, runtimeOption);
    dataset.disabled = false;

    updateWorkloads();

    const invalid = dashboard.invalid_bundles;
    if (invalid) {
      set("notice", invalid === 1
        ? "One benchmark bundle failed verification and was excluded."
        : `${numbers.format(invalid)} benchmark bundles failed verification and were excluded.`);
      get("notice").hidden = false;
    }
    table(get("engines-table"), [["Engine"], ["Intervention"]],
      dashboard.engines.map((engine) => [engine.label, engine.description]),
      "No strategy engine descriptions are available.", "engines-table");
    renderDataset();
  } catch {
    dataset.disabled = true;
    dataset.replaceChildren(el("option", "Datasets unavailable"));
    status("Data unavailable", "Refresh the page to retry.", "warning");
    set("evidence-detail", "Unestablished. Dashboard data is unavailable.");
    const message = "Unable to load dashboard data.";
    renderChart(message);
    get("benchmark-table").replaceChildren(el("p", message, "empty"));
    get("engines-table").replaceChildren(el("p", message, "empty"));
  }
}

async function refreshRuntime() {
  if (dataset.value !== "runtime" || document.hidden || document.activeElement === workload) return;
  try {
    const fresh = await fetchDashboard();
    if (dataset.value !== "runtime") return;
    const unchanged = dashboard.activity_error === fresh.activity_error
      && JSON.stringify(dashboard.activity) === JSON.stringify(fresh.activity);
    if (!refreshFailed && unchanged) return;
    refreshFailed = false;
    dashboard = fresh;
    updateWorkloads();
    renderRuntime();
  } catch {
    if (dataset.value !== "runtime") return;
    refreshFailed = true;
    status("Activity refresh failed", "Showing the last loaded rows.", "warning");
  }
}

dataset.addEventListener("change", renderDataset);
workload.addEventListener("change", renderRuntime);
chartButtons.forEach((button) => button.addEventListener("click", () => {
  chartMetric = button.dataset.metric;
  renderChart();
}));
loadDashboard();
window.setInterval(refreshRuntime, 15000);
