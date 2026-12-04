"use strict";

(() => {
  const QUICKSTART = "https://github.com/albertoarturovergani/CNT/blob/main/docs/quickstart.md";
  const FAMILY = {cell: "Single neurons", network: "Spiking networks", population: "Population dynamics", course: "Course notebooks"};
  const STATUS = {dashboard: "Dashboard implemented", notebook: "Notebook / hardware", planned: "Planned integration"};
  const state = {entries: [], selected: null, family: "all", query: "", status: "all", dashboard: null};
  const byId = id => document.getElementById(id);

  function node(tag, className, text) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined) element.textContent = text;
    return element;
  }

  function safeUrl(raw) {
    try {
      const url = new URL(raw);
      return url.protocol === "https:" ? url : null;
    } catch { return null; }
  }

  function link(label, raw, className = "") {
    const a = node("a", className, label);
    const url = safeUrl(raw);
    if (url) a.href = url.href;
    return a;
  }

  function dashboardLink(entry) {
    if (!state.dashboard) return null;
    const url = new URL(state.dashboard.href);
    for (const [key, value] of Object.entries(entry?.route || {})) url.searchParams.set(key, value);
    return url.href;
  }

  function section(title) {
    const result = node("section", "detail-section");
    result.append(node("h4", "", title));
    return result;
  }

  function setSelected(id, updateLocation = true) {
    const entry = state.entries.find(item => item.id === id);
    if (!entry) return;
    state.selected = id;
    renderDetail(entry);
    for (const button of byId("model-list").querySelectorAll("button[data-entry]")) {
      button.setAttribute("aria-pressed", String(button.dataset.entry === id));
    }
    if (updateLocation) {
      const url = new URL(window.location.href);
      url.searchParams.set("entry", id);
      window.history.replaceState({}, "", url);
    }
  }

  function renderDetail(entry) {
    const detail = byId("model-detail");
    detail.replaceChildren();
    const top = node("div", "detail-topline");
    top.append(node("span", "detail-family", FAMILY[entry.family]), node("span", `badge ${entry.status}`, STATUS[entry.status]));
    const title = node("h3", "", entry.title);
    title.id = "detail-title";
    detail.append(top, title, node("p", "detail-description", entry.description));

    const actions = node("div", "detail-actions");
    if (entry.status === "dashboard") {
      const target = dashboardLink(entry);
      actions.append(link(target ? "Open this experiment" : "Run with the setup guide", target || QUICKSTART, "button primary"));
    }
    actions.append(link(entry.source_label || "View source", entry.source, "button secondary"));
    detail.append(actions);
    if (entry.status === "dashboard" && !state.dashboard) {
      detail.append(node("p", "availability-note", "The experiment is implemented in the CNT Python dashboard. Its online service has not been connected to this site yet; the setup guide explains how to run it locally."));
    } else if (entry.status === "notebook") {
      detail.append(node("p", "availability-note", "Open the original notebook in its required environment. This entry does not run as a simulation inside this site."));
    } else if (entry.status === "planned") {
      detail.append(node("p", "availability-note", "This integration is on the development roadmap and has no runnable dashboard adapter yet."));
    }

    const meta = node("div", "detail-meta");
    meta.append(node("span", "", entry.backend));
    if (entry.input_unit) meta.append(node("span", "", `Input: ${entry.input_unit}`));
    if (entry.default_dt !== undefined) meta.append(node("span", "", `Default dt: ${entry.default_dt} ms`));
    if (entry.version) meta.append(node("span", "", `Catalogue: TVB ${entry.version}`));
    detail.append(meta);

    if (entry.equation) {
      const equations = section("Model at a glance");
      equations.append(node("p", "equation", entry.equation));
      detail.append(equations);
    }
    if (entry.states?.length) {
      const states = section("Recorded state variables");
      states.append(node("p", "equation", entry.states.join(" · ")));
      states.append(node("p", "detail-note", "One isolated node, with zero inter-node coupling. Internal population interactions remain active. Each state retains the model's native units."));
      detail.append(states);
    }
    if (entry.notes) {
      const notes = section("Assumptions & interpretation");
      notes.append(node("p", "detail-note", entry.notes));
      detail.append(notes);
    }
    if (entry.questions?.length) {
      const questions = section("Questions to investigate");
      const list = node("ul", "question-list");
      entry.questions.forEach(question => list.append(node("li", "", question)));
      questions.append(list);
      detail.append(questions);
    }
    if (entry.parameters?.length) {
      const parameters = section("Symbols, controls & units");
      const table = node("table", "parameter-table");
      const head = node("thead");
      const headerRow = node("tr");
      ["Symbol", "Meaning", "Unit"].forEach(label => {
        const th = node("th", "", label);
        th.scope = "col";
        headerRow.append(th);
      });
      head.append(headerRow);
      const body = node("tbody");
      // Full native glossaries stay accessible without making the first view enormous.
      const firstRows = entry.parameters.slice(0, 7);
      function addRows(items, parent) {
        items.forEach(item => {
          const row = node("tr");
          row.append(node("td", "", item.symbol), node("td", "", item.meaning), node("td", "", item.unit));
          parent.append(row);
        });
      }
      addRows(firstRows, body);
      table.append(head, body);
      parameters.append(table);
      if (entry.parameters.length > firstRows.length) {
        const more = node("details", "equations-source");
        more.append(node("summary", "", `Show ${entry.parameters.length - firstRows.length} more symbols and parameters`));
        const extraTable = node("table", "parameter-table");
        const extraHead = head.cloneNode(true);
        const extraBody = node("tbody");
        addRows(entry.parameters.slice(firstRows.length), extraBody);
        extraTable.append(extraHead, extraBody);
        more.append(extraTable);
        parameters.append(more);
      }
      detail.append(parameters);
    }
    if (entry.equations_latex?.length) {
      const equations = node("details", "equations-source");
      equations.append(node("summary", "", "Complete equation source (LaTeX)"));
      equations.append(node("p", "detail-note", "These are the teaching equations used by the dashboard. The dashboard renders the same notation alongside its model controls."));
      entry.equations_latex.forEach(equation => equations.append(node("pre", "", equation)));
      if (entry.code) equations.append(link("Read the implementation notes", entry.code));
      detail.append(equations);
    }
    if (entry.references?.length) {
      const references = section("Original publications & model variants");
      const list = node("ul", "reference-list");
      entry.references.forEach(reference => {
        const item = node("li");
        item.append(node("span", "reference-role", reference.role));
        item.append(link(reference.title, reference.url));
        item.append(node("span", "reference-byline", `${reference.authors} (${reference.year}). ${reference.venue}`));
        list.append(item);
      });
      references.append(list);
      detail.append(references);
    }
    if (entry.code && !entry.equations_latex?.length) {
      const source = section("Implementation");
      source.append(link("Read the shared simulation engine", entry.code));
      detail.append(source);
    }
  }

  function renderList() {
    const query = state.query.toLocaleLowerCase().trim();
    const terms = query.split(/\s+/).filter(Boolean);
    const entries = state.entries.filter(entry => {
      const haystack = [entry.title, entry.description, entry.backend, entry.notes, ...(entry.states || [])].join(" ").toLocaleLowerCase();
      return (state.family === "all" || entry.family === state.family)
        && (state.status === "all" || entry.status === state.status)
        && terms.every(term => haystack.includes(term));
    });
    byId("result-count").textContent = `${entries.length} ${entries.length === 1 ? "entry" : "entries"}`;
    byId("clear-filters").hidden = !query && state.family === "all" && state.status === "all";
    const list = byId("model-list");
    list.replaceChildren();
    if (!entries.length) {
      const empty = node("div", "empty-state");
      empty.append(node("strong", "", "No matching entries."), node("p", "", "Try another term or clear the filters."));
      list.append(empty);
      byId("model-detail").replaceChildren(node("h3", "", "Keep exploring."), node("p", "detail-description", "No catalogue entries match the current filters. Clear the filters to see all models and lessons."));
      return;
    }
    entries.forEach(entry => {
      const button = node("button", "model-choice");
      button.type = "button";
      button.dataset.entry = entry.id;
      button.setAttribute("aria-pressed", String(entry.id === state.selected));
      button.setAttribute("aria-controls", "model-detail");
      button.append(node("span", "model-choice-title", entry.title));
      const meta = node("span", "model-choice-meta");
      meta.append(node("span", "", entry.backend));
      if (entry.status !== "dashboard") meta.append(node("span", `badge ${entry.status}`, entry.status === "planned" ? "Planned" : "Notebook"));
      button.append(meta);
      button.addEventListener("click", () => {
        setSelected(entry.id);
        if (window.matchMedia("(max-width: 640px)").matches) byId("model-detail").scrollIntoView({block: "start"});
      });
      list.append(button);
    });
    setSelected(entries.some(entry => entry.id === state.selected) ? state.selected : entries[0].id, false);
  }

  function setFamily(family) {
    state.family = family;
    document.querySelectorAll("button[data-family]").forEach(button => {
      const active = button.dataset.family === family;
      button.classList.toggle("active", active);
      button.setAttribute("aria-pressed", String(active));
    });
    renderList();
  }

  function clearFilters() {
    state.query = "";
    state.status = "all";
    byId("search").value = "";
    byId("status-filter").value = "all";
    setFamily("all");
  }

  function renderAccess() {
    const status = byId("access-status");
    status.replaceChildren();
    const actions = byId("access-actions");
    actions.replaceChildren();
    if (state.dashboard) {
      status.append(node("span", "status-dot"), node("span", "", "Dashboard address configured. Open it to start your experiment; startup and simulation times depend on the hosting service."));
      actions.append(link("Open the Python laboratory", state.dashboard.href, "button primary"), link("Student quick start", QUICKSTART, "button secondary"));
    } else {
      status.append(node("span", "status-dot pending"), node("span", "", "Online dashboard connection pending. The model catalogue and source notebooks are available; the Python laboratory can be run locally."));
      actions.append(link("Run the laboratory locally", QUICKSTART, "button primary"), link("Dashboard guide", "https://github.com/albertoarturovergani/CNT/blob/main/dashboard/README.md", "button secondary"));
    }
  }

  async function start() {
    const [catalogueResponse, configResponse] = await Promise.allSettled([
      fetch("catalogue.json").then(response => { if (!response.ok) throw new Error("Catalogue unavailable"); return response.json(); }),
      fetch("config.json", {cache: "no-cache"}).then(response => { if (!response.ok) throw new Error("Configuration unavailable"); return response.json(); })
    ]);
    if (configResponse.status === "fulfilled") state.dashboard = safeUrl(configResponse.value.dashboard_url);
    renderAccess();
    if (catalogueResponse.status !== "fulfilled" || !Array.isArray(catalogueResponse.value.entries)) {
      byId("result-count").textContent = "Catalogue unavailable";
      byId("model-list").append(node("p", "empty-state", "The catalogue could not be loaded. Reload this page or use the source guide."));
      const detail = byId("model-detail");
      detail.replaceChildren(node("h3", "", "The source guide is still available."), link("Open the dashboard model guide", "https://github.com/albertoarturovergani/CNT/blob/main/dashboard/README.md", "button primary"));
      return;
    }
    state.entries = catalogueResponse.value.entries;
    const requested = new URL(window.location.href).searchParams.get("entry");
    state.selected = state.entries.some(entry => entry.id === requested) ? requested : "lif";
    renderList();
    byId("search").addEventListener("input", event => { state.query = event.target.value; renderList(); });
    byId("status-filter").addEventListener("change", event => { state.status = event.target.value; renderList(); });
    byId("clear-filters").addEventListener("click", clearFilters);
    document.querySelectorAll("button[data-family]").forEach(button => button.addEventListener("click", () => setFamily(button.dataset.family)));
    document.querySelectorAll("a[data-family-shortcut]").forEach(a => a.addEventListener("click", () => { clearFilters(); setFamily(a.dataset.familyShortcut); }));
    document.querySelectorAll("button[data-select-model]").forEach(button => button.addEventListener("click", () => {
      clearFilters();
      setSelected(button.dataset.selectModel);
      byId("catalogue").scrollIntoView({block: "start"});
      byId("model-list").querySelector(`[data-entry="${button.dataset.selectModel}"]`)?.scrollIntoView({block: "nearest"});
    }));
  }
  start().catch(() => {
    renderAccess();
    byId("result-count").textContent = "Catalogue unavailable";
    byId("model-detail").replaceChildren(node("p", "notice", "The catalogue could not be displayed. The source repository and student quick-start guide remain available in the navigation."));
  });
})();
