/* Render the paper tables (data/tables.js) into every [data-table] element. */
(function () {
  "use strict";
  const { el } = window.CP.ui;
  const LEAD_COLUMNS = { grid_main: 3, ablation_main: 3 };

  function renderTable(name, table) {
    const head = el("thead");
    const body = el("tbody");
    for (const row of table.rows) {
      const classes = [row.rule ? "rule" : "", row.group ? "group" : ""].join(" ").trim();
      const tr = el("tr", { class: classes || null });
      for (const cell of row.cells) {
        tr.append(
          el(row.head ? "th" : "td", {
            html: cell.html,
            colspan: cell.span > 1 ? cell.span : null,
            class: cell.cls.join(" ") || null,
          })
        );
      }
      (row.head ? head : body).append(tr);
    }
    return el("table", { class: "res" + (LEAD_COLUMNS[name] ? " lead3" : "") }, head, body);
  }

  for (const host of document.querySelectorAll("[data-table]")) {
    const name = host.dataset.table;
    const table = window.CP.tables && window.CP.tables[name];
    if (!table) {
      host.textContent = "Table data is missing: " + name;
      continue;
    }
    host.append(renderTable(name, table));
  }
})();
