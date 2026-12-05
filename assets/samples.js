document.addEventListener("DOMContentLoaded", () => {
  const cell = (t, v) => `<${t}>${v}</${t}>`;
  const render = (table, d) => {
    table.innerHTML =
      "<thead><tr>" + d.columns.map((c) => cell("th", c)).join("") + "</tr></thead>" +
      "<tbody>" + d.rows.map((r) => "<tr>" + r.map((v) => cell("td", v)).join("") + "</tr>").join("") + "</tbody>";
  };

  fetch("data/sample_tables.json")
    .then((r) => r.json())
    .then((d) => {
      render(document.getElementById("sample-raw"), d.raw);
      render(document.getElementById("sample-cleaned"), d.cleaned);
    })
    .catch((err) => console.error("Failed to load sample tables", err));

  for (const file of ["data/milestone2/sample_tables.json", "data/milestone3/sample_tables.json", "data/milestone4/sample_tables.json", "data/milestone5/sample_tables.json"]) {
    fetch(file)
      .then((r) => r.json())
      .then((d) => {
        for (const key of Object.keys(d)) {
          const table = document.getElementById("sample-" + key.replace("_", "-"));
          if (table) render(table, d[key]);
        }
      })
      .catch((err) => console.error("Failed to load " + file, err));
  }
});
