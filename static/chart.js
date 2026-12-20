// Line charts with a pointer/arrow-key readout and the same numbers as a table.
for (const fig of document.querySelectorAll(".chart")) {
  const data = JSON.parse(fig.querySelector("script").textContent), d = fig.dataset;
  const series = JSON.parse(d.series), min = +d.min, max = +d.max, n = data.x.length;
  const add = (parent, tag, text, cls) => { const e = document.createElement(tag); e.textContent = text ?? ""; if (cls) e.className = cls; return parent.appendChild(e); };

  const legend = add(fig, "div", "", "legend");
  for (const s of series) add(legend, "span", s.name).style.setProperty("--c", s.color);
  const holder = add(fig, "div"), tip = add(fig, "div", "", "tip");
  tip.hidden = true;
  const details = add(fig, "details");
  add(details, "summary", "Show the numbers");
  const table = add(add(details, "div", "", "scroll"), "table", "", "num"), head = add(add(table, "thead"), "tr"), rows = add(table, "tbody");
  for (const h of ["Period", ...series.map(s => s.name)]) add(head, "th", h);
  data.x.forEach((x, i) => { const r = add(rows, "tr"); for (const v of [x, ...series.map(s => data[s.key][i])]) add(r, "td", v); });

  let at = n - 1;
  function draw() {
    const W = fig.clientWidth, H = W < 600 ? 300 : 420, L = 40, B = 28, T = 8, R = 8;
    const X = i => L + i * (W - L - R) / (n - 1), Y = v => T + (max - v) * (H - T - B) / (max - min);
    let g = "";
    for (let v = min; v <= max; v += +d.step) g += `<line x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}" stroke="#e7e7e7"/><text x="0" y="${Y(v) + 4}">${v}</text>`;
    const ticks = W < 600 ? 3 : +d.ticks;
    for (let t = 0; t < ticks; t++) { const i = Math.round(t * (n - 1) / (ticks - 1)); g += `<text x="${X(i)}" y="${H - 6}" text-anchor="${t ? t === ticks - 1 ? "end" : "middle" : "start"}">${data.x[i]}</text>`; }
    for (const s of series) g += `<polyline fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round" points="${data[s.key].map((v, i) => X(i) + "," + Y(v)).join(" ")}"/>`;
    holder.innerHTML = `<svg viewBox="0 0 ${W} ${H}" height="${H}" tabindex="0" role="img" aria-label="${d.title}. The numbers are in the table below.">${g}<line class="x" y1="${T}" y2="${H - B}" stroke="#191919" visibility="hidden"/></svg>`;
    const svg = holder.firstChild, cross = svg.querySelector(".x");
    const show = i => {
      at = Math.max(0, Math.min(n - 1, i));
      cross.setAttribute("x1", X(at)); cross.setAttribute("x2", X(at)); cross.setAttribute("visibility", "visible");
      tip.replaceChildren(); add(tip, "strong", data.x[at]);
      for (const s of series) { add(tip, "br"); add(tip, "span", `${s.name}: ${data[s.key][at]}${d.unit}`).style.setProperty("--c", s.color); }
      tip.hidden = false;
      tip.style.left = Math.max(0, Math.min(W - tip.offsetWidth, X(at) + (X(at) > W / 2 ? -tip.offsetWidth - 12 : 12))) + "px";
    };
    const hide = () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); };
    svg.onpointermove = svg.onpointerdown = e => show(Math.round((e.clientX - svg.getBoundingClientRect().left - L) / ((W - L - R) / (n - 1))));
    svg.onpointerleave = svg.onblur = hide;
    svg.onkeydown = e => { const step = { ArrowLeft: -1, ArrowRight: 1 }[e.key]; if (step) { e.preventDefault(); show(at + step); } };
  }
  let width = 0;
  new ResizeObserver(() => { if (fig.clientWidth !== width) { width = fig.clientWidth; draw(); } }).observe(fig);
}
