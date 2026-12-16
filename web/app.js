/* Forest Loss Atlas — static dashboard (no build step).
 * Data contract (web/data/): history.json, risk.json (scripts/build_web_data.py), metrics.json (deforest.evaluate).
 */

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const fmt = new Intl.NumberFormat("en-US");
const compact = (v) => (Math.abs(v) >= 10000 ? new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 }).format(v) : fmt.format(Math.round(v)));
const pct = (v, d) => {
  if (v == null || Number.isNaN(v)) return "—";
  const digits = d ?? (Math.abs(v) < 0.01 ? 2 : Math.abs(v) < 0.1 ? 1 : 0);
  return `${(v * 100).toFixed(digits)}%`;
};
const num = (v, d = 3) => (v == null || Number.isNaN(v) ? "—" : v.toFixed(d));

const STYLE = {
  light: "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
  dark: "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
};
const MAP_TABS = ["history", "risk"];

// Basemaps. "map" follows the light/dark theme; the raster ones are theme-independent.
const ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services";
const esriTiles = (name) => `${ESRI}/${name}/MapServer/tile/{z}/{y}/{x}`;
function rasterStyle(tiles, attribution, labels) {
  const style = {
    version: 8,
    sources: { base: { type: "raster", tiles: [tiles], tileSize: 256, maxzoom: 19, attribution } },
    layers: [{ id: "base", type: "raster", source: "base" }],
  };
  if (labels) {
    style.sources.labels = { type: "raster", tiles: [labels], tileSize: 256, maxzoom: 19 };
    style.layers.push({ id: "labels", type: "raster", source: "labels" });
  }
  return style;
}
const BASEMAPS = {
  map: { label: "Map", style: () => STYLE[currentTheme()] },
  satellite: {
    label: "Satellite",
    style: () => rasterStyle(esriTiles("World_Imagery"), "Imagery © Esri, Maxar, Earthstar Geographics", esriTiles("Reference/World_Boundaries_and_Places")),
  },
  terrain: { label: "Terrain", style: () => rasterStyle(esriTiles("World_Topo_Map"), "© Esri, HERE, Garmin, USGS, NGA, © OpenStreetMap contributors") },
};
const stored = (k, fallback) => { try { return localStorage.getItem(k) ?? fallback; } catch (e) { return fallback; } };
const store = (k, v) => { try { localStorage.setItem(k, v); } catch (e) {} };

const state = {
  tab: "history",
  data: {},
  yearFrom: 2001,
  yearTo: 2023,
  horizon: 1,
  polygon: null,
  drawing: false,
  vertices: [],
  mapTab: "history",
  basemap: BASEMAPS[stored("basemap")] ? stored("basemap") : "map",
  opacity: Math.min(1, Math.max(0, +stored("overlayOpacity", 0.78) || 0.78)),
};

/* ---------------------------------------------------------------- theme */
function currentTheme() {
  const t = document.documentElement.dataset.theme;
  if (t) return t;
  return matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}
$("#theme-toggle").addEventListener("click", () => {
  const next = currentTheme() === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem("theme", next); } catch (e) {}
  onThemeChange();
});
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
  if (!document.documentElement.dataset.theme) onThemeChange();
});
function onThemeChange() {
  if (state.basemap === "map") map.setStyle(BASEMAPS.map.style(), { diff: false });
  setAttribTone();
  renderPanel();
}
// Attribution text: dark only on the light flat map, light everywhere else (dark map, satellite, terrain).
function setAttribTone() {
  $(".map-wrap").dataset.attrib = state.basemap === "map" && currentTheme() === "light" ? "dark" : "light";
}
// Map ramp follows how bright the basemap is, so high-loss cells always contrast with what is under them:
// dark ramp (light = high) on dark basemaps and satellite, light ramp (dark = high) on light basemaps and terrain.
const RAMPS = {
  light: ["#fde3d4", "#f9bf9c", "#f39566", "#eb6834", "#c84f1d", "#973912", "#66260b"],
  dark: ["#4a1f0a", "#7a3312", "#a8461a", "#d95926", "#ee8550", "#f6ad85", "#fcd8c2"],
};
const basemapTone = () => (state.basemap === "terrain" ? "light" : state.basemap === "satellite" ? "dark" : currentTheme());
const seqColors = () => RAMPS[basemapTone()];

/* ---------------------------------------------------------------- map */
const map = new maplibregl.Map({
  container: "map",
  style: BASEMAPS[state.basemap].style(),
  bounds: [[-122.8, 48.9], [-113.5, 54.5]],
  fitBoundsOptions: { padding: 30 },
  attributionControl: { compact: true },
});
map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "top-right");
map.addControl(new maplibregl.ScaleControl({ unit: "metric" }), "bottom-right");

map.on("style.load", () => {
  map.addSource("cells", { type: "image", url: BLANK_PNG, coordinates: imageCorners(ROI, 1, 1, 0.04) });
  map.addSource("roi", { type: "geojson", data: roiFeature() });
  map.addSource("draw", { type: "geojson", data: emptyFC() });
  // keep place labels above the data: vector symbol layers, or the raster "labels" layer on satellite
  const firstSymbol = map.getStyle().layers.find((l) => l.type === "symbol" || l.id === "labels")?.id;
  map.addLayer({ id: "cells-img", type: "raster", source: "cells",
    paint: { "raster-opacity": state.opacity, "raster-resampling": "nearest", "raster-fade-duration": 0 } }, firstSymbol);
  map.addLayer({ id: "roi-line", type: "line", source: "roi", paint: { "line-color": css("--ink-2"), "line-width": 1, "line-dasharray": [3, 3] } });
  map.addLayer({ id: "draw-fill", type: "fill", source: "draw", filter: ["==", "$type", "Polygon"], paint: { "fill-color": css("--series-1"), "fill-opacity": 0.08 } });
  map.addLayer({ id: "draw-line", type: "line", source: "draw", filter: ["!=", "$type", "Point"], paint: { "line-color": css("--series-1"), "line-width": 2 } });
  map.addLayer({ id: "draw-pts", type: "circle", source: "draw", filter: ["==", "$type", "Point"], paint: { "circle-radius": 4, "circle-color": css("--series-1"), "circle-stroke-color": css("--surface"), "circle-stroke-width": 2 } });
  // new style: the placeholder image is loading now, so the real one queues behind it
  lastImage = BLANK_PNG; imageLoading = true; loadStarted = performance.now(); pendingImage = null;
  if (state.data.history || state.data.risk) updateMapLayer();
  renderDraw();
});

const emptyFC = () => ({ type: "FeatureCollection", features: [] });
let ROI = [-122.8, 48.9, -113.5, 54.5];
function roiFeature() {
  const [x0, y0, x1, y1] = ROI;
  return { type: "Feature", geometry: { type: "LineString", coordinates: [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]] } };
}
const cellCenter = (meta, ix, iy) => [meta.roi[0] + (ix + 0.5) * meta.res, meta.roi[1] + (iy + 0.5) * meta.res];

function quantileBreaks(values, n = 7) {
  const v = values.filter((x) => x > 0).sort((a, b) => a - b);
  if (!v.length) return [];
  const out = [];
  for (let i = 1; i < n; i++) out.push(v[Math.min(v.length - 1, Math.floor((i / n) * v.length))]);
  return [...new Set(out)];
}
const hIndex = () => state.data.risk.horizons.indexOf(state.horizon);

/* ---------------------------------------------------------------- cell raster
 * The cells are a regular lon/lat grid, so they are painted into a small image (one column per cell,
 * several rows per cell) shown as a raster layer. Changing years, horizon or tab redraws that image in a
 * few milliseconds; the map never re-processes geometry, so nothing queues up while a slider is dragged. */
const BLANK_PNG = (() => { const c = document.createElement("canvas"); c.width = c.height = 1; return c.toDataURL(); })();
const ROWS_PER_CELL = 4;   // rows are spaced evenly in Web Mercator, so latitude lines stay straight
const mercY = (lat) => Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI) / 360));
const latOf = (y) => (Math.atan(Math.sinh(y)) * 180) / Math.PI;

function gridOf(meta) {
  if (meta._grid) return meta._grid;
  const [x0, y0, x1, y1] = meta.roi, r = meta.res;
  let nx = Math.ceil((x1 - x0) / r - 1e-9), ny = Math.ceil((y1 - y0) / r - 1e-9);
  for (const c of meta.cells) { nx = Math.max(nx, c[0] + 1); ny = Math.max(ny, c[1] + 1); }
  const index = new Int32Array(nx * ny).fill(-1);   // (ix, iy) → row in meta.cells
  meta.cells.forEach((c, k) => { index[c[1] * nx + c[0]] = k; });
  return (meta._grid = { nx, ny, index });
}
function imageCorners(roi, nx, ny, res) {
  const x0 = roi[0], y0 = roi[1], x1 = x0 + nx * res, y1 = y0 + ny * res;
  return [[x0, y1], [x1, y1], [x1, y0], [x0, y0]];
}
function cellAt(meta, lngLat) {
  const { nx, ny, index } = gridOf(meta);
  const ix = Math.floor((lngLat.lng - meta.roi[0]) / meta.res), iy = Math.floor((lngLat.lat - meta.roi[1]) / meta.res);
  if (ix < 0 || iy < 0 || ix >= nx || iy >= ny) return null;
  const k = index[iy * nx + ix];
  return k < 0 ? null : meta.cells[k];
}
const hexRGB = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));

const yearIdx = () => [state.yearFrom - state.data.history.years[0], state.yearTo - state.data.history.years[0]];
function histValue(cell) {
  const [i0, i1] = yearIdx(), counts = cell[2];
  let v = 0;
  for (let i = i0; i <= i1; i++) v += counts[i];
  return v;
}
const riskValue = (cell) => cell[3 + hIndex()];

function layerModel() {
  const { history, risk } = state.data;
  if (state.mapTab === "risk" && risk) {
    // classes as multiples of the regional mean, so the map reads "how much riskier than average"
    const mean = risk.mean_p[String(state.horizon)];
    const breaks = [0.5, 1, 2, 4, 8, 16].map((m) => m * mean);
    return { meta: risk, value: riskValue, breaks, fmt: (x) => pct(x), title: `Probability of loss, ${risk.labels[String(state.horizon)]}`, legendNote: `regional mean ${pct(mean)}` };
  }
  if (!history) return null;
  const sums = history.cells.map(histValue);
  if (state.yearFrom === state.yearTo) {
    // single years share one scale (pooled over all years), so stepping through years is comparable
    return { meta: history, value: histValue, values: sums, breaks: singleYearBreaks(history), fmt: compact, title: `Loss pixels per cell, ${state.yearFrom} (same scale for every year)` };
  }
  return { meta: history, value: histValue, values: sums, breaks: quantileBreaks(sums), fmt: compact, title: `Loss pixels per cell, ${state.yearFrom}–${state.yearTo} (quantile classes)` };
}

function singleYearBreaks(h) {
  if (!h._yearBreaks) {
    const all = [];
    for (const [, , counts] of h.cells) for (const c of counts) if (c > 0) all.push(c);
    h._yearBreaks = quantileBreaks(all);
  }
  return h._yearBreaks;
}

let currentModel = null, lastImage = null;
const canvas = document.createElement("canvas");
function updateMapLayer() {
  const src = map.getSource("cells");
  if (!src) return;
  currentModel = layerModel();
  if (!currentModel) return;
  const { meta, value, breaks } = currentModel;
  const { nx, ny } = gridOf(meta);
  const colors = seqColors().map(hexRGB);

  // colour per cell (RGBA), then stretch rows to Web Mercator spacing
  const cellRGBA = new Uint8ClampedArray(nx * ny * 4);
  const vals = currentModel.values;
  meta.cells.forEach((c, k) => {
    const v = vals ? vals[k] : value(c);
    if (!(v > 0)) return;
    let ci = 0;
    while (ci < breaks.length && v >= breaks[ci]) ci++;
    const [r, g, b] = colors[Math.min(ci, colors.length - 1)], o = (c[1] * nx + c[0]) * 4;
    cellRGBA[o] = r; cellRGBA[o + 1] = g; cellRGBA[o + 2] = b; cellRGBA[o + 3] = 255;
  });
  const H = ny * ROWS_PER_CELL, yTop = mercY(meta.roi[1] + ny * meta.res), yBot = mercY(meta.roi[1]);
  canvas.width = nx; canvas.height = H;
  const ctx = canvas.getContext("2d"), img = ctx.createImageData(nx, H), rowBytes = nx * 4;
  for (let row = 0; row < H; row++) {
    const lat = latOf(yTop - ((row + 0.5) / H) * (yTop - yBot));
    const iy = Math.min(ny - 1, Math.max(0, Math.floor((lat - meta.roi[1]) / meta.res)));
    img.data.set(cellRGBA.subarray(iy * rowBytes, (iy + 1) * rowBytes), row * rowBytes);
  }
  ctx.putImageData(img, 0, 0);
  pushImage(canvas.toDataURL(), imageCorners(meta.roi, nx, ny, meta.res));
  renderLegend();
}

// One image load at a time: while one is in flight only the newest pending image is kept, so fast
// slider drags never pile up (or abort) loads.
let imageLoading = false, pendingImage = null, loadStarted = 0;
function pushImage(url, coordinates) {
  if (url === lastImage) { pendingImage = null; return; }
  // (a load that never reports back is given up on after 2 s, so the map can't get stuck)
  if (imageLoading && performance.now() - loadStarted < 2000) { pendingImage = { url, coordinates }; return; }
  const src = map.getSource("cells");
  if (!src) return;
  imageLoading = true; lastImage = url; loadStarted = performance.now();
  src.updateImage({ url, coordinates });
}
map.on("sourcedata", (e) => {
  if (e.sourceId !== "cells" || !imageLoading || !map.getSource("cells")?.loaded()) return;
  imageLoading = false;
  if (pendingImage) { const { url, coordinates } = pendingImage; pendingImage = null; pushImage(url, coordinates); }
});

function renderLegend() {
  if (!currentModel) return;
  const el = $(state.mapTab === "risk" ? "#risk-legend" : "#history-legend");
  const { breaks, fmt: f, title, legendNote } = currentModel;
  const colors = seqColors().slice(0, breaks.length + 1);
  el.innerHTML = `<div class="title">${title}</div>
    <div class="ramp">${colors.map((c) => `<span style="background:${c}"></span>`).join("")}</div>
    <div class="ticks"><span>lower</span>${breaks.filter((_, i) => i % 2 === 1).map((b) => `<span>${f(b)}</span>`).join("")}<span>higher</span></div>
    ${legendNote ? `<div class="legend-note">${legendNote}</div>` : ""}`;
}

/* map hover: look the cell up from the pointer position */
const mapTip = $("#map-tip");
map.on("mousemove", (e) => {
  const m = currentModel;
  const cell = !state.drawing && m && state.tab !== "about" ? cellAt(m.meta, e.lngLat) : null;
  const v = cell ? m.value(cell) : 0;
  if (!(v > 0)) { mapTip.hidden = true; return; }
  mapTip.innerHTML = m.meta === state.data.risk
    ? `<div class="t-label">${state.data.risk.labels[String(state.horizon)]} · ${cell[2]} grid points</div><strong>${pct(v)}</strong> probability of loss`
    : `<div class="t-label">${state.yearFrom}–${state.yearTo}</div><strong>${fmt.format(Math.round(v))}</strong> loss pixels`;
  placeTip(mapTip, e.originalEvent.clientX, e.originalEvent.clientY);
});
map.getCanvasContainer().addEventListener("mouseleave", () => { mapTip.hidden = true; });

function placeTip(tip, x, y) {
  tip.hidden = false;
  const r = tip.getBoundingClientRect();
  let left = x + 14, top = y + 14;
  if (left + r.width > innerWidth - 8) left = x - r.width - 14;
  if (top + r.height > innerHeight - 8) top = y - r.height - 14;
  tip.style.left = `${Math.max(8, left)}px`;
  tip.style.top = `${Math.max(8, top)}px`;
}

/* ---------------------------------------------------------------- drawing */
const drawBtn = $("#draw-btn"), clearBtn = $("#clear-btn");
drawBtn.addEventListener("click", () => (state.drawing ? cancelDraw() : startDraw()));
clearBtn.addEventListener("click", () => { state.polygon = null; clearBtn.hidden = true; renderDraw(); renderPanel(); });
addEventListener("keydown", (e) => { if (e.key === "Escape" && state.drawing) cancelDraw(); });

function startDraw() {
  state.drawing = true; state.vertices = [];
  map.doubleClickZoom.disable();
  map.getCanvas().style.cursor = "crosshair";
  drawBtn.textContent = "Cancel"; drawBtn.classList.remove("primary");
  $("#draw-hint").hidden = false;
}
function cancelDraw() {
  state.drawing = false; state.vertices = [];
  map.doubleClickZoom.enable();
  map.getCanvas().style.cursor = "";
  drawBtn.textContent = "Draw area"; drawBtn.classList.add("primary");
  $("#draw-hint").hidden = true;
  renderDraw();
}
function finishDraw() {
  if (state.vertices.length >= 3) { state.polygon = [...state.vertices, state.vertices[0]]; clearBtn.hidden = false; }
  cancelDraw();
  renderPanel();
}
map.on("click", (e) => {
  if (!state.drawing) return;
  const v = state.vertices;
  if (v.length >= 3) {
    const first = map.project(v[0]);
    if (Math.hypot(first.x - e.point.x, first.y - e.point.y) < 10) return finishDraw();
  }
  v.push([e.lngLat.lng, e.lngLat.lat]);
  renderDraw();
});
map.on("dblclick", (e) => { if (state.drawing) { e.preventDefault(); finishDraw(); } });
map.on("mousemove", (e) => { if (state.drawing && state.vertices.length) renderDraw([e.lngLat.lng, e.lngLat.lat]); });

function renderDraw(cursor) {
  const src = map.getSource("draw");
  if (!src) return;
  const feats = [];
  if (state.drawing) {
    const pts = cursor ? [...state.vertices, cursor] : state.vertices;
    if (pts.length > 1) feats.push({ type: "Feature", geometry: { type: "LineString", coordinates: pts } });
    state.vertices.forEach((c) => feats.push({ type: "Feature", geometry: { type: "Point", coordinates: c } }));
  } else if (state.polygon) {
    feats.push({ type: "Feature", geometry: { type: "Polygon", coordinates: [state.polygon] } });
  }
  src.setData({ type: "FeatureCollection", features: feats });
}
function pointInRing([x, y], ring) {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i], [xj, yj] = ring[j];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}
const inSelection = (meta, ix, iy) => !state.polygon || pointInRing(cellCenter(meta, ix, iy), state.polygon);

/* ---------------------------------------------------------------- charts */
const chartTip = $("#chart-tip");
const svgNS = "http://www.w3.org/2000/svg";
function el(tag, attrs = {}, parent) {
  const n = document.createElementNS(svgNS, tag);
  for (const k in attrs) n.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(n);
  return n;
}
function niceTicks(max, count = 4) {
  if (!(max > 0)) return [0, 1];
  const raw = max / count, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw);
  const ticks = [];
  for (let v = 0; v <= max + step * 0.001; v += step) ticks.push(+v.toFixed(10));
  if (ticks[ticks.length - 1] < max) ticks.push(+(ticks[ticks.length - 1] + step).toFixed(10));
  return ticks;
}
function hover(node, html) {
  node.addEventListener("mousemove", (e) => { chartTip.innerHTML = html(); placeTip(chartTip, e.clientX, e.clientY); });
  node.addEventListener("mouseleave", () => (chartTip.hidden = true));
}

function barChart(container, { labels, values, highlight, yFmt, tipFmt, onPick }) {
  container.innerHTML = "";
  const W = Math.max(280, container.clientWidth), H = 190;
  const m = { t: 10, r: 6, b: 22, l: 40 };
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  const ticks = niceTicks(Math.max(...values, 1));
  const ymax = ticks[ticks.length - 1];
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Annual loss column chart" }, container);
  ticks.forEach((t) => {
    const y = m.t + ih - (t / ymax) * ih;
    el("line", { class: t === 0 ? "baseline" : "gridline", x1: m.l, x2: W - m.r, y1: y, y2: y }, svg);
    el("text", { x: m.l - 6, y: y + 3.5, "text-anchor": "end" }, svg).textContent = yFmt(t);
  });
  const band = iw / values.length, bw = Math.min(24, band - 2);
  values.forEach((v, i) => {
    const x = m.l + i * band + (band - bw) / 2;
    const h = (v / ymax) * ih, y = m.t + ih - h, r = Math.min(4, h, bw / 2);
    const col = el("g", { class: onPick ? "col pickable" : "col" }, svg);
    if (h > 0) el("path", { class: "bar", d: `M${x},${m.t + ih}V${y + r}Q${x},${y} ${x + r},${y}H${x + bw - r}Q${x + bw},${y} ${x + bw},${y + r}V${m.t + ih}Z`, style: highlight(i) ? "" : `fill:${css("--baseline")}` }, col);
    if (i % Math.ceil(values.length / 8) === 0 || i === values.length - 1)
      el("text", { x: m.l + i * band + band / 2, y: H - 6, "text-anchor": "middle" }, svg).textContent = labels[i];
    // hit area covers the whole column (and the axis label below it), so short bars are easy to click
    const hit = el("rect", { class: "hit", x: m.l + i * band, y: m.t, width: band, height: ih + m.b, fill: "transparent" }, col);
    hover(hit, () => tipFmt(i));
    if (onPick) hit.addEventListener("click", (e) => onPick(i, e.shiftKey));
  });
}

/* horizontal bars: rows [{label, value, accent, note}] — one measure, values labelled at the bar end */
function hbars(rows, { max, fmtv, tip }) {
  const mx = max ?? Math.max(...rows.map((r) => r.value)) * 1.05;
  return `<div class="hbars">${rows.map((r, i) => `
    <div class="hb-row" data-i="${i}">
      <span class="hb-label">${r.label}</span>
      <span class="hb-track"><span class="hb-bar ${r.accent ? "accent" : ""}" style="width:${Math.max(0.5, (r.value / mx) * 100)}%"></span></span>
      <span class="hb-val">${fmtv(r.value)}</span>
    </div>`).join("")}</div>`;
}
function bindHbarTips(container, rows, tip) {
  $$(".hb-row", container).forEach((row) => hover(row, () => tip(rows[+row.dataset.i])));
}

function calibrationChart(container, bins) {
  container.innerHTML = "";
  const W = Math.max(260, container.clientWidth), H = 220, m = { t: 10, r: 10, b: 30, l: 44 };
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  const mx = niceTicks(Math.max(...bins.map((b) => Math.max(b.pred, b.obs))) * 1.05);
  const top = mx[mx.length - 1];
  const X = (v) => m.l + (v / top) * iw, Y = (v) => m.t + ih - (v / top) * ih;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Calibration: predicted vs observed loss rate" }, container);
  mx.forEach((t) => {
    el("line", { class: t === 0 ? "baseline" : "gridline", x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t) }, svg);
    el("text", { x: m.l - 6, y: Y(t) + 3.5, "text-anchor": "end" }, svg).textContent = pct(t);
    el("text", { x: X(t), y: H - 14, "text-anchor": "middle" }, svg).textContent = pct(t);
  });
  el("text", { x: m.l + iw / 2, y: H - 1, "text-anchor": "middle" }, svg).textContent = "predicted";
  el("line", { class: "diag", x1: X(0), y1: Y(0), x2: X(top), y2: Y(top) }, svg);
  bins.forEach((b) => {
    const c = el("circle", { class: "cal-dot", cx: X(b.pred), cy: Y(b.obs), r: 5 }, svg);
    hover(c, () => `<div class="t-label">${pct(b.share, 0)} of forest</div>predicted <strong>${pct(b.pred)}</strong> · observed <strong>${pct(b.obs)}</strong>`);
  });
}

function table(head, rows) {
  return `<table><thead><tr>${head.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>${rows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
}
$$("[data-table-toggle]").forEach((b) =>
  b.addEventListener("click", () => {
    const t = $(`#${b.dataset.tableToggle}`);
    t.hidden = !t.hidden;
    b.textContent = t.hidden ? "Show table" : "Hide table";
  })
);
const tile = (label, value, note = "") => `<div class="tile"><div class="label">${label}</div><div class="value">${value}</div>${note ? `<div class="note">${note}</div>` : ""}</div>`;

function segmented(container, items, selected, onPick) {
  container.innerHTML = items.map(([v, label]) => `<button role="radio" aria-checked="${v === selected}" data-v="${v}">${label}</button>`).join("");
  const val = (v) => (v !== "" && !Number.isNaN(+v) ? +v : v);
  $$("button", container).forEach((b) => b.addEventListener("click", () => onPick(val(b.dataset.v))));
}

/* ---------------------------------------------------------------- panels */
function renderHistoryPanel() {
  const h = state.data.history;
  if (!h) { $("#history-tiles").innerHTML = `<p class="lede">history.json not found.</p>`; return; }
  let series = h.totals, cellsIn = h.cells.length;
  if (state.polygon) {
    series = h.years.map(() => 0); cellsIn = 0;
    for (const [ix, iy, counts] of h.cells) if (inSelection(h, ix, iy)) { cellsIn++; counts.forEach((c, i) => (series[i] += c)); }
  }
  const i0 = state.yearFrom - h.years[0], i1 = state.yearTo - h.years[0];
  const inRange = series.slice(i0, i1 + 1);
  const total = inRange.reduce((a, b) => a + b, 0);
  const peakIdx = inRange.indexOf(Math.max(...inRange));
  const n = Math.min(5, Math.floor(inRange.length / 2));
  const early = n ? inRange.slice(0, n).reduce((a, b) => a + b, 0) / n : 0;
  const late = n ? inRange.slice(-n).reduce((a, b) => a + b, 0) / n : 0;
  const change = early > 0 ? (late - early) / early : null;
  if (i0 === i1) {
    // one year (e.g. during playback): compare it with the other years instead of a peak/trend
    const avg = series.reduce((a, b) => a + b, 0) / series.length;
    const rank = series.filter((v) => v > series[i0]).length + 1;
    $("#history-tiles").innerHTML =
      tile("Loss pixels", compact(total), String(state.yearFrom)) +
      tile("vs. average year", avg > 0 ? `${total >= avg ? "+" : ""}${pct(total / avg - 1, 0)}` : "—", `${h.years[0]}–${h.years.at(-1)} mean`) +
      tile("Rank", `#${rank}`, `of ${series.length} years, by loss`);
  } else $("#history-tiles").innerHTML =
    tile("Loss pixels", compact(total), `${state.yearFrom}–${state.yearTo}`) +
    tile("Peak year", total ? h.years[i0 + peakIdx] : "—", total ? `${compact(inRange[peakIdx])} pixels` : "") +
    tile(n ? `Last ${n} vs first ${n} yrs` : "Change", change == null ? "—" : `${change > 0 ? "+" : ""}${pct(change, 0)}`, "mean per year");
  $("#history-chart-title").textContent = `Annual loss — ${state.polygon ? `drawn area (${cellsIn} cells)` : "whole region"}`;
  barChart($("#history-chart"), {
    labels: h.years.map(String), values: series, highlight: (i) => i >= i0 && i <= i1, yFmt: compact,
    tipFmt: (i) => `<div class="t-label">${h.years[i]}</div><strong>${fmt.format(series[i])}</strong> loss pixels`,
    onPick: (i, extend) => {
      const y = h.years[i], { yearFrom: a, yearTo: b } = state;
      if (extend) setYearRange(Math.min(a, y), Math.max(b, y));                       // shift: grow the range to this year
      else if (a === y && b === y) setYearRange(h.years[0], h.years.at(-1));          // same year again: back to all years
      else setYearRange(y, y);
    },
  });
  $("#history-table").innerHTML = table(["Year", "Loss pixels"], h.years.map((y, i) => [y, fmt.format(series[i])]));
}

function renderRiskPanel() {
  const r = state.data.risk;
  if (!r) { $("#risk-tiles").innerHTML = `<p class="lede">risk.json not found — run the pipeline.</p>`; return; }
  $$("[data-base-year]").forEach((e) => (e.textContent = r.base_year));
  segmented($("#risk-horizons"), r.horizons.map((h) => [h, r.labels[String(h)]]), state.horizon, (h) => { state.horizon = h; updateMapLayer(); renderPanel(); });
  const hi = hIndex(), mean = r.mean_p[String(state.horizon)];
  let pts = 0, expected = 0, high = 0;
  for (const c of r.cells) {
    if (!inSelection(r, c[0], c[1])) continue;
    const p = c[3 + hi];
    pts += c[2]; expected += c[2] * p * r.km2_per_point;
    if (p >= 4 * mean) high += c[2];
  }
  const scope = state.polygon ? "drawn area" : "whole region";
  $("#risk-tiles").innerHTML =
    tile("Expected loss", `${compact(expected)} km²`, `${scope}, ${r.labels[String(state.horizon)]}`) +
    tile("Mean probability", pct(pts ? expected / (pts * r.km2_per_point) : 0), `forest at end of ${r.base_year}`) +
    tile("High-risk forest", pct(pts ? high / pts : 0, 1), `cells ≥ 4× regional mean`);
  const m = state.data.metrics?.horizons?.find((x) => x.h === state.horizon)?.test;
  $("#risk-note").innerHTML = m
    ? `<span class="status-icon" aria-hidden="true">i</span><div>On held-out areas and years (${m.years[0]}–${m.years[1]}), the top 10% of forest by this score contained <strong>${pct(m.models.xgboost.top_k["0.1"]?.recall, 0)}</strong> of the loss that followed. Random targeting would capture 10%. Details are in the Models tab.</div>`
    : `<span class="status-icon" aria-hidden="true">i</span><div>No evaluation metrics loaded.</div>`;
}

const MODEL_LABEL = { xgboost: "XGBoost", logistic: "Logistic baseline", distance: "Distance to recent loss", prevalence: "Random (base rate)" };

function renderModels() {
  const M = state.data.metrics;
  const body = $("#model-body");
  if (!M || M.schema !== 2) { body.innerHTML = `<p class="lede">No metrics.json (schema 2) found — run <code>python -m deforest.evaluate</code>.</p>`; return; }
  $("#models-lede").innerHTML = `${M.target}. ${M.weighting}`;
  const hs = M.horizons.map((h) => h.h);
  if (!hs.includes(state.horizon)) state.horizon = hs[0];
  segmented($("#model-horizons"), M.horizons.map((h) => [h.h, h.label]), state.horizon, (h) => { state.horizon = h; if (state.mapTab === "risk") updateMapLayer(); renderModels(); });
  const H = M.horizons.find((h) => h.h === state.horizon);
  const t = H.test;
  if (!t) { body.innerHTML = `<p class="lede">No test data for this horizon.</p>`; return; }
  const X = t.models.xgboost;
  const prRows = ["xgboost", "logistic", "distance", "prevalence"].map((k) => ({ key: k, label: MODEL_LABEL[k], value: t.models[k].pr_auc, accent: k === "xgboost" }));
  const ks = Object.keys(X.top_k);
  const temporal = H.test_temporal?.models?.xgboost?.pr_auc;

  body.innerHTML = `
    <div class="tiles">
      ${tile("PR-AUC", num(X.pr_auc), `${(X.pr_auc / t.prevalence).toFixed(1)}× random`)}
      ${tile("Loss caught in top 10%", pct(X.top_k["0.1"]?.recall, 0), "of forest area flagged")}
      ${tile("Base rate", pct(t.prevalence), `${fmt.format(t.positives)} loss events in test`)}
    </div>

    <figure class="chart-card">
      <figcaption><span class="chart-title">PR-AUC on held-out blocks, ${t.years[0]}–${t.years[1]}</span></figcaption>
      <div id="pr-bars">${hbars(prRows, { fmtv: (v) => num(v) })}</div>
      <p class="fig-note">Precision–recall area: higher is better. Random ranking scores the base rate.</p>
    </figure>

    <figure class="chart-card">
      <figcaption><span class="chart-title">Targeting the highest-risk forest</span></figcaption>
      <div class="table-wrap">${table(
        ["Area flagged", "Precision", "Recall", "Lift", "Recall (distance)"],
        ks.map((k) => [pct(+k, 0), pct(X.top_k[k].precision), pct(X.top_k[k].recall, 0), `${X.top_k[k].lift.toFixed(1)}×`, pct(t.models.distance.top_k[k].recall, 0)])
      )}</div>
    </figure>

    <figure class="chart-card">
      <figcaption><span class="chart-title">Calibration — predicted vs observed</span></figcaption>
      <div class="chart" id="cal-chart"></div>
      <p class="fig-note">Each dot is a tenth of the test forest. Dots on the diagonal mean the probabilities can be taken at face value. Brier score ${num(X.brier, 4)}.</p>
    </figure>

    <figure class="chart-card">
      <figcaption><span class="chart-title">By test year</span></figcaption>
      <div class="table-wrap">${table(["Year", "Base rate", "XGBoost PR-AUC", "Distance PR-AUC"], t.by_year.map((r) => [r.year, pct(r.prevalence), num(r.xgboost), num(r.distance)]))}</div>
    </figure>

    ${t.drivers && Object.keys(t.drivers).length ? `<figure class="chart-card">
      <figcaption><span class="chart-title">Fire vs other loss</span></figcaption>
      <div class="table-wrap">${table(["Driver", "Share of loss", "PR-AUC", "Recall @10%"], Object.entries(t.drivers).map(([k, d]) => [k === "fire" ? "Wildfire" : "Other (mostly harvest)", pct(d.share_of_loss, 0), num(d.pr_auc), pct(d["recall_at_0.1"], 0)]))}</div>
    </figure>` : ""}

    <figure class="chart-card">
      <figcaption><span class="chart-title">Leakage check</span></figcaption>
      <div class="table-wrap">${table(["Test rows", "XGBoost PR-AUC"], [["Held-out blocks (reported)", num(X.pr_auc)], ["Training blocks, later years", num(temporal)]])}</div>
      <p class="fig-note">A large gap would mean the model memorises places. The headline numbers always use the held-out blocks.</p>
    </figure>

    ${M.importance?.length ? `<figure class="chart-card">
      <figcaption><span class="chart-title">What the 1-year model relies on</span></figcaption>
      <div id="imp-bars">${hbars(M.importance.slice(0, 10).map((r) => ({ label: r.feature, value: r.gain, accent: true })), { fmtv: (v) => pct(v, 0) })}</div>
      <p class="fig-note">Share of total split gain.</p>
    </figure>` : ""}`;

  bindHbarTips($("#pr-bars"), prRows, (r) => `<div class="t-label">${r.label}</div>PR-AUC <strong>${num(r.value)}</strong> · ROC-AUC ${num(t.models[r.key].roc_auc)}`);
  calibrationChart($("#cal-chart"), t.calibration);
}

function renderPanel() {
  if (state.tab === "history") renderHistoryPanel();
  if (state.tab === "risk") renderRiskPanel();
  if (state.tab === "models") renderModels();
  renderLegend();
}

/* ---------------------------------------------------------------- basemap & overlay opacity */
function initMapControls() {
  const seg = $("#basemap-seg");
  const draw = () => segmented(seg, Object.entries(BASEMAPS).map(([k, b]) => [k, b.label]), state.basemap, (k) => {
    if (k === state.basemap) return;
    state.basemap = k; store("basemap", k); setAttribTone();
    map.setStyle(BASEMAPS[k].style(), { diff: false });
    draw();
  });
  draw();
  const slider = $("#overlay-opacity"), out = $("#overlay-out");
  const show = () => { out.textContent = `${Math.round(state.opacity * 100)}%`; };
  slider.value = Math.round(state.opacity * 100); show();
  slider.addEventListener("input", () => {
    state.opacity = slider.value / 100; show();
    if (map.getLayer("cells-img")) map.setPaintProperty("cells-img", "raster-opacity", state.opacity);
  });
  slider.addEventListener("change", () => store("overlayOpacity", state.opacity));
}
initMapControls();
setAttribTone();

/* ---------------------------------------------------------------- tabs & controls */
$$(".tabs button").forEach((b) =>
  b.addEventListener("click", () => {
    if (state.drawing) cancelDraw();
    if (b.dataset.tab !== "history") stopPlayback();
    state.tab = b.dataset.tab;
    $$(".tabs button").forEach((x) => x.setAttribute("aria-selected", String(x === b)));
    $$(".tab-panel").forEach((p) => (p.hidden = p.dataset.panel !== state.tab));
    if (MAP_TABS.includes(state.tab) && state.tab !== state.mapTab) { state.mapTab = state.tab; updateMapLayer(); }
    renderPanel();
  })
);

// Two overlapping range inputs form one dual-handle slider; presets jump to common ranges.
function initYearRange(years) {
  const lo = years[0], hi = years.at(-1);
  const from = $("#year-from"), to = $("#year-to");
  for (const el of [from, to]) { el.min = lo; el.max = hi; }
  from.value = state.yearFrom; to.value = state.yearTo;

  const frac = (y) => (y - lo) / (hi - lo);
  const ticks = years.filter((y) => y === lo || y === hi || (y % 5 === 0 && y - lo >= 3 && hi - y >= 3));
  $("#year-ticks").innerHTML = ticks.map((y) => `<span style="--f:${frac(y)}">${y}</span>`).join("");

  const presets = [
    ["all", "All years", lo, hi],
    ["10", "Last 10", Math.max(lo, hi - 9), hi],
    ["5", "Last 5", Math.max(lo, hi - 4), hi],
    ["1", String(hi), hi, hi],
  ];
  const presetBox = $("#year-presets");
  presetBox.innerHTML = presets.map(([k, label]) => `<button type="button" data-k="${k}" aria-pressed="false">${label}</button>`).join("");
  presetBox.addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    const [, , a, z] = presets.find((p) => p[0] === b.dataset.k);
    stopPlayback(); from.value = a; to.value = z; sync(); commit();
  });

  function sync() {
    let a = +from.value, b = +to.value;
    if (a > b) { if (document.activeElement === to) a = b; else b = a; from.value = a; to.value = b; }
    state.yearFrom = a; state.yearTo = b;
    $("#year-out").textContent = a === b ? String(a) : `${a} – ${b}`;
    const fill = $("#year-fill");
    fill.style.left = `${frac(a) * 100}%`; fill.style.right = `${(1 - frac(b)) * 100}%`;
    // when the handles meet, keep the one that can still move on top
    from.style.zIndex = a === b && a === hi ? 3 : 2;
    from.setAttribute("aria-valuetext", `from ${a}`); to.setAttribute("aria-valuetext", `to ${b}`);
    presetBox.querySelectorAll("button").forEach((btn) => {
      const p = presets.find((x) => x[0] === btn.dataset.k);
      btn.setAttribute("aria-pressed", String(p[2] === a && p[3] === b));
    });
  }
  // map + panel redraws are throttled to one per frame while dragging
  let pending = false;
  function commit() {
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => { pending = false; updateMapLayer(); renderHistoryPanel(); });
  }
  for (const el of [from, to]) el.addEventListener("input", () => { stopPlayback(); sync(); commit(); });

  /* playback: steps through the selected range one year at a time, then restores the range */
  const STEP_MS = 900;
  const playBtn = $("#play-btn"), playLabel = $("#play-label"), playStatus = $("#play-status");
  let play = null;   // { range: [a, b], year, orig: selection to restore, timer, paused }
  const show = (y) => { from.value = y; to.value = y; sync(); commit(); };
  function setButton(playing) {
    playBtn.setAttribute("aria-pressed", String(playing));
    playLabel.textContent = playing ? "Pause" : play ? "Resume" : "Play year by year";
  }
  function tick() {
    if (play.year > play.range[1]) {   // finished: hold the last year briefly, then restore the range
      const [a, b] = play.orig;
      play.timer = setTimeout(() => { stopPlayback(); from.value = a; to.value = b; sync(); commit(); }, STEP_MS);
      return;
    }
    show(play.year);
    playStatus.textContent = `${play.year - play.range[0] + 1} of ${play.range[1] - play.range[0] + 1}`;
    play.year++;
    play.timer = setTimeout(tick, STEP_MS);
  }
  playBtn.addEventListener("click", () => {
    if (play && !play.paused) { clearTimeout(play.timer); play.paused = true; setButton(false); return; }
    if (!play) {
      // a single selected year plays from that year to the end; a range plays within itself
      const a = state.yearFrom, b = state.yearTo === a ? hi : state.yearTo;
      play = { range: [a === b ? lo : a, b], year: a === b && a === hi ? lo : a, orig: [state.yearFrom, state.yearTo] };
    }
    play.paused = false; setButton(true); tick();
  });
  setYearRange = (a, b) => { stopPlayback(); from.value = a; to.value = b; sync(); commit(); };
  stopPlayback = () => {
    if (!play) return;
    clearTimeout(play.timer); play = null; playStatus.textContent = ""; setButton(false);
  };
  sync();
}
let stopPlayback = () => {};
let setYearRange = () => {};

let resizeTimer;
addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(renderPanel, 150); });

/* ---------------------------------------------------------------- boot */
const load = (name) => fetch(`data/${name}.json`).then((r) => (r.ok ? r.json() : null)).catch(() => null);
(async () => {
  const [history, risk, metrics] = await Promise.all([load("history"), load("risk"), load("metrics")]);
  state.data = { history, risk, metrics };
  const meta = history || risk;
  if (!meta) {
    $("#map-status").textContent = "No data found in web/data — run the pipeline, then serve web/ over HTTP.";
    return;
  }
  ROI = meta.roi;
  map.getSource("roi")?.setData(roiFeature());
  map.fitBounds([[ROI[0], ROI[1]], [ROI[2], ROI[3]]], { padding: 30, animate: false });
  $("#region-sub").textContent = `${meta.region ?? "Study region"} · tree-cover loss ${history ? `${history.years[0]}–${history.years.at(-1)}` : ""}${risk ? ` · risk ${risk.labels[String(risk.horizons.at(-1))]}` : ""}`;
  if (history) {
    state.yearFrom = history.years[0]; state.yearTo = history.years.at(-1);
    initYearRange(history.years);
  }
  if (risk) state.horizon = risk.horizons[0];
  $("#map-status").hidden = true;
  updateMapLayer();
  renderPanel();
})();
