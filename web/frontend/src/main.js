import "./style.css";
import { ensureGauge, showVerdict, startGraphics } from "./gfx.js";

const $ = (id) => document.getElementById(id);
const VERDICT_COLORS = {
  "Layak dibeli": "#45d687",
  "Layak, dengan catatan": "#a3d452",
  "Pertimbangkan dulu": "#f7b03d",
  "Tidak disarankan": "#f05c57",
  "Data terlalu sedikit": "#9aa0bd",
};
const VERDICT_SUB = {
  "Layak dibeli": "Mayoritas review terbaru merekomendasikan game ini.",
  "Layak, dengan catatan": "Umumnya disukai, tapi ada keluhan yang perlu dicek dulu.",
  "Pertimbangkan dulu": "Pendapat pemain terbelah. Lihat keluhannya sebelum beli.",
  "Tidak disarankan": "Sebagian besar review terbaru tidak merekomendasikan game ini.",
  "Data terlalu sedikit": "Review yang tersedia terlalu sedikit untuk disimpulkan.",
};
const STATUS_STEPS = [
  [0, "Mengambil review dari Steam…"],
  [4, "Model membaca review satu per satu…"],
  [14, "Mengelompokkan keluhan dan pujian…"],
  [26, "Menyusun alasan dan kutipan bukti…"],
  [45, "Masih bekerja, server gratis memang agak lambat…"],
];

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const pct = (x, d = 0) => (x == null ? "–" : `${(x * 100).toFixed(d)}%`);

// ---------- grafik ----------
startGraphics($("bg")).then((ok) => { if (!ok) document.body.classList.add("no-webgpu"); });

// ---------- form ----------
const form = $("form");
const input = $("game");
let busy = false;

document.querySelectorAll(".examples button").forEach((b) =>
  b.addEventListener("click", () => { input.value = b.dataset.game; form.requestSubmit(); }));

const params = new URLSearchParams(location.search);
if (params.get("game")) {
  input.value = params.get("game");
  if (params.get("n")) $("n").value = params.get("n");
  if (params.get("days")) $("days").value = params.get("days");
  queueMicrotask(() => form.requestSubmit());
}

form.addEventListener("submit", async (ev) => {
  ev.preventDefault();
  if (busy) return;
  const game = input.value.trim();
  if (!game) return;
  const n = $("n").value;
  const days = $("days").value;
  history.replaceState(null, "", `?game=${encodeURIComponent(game)}&n=${n}&days=${days}`);
  await run(game, n, days);
});

async function run(game, n, days) {
  busy = true;
  $("go").disabled = true;
  $("error").hidden = true;
  $("status").hidden = false;
  const t0 = performance.now();
  const timer = setInterval(() => {
    const s = (performance.now() - t0) / 1000;
    const step = STATUS_STEPS.filter(([at]) => s >= at).pop();
    $("status-title").textContent = step[1];
    $("status-sub").textContent = `${Math.floor(s)} detik · biasanya 20–60 detik di server gratis.`;
  }, 500);
  try {
    const res = await fetch(`/api/analyze?game=${encodeURIComponent(game)}&n=${n}&days=${days}`);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || `Server error (${res.status})`);
    render(data);
  } catch (err) {
    $("error").textContent = err.message || String(err);
    $("error").hidden = false;
  } finally {
    clearInterval(timer);
    $("status").hidden = true;
    $("go").disabled = false;
    busy = false;
  }
}

// ---------- render ----------
function render(d) {
  const o = d.overall;
  const color = VERDICT_COLORS[o.verdict] || "#8c92ff";
  document.documentElement.style.setProperty("--accent", color);
  document.documentElement.style.setProperty("--accent-soft", `${color}22`);
  document.documentElement.style.setProperty("--val", o.pred_rec_rate);

  renderGame(d.game, d.steam_summary);

  $("verdict").textContent = o.verdict;
  $("verdict-sub").textContent = VERDICT_SUB[o.verdict] || "";
  $("pct").textContent = pct(o.pred_rec_rate);
  $("margin").textContent = `± ${o.margin_pp.toFixed(0)} poin · dari ${o.n_reviews} review`;
  const s = d.steam_summary || {};
  const allTime = s.total_reviews ? (s.total_positive / s.total_reviews) : null;
  $("compare").innerHTML = `
    <dt>Prediksi model</dt><dd>${pct(o.pred_rec_rate)} merekomendasikan</dd>
    <dt>Label asli di sampel ini</dt><dd>${pct(d.steam_label_rate)}</dd>
    <dt>Skor Steam all-time</dt><dd>${esc(s.review_score_desc || "–")}${allTime != null ? ` · ${pct(allTime)} dari ${Number(s.total_reviews).toLocaleString("id-ID")} review` : ""}</dd>`;

  $("explanation").innerHTML = String(d.explanation || "")
    .split("\n").filter(Boolean).map((l) => `<p>${esc(l)}</p>`).join("");

  $("pros").innerHTML = evidenceHtml(d.pros, "pos");
  $("cons").innerHTML = evidenceHtml(d.cons, "neg");
  $("aspects").innerHTML = aspectsHtml(d.aspects);
  $("samples-pos").innerHTML = samplesHtml(d.samples?.positive);
  $("samples-neg").innerHTML = samplesHtml(d.samples?.negative);

  $("result").hidden = false;
  ensureGauge($("gauge"));
  showVerdict({ rate: o.pred_rec_rate, marginPp: o.margin_pp, color });
  $("result").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
}

function renderGame(g, s) {
  const img = g.header_image
    ? `<img src="${esc(g.header_image)}" alt="" loading="lazy" referrerpolicy="no-referrer" />`
    : `<div class="placeholder">${esc(g.name)}</div>`;
  const chips = [...(g.genres || []), g.price, g.release_date].filter(Boolean)
    .map((c) => `<span class="chip">${esc(c)}</span>`).join("");
  const devs = (g.developers || []).join(", ");
  $("game-card").innerHTML = `
    ${img}
    <div>
      <h2>${esc(g.name)}</h2>
      ${devs ? `<p class="muted small" style="margin:0">${esc(devs)}</p>` : ""}
      <div class="chips">${chips}</div>
      <a href="${esc(g.store_url)}" target="_blank" rel="noopener">Buka di Steam ↗</a>
    </div>`;
}

function highlight(pairs, mode) {
  // pairs: [[teks, skor], ...]; skor > 0 = mendukung aspek tsb
  const rgb = mode === "pos" ? "69,214,135" : "240,92,87";
  return pairs.map(([w, sc]) => {
    const a = Math.max(0, sc);
    return a > 0.15 && w.trim() ? `<mark style="background:rgba(${rgb},${(0.55 * a).toFixed(2)})">${esc(w)}</mark>` : esc(w);
  }).join("");
}

function evidenceHtml(items, mode) {
  if (!items || !items.length) return `<p class="empty">Tidak ada aspek yang menonjol.</p>`;
  return items.slice(0, 3).map((it) => {
    const share = mode === "pos" ? it.pos_share : it.neg_share;
    const quotes = (it.evidence || []).slice(0, 2).map((ev) => `
      <blockquote>“${ev.highlights ? highlight(ev.highlights, mode) : esc(ev.quote)}”
        <span class="src">pola serupa di ${ev.n_reviews} review</span></blockquote>`).join("");
    return `<div class="evidence-item">
      <h4>${esc(it.name)} <span class="share">· ${pct(share)} dari ${it.n_mentions} review yang membahasnya</span></h4>
      ${quotes}</div>`;
  }).join("");
}

function aspectsHtml(aspects) {
  const max = Math.max(1, ...aspects.map((a) => Math.max(a.n_pos, a.n_neg)));
  return aspects.map((a) => `
    <div class="aspect-row" title="${a.n_pos} positif, ${a.n_neg} negatif">
      <span class="name">${esc(a.name)}</span>
      <div class="aspect-bar" role="img" aria-label="${esc(a.name)}: ${a.n_pos} positif, ${a.n_neg} negatif">
        <div class="neg-side"><span style="width:${(a.n_neg / max) * 100}%"></span></div>
        <div class="pos-side"><span style="width:${(a.n_pos / max) * 100}%"></span></div>
      </div>
      <span class="count">${a.n_neg} / ${a.n_pos}</span>
    </div>`).join("");
}

function samplesHtml(list) {
  if (!list || !list.length) return `<p class="empty">Tidak ada.</p>`;
  return list.map((r) => `
    <div class="sample">${esc(r.text)}
      <div class="row"><span>p(recommended) ${r.prob.toFixed(2)}</span>
      <span>${r.steam_label === 1 ? "Steam: Recommended" : r.steam_label === 0 ? "Steam: Not recommended" : ""}${r.playtime_h ? ` · ${r.playtime_h} jam main` : ""}</span></div>
    </div>`).join("");
}
