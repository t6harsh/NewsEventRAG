// NewsEventRAG web UI: dependency-free single page app with a hash router.
//   #/            ask (optionally #/?q=question)
//   #/stories     all stories
//   #/story/E0003 one story's timeline
"use strict";

const $ = (sel, root = document) => root.querySelector(sel);
const view = $("#view");
const cache = { stats: null, events: null, answers: new Map() };

const EXAMPLES = [
  "How did the metro fare hike story develop?",
  "How did different newspapers report the bridge collapse death toll?",
  "What was known about the bridge collapse as of 23 November?",
  "What happened on November 27?",
  "Why was the Kalpa-2 launch delayed?",
  "Tell me about Ravi Kanthan",
];

const INTENT_LABEL = {
  overview: "Overview", timeline: "Timeline", latest: "Latest update", date_specific: "Specific date",
  compare_sources: "Compare newspapers", compare_first_last: "First vs. final", fact: "Single fact",
};

// ---------- helpers ----------------------------------------------------------------------
function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
function fmtDate(iso, withYear = false) {
  if (!iso) return "";
  const [y, m, d] = iso.split("-").map(Number);
  return `${MONTHS[m - 1]} ${d}${withYear ? ", " + y : ""}`;
}
function fmtRange(a, b) {
  if (!a) return "";
  if (!b || a === b) return fmtDate(a, true);
  return `${fmtDate(a)} – ${fmtDate(b, true)}`;
}
function weekday(iso) {
  const [y, m, d] = iso.split("-").map(Number);
  return new Date(Date.UTC(y, m - 1, d)).toLocaleDateString("en-US", { weekday: "long", timeZone: "UTC" });
}
async function api(path, opts) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch (_) { /* not json */ }
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return res.json();
}
function setNav(name) {
  document.querySelectorAll("[data-nav]").forEach(a => a.classList.toggle("active", a.dataset.nav === name));
}
function plural(n, word) { return `${n} ${word}${n === 1 ? "" : "s"}`; }

// Minimal, safe markdown for LLM answers: paragraphs, (nested) bullets, **bold**, *italic*, [S1] citations.
function renderAnswer(text) {
  const inline = s => esc(s)
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*([^*\n]+?)\*(?!\*)/g, "$1<em>$2</em>")
    .replace(/\[((?:S\d+)(?:\s*[,;]\s*S\d+)*)\]/g, (_, ids) =>
      ids.split(/\s*[,;]\s*/).map(id => `<button class="cite" data-cite="${id}" aria-label="Source ${id}">${id.slice(1)}</button>`).join(""));
  const out = [];
  const stack = []; // open <ul> indent levels
  let para = [];
  const flushPara = () => { if (para.length) { out.push(`<p>${inline(para.join(" "))}</p>`); para = []; } };
  const closeLists = (level = -1) => { while (stack.length && stack[stack.length - 1] > level) { out.push("</li></ul>"); stack.pop(); } };
  for (const raw of text.split("\n")) {
    const m = raw.match(/^(\s*)[*-]\s+(.*)$/);
    if (m) {
      flushPara();
      const level = m[1].length;
      if (!stack.length || level > stack[stack.length - 1]) { out.push("<ul><li>"); stack.push(level); }
      else { closeLists(level); out.push("</li><li>"); }
      out.push(inline(m[2]));
    } else if (!raw.trim()) {
      flushPara(); closeLists();
    } else {
      if (stack.length) { closeLists(); }
      para.push(raw.trim());
    }
  }
  flushPara(); closeLists();
  return out.join("");
}

// ---------- ask view ---------------------------------------------------------------------
async function loadStats() {
  if (!cache.stats) cache.stats = await api("/api/stats");
  const s = cache.stats;
  const pill = $("#mode-pill");
  pill.textContent = s.mode === "gemini" ? s.answer_model : "Offline mode";
  return s;
}

async function renderAsk(params) {
  setNav("ask");
  const q = params.get("q") || "";
  view.innerHTML = `
    <section class="wrap hero ${q ? "compact" : ""}">
      <p class="eyebrow">Newspaper intelligence</p>
      <h1 class="h-hero">Ask the archive.</h1>
      <p class="lead">Every story, across every day and every paper, connected into one timeline.</p>
      <form class="search" id="ask-form" role="search">
        <svg class="icon" width="20" height="20" viewBox="0 0 24 24" aria-hidden="true"><circle cx="11" cy="11" r="7" fill="none" stroke="currentColor" stroke-width="2"/><path d="M20 20l-3.5-3.5" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>
        <input id="q" name="q" autocomplete="off" placeholder="What happened with the metro fare hike?" value="${esc(q)}" aria-label="Your question">
        <button type="submit" id="ask-btn" aria-label="Ask">
          <svg width="18" height="18" viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12h14M13 6l6 6-6 6" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>
        </button>
      </form>
      <div class="chips" id="chips" ${q ? "hidden" : ""}>
        ${EXAMPLES.map(e => `<button class="chip" type="button">${esc(e)}</button>`).join("")}
      </div>
      <div class="stats" id="stats" ${q ? "hidden" : ""}></div>
    </section>
    <section class="wrap" id="result"></section>`;

  const form = $("#ask-form"), input = $("#q"), btn = $("#ask-btn");
  const sync = () => { btn.disabled = input.value.trim().length < 2; };
  input.addEventListener("input", sync); sync();
  form.addEventListener("submit", e => {
    e.preventDefault();
    const question = input.value.trim();
    if (question.length < 2) return;
    location.hash = "#/?q=" + encodeURIComponent(question);
  });
  $("#chips").addEventListener("click", e => {
    const chip = e.target.closest(".chip");
    if (chip) location.hash = "#/?q=" + encodeURIComponent(chip.textContent);
  });

  loadStats().then(s => {
    $("#stats") && ($("#stats").innerHTML = `
      <span><b>${s.articles}</b> articles</span>
      <span><b>${s.events}</b> stories</span>
      <span><b>${s.newspapers.length}</b> newspapers</span>
      <span>${esc(fmtRange(s.first_date, s.last_date))}</span>`);
  }).catch(() => {});

  if (q) await runQuestion(q);
  else input.focus();
}

async function runQuestion(q) {
  const box = $("#result");
  box.innerHTML = `
    <div class="answer-card">
      <p class="question-echo">You asked</p>
      <h2 class="question-title">${esc(q)}</h2>
      <div class="thinking"><span class="spinner" aria-hidden="true"></span>Reading the archive…</div>
      <div class="skeleton" style="height:18px;width:92%;margin-bottom:12px"></div>
      <div class="skeleton" style="height:18px;width:84%;margin-bottom:12px"></div>
      <div class="skeleton" style="height:18px;width:66%"></div>
    </div>`;
  let data = cache.answers.get(q);
  try {
    if (!data) {
      data = await api("/api/ask", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question: q }) });
      cache.answers.set(q, data);
    }
  } catch (err) {
    box.innerHTML = `<div class="answer-card"><h2 class="question-title">${esc(q)}</h2><p class="error">Something went wrong: ${esc(err.message)}</p></div>`;
    return;
  }
  if (location.hash !== "#/?q=" + encodeURIComponent(q)) return; // user navigated away meanwhile

  const p = data.plan;
  const tags = [`<span class="tag solid">${esc(INTENT_LABEL[p.intent] || p.intent)}</span>`];
  if (p.as_of) tags.push(`<span class="tag">As of ${esc(fmtDate(p.as_of, true))}</span>`);
  if (p.date_from) tags.push(`<span class="tag">${esc(fmtRange(p.date_from, p.date_to))}</span>`);
  if (p.newspapers && p.newspapers.length && p.newspapers.length < (cache.stats?.newspapers.length || 99))
    tags.push(`<span class="tag">${esc(p.newspapers.join(", "))}</span>`);
  tags.push(`<span class="tag">${plural(data.sources.length, "source")}</span>`);

  box.innerHTML = `
    <article class="answer-card">
      <p class="question-echo">You asked</p>
      <h2 class="question-title">${esc(q)}</h2>
      <div class="plan">${tags.join("")}</div>
      <div class="prose" id="answer">${renderAnswer(data.answer)}</div>
    </article>
    <div class="grid-2">
      <div class="panel">
        <h3>Sources</h3>
        ${data.sources.map(s => `
          <button class="source" data-source="${esc(s.id)}" data-article="${esc(s.article_id)}">
            <span class="num">${esc(s.id.slice(1))}</span>
            <span>
              <span class="hl">${esc(s.headline)}</span>
              <span class="meta" style="display:block">${esc(s.newspaper)} · ${esc(fmtDate(s.publication_date, true))}${s.page ? " · p." + s.page : ""}${s.also_printed_in.length ? " · also in " + esc(s.also_printed_in.map(c => c.split(",")[0]).join(", ")) : ""}</span>
            </span>
          </button>`).join("") || `<p class="muted small">No sources.</p>`}
      </div>
      <div class="panel">
        <h3>${data.events.length === 1 ? "Story" : "Stories"}</h3>
        ${data.events.map(e => `
          <a class="mini-story" href="#/story/${esc(e.event_id)}">
            <div class="t">${esc(e.title)}</div>
            <div class="m">${esc(fmtRange(e.first_date, e.last_date))} · ${plural(e.development_count, "development")} · ${plural(e.article_count, "article")}</div>
          </a>`).join("") || `<p class="muted small">No matching story.</p>`}
      </div>
    </div>`;

  box.addEventListener("click", e => {
    const cite = e.target.closest("[data-cite]");
    if (cite) {
      const row = box.querySelector(`[data-source="${cite.dataset.cite}"]`);
      if (row) {
        row.scrollIntoView({ behavior: "smooth", block: "center" });
        row.classList.add("flash");
        setTimeout(() => row.classList.remove("flash"), 1600);
      }
      return;
    }
    const src = e.target.closest("[data-article]");
    if (src) openArticle(src.dataset.article);
  });
}

// ---------- stories view -----------------------------------------------------------------
async function renderStories(params) {
  setNav("stories");
  const filter = params.get("filter") || "all";
  view.innerHTML = `
    <section class="wrap">
      <header class="page-head">
        <p class="eyebrow">Stories</p>
        <h1 class="h1">Every event, connected.</h1>
        <p class="lead">Articles about the same real-world happening are grouped into one story, ordered into a timeline of developments.</p>
        <div class="segmented" role="tablist">
          ${["all", "ongoing", "dormant"].map(f => `<button role="tab" aria-selected="${f === filter}" class="${f === filter ? "on" : ""}" data-filter="${f}">${f[0].toUpperCase() + f.slice(1)}</button>`).join("")}
        </div>
      </header>
      <div class="cards" id="cards">${Array.from({ length: 6 }, () => `<div class="card"><div class="skeleton" style="height:14px;width:40%"></div><div class="skeleton" style="height:26px;width:90%"></div><div class="skeleton" style="height:60px"></div></div>`).join("")}</div>
    </section>`;
  $(".segmented").addEventListener("click", e => {
    const b = e.target.closest("[data-filter]");
    if (b) location.hash = b.dataset.filter === "all" ? "#/stories" : "#/stories?filter=" + b.dataset.filter;
  });
  try {
    if (!cache.events) cache.events = await api("/api/events");
  } catch (err) {
    $("#cards").innerHTML = `<p class="error">Could not load stories: ${esc(err.message)}</p>`;
    return;
  }
  const events = cache.events.filter(e => filter === "all" || e.status === filter);
  $("#cards").innerHTML = events.map((e, i) => `
    <a class="card" href="#/story/${esc(e.event_id)}" style="animation-delay:${i * 40}ms">
      <span class="status"><span class="dot ${e.status === "ongoing" ? "" : "dormant"}"></span>${esc(e.status)} · ${esc(fmtRange(e.first_date, e.last_date))}</span>
      <span class="title">${esc(e.title)}</span>
      <span class="summary">${esc(e.summary || "")}</span>
      <span class="foot"><span>${plural(e.article_count, "article")}</span><span>${plural(e.development_count, "step")}</span><span>${plural(e.newspapers.length, "paper")}</span></span>
    </a>`).join("") || `<p class="empty">No ${esc(filter)} stories.</p>`;
}

// ---------- story detail -----------------------------------------------------------------
async function renderStory(id) {
  setNav("stories");
  view.innerHTML = `<section class="wrap narrow"><a class="back" href="#/stories">‹ Stories</a><div class="story-head"><div class="skeleton" style="height:48px;width:80%;margin-top:20px"></div><div class="skeleton" style="height:80px;margin-top:20px"></div></div></section>`;
  let s;
  try { s = await api("/api/events/" + encodeURIComponent(id)); }
  catch (err) { view.innerHTML = `<section class="wrap narrow"><a class="back" href="#/stories">‹ Stories</a><p class="empty">${esc(err.message)}</p></section>`; return; }

  const papers = new Set(s.timeline.flatMap(d => d.articles.map(a => a.newspaper)));
  view.innerHTML = `
    <section class="wrap narrow">
      <a class="back" href="#/stories">‹ Stories</a>
      <header class="story-head">
        <p class="eyebrow"><span class="dot ${s.status === "ongoing" ? "" : "dormant"}" style="display:inline-block;margin-right:8px"></span>${esc(s.status[0].toUpperCase() + s.status.slice(1))} · ${esc(fmtRange(s.first_date, s.last_date))}</p>
        <h1 class="h1">${esc(s.title)}</h1>
        <p class="lead">${esc(s.summary || "")}</p>
        <div class="facts">
          <div class="fact"><div class="v">${s.development_count}</div><div class="k">Developments</div></div>
          <div class="fact"><div class="v">${s.article_count}</div><div class="k">Articles</div></div>
          <div class="fact"><div class="v">${papers.size}</div><div class="k">Newspapers</div></div>
        </div>
        ${s.key_names.length ? `<div class="pills">${s.key_names.map(n => `<span class="pill">${esc(n)}</span>`).join("")}</div>` : ""}
      </header>
      <h2 class="h2">Timeline</h2>
      <ol class="timeline">
        ${s.timeline.map((d, i) => `
          <li class="step ${i === s.timeline.length - 1 ? "last" : ""}" style="animation-delay:${i * 60}ms">
            <div class="when">${esc(weekday(d.date))}, ${esc(fmtDate(d.date, true))}</div>
            <div class="label">${esc(d.label)}</div>
            ${d.articles.map(a => `
              <button class="article-row" data-article="${esc(a.article_id)}">
                <span class="paper">${esc(a.newspaper)}</span>
                <span class="hl">${esc(a.headline)}</span>
                ${a.duplicate_of ? `<span class="badge">Wire copy</span>` : `<span class="badge">p.${esc(a.page_number ?? "–")}</span>`}
              </button>`).join("")}
          </li>`).join("")}
      </ol>
      ${s.related.length ? `
        <h2 class="h2">Related stories</h2>
        <div class="related">
          ${s.related.map(r => `
            <a href="#/story/${esc(r.other_event)}">
              <span class="rt">${esc(r.other_title)}</span>
              <span class="rk">${esc(r.relation.replace(/_/g, " "))}<br>${esc(r.evidence.replace(/^shared: /, ""))}</span>
            </a>`).join("")}
        </div>` : `<div style="height:60px"></div>`}
    </section>`;
  view.addEventListener("click", onArticleClick);
}
function onArticleClick(e) {
  const row = e.target.closest(".article-row[data-article]");
  if (row) openArticle(row.dataset.article);
}

// ---------- article sheet ----------------------------------------------------------------
let lastFocus = null;
async function openArticle(id) {
  lastFocus = document.activeElement;
  const sheet = $("#sheet"), body = $("#sheet-body"), back = $("#sheet-backdrop");
  body.innerHTML = `<div class="skeleton" style="height:14px;width:30%"></div><div class="skeleton" style="height:40px;margin-top:24px"></div><div class="skeleton" style="height:200px;margin-top:24px"></div>`;
  sheet.hidden = false; back.hidden = false;
  document.body.style.overflow = "hidden";
  $("#sheet-close").focus();
  let a;
  try { a = await api("/api/articles/" + encodeURIComponent(id)); }
  catch (err) { body.innerHTML = `<p class="error">${esc(err.message)}</p>`; return; }
  const paras = a.article_text.split(/\n\s*\n/).map(p => `<p>${esc(p.trim())}</p>`).join("");
  const happened = a.happened && a.happened !== a.publication_date
    ? ` · reports events of ${esc(fmtDate(a.happened, true))}` : "";
  body.innerHTML = `
    <div class="paper">${esc(a.newspaper)}</div>
    <div class="dateline">${esc(weekday(a.publication_date))}, ${esc(fmtDate(a.publication_date, true))}${a.page_number ? " · Page " + esc(a.page_number) : ""}${a.section ? " · " + esc(a.section) : ""}${happened}</div>
    <h2 id="sheet-title">${esc(a.headline)}</h2>
    ${a.subheadline ? `<p class="sub">${esc(a.subheadline)}</p>` : ""}
    <div class="byline">${a.byline ? "By " + esc(a.byline) : "Staff"}${a.edition ? " · " + esc(a.edition) + " edition" : ""}</div>
    <div class="body">${paras}</div>
    <div class="note">
      ${a.duplicate_of ? `Syndicated copy of <a href="#" data-open="${esc(a.duplicate_of)}">${esc(a.duplicate_of)}</a>. ` : ""}
      Part of the story <a href="#/story/${esc(a.event_id)}">${esc(a.event_title || a.event_id)}</a>.
      ${a.entities.length ? `<div style="margin-top:8px">${a.entities.slice(0, 10).map(n => `<span class="pill" style="display:inline-block;margin:4px 4px 0 0">${esc(n)}</span>`).join("")}</div>` : ""}
    </div>`;
  body.querySelector('a[href^="#/story/"]')?.addEventListener("click", closeArticle);
  body.querySelector("[data-open]")?.addEventListener("click", e => { e.preventDefault(); openArticle(e.target.dataset.open); });
}
function closeArticle() {
  $("#sheet").hidden = true; $("#sheet-backdrop").hidden = true;
  document.body.style.overflow = "";
  lastFocus?.focus?.();
}
$("#sheet-close").addEventListener("click", closeArticle);
$("#sheet-backdrop").addEventListener("click", closeArticle);
document.addEventListener("keydown", e => { if (e.key === "Escape" && !$("#sheet").hidden) closeArticle(); });

// ---------- router -----------------------------------------------------------------------
async function route() {
  const hash = location.hash.replace(/^#/, "") || "/";
  const [path, query = ""] = hash.split("?");
  const params = new URLSearchParams(query);
  view.removeEventListener("click", onArticleClick);
  if (!$("#sheet").hidden) closeArticle();
  window.scrollTo({ top: 0 });
  const story = path.match(/^\/story\/([\w-]+)$/);
  if (story) await renderStory(story[1]);
  else if (path === "/stories") await renderStories(params);
  else await renderAsk(params);
}
window.addEventListener("hashchange", route);
loadStats().catch(() => {});
route();
