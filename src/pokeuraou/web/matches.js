"use strict";
// 棋譜ビューア: pokeuraou-match-v2 の試合を、出どころ（動画・ライブ・対人戦・ランクマ検討・時間対局・自己対戦）に
// よらず同じ形で描く。サーバ（analysis.Service または rankedweb.RankedServer）の /api/matches を読み、
// ファイルを開いたときはそのファイルを描く（サーバがあれば取り込んで保存できる）。
(function () {
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x, d) => (x == null || isNaN(x) ? "—" : (x * 100).toFixed(d == null ? 0 : d) + "%");
const signed = (x, d) => (x == null ? "" : (x >= 0 ? "+" : "−") + Math.abs(x * 100).toFixed(d == null ? 0 : d) + "%");

const SOURCE_LABELS = {
  video: "動画", live: "ライブ", human_play: "対人戦", ranked_entry: "ランクマ検討",
  time_match: "時間対局", selfplay: "自己対戦", import: "読み込み",
};
const SOURCE_ORDER = ["video", "live", "human_play", "ranked_entry", "time_match", "selfplay", "import"];
const STATUS_JA = { brn: "やけど", par: "まひ", psn: "どく", tox: "もうどく", slp: "ねむり", frz: "こおり" };
const STAT_JA = { atk: "こうげき", def: "ぼうぎょ", spa: "とくこう", spd: "とくぼう", spe: "すばやさ", accuracy: "命中率", evasion: "回避率" };
const FIELD_JA = {
  trickroom: "トリックルーム", tailwind: "おいかぜ", reflect: "リフレクター", lightscreen: "ひかりのかべ",
  auroraveil: "オーロラベール", raindance: "あめ", rain: "あめ", sunnyday: "はれ", sun: "はれ", sandstorm: "すなあらし",
  snow: "ゆき", snowscape: "ゆき", electricterrain: "エレキフィールド", grassyterrain: "グラスフィールド",
  mistyterrain: "ミストフィールド", psychicterrain: "サイコフィールド", stealthrock: "ステルスロック", spikes: "まきびし",
  toxicspikes: "どくびし", safeguard: "しんぴのまもり", gravity: "じゅうりょく", magicroom: "マジックルーム",
  wonderroom: "ワンダールーム", mist: "しろいきり",
};
const ARCHETYPE_JA = { fast: "素早さ型", bulky: "耐久型", trickroom: "トリックルーム型", balanced: "バランス型", neutral: "仮の配分" };
const GRADE_JA = { best: "最善", good: "好手", inaccuracy: "疑問手", mistake: "悪手", blunder: "大悪手" };
const END_JA = { wipeout: "全滅", draw: "引き分け", "turn-cap": "ターン上限", unresolved: "解決できず", unknown: "理由不明" };
const SWING = 0.15;

let TOKEN = "";
let LIST = [];
let FILTER = "all";
let MATCH = null;      // the match on screen
let STORED = false;    // whether MATCH is in the server's store (not only a file opened here)
let CURVE = [];
let MOVES = [];        // indices of MATCH.decisions that are move decisions
let CUR = 0;           // index into MOVES
let PERSP = 0;         // the side the values are read from
let CTS_WHEN = "match";
let CAPS = { server: false, analysis: false };

// ------------------------------------------------------------------ storage, theme, token
const store = {
  get(k) { try { return sessionStorage.getItem(k); } catch (_) { return null; } },
  set(k, v) { try { sessionStorage.setItem(k, v); } catch (_) { /* blocked */ } },
};
let theme = "auto";
try { theme = localStorage.getItem("pokeuraou-theme") || "auto"; } catch (_) { /* blocked */ }
function applyTheme() {
  if (theme === "auto") document.documentElement.removeAttribute("data-theme");
  else document.documentElement.setAttribute("data-theme", theme);
}
applyTheme();
$("themeBtn").onclick = () => {
  theme = theme === "auto" ? "dark" : theme === "dark" ? "light" : "auto";
  try { localStorage.setItem("pokeuraou-theme", theme); } catch (_) { /* blocked */ }
  applyTheme();
};
function readHash() {
  const out = {};
  for (const part of location.hash.replace(/^#/, "").split("&")) {
    const [k, v] = part.split("=");
    if (!k) continue;
    try { out[decodeURIComponent(k)] = decodeURIComponent(v || ""); } catch (_) { /* malformed */ }
  }
  return out;
}
const HASH = readHash();
TOKEN = HASH.token || store.get("pokeuraou-api-token") || "";
if (HASH.token) {
  store.set("pokeuraou-api-token", HASH.token);
  // The token leaves the address bar (and the history) once kept.
  history.replaceState(null, "", location.pathname + location.search + (HASH.id ? `#id=${encodeURIComponent(HASH.id)}` : ""));
}

class ApiError extends Error { constructor(msg, status) { super(msg); this.status = status; } }
async function api(path, opts) {
  const o = opts || {};
  const headers = { ...(o.body !== undefined ? { "Content-Type": "application/json" } : {}) };
  if (TOKEN) headers["X-Pokeuraou-Token"] = TOKEN;
  const res = await fetch(path, { method: o.method || (o.body !== undefined ? "POST" : "GET"), headers,
    body: o.body !== undefined ? JSON.stringify(o.body) : undefined });
  let data = {};
  try { data = await res.json(); } catch (_) { /* not JSON */ }
  if (res.status === 403) { $("tokenBox").hidden = false; }
  if (!res.ok) throw new ApiError(data.error || `HTTP ${res.status}`, res.status);
  return data;
}
$("tokenForm").onsubmit = async (e) => {
  e.preventDefault();
  TOKEN = $("tokenInput").value.trim();
  store.set("pokeuraou-api-token", TOKEN);
  $("tokenBox").hidden = true;
  await loadList();
};

// ------------------------------------------------------------------ names
const N = (kind, id) => {
  if (!id) return "";
  const table = (MATCH && MATCH.names && MATCH.names[kind]) || {};
  return table[id] || id;
};
const sp = (id) => N("species", id);
const mv = (id) => N("moves", id);
const it = (id) => N("items", id);
const ab = (id) => N("abilities", id);
const fieldName = (id) => FIELD_JA[id] || N("moves", id) || id;
function sideNames(match) {
  const sheets = (match && match.teamSheets) || [];
  const human = humanSide(match);
  return [0, 1].map((s) => {
    const name = sheets[s] && sheets[s].name;
    if (name) return name;
    if (human != null) return s === human ? "あなた" : "相手";
    return s === 0 ? "自分" : "相手";
  });
}
function humanSide(match) {
  const src = sourceOf(match);
  if (src.humanSide != null) return Number(src.humanSide);
  if (match && match.human && match.human.side != null) return Number(match.human.side);
  return null;
}

// ------------------------------------------------------------------ the match's shape
function sourceOf(m) {
  if (!m) return { kind: "import" };
  if (m.source && m.source.kind) return m.source;
  if (m.sourceKind) return { kind: m.sourceKind };
  if (String(m.id || "").endsWith("-live")) return { kind: "live" };
  if (m.kind === "pokecam-record" || m.observed) return { kind: "video" };
  if (m.human) return { kind: "human_play" };
  return { kind: "import" };
}
function formatOf(m) {
  if (m.format === "ots" || m.format === "cts") return m.format;
  return sourceOf(m).kind === "ranked_entry" ? "cts" : "ots";
}
// The same curve as kifu_v2.eval_curve, for a file opened here.
function evalCurve(m) {
  const out = []; let prev = null; let last = 0;
  (m.decisions || []).forEach((d, i) => {
    if ((d.kind || "move") !== "move") return;
    const a = d.analysis || {};
    let v = d.searchValue != null ? Number(d.searchValue) : (a.winRate != null ? Number(a.winRate) : null);
    const delta = v == null || prev == null ? null : v - prev;
    const turn = Number(d.turn || last + 1);
    const e = { decision: i, turn, value: v, delta, swing: delta != null && Math.abs(delta) >= SWING,
      playedLabel: a.playedLabel || null, bestLabel: (a.topChoices && a.topChoices[0] && a.topChoices[0].label) || null,
      playedGrade: a.playedGrade || null };
    const foe = d.foeSearchValue != null ? d.foeSearchValue : a.foeWinRate;
    if (foe != null) e.foeValue = Number(foe);
    if (d.aivat) e.aivat = d.aivat;
    out.push(e); last = turn; if (v != null) prev = v;
  });
  if (m.outcome != null && out.length) {
    const v = Number(m.outcome);
    out.push({ decision: null, turn: last + 1, value: v, delta: prev == null ? null : v - prev, swing: false, final: true });
  }
  return out;
}
const view = (v) => (v == null ? null : PERSP === 0 ? v : 1 - v);
function resultTag(m, persp) {
  if (m.outcome == null) return `<span class="kv-tag res-none">${m.endReason ? esc(END_JA[m.endReason] || m.endReason) : "結果なし"}</span>`;
  const val = Number(m.outcome);
  if (val === 0.5) return `<span class="kv-tag res-none">引き分け</span>`;
  const won = (val > 0.5) === (persp === 0);
  return `<span class="kv-tag ${won ? "res-win" : "res-lose"}">${won ? "勝ち" : "負け"}</span>`;
}
function sourceTag(src) {
  const kind = src.kind || "import";
  return `<span class="kv-tag src-${esc(kind)}">${esc(SOURCE_LABELS[kind] || kind)}</span>`;
}
const fmtTag = (fmt) => `<span class="kv-tag fmt-${fmt}" title="${fmt === "cts" ? "相手の構築は種族だけ公開" : "構築は公開"}">${fmt.toUpperCase()}</span>`;
function when(s) {
  if (!s) return "";
  const d = new Date(s);
  if (isNaN(d.getTime())) return String(s);
  const p = (n) => String(n).padStart(2, "0");
  return `${d.getFullYear()}/${p(d.getMonth() + 1)}/${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`;
}

// ------------------------------------------------------------------ the list
function spark(values) {
  const pts = values.map((v, i) => [i, v]).filter((p) => p[1] != null);
  if (pts.length < 2) return "";
  const w = 100, h = 22, n = Math.max(values.length - 1, 1);
  const path = pts.map(([i, v], k) => `${k ? "L" : "M"}${(i / n * w).toFixed(1)},${((1 - v) * h).toFixed(1)}`).join("");
  return `<svg class="kv-spark" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" aria-hidden="true">
    <line x1="0" x2="${w}" y1="${h / 2}" y2="${h / 2}" stroke="var(--line)" stroke-dasharray="2 2"/>
    <path d="${path}" fill="none" stroke="var(--you)" stroke-width="1.5" vector-effect="non-scaling-stroke"/></svg>`;
}
function renderFilters() {
  const kinds = SOURCE_ORDER.filter((k) => LIST.some((m) => (m.source || {}).kind === k));
  const chips = [["all", "すべて"], ...kinds.map((k) => [k, SOURCE_LABELS[k]])];
  $("filters").innerHTML = chips.map(([k, label]) =>
    `<button type="button" class="kv-chip" data-filter="${k}" aria-pressed="${FILTER === k}">${esc(label)}</button>`).join("");
}
function renderList() {
  renderFilters();
  const shown = LIST.filter((m) => FILTER === "all" || (m.source || {}).kind === FILTER);
  $("listCount").textContent = LIST.length ? `${shown.length} / ${LIST.length} 試合` : "";
  $("matchList").innerHTML = shown.map((m) => {
    const src = m.source || { kind: "import" };
    const names = m.names || {};
    const six = (m.foeSix || []).slice(0, 6).map((s) => (names.species || {})[s] || s).join("・");
    const fmt = m.format === "cts" ? "cts" : "ots";
    return `<li><button type="button" class="kv-item" data-id="${esc(m.id)}" aria-current="${MATCH && STORED && MATCH.id === m.id}">
      <span class="kv-item-title">${esc(m.label || m.id)}</span>
      <span class="kv-item-sub">${sourceTag(src)}${fmtTag(fmt)}${resultTag(m, humanSide(m) ?? 0)}<span class="n">${esc(m.turns)} T</span>${m.hasCtsBelief ? '<span class="kv-tag fmt-cts">推定</span>' : ""}<span>${esc(when(m.createdAt || m.recordedAt))}</span></span>
      ${six ? `<span class="kv-item-sub">相手: ${esc(six)}</span>` : ""}
      ${spark(m.winRates || [])}
    </button></li>`;
  }).join("");
  $("listEmpty").hidden = shown.length > 0;
  $("listEmpty").textContent = CAPS.server ? "この種類の試合はまだありません。" : "サーバの一覧を読めませんでした。ファイルを開くと表示できます。";
}
async function loadList() {
  try {
    const res = await api("/api/matches");
    LIST = res.matches || [];
    CAPS.server = true;
  } catch (e) {
    LIST = []; CAPS.server = false;
  }
  try { await api("/api/live/health"); CAPS.analysis = true; } catch (_) { CAPS.analysis = false; }
  renderList();
}
$("filters").addEventListener("click", (e) => {
  const b = e.target.closest("[data-filter]"); if (!b) return;
  FILTER = b.dataset.filter; renderList();
});
$("matchList").addEventListener("click", (e) => {
  const b = e.target.closest("[data-id]"); if (!b) return;
  openStored(b.dataset.id);
});

// ------------------------------------------------------------------ opening a match
async function openStored(id, keepTurn) {
  try {
    const res = await api(`/api/matches/${encodeURIComponent(id)}`);
    show(res.match, true, res.evalCurve, keepTurn);
    history.replaceState(null, "", `${location.pathname}${location.search}#id=${encodeURIComponent(id)}`);
  } catch (e) { alert(`試合を開けませんでした: ${e.message}`); }
}
function show(match, stored, curve, keepTurn) {
  MATCH = match; STORED = stored;
  CURVE = curve || evalCurve(match);
  MOVES = (match.decisions || []).map((d, i) => ((d.kind || "move") === "move" ? i : null)).filter((i) => i != null);
  const human = humanSide(match);
  if (!keepTurn) { PERSP = human != null ? human : 0; CUR = 0; CTS_WHEN = "match"; }
  CUR = Math.max(0, Math.min(CUR, MOVES.length - 1));
  $("placeholder").hidden = true; $("matchView").hidden = false;
  renderHead(); renderCurve(); renderTurn(); renderCts(); renderSheets(); renderList();
}

// ------------------------------------------------------------------ the header
function renderHead() {
  const m = MATCH, src = sourceOf(m), names = sideNames(m);
  $("matchTags").innerHTML = sourceTag(src) + fmtTag(formatOf(m)) + resultTag(m, PERSP)
    + (m.ctsBeliefSummary || m.ctsBelief ? '<span class="kv-tag fmt-cts">型の推定あり</span>' : "")
    + (m.aivat ? '<span class="kv-tag src-time_match">AIVAT</span>' : "")
    + (STORED ? "" : '<span class="kv-tag res-none">ファイル</span>');
  $("matchTitle").textContent = m.label || m.id;
  const bits = [`${names[0]} 対 ${names[1]}`, `${MOVES.length} ターン`];
  const stamp = m.createdAt || m.recordedAt; if (stamp) bits.push(when(stamp));
  if (m.endReason) bits.push(`終わり方: ${END_JA[m.endReason] || m.endReason}`);
  if (src.kind === "time_match" && src.conditions) bits.push(`条件 ${src.conditions.join(" / ")}${src.testedSide != null ? `（試す側 ${src.testedSide}）` : ""}`);
  if (m.analysisStatus && m.analysisStatus !== "done") bits.push(`読み: ${{ pending: "まだ", running: "読んでいます", error: "失敗" }[m.analysisStatus] || m.analysisStatus}`);
  $("matchMeta").textContent = bits.join("・");
  const acts = [`<button type="button" class="kv-btn kv-ghost" data-act="download">JSON を書き出す</button>`];
  if (STORED && CAPS.analysis) acts.push(`<button type="button" class="kv-btn kv-ghost" data-act="analyze-all">全ターンを読む</button>`);
  if (!STORED && CAPS.server) acts.push(`<button type="button" class="kv-btn" data-act="import">一覧に保存</button>`);
  if (STORED) acts.push(`<button type="button" class="kv-btn kv-ghost kv-danger" data-act="delete">削除</button>`);
  $("matchActions").innerHTML = acts.join("");
  $("perspective").innerHTML = [0, 1].map((s) =>
    `<button type="button" data-persp="${s}" aria-pressed="${PERSP === s}">${esc(names[s])}から</button>`).join("");
}
$("matchActions").addEventListener("click", async (e) => {
  const b = e.target.closest("[data-act]"); if (!b || !MATCH) return;
  const act = b.dataset.act;
  if (act === "download") {
    const blob = new Blob([JSON.stringify(MATCH, null, 2) + "\n"], { type: "application/json" });
    const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = `${MATCH.id || "match"}.json`;
    document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  } else if (act === "delete") {
    if (!confirm("この試合を一覧から削除します。")) return;
    try { await api(`/api/matches/${encodeURIComponent(MATCH.id)}`, { method: "DELETE" }); MATCH = null;
      $("matchView").hidden = true; $("placeholder").hidden = false; await loadList(); }
    catch (err) { alert(err.message); }
  } else if (act === "import") {
    try { const res = await api("/api/matches/import", { body: { match: MATCH } }); await loadList(); show(res.match, true, res.evalCurve); }
    catch (err) { alert(`保存できませんでした: ${err.message}`); }
  } else if (act === "analyze-all") {
    try { const res = await api(`/api/matches/${encodeURIComponent(MATCH.id)}/analyze`, { body: {} });
      b.textContent = `${res.queued} ターンを読んでいます…`; b.disabled = true; pollAnalysis(); }
    catch (err) { alert(err.message); }
  }
});
let pollTimer = null;
function pollAnalysis() {
  if (pollTimer) clearInterval(pollTimer);
  pollTimer = setInterval(async () => {
    if (!MATCH || !STORED) { clearInterval(pollTimer); return; }
    try {
      const res = await api(`/api/matches/${encodeURIComponent(MATCH.id)}`);
      const keep = CUR; show(res.match, true, res.evalCurve, true); CUR = keep;
      if (res.match.analysisStatus !== "running") clearInterval(pollTimer);
    } catch (_) { clearInterval(pollTimer); }
  }, 2500);
}
$("perspective").addEventListener("click", (e) => {
  const b = e.target.closest("[data-persp]"); if (!b) return;
  PERSP = Number(b.dataset.persp); renderHead(); renderCurve(); renderTurn();
});

// ------------------------------------------------------------------ the evaluation curve
function renderCurve() {
  const pts = CURVE;
  const box = $("curve");
  if (!pts.length || !pts.some((p) => p.value != null)) {
    box.innerHTML = `<p class="kv-note">勝率の記録がまだありません${STORED && CAPS.analysis ? "（「全ターンを読む」で読めます）" : ""}。</p>`;
    $("curveNote").textContent = "";
    return;
  }
  const W = 720, H = 200, L = 40, R = 14, T = 12, B = 26;
  const n = pts.length, iw = W - L - R, ih = H - T - B;
  const x = (i) => L + (n === 1 ? iw / 2 : (i / (n - 1)) * iw);
  const y = (v) => T + (1 - v) * ih;
  const curDec = MOVES[CUR];
  let grid = "";
  for (const g of [0, 0.25, 0.5, 0.75, 1]) {
    grid += `<line class="${g === 0.5 ? "mid" : "grid"}" x1="${L}" x2="${W - R}" y1="${y(g)}" y2="${y(g)}"/>`
      + `<text class="axis" x="${L - 6}" y="${y(g) + 4}" text-anchor="end">${g * 100}%</text>`;
  }
  const step = Math.max(1, Math.ceil(n / 14));
  let xs = "";
  pts.forEach((p, i) => { if (i % step === 0 || i === n - 1) xs += `<text class="axis" x="${x(i)}" y="${H - 6}" text-anchor="middle">${p.final ? "終" : p.turn}</text>`; });
  const seg = (key) => {
    let d = "", open = false;
    pts.forEach((p, i) => {
      const v = key === "foe" ? view(p.foeValue) : view(p.value);
      if (v == null) { open = false; return; }
      d += `${open ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`; open = true;
    });
    return d;
  };
  const main = seg("value");
  const valid = pts.map((p, i) => [i, view(p.value)]).filter((q) => q[1] != null);
  const area = valid.length > 1
    ? `M${x(valid[0][0])},${y(0.5)}` + valid.map(([i, v]) => `L${x(i).toFixed(1)},${y(v).toFixed(1)}`).join("") + `L${x(valid[valid.length - 1][0])},${y(0.5)}Z`
    : "";
  const hasFoe = pts.some((p) => p.foeValue != null);
  let dots = "", hits = "", cursor = "";
  pts.forEach((p, i) => {
    const v = view(p.value);
    const d = p.delta == null ? null : (PERSP === 0 ? p.delta : -p.delta);
    const cls = p.final ? "final" : v == null ? "none" : p.swing ? (d > 0 ? "up" : "down") : "";
    const cy = v == null ? y(0.5) : y(v);
    const sel = p.decision != null && p.decision === curDec;
    if (sel) cursor = `<line class="cursor" x1="${x(i)}" x2="${x(i)}" y1="${T}" y2="${T + ih}"/>`;
    dots += `<circle class="pt ${cls}" cx="${x(i).toFixed(1)}" cy="${cy.toFixed(1)}" r="${sel ? 6 : p.swing || p.final ? 4.5 : 3.2}"/>`;
    const half = n === 1 ? iw / 2 : iw / (n - 1) / 2;
    hits += `<rect class="hit" data-i="${i}" x="${(x(i) - half).toFixed(1)}" y="${T}" width="${(2 * half).toFixed(1)}" height="${ih}" role="button" aria-label="${esc(tipText(p).split("\n").join(" / "))}"/>`;
  });
  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="ターンごとの勝率">
    ${grid}${xs}${area ? `<path class="area" d="${area}"/>` : ""}${hasFoe ? `<path class="foe" d="${seg("foe")}"/>` : ""}
    <path class="line" d="${main}"/>${cursor}${dots}${hits}</svg><div class="kv-tip" id="curveTip" hidden></div>
    <div class="kv-legend"><span><i></i>${esc(sideNames(MATCH)[PERSP])}の勝率${hasFoe ? "（側 0 の読み）" : ""}</span>
    ${hasFoe ? `<span><i class="foe"></i>側 1 の読み</span>` : ""}
    <span><i class="dot"></i>大きく上がったターン</span><span><i class="dot down"></i>大きく下がったターン</span></div>`;
  const swings = pts.filter((p) => p.swing).length;
  $("curveNote").textContent = `点を押すとそのターンへ移ります。${swings ? `勝率が ${SWING * 100}% 以上動いたターンが ${swings} つあります。` : ""}`;
}
function tipText(p) {
  const v = view(p.value);
  const d = p.delta == null ? null : (PERSP === 0 ? p.delta : -p.delta);
  const resText = v === 0.5 ? "引き分け" : v > 0.5 ? "勝ち" : "負け";
  const lines = [p.final ? `結果: ${resText}` : `ターン ${p.turn}: 勝率 ${pct(v)}${d != null ? `（${signed(d)}）` : ""}`];
  if (p.foeValue != null) lines.push(`側 1 の読み ${pct(view(p.foeValue))}`);
  if (p.playedLabel) lines.push(`実際の手: ${p.playedLabel}${p.playedGrade ? `（${GRADE_JA[p.playedGrade] || p.playedGrade}）` : ""}`);
  if (p.bestLabel && p.bestLabel !== p.playedLabel) lines.push(`読みの一番手: ${p.bestLabel}`);
  if (p.aivat) lines.push(`AIVAT 運 ${Number(p.aivat.chance || 0).toFixed(3)}・手の選び ${Number(p.aivat.action || 0).toFixed(3)}`);
  return lines.join("\n");
}
$("curve").addEventListener("click", (e) => {
  const r = e.target.closest("[data-i]"); if (!r) return;
  const p = CURVE[Number(r.dataset.i)];
  const dec = p.final ? MOVES[MOVES.length - 1] : p.decision;
  const k = MOVES.indexOf(dec); if (k >= 0) { CUR = k; renderCurve(); renderTurn(); renderCts(); }
});
$("curve").addEventListener("mousemove", (e) => {
  const tip = $("curveTip"); if (!tip) return;
  const r = e.target.closest("[data-i]");
  if (!r) { tip.hidden = true; return; }
  const p = CURVE[Number(r.dataset.i)];
  const box = $("curve").getBoundingClientRect();
  tip.hidden = false;
  tip.innerHTML = esc(tipText(p)).replace(/\n/g, "<br>");
  tip.style.left = `${Math.min(Math.max(e.clientX - box.left, 90), box.width - 90)}px`;
  tip.style.top = `${e.clientY - box.top}px`;
});
$("curve").addEventListener("mouseleave", () => { const tip = $("curveTip"); if (tip) tip.hidden = true; });

// ------------------------------------------------------------------ one turn
function go(k) {
  if (!MOVES.length) return;
  CUR = Math.max(0, Math.min(MOVES.length - 1, k));
  renderCurve(); renderTurn(); renderCts();
  const chip = document.querySelector(`.kv-turn[data-k="${CUR}"]`); if (chip) chip.scrollIntoView({ block: "nearest", inline: "nearest" });
}
$("prevTurn").onclick = () => go(CUR - 1);
$("nextTurn").onclick = () => go(CUR + 1);
document.addEventListener("keydown", (e) => {
  if (!MATCH || e.target.closest("input, textarea, select")) return;
  if (e.key === "ArrowLeft") go(CUR - 1);
  if (e.key === "ArrowRight") go(CUR + 1);
});
$("turnChips").addEventListener("click", (e) => { const b = e.target.closest("[data-k]"); if (b) go(Number(b.dataset.k)); });

function renderTurn() {
  const swingAt = new Set(CURVE.filter((p) => p.swing && p.decision != null).map((p) => p.decision));
  $("turnChips").innerHTML = MOVES.map((di, k) => {
    const d = MATCH.decisions[di];
    return `<button type="button" class="kv-turn${swingAt.has(di) ? " swing" : ""}" data-k="${k}" aria-current="${k === CUR}">T${esc(d.turn)}</button>`;
  }).join("");
  $("prevTurn").disabled = CUR <= 0; $("nextTurn").disabled = CUR >= MOVES.length - 1;
  const d = MATCH.decisions[MOVES[CUR]];
  if (!d) { $("board").innerHTML = ""; $("read").innerHTML = ""; $("flow").innerHTML = ""; return; }
  renderBoard(d); renderRead(d); renderFlow(d);
}

function hpClass(p) { return p > 50 ? "" : p > 20 ? "mid" : "low"; }
function monCard(slot, isAlly) {
  if (!slot || !slot.species) return `<div class="kv-mon empty">空き</div>`;
  const p = slot.hpPercent != null ? Number(slot.hpPercent) : (slot.maxhp ? Math.round(100 * slot.hp / slot.maxhp) : 100);
  const hpText = isAlly && slot.hp != null && slot.maxhp ? `${slot.hp}/${slot.maxhp}` : `${p}%`;
  const extra = [];
  if (slot.status) extra.push(STATUS_JA[slot.status] || slot.status);
  for (const [k, v] of Object.entries(slot.boosts || {})) extra.push(`${STAT_JA[k] || k} ${v > 0 ? "+" : ""}${v}`);
  return `<div class="kv-mon"><div class="nm">${esc(sp(slot.species))}</div>
    <div class="hp" role="img" aria-label="HP ${p}%"><span class="${hpClass(p)}" style="width:${Math.max(0, Math.min(100, p))}%"></span></div>
    <div class="sub"><span class="n">${esc(hpText)}</span>${extra.map((x) => `<span>${esc(x)}</span>`).join("")}</div></div>`;
}
function renderBoard(d) {
  const b = d.boardDisplay || { slots: {}, field: [] };
  const s = b.slots || {};
  const names = sideNames(MATCH);
  const field = (b.field || []).map((f) => {
    const owner = f.side === "ally" ? `${names[0]}: ` : f.side === "opponent" ? `${names[1]}: ` : "";
    const left = f.remaining != null ? ` 残り ${f.remaining}` : "";
    return `<span class="kv-pill">${esc(owner + fieldName(f.effect) + (f.layers ? ` ${f.layers} 枚` : "") + left)}</span>`;
  }).join("");
  $("board").innerHTML = `<div class="kv-board">
    <div><div class="kv-side-label">${esc(names[1])}</div><div class="kv-side-row">${monCard(s.opp_left, false)}${monCard(s.opp_right, false)}</div></div>
    <div><div class="kv-side-label">${esc(names[0])}</div><div class="kv-side-row">${monCard(s.ally_left, true)}${monCard(s.ally_right, true)}</div></div>
    ${field ? `<div class="kv-field">${field}</div>` : ""}</div>`;
}
function bars(rows, cls) {
  return `<ul class="kv-rows">${rows.map((r) => `<li class="${r.isPlayed ? "played" : ""}"><span class="lb" title="${esc(r.choice || "")}">${esc(r.label || r.choice)}</span>
    <span class="kv-bar ${cls || ""}"><span style="width:${Math.round(100 * (r.prob || 0))}%"></span><em>${pct(r.prob, r.prob < 0.1 ? 1 : 0)}</em></span></li>`).join("")}</ul>`;
}
function renderRead(d) {
  const a = d.analysis;
  const names = sideNames(MATCH);
  const value = d.searchValue != null ? d.searchValue : a && a.winRate;
  if (value == null && !a) {
    $("read").innerHTML = `<p class="kv-note">このターンはまだ読んでいません。</p>`
      + (STORED && CAPS.analysis ? `<button type="button" class="kv-btn" id="readOne">このターンを読む</button>` : "");
    const btn = $("readOne");
    if (btn) btn.onclick = async () => {
      try { await api(`/api/matches/${encodeURIComponent(MATCH.id)}/analyze`, { body: { decision: MOVES[CUR] } });
        btn.disabled = true; btn.textContent = "読んでいます…"; pollAnalysis(); }
      catch (e) { alert(e.message); }
    };
    return;
  }
  const foe = d.foeSearchValue != null ? d.foeSearchValue : a && a.foeWinRate;
  let html = `<div class="kv-value"><b>${pct(view(value), 1)}</b><span class="kv-dim">${esc(names[PERSP])}の勝率</span></div>`;
  if (foe != null) html += `<p class="kv-note">側 0 の読み ${pct(view(value), 1)}・側 1 の読み ${pct(view(foe), 1)}（それぞれが自分の読みで出した値）</p>`;
  if (a) {
    if (a.playedLabel) {
      html += `<p class="kv-note">実際の手: <b>${esc(a.playedLabel)}</b>${a.playedGrade ? ` <span class="kv-grade ${esc(a.playedGrade)}">${esc(GRADE_JA[a.playedGrade] || a.playedGrade)}</span>` : ""}`
        + `${a.playedRank ? `（読みの ${esc(Number(a.playedRank))} 番手${a.playedProb != null ? `・${pct(a.playedProb, 1)}` : ""}）` : ""}</p>`;
    }
    if (a.topChoices && a.topChoices.length) html += `<div class="kv-sub">${esc(names[0])}の手の配分</div>` + bars(a.topChoices);
    if (a.foeTopChoices && a.foeTopChoices.length) {
      html += `<div class="kv-sub">${esc(names[1])}の手の配分${a.foePlayedLabel ? `（実際: ${esc(a.foePlayedLabel)}）` : ""}</div>` + bars(a.foeTopChoices, "foe");
    }
    const stats = [];
    if (a.depth) stats.push(`深さ ${a.depth}`);
    if (a.nodes) stats.push(`ノード ${a.nodes}`);
    if (a.seconds) stats.push(`${a.seconds} 秒`);
    if (a.stop) stats.push(`止まり方 ${a.stop}`);
    if (stats.length) html += `<p class="kv-note">${esc(stats.join("・"))}</p>`;
    for (const note of a.ctsNotes || []) html += `<p class="kv-note">${esc(note)}</p>`;
  }
  if (d.aivat) html += `<p class="kv-note">AIVAT: 運 ${Number(d.aivat.chance || 0).toFixed(4)}・手の選び ${Number(d.aivat.action || 0).toFixed(4)}</p>`;
  $("read").innerHTML = html;
}

function effectText(e) {
  const who = e.target ? sp(e.target) : "";
  switch (e.kind) {
    case "hp":
      if (e.change != null) return `${who} HP ${e.change > 0 ? "+" : "−"}${Math.abs(e.change)}${e.changePercent != null ? `（${Math.abs(e.changePercent)}%）` : ""}${e.crit ? "・急所" : ""}`;
      if (e.hp != null && e.maxhp) return `${who} 残り ${e.hp}/${e.maxhp}`;
      if (e.hpPercent != null) return `${who} 残り ${e.hpPercent}%`;
      return `${who} の HP が変わった`;
    case "faint": return `${who} は倒れた`;
    case "ability": return `${who} の特性 ${ab(e.ability)}`;
    case "item": return `${who} の持ち物 ${it(e.item)}${e.consumed ? "（使った）" : ""}`;
    case "stat-change": return `${who} ` + Object.entries(e.changes || {}).map(([k, v]) => `${STAT_JA[k] || k} ${v > 0 ? "+" : ""}${v}`).join("・");
    case "status": return `${who} は${STATUS_JA[e.status] || e.status}`;
    case "protected": return `${who} は攻撃を防いだ`;
    case "protect-stance": return `${who} はまもりの体勢`;
    case "effectiveness": return e.value === "super" ? `${who} に効果はばつぐん` : `${who} に効果はいまひとつ`;
    case "recoil": return `${who} は反動を受けた${e.hp != null && e.maxhp ? `（残り ${e.hp}/${e.maxhp}）` : e.hpPercent != null ? `（残り ${e.hpPercent}%）` : ""}`;
    case "endured": return `${who} はこらえた`;
    case "type-change": return `${who} のタイプが ${(e.types || []).join("・")} に変わった`;
    case "field": return `${fieldName(e.effect)} ${e.active === false ? "終了" : "開始"}`;
    case "switch-out": return `${who} を戻した`;
    case "mega-done": return `${who} がメガシンカした`;
    case "log": return e.text;
    default: return `${e.kind}${who ? ` ${who}` : ""}`;
  }
}
function renderFlow(d) {
  const names = sideNames(MATCH);
  const owner = (side) => (side === "ally" ? names[0] : side === "opponent" ? names[1] : "");
  const items = (d.timeline || []).map((n) => {
    let head = "";
    switch (n.kind) {
      case "action": head = `${owner(n.side)}の ${sp(n.actor)}: ${n.move ? mv(n.move) : "行動"}`; break;
      case "mega": head = `${owner(n.side)}の ${sp(n.actor)} がメガシンカ${n.to ? `（${sp(n.to)}）` : ""}`; break;
      case "switch": head = `${owner(n.side)}: ${n.reason === "faint" ? "倒れた後に " : ""}${sp(n.actor)} を出す${n.from ? `（${sp(n.from)} と交代）` : ""}`; break;
      case "selfplay-choice": head = `${owner(n.side)}の選択: ${n.label || n.choice}`; break;
      case "turn-outcome": head = "ターン結果"; break;
      case "pre": head = "ターンの始め"; break;
      case "residual": head = "ターンの終わり"; break;
      default: head = effectText(n);
    }
    const effs = (n.effects || []).map((e) => `<li>${esc(effectText(e))}</li>`).join("");
    return `<li class="${esc(n.side || "")}"><div class="head">${esc(head)}</div>${effs ? `<ul>${effs}</ul>` : ""}</li>`;
  });
  $("flow").innerHTML = items.length ? items.join("") : `<li>このターンの流れは記録されていません。</li>`;
}

// ------------------------------------------------------------------ the CTS belief
// A turn's raw belief (SpeciesCtsBelief.to_json per species) in the summary's shape.
function fromRaw(raw) {
  if (!raw) return null;
  const species = {};
  for (const [sid, b] of Object.entries(raw)) {
    if (!b || typeof b !== "object") continue;
    const ev = b.evidence || [], skipped = b.evidenceSkipped || [];
    const applied = ev.filter((e) => e.applied);
    species[sid] = {
      items: b.itemProbs || [], abilities: b.abilityProbs || [], moves: b.moveProbs || [],
      spArchetypes: b.spProbs || [], ruledOutItems: b.excludedItems || [], ruledOutAbilities: b.excludedAbilities || [],
      joint: b.joint || [],
      evidence: { speed: applied.filter((e) => e.kind === "speed").length, damage: applied.filter((e) => e.kind === "damage").length,
        skipped: skipped.length + ev.length - applied.length, items: ev, skippedItems: skipped },
    };
  }
  return { schema: "pokeuraou-cts-belief-v1", species, worlds: [] };
}
function rawBelief() {
  const d = MATCH.decisions[MOVES[CUR]];
  return (CTS_WHEN === "turn" && d && d.ctsBelief) ? d.ctsBelief : MATCH.ctsBelief || null;
}
function renderCts() {
  const d = MATCH.decisions[MOVES[CUR]];
  const turnRaw = d && d.ctsBelief;
  const summary = CTS_WHEN === "turn" && turnRaw ? fromRaw(turnRaw) : (MATCH.ctsBeliefSummary || fromRaw(MATCH.ctsBelief));
  const box = $("ctsBox");
  if (!summary || !Object.keys(summary.species || {}).length) { box.hidden = true; return; }
  box.hidden = false;
  $("ctsWhen").innerHTML = `<button type="button" data-when="match" aria-pressed="${CTS_WHEN === "match"}">最後の時点</button>`
    + (turnRaw ? `<button type="button" data-when="turn" aria-pressed="${CTS_WHEN === "turn"}">ターン ${esc(d.turn)} の時点</button>` : "");
  const canOverride = STORED && CAPS.analysis && MATCH.ctsBelief;
  $("ctsNote").textContent = (CTS_WHEN === "turn" ? `ターン ${d.turn} までに見えたことからの推定です。` : "試合で見えたことすべてからの推定です。")
    + "持ち物・特性・技・配分の傾向の確率と、素早さの順番やダメージから読んだ手がかりを並べます。"
    + (canOverride ? "型を固定すると推定を作り直します。" : "");
  const raw = rawBelief() || {};
  const overrides = MATCH.ctsOverrides || {};
  const order = (MATCH.foeSix || []).filter((s) => summary.species[s]).concat(Object.keys(summary.species).filter((s) => !(MATCH.foeSix || []).includes(s)));
  $("ctsCards").innerHTML = order.map((sid) => ctsCard(sid, summary.species[sid], raw[sid], overrides[sid], canOverride)).join("");
  const worlds = summary.worlds || [];
  $("ctsWorlds").innerHTML = worlds.length ? `<div class="kv-worlds"><div class="kv-sub">読みで重ねた世界（相手の型の組み合わせ）</div>`
    + bars(worlds.map((w) => ({ label: `${w.label}${w.tags && w.tags.length ? `（${w.tags.join("・")}）` : ""}`, prob: w.weight })), "belief") + `</div>` : "";
}
function probRows(rows, name, cls) {
  if (!rows || !rows.length) return `<p class="kv-note">—</p>`;
  return `<ul class="kv-rows">${rows.map((r) => `<li><span class="lb">${esc(name(r.id || r.label))}${r.confirmed ? '<span class="kv-ok">確定</span>' : ""}</span>
    <span class="kv-bar ${cls || "belief"}"><span style="width:${Math.round(100 * (r.prob || 0))}%"></span><em>${pct(r.prob, r.prob < 0.1 ? 1 : 0)}</em></span></li>`).join("")}</ul>`;
}
function ctsCard(sid, s, raw, override, canOverride) {
  const badges = [];
  if (raw && raw.overrideActive) badges.push('<span class="kv-tag fmt-cts">固定中</span>');
  if (raw && raw.observedMega) badges.push('<span class="kv-tag src-video">メガシンカ</span>');
  const ev = s.evidence || {};
  const evItems = (ev.items || []).map((e) => `<li class="${e.applied ? "" : "skip"}"><span class="k">${e.kind === "speed" ? "素早さ" : "ダメージ"}</span>
    <span>${esc(e.label || "")}${e.likelihood ? ` <span class="n kv-dim">[${esc(Number(e.likelihood[0]))}–${esc(Number(e.likelihood[1]))}]</span>` : ""}${e.applied ? "" : `（使っていない${e.error ? `: ${esc(e.error)}` : ""}）`}</span></li>`);
  const skipItems = (ev.skippedItems || []).map((e) => `<li class="skip"><span class="k">${e.kind === "speed" ? "素早さ" : "ダメージ"}</span>
    <span>ターン ${esc(e.turn)}: 判断できないので外した（${esc(e.reason)}）</span></li>`);
  const joint = (s.joint || []).slice(0, 5).map((j) => ({
    label: `${j.item ? it(j.item) : "持ち物なし"} × ${ARCHETYPE_JA[j.spLabel] || j.spLabel || "?"}${j.nature ? `・${j.nature}` : ""}`, prob: j.prob }));
  const out = (s.ruledOutItems || []).map((i) => `<span class="kv-out" title="見た行動と両立しない">${esc(it(i))}</span>`).join("")
    + (s.ruledOutAbilities || []).map((a) => `<span class="kv-out" title="見た行動と両立しない">${esc(ab(a))}</span>`).join("");
  let controls = "";
  if (canOverride) {
    const cands = ((raw && raw.candidates) || []).filter((c) => c.source !== "override").slice(0, 3);
    controls = `<div class="kv-ov">${cands.map((c) => `<button type="button" class="kv-btn kv-ghost" data-ov="${esc(sid)}" data-cand="${esc(Number(c.index))}"
      title="${esc((c.moves || []).map(mv).join("・"))}">${esc(c.item ? it(c.item) : "持ち物なし")}（${pct(c.prob)}）に固定</button>`).join("")}
      <input type="text" data-ov-item="${esc(sid)}" placeholder="持ち物を入れて固定" aria-label="${esc(sp(sid))}の持ち物">
      <button type="button" class="kv-btn kv-ghost" data-ov-set="${esc(sid)}">固定</button>
      ${override ? `<button type="button" class="kv-btn kv-ghost" data-ov-reset="${esc(sid)}">推定に戻す</button>` : ""}</div>`;
  }
  return `<article class="kv-sp" aria-label="${esc(sp(sid))}">
    <h3>${esc(sp(sid))}${badges.join("")}</h3>
    <h4>持ち物</h4>${probRows(s.items, it)}
    ${out ? `<h4>外れた候補</h4><div>${out}</div>` : ""}
    <h4>特性</h4>${probRows(s.abilities, ab)}
    <h4>技</h4>${probRows(s.moves, mv)}
    <h4>配分の傾向</h4>${probRows((s.spArchetypes || []).map((r) => ({ id: r.label, prob: r.prob })), (k) => ARCHETYPE_JA[k] || k)}
    ${joint.length ? `<h4>持ち物と配分の組み合わせ</h4>${bars(joint, "belief")}` : ""}
    <h4>手がかり（素早さ ${esc(Number(ev.speed || 0))}・ダメージ ${esc(Number(ev.damage || 0))}${ev.skipped ? `・外した ${esc(Number(ev.skipped))}` : ""}）</h4>
    ${evItems.length || skipItems.length ? `<ul class="kv-ev">${evItems.join("")}${skipItems.join("")}</ul>` : `<p class="kv-note">まだありません</p>`}
    ${controls}</article>`;
}
$("ctsWhen").addEventListener("click", (e) => {
  const b = e.target.closest("[data-when]"); if (!b) return;
  CTS_WHEN = b.dataset.when; renderCts();
});
async function override(body) {
  try {
    const res = await api(`/api/matches/${encodeURIComponent(MATCH.id)}/cts-override`, { body });
    const keep = CUR; show(res.match, true, null, true); CUR = keep; renderTurn(); renderCts();
  } catch (e) { alert(`型を固定できませんでした: ${e.message}`); }
}
$("ctsCards").addEventListener("click", (e) => {
  const b = e.target.closest("button"); if (!b) return;
  if (b.dataset.ov) override({ species: b.dataset.ov, candidateIndex: Number(b.dataset.cand) });
  else if (b.dataset.ovReset) override({ species: b.dataset.ovReset, reset: true });
  else if (b.dataset.ovSet) {
    const input = document.querySelector(`[data-ov-item="${CSS.escape(b.dataset.ovSet)}"]`);
    const text = (input && input.value || "").trim(); if (!text) return;
    const items = (MATCH.names && MATCH.names.items) || {};
    const id = Object.keys(items).find((k) => items[k] === text) || text.toLowerCase().replace(/[^a-z0-9]/g, "");
    override({ species: b.dataset.ovSet, item: id });
  }
});

// ------------------------------------------------------------------ the sheets
function renderSheets() {
  const sheets = MATCH.teamSheets || [];
  $("sheets").innerHTML = sheets.map((sh, s) => `<div><h3>${esc(sh.name || sideNames(MATCH)[s])}</h3><ul>${(sh.sheet || []).map((m) =>
    `<li><b>${esc(sp(m.species))}</b>${m.item ? ` @ ${esc(it(m.item))}` : ""}${m.ability ? `・${esc(ab(m.ability))}` : ""}<br><span class="kv-dim">${esc((m.moves || []).map(mv).join("・"))}</span></li>`).join("")}</ul></div>`).join("");
  $("sheetsBox").hidden = !sheets.length;
}

// ------------------------------------------------------------------ files
async function importPayloads(payloads) {
  const saved = [];
  for (const p of payloads) {
    const res = await api("/api/matches/import", { body: { match: p } });
    saved.push(res);
  }
  await loadList();
  if (saved.length) show(saved[saved.length - 1].match, true, saved[saved.length - 1].evalCurve);
}
$("fileInput").addEventListener("change", async (e) => {
  const file = e.target.files && e.target.files[0]; e.target.value = "";
  if (!file) return;
  const text = await file.text();
  let payloads = [];
  try {
    const trimmed = text.trim();
    if (trimmed.startsWith("{") && !/\}\s*\n\s*\{/.test(trimmed)) payloads = [JSON.parse(trimmed)];
    else payloads = trimmed.split(/\r?\n/).filter((l) => l.trim()).map((l) => JSON.parse(l));
  } catch (err) { alert(`JSON を読めませんでした: ${err.message}`); return; }
  if (!payloads.length) return;
  const v2 = payloads.filter((p) => p && p.schema === "pokeuraou-match-v2");
  if (payloads.length === 1 && v2.length === 1 && !CAPS.server) { show(v2[0], false); return; }
  if (!CAPS.server) {
    if (v2.length) { show(v2[0], false); return; }
    alert("この棋譜を変換するにはサーバが要ります（pokeuraou-match-v2 のファイルはそのまま開けます）。");
    return;
  }
  if (payloads.length === 1 && v2.length === 1) { show(v2[0], false); return; }
  if (payloads.length > 50 && !confirm(`${payloads.length} 局あります。最初の 50 局を取り込みます。`)) return;
  try { await importPayloads(payloads.slice(0, 50)); }
  catch (err) { alert(`取り込めませんでした: ${err.message}`); }
});

// ------------------------------------------------------------------ start
(async function init() {
  await loadList();
  if (HASH.id && CAPS.server) await openStored(HASH.id);
})().catch((e) => { document.body.insertAdjacentHTML("beforeend", `<p class="kv-note">${esc(e.message)}</p>`); });
})();
