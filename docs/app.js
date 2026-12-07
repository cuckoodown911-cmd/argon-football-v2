/* Argon 純足球情報與賽果預測引擎 v2 — 雙向互動網站前端邏輯 */

(() => {
  "use strict";

  const STATE = {
    data: null,
    liveRequests: [],
    feedFilter: "all",
    predLeague: "ALL",
    predSearch: "",
    ratingsLeague: "ALL",
    ratingsSort: "power_index",
  };

  function escHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  /* 簡易安全 Markdown 轉 HTML（供引擎回覆與分析文章使用） */
  function renderSimpleMarkdown(md) {
    const lines = String(md || "").split(/\r?\n/);
    let html = "";
    let inList = false;

    const inlineFmt = (txt) =>
      escHtml(txt)
        .replace(/`([^`]+)`/g, "<code>$1</code>")
        .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");

    for (const raw of lines) {
      const line = raw.trim();
      if (!line) {
        if (inList) {
          html += "</ul>";
          inList = false;
        }
        continue;
      }
      if (line.startsWith("#### ")) {
        if (inList) { html += "</ul>"; inList = false; }
        html += `<h4>${inlineFmt(line.slice(5))}</h4>`;
      } else if (line.startsWith("### ")) {
        if (inList) { html += "</ul>"; inList = false; }
        html += `<h3>${inlineFmt(line.slice(4))}</h3>`;
      } else if (line.startsWith("- ")) {
        if (!inList) { html += "<ul>"; inList = true; }
        html += `<li>${inlineFmt(line.slice(2))}</li>`;
      } else {
        if (inList) { html += "</ul>"; inList = false; }
        html += `<p style="margin:6px 0;">${inlineFmt(line)}</p>`;
      }
    }
    if (inList) html += "</ul>";
    return html;
  }

  /* 瀏覽器端輕量 Dixon-Coles 波膽即時計算（100% 獨立於賠率） */
  function simulateDixonColes(lamH, lamA, rho = -0.10, maxG = 8) {
    const pmf = (k, lam) => {
      let fact = 1;
      for (let i = 2; i <= k; i++) fact *= i;
      return (Math.exp(-lam) * Math.pow(lam, k)) / fact;
    };
    const pH = Array.from({ length: maxG + 1 }, (_, k) => pmf(k, lamH));
    const pA = Array.from({ length: maxG + 1 }, (_, k) => pmf(k, lamA));
    const mat = [];
    let total = 0;
    for (let h = 0; h <= maxG; h++) {
      const row = [];
      for (let a = 0; a <= maxG; a++) {
        let p = pH[h] * pA[a];
        if (h === 0 && a === 0) p *= Math.max(0.05, 1 - lamH * lamA * rho);
        else if (h === 0 && a === 1) p *= Math.max(0.05, 1 + lamH * rho);
        else if (h === 1 && a === 0) p *= Math.max(0.05, 1 + lamA * rho);
        else if (h === 1 && a === 1) p *= Math.max(0.05, 1 - rho);
        row.push(p);
        total += p;
      }
      mat.push(row);
    }
    let home = 0, draw = 0, away = 0, over25 = 0;
    const scores = [];
    for (let h = 0; h <= maxG; h++) {
      for (let a = 0; a <= maxG; a++) {
        const p = mat[h][a] / total;
        if (h > a) home += p;
        else if (h === a) draw += p;
        else away += p;
        if (h + a >= 3) over25 += p;
        scores.push({ score: `${h}:${a}`, pct: (p * 100).toFixed(1) });
      }
    }
    scores.sort((x, y) => parseFloat(y.pct) - parseFloat(x.pct));
    return { home, draw, away, over25, top3: scores.slice(0, 3) };
  }

  /* 載入主數據 site_data.json + 同步抓取 GitHub Issues 雙向即時請求串 */
  async function init() {
    try {
      const resp = await fetch(`./data/site_data.json?t=${Date.now()}`);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      STATE.data = await resp.json();
    } catch (err) {
      document.getElementById("feed-container").innerHTML =
        `<div class="empty-state">暫時未能載入數據包（${escHtml(err.message)}），請稍後重新整理。</div>`;
      return;
    }

    renderMastheadAndKpis();
    populateTeamSelectors();
    renderPredictionLeaguePills();
    renderPredictions();
    renderRatings();
    renderEvolution();
    renderFeed();
    bindEvents();
    fetchLiveRequestsFromGitHub();
  }

  function renderMastheadAndKpis() {
    const { meta, evolution, predictions, ratings } = STATE.data;
    document.getElementById("meta-updated").textContent = meta.updated_at_hkt || "—";
    if (meta.google_sheet_url) {
      const a = document.getElementById("link-gsheet");
      a.href = meta.google_sheet_url;
      a.style.display = "inline";
    }
    if (meta.issues_url) {
      document.getElementById("link-repo").href = meta.issues_url;
    }

    document.getElementById("kpi-rps").textContent = Number(evolution.rps_1x2).toFixed(4);
    document.getElementById("kpi-rps-skill").textContent =
      `跑贏歷史先驗 ${evolution.rps_skill_vs_prior_pct >= 0 ? "+" : ""}${evolution.rps_skill_vs_prior_pct}% ｜ 勝舊版 v1 +${evolution.rps_skill_vs_v1_pct}%`;

    document.getElementById("kpi-xg-mae").textContent =
      evolution.xg_mae !== null ? Number(evolution.xg_mae).toFixed(3) : "—";
    document.getElementById("kpi-matches-oos").textContent =
      `嚴格樣本外測試 ${evolution.matches_evaluated} 場（命中率 ${evolution.accuracy_1x2_pct}%）`;

    document.getElementById("kpi-upcoming").textContent = `${predictions.length} 場`;
    document.getElementById("kpi-teams").textContent = `36 聯賽／${ratings.length} 強`;
    const ep = meta.evolved_params;
    document.getElementById("kpi-params-short").textContent =
      `半衰期 ${ep.half_life_days} 日 ｜ xG 權重 ${ep.xg_blend_weight} ｜ L2 ${ep.l2_regularization}`;
  }

  function getDirectToken() {
    try {
      return (localStorage.getItem("argon_v2_gh_token") || "").trim();
    } catch (_) {
      return "";
    }
  }

  function updateDirectModeBanner() {
    const el = document.getElementById("direct-mode-status");
    const inp = document.getElementById("direct-gh-token");
    const tok = getDirectToken();
    if (inp && tok && !inp.value) inp.value = tok;
    if (el) {
      el.textContent = tok
        ? "私人直連模式：已啟用（送出請求與追問免跳轉 GitHub，直接喺本頁收發）"
        : "私人直連模式：未啟用（點此貼上專屬連線碼，免跳轉 GitHub 直接喺網頁收發）";
    }
  }

  function populateTeamSelectors() {
    const leagueSel = document.getElementById("req-league");
    const homeSel = document.getElementById("req-home");
    const awaySel = document.getElementById("req-away");
    const top5Wrap = document.getElementById("top5-selector-wrap");
    const customBox = document.getElementById("custom-team-inputs");
    const prevBox = document.getElementById("instant-preview-box");
    const actionWrap = document.getElementById("req-action-wrap");
    const hkjcDrawer = document.getElementById("req-hkjc-drawer");
    const notesBox = document.getElementById("req-notes");
    const globalSel = document.getElementById("req-global-league");
    const otherWrap = document.getElementById("custom-other-league-wrap");

    STATE.scopeMode = "top5";

    const applyScopeUI = () => {
      const isGlobal = STATE.scopeMode === "global";
      const isFree = STATE.scopeMode === "free_qa";
      if (actionWrap) actionWrap.style.display = isFree ? "none" : "block";
      if (top5Wrap) top5Wrap.style.display = (!isGlobal && !isFree) ? "block" : "none";
      if (customBox) customBox.style.display = isGlobal ? "block" : "none";
      if (prevBox) prevBox.style.display = (!isGlobal && !isFree) ? "block" : "none";
      if (hkjcDrawer) hkjcDrawer.style.display = isFree ? "none" : "block";
      if (notesBox) {
        notesBox.placeholder = isFree
          ? "隨便用粵語或英文問任何足球問題（例如：點解巴蜀咁多利好馬會都係開 -0.5？／今晚歐聯阿仙奴有冇傷停輪換？）"
          : "例如：請刷新今場官方 22 人正選，檢查主力前鋒缺陣與體能影響…";
        notesBox.style.minHeight = isFree ? "120px" : "76px";
      }
      if (isGlobal && otherWrap && globalSel) {
        otherWrap.style.display = globalSel.value === "CUSTOM_OTHER" ? "block" : "none";
      }
    };

    document.querySelectorAll("#scope-mode-switch .pill-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        STATE.scopeMode = btn.dataset.scope;
        document.querySelectorAll("#scope-mode-switch .pill-btn").forEach((b) => b.classList.toggle("active", b === btn));
        applyScopeUI();
      });
    });

    if (globalSel && otherWrap) {
      globalSel.addEventListener("change", () => {
        otherWrap.style.display = globalSel.value === "CUSTOM_OTHER" ? "block" : "none";
      });
    }

    const saveBtn = document.getElementById("btn-save-token");
    if (saveBtn) {
      saveBtn.addEventListener("click", () => {
        const val = (document.getElementById("direct-gh-token").value || "").trim();
        try {
          if (val) localStorage.setItem("argon_v2_gh_token", val);
          else localStorage.removeItem("argon_v2_gh_token");
        } catch (_) {}
        updateDirectModeBanner();
        renderFeed();
      });
    }
    updateDirectModeBanner();

    const updateTeams = () => {
      const lg = leagueSel.value;
      const teams = STATE.data.ratings
        .filter((t) => t.league === lg)
        .sort((a, b) => a.rank - b.rank);
      const opts = teams
        .map((t) => `<option value="${escHtml(t.team_id)}">${t.rank}. ${escHtml(t.team_zh)}（戰力 ${t.power_index >= 0 ? "+" : ""}${t.power_index.toFixed(2)}）</option>`)
        .join("");
      homeSel.innerHTML = opts;
      awaySel.innerHTML = opts;
      if (teams.length >= 2) {
        homeSel.selectedIndex = 0;
        awaySel.selectedIndex = 1;
      }
      updateInstantPreview();
    };

    leagueSel.addEventListener("change", updateTeams);
    homeSel.addEventListener("change", updateInstantPreview);
    awaySel.addEventListener("change", updateInstantPreview);
    updateTeams();
    applyScopeUI();
  }

  function updateInstantPreview() {
    const lg = document.getElementById("req-league").value;
    const hId = document.getElementById("req-home").value;
    const aId = document.getElementById("req-away").value;
    const base = STATE.data.league_baselines[lg];
    const hp = STATE.data.ratings.find((t) => t.league === lg && t.team_id === hId);
    const ap = STATE.data.ratings.find((t) => t.league === lg && t.team_id === aId);
    if (!base || !hp || !ap) return;

    const lamH = Math.max(0.25, Math.min(4.2, base.base_away_rate * base.home_advantage * hp.home_attack * ap.away_defense));
    const lamA = Math.max(0.25, Math.min(4.2, base.base_away_rate * ap.away_attack * hp.home_defense));
    const sim = simulateDixonColes(lamH, lamA, STATE.data.meta.evolved_params.rho);

    document.getElementById("prev-lambda").textContent = `預期入球 ${lamH.toFixed(2)} : ${lamA.toFixed(2)}`;
    document.getElementById("prev-bar-h").style.width = `${(sim.home * 100).toFixed(1)}%`;
    document.getElementById("prev-bar-d").style.width = `${(sim.draw * 100).toFixed(1)}%`;
    document.getElementById("prev-bar-a").style.width = `${(sim.away * 100).toFixed(1)}%`;
    document.getElementById("prev-ph").textContent = `主 ${(sim.home * 100).toFixed(1)}%`;
    document.getElementById("prev-pd").textContent = `和 ${(sim.draw * 100).toFixed(1)}%`;
    document.getElementById("prev-pa").textContent = `客 ${(sim.away * 100).toFixed(1)}%`;
    document.getElementById("prev-scores").innerHTML =
      sim.top3.map((s) => `<span class="score-chip mono">${s.score} (${s.pct}%)</span>`).join("") +
      `<span class="score-chip mono">大2.5 ${(sim.over25 * 100).toFixed(1)}%</span>`;
  }

  /* 抓取 GitHub Issues 雙向即時請求與引擎回覆 */
  async function fetchLiveRequestsFromGitHub() {
    const repo = STATE.data?.meta?.repo;
    if (!repo) return;
    const btn = document.getElementById("btn-refresh-live");
    if (btn) btn.textContent = "同步中…";
    try {
      const r = await fetch(`https://api.github.com/repos/${repo}/issues?labels=analysis-request&state=all&per_page=15`);
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const issues = await r.json();
      const enriched = await Promise.all(
        issues.slice(0, 10).map(async (iss) => {
          let comments = [];
          if (iss.comments > 0 && iss.comments_url) {
            try {
              const cr = await fetch(iss.comments_url);
              if (cr.ok) comments = await cr.json();
            } catch (_) {}
          }
          return {
            number: iss.number,
            title: iss.title,
            body: iss.body || "",
            created_at: iss.created_at,
            html_url: iss.html_url,
            completed: (iss.labels || []).some((l) => l.name === "completed"),
            replies: comments.map((c) => ({
              author: c.user?.login || "Argon 引擎",
              created_at: c.created_at,
              body: c.body || "",
            })),
          };
        })
      );
      STATE.liveRequests = enriched;
      renderFeed();
    } catch (_) {
      // 離線或限流時安全保留靜態 posts，不中斷介面
    } finally {
      if (btn) btn.textContent = "刷新即時回覆";
    }
  }

  function renderFeed() {
    const container = document.getElementById("feed-container");
    const items = [];

    if (STATE.feedFilter === "all" || STATE.feedFilter === "requests") {
      for (const req of STATE.liveRequests) {
        items.push({
          kind: "request",
          ts: req.created_at || "",
          data: req,
        });
      }
    }

    if (STATE.feedFilter === "all" || STATE.feedFilter === "posts") {
      for (const p of STATE.data.posts || []) {
        items.push({
          kind: "post",
          ts: p.published_at_utc || "",
          data: p,
        });
      }
    }

    items.sort((a, b) => String(b.ts).localeCompare(String(a.ts)));

    if (!items.length) {
      container.innerHTML = `<div class="empty-state">暫無符合條件嘅動態或請求紀錄；你可以喺左邊表單送出第一條分析請求。</div>`;
      return;
    }

    container.innerHTML = items
      .map((item) => {
        if (item.kind === "post") {
          const p = item.data;
          const tagsHtml = (p.tags || []).map((t) => `<span class="badge">${escHtml(t)}</span>`).join(" ");
          const repo = STATE.data.meta.repo;
          const qaUrl = p.source_issue_number
            ? `https://github.com/${repo}/issues/${p.source_issue_number}#new_comment_field`
            : `https://github.com/${repo}/issues/new?labels=analysis-request&title=${encodeURIComponent("[追問] " + p.title)}&body=${encodeURIComponent("關於呢篇分析我想追問：\n\n")}`;
          return `
            <article class="post-item">
              <div class="post-meta">
                <div>
                  <span class="badge badge-pine">${escHtml(p.category || "純足球分析")}</span>
                  ${tagsHtml}
                  ${p.source_issue_number ? `<span class="badge mono">回應請求 #${p.source_issue_number}</span>` : ""}
                </div>
                <span class="mono">${escHtml(p.published_at_hkt || "")}</span>
              </div>
              <h3 class="post-title">${escHtml(p.title)}</h3>
              <p class="post-summary">${escHtml(p.summary_zh)}</p>
              <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
                <details style="flex:1;">
                  <summary style="cursor:pointer;font-size:0.84rem;font-weight:600;color:var(--accent-pine);">展開完整純足球分析報告</summary>
                  <div class="post-body">${renderSimpleMarkdown(p.body_markdown)}</div>
                </details>
                <a class="btn btn-secondary btn-sm" href="${escHtml(qaUrl)}" target="_blank" rel="noopener">留言追問 ↗</a>
              </div>
            </article>
          `;
        } else {
          const r = item.data;
          const statusBadge = r.completed
            ? `<span class="badge badge-pine">雲端引擎已完成並回覆</span>`
            : `<span class="badge badge-ochre">雲端排隊／運算中…</span>`;
          const latestReply = r.replies.length ? r.replies[r.replies.length - 1] : null;
          const timeStr = r.created_at ? new Date(r.created_at).toLocaleString("zh-HK", { hour12: false }) : "";
          return `
            <article class="post-item">
              <div class="post-meta">
                <div>
                  <span class="badge mono">用戶請求 #${r.number}</span>
                  ${statusBadge}
                </div>
                <a class="link-subtle mono" href="${escHtml(r.html_url)}" target="_blank" rel="noopener">${escHtml(timeStr)} ↗</a>
              </div>
              <h3 class="post-title">${escHtml(r.title)}</h3>
              ${
                latestReply
                  ? `<div class="post-body">${renderSimpleMarkdown(latestReply.body)}</div>`
                  : `<p class="post-summary">請求已送達雲端引擎，通常 45–90 秒內自動完成分析並貼出回覆，請稍後點擊上方「刷新即時回覆」。</p>`
              }
              <div style="margin-top:10px;">
                ${
                  getDirectToken()
                    ? `<div class="inline-reply-box" style="display:flex;gap:6px;">
                        <input type="text" placeholder="直接喺度打追問問題（例如：點解讓到 -0.5？／刷新正選）" />
                        <button type="button" class="btn btn-secondary btn-sm btn-inline-reply" data-issue="${r.number}" style="white-space:nowrap;">站內直接追問</button>
                      </div>`
                    : `<div style="text-align:right;"><a class="btn btn-secondary btn-sm" href="${escHtml(r.html_url)}#new_comment_field" target="_blank" rel="noopener">繼續追問此場（雲端自動回覆）↗</a></div>`
                }
              </div>
            </article>
          `;
        }
      })
      .join("");
  }

  function renderPredictionLeaguePills() {
    const wrap = document.getElementById("pred-league-filters");
    if (!wrap || !STATE.data) return;
    const counts = {};
    const names = {};
    for (const p of STATE.data.predictions || []) {
      counts[p.league] = (counts[p.league] || 0) + 1;
      names[p.league] = p.league_zh || p.league;
    }
    const sorted = Object.entries(counts).sort((a, b) => b[1] - a[1]);
    const total = (STATE.data.predictions || []).length;
    const pills = [
      `<button class="pill-btn ${STATE.predLeague === "ALL" ? "active" : ""}" data-league="ALL">全部全球賽程 (${total})</button>`,
      ...sorted.map(
        ([lg, cnt]) =>
          `<button class="pill-btn ${STATE.predLeague === lg ? "active" : ""}" data-league="${escHtml(lg)}">${escHtml(names[lg])} (${cnt})</button>`
      ),
    ];
    wrap.innerHTML = pills.join("");
    wrap.querySelectorAll(".pill-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        STATE.predLeague = btn.dataset.league;
        renderPredictionLeaguePills();
        renderPredictions();
      });
    });
  }

  function renderPredictions() {
    const grid = document.getElementById("predictions-grid");
    const q = STATE.predSearch.trim().toLowerCase();
    const list = (STATE.data.predictions || []).filter((p) => {
      if (STATE.predLeague !== "ALL" && p.league !== STATE.predLeague) return false;
      if (q) {
        const hay = `${p.home_name_zh} ${p.away_name_zh} ${p.home_team} ${p.away_team} ${p.league_zh}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    if (!list.length) {
      grid.innerHTML = `<div class="empty-state" style="grid-column:1/-1;">目前篩選條件下暫無未開波賽事。</div>`;
      return;
    }

    grid.innerHTML = list
      .map((p, idx) => {
        const xiBadge = p.official_xi_confirmed
          ? `<span class="badge badge-pine">官方22人正選已核實</span>`
          : `<span class="badge">賽前預估（待官方正選）</span>`;
        const top3 = (p.top_scorelines || []).slice(0, 3)
          .map((s) => `<span class="score-chip mono">${escHtml(s.score)} (${s.prob_pct}%)</span>`)
          .join("");
        const ahEntries = Object.entries(p.ah_home_fair_table || {});
        const bestAh = ahEntries.length
          ? ahEntries.reduce((best, cur) =>
              Math.abs(cur[1].effective_home_prob - 0.5) < Math.abs(best[1].effective_home_prob - 0.5) ? cur : best
            )
          : null;
        const ahSummary = bestAh
          ? `主 ${bestAh[0]}（主贏面 ${(bestAh[1].effective_home_prob * 100).toFixed(1)}%）`
          : "—";

        const allNotes = [...(p.home_lineup_notes || []), ...(p.away_lineup_notes || []), ...(p.tactical_notes_zh || [])];
        const attrH = Object.entries(p.attribution_home || {})
          .map(([k, v]) => `${escHtml(k)} ${v >= 0 ? "+" : ""}${v}%`).join(" ｜ ");
        const attrA = Object.entries(p.attribution_away || {})
          .map(([k, v]) => `${escHtml(k)} ${v >= 0 ? "+" : ""}${v}%`).join(" ｜ ");

        return `
          <article class="match-card" data-pred-idx="${idx}">
            <div class="match-head">
              <div>
                <span class="badge">${escHtml(p.league_zh)}</span>
                ${xiBadge}
              </div>
              <span class="mono">${escHtml(p.kickoff_hkt || p.match_date)}</span>
            </div>
            <div class="match-teams">
              <div class="team-pair">${escHtml(p.home_name_zh)} vs ${escHtml(p.away_name_zh)}</div>
              <div class="lambda-pill mono">λ ${p.lambda_home.toFixed(2)} : ${p.lambda_away.toFixed(2)}</div>
            </div>
            <div class="prob-bar">
              <div class="prob-seg-h" style="width:${(p.prob_home_win * 100).toFixed(1)}%"></div>
              <div class="prob-seg-d" style="width:${(p.prob_draw * 100).toFixed(1)}%"></div>
              <div class="prob-seg-a" style="width:${(p.prob_away_win * 100).toFixed(1)}%"></div>
            </div>
            <div class="prob-legend mono">
              <span>主 ${(p.prob_home_win * 100).toFixed(1)}%</span>
              <span>和 ${(p.prob_draw * 100).toFixed(1)}%</span>
              <span>客 ${(p.prob_away_win * 100).toFixed(1)}%</span>
            </div>
            <div class="score-row">
              ${top3}
              <span class="score-chip mono">大2.5 ${(p.prob_over_25 * 100).toFixed(1)}%</span>
              <span class="score-chip mono">BTTS ${(p.prob_btts_yes * 100).toFixed(1)}%</span>
            </div>
            <div style="font-size:0.83rem;color:var(--ink-secondary);">
              <strong>公平讓球線：</strong><span class="mono">${escHtml(ahSummary)}</span> ｜ ${escHtml(p.confidence_band_zh)}
            </div>

            <details style="margin-top:10px;">
              <summary style="cursor:pointer;font-size:0.82rem;font-weight:600;color:var(--accent-pine);">展開陣容歸因與可選馬會派彩計算機</summary>
              <div class="detail-panel">
                <ul style="margin:0 0 8px;padding-left:18px;">
                  ${allNotes.map((n) => `<li>${escHtml(n)}</li>`).join("") || "<li>標準對手修正戰力模型推算</li>"}
                </ul>
                ${attrH ? `<div class="mono" style="font-size:0.76rem;">主隊修正：${attrH}</div>` : ""}
                ${attrA ? `<div class="mono" style="font-size:0.76rem;margin-top:2px;">客隊修正：${attrA}</div>` : ""}

                <div class="hkjc-mini">
                  <div style="font-weight:600;font-size:0.79rem;color:var(--ink-primary);">可選：以已鎖定純足球機率檢核馬會派彩（絕不影響預測）</div>
                  <div class="hkjc-mini-grid">
                    <select class="ov-mkt">
                      <option value="AH">讓球 AH</option>
                      <option value="OU">大細 OU</option>
                    </select>
                    <select class="ov-side">
                      <option value="home">主 / 大</option>
                      <option value="away">客 / 細</option>
                    </select>
                    <input type="number" step="0.25" class="ov-line" value="-0.5" placeholder="盤口" />
                    <input type="number" step="0.01" class="ov-odds" value="1.85" placeholder="賠率" />
                    <button type="button" class="btn btn-secondary btn-sm btn-calc-ev" data-pid="${escHtml(p.prediction_id)}">試算</button>
                  </div>
                  <div class="ov-result mono" style="margin-top:6px;font-size:0.78rem;color:var(--ink-secondary);"></div>
                </div>
              </div>
            </details>

            <div class="match-actions">
              <span style="font-size:0.78rem;color:var(--ink-muted);">戰力差 ${(p.home_power_index - p.away_power_index >= 0 ? "+" : "")}${(p.home_power_index - p.away_power_index).toFixed(3)}</span>
              <button type="button" class="btn btn-secondary btn-sm btn-prefill-req"
                data-lg="${escHtml(p.league)}" data-lg-zh="${escHtml(p.league_zh)}"
                data-h="${escHtml(p.home_team)}" data-h-zh="${escHtml(p.home_name_zh)}"
                data-a="${escHtml(p.away_team)}" data-a-zh="${escHtml(p.away_name_zh)}">
                要求刷新此場正選分析 →
              </button>
            </div>
          </article>
        `;
      })
      .join("");
  }

  function evaluateOverlayClient(pred, mkt, side, line, odds) {
    if (mkt === "AH") {
      const key = `${line > 0 ? "+" : ""}${line}`;
      const row = pred.ah_home_fair_table?.[key] || pred.ah_home_fair_table?.[`${line}`];
      if (!row) return `讓球線 ${key} 超出預設範圍（支援 -1.5 至 +1.5）`;
      let ev, prob, fair;
      if (side === "home") {
        ev = row.p_win * (odds - 1) + row.p_half_win * (odds - 1) * 0.5 - row.p_half_loss * 0.5 - row.p_loss;
        prob = row.effective_home_prob;
        fair = row.fair_home_odds;
      } else {
        ev = row.p_loss * (odds - 1) + row.p_half_loss * (odds - 1) * 0.5 - row.p_half_win * 0.5 - row.p_win;
        prob = row.effective_away_prob;
        fair = row.fair_away_odds;
      }
      const evPct = (ev * 100).toFixed(2);
      return `獨立有效贏面 ${(prob * 100).toFixed(1)}%（公平賠率 ${fair}）｜對比馬會 ${odds} 期望值：${ev >= 0 ? "+" : ""}${evPct}%`;
    } else {
      const key = `${line}`;
      const row = pred.ou_fair_table?.[key];
      if (!row) return `入球線 ${key} 超出預設範圍（支援 1.5 至 3.5）`;
      let ev, prob, fair;
      if (side === "home") {
        ev = row.p_over * (odds - 1) + row.p_half_over * (odds - 1) * 0.5 - row.p_half_under * 0.5 - row.p_under;
        prob = row.effective_over_prob;
        fair = row.fair_over_odds;
      } else {
        ev = row.p_under * (odds - 1) + row.p_half_under * (odds - 1) * 0.5 - row.p_half_over * 0.5 - row.p_over;
        prob = row.effective_under_prob;
        fair = row.fair_under_odds;
      }
      const evPct = (ev * 100).toFixed(2);
      return `獨立有效贏面 ${(prob * 100).toFixed(1)}%（公平賠率 ${fair}）｜對比馬會 ${odds} 期望值：${ev >= 0 ? "+" : ""}${evPct}%`;
    }
  }

  function renderRatings() {
    const tbody = document.getElementById("ratings-tbody");
    let rows = (STATE.data.ratings || []).filter(
      (r) => STATE.ratingsLeague === "ALL" || r.league === STATE.ratingsLeague
    );
    const key = STATE.ratingsSort;
    rows = [...rows].sort((a, b) => (key === "defense" ? a[key] - b[key] : b[key] - a[key]));

    tbody.innerHTML = rows
      .map((r) => {
        const badgeCls =
          r.radar_code === "over" ? "badge-crimson" : r.radar_code === "under" ? "badge-pine" : "";
        return `
          <tr>
            <td>${escHtml(r.league_zh)}</td>
            <td class="mono">${r.rank}</td>
            <td><strong>${escHtml(r.team_zh)}</strong></td>
            <td class="num-col mono">${r.power_index >= 0 ? "+" : ""}${r.power_index.toFixed(3)}</td>
            <td class="num-col mono">${r.attack.toFixed(2)}</td>
            <td class="num-col mono">${r.defense.toFixed(2)}</td>
            <td class="num-col mono">${r.recent_xg_for.toFixed(2)} / ${r.recent_xg_against.toFixed(2)}</td>
            <td class="num-col mono">${r.finishing_luck_delta >= 0 ? "+" : ""}${r.finishing_luck_delta.toFixed(2)}</td>
            <td class="num-col mono">${r.corners_for_avg.toFixed(1)}</td>
            <td class="num-col mono">${r.sot_ratio_pct.toFixed(1)}%</td>
            <td><span class="badge ${badgeCls}">${escHtml(r.radar_zh)}</span></td>
          </tr>
        `;
      })
      .join("");
  }

  function renderEvolution() {
    const { evolution, meta, ledger } = STATE.data;
    document.getElementById("evo-league-tbody").innerHTML = (evolution.per_league || [])
      .map(
        (lg) => `
        <tr>
          <td><strong>${escHtml(lg.league_zh)}</strong></td>
          <td class="num-col mono">${Math.round(lg.matches)}</td>
          <td class="num-col mono"><strong>${Number(lg.rps).toFixed(4)}</strong></td>
          <td class="num-col mono">${Number(lg.v1_poisson_rps).toFixed(4)}</td>
          <td class="num-col mono" style="color:var(--accent-pine);">+${Number(lg.skill_vs_v1_pct).toFixed(2)}%</td>
          <td class="num-col mono">${Number(lg.ou25_brier).toFixed(4)}</td>
        </tr>`
      )
      .join("");

    const ep = meta.evolved_params;
    document.getElementById("evo-params-list").innerHTML = `
      <ul style="margin:0;padding-left:18px;font-size:0.88rem;line-height:1.9;">
        <li><strong>時間衰減半衰期</strong>：<span class="mono">${ep.half_life_days} 日</span></li>
        <li><strong>真實 xG 與入球融合權重</strong>：<span class="mono">${ep.xg_blend_weight}</span></li>
        <li><strong>L2 先驗收縮強度</strong>：<span class="mono">${ep.l2_regularization}</span></li>
        <li><strong>Dixon-Coles 低比數相關係數 ρ</strong>：<span class="mono">${ep.rho}</span></li>
        <li><strong>1X2 對稱溫度校準</strong>：<span class="mono">${ep.temperature_1x2}</span></li>
        <li><strong>1X2 Brier / Log-Loss</strong>：<span class="mono">${evolution.brier_1x2} / ${evolution.logloss_1x2}</span></li>
      </ul>
    `;

    document.getElementById("ledger-tbody").innerHTML = (ledger || [])
      .map((row) => {
        const st = row.settlement || {};
        const statusHtml = row.settled
          ? `<span class="badge badge-pine">已核銷</span>`
          : `<span class="badge">待完場</span>`;
        return `
          <tr>
            <td class="mono">${escHtml(row.match_date)}</td>
            <td>${escHtml(row.league_zh)}</td>
            <td><strong>${escHtml(row.home_name_zh)} vs ${escHtml(row.away_name_zh)}</strong></td>
            <td>${row.official_xi_confirmed ? "已核實" : "賽前預估"}</td>
            <td class="num-col mono">${Number(row.lambda_home).toFixed(2)} : ${Number(row.lambda_away).toFixed(2)}</td>
            <td class="num-col mono">${(row.prob_home_win * 100).toFixed(0)} / ${(row.prob_draw * 100).toFixed(0)} / ${(row.prob_away_win * 100).toFixed(0)}</td>
            <td>${statusHtml}</td>
            <td class="num-col mono">${escHtml(st.actual_score || "—")}</td>
            <td class="num-col mono">${st.rps_1x2 !== undefined ? st.rps_1x2 : "—"}</td>
            <td style="white-space:normal;min-width:200px;">${escHtml(st.diagnosis_zh || "已鎖定開波前預測，待完場自動核銷")}</td>
          </tr>
        `;
      })
      .join("");
  }

  function bindEvents() {
    /* 主分頁切換 */
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.tab;
        document.querySelectorAll(".nav-tab").forEach((b) => b.classList.toggle("active", b === btn));
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `panel-${target}`));
      });
    });

    /* 請求類型切換顯示隊伍選單 */
    const actSel = document.getElementById("req-action");
    const matchBox = document.getElementById("match-selector-fields");
    actSel.addEventListener("change", () => {
      matchBox.style.display = actSel.value === "match" ? "block" : "none";
    });

    /* 提交分析請求／自由提問：已啟用私人直連時直接 API 送出免跳轉並自動輪詢，否則開啟預填頁 */
    document.getElementById("analysis-request-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const isFree = STATE.scopeMode === "free_qa";
      const action = isFree ? "free_qa" : actSel.value;
      const isGlobal = STATE.scopeMode === "global";
      const globalSel = document.getElementById("req-global-league");
      const notes = document.getElementById("req-notes").value.trim();

      let league = "";
      let lgZh = "";
      let homeId = "";
      let awayId = "";
      let hZh = "";
      let aZh = "";

      if (action === "match") {
        if (isGlobal) {
          const gVal = globalSel.value;
          if (gVal === "CUSTOM_OTHER") {
            league = document.getElementById("req-custom-league").value.trim() || "全球自訂聯賽";
            lgZh = league;
          } else {
            league = gVal;
            lgZh = globalSel.options[globalSel.selectedIndex].text.split("（")[0];
          }
          homeId = document.getElementById("req-custom-home").value.trim();
          awayId = document.getElementById("req-custom-away").value.trim();
          hZh = homeId || "主隊";
          aZh = awayId || "客隊";
        } else {
          league = document.getElementById("req-league").value;
          homeId = document.getElementById("req-home").value;
          awayId = document.getElementById("req-away").value;
          const hp = STATE.data.ratings.find((t) => t.team_id === homeId);
          const ap = STATE.data.ratings.find((t) => t.team_id === awayId);
          hZh = hp ? hp.team_zh : (homeId || "主隊");
          aZh = ap ? ap.team_zh : (awayId || "客隊");
          lgZh = STATE.data.league_baselines[league]?.name_zh || league;
        }
      }

      const hkMkt = document.getElementById("req-hkjc-market").value;
      const hkSide = document.getElementById("req-hkjc-side").value;
      const hkLineRaw = document.getElementById("req-hkjc-line").value;
      const hkOddsRaw = document.getElementById("req-hkjc-odds").value;

      let title = "";
      const payload = { action, notes };
      if (action === "free_qa") {
        if (!notes) {
          alert("請先輸入你想問嘅足球問題！");
          return;
        }
        title = `[提問] ${notes.slice(0, 42)}`;
      } else if (action === "match") {
        title = `[分析請求][${lgZh}] ${hZh} vs ${aZh}`;
        payload.league = league;
        payload.home = homeId;
        payload.away = awayId;
      } else if (action === "refresh_all") {
        title = "[分析請求] 全面刷新五大聯賽未來 5 日情報與最新賽果";
      } else {
        title = "[分析請求] 執行完場核銷與五大聯賽跨季盲測自我進化";
      }

      if (action === "match" && hkMkt && hkLineRaw && hkOddsRaw) {
        payload.hkjc_market = hkMkt;
        payload.hkjc_side = hkSide;
        payload.hkjc_line = parseFloat(hkLineRaw);
        payload.hkjc_odds = parseFloat(hkOddsRaw);
      }

      const bodyLines = [
        "由 Argon 純足球情報與預測站 v2.3 生成之請求（雲端引擎會於約 20–60 秒內自動回覆）：",
        "",
        "```json",
        JSON.stringify(payload, null, 2),
        "```",
      ];
      if (notes) {
        bodyLines.push("", `提問內容：${notes}`);
      }
      const bodyStr = bodyLines.join("\n");
      const repo = STATE.data.meta.repo;
      const token = getDirectToken();
      const banner = document.getElementById("submit-feedback-banner");

      if (token) {
        const submitBtn = document.getElementById("btn-submit-request");
        submitBtn.disabled = true;
        submitBtn.textContent = "正直接送出至雲端引擎…";
        try {
          const resp = await fetch(`https://api.github.com/repos/${repo}/issues`, {
            method: "POST",
            headers: {
              "Authorization": `Bearer ${token}`,
              "Accept": "application/vnd.github+json",
              "Content-Type": "application/json",
            },
            body: JSON.stringify({ title, body: bodyStr, labels: ["analysis-request"] }),
          });
          if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
          const created = await resp.json();
          document.getElementById("req-notes").value = "";
          if (banner) {
            banner.style.display = "block";
            banner.textContent = `已直接送出請求 #${created.number}！雲端運算中，本頁每 10 秒自動刷新等回覆…`;
          }
          fetchLiveRequestsFromGitHub();
          let polls = 0;
          const timer = setInterval(async () => {
            polls += 1;
            await fetchLiveRequestsFromGitHub();
            const found = STATE.liveRequests.find((r) => r.number === created.number);
            if ((found && found.replies && found.replies.length > 0) || polls >= 8) {
              clearInterval(timer);
              if (banner && found && found.replies.length > 0) {
                banner.textContent = `請求 #${created.number} 已收到雲端回覆（見右方動態牆）！`;
              }
            }
          }, 10000);
        } catch (err) {
          if (banner) {
            banner.style.display = "block";
            banner.textContent = `直連送出失敗（${err.message}），請檢查連線碼權限，或暫以預填頁送出。`;
          }
        } finally {
          submitBtn.disabled = false;
          submitBtn.textContent = "送出分析請求／提問";
        }
        return;
      }

      const url =
        `https://github.com/${repo}/issues/new?labels=analysis-request` +
        `&title=${encodeURIComponent(title)}` +
        `&body=${encodeURIComponent(bodyStr)}`;
      window.open(url, "_blank", "noopener");
    });

    /* 站內直接追問留言送出（私人直連模式） */
    document.getElementById("feed-container").addEventListener("click", async (e) => {
      const btn = e.target.closest(".btn-inline-reply");
      if (!btn) return;
      const issueNum = Number(btn.dataset.issue);
      const wrap = btn.closest(".inline-reply-box");
      const inp = wrap.querySelector("input");
      const txt = (inp.value || "").trim();
      const token = getDirectToken();
      if (!txt || !token) return;
      btn.disabled = true;
      btn.textContent = "送出中…";
      try {
        const resp = await fetch(`https://api.github.com/repos/${STATE.data.meta.repo}/issues/${issueNum}/comments`, {
          method: "POST",
          headers: {
            "Authorization": `Bearer ${token}`,
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/json",
          },
          body: JSON.stringify({ body: txt }),
        });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        inp.value = "";
        btn.textContent = "已送出，等待回覆…";
        setTimeout(fetchLiveRequestsFromGitHub, 15000);
        setTimeout(fetchLiveRequestsFromGitHub, 35000);
      } catch (err) {
        alert(`送出追問失敗：${err.message}`);
      } finally {
        btn.disabled = false;
        setTimeout(() => { btn.textContent = "站內直接追問"; }, 2500);
      }
    });

    /* 動態牆篩選 */
    document.querySelectorAll("[data-feed-filter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        STATE.feedFilter = btn.dataset.feedFilter;
        document.querySelectorAll("[data-feed-filter]").forEach((b) => b.classList.toggle("active", b === btn));
        renderFeed();
      });
    });

    document.getElementById("btn-refresh-live").addEventListener("click", fetchLiveRequestsFromGitHub);

    /* 未來賽程聯賽篩選與搜尋 */
    document.querySelectorAll("#pred-league-filters .pill-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        STATE.predLeague = btn.dataset.league;
        document.querySelectorAll("#pred-league-filters .pill-btn").forEach((b) => b.classList.toggle("active", b === btn));
        renderPredictions();
      });
    });
    document.getElementById("pred-search").addEventListener("input", (e) => {
      STATE.predSearch = e.target.value;
      renderPredictions();
    });

    /* 賽程卡片按鈕事件代理（支援全部 36 聯賽：直連模式一撳即自動送出，未啟用則預填並提示撳送出） */
    document.getElementById("predictions-grid").addEventListener("click", (e) => {
      const preBtn = e.target.closest(".btn-prefill-req");
      if (preBtn) {
        const lg = preBtn.dataset.lg || "";
        const lgZh = preBtn.dataset.lgZh || lg;
        const hId = preBtn.dataset.h || "";
        const aId = preBtn.dataset.a || "";
        const hZh = preBtn.dataset.hZh || hId;
        const aZh = preBtn.dataset.aZh || aId;
        const top5Set = new Set(["EPL", "BUNDESLIGA", "LALIGA", "SERIEA", "LIGUE1"]);

        document.getElementById("tab-btn-hub").click();
        actSel.value = "match";
        matchBox.style.display = "block";

        if (top5Set.has(lg)) {
          const top5Pill = document.querySelector('#scope-mode-switch [data-scope="top5"]');
          if (top5Pill) top5Pill.click();
          const lgSel = document.getElementById("req-league");
          lgSel.value = lg;
          lgSel.dispatchEvent(new Event("change"));
          document.getElementById("req-home").value = hId;
          document.getElementById("req-away").value = aId;
          updateInstantPreview();
        } else {
          const globalPill = document.querySelector('#scope-mode-switch [data-scope="global"]');
          if (globalPill) globalPill.click();
          const globalSel = document.getElementById("req-global-league");
          const hasOpt = Array.from(globalSel.options).some((o) => o.value === lg);
          if (hasOpt) {
            globalSel.value = lg;
          } else {
            globalSel.value = "CUSTOM_OTHER";
            const otherInp = document.getElementById("req-custom-league");
            if (otherInp) otherInp.value = lgZh;
          }
          globalSel.dispatchEvent(new Event("change"));
          document.getElementById("req-custom-home").value = hZh;
          document.getElementById("req-custom-away").value = aZh;
        }

        document.getElementById("req-notes").value = "請刷新官方 22 人正選名單與最新傷停體能分析。";

        const submitBtn = document.getElementById("btn-submit-request");
        const banner = document.getElementById("submit-feedback-banner");
        const form = document.getElementById("analysis-request-form");

        if (getDirectToken()) {
          if (banner) {
            banner.style.display = "block";
            banner.textContent = `正自動為你送出【${lgZh}】${hZh} vs ${aZh} 嘅正選刷新請求…`;
          }
          if (form) {
            form.scrollIntoView({ behavior: "smooth", block: "center" });
            if (typeof form.requestSubmit === "function") form.requestSubmit();
            else submitBtn.click();
          }
        } else {
          if (banner) {
            banner.style.display = "block";
            banner.textContent = `已幫你自動填好【${lgZh}】${hZh} vs ${aZh}！請點擊上方綠色「送出分析請求／提問」按鈕確認送出（若先喺最上方啟用「私人直連模式」，以後一撳即自動背景刷新）。`;
          }
          if (submitBtn) {
            submitBtn.scrollIntoView({ behavior: "smooth", block: "center" });
            submitBtn.focus();
          }
        }
        return;
      }

      const evBtn = e.target.closest(".btn-calc-ev");
      if (evBtn) {
        const box = evBtn.closest(".hkjc-mini");
        const pred = STATE.data.predictions.find((p) => p.prediction_id === evBtn.dataset.pid);
        if (!pred) return;
        const mkt = box.querySelector(".ov-mkt").value;
        const side = box.querySelector(".ov-side").value;
        const line = parseFloat(box.querySelector(".ov-line").value);
        const odds = parseFloat(box.querySelector(".ov-odds").value);
        box.querySelector(".ov-result").textContent = evaluateOverlayClient(pred, mkt, side, line, odds);
      }
    });

    /* 戰力榜篩選與排序 */
    document.querySelectorAll("#ratings-league-filters .pill-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        STATE.ratingsLeague = btn.dataset.league;
        document.querySelectorAll("#ratings-league-filters .pill-btn").forEach((b) => b.classList.toggle("active", b === btn));
        renderRatings();
      });
    });
    document.getElementById("ratings-sort").addEventListener("change", (e) => {
      STATE.ratingsSort = e.target.value;
      renderRatings();
    });
  }

  document.addEventListener("DOMContentLoaded", init);
})();
