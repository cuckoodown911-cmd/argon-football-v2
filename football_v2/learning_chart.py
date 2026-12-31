"""Argon Football v4.0 — 雙向閉環學習進度圖表（純標準庫 SVG）與《給 Gemini 雙向錯題本》自動生成器。

輸出：
- `docs/learning_chart.svg`：深色高解析向量圖，一圖睇清：
  1) 8 大聯賽 Walk-Forward / 實盤 Model RPS vs 馬會 Power-Devig Market RPS
  2) 概率校準檢驗（預測勝率 vs 實際命中率）
  3) 12 個閘口「避雷 vs 走寶」反事實淨價值（嚴格區分 sole_blocker 與 co_blocker）
- `docs/learning_report.md`：公開可讀雙向學習報告 ＋ 專為 Gemini 而設嘅《每週錯題本與走寶清單》。
"""

from __future__ import annotations

import html
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from football_v2 import ROOT_DIR
from football_v2.learning_engine import LEAGUE_PARAMS_PATH, load_all_league_params
from football_v2.learning_ledger import (
    ALL_GATE_CODES,
    GATE_CODE_LABELS,
    LEARNING_LEDGER_PATH,
    compute_learning_diagnostics,
    load_learning_ledger,
)

HKT = timezone(timedelta(hours=8))
LEARNING_SVG_PATH = ROOT_DIR / "docs" / "learning_chart.svg"
LEARNING_MD_PATH = ROOT_DIR / "docs" / "learning_report.md"

LEAGUE_ZH_MAP: dict[str, str] = {
    "EPL": "英超",
    "LALIGA": "西甲",
    "SERIEA": "意甲",
    "BUNDESLIGA": "德甲",
    "LIGUE1": "法甲",
    "CHAMPIONSHIP": "英冠",
    "EREDIVISIE": "荷甲",
    "LIGA_PORTUGAL": "葡超",
    "JLEAGUE": "☀️日職",
    "ALEAGUE": "☀️澳職",
}

ORDERED_CORE_LEAGUES: list[str] = [
    "EPL", "LALIGA", "SERIEA", "BUNDESLIGA", "LIGUE1",
    "CHAMPIONSHIP", "EREDIVISIE", "LIGA_PORTUGAL",
    "JLEAGUE", "ALEAGUE",
]

LEAGUE_BLIND_SPOTS: dict[str, str] = {
    "EPL": "市場定價最有效率，極受 T-45m 傷停輪換影響；嚴守 CLV 與 temperature 校準。",
    "LALIGA": "主場優勢強、中下游作客傾向低位死守，上半場常低比分。",
    "SERIEA": "中下游低節奏平局多，但個別開放隊易爆大波；注意 rho 與防線漏水硬紅線。",
    "BUNDESLIGA": "入球方差大，4+ 球肥尾偏高；細盤需特別防大炒隊。",
    "LIGUE1": "豪門與中下游實力懸殊，需防極低水強隊抽水過重。",
    "CHAMPIONSHIP": "3–4 日快車極密集，1.80 以下熱門爆冷頻率高。",
    "EREDIVISIE": "入球與門將波動極大，xG 權重高於 0.70 更抗噪。",
    "LIGA_PORTUGAL": "三強以外對賽偏細球，但三強對弱旅盤口抽水深。",
    "JLEAGUE": "☀️晏晝主戰場：球隊實力接近、主場未必佔絕對優勢，ESPN 射門 HxG 與 T-45m 正選對避開亞冠輪換極關鍵。",
    "ALEAGUE": "☀️晏晝主戰場：開放對攻且入球方差高（場均 >3 球），季初樣本較少，須嚴守防線漏水紅線與大細節奏校準。",
}


def render_learning_svg(
    diag: dict[str, Any],
    league_store: dict[str, Any],
    updated_hkt: str,
) -> str:
    """繪製 1120x696 深色雙向閉環學習進度圖 SVG（10 大聯賽：8 歐洲夜波＋2 亞太晏晝波）。"""
    W, H = 1120, 696
    settled_n = diag["settled_n"]
    pending_n = diag["pending_n"]
    m_rps = diag["avg_model_rps"]
    mkt_rps = diag["avg_market_rps"]
    edge = diag["avg_rps_edge"]
    ou_brier = diag["avg_ou25_brier"]
    g_bias = diag["goals_bias"]

    lgs_store = league_store.get("leagues") or {}
    promoted_cnt = sum(1 for lg in ORDERED_CORE_LEAGUES if int((lgs_store.get(lg) or {}).get("generation", 0)) > 0)
    oos_rps_vals = [float((v.get("metrics") or {}).get("rps")) for v in lgs_store.values() if (v.get("metrics") or {}).get("rps") is not None]
    avg_oos_rps = round(sum(oos_rps_vals) / len(oos_rps_vals), 4) if oos_rps_vals else None

    def _kpi(x: int, w: int, title: str, big: str, sub: str, accent: str) -> str:
        return (
            f'<rect x="{x}" y="86" width="{w}" height="84" rx="12" fill="#1e293b" stroke="#334155" stroke-width="1"/>'
            f'<rect x="{x + 6}" y="98" width="4" height="60" rx="2" fill="{accent}"/>'
            f'<text x="{x + 20}" y="108" fill="#94a3b8" font-size="11.5" font-weight="600">{html.escape(title)}</text>'
            f'<text x="{x + 20}" y="137" fill="{accent}" font-size="20" font-weight="700">{html.escape(big)}</text>'
            f'<text x="{x + 20}" y="158" fill="#cbd5e1" font-size="10.8">{html.escape(sub)}</text>'
        )

    c1_big = f"{settled_n} 場已核銷" if settled_n > 0 else f"待完場 ({pending_n} 場鎖定)"
    c1_sub = f"累計鎖定 {diag['total_logged']} 場（10 大 HxG 聯賽全量）"

    if m_rps is not None and mkt_rps is not None:
        c2_big = f"{m_rps:.4f} vs {mkt_rps:.4f}"
        c2_col = "#4ade80" if (edge or 0) >= 0 else "#f87171"
        c2_sub = f"RPS Edge {edge:+.4f}（正數＝跑贏馬會收盤價！）"
    elif avg_oos_rps is not None:
        c2_big = f"OOS {avg_oos_rps:.4f}"
        c2_col = "#38bdf8"
        c2_sub = "26/27 10 聯賽樣本外基準（等待實盤完場累積）"
    else:
        c2_big = "待累積"
        c2_col = "#94a3b8"
        c2_sub = "開波前自動鎖定馬會 Power-Devig 收盤價"

    c3_big = f"O/U {ou_brier:.4f}" if ou_brier is not None else "待累積"
    c3_sub = f"入球偏差 {g_bias:+.2f} 球（MAE {diag['goals_mae']:.2f}）" if g_bias is not None else "完場後自動計算大小球 Brier 與偏差"

    c4_big = f"{promoted_cnt} / 10 聯賽已進化"
    c4_sub = "8 歐洲夜波＋2 亞太晏晝波（Temp >= 0.80）"

    cards_svg = (
        _kpi(32, 250, "全量學習樣本（10 大主戰場）", c1_big, c1_sub, "#38bdf8")
        + _kpi(298, 250, "Model RPS vs 馬會收盤價", c2_big, c2_sub, c2_col)
        + _kpi(564, 250, "大小球精度與入球偏差", c3_big, c3_sub, "#fbbf24")
        + _kpi(830, 258, "10 大聯賽獨立自學狀態", c4_big, c4_sub, "#a855f7")
    )

    # 左側面板：10 大聯賽 RPS 對比（若有實盤則畫 Model vs Market RPS，否則畫 Walk-Forward OOS RPS）
    lx0, lw = 52, 636
    lg_rows_svg: list[str] = []
    ordered_lgs = ORDERED_CORE_LEAGUES
    use_live = settled_n >= 4
    bar_max_rps = 0.28
    bar_w_max = 320.0

    for idx, lg in enumerate(ordered_lgs):
        y = 262 + idx * 38
        zh = LEAGUE_ZH_MAP.get(lg, lg)
        live_g = (diag.get("per_league") or {}).get(lg)
        evo_g = lgs_store.get(lg) or {}
        evo_m = evo_g.get("metrics") or {}
        gen = int(evo_g.get("generation", 0))
        lbl = f"{zh} (G{gen})"
        lg_rows_svg.append(f'<text x="{lx0}" y="{y + 13}" fill="#e2e8f0" font-size="11.5" font-weight="600">{html.escape(lbl)}</text>')

        bx = lx0 + 108
        if use_live and live_g and live_g.get("model_rps") is not None:
            mr = float(live_g["model_rps"])
            kr = float(live_g["market_rps"]) if live_g.get("market_rps") is not None else None
            wm = min(bar_w_max, (mr / bar_max_rps) * bar_w_max)
            col_m = "#22c55e" if (kr is not None and mr <= kr) else "#38bdf8"
            lg_rows_svg.append(f'<rect x="{bx}" y="{y + 1}" width="{bar_w_max}" height="9" rx="3" fill="#1e293b"/>')
            lg_rows_svg.append(f'<rect x="{bx}" y="{y + 1}" width="{wm:.1f}" height="9" rx="3" fill="{col_m}"/>')
            if kr is not None:
                wk = min(bar_w_max, (kr / bar_max_rps) * bar_w_max)
                lg_rows_svg.append(f'<rect x="{bx}" y="{y + 13}" width="{bar_w_max}" height="6" rx="2" fill="#1e293b"/>')
                lg_rows_svg.append(f'<rect x="{bx}" y="{y + 13}" width="{wk:.1f}" height="6" rx="2" fill="#94a3b8"/>')
                ed = kr - mr
                ed_col = "#4ade80" if ed >= 0 else "#f87171"
                txt = f"實盤 {mr:.4f} vs 市 {kr:.4f} ({ed:+.4f}, N={live_g['n']})"
            else:
                ed_col = "#94a3b8"
                txt = f"實盤 RPS {mr:.4f} (N={live_g['n']})"
            lg_rows_svg.append(f'<text x="{bx + bar_w_max + 10}" y="{y + 13}" fill="{ed_col}" font-size="10.5" font-weight="600">{html.escape(txt)}</text>')
        elif evo_m.get("rps") is not None:
            mr = float(evo_m["rps"])
            wm = min(bar_w_max, (mr / bar_max_rps) * bar_w_max)
            col_m = "#a855f7" if gen > 0 else "#38bdf8"
            lg_rows_svg.append(f'<rect x="{bx}" y="{y + 4}" width="{bar_w_max}" height="11" rx="3" fill="#1e293b"/>')
            lg_rows_svg.append(f'<rect x="{bx}" y="{y + 4}" width="{wm:.1f}" height="11" rx="3" fill="{col_m}"/>')
            txt = f"26/27 OOS RPS {mr:.4f} (O/U {evo_m.get('ou25_brier', 0):.3f}, N={evo_m.get('n', 0)})"
            lg_rows_svg.append(f'<text x="{bx + bar_w_max + 10}" y="{y + 13}" fill="#cbd5e1" font-size="10.5">{html.escape(txt)}</text>')
        else:
            lg_rows_svg.append(f'<rect x="{bx}" y="{y + 4}" width="{bar_w_max}" height="11" rx="3" fill="#1e293b"/>')
            lg_rows_svg.append(f'<text x="{bx + bar_w_max + 10}" y="{y + 13}" fill="#64748b" font-size="10.5">待累積樣本</text>')

    # 右上：概率校準檢驗條
    rx0, rw = 750, 322
    cal_svg: list[str] = []
    for idx, cb in enumerate(diag.get("calibration") or []):
        y = 250 + idx * 38
        if cb["n"] > 0:
            hdr = f"{cb['bucket']}（{cb['n']}場）：預 {cb['avg_pred_pct']:.0f}% vs 實 {cb['actual_hit_pct']:.0f}%"
            wp = max(3.0, (cb["avg_pred_pct"] / 100.0) * rw)
            wa = max(3.0, (cb["actual_hit_pct"] / 100.0) * rw)
            cal_svg.append(
                f'<text x="{rx0}" y="{y}" fill="#e2e8f0" font-size="10.8" font-weight="600">{html.escape(hdr)}</text>'
                f'<rect x="{rx0}" y="{y + 6}" width="{rw}" height="7" rx="3" fill="#1e293b"/>'
                f'<rect x="{rx0}" y="{y + 6}" width="{wa:.1f}" height="7" rx="3" fill="#22c55e"/>'
                f'<rect x="{rx0}" y="{y + 15}" width="{rw}" height="5" rx="2" fill="#1e293b"/>'
                f'<rect x="{rx0}" y="{y + 15}" width="{wp:.1f}" height="5" rx="2" fill="#94a3b8"/>'
            )
        else:
            cal_svg.append(
                f'<text x="{rx0}" y="{y}" fill="#94a3b8" font-size="10.8">{html.escape(cb["bucket"])}：尚待完場樣本</text>'
                f'<rect x="{rx0}" y="{y + 6}" width="{rw}" height="7" rx="3" fill="#1e293b"/>'
            )

    # 右下：前 5 大活躍閘口「避雷 vs 走寶」反事實檢驗
    gs_map = diag.get("gate_scorecard") or {}
    active_gates = sorted(
        [gs_map[c] for c in ALL_GATE_CODES if gs_map[c]["combined"]["n"] > 0],
        key=lambda x: x["combined"]["n"],
        reverse=True,
    )[:5]
    gate_svg: list[str] = [
        f'<text x="{rx0}" y="432" fill="#e2e8f0" font-size="13" font-weight="700">🛡️ 閘口避雷 vs 走寶審計（Sole / Co）</text>'
    ]
    if not active_gates:
        gate_svg.append(f'<text x="{rx0}" y="462" fill="#94a3b8" font-size="11">已啟用 12 個標準化閘口自動記帳，</text>')
        gate_svg.append(f'<text x="{rx0}" y="482" fill="#94a3b8" font-size="11">今輪完場後將即時結算避雷值與走寶值。</text>')
    else:
        for idx, g in enumerate(active_gates):
            y = 456 + idx * 24
            s_pnl = g["sole"]["hypo_pnl_u"]
            c_pnl = g["co"]["hypo_pnl_u"]
            tot_saved = g["combined"]["shield_saved_u"]
            col = "#4ade80" if tot_saved >= 0 else "#f59e0b"
            desc = f"N={g['combined']['n']} | Sole {s_pnl:+.1f}u / Co {c_pnl:+.1f}u"
            gate_svg.append(
                f'<text x="{rx0}" y="{y}" fill="#cbd5e1" font-size="10.2" font-weight="600">{html.escape(g["code"][:19])}</text>'
                f'<text x="{rx0 + rw}" y="{y}" fill="{col}" font-size="10.2" font-weight="600" text-anchor="end">{html.escape(desc)}</text>'
            )

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans TC', 'PingFang HK', sans-serif">
  <defs>
    <linearGradient id="learnBg" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#0b1120"/>
      <stop offset="100%" stop-color="#0f172a"/>
    </linearGradient>
  </defs>
  <rect width="{W}" height="{H}" rx="16" fill="url(#learnBg)"/>
  <text x="32" y="40" fill="#f8fafc" font-size="22" font-weight="700">🧠 Argon Football v5.0 雙向閉環自學進度看板</text>
  <text x="32" y="64" fill="#94a3b8" font-size="12.5">10 大聯賽（8 歐洲夜波＋2 亞太晏晝波）獨立 Walk-Forward 進化 ＋ Model RPS vs 馬會收盤價 ＋ 12 閘口反事實審計</text>
  <text x="{W - 32}" y="42" fill="#64748b" font-size="12" text-anchor="end">更新：{html.escape(updated_hkt)}</text>

  {cards_svg}

  <rect x="32" y="190" width="688" height="480" rx="12" fill="#111827" stroke="#1e293b" stroke-width="1"/>
  <text x="52" y="216" fill="#e2e8f0" font-size="14" font-weight="700">📉 10 大聯賽預測誤差表現（RPS 越低越準｜綠條＝跑贏馬會收盤價）</text>
  <text x="52" y="238" fill="#94a3b8" font-size="10.8">{html.escape("顯示：上條＝Argon 模型實盤 RPS｜下灰條＝馬會收盤價 RPS" if use_live else "實盤剛啟動（待完場 >=4 場切入實盤對比）；目前顯示 26/27 全季 Walk-Forward 樣本外 RPS")}</text>
  {"".join(lg_rows_svg)}
  <text x="52" y="654" fill="#64748b" font-size="10.5">註：RPS 0.250＝隨機亂估；0.190–0.205＝頂尖莊家收盤基準。逢星期二自動重訓各聯賽參數。</text>

  <rect x="734" y="190" width="354" height="480" rx="12" fill="#111827" stroke="#1e293b" stroke-width="1"/>
  <text x="750" y="216" fill="#e2e8f0" font-size="14" font-weight="700">🎯 概率校準檢驗（綠＝實際｜灰＝預測）</text>
  {"".join(cal_svg)}
  <line x1="750" y1="406" x2="1072" y2="406" stroke="#1e293b" stroke-width="1"/>
  {"".join(gate_svg)}
  <text x="750" y="656" fill="#64748b" font-size="10">Sole＝單一阻攔｜Co＝聯同防線/走水紅線共同阻攔</text>
</svg>
'''
    return svg


def generate_learning_artifacts(
    ledger_path: Path = LEARNING_LEDGER_PATH,
    league_params_path: Path = LEAGUE_PARAMS_PATH,
    svg_path: Path = LEARNING_SVG_PATH,
    md_path: Path = LEARNING_MD_PATH,
) -> dict[str, Any]:
    """讀取 learning_ledger.jsonl 與 league_params.json，生成 learning_chart.svg 與 learning_report.md。"""
    rows = load_learning_ledger(ledger_path)
    diag = compute_learning_diagnostics(rows)
    league_store = load_all_league_params(league_params_path)
    now_hkt = datetime.now(timezone.utc).astimezone(HKT).strftime("%Y-%m-%d %H:%M HKT")

    svg_content = render_learning_svg(diag, league_store, now_hkt)
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    svg_path.write_text(svg_content, encoding="utf-8")

    lgs_store = league_store.get("leagues") or {}
    md_lines = [
        "# 🧠 Argon Football v5.0 雙向閉環自學報告與《給 Gemini 錯題本》",
        f"- 最後更新：`{now_hkt}`（全量追蹤 **10 大 HxG 主戰場聯賽（8 歐洲夜波＋2 亞太晏晝波）** 預測精度 vs 馬會 Power-Devig 收盤價、全球尖端盤共振，同時審計 12 個閘口）",
        "- 👉 返回：[雙分區主看板 (autopilot_latest.md)](./autopilot_latest.md) ｜ [實戰戰績與 CLV (results.md)](./results.md) ｜ [5 組盲測資料包 (daily_raw_packet.md)](./daily_raw_packet.md)",
        "",
        "![Argon v5.0 雙向閉環自學進度看板](./learning_chart.svg)",
        "",
        "## 一、10 大聯賽獨立 Walk-Forward 自學參數表（`config/league_params.json`）",
        "> 嚴格時序樣本外進化（硬底線 `temperature >= 0.80` 防過擬合；逢星期二自動重訓，僅樣本外 RPS 嚴格下降 `>= 0.0005` 才晉升）。",
        "",
        "| 聯賽 | 進化代數 | Half-Life | xG 權重 | 主場修正 | Rho | Temp | 入球修正 | 26/27 OOS RPS | 26/27 O/U Brier | 最新審核結論 |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |",
    ]
    for lg in ORDERED_CORE_LEAGUES:
        zh = LEAGUE_ZH_MAP.get(lg, lg)
        e = lgs_store.get(lg) or {}
        p = e.get("params") or {}
        m = e.get("metrics") or {}
        md_lines.append(
            f"| **{zh}** (`{lg}`) | Gen {e.get('generation', 0)} | {p.get('half_life_days', 140):.0f}d | "
            f"{p.get('xg_weight', 0.70):.2f} | {p.get('home_adv_scale', 1.00):.2f} | "
            f"{p.get('rho', -0.08):+.2f} | {p.get('temperature', 1.00):.2f} | "
            f"{p.get('goal_bias_scale', 1.00):.2f} | `{m.get('rps', '-')}` | `{m.get('ou25_brier', '-')}` | "
            f"{str(e.get('last_verdict', '待首次執行')).replace('|', '｜')} |"
        )

    md_lines.extend(
        [
            "",
            "## 二、全量實盤預測誤差對比（Argon Model RPS vs 馬會 Power-Devig 收盤價）",
            f"- 已核銷全量場數：**{diag['settled_n']} 場**（追蹤中待完場：{diag['pending_n']} 場）",
        ]
    )
    if diag["settled_n"] > 0:
        mr_s = f"`{diag['avg_model_rps']:.4f}`" if diag["avg_model_rps"] is not None else "—"
        kr_s = f"`{diag['avg_market_rps']:.4f}`" if diag["avg_market_rps"] is not None else "—"
        ed_s = f"**`{diag['avg_rps_edge']:+.4f}`**" if diag["avg_rps_edge"] is not None else "—"
        ou_s = f"`{diag['avg_ou25_brier']:.4f}`" if diag["avg_ou25_brier"] is not None else "—"
        gb_s = f"`{diag['goals_bias']:+.2f}` 球（MAE `{diag['goals_mae']:.2f}`）" if diag["goals_bias"] is not None else "—"
        md_lines.append(
            f"- 整體表現：Model RPS {mr_s} vs 馬會收盤價 RPS {kr_s} → **RPS Edge {ed_s}** ｜ O/U 2.5 Brier {ou_s} ｜ 實際減預測入球偏差 {gb_s}"
        )
    else:
        md_lines.append("- 全量學習帳本已正式啟動，正自動鎖定未來 24 小時全部 10 大聯賽預測與 Power-Devig 收盤價，待今輪完場即自動核銷打分。")

    md_lines.extend(
        [
            "",
            "## 三、12 個標準化閘口雙向反事實審計（嚴格分拆 `sole_blocker` vs `co_blocker`）",
            "> **規則升級**：只有 `sole_blocker`（純粹被該單一閘口攔截）且樣本 `>= 10` 場、勝率 `>= 58%`、假設盈虧 `>= +2.0u` 先會亮燈建議放寬；凡與 `LEAKY_DEFENSE_GA` 或 `LINE_DRIFT_AGAINST` 同時出現嘅 `co_blocker` 一律維持硬封殺！",
            "> **嚴格策略紀律**：`[CANCEL]`（`T45M_LINEUP_CANCEL` / `LINE_DRIFT_AGAINST`）永遠只代表 **0 注空倉觀望**，**嚴禁反手買對家**！",
            "",
            "| 閘口代碼 | 規則說明 | Sole 單獨阻攔 (N / 勝率 / 假設盈虧) | Co 聯同阻攔 (N / 勝率 / 假設盈虧) | 合併避雷淨值 | 評級 |",
            "| --- | --- | :---: | :---: | :---: | --- |",
        ]
    )
    gs = diag["gate_scorecard"]
    for c in ALL_GATE_CODES:
        g = gs[c]
        s = g["sole"]
        co = g["co"]
        cb = g["combined"]
        s_txt = f"{s['n']}場 / {s['win_rate']:.0f}% / `{s['hypo_pnl_u']:+.2f}u`" if s["n"] > 0 else "—"
        co_txt = f"{co['n']}場 / {co['win_rate']:.0f}% / `{co['hypo_pnl_u']:+.2f}u`" if co["n"] > 0 else "—"
        sv_txt = f"`{cb['shield_saved_u']:+.2f}u`" if cb["n"] > 0 else "—"
        md_lines.append(
            f"| `{c}` | {GATE_CODE_LABELS[c]} | {s_txt} | {co_txt} | {sv_txt} | {s['verdict'] if s['n'] > 0 else cb['verdict']} |"
        )

    md_lines.extend(
        [
            "",
            "## 🧠 給 Gemini 嘅《本週雙向錯題本與走寶清單》",
            "### 1. 10 大聯賽核心盲點備忘（開波前分析必讀）",
        ]
    )
    for lg in ORDERED_CORE_LEAGUES:
        md_lines.append(f"- **【{LEAGUE_ZH_MAP[lg]}】**：{LEAGUE_BLIND_SPOTS[lg]}")

    md_lines.extend(["", "### 2. 最近嚴重預測失誤（Type I 錯題：高 RPS 偏差）"])
    if diag["worst_misses"]:
        for r in diag["worst_misses"]:
            md_lines.append(
                f"- `{r['ko_hkt']}` 【{r['league_zh']}】**{r['home_ch']} v {r['away_ch']}** (`{r['score']}`) — "
                f"模型預測 `{r['model_p_h']*100:.0f}/{r['model_p_d']*100:.0f}/{r['model_p_a']*100:.0f}%` (預期 {r['model_xg_tot']:.2f} 球) ｜ "
                f"Model RPS `{r['model_rps']:.4f}` (vs 市 `{r.get('market_rps','-')}`)"
            )
    else:
        md_lines.append("- 暫未累積實盤完場失誤案例（待今輪 8 大聯賽完場自動寫入）。")

    md_lines.extend(["", "### 3. 最近被攔截但勝出嘅走寶候選（Type II 誤殺追蹤）"])
    if diag["top_missed_winners"]:
        for mw in diag["top_missed_winners"]:
            clv_s = f"｜CLV `{mw['clv_pct']:+.1f}%`" if mw.get("clv_pct") is not None else ""
            md_lines.append(
                f"- `{mw['ko_hkt']}` 【{mw['league_zh']}】**{mw['match']}** (`{mw['score']}`) — "
                f"{mw['label']} `@{mw['odds']:.2f}` → 假設 **`+{mw['pnl_u']:.2f}u`**{clv_s} ｜ "
                f"`{mw['blocker_type']}`: `{', '.join(mw['gate_codes'])}`"
            )
    else:
        md_lines.append("- 暫未累積被攔截贏單紀錄（待今輪完場自動結算）。")

    # Section 4: 擴容測試區（Staging Shadow Test — 純追蹤、絕不落注／絕不推主區 GO！）
    staging_meta = [
        ("BELGIUM", "比甲", "0.1979 (n=113, Gen 1)"),
        ("TURKEY", "土超", "0.2103 (n=113)"),
        ("BUNDESLIGA2", "德乙", "0.2120 (n=134, Gen 1)"),
        ("SCOTLAND", "蘇超", "0.2127 (n=95)"),
    ]
    st_map = diag.get("staging_per_league") or {}
    md_lines.extend(
        [
            "",
            "## 🧪 四、擴容測試區（Staging Shadow Test — 純追蹤、絕不推主區 GO！）",
            "> 本區 4 個冬歇期候選聯賽（均為 100% 真實 HxG＋ESPN 完整名單）僅作靜默紙面追蹤，**完全隔離於 10 大主戰場 RPS 與閘口統計之外，絕不發送實戰落注通知**；須累積實盤完場 ≥20 場且 `RPS ≤ 市場`、模擬命中率達標先考慮轉正。",
            "",
            "| 測試聯賽 | 季前 Walk-Forward 盲測 RPS | 實盤已結算 / 待完場 | 實盤 Model RPS | 實盤 Market RPS | 模擬過閘命中 | 模擬平注盈虧 | 狀態 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for st_lg, st_zh, wf_txt in staging_meta:
        sr = st_map.get(st_lg) or {}
        sn = int(sr.get("settled_n") or 0)
        pn_pend = int(sr.get("pending_n") or 0)
        mr_s = f"`{sr['model_rps']:.4f}`" if sr.get("model_rps") is not None else "—"
        kr_s = f"`{sr['market_rps']:.4f}`" if sr.get("market_rps") is not None else "—"
        pick_n = int(sr.get("pick_n") or 0)
        pick_w = int(sr.get("pick_wins") or 0)
        pick_wr = float(sr.get("pick_wr") or 0.0)
        pick_pnl = float(sr.get("pick_pnl_u") or 0.0)
        pick_s = f"{pick_w}/{pick_n} ({pick_wr:.0f}%)" if pick_n > 0 else "—"
        pnl_s = f"`{pick_pnl:+.2f}u`" if pick_n > 0 else "—"
        status_s = "🟢 達轉正評估門檻" if (sn >= 20 and sr.get("rps_edge") is not None and sr["rps_edge"] >= 0 and pick_pnl > 0) else "🧪 累積樣本中"
        md_lines.append(
            f"| **{st_zh}** (`{st_lg}`) | `{wf_txt}` | `{sn}` / `{pn_pend}` | {mr_s} | {kr_s} | {pick_s} | {pnl_s} | {status_s} |"
        )

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {
        "diagnostics": diag,
        "svg_path": str(svg_path),
        "md_path": str(md_path),
    }
