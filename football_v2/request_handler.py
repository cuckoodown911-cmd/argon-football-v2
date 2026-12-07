"""雙向網站請求自動處理引擎（由 GitHub Actions 或本機指令自動執行）。

當用戶喺網站透過「要求新分析」表單提交請求（GitHub Issue 帶 `analysis-request` 標籤）：
1. 自動解析請求類型：
   - `match`（指定一場五大聯賽對賽分析／刷新官方 22 人正選）
   - `refresh_all`（全面刷新未來 5 日五大聯賽賽程與最新數據）
   - `settle_evolve`（核銷已完場預測並重跑樣本外自我進化）
2. 執行 100% 獨立於莊家賠率嘅純足球情報與預測計算（若用戶額外填入馬會實盤賠率，先喺最後一步附加可選派彩檢核）。
3. 自動將最新分析發佈到網站動態牆（`docs/data/posts.json` 與 `docs/data/site_data.json`），並輸出完整中文回覆內容貼返該請求留言區，形成真正 24/7 雙向互動。
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from football_v2 import load_leagues_config, load_model_params
from football_v2.cli import (
    build_current_ratings,
    generate_upcoming_predictions,
    load_all_top5_histories,
)
from football_v2.evolution import (
    evolve_model_parameters,
    run_walk_forward_backtest,
    settle_predictions_from_history,
    upsert_prediction_ledger,
)
from football_v2.hkjc_overlay import check_hkjc_payout_against_prediction
from football_v2.ingestion import fetch_upcoming_fixtures
from football_v2.intelligence import build_match_intelligence
from football_v2.predictor import MatchPrediction, predict_match_pure_football
from football_v2.sheets_sync import load_sheets_state
from football_v2.team_names import canonical_team_id, team_display_zh
from football_v2.web_publish import append_analysis_post, publish_site_data


def parse_request_payload(title: str, body: str) -> dict[str, Any]:
    """從網站生成的結構化 Issue 內文解析用戶分析請求（同時相容自由中文輸入）。"""
    parsed: dict[str, Any] = {
        "action": "match",
        "league": "",
        "home": "",
        "away": "",
        "notes": "",
        "hkjc_market": "",
        "hkjc_side": "",
        "hkjc_line": None,
        "hkjc_odds": None,
    }

    # 1. 優先解析 ```json ... ``` 區塊
    m_json = re.search(r"```json\s*(\{.*?\})\s*```", body, re.DOTALL)
    if m_json:
        try:
            obj = json.loads(m_json.group(1))
            for k in parsed:
                if k in obj and obj[k] not in (None, ""):
                    parsed[k] = obj[k]
        except Exception:
            pass

    # 2. 解析 key: value 行
    patterns = {
        "action": r"(?:action|請求類型)\s*[:：]\s*(.+)",
        "league": r"(?:league|聯賽)\s*[:：]\s*(.+)",
        "home": r"(?:home|主隊)\s*[:：]\s*(.+)",
        "away": r"(?:away|客隊)\s*[:：]\s*(.+)",
        "notes": r"(?:notes|補充問題|備註)\s*[:：]\s*(.+)",
    }
    for key, pat in patterns.items():
        if not parsed[key] or key == "action":
            mm = re.search(pat, body, re.IGNORECASE)
            if mm:
                val = mm.group(1).strip()
                if val:
                    parsed[key] = val

    # 3. 聯賽名稱標準化
    lg_raw = str(parsed["league"]).upper().strip()
    lg_map = {
        "英超": "EPL", "EPL": "EPL",
        "德甲": "BUNDESLIGA", "BUNDESLIGA": "BUNDESLIGA",
        "西甲": "LALIGA", "LALIGA": "LALIGA",
        "意甲": "SERIEA", "SERIEA": "SERIEA",
        "法甲": "LIGUE1", "LIGUE1": "LIGUE1",
    }
    parsed["league"] = lg_map.get(lg_raw, lg_raw)

    # 4. 判斷動作類型
    act = str(parsed["action"]).lower()
    combined = f"{title} {body}".lower()
    if "settle" in act or "evolve" in act or "核銷" in combined or "自我進化" in combined:
        parsed["action"] = "settle_evolve"
    elif "refresh" in act or "全部" in act or "刷新全部" in combined or (not parsed["home"] and not parsed["away"]):
        parsed["action"] = "refresh_all"
    else:
        parsed["action"] = "match"

    # 5. 若標題有 "A vs B" 且尚未抽出隊名，自動抽出
    if parsed["action"] == "match" and (not parsed["home"] or not parsed["away"]):
        m_vs = re.search(r"([^\[\]｜|]+?)\s+vs\.?\s+([^\[\]｜|（(]+)", f"{title}\n{body}", re.IGNORECASE)
        if m_vs:
            parsed["home"] = parsed["home"] or m_vs.group(1).strip()
            parsed["away"] = parsed["away"] or m_vs.group(2).strip()

    return parsed


def _format_single_match_markdown(pred: MatchPrediction, extra_notes: str = "", hkjc_block: str = "") -> str:
    leagues_cfg = load_leagues_config()["leagues"]
    lg_zh = leagues_cfg.get(pred.league, {}).get("name_zh", pred.league)
    xi_str = "官方 22 人正選已核實" if pred.official_xi_confirmed else "賽前預估（開波前約 1 小時公佈官方正選後可再點刷新）"
    top5_str = " ｜ ".join(f"`{s['score']}` ({s['prob_pct']}%)" for s in pred.top_scorelines[:5])

    best_ah = min(
        pred.ah_home_fair_table.items(),
        key=lambda kv: abs(kv[1]["effective_home_prob"] - 0.50),
    )

    lines = [
        f"### [{lg_zh}] {pred.home_name_zh} vs {pred.away_name_zh} — 100% 純足球獨立分析",
        "",
        f"- **比賽日期**：`{pred.match_date}` ｜ **正選狀態**：{xi_str}",
        f"- **預期入球（λ）**：**`{pred.home_name_zh} {pred.lambda_home:.2f}` : `{pred.lambda_away:.2f} {pred.away_name_zh}`**（總入球期望 `{pred.expected_total_goals:.2f}`）",
        f"- **獨立勝和負機率**：主勝 **`{pred.prob_home_win*100:.1f}%`** ｜ 和局 **`{pred.prob_draw*100:.1f}%`** ｜ 客勝 **`{pred.prob_away_win*100:.1f}%`**",
        f"- **入球與雙方入球**：大 2.5 **`{pred.prob_over_25*100:.1f}%`** ｜ 細 2.5 **`{pred.prob_under_25*100:.1f}%`** ｜ 雙方入球 **`{pred.prob_btts_yes*100:.1f}%`**",
        f"- **純足球公平讓球線**：主 `{best_ah[0]}`（主隊有效贏面 `{best_ah[1]['effective_home_prob']*100:.1f}%`）",
        f"- **頭 5 大預測波膽**：{top5_str}",
        f"- **純球賽結論**：{pred.primary_leaning_zh}（{pred.confidence_band_zh}）",
        "",
        "#### 陣容與戰術情報歸因（完全唔依賴任何莊家賠率）",
        f"- **對手修正綜合戰力指數**：{pred.home_name_zh} `{pred.home_power_index:+.3f}` vs {pred.away_name_zh} `{pred.away_power_index:+.3f}`",
    ]
    for n in pred.home_lineup_notes:
        lines.append(f"- **主隊陣容**：{n}")
    for n in pred.away_lineup_notes:
        lines.append(f"- **客隊陣容**：{n}")
    for n in pred.tactical_notes_zh:
        lines.append(f"- **體能／戰術雷達**：{n}")
    if pred.attribution_home:
        ah_str = "、".join(f"{k} `{v:+.1f}%`" for k, v in pred.attribution_home.items())
        aa_str = "、".join(f"{k} `{v:+.1f}%`" for k, v in pred.attribution_away.items())
        lines.append(f"- **主隊入球修正拆解**：{ah_str}")
        lines.append(f"- **客隊入球修正拆解**：{aa_str}")
    if extra_notes:
        lines.append(f"- **用戶提問備註**：{extra_notes}")
    if hkjc_block:
        lines.extend(["", hkjc_block])
    return "\n".join(lines)


def handle_analysis_request(
    title: str,
    body: str,
    issue_number: int | None = None,
    force_refresh: bool = True,
) -> str:
    """執行分析請求、更新網站動態牆與 site_data.json，並回傳中文 Markdown 回覆。"""
    req = parse_request_payload(title, body)
    histories = load_all_top5_histories(force_refresh=force_refresh)
    params = load_model_params()
    sheet_url = load_sheets_state().get("url")

    if req["action"] == "settle_evolve":
        settled = settle_predictions_from_history(histories)
        params, before_m, metrics, upgraded = evolve_model_parameters(histories, params=params, apply_upgrade=True)
        models = build_current_ratings(histories, params)
        preds = generate_upcoming_predictions(models, params, days_ahead=5, force_refresh=False, log_to_ledger=True)
        reply_md = (
            f"### 完場核銷與自我進化完成\n\n"
            f"- **新核銷賽果場數**：`{len(settled)}` 場\n"
            f"- **2026/27 五大聯賽樣本外驗證**：共 `{metrics.matches_evaluated}` 場｜"
            f"進化前 RPS `{before_m.rps_1x2:.5f}` → 進化後 **`{metrics.rps_1x2:.5f}`**（參數升級：`{'是' if upgraded else '維持現行最佳'}`）\n"
            f"- **對比雙基準**：領先聯賽歷史先驗 `{metrics.rps_skill_vs_prior_pct:+.2f}%` ｜ 領先舊版簡易泊松 `{metrics.rps_skill_vs_v1_pct:+.2f}%`\n"
            f"- **網站已同步更新**：最新 `{len(preds)}` 場未來賽事預測與 100 隊戰力榜已發佈。"
        )
        append_analysis_post(
            title=f"自我進化與核銷報告（樣本外 RPS {metrics.rps_1x2:.4f}）",
            summary_zh=f"完成 {len(settled)} 場完場核銷與 {metrics.matches_evaluated} 場五大聯賽樣本外滾動驗證。",
            body_markdown=reply_md,
            category="自我進化",
            tags=["五大聯賽", "自我進化"],
            source_issue_number=issue_number,
        )
        publish_site_data(params, metrics, models, preds, sheet_url=sheet_url)
        return reply_md

    # 非進化模式：直接計算最新戰力與現有基準指標
    metrics = run_walk_forward_backtest(histories, params, eval_season="2627")
    models = build_current_ratings(histories, params)

    if req["action"] == "refresh_all":
        settled = settle_predictions_from_history(histories)
        preds = generate_upcoming_predictions(models, params, days_ahead=5, force_refresh=force_refresh, log_to_ledger=True)
        top_lines = "\n".join(
            f"- **[{load_leagues_config()['leagues'][p.league]['name_zh']}] {p.home_name_zh} vs {p.away_name_zh}**（`{p.match_date}`）："
            f"預期 `{p.lambda_home:.2f}:{p.lambda_away:.2f}`｜主 `{p.prob_home_win*100:.1f}%` / 和 `{p.prob_draw*100:.1f}%` / 客 `{p.prob_away_win*100:.1f}%`"
            for p in preds[:8]
        )
        reply_md = (
            f"### 五大聯賽純足球情報已全面刷新\n\n"
            f"- 已補齊最新完場賽果（新核銷 `{len(settled)}` 場），並更新未來 5 日共 **`{len(preds)}`** 場五大聯賽預測。\n\n"
            f"#### 焦點場次速覽\n{top_lines or '- 目前未來 5 日暫無未開波賽事。'}"
        )
        append_analysis_post(
            title=f"五大聯賽全線情報刷新（{len(preds)} 場最新預測）",
            summary_zh=f"已更新未來 5 日共 {len(preds)} 場歐洲五大聯賽純足球預測與 100 隊對手修正戰力榜。",
            body_markdown=reply_md,
            category="全面刷新",
            tags=["五大聯賽", "情報更新"],
            source_issue_number=issue_number,
        )
        publish_site_data(params, metrics, models, preds, sheet_url=sheet_url)
        return reply_md

    # === 單場指定對賽即時分析（自動尋找 ESPN 官方 22 人正選／陣容／休息日數）===
    home_id = canonical_team_id(req["home"])
    away_id = canonical_team_id(req["away"])
    league = req["league"]
    if league not in models:
        # 自動從五大聯賽戰力榜推斷所屬聯賽
        for lg_code, mod in models.items():
            if home_id in mod.teams or away_id in mod.teams:
                league = lg_code
                break
        if league not in models:
            league = "EPL"

    model = models[league]
    matched_fx = None
    try:
        fxs = fetch_upcoming_fixtures(league, days_ahead=7, enrich_details=True, force_refresh=force_refresh)
        for fx in fxs:
            if fx.home_team == home_id and fx.away_team == away_id:
                matched_fx = fx
                break
    except Exception:
        pass

    today_str = datetime.now(timezone.utc).date().isoformat()
    if matched_fx:
        intel = build_match_intelligence(
            home_profile=model.get_team(home_id),
            away_profile=model.get_team(away_id),
            league_avg_corners=model.league_avg_corners,
            intel_cfg=params["intelligence"],
            home_roster=matched_fx.home_roster,
            away_roster=matched_fx.away_roster,
            home_starters=matched_fx.home_starters,
            away_starters=matched_fx.away_starters,
            home_rest_days=matched_fx.home_rest_days,
            away_rest_days=matched_fx.away_rest_days,
            home_matches_14d=matched_fx.home_matches_14d,
            away_matches_14d=matched_fx.away_matches_14d,
        )
        m_date = matched_fx.match_date
        kickoff = matched_fx.kickoff_utc
        headlines = matched_fx.news_headlines
    else:
        intel = build_match_intelligence(
            home_profile=model.get_team(home_id),
            away_profile=model.get_team(away_id),
            league_avg_corners=model.league_avg_corners,
            intel_cfg=params["intelligence"],
        )
        m_date = today_str
        kickoff = ""
        headlines = []

    pred = predict_match_pure_football(
        rating_model=model,
        home_team=home_id,
        away_team=away_id,
        match_date=m_date,
        sim_cfg=params["simulator"],
        intel=intel,
        kickoff_utc=kickoff,
        news_headlines=headlines,
    )
    upsert_prediction_ledger(pred)

    hkjc_block = ""
    if req.get("hkjc_odds") and req.get("hkjc_market") and req.get("hkjc_line") is not None:
        try:
            chk = check_hkjc_payout_against_prediction(
                pred,
                market=str(req["hkjc_market"]),
                side=str(req.get("hkjc_side") or "home"),
                home_or_ou_line=float(req["hkjc_line"]),
                hkjc_odds=float(req["hkjc_odds"]),
            )
            hkjc_block = (
                f"#### 可選最終步驟：馬會派彩期望值檢核（預測已完全鎖定後才對照）\n"
                f"- **檢核項目**：{chk.selection_zh}（馬會實盤 `{chk.hkjc_odds:.2f}` vs 獨立公平賠率 `{chk.model_fair_odds:.2f}`）\n"
                f"- **獨立有效贏面**：`{chk.model_win_prob*100:.1f}%` ｜ **期望值**：`{chk.expected_value_pct:+.2f}%`\n"
                f"- **紀律結論**：{chk.verdict_zh}"
            )
        except Exception:
            pass

    reply_md = _format_single_match_markdown(pred, extra_notes=str(req.get("notes", "")), hkjc_block=hkjc_block)
    lg_zh = load_leagues_config()["leagues"][league]["name_zh"]
    append_analysis_post(
        title=f"[{lg_zh}] {pred.home_name_zh} vs {pred.away_name_zh}（應網站要求即時分析）",
        summary_zh=f"預期入球 {pred.lambda_home:.2f}:{pred.lambda_away:.2f}｜主 {pred.prob_home_win*100:.1f}% / 和 {pred.prob_draw*100:.1f}% / 客 {pred.prob_away_win*100:.1f}%｜{pred.confidence_band_zh}",
        body_markdown=reply_md,
        category="指定場次分析",
        tags=[lg_zh, pred.home_name_zh, pred.away_name_zh],
        source_issue_number=issue_number,
    )

    preds = generate_upcoming_predictions(models, params, days_ahead=5, force_refresh=False, log_to_ledger=False)
    # 確保剛分析嘅單場一定喺未來清單中並更新為最新狀態
    preds = [p for p in preds if p.prediction_id != pred.prediction_id]
    preds.insert(0, pred)
    publish_site_data(params, metrics, models, preds, sheet_url=sheet_url)
    return reply_md


def main() -> None:
    parser = argparse.ArgumentParser(description="處理網站提交之純足球分析請求")
    parser.add_argument("--title", default="")
    parser.add_argument("--body", default="")
    parser.add_argument("--body-file", default="")
    parser.add_argument("--issue-number", type=int, default=None)
    parser.add_argument("--reply-out", default="")
    parser.add_argument("--no-refresh", action="store_true")
    args = parser.parse_args()

    body = Path(args.body_file).read_text(encoding="utf-8") if args.body_file else args.body
    reply = handle_analysis_request(
        title=args.title,
        body=body,
        issue_number=args.issue_number,
        force_refresh=not args.no_refresh,
    )
    if args.reply_out:
        Path(args.reply_out).write_text(reply, encoding="utf-8")
    print(reply)


if __name__ == "__main__":
    main()
