"""雙向網站請求與追問留言自動處理引擎（支援 25 個全球驗證聯賽＋冷門聯賽防亂算保護）。

功能：
1. 新請求處理（`issues` opened / labeled `analysis-request`）：
   - 原生即時支援 **25 個全球已驗證結構化數據聯賽**：
     - 歐洲五大聯賽（英超、德甲、西甲、意甲、法甲）
     - 11 個歐洲主流／次級聯賽（英冠、德乙、西乙、意乙、法乙、荷甲、葡超、蘇超、比甲、土超、希超，全部含 26/27 真實 xG）
     - 9 個全球與洲際聯賽（歐聯、歐霸、亞冠、美職、日職、澳職、墨超、巴甲、沙特聯）
   - 若用戶輸入上述 25 個聯賽以外嘅超冷門賽事（如泰超、港超），系統**絕不以假默認值亂計**，而係誠實標記待即時情報搜集。
2. 追問留言處理（`issue_comment` created）：
   - 用戶喺任何分析請求下直接留言追問（例如「刷新正選」、「如果缺前鋒會點」、「幫我睇大細 2.5」、「對比馬會 1.85 賠率」），雲端引擎即刻重算並直接喺該留言下回覆！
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
from football_v2.ingestion import fetch_upcoming_fixtures, load_merged_league_history
from football_v2.intelligence import build_match_intelligence
from football_v2.predictor import MatchPrediction, predict_match_pure_football
from football_v2.ratings import fit_league_ratings
from football_v2.sheets_sync import load_sheets_state
from football_v2.team_names import canonical_team_id
from football_v2.web_publish import append_analysis_post, publish_site_data


def _build_league_alias_map() -> dict[str, str]:
    leagues_cfg = load_leagues_config()["leagues"]
    mp: dict[str, str] = {}
    for code, meta in leagues_cfg.items():
        mp[code.upper()] = code
        mp[str(meta.get("name_zh", "")).upper()] = code
    # 常見別名
    mp.update({
        "英冠": "CHAMPIONSHIP", "CHAMPIONSHIP": "CHAMPIONSHIP",
        "德乙": "BUNDESLIGA2", "西乙": "SEGUNDA", "意乙": "SERIEB", "法乙": "LIGUE2",
        "荷甲": "EREDIVISIE", "葡超": "LIGA_PORTUGAL", "蘇超": "SCOTLAND",
        "比甲": "BELGIUM", "土超": "TURKEY", "希超": "GREECE",
        "歐聯": "UCL", "歐冠": "UCL", "CHAMPIONS LEAGUE": "UCL",
        "歐霸": "UEL", "歐聯盃": "UEL", "EUROPA LEAGUE": "UEL",
        "亞冠": "ACL", "亞冠精英": "ACL", "AFC CHAMPIONS": "ACL",
        "美職": "MLS", "日職": "JLEAGUE", "J1": "JLEAGUE",
        "澳職": "ALEAGUE", "A聯": "ALEAGUE", "墨超": "LIGAMX",
        "巴甲": "BRASILEIRAO", "沙特聯": "SAUDI", "沙職": "SAUDI",
    })
    return mp


def parse_request_payload(title: str, body: str) -> dict[str, Any]:
    """從網站生成的結構化 Issue 內文解析用戶分析請求（同時相容自由中文輸入）。"""
    parsed: dict[str, Any] = {
        "action": "match",
        "league": "",
        "league_raw": "",
        "home": "",
        "away": "",
        "notes": "",
        "hkjc_market": "",
        "hkjc_side": "",
        "hkjc_line": None,
        "hkjc_odds": None,
    }

    m_json = re.search(r"```json\s*(\{.*?\})\s*```", body, re.DOTALL)
    if m_json:
        try:
            obj = json.loads(m_json.group(1))
            for k in parsed:
                if k in obj and obj[k] not in (None, ""):
                    parsed[k] = obj[k]
        except Exception:
            pass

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

    lg_raw = str(parsed["league"]).strip()
    parsed["league_raw"] = lg_raw
    alias_map = _build_league_alias_map()
    parsed["league"] = alias_map.get(lg_raw.upper(), lg_raw.upper())

    act = str(parsed["action"]).lower()
    combined = f"{title} {body}".lower()
    if "free_qa" in act or "自由問答" in combined or "[提問]" in title or "[追問]" in title:
        parsed["action"] = "free_qa"
    elif "settle" in act or "evolve" in act or "核銷" in combined or "自我進化" in combined:
        parsed["action"] = "settle_evolve"
    elif "refresh" in act or "全部" in act or "刷新全部" in combined:
        parsed["action"] = "refresh_all"
    elif not parsed["home"] and not parsed["away"]:
        # 沒填對賽隊名但有問題文字 -> 當作自由問答處理
        parsed["action"] = "free_qa" if (parsed["notes"] or body.strip()) else "refresh_all"
    else:
        parsed["action"] = "match"

    if parsed["action"] == "match" and (not parsed["home"] or not parsed["away"]):
        m_vs = re.search(r"([^\[\]｜|]+?)\s+vs\.?\s+([^\[\]｜|（(]+)", f"{title}\n{body}", re.IGNORECASE)
        if m_vs:
            parsed["home"] = parsed["home"] or m_vs.group(1).strip()
            parsed["away"] = parsed["away"] or m_vs.group(2).strip()

    return parsed


def _format_single_match_markdown(pred: MatchPrediction, extra_notes: str = "", hkjc_block: str = "") -> str:
    leagues_cfg = load_leagues_config()["leagues"]
    lg_zh = leagues_cfg.get(pred.league, {}).get("name_zh", pred.league)
    xi_str = "官方 22 人正選已核實" if pred.official_xi_confirmed else "賽前預估（開波前約 1 小時公佈官方正選後可再留言「刷新正選」）"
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
    lines.extend([
        "",
        "> **想追問呢場波？** 直接喺下面留言（例如：「刷新正選」、「列出完整讓球／大小線」、「對比馬會 主 -0.5 1.85 賠率」），雲端引擎會自動即時回覆！",
    ])
    return "\n".join(lines)


def _evaluate_any_supported_league_match(
    league: str,
    home_raw: str,
    away_raw: str,
    params: dict[str, Any],
    force_refresh: bool = True,
) -> tuple[MatchPrediction | None, str | None]:
    """支援全部 25 個已驗證全球聯賽即時建模預測；遇未覆蓋冷門聯賽誠實回傳錯誤原因，絕不亂估。"""
    leagues_cfg = load_leagues_config()["leagues"]
    if league not in leagues_cfg:
        return (
            None,
            f"聯賽 `{league}` 暫未列入 25 個自動化結構數據聯賽（目前原生支援歐洲五大＋11個歐洲主流聯賽＋歐聯/歐霸/亞冠/美職/日職/澳職/墨超/巴甲/沙特聯）。為杜絕假數據亂算，系統已標記為「待即時情報搜集」，請通知 AI 搜集真實最新賽績與陣容後發佈。",
        )

    recs = load_merged_league_history(league, include_espn_recent=True, force_refresh=force_refresh)
    if len(recs) < 10:
        return (
            None,
            f"聯賽 `{leagues_cfg[league]['name_zh']}` 目前僅抓取到 `{len(recs)}` 場歷史紀錄，樣本不足以建立可靠對手修正評分，已安全暫停自動推算以防雜訊污染。",
        )

    tomorrow = (datetime.now(timezone.utc).date() + timedelta(days=1)).isoformat()
    model = fit_league_ratings(recs, league=league, as_of_date=tomorrow, ratings_cfg=params["ratings"], current_season="2627")

    home_id = canonical_team_id(home_raw)
    away_id = canonical_team_id(away_raw)

    # 模糊隊名對齊（方便用戶輸入英文簡稱或部分隊名）
    def _fuzzy_find(tid: str) -> str:
        if tid in model.teams:
            return tid
        for k in model.teams:
            if tid and (tid in k or k in tid):
                return k
        return tid

    home_id = _fuzzy_find(home_id)
    away_id = _fuzzy_find(away_id)

    if home_id not in model.teams and away_id not in model.teams:
        return (
            None,
            f"喺 `{leagues_cfg[league]['name_zh']}` 數據庫未能同時配對 `{home_raw}` 與 `{away_raw}`（可能隊名拼寫差異或該隊屬其他聯賽），已暫停推算以免誤用空白先驗。請檢查隊名或通知 AI 即時搜集。",
        )

    matched_fx = None
    if leagues_cfg[league].get("espn_slug"):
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
    return (pred, None)


def handle_followup_comment(
    issue_title: str,
    issue_body: str,
    comment_body: str,
    issue_number: int | None = None,
    history: list[dict[str, str]] | None = None,
) -> str:
    """處理用戶喺分析請求串下留言追問（支援 Gemini AI 實時搜尋自由答問＋純數學重算）。"""
    from football_v2.ai_responder import ask_gemini_with_search, is_ai_configured

    req = parse_request_payload(issue_title, issue_body)
    params = load_model_params()
    q = comment_body.strip()

    # 若屬 25 個結構聯賽單場賽事，先跑自家純足球數學模型提供精準數據底座
    math_context = ""
    pred = None
    if req["action"] == "match" and req["home"] and req["away"]:
        force_ref = any(k in q for k in ("刷新", "正選", "最新", "重算", "更新"))
        pred, _ = _evaluate_any_supported_league_match(
            req["league"], req["home"], req["away"], params, force_refresh=force_ref
        )
        if pred is not None:
            math_context = _format_single_match_markdown(pred)

    # 優先使用 Gemini + Google Search 進行自由多輪對話回覆（若已設定 GEMINI_API_KEY）
    if is_ai_configured():
        ai_reply, ai_err = ask_gemini_with_search(
            user_question=f"原主題：{issue_title}\n用戶追問：{q}",
            model_context_md=math_context,
            conversation_history=history,
        )
        if ai_reply:
            return f"### AI 即時追問回覆\n\n{ai_reply}"

    # 若尚未設定 GEMINI_API_KEY，退回純數學定量回覆
    if pred is None:
        return (
            "### 收到你嘅自由追問留言\n\n"
            f"> 「{q}」\n\n"
            "- 目前雲端尚未設定 `GEMINI_API_KEY`，純 Python 引擎只支援 25 個主流聯賽嘅數學重算（如「刷新正選」、「列出讓球表」、「對比馬會 主 -0.5 1.85」）。\n"
            "- **想開通 24/7 自由中文問答**：只需到倉庫 Settings → Secrets → Actions 新增一條免費嘅 `GEMINI_API_KEY`，之後每一條自由追問都會於 15 秒內由 AI 實時搜尋回答！"
        )

    blocks: list[str] = [f"### 即時追問回覆：{pred.home_name_zh} vs {pred.away_name_zh}", ""]
    blocks.append(
        f"- **最新獨立純足球推算**：預期入球 `{pred.lambda_home:.2f} : {pred.lambda_away:.2f}`｜"
        f"主 `{pred.prob_home_win*100:.1f}%` / 和 `{pred.prob_draw*100:.1f}%` / 客 `{pred.prob_away_win*100:.1f}%`｜"
        f"正選狀態：`{'官方 22 人已核實' if pred.official_xi_confirmed else '賽前預估'}`"
    )

    if any(k in q for k in ("讓球", "盤口", "大細", "大小", "全表", "波膽", "詳細")):
        ah_rows = " ｜ ".join(
            f"主`{ln}` `{v['effective_home_prob']*100:.1f}%` (公賠 `{v['fair_home_odds']}`)"
            for ln, v in pred.ah_home_fair_table.items()
            if ln in ("-1", "-0.75", "-0.5", "-0.25", "+0", "+0.25", "+0.5", "+0.75", "+1")
        )
        ou_rows = " ｜ ".join(
            f"大`{ln}` `{v['effective_over_prob']*100:.1f}%` / 細 `{v['effective_under_prob']*100:.1f}%`"
            for ln, v in pred.ou_fair_table.items()
            if ln in ("2", "2.25", "2.5", "2.75", "3")
        )
        blocks.append(f"- **完整主隊讓球公平表**：{ah_rows}")
        blocks.append(f"- **完整入球大細公平表**：{ou_rows}")

    m_ov = re.search(r"(主|客|大|細|over|under|home|away)\s*([+-]?\d+(?:\.\d+)?)\s*[@\s]\s*(\d+\.\d+)", q, re.IGNORECASE)
    if m_ov:
        side_raw, line_s, odds_s = m_ov.group(1).lower(), m_ov.group(2), m_ov.group(3)
        mkt = "OU" if side_raw in ("大", "細", "over", "under") else "AH"
        sd = "over" if side_raw in ("大", "over") else ("under" if side_raw in ("細", "under") else ("home" if side_raw in ("主", "home") else "away"))
        try:
            chk = check_hkjc_payout_against_prediction(pred, mkt, sd, float(line_s), float(odds_s))
            blocks.append(
                f"- **可選馬會派彩期望值對照**：{chk.selection_zh}（馬會 `{chk.hkjc_odds:.2f}` vs 獨立公賠 `{chk.model_fair_odds:.2f}`）"
                f"→ 獨立贏面 **`{chk.model_win_prob*100:.1f}%`**、期望值 **`{chk.expected_value_pct:+.2f}%`**（{chk.verdict_zh}）"
            )
        except Exception as exc:
            blocks.append(f"- 賠率對照格式提示：{exc}")

    if pred.home_lineup_notes or pred.away_lineup_notes or pred.tactical_notes_zh:
        blocks.append("- **陣容與戰術補充**：" + "；".join(pred.home_lineup_notes[:1] + pred.away_lineup_notes[:1] + pred.tactical_notes_zh[:2]))

    blocks.append(
        "\n> *（備註：如欲啟用自由中文問答與實時新聞搜尋，只需於 GitHub Secrets 新增免費 `GEMINI_API_KEY` 即可 24/7 自動啟用。）*"
    )
    return "\n".join(blocks)


def handle_analysis_request(
    title: str,
    body: str,
    issue_number: int | None = None,
    force_refresh: bool = True,
) -> str:
    """執行分析請求、更新網站動態牆與 site_data.json，並回傳中文 Markdown 回覆。"""
    from football_v2.ai_responder import ask_gemini_with_search, is_ai_configured

    req = parse_request_payload(title, body)
    histories = load_all_top5_histories(force_refresh=force_refresh)
    params = load_model_params()
    sheet_url = load_sheets_state().get("url")

    # === 自由問答模式（任何足球問題、冷門球賽、戰術或盤口疑問）===
    if req["action"] == "free_qa":
        question_txt = req["notes"] or body.strip() or title.strip()
        if is_ai_configured():
            ai_reply, ai_err = ask_gemini_with_search(user_question=f"{title}\n\n{question_txt}")
            if ai_reply:
                reply_md = f"### AI 即時足球問答\n\n{ai_reply}"
                append_analysis_post(
                    title=title.replace("[提問]", "").strip() or "自由問答分析",
                    summary_zh=question_txt[:110],
                    body_markdown=reply_md,
                    category="自由問答",
                    tags=["AI即時解答"],
                    source_issue_number=issue_number,
                )
                metrics = run_walk_forward_backtest(histories, params, eval_season="2627")
                models = build_current_ratings(histories, params)
                preds = generate_upcoming_predictions(models, params, days_ahead=5, force_refresh=False, log_to_ledger=False)
                publish_site_data(params, metrics, models, preds, sheet_url=sheet_url)
                return reply_md
            return f"### AI 實時問答暫時失敗\n\n- 錯誤原因：`{ai_err}`\n- 請稍後再試，或於 AI 對話中通知處理請求 #{issue_number or ''}。"

        return (
            f"### 待即時情報搜集（尚未設定 AI_API_KEY）\n\n"
            f"- **你的提問**：{question_txt}\n"
            f"- **香港免 VPN 開通 24/7 網站自由問答**：只需到 GitHub 倉庫 `Settings → Secrets and variables → Actions` 新增一條 **`AI_API_KEY`**（支援香港 100% 免 VPN 直連之 **OpenRouter 免費額度** `sk-or-...` 或 **DeepSeek** `sk-...`，系統會自動識別並搭配實時網頁搜尋回答！）。\n"
            f"- 未設定前，你亦可直接喺 AI 對話講「處理網站請求 #{issue_number or ''}」。"
        )

    if req["action"] == "settle_evolve":
        settled = settle_predictions_from_history(histories)
        params, before_m, metrics, upgraded = evolve_model_parameters(
            histories, params=params, tune_season="2526", eval_season="2627", apply_upgrade=True
        )
        models = build_current_ratings(histories, params)
        preds = generate_upcoming_predictions(models, params, days_ahead=5, force_refresh=False, log_to_ledger=True)
        reply_md = (
            f"### 完場核銷與嚴格跨季盲測進化完成\n\n"
            f"- **新核銷賽果場數**：`{len(settled)}` 場\n"
            f"- **防污染驗證規則**：只用 `2025/26` 調參，鎖死後對未觸碰嘅 `2026/27`（`{metrics.matches_evaluated}` 場）作 100% 純盲測\n"
            f"- **2026/27 跨季盲測 RPS**：進化前 `{before_m.rps_1x2:.5f}` → 進化後 **`{metrics.rps_1x2:.5f}`**（參數升級：`{'是' if upgraded else '維持現行最佳'}`）\n"
            f"- **對比雙基準**：領先聯賽歷史先驗 `{metrics.rps_skill_vs_prior_pct:+.2f}%` ｜ 領先舊版簡易泊松 `{metrics.rps_skill_vs_v1_pct:+.2f}%`\n"
            f"- **網站已同步更新**：最新 `{len(preds)}` 場未來賽事預測與 100 隊戰力榜已發佈。"
        )
        append_analysis_post(
            title=f"嚴格跨季盲測與核銷報告（26/27 盲測 RPS {metrics.rps_1x2:.4f}）",
            summary_zh=f"以 25/26 調參並於 26/27 共 {metrics.matches_evaluated} 場完全盲測驗證，同步核銷 {len(settled)} 場完場賽果。",
            body_markdown=reply_md,
            category="自我進化",
            tags=["五大聯賽", "跨季盲測"],
            source_issue_number=issue_number,
        )
        publish_site_data(params, metrics, models, preds, sheet_url=sheet_url)
        return reply_md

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

    # === 單場指定對賽即時分析（支援 25 聯賽數學模型 ＋ 若屬冷門聯賽或附有自由問題則由 Gemini 實時搜尋補強）===
    leagues_cfg = load_leagues_config()["leagues"]
    league = req["league"]
    if league not in leagues_cfg:
        h_cid = canonical_team_id(req["home"])
        a_cid = canonical_team_id(req["away"])
        for lg_code, mod in models.items():
            if h_cid in mod.teams or a_cid in mod.teams:
                league = lg_code
                break

    pred, err = _evaluate_any_supported_league_match(
        league, req["home"], req["away"], params, force_refresh=force_refresh
    )
    if err or pred is None:
        # 冷門聯賽（例如泰超）：若有 GEMINI_API_KEY，直接啟用 Google Search 實時查最新賽績、傷停、陣容並回答！
        if is_ai_configured():
            q_full = (
                f"請以純足球情報原則分析 [{req['league_raw'] or league}] {req['home']} vs {req['away']}，"
                f"先上網核實最新積分榜、主客攻守、近況、傷停正選與體能賽程，再回應補充問題：{req.get('notes', '無')}"
            )
            ai_reply, _ = ask_gemini_with_search(user_question=q_full)
            if ai_reply:
                reply_md = f"### [{req['league_raw'] or league}] {req['home']} vs {req['away']} — AI 實時情報分析\n\n{ai_reply}"
                append_analysis_post(
                    title=f"[{req['league_raw'] or league}] {req['home']} vs {req['away']}（AI 實時情報分析）",
                    summary_zh=f"透過實時網路情報核實 {req['home']} vs {req['away']} 賽績、正選與提問回覆。",
                    body_markdown=reply_md,
                    category="全球即時情報",
                    tags=[req['league_raw'] or league, req['home'], req['away']],
                    source_issue_number=issue_number,
                )
                preds = generate_upcoming_predictions(models, params, days_ahead=5, force_refresh=False, log_to_ledger=False)
                publish_site_data(params, metrics, models, preds, sheet_url=sheet_url)
                return reply_md

        return (
            f"### 待即時情報搜集（拒絕假數據亂算）\n\n"
            f"- **請求賽事**：`{req['league_raw'] or league}` — {req['home']} vs {req['away']}\n"
            f"- **系統說明**：{err}\n"
            f"- **開通冷門聯賽全自動實時分析**：只需喺 GitHub Secrets 新增免費 `GEMINI_API_KEY`，雲端就會自動上網查任何冷門聯賽（如泰超）同直接回答你嘅補充問題！\n"
            f"- 未設定前，可喺 AI 對話中直接講「處理網站請求 #{issue_number or ''}」。"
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
    # 若用戶同時附帶自由中文補充問題且已設定 GEMINI_API_KEY，追加 AI 針對性解答
    if req.get("notes") and is_ai_configured():
        ai_extra, _ = ask_gemini_with_search(
            user_question=f"針對 {pred.home_name_zh} vs {pred.away_name_zh}，請回答用戶補充問題：{req['notes']}",
            model_context_md=reply_md,
        )
        if ai_extra:
            reply_md += f"\n\n---\n#### AI 針對你補充問題嘅即時解答\n\n{ai_extra}"

    lg_zh = leagues_cfg[league]["name_zh"]
    append_analysis_post(
        title=f"[{lg_zh}] {pred.home_name_zh} vs {pred.away_name_zh}（應網站要求即時分析）",
        summary_zh=f"預期入球 {pred.lambda_home:.2f}:{pred.lambda_away:.2f}｜主 {pred.prob_home_win*100:.1f}% / 和 {pred.prob_draw*100:.1f}% / 客 {pred.prob_away_win*100:.1f}%｜{pred.confidence_band_zh}",
        body_markdown=reply_md,
        category="指定場次分析",
        tags=[lg_zh, pred.home_name_zh, pred.away_name_zh],
        source_issue_number=issue_number,
    )

    preds = generate_upcoming_predictions(models, params, days_ahead=5, force_refresh=False, log_to_ledger=False)
    preds = [p for p in preds if p.prediction_id != pred.prediction_id]
    preds.insert(0, pred)
    publish_site_data(params, metrics, models, preds, sheet_url=sheet_url)
    return reply_md


def main() -> None:
    parser = argparse.ArgumentParser(description="處理網站提交之純足球分析請求與自由追問留言")
    parser.add_argument("--mode", choices=("issue", "comment"), default="issue")
    parser.add_argument("--title", default="")
    parser.add_argument("--body", default="")
    parser.add_argument("--body-file", default="")
    parser.add_argument("--comment-file", default="")
    parser.add_argument("--history-file", default="")
    parser.add_argument("--issue-number", type=int, default=None)
    parser.add_argument("--reply-out", default="")
    parser.add_argument("--no-refresh", action="store_true")
    args = parser.parse_args()

    body = Path(args.body_file).read_text(encoding="utf-8") if args.body_file else args.body
    if args.mode == "comment":
        comment = Path(args.comment_file).read_text(encoding="utf-8") if args.comment_file else ""
        history = (
            json.loads(Path(args.history_file).read_text(encoding="utf-8"))
            if args.history_file and Path(args.history_file).exists()
            else None
        )
        reply = handle_followup_comment(
            issue_title=args.title,
            issue_body=body,
            comment_body=comment,
            issue_number=args.issue_number,
            history=history,
        )
    else:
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
