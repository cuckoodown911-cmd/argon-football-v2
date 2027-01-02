"""Argon Football v5.0 — 四層全鏈路情報、全球尖端盤後驗共振與雙向閉環自學引擎。

核心架構：
1. 10 大真實 HxG 主戰場（8 歐洲夜波＋2 亞太晏晝波）各自使用獨立 Walk-Forward 自學參數（`config/league_params.json`），
   並由第二層（`intelligence.py`）全階段接入 ESPN 球員賽季產出／傷停／休息日數／死球相剋／運氣回歸。
2. 第四層（`market_prior.py`）結合馬會雙邊 Power-Devig 去水、初盤資金流向及 ESPN 全球公開尖端盤共識，
   以兩階段貝葉斯後驗期望值（`post_ev_pct`）取代一刀切 58% 死線，全面封殺 <1.78 低水重抽水陷阱並優先選擇低抽水亞洲讓球（HDC）。
3. 每場按開波倒數自動執行 `T-6h → T-2h → T-45m 22人官方正選重算＆Top2後衛硬紅線安檢 → FT + CLV`；
   `[CANCEL]` 嚴格執行 0 注空倉策略（嚴禁反手買對家）。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import Any

from football_v2 import DATA_DIR, ROOT_DIR, load_leagues_config
from football_v2.evolution import load_model_params
from football_v2.hkjc_live import fetch_hkjc_live_matches, parse_hkjc_line
from football_v2.ingestion import MatchRecord, load_merged_league_history
from football_v2.learning_chart import generate_learning_artifacts
from football_v2.learning_engine import get_effective_league_params
from football_v2.learning_ledger import (
    LEARNING_LEDGER_PATH,
    append_runtime_gate_block,
    load_learning_ledger,
    record_learning_snapshot,
    save_learning_ledger,
    settle_learning_ledger,
)
from football_v2.intelligence import build_match_intelligence
from football_v2.lineup_guard import (
    detect_midweek_continental_fatigue,
    fetch_official_boxscore,
    fetch_team_core_profile,
    inspect_prematch_lineups,
)
from football_v2.market_prior import (
    ensure_opening_odds_recorded,
    evaluate_posterior_market_edge,
    fetch_espn_global_market_map,
)
from football_v2.predictor import predict_match_pure_football
from football_v2.ratings import fit_league_ratings
from football_v2.raw_packet import CORE_XG_LEAGUES, STAGING_TEST_LEAGUES, build_and_write_raw_packet, compute_team_whole_picture
from football_v2.results_chart import generate_results_artifacts
from football_v2.email_notify import send_muse_email
from football_v2.team_names import canonical_team_id
from football_v2.telegram_notify import send_telegram_message


def _notify_all(subject: str, html_msg: str, dry_run: bool = False) -> dict[str, Any]:
    """雙通道同步推送：Telegram 秒叮 ＋ Muse AI 專屬電郵（任一未設 Secrets 自動跳過）。"""
    tg_res = send_telegram_message(html_msg, dry_run=dry_run)
    em_res = send_muse_email(subject=subject, html_body=html_msg, dry_run=dry_run)
    return {"sent": bool(tg_res.get("sent") or em_res.get("sent")), "telegram": tg_res, "email": em_res}

HKT = timezone(timedelta(hours=8))
STATE_PATH = DATA_DIR / "autopilot_state.json"
LEDGER_PATH = DATA_DIR / "autopilot_ledger.jsonl"
STAGE_LEDGER_PATH = DATA_DIR / "stage_ledger.jsonl"
LATEST_MD_PATH = ROOT_DIR / "docs" / "autopilot_latest.md"
STAGE_KEYS = ("EARLY", "T6H", "T2H", "T45M")

EFL_NO_SHORT_FAV = frozenset({"CHAMPIONSHIP", "LEAGUE1", "LEAGUE2"})
EFL_LOWER_TIERS = frozenset({"LEAGUE1", "LEAGUE2"})
CALENDAR_YEAR_LEAGUES = frozenset({"NORWAY", "SWEDEN", "FINLAND", "MLS", "BRASILEIRAO"})
MARQUEE_LEAGUES = CORE_XG_LEAGUES
MAX_SANE_EV_PCT = 22.0
MAX_SANE_EV_EFL_LOWER = 18.0
MAIN_ODDS_MIN_HAD = 1.78
MAIN_ODDS_MAX_HAD = 2.25
MAIN_ODDS_MIN_HIL = 1.78
MAIN_ODDS_MAX_HIL = 2.25


def compute_clv_pct(bet_odds: float | None, closing_odds: float | None) -> float | None:
    """計算 CLV（Closing Line Value %）：(落注水位 / 開波前收盤水位 - 1) * 100%。正值代表跑贏收盤線。"""
    if bet_odds is None or closing_odds is None:
        return None
    b = float(bet_odds)
    c = float(closing_odds)
    if b <= 1.0 or c <= 1.0:
        return None
    return round((b / c - 1.0) * 100.0, 2)


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _now_hkt() -> datetime:
    return _now_utc().astimezone(HKT)


def _parse_iso(ts: str) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(timezone.utc)
    except Exception:
        return None


def _fmt_hkt(ts: str) -> str:
    dt = _parse_iso(ts)
    if not dt:
        return ts[5:16]
    return dt.astimezone(HKT).strftime("%m-%d %H:%M")


def classify_stage_window(mins_to_ko: float) -> str | None:
    """按距離開波分鐘數判定自動覆核階段（T45M 覆蓋 10–80 分鐘，完整包覆核心 30–65 分鐘正選窗口並吸收 GitHub cron 延遲）。"""
    if 10.0 <= mins_to_ko <= 80.0:
        return "T45M"
    if 85.0 <= mins_to_ko <= 210.0:
        return "T2H"
    if 240.0 <= mins_to_ko <= 480.0:
        return "T6H"
    return None


def _prune_expired_traps(traps: list[dict[str, Any]], now_utc: datetime) -> list[dict[str, Any]]:
    """移除已開波或缺少 kickOffTime 的過期排雷紀錄，確保看板永不殘留舊比賽。"""
    kept: list[dict[str, Any]] = []
    for t in traps:
        ko = _parse_iso(t.get("kickOffTime", ""))
        if ko and ko > now_utc:
            kept.append(t)
    return kept


def format_odds_trajectory(history: list[dict[str, Any]]) -> str:
    """格式化多階段賠率走勢字串，例如 'T-6h 1.51 → T-2h 1.53 → T-45m 1.51'。"""
    if not history:
        return "-"
    parts = [f"{h.get('stage', '?')} {float(h['odds']):.2f}" for h in history if h.get("odds") is not None]
    return " → ".join(parts) if parts else "-"


def record_stage_snapshot(
    state: dict[str, Any],
    meta: dict[str, Any],
    stage_key: str,
    action: str,
    pick: dict[str, Any] | None,
    odds: float | None,
    model_p: float | None,
    ev_pct: float | None,
    now_utc: datetime,
    reason: str = "",
    overwrite: bool = False,
) -> None:
    """於每個自動巡邏時間段（EARLY / T6H / T2H / T45M）永久鎖定當時的推介盤口、水位與模型勝率。"""
    fid = meta.get("fid")
    if not fid or stage_key not in STAGE_KEYS:
        return
    tracker = state.setdefault("stage_tracker", {})
    entry = tracker.get(fid)
    if entry is None:
        ko_str = meta.get("kickOffTime", "")
        entry = {
            "fid": fid,
            "kickOffTime": ko_str,
            "ko_hkt": meta.get("ko_hkt") or _fmt_hkt(ko_str),
            "league": meta.get("league") or "",
            "league_zh": meta.get("league_zh") or meta.get("tourn_ch") or meta.get("league") or "",
            "espn_slug": meta.get("espn_slug") or "",
            "home_en": meta.get("home_en") or "",
            "away_en": meta.get("away_en") or "",
            "home_ch": meta.get("home_ch") or "",
            "away_ch": meta.get("away_ch") or "",
            "settled": False,
            "final_status": "TRACKING",
            "final_reason": "",
            "stages": {},
        }
        tracker[fid] = entry

    stages = entry.setdefault("stages", {})
    if stage_key not in stages or overwrite:
        snap: dict[str, Any] = {
            "action": action,
            "hkt": now_utc.astimezone(HKT).strftime("%m-%d %H:%M"),
        }
        if pick:
            snap["pick_label"] = pick.get("label", "")
            snap["market"] = pick.get("market", "")
            snap["side"] = pick.get("side", "")
            if pick.get("line") is not None:
                snap["line"] = pick.get("line")
            if pick.get("cond") is not None:
                snap["cond"] = pick.get("cond")
            if pick.get("backed_side"):
                snap["backed_side"] = pick.get("backed_side")
        if odds is not None:
            snap["odds"] = round(float(odds), 2)
        if model_p is not None:
            snap["model_p"] = round(float(model_p), 4)
        if ev_pct is not None:
            snap["ev_pct"] = round(float(ev_pct), 1)
        if reason:
            snap["reason"] = reason
        stages[stage_key] = snap

    if action in ("CANCEL", "MISSED"):
        entry["final_status"] = action
        if reason:
            entry["final_reason"] = reason
    elif stage_key == "T45M" and action == "BUY":
        entry["final_status"] = "GO"
        if reason:
            entry["final_reason"] = reason


def _load_state() -> dict[str, Any]:
    if STATE_PATH.exists():
        try:
            data = json.loads(STATE_PATH.read_text(encoding="utf-8"))
            data.setdefault("active_picks", {})
            data.setdefault("stage_tracker", {})
            data.setdefault("recent_traps", [])
            data.setdefault("xg_radar", [])
            data.setdefault("upcoming_radar", [])
            data.setdefault("upcoming_preview", [])
            data.setdefault("radar_sig", "")
            data.setdefault("schema_version", "3.0.0")
            return data
        except Exception:
            pass
    return {
        "schema_version": "3.0.0",
        "last_run_utc": None,
        "last_heartbeat_date": None,
        "active_picks": {},
        "stage_tracker": {},
        "recent_traps": [],
        "xg_radar": [],
        "upcoming_radar": [],
        "upcoming_preview": [],
        "radar_sig": "",
    }


def _save_state(state: dict[str, Any]) -> None:
    state["schema_version"] = "3.0.0"
    state["last_run_utc"] = _now_utc().isoformat()
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def _team_red_card_rate(clean_matches: list[MatchRecord], team: str, is_home: bool) -> float:
    """用嚴格過去比賽紅牌紀錄做貝葉斯收縮，計算球隊單場食紅機率（無數據聯賽自動退回基準值）。"""
    prior = 0.0838 if is_home else 0.0920
    gp = 0
    rc = 0
    for m in clean_matches:
        if m.home_team == team and m.home_red is not None:
            gp += 1
            if m.home_red > 0:
                rc += 1
        elif m.away_team == team and m.away_red is not None:
            gp += 1
            if m.away_red > 0:
                rc += 1
    return (rc + 25.0 * prior) / (gp + 25.0)


def _format_sim_line(sim_summary: dict[str, Any] | None) -> str:
    """格式化單行 v2.9 分鐘級動態模擬摘要（波膽／半場和／紅牌風險）。"""
    if not sim_summary or not sim_summary.get("top3_scores"):
        return ""
    return (
        f"🎬 分鐘模擬(v2.9)：頭3波膽 {sim_summary['top3_scores']}｜"
        f"半場和 {sim_summary.get('ht_draw_pct', 0):.0f}%（0-0 {sim_summary.get('ht_00_pct', 0):.0f}%）｜"
        f"紅牌風險 {sim_summary.get('red_risk_pct', 0):.0f}%"
    )


def _dedup_matches(matches: list[MatchRecord]) -> list[MatchRecord]:
    seen: set[tuple[str, str, str]] = set()
    out: list[MatchRecord] = []
    for m in matches:
        key = (m.match_date, m.home_team, m.away_team)
        if key in seen:
            continue
        seen.add(key)
        out.append(m)
    return out


def _fuzzy_match_team(raw_en: str, model_teams: dict[str, Any]) -> str | None:
    cid = canonical_team_id(raw_en or "")
    if cid in model_teams:
        return cid

    norm_toks = [
        t for t in re.sub(r"[^a-z0-9]+", " ", cid.replace("_", " ")).split()
        if len(t) >= 3 and t not in {"fc", "sc", "cf", "ac", "sv", "afc", "rcd", "cd", "ud", "fk", "sk", "kv", "kaa"}
    ]
    best_tid: str | None = None
    best_score = 0.0
    for tid, tr in model_teams.items():
        eff = float(getattr(tr, "effective_matches", 0.0))
        eff_bonus = min(eff, 20.0) * 0.05
        if cid in tid or tid in cid:
            sc = 10.0 + eff_bonus
        else:
            t_toks = set(tid.split("_"))
            overlap = sum(1 for tok in norm_toks if tok in t_toks)
            if overlap == 0:
                continue
            sc = overlap * 3.0 + eff_bonus
        if sc > best_score:
            best_score = sc
            best_tid = tid
    return best_tid


def _season_splits(clean_matches: list[MatchRecord], team: str, since_date: str) -> dict[str, Any]:
    cur = [m for m in clean_matches if m.match_date >= since_date]
    all_g = [m for m in cur if m.home_team == team or m.away_team == team]
    home_g = [m for m in cur if m.home_team == team]
    away_g = [m for m in cur if m.away_team == team]

    def _agg(arr: list[MatchRecord]) -> dict[str, Any]:
        if not arr:
            return {"gp": 0, "gf_avg": 0.0, "ga_avg": 0.0, "tot_avg": 0.0, "u25_rate": 0.5, "o25_rate": 0.5, "wins": 0, "blowout_gf3": 0}
        gf = sum(m.home_goals if m.home_team == team else m.away_goals for m in arr)
        ga = sum(m.away_goals if m.home_team == team else m.home_goals for m in arr)
        u25 = sum(1 for m in arr if (m.home_goals + m.away_goals) <= 2)
        wins = sum(1 for m in arr if (m.home_goals > m.away_goals if m.home_team == team else m.away_goals > m.home_goals))
        n = len(arr)
        return {
            "gp": n,
            "gf_avg": round(gf / n, 2),
            "ga_avg": round(ga / n, 2),
            "tot_avg": round((gf + ga) / n, 2),
            "u25_rate": round(u25 / n, 2),
            "o25_rate": round((n - u25) / n, 2),
            "wins": wins,
            "blowout_gf3": sum(1 for m in arr[-5:] if (m.home_goals if m.home_team == team else m.away_goals) >= 3),
        }

    l5 = all_g[-5:]
    l4 = all_g[-4:]
    l4_wins = sum(1 for m in l4 if (m.home_goals > m.away_goals if m.home_team == team else m.away_goals > m.home_goals))
    l5_tot_avg = round(sum(m.home_goals + m.away_goals for m in l5) / len(l5), 2) if l5 else 0.0
    l5_u25_cnt = sum(1 for m in l5 if (m.home_goals + m.away_goals) <= 2)
    l5_ga_avg = round(sum((m.away_goals if m.home_team == team else m.home_goals) for m in l5) / len(l5), 2) if l5 else 0.0
    return {
        "all": _agg(all_g),
        "home": _agg(home_g),
        "away": _agg(away_g),
        "l4_wins": l4_wins,
        "l5_gp": len(l5),
        "l5_tot_avg": l5_tot_avg,
        "l5_u25_cnt": l5_u25_cnt,
        "l5_ga_avg": l5_ga_avg,
    }


def _days_since_last_match(matches: list[MatchRecord], team_id: str, ko_utc_iso: str) -> int | None:
    """計算球隊對上一場聯賽距今開波日數，用於偵測周中 3–4 天快車疲勞與輪換高危期。"""
    ko_dt = _parse_iso(ko_utc_iso)
    if not ko_dt:
        return None
    ko_day = ko_dt.date()
    prev_dates = [
        datetime.strptime(m.match_date[:10], "%Y-%m-%d").date()
        for m in matches
        if (m.home_team == team_id or m.away_team == team_id) and m.match_date
    ]
    before = [d for d in prev_dates if d < ko_day]
    if not before:
        return None
    return (ko_day - max(before)).days


def _matches_played_last_14d(matches: list[MatchRecord], team_id: str, ko_utc_iso: str) -> int:
    """計算球隊開波前 14 日內已踢場數，供第二層體能與賽程密集度修正。"""
    ko_dt = _parse_iso(ko_utc_iso)
    if not ko_dt:
        return 0
    ko_day = ko_dt.date()
    start_day = ko_day - timedelta(days=14)
    cnt = 0
    for m in matches:
        if (m.home_team == team_id or m.away_team == team_id) and m.match_date:
            d = datetime.strptime(m.match_date[:10], "%Y-%m-%d").date()
            if start_day <= d < ko_day:
                cnt += 1
    return cnt


def _evaluate_single_pick_on_prediction(
    m: dict[str, Any],
    pk: dict[str, Any],
    pred_xi: Any,
    live_odds: float,
    global_mkt: dict[str, Any] | None = None,
    state: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """於 T-45m 確認 22 人官方正選後，對指定已鎖定盤口重新計算真實勝率、原始 EV% 與全球／馬會後驗 EV%。"""
    mkt = pk.get("market")
    side = pk.get("side")
    cond = str(pk.get("cond") or "0.0")
    lv = float(pk.get("line") or 0.0)
    push_w = 0.0
    if mkt == "HAD":
        prob = (
            float(pred_xi.prob_home_win)
            if side == "H"
            else (float(pred_xi.prob_away_win) if side == "A" else float(pred_xi.prob_draw))
        )
        ev_xi = (prob * live_odds - 1.0) * 100.0
        eff_p_xi = prob
        win_share_xi = prob
    elif mkt == "HDC":
        row = (pred_xi.ah_home_fair_table or {}).get(f"{lv:+g}")
        if not row:
            return None
        p_push_val = float(row.get("p_push", max(0.0, 1.0 - (row["p_win"] + row["p_half_win"] + row["p_half_loss"] + row["p_loss"]))))
        push_w = float(row.get("push_weight", p_push_val + 0.5 * (row["p_half_win"] + row["p_half_loss"])))
        if side == "H":
            ev_xi = (row["p_win"] * (live_odds - 1.0) + row["p_half_win"] * (live_odds - 1.0) * 0.5 - row["p_half_loss"] * 0.5 - row["p_loss"]) * 100.0
            eff_p_xi = float(row["effective_home_prob"])
            win_share_xi = float(row.get("ex_push_home_prob", (row["p_win"] + 0.5 * row["p_half_win"]) / max(1e-9, 1.0 - push_w)))
        else:
            ev_xi = (row["p_loss"] * (live_odds - 1.0) + row["p_half_loss"] * (live_odds - 1.0) * 0.5 - row["p_half_win"] * 0.5 - row["p_win"]) * 100.0
            eff_p_xi = float(row["effective_away_prob"])
            win_share_xi = float(row.get("ex_push_away_prob", (row["p_loss"] + 0.5 * row["p_half_loss"]) / max(1e-9, 1.0 - push_w)))
    elif mkt == "HIL":
        row = (pred_xi.ou_fair_table or {}).get(f"{lv:g}")
        if not row:
            return None
        p_push_ou = float(row.get("p_push", max(0.0, 1.0 - (row["p_over"] + row["p_half_over"] + row["p_half_under"] + row["p_under"]))))
        push_w = float(row.get("push_weight", p_push_ou + 0.5 * (row["p_half_over"] + row["p_half_under"])))
        if side == "Over":
            ev_xi = (row["p_over"] * (live_odds - 1.0) + row["p_half_over"] * (live_odds - 1.0) * 0.5 - row["p_half_under"] * 0.5 - row["p_under"]) * 100.0
            eff_p_xi = float(row["effective_over_prob"])
            win_share_xi = float(row.get("ex_push_over_prob", (row["p_over"] + 0.5 * row["p_half_over"]) / max(1e-9, 1.0 - push_w)))
        else:
            ev_xi = (row["p_under"] * (live_odds - 1.0) + row["p_half_under"] * (live_odds - 1.0) * 0.5 - row["p_half_over"] * 0.5 - row["p_over"]) * 100.0
            eff_p_xi = float(row["effective_under_prob"])
            win_share_xi = float(row.get("ex_push_under_prob", (row["p_under"] + 0.5 * row["p_half_under"]) / max(1e-9, 1.0 - push_w)))
    else:
        return None

    post_xi = evaluate_posterior_market_edge(
        m=m,
        market=str(mkt),
        side=str(side),
        cond=cond,
        line=lv,
        odds=float(live_odds),
        win_share_model=win_share_xi,
        push_weight=push_w,
        global_mkt=global_mkt,
        state=state,
    )
    return {
        "xg_h": round(float(pred_xi.lambda_home), 2),
        "xg_a": round(float(pred_xi.lambda_away), 2),
        "xg_tot": round(float(pred_xi.expected_total_goals), 2),
        "eff_p": round(float(eff_p_xi), 4),
        "ev_pct": round(float(ev_xi), 1),
        "post_ev_pct": round(float(post_xi["post_ev_pct"]), 2),
        "sim_summary": dict(getattr(pred_xi, "minute_sim_summary", None) or {}),
    }


def evaluate_candidates_with_gate_audit(
    m: dict[str, Any],
    pred: Any,
    h_split: dict[str, Any],
    a_split: dict[str, Any],
    h_fatigue: str | None,
    a_fatigue: str | None,
    h_rest_days: int | None = None,
    a_rest_days: int | None = None,
    global_mkt: dict[str, Any] | None = None,
    state: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, list[dict[str, Any]]]:
    """v5.0 雙向閘口審計＋全球尖端盤後驗價值評估：
    回傳 (通過主區閘口之最佳候選, 高危熱門排雷警示, 全部被攔截正EV影子候選連 gate_codes)。
    """
    lg = m["league"]
    pools = m.get("pools") or {}
    had_combs = (pools.get("HAD") or [{}])[0].get("combs") or {}
    max_ev = MAX_SANE_EV_EFL_LOWER if lg in EFL_LOWER_TIERS else MAX_SANE_EV_PCT

    trap_note: dict[str, Any] | None = None
    if lg in MARQUEE_LEAGUES:
        for side, prob, team_zh, split, fat in [
            ("H", pred.prob_home_win, m["home_ch"], h_split, h_fatigue),
            ("A", pred.prob_away_win, m["away_ch"], a_split, a_fatigue),
        ]:
            o = had_combs.get(side)
            if o and o <= 1.75:
                ev_pct = (prob * o - 1.0) * 100.0
                reasons: list[str] = []
                if ev_pct <= -12.0:
                    reasons.append(f"抽水過重(EV {ev_pct:+.1f}%)")
                if split["l5_gp"] >= 4 and split["l4_wins"] == 0:
                    reasons.append("近4輪聯賽0勝")
                if fat:
                    reasons.append(f"周中{fat}疲勞")
                if reasons:
                    trap_note = {
                        "fid": m["fid"],
                        "kickOffTime": m["kickOffTime"],
                        "ko_hkt": _fmt_hkt(m["kickOffTime"]),
                        "league_zh": m["league_zh"],
                        "match_zh": f"{m['home_ch']} v {m['away_ch']}",
                        "fav_zh": f"{team_zh} @ {o:.2f}",
                        "reason": "＋".join(reasons),
                    }
                    break

    if lg in CALENDAR_YEAR_LEAGUES and (h_split["all"]["gp"] >= 29 or a_split["all"]["gp"] >= 29):
        return None, trap_note, []

    efl_midweek_block = lg in EFL_NO_SHORT_FAV and (
        (h_rest_days is not None and h_rest_days <= 4)
        or (a_rest_days is not None and a_rest_days <= 4)
    )
    if efl_midweek_block:
        return None, trap_note, []

    candidates: list[dict[str, Any]] = []
    blocked_candidates: list[dict[str, Any]] = []

    def _record_shadow(
        market: str,
        side: str,
        cond: str,
        line: float,
        label: str,
        odds: float,
        eff_p: float,
        ev_pct: float,
        codes: list[str],
    ) -> None:
        if ev_pct < 4.0 or not (1.55 <= odds <= 2.75) or not codes:
            return
        uniq = list(dict.fromkeys(codes))
        blocked_candidates.append(
            {
                "market": market,
                "side": side,
                "cond": cond,
                "line": line,
                "label": label,
                "odds": round(odds, 2),
                "eff_p": round(eff_p, 4),
                "ev_pct": round(ev_pct, 1),
                "gate_codes": uniq,
                "blocker_type": "sole_blocker" if len(uniq) == 1 else "co_blocker",
            }
        )

    # A. 主客和 HAD（主區：1.78–2.25｜封殺低水高抽水陷阱，通過兩階段後驗 EV 驗證）
    for side, prob, team_zh, team_split, venue_key, fat in [
        ("H", pred.prob_home_win, m["home_ch"], h_split, "home", h_fatigue),
        ("A", pred.prob_away_win, m["away_ch"], a_split, "away", a_fatigue),
    ]:
        o = had_combs.get(side)
        if not o or (lg in EFL_LOWER_TIERS and side == "A"):
            continue
        ev_pct = (prob * o - 1.0) * 100.0
        if ev_pct < 4.0:
            continue
        post = evaluate_posterior_market_edge(
            m=m,
            market="HAD",
            side=side,
            cond="0.0",
            line=0.0,
            odds=float(o),
            win_share_model=float(prob),
            push_weight=0.0,
            global_mkt=global_mkt,
            state=state,
        )
        v_stat = team_split[venue_key]
        codes: list[str] = []
        if o < MAIN_ODDS_MIN_HAD or o > MAIN_ODDS_MAX_HAD or (lg in EFL_NO_SHORT_FAV and o < 1.80):
            codes.append("ODDS_OUT_OF_RANGE")
        min_had_p = 0.53 if side == "A" else 0.50
        if prob < min_had_p or ev_pct < 5.5 or post["post_ev_pct"] < 0.3:
            codes.append("PROB_BELOW_FLOOR")
        if ev_pct > max_ev:
            codes.append("EV_CAP_EXCEEDED")
        if post["steam_against"]:
            codes.append("LINE_DRIFT_AGAINST")
        if (v_stat["gp"] >= 5 and v_stat["ga_avg"] >= 1.60) or (team_split["l5_gp"] >= 4 and team_split["l5_ga_avg"] >= 1.80):
            codes.append("LEAKY_DEFENSE_GA")
        min_l4_wins = 2 if side == "A" else 1
        if team_split["l5_gp"] >= 4 and team_split["l4_wins"] < min_l4_wins:
            codes.append("LOW_L4_WINS")
        if fat:
            codes.append("FATIGUE_CONTINENTAL")

        lbl = f"{team_zh}{'主勝' if side == 'H' else '客勝'}"
        if codes:
            _record_shadow("HAD", side, "0.0", 0.0, lbl, o, prob, ev_pct, codes)
            continue

        res_tag = "｜全球尖端盤共振" if post["steam_confirmed"] else ""
        candidates.append(
            {
                "market": "HAD",
                "side": side,
                "cond": "0.0",
                "line": 0.0,
                "label": lbl,
                "odds": round(o, 2),
                "eff_p": round(prob, 4),
                "ev_pct": round(ev_pct, 1),
                "post_p": post["win_share_post"],
                "post_ev_pct": post["post_ev_pct"],
                "hkjc_vig_pct": post["hkjc_vig_pct"],
                "steam_confirmed": post["steam_confirmed"],
                "hkjc_lag_edge_pct": post["hkjc_lag_edge_pct"],
                "score": post["post_ev_pct"] * 1.4 + ev_pct * 0.6 + post["win_share_post"] * 18.0 + (2.0 if post["steam_confirmed"] else 0.0),
                "backed_side": side,
                "rationale": f"模型勝率 {prob*100:.0f}%（後驗EV {post['post_ev_pct']:+.1f}%{res_tag}），今季{'主場' if side=='H' else '作客'}場均失 {v_stat['ga_avg']:.2f} 球（近4輪{team_split['l4_wins']}勝）",
            }
        )

    # B. 讓球 HDC（主區：1.78–2.25 低抽水優先池｜解鎖 0.0/-0.25/-0.5 亞洲盤並審計受讓／深盤閘口）
    for ln in pools.get("HDC") or []:
        cond = ln.get("cond") or ""
        lv = parse_hkjc_line(cond)
        if lv is None:
            continue
        row = pred.ah_home_fair_table.get(f"{lv:+g}")
        if not row:
            continue
        p_push_val = float(row.get("p_push", max(0.0, 1.0 - (row["p_win"] + row["p_half_win"] + row["p_half_loss"] + row["p_loss"]))))
        push_w = float(row.get("push_weight", p_push_val + 0.5 * (row["p_half_win"] + row["p_half_loss"])))
        for side, team_zh, p_win, team_split, venue_key, fat in [
            ("H", m["home_ch"], pred.prob_home_win, h_split, "home", h_fatigue),
            ("A", m["away_ch"], pred.prob_away_win, a_split, "away", a_fatigue),
        ]:
            o = (ln.get("combs") or {}).get(side)
            if not o or (lg in EFL_LOWER_TIERS and side == "A"):
                continue
            own_line = lv if side == "H" else -lv
            if side == "H":
                ev_pct = (row["p_win"] * (o - 1) + row["p_half_win"] * (o - 1) * 0.5 - row["p_half_loss"] * 0.5 - row["p_loss"]) * 100.0
                ep = row["effective_home_prob"]
                win_share = float(row.get("ex_push_home_prob", (row["p_win"] + 0.5 * row["p_half_win"]) / max(1e-9, 1.0 - push_w)))
            else:
                ev_pct = (row["p_loss"] * (o - 1) + row["p_half_loss"] * (o - 1) * 0.5 - row["p_half_win"] * 0.5 - row["p_win"]) * 100.0
                ep = row["effective_away_prob"]
                win_share = float(row.get("ex_push_away_prob", (row["p_loss"] + 0.5 * row["p_half_loss"]) / max(1e-9, 1.0 - push_w)))
            if ev_pct < 4.0:
                continue

            post = evaluate_posterior_market_edge(
                m=m,
                market="HDC",
                side=side,
                cond=cond,
                line=float(lv),
                odds=float(o),
                win_share_model=win_share,
                push_weight=push_w,
                global_mkt=global_mkt,
                state=state,
            )
            v_stat = team_split[venue_key]
            codes = []
            if own_line > 0.0:
                codes.append("BAN_UNDERDOG_HDC")
            if side == "A" and own_line <= -1.25:
                codes.append("BAN_AWAY_DEEP_HDC")
            if o < MAIN_ODDS_MIN_HAD or o > MAIN_ODDS_MAX_HAD or (lg in EFL_NO_SHORT_FAV and o < 1.80):
                codes.append("ODDS_OUT_OF_RANGE")
            # v5.0：改以賠率掛鈎之去走水條件贏面（win_share）＋後驗 EV 驗證，僅對 <= -0.75 深讓球要求 1X2 直贏門檻
            min_ws = 0.56 if side == "A" else 0.53
            min_pw_deep = 0.53 if side == "A" else 0.50
            if win_share < min_ws or (own_line <= -0.75 and p_win < min_pw_deep) or ev_pct < 5.0 or post["post_ev_pct"] < 0.3:
                codes.append("PROB_BELOW_FLOOR")
            if ev_pct > max_ev:
                codes.append("EV_CAP_EXCEEDED")
            if post["steam_against"]:
                codes.append("LINE_DRIFT_AGAINST")
            if (v_stat["gp"] >= 5 and v_stat["ga_avg"] >= 1.60) or (team_split["l5_gp"] >= 4 and team_split["l5_ga_avg"] >= 1.80):
                codes.append("LEAKY_DEFENSE_GA")
            min_l4_wins = 2 if (side == "A" and own_line <= 0.0) else 1
            if team_split["l5_gp"] >= 4 and team_split["l4_wins"] < min_l4_wins:
                codes.append("LOW_L4_WINS")
            if fat:
                codes.append("FATIGUE_CONTINENTAL")

            lbl = f"{team_zh} 讓球 ({own_line:+g})"
            if codes:
                _record_shadow("HDC", side, cond, lv, lbl, o, ep, ev_pct, codes)
                continue

            res_tag = "｜全球尖端盤共振" if post["steam_confirmed"] else ""
            candidates.append(
                {
                    "market": "HDC",
                    "side": side,
                    "cond": cond,
                    "line": lv,
                    "label": lbl,
                    "odds": round(o, 2),
                    "eff_p": round(ep, 4),
                    "win_share": round(win_share, 4),
                    "push_weight": round(push_w, 4),
                    "ev_pct": round(ev_pct, 1),
                    "post_p": post["win_share_post"],
                    "post_ev_pct": post["post_ev_pct"],
                    "hkjc_vig_pct": post["hkjc_vig_pct"],
                    "steam_confirmed": post["steam_confirmed"],
                    "hkjc_lag_edge_pct": post["hkjc_lag_edge_pct"],
                    # 低抽水亞洲讓球優先加分（~6.8% vs 主客和 ~11.8%）
                    "score": post["post_ev_pct"] * 1.4 + ev_pct * 0.6 + post["win_share_post"] * 19.0 + 2.5 + (2.0 if post["steam_confirmed"] else 0.0),
                    "backed_side": side,
                    "rationale": f"決勝負贏面 {win_share*100:.0f}%（後驗EV {post['post_ev_pct']:+.1f}%{res_tag}），今季{'主場' if side=='H' else '作客'}場均失 {v_stat['ga_avg']:.2f} 球（低抽水亞洲盤）",
                }
            )

    # C. 入球大細 HIL（主區 1.78–2.25｜大波嚴格執行雙向開放節奏＋上限 3.0 球＋零快車短休；細波嚴守防線與後驗優勢）
    for ln in pools.get("HIL") or []:
        cond = ln.get("cond") or ""
        lv = parse_hkjc_line(cond)
        if lv is None:
            continue
        row = pred.ou_fair_table.get(f"{lv:g}")
        if not row:
            continue
        p_push_ou = float(row.get("p_push", max(0.0, 1.0 - (row["p_over"] + row["p_half_over"] + row["p_half_under"] + row["p_under"]))))
        push_w = float(row.get("push_weight", p_push_ou + 0.5 * (row["p_half_over"] + row["p_half_under"])))
        for sc, sn in [("H", "Over"), ("L", "Under")]:
            o = (ln.get("combs") or {}).get(sc)
            if not o:
                continue
            if sc == "H":
                ev_pct = (row["p_over"] * (o - 1) + row["p_half_over"] * (o - 1) * 0.5 - row["p_half_under"] * 0.5 - row["p_under"]) * 100.0
                ep = row["effective_over_prob"]
                win_share = float(row.get("ex_push_over_prob", (row["p_over"] + 0.5 * row["p_half_over"]) / max(1e-9, 1.0 - push_w)))
            else:
                ev_pct = (row["p_under"] * (o - 1) + row["p_half_under"] * (o - 1) * 0.5 - row["p_half_over"] * 0.5 - row["p_over"]) * 100.0
                ep = row["effective_under_prob"]
                win_share = float(row.get("ex_push_under_prob", (row["p_under"] + 0.5 * row["p_half_under"]) / max(1e-9, 1.0 - push_w)))
            if ev_pct < 4.0:
                continue

            post = evaluate_posterior_market_edge(
                m=m,
                market="HIL",
                side=sn,
                cond=cond,
                line=float(lv),
                odds=float(o),
                win_share_model=win_share,
                push_weight=push_w,
                global_mkt=global_mkt,
                state=state,
            )
            codes = []
            if o < MAIN_ODDS_MIN_HIL or o > MAIN_ODDS_MAX_HIL:
                codes.append("ODDS_OUT_OF_RANGE")
            if ev_pct > max_ev:
                codes.append("EV_CAP_EXCEEDED")
            if post["steam_against"]:
                codes.append("LINE_DRIFT_AGAINST")

            if sn == "Under":
                if win_share < 0.54 or ev_pct < 5.5 or post["post_ev_pct"] < 0.3:
                    codes.append("PROB_BELOW_FLOOR")
                # P2 新規 UNDER_LINE_FLOOR：2.5 球或更低細波若組合預期入球 > 2.40，除非雙方均屬 L5 <= 2.0 低節奏否則攔截
                both_low_tempo = (
                    h_split["l5_gp"] >= 4
                    and a_split["l5_gp"] >= 4
                    and h_split["l5_tot_avg"] <= 2.05
                    and a_split["l5_tot_avg"] <= 2.05
                )
                if lv <= 2.5 and float(pred.expected_total_goals) > 2.40 and not both_low_tempo:
                    codes.append("UNDER_LINE_FLOOR")
                if (
                    (h_split["l5_gp"] >= 4 and (h_split["l5_tot_avg"] > lv + 0.75 or h_split["l5_ga_avg"] >= 2.20))
                    or (a_split["l5_gp"] >= 4 and (a_split["l5_tot_avg"] > lv + 0.75 or a_split["l5_ga_avg"] >= 2.20))
                    or (h_split["home"]["gp"] >= 5 and h_split["home"]["blowout_gf3"] >= 2 and lv <= 2.75)
                    or (a_split["away"]["gp"] >= 5 and a_split["away"]["blowout_gf3"] >= 2 and lv <= 2.75)
                ):
                    codes.append("HIL_L5_TEMPO_MISMATCH")
            else:
                # v5.0 大波嚴格雙向節奏與非快車閘口（實證：單邊泊大巴即拖慢全場；3.25/3.5+ 深大盤 0勝8負；<=3日短休 0/8 過3球）：
                if lv > 3.0 and "ODDS_OUT_OF_RANGE" not in codes:
                    codes.append("ODDS_OUT_OF_RANGE")
                if win_share < 0.56 or ev_pct < 7.5 or post["post_ev_pct"] < 0.8:
                    codes.append("PROB_BELOW_FLOOR")
                one_bus_parker = (
                    (h_split["l5_gp"] >= 4 and h_split["l5_u25_cnt"] >= 3 and h_split["l5_tot_avg"] <= 2.45)
                    or (a_split["l5_gp"] >= 4 and a_split["l5_u25_cnt"] >= 3 and a_split["l5_tot_avg"] <= 2.45)
                )
                weak_tempo_or_xg = (
                    (h_split["l5_gp"] >= 4 and a_split["l5_gp"] >= 4 and (h_split["l5_tot_avg"] + a_split["l5_tot_avg"]) / 2.0 < lv - 0.35)
                    or float(pred.expected_total_goals) < lv + 0.45
                )
                if one_bus_parker or weak_tempo_or_xg:
                    codes.append("HIL_L5_TEMPO_MISMATCH")
                short_rest_congestion = (
                    (h_rest_days is not None and h_rest_days <= 3)
                    or (a_rest_days is not None and a_rest_days <= 3)
                    or bool(h_fatigue and a_fatigue)
                )
                if short_rest_congestion:
                    codes.append("FATIGUE_CONTINENTAL")

            lbl = f"入球{'大' if sn == 'Over' else '細'} {cond} 球"
            if codes:
                _record_shadow("HIL", sn, cond, lv, lbl, o, ep, ev_pct, codes)
                continue

            res_tag = "｜全球尖端盤共振" if post["steam_confirmed"] else ""
            rat_txt = (
                f"模型總xG {pred.expected_total_goals:.2f}（後驗EV {post['post_ev_pct']:+.1f}%{res_tag}）｜"
                f"主近5場均{h_split['l5_tot_avg']:.1f}球、客近5場均{a_split['l5_tot_avg']:.1f}球"
            )
            if h_fatigue or a_fatigue:
                fat_tags = [x for x in [f"主({h_fatigue})" if h_fatigue else "", f"客({a_fatigue})" if a_fatigue else ""] if x]
                rat_txt += f"｜歐戰疲勞:{'/'.join(fat_tags)}"

            quarter_bonus = 1.5 if "/" in cond else 0.0
            candidates.append(
                {
                    "market": "HIL",
                    "side": sn,
                    "cond": cond,
                    "line": lv,
                    "label": lbl,
                    "odds": round(o, 2),
                    "eff_p": round(ep, 4),
                    "win_share": round(win_share, 4),
                    "push_weight": round(push_w, 4),
                    "ev_pct": round(ev_pct, 1),
                    "post_p": post["win_share_post"],
                    "post_ev_pct": post["post_ev_pct"],
                    "hkjc_vig_pct": post["hkjc_vig_pct"],
                    "steam_confirmed": post["steam_confirmed"],
                    "hkjc_lag_edge_pct": post["hkjc_lag_edge_pct"],
                    "score": post["post_ev_pct"] * 1.4 + ev_pct * 0.6 + post["win_share_post"] * 19.0 + quarter_bonus + (2.0 if post["steam_confirmed"] else 0.0),
                    "backed_side": "BOTH",
                    "rationale": rat_txt,
                }
            )

    best_opt = None
    if candidates:
        candidates.sort(key=lambda x: x["score"], reverse=True)
        best_opt = candidates[0]
    blocked_candidates.sort(key=lambda x: (x["blocker_type"] == "sole_blocker", x["ev_pct"]), reverse=True)
    return best_opt, trap_note, blocked_candidates[:8]


def _evaluate_pick_options(
    m: dict[str, Any],
    pred: Any,
    h_split: dict[str, Any],
    a_split: dict[str, Any],
    h_fatigue: str | None,
    a_fatigue: str | None,
    h_rest_days: int | None = None,
    a_rest_days: int | None = None,
    global_mkt: dict[str, Any] | None = None,
    state: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """向後兼容包裝器，回傳 (最佳主區候選或None, 排雷警示或None)。"""
    best_opt, trap_note, _ = evaluate_candidates_with_gate_audit(
        m,
        pred,
        h_split,
        a_split,
        h_fatigue,
        a_fatigue,
        h_rest_days=h_rest_days,
        a_rest_days=a_rest_days,
        global_mkt=global_mkt,
        state=state,
    )
    return best_opt, trap_note


def evaluate_xg_divergence_radar(
    m: dict[str, Any],
    h_wp: dict[str, Any],
    a_wp: dict[str, Any],
    h_split: dict[str, Any] | None = None,
    a_split: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """獨立副區：掃描 8 大聯賽近 6 場真實 HxG 運氣背離（欠運反彈 1.85–3.20 ＋ 假熱門 1.35–2.10｜嚴守防線漏水優先紅線）。"""
    pools = m.get("pools") or {}
    had_combs = (pools.get("HAD") or [{}])[0].get("combs") or {}
    alerts: list[dict[str, Any]] = []

    for side, team_ch, wp, sp, vkey in [
        ("H", m["home_ch"], h_wp, h_split, "home"),
        ("A", m["away_ch"], a_wp, a_split, "away"),
    ]:
        o = had_combs.get(side)
        if not o or wp.get("l6_xg_n", 0) < 4:
            continue
        luck = wp.get("l6_luck_delta")
        xgd = wp.get("l6_xgd")
        gd = wp.get("l6_gd")
        if luck is None or xgd is None or gd is None:
            continue

        # 硬優先原則（P2）：xG 運氣背離絕不覆蓋防線漏水（LEAKY_DEFENSE_GA）！
        is_leaky = False
        if sp:
            v_st = sp.get(vkey) or {}
            if (v_st.get("gp", 0) >= 5 and v_st.get("ga_avg", 0.0) >= 1.60) or (
                sp.get("l5_gp", 0) >= 4 and sp.get("l5_ga_avg", 0.0) >= 1.80
            ):
                is_leaky = True

        # 1) 狂攻但欠運反彈觀察（擴闊至 1.85–3.20，涵蓋西布朗 1.92 類嚴重欠運隊，但防線漏水一律屏蔽）
        if (not is_leaky) and 1.85 <= float(o) <= 3.20 and float(xgd) >= 1.5 and float(luck) <= -2.2:
            alerts.append(
                {
                    "kind": "REBOUND",
                    "fid": m["fid"],
                    "kickOffTime": m["kickOffTime"],
                    "ko_hkt": _fmt_hkt(m["kickOffTime"]),
                    "league_zh": m["league_zh"],
                    "match_zh": f"{m['home_ch']} v {m['away_ch']}",
                    "team_zh": team_ch,
                    "odds": round(float(o), 2),
                    "luck_delta": round(float(luck), 2),
                    "xgd": round(float(xgd), 2),
                    "gd": int(gd),
                    "summary": f"{team_ch} @ {float(o):.2f}（近{wp['l6_xg_n']}場真實HxG淨勝 {xgd:+.2f} 但實際僅 {gd:+d} 球｜運氣背離 {luck:+.2f}）",
                }
            )
        # 2) 靠運氣偷雞過熱假熱門警示（鎖定實戰可買區間 1.35–2.10，踢走無人買嘅 1.06 噪音並涵蓋拉素 1.91 類假熱門）
        elif 1.35 <= float(o) <= 2.10 and float(luck) >= 2.8:
            alerts.append(
                {
                    "kind": "OVERPERFORM_FAV",
                    "fid": m["fid"],
                    "kickOffTime": m["kickOffTime"],
                    "ko_hkt": _fmt_hkt(m["kickOffTime"]),
                    "league_zh": m["league_zh"],
                    "match_zh": f"{m['home_ch']} v {m['away_ch']}",
                    "team_zh": team_ch,
                    "odds": round(float(o), 2),
                    "luck_delta": round(float(luck), 2),
                    "xgd": round(float(xgd), 2),
                    "gd": int(gd),
                    "summary": f"勿盲追 {team_ch} @ {float(o):.2f}（近{wp['l6_xg_n']}場實際 {gd:+d} 球遠超真實HxG {xgd:+.2f}｜運氣超額 {luck:+.2f}）",
                }
            )
    return alerts


def _fit_needed_leagues(
    leagues: list[str],
    as_of_str: str,
    params: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, list[MatchRecord]]]:
    def _fit_one(lg: str) -> tuple[str, Any, list[MatchRecord]]:
        try:
            hist = load_merged_league_history(lg, include_espn_recent=True, force_refresh=False)
            clean = _dedup_matches(hist)
            lg_params = get_effective_league_params(lg, params)
            rm = fit_league_ratings(
                clean,
                league=lg,
                as_of_date=as_of_str,
                ratings_cfg=lg_params["ratings"],
                current_season="2627",
            )
            return lg, rm, clean
        except Exception:
            return lg, None, []

    models: dict[str, Any] = {}
    histories: dict[str, list[MatchRecord]] = {}
    if not leagues:
        return models, histories
    with ThreadPoolExecutor(max_workers=6) as ex:
        for lg, rm, clean in ex.map(_fit_one, leagues):
            if rm is not None:
                models[lg] = rm
                histories[lg] = clean
    return models, histories


def compute_stake_tier(
    pk: dict[str, Any],
    league: str,
    drift: float = 0.0,
    t45_yellow_flag: bool = False,
    xg_resonance: bool = False,
) -> dict[str, Any]:
    """Argon v5.0 分級注碼與分批入市建議（0.5u / 1.0u / 1.5u｜融合全球尖端盤後驗共振）。"""
    ev = float(pk.get("ev_pct") or 0.0)
    ep = float(pk.get("eff_p") or 0.0)
    post_ev = float(pk.get("post_ev_pct") or 0.0)
    steam_ok = bool(pk.get("steam_confirmed"))
    if t45_yellow_flag or league == "ALEAGUE":
        reason = "T-45m 輪換黃旗（盤口企穩／順勢）" if t45_yellow_flag else "澳職高方差／樣本累積期"
        return {
            "stake_u": 0.5,
            "tier": "C",
            "badge": "🟡 C級輕注 0.5u",
            "split_hint": f"{reason}，嚴控 0.5u 輕注",
        }
    if (xg_resonance or (ev >= 12.0 and ep >= 0.62) or (steam_ok and post_ev >= 2.5 and ev >= 8.0)) and drift <= 0.0:
        return {
            "stake_u": 1.5,
            "tier": "A",
            "badge": "⭐⭐ A級共振 1.5u",
            "split_hint": "建議分批：T-6h 先鎖 0.75u 底倉 → T-45m 綠燈補 0.75u",
        }
    return {
        "stake_u": 1.0,
        "tier": "B",
        "badge": "⭐ B級標準 1.0u",
        "split_hint": "建議分批：T-6h 先鎖 0.5u 底倉 → T-45m 綠燈補 0.5u",
    }


def _lookup_open_odds(state: dict[str, Any], fid: str, pk: dict[str, Any]) -> float | None:
    """從 state['raw_odds_open'] 讀取該場該盤口嘅初盤水位，供 T-2h 接飛刀檢測。"""
    ro = (state.get("raw_odds_open") or {}).get(str(fid))
    if not isinstance(ro, dict):
        return None
    mkt = pk.get("market")
    side = pk.get("side")
    cond = str(pk.get("cond") or "")
    val = None
    if mkt == "HAD":
        val = (ro.get("had") or {}).get(side)
    elif mkt == "HIL":
        val = (ro.get("hil_u") or {}).get(cond) if side == "Under" else (ro.get("hil_o") or {}).get(cond)
    elif mkt == "HDC":
        val = (ro.get("hdc") or {}).get(f"{cond}:{side}")
    try:
        return float(val) if val is not None else None
    except (TypeError, ValueError):
        return None


def evaluate_t2h_late_discovery_guard(
    state: dict[str, Any],
    fid: str,
    pk: dict[str, Any],
) -> tuple[bool, str, float | None]:
    """方向 A2：攔截 T-2h 先突然浮現嘅「接飛刀」盤口（初盤逆向走水 >= +0.03 或 EV < +9.0%）。"""
    live_odds = float(pk.get("odds") or 0.0)
    ev_pct = float(pk.get("ev_pct") or 0.0)
    open_odds = _lookup_open_odds(state, fid, pk)
    open_drift = round(live_odds - open_odds, 2) if (open_odds is not None and live_odds > 0) else None
    if open_drift is not None and open_drift >= 0.03:
        return (
            True,
            f"T-2h 接飛刀攔截：初盤→T-2h 逆向走水 {open_odds:.2f}→{live_odds:.2f} ({open_drift:+.2f})",
            open_drift,
        )
    if ev_pct < 9.0:
        return (
            True,
            f"T-2h 遲到新浮現未達安全邊際（EV {ev_pct:+.1f}% < +9.0%，防邊緣反彈走水盤）",
            open_drift,
        )
    return False, "", open_drift


def _build_item_record(
    m: dict[str, Any],
    hid: str,
    aid: str,
    pred: Any,
    best_opt: dict[str, Any],
    h_fat: str | None,
    a_fat: str | None,
    stage_label: str,
    now_utc: datetime,
    xg_resonance: bool = False,
) -> dict[str, Any]:
    stake_info = compute_stake_tier(best_opt, m["league"], drift=0.0, t45_yellow_flag=False, xg_resonance=xg_resonance)
    return {
        "fid": m["fid"],
        "kickOffTime": m["kickOffTime"],
        "ko_hkt": _fmt_hkt(m["kickOffTime"]),
        "league": m["league"],
        "league_zh": m["league_zh"],
        "espn_slug": m["espn_slug"],
        "home_en": m["home_en"],
        "away_en": m["away_en"],
        "home_ch": m["home_ch"],
        "away_ch": m["away_ch"],
        "hid": hid,
        "aid": aid,
        "xg_h": round(pred.lambda_home, 2),
        "xg_a": round(pred.lambda_away, 2),
        "xg_tot": round(pred.expected_total_goals, 2),
        "p_h": round(pred.prob_home_win, 4),
        "p_d": round(pred.prob_draw, 4),
        "p_a": round(pred.prob_away_win, 4),
        "pick": best_opt,
        "stake_u": stake_info["stake_u"],
        "stake_tier": stake_info["tier"],
        "stake_badge": stake_info["badge"],
        "split_hint": stake_info["split_hint"],
        "xg_resonance": bool(xg_resonance),
        "initial_odds": best_opt["odds"],
        "odds_history": [{"stage": stage_label, "odds": best_opt["odds"], "ev": best_opt["ev_pct"], "hkt": now_utc.astimezone(HKT).strftime("%H:%M")}],
        "h_fatigue": h_fat,
        "a_fatigue": a_fat,
        "sim_summary": dict(getattr(pred, "minute_sim_summary", None) or {}),
        "status": "PENDING",
        "t6h_done": stage_label == "T-6h",
        "t2h_done": stage_label == "T-2h",
        "created_utc": now_utc.isoformat(),
    }


def _find_live_odds_for_pick(hkjc_by_fid: dict[str, dict[str, Any]], item: dict[str, Any]) -> float | None:
    m = hkjc_by_fid.get(item["fid"])
    if not m:
        return None
    pk = item["pick"]
    pools = m.get("pools") or {}
    if pk["market"] == "HAD":
        return ((pools.get("HAD") or [{}])[0].get("combs") or {}).get(pk["side"])
    if pk["market"] == "HDC":
        for ln in pools.get("HDC") or []:
            if ln.get("cond") == pk["cond"]:
                return (ln.get("combs") or {}).get(pk["side"])
    if pk["market"] == "HIL":
        sc = "H" if pk["side"] == "Over" else "L"
        for ln in pools.get("HIL") or []:
            if ln.get("cond") == pk["cond"]:
                return (ln.get("combs") or {}).get(sc)
    return None


def _append_odds_point(item: dict[str, Any], stage_label: str, odds: float, ev: float, now_hkt: datetime) -> None:
    hist = item.setdefault("odds_history", [])
    if hist and hist[-1].get("stage") == stage_label:
        hist[-1]["odds"] = round(odds, 2)
        hist[-1]["ev"] = round(ev, 1)
    else:
        hist.append({"stage": stage_label, "odds": round(odds, 2), "ev": round(ev, 1), "hkt": now_hkt.strftime("%H:%M")})


def _run_t45m_guard_for_item(
    item: dict[str, Any],
    hkjc_by_fid: dict[str, dict[str, Any]],
    mins: float,
    now_utc: datetime,
    dry_run: bool,
    late_discovery: bool = False,
    state: dict[str, Any] | None = None,
    learning_by_fid: dict[str, dict[str, Any]] | None = None,
    recalc_xi_fn: Any = None,
) -> dict[str, Any] | None:
    """執行開波前 T-45m 最終安檢（22 人官方正選動態重算＋核心火力＋Top2後衛硬紅線＋水位走勢；CANCEL 嚴守 0 注空倉不反手）。"""
    pk = item["pick"]
    live_odds = _find_live_odds_for_pick(hkjc_by_fid, item)
    init_odds = float(item.get("initial_odds") or pk["odds"])
    drift = round((live_odds - init_odds), 2) if live_odds else 0.0
    live_ev = round(pk["ev_pct"] + drift * pk["eff_p"] * 100.0, 1) if live_odds else pk["ev_pct"]

    guard = inspect_prematch_lineups(
        item.get("espn_slug") or "",
        item["home_en"],
        item["away_en"],
        item["kickOffTime"],
    )

    # 未出官方 11 人正選且尚餘 > 25 分鐘 -> 等下一次 15 分鐘巡邏！
    if not guard.get("lineups_ready") and mins > 25.0:
        if drift < 0.10 or late_discovery:
            return None

    cancel_reasons: list[str] = []
    runtime_gate_codes: list[str] = []
    notes: list[str] = []
    t45_yellow_flag = False
    adverse_drift = bool(live_odds is not None and drift >= 0.03)

    if live_odds is None:
        cancel_reasons.append("馬會已封盤／取消該盤口")
        runtime_gate_codes.append("LINE_DRIFT_AGAINST")
    else:
        _append_odds_point(item, "T-45m", live_odds, live_ev, now_utc.astimezone(HKT))
        if drift >= 0.08 or (init_odds > 1.05 and drift / (init_odds - 1.0) >= 0.11):
            cancel_reasons.append(f"臨場異常逆向走水（{init_odds:.2f} → {live_odds:.2f}）")
            runtime_gate_codes.append("LINE_DRIFT_AGAINST")
        if live_ev < -1.0:
            cancel_reasons.append(f"最新賠率已轉負 EV（{live_ev:+.1f}%）")
            runtime_gate_codes.append("LINE_DRIFT_AGAINST")

    if guard.get("lineups_ready"):
        h_rep = guard["home"]
        a_rep = guard["away"]
        backed = pk.get("backed_side", "BOTH")
        mkt = pk.get("market", "")
        side_pk = pk.get("side", "")
        lineup_fail_before = len(cancel_reasons)

        def _fmt_side_ok(prefix: str, rep: dict[str, Any]) -> str:
            fp = float(rep.get("missing_firepower_pct") or 0.0)
            t2d = rep.get("missing_top2_defenders") or []
            def_s = f"缺Top2後衛({','.join(t2d)})" if t2d else "Top2後衛齊整"
            return f"{prefix}正選核實（缺火力 {fp:.0f}%｜{def_s}｜龍門 {rep['today_gk']}）"

        if mkt == "HIL" and side_pk == "Under":
            # 入球細（v5.0 修復維拉 2-5 利物浦漏洞）：
            # 換後備龍門、單隊雙中堅齊缺、或雙方防線合共缺 >= 2 名 Top2 主力後衛，一律無條件硬斬 [CANCEL]！
            h_def_miss = h_rep.get("missing_top2_defenders") or []
            a_def_miss = a_rep.get("missing_top2_defenders") or []
            for pfx, rep, d_miss in [("主隊", h_rep, h_def_miss), ("客隊", a_rep, a_def_miss)]:
                if rep["regular_gk_missing"]:
                    cancel_reasons.append(f"{pfx}換後備龍門（正選 {rep['regular_gk']} 缺陣）")
                if len(d_miss) >= 2:
                    cancel_reasons.append(f"{pfx}頭2名主力後衛齊缺（{', '.join(d_miss)}）")
                elif rep["missing_count"] >= (2 if late_discovery else 4):
                    if late_discovery or adverse_drift:
                        cancel_reasons.append(f"{pfx}大輪換缺 {rep['missing_count']} 常規主力（{', '.join(rep['missing_regulars'][:4])}）")
                    else:
                        t45_yellow_flag = True
                        notes.append(f"🟡 {pfx}輪換缺 {rep['missing_count']} 人，但盤口企穩／順勢（{init_odds:.2f}→{live_odds:.2f}），降 0.5u 輕注")
            if len(h_def_miss) >= 1 and len(a_def_miss) >= 1:
                cancel_reasons.append(
                    f"雙方防線合共缺 {len(h_def_miss) + len(a_def_miss)} 名Top2主力後衛（主:{','.join(h_def_miss)}／客:{','.join(a_def_miss)}）"
                )
            if len(cancel_reasons) > lineup_fail_before:
                runtime_gate_codes.append("T45M_LINEUP_CANCEL")
            if not cancel_reasons:
                notes.append(_fmt_side_ok("主", h_rep))
                notes.append(_fmt_side_ok("客", a_rep))
        elif mkt == "HIL" and side_pk == "Over":
            # 入球大：
            # - 單邊缺陣火力 >= 55%：無條件硬斬
            # - 35%–54% 或輪換 >= 4 人：若逆向升水（drift >= +0.03）或臨場突發才硬斬；若盤口企穩／順勢跌水，保留 GO 並降 0.5u 輕注！
            for pfx, rep in [("主隊", h_rep), ("客隊", a_rep)]:
                fp = float(rep.get("missing_firepower_pct") or 0.0)
                t3m = ", ".join(rep.get("missing_top3_attackers") or rep["missing_regulars"][:3])
                if fp >= (30.0 if late_discovery else 55.0):
                    cancel_reasons.append(f"{pfx}缺陣進攻火力達 {fp:.0f}%（{t3m}）")
                elif fp >= 35.0:
                    if adverse_drift:
                        cancel_reasons.append(f"{pfx}缺陣進攻火力達 {fp:.0f}% 且逆向走水（{t3m}）")
                    else:
                        t45_yellow_flag = True
                        notes.append(f"🟡 {pfx}輪換缺火力 {fp:.0f}%（{t3m}），但盤口企穩／順勢（{init_odds:.2f}→{live_odds:.2f}），降 0.5u 輕注")
                elif rep["missing_count"] >= (2 if late_discovery else 4):
                    if late_discovery or adverse_drift:
                        cancel_reasons.append(f"{pfx}大輪換缺 {rep['missing_count']} 常規主力")
                    else:
                        t45_yellow_flag = True
                        notes.append(f"🟡 {pfx}輪換缺 {rep['missing_count']} 人，但盤口企穩／順勢，降 0.5u 輕注")
            if len(cancel_reasons) > lineup_fail_before:
                runtime_gate_codes.append("T45M_LINEUP_CANCEL")
            if not cancel_reasons:
                notes.append(_fmt_side_ok("主", h_rep))
                notes.append(_fmt_side_ok("客", a_rep))
        else:
            # 主客和／讓球：
            # - 換後備龍門、頭2名後衛齊缺、或火力缺 >= 50%：無條件硬取消
            # - 30%–49% 或輪換 >= 4 人：若逆向升水（>= +0.03）、同缺 Top2 後衛（>=35%）或臨場突發才取消；若盤口企穩／順勢跌水，降 0.5u 輕注！
            for side_code, pfx, rep in [("H", "主隊", h_rep), ("A", "客隊", a_rep)]:
                if backed not in (side_code, "BOTH"):
                    continue
                fp = float(rep.get("missing_firepower_pct") or 0.0)
                d_miss = rep.get("missing_top2_defenders") or []
                t3m = ", ".join(rep.get("missing_top3_attackers") or rep["missing_regulars"][:3])
                if rep["regular_gk_missing"]:
                    cancel_reasons.append(f"{pfx}換後備龍門（正選 {rep['regular_gk']} 缺陣）")
                if fp >= (25.0 if late_discovery else 50.0):
                    cancel_reasons.append(f"{pfx}缺陣進攻火力達 {fp:.0f}%（{t3m}）")
                elif fp >= 30.0:
                    second_risk = adverse_drift or (fp >= 35.0 and len(d_miss) >= 1)
                    if second_risk:
                        cancel_reasons.append(f"{pfx}缺陣進攻火力達 {fp:.0f}% 且伴隨額外風險（{t3m}）")
                    else:
                        t45_yellow_flag = True
                        notes.append(f"🟡 {pfx}留意缺火力 {fp:.0f}%（{t3m}），但龍門／防線與盤口均企穩（{init_odds:.2f}→{live_odds:.2f}），降 0.5u 輕注")
                if len(d_miss) >= 2:
                    cancel_reasons.append(f"{pfx}頭2名主力後衛齊缺（{', '.join(d_miss)}）")
                if rep["missing_count"] >= (2 if late_discovery else 4):
                    if late_discovery or adverse_drift:
                        cancel_reasons.append(f"{pfx}大輪換缺 {rep['missing_count']} 常規主力（{', '.join(rep['missing_regulars'][:4])}）")
                    else:
                        t45_yellow_flag = True
                        notes.append(f"🟡 {pfx}輪換缺 {rep['missing_count']} 人，但盤口企穩／順勢，降 0.5u 輕注")
                if len(cancel_reasons) > lineup_fail_before:
                    runtime_gate_codes.append("T45M_LINEUP_CANCEL")
                if not cancel_reasons:
                    notes.append(_fmt_side_ok(pfx[:1], rep))

        # v5.0：以真實上場 22 名正選＋正選/副選龍門狀態重跑純足球模型，若重算後優勢消失即自動撤回！
        if live_odds is not None and recalc_xi_fn is not None:
            xi_res = recalc_xi_fn(guard, float(live_odds))
            if isinstance(xi_res, dict):
                live_ev = float(xi_res["ev_pct"])
                item["xg_h"] = xi_res["xg_h"]
                item["xg_a"] = xi_res["xg_a"]
                item["xg_tot"] = xi_res["xg_tot"]
                pk["eff_p"] = xi_res["eff_p"]
                pk["post_ev_pct"] = xi_res["post_ev_pct"]
                if xi_res.get("sim_summary"):
                    item["sim_summary"] = xi_res["sim_summary"]
                _append_odds_point(item, "T-45m", live_odds, live_ev, now_utc.astimezone(HKT))
                if xi_res["ev_pct"] < 1.5 or xi_res["post_ev_pct"] < -0.5:
                    cancel_reasons.append(
                        f"22人正選動態重算後優勢消失（xG {xi_res['xg_h']:.2f}-{xi_res['xg_a']:.2f}｜實時EV {xi_res['ev_pct']:+.1f}%｜後驗EV {xi_res['post_ev_pct']:+.1f}%）"
                    )
                    if "T45M_LINEUP_CANCEL" not in runtime_gate_codes:
                        runtime_gate_codes.append("T45M_LINEUP_CANCEL")
                elif not cancel_reasons:
                    notes.append(
                        f"22人正選重算xG {xi_res['xg_h']:.2f}-{xi_res['xg_a']:.2f}（實時EV {xi_res['ev_pct']:+.1f}%｜後驗EV {xi_res['post_ev_pct']:+.1f}%）"
                    )
    else:
        if late_discovery:
            return None  # 臨場突發新發現必須有官方 11 人正選確認先推
        espn_inj = guard.get("espn_injuries") or {}
        if len(espn_inj.get("home", [])) >= 3 or len(espn_inj.get("away", [])) >= 3:
            cancel_reasons.append("ESPN 傷停報告顯示單邊缺陣 >= 3 人")
            runtime_gate_codes.append("T45M_LINEUP_CANCEL")
        elif drift >= 0.07:
            cancel_reasons.append(f"無官方名單源且臨場走水（{init_odds:.2f} → {live_odds:.2f}）")
            runtime_gate_codes.append("LINE_DRIFT_AGAINST")
        else:
            notes.append("ESPN 暫未提供正選陣容，但馬會盤口企穩無異動")

    # 若屬臨場新發現但不通過安檢 -> 直接靜音忽略，唔發無謂 CANCEL 騷擾用戶
    if late_discovery and cancel_reasons:
        return None

    verdict = "CANCEL" if cancel_reasons else "GO"
    stake_info = compute_stake_tier(
        pk,
        item.get("league", ""),
        drift=drift,
        t45_yellow_flag=t45_yellow_flag,
        xg_resonance=bool(item.get("xg_resonance")),
    )
    item["status"] = verdict
    item["stake_u"] = stake_info["stake_u"] if verdict == "GO" else 0.0
    item["stake_tier"] = stake_info["tier"] if verdict == "GO" else "-"
    item["stake_badge"] = stake_info["badge"] if verdict == "GO" else "🛑 0 注空倉"
    item["split_hint"] = stake_info["split_hint"]
    item["t45_yellow_flag"] = bool(t45_yellow_flag)
    item["final_odds"] = live_odds or init_odds
    item["closing_odds"] = live_odds or init_odds
    item["final_ev"] = live_ev
    item["checked_utc"] = now_utc.isoformat()
    item["lineup_report"] = guard
    item["final_reason"] = "；".join(cancel_reasons) if cancel_reasons else "；".join(notes)

    if verdict == "CANCEL" and learning_by_fid is not None and runtime_gate_codes:
        append_runtime_gate_block(learning_by_fid, item, runtime_gate_codes, closing_odds=item["final_odds"])

    if state is not None:
        record_stage_snapshot(
            state=state,
            meta=item,
            stage_key="T45M",
            action="BUY" if verdict == "GO" else "CANCEL",
            pick=pk,
            odds=item["final_odds"],
            model_p=pk.get("eff_p"),
            ev_pct=live_ev,
            now_utc=now_utc,
            reason=item["final_reason"],
        )

    traj = format_odds_trajectory(item.get("odds_history") or [])
    if verdict == "GO":
        if late_discovery:
            hdr = "⚡ <b>臨場新發現＋官方正選通過｜GO 照買確認</b>"
        elif t45_yellow_flag:
            hdr = "🟡 <b>T-45m 輪換黃旗（盤口企穩／順勢）｜GO 輕注 0.5u</b>"
        else:
            hdr = "✅ <b>T-45m 臨場安檢通過｜GO 照買確認</b>"
        sim_line = _format_sim_line(item.get("sim_summary"))
        msg = (
            f"{hdr}\n"
            f"⏰ <code>{item['ko_hkt']} HKT</code>（尚餘 {int(mins)} 分鐘開波）\n"
            f"⚽ 【{item['league_zh']}】<b>{item['home_ch']} v {item['away_ch']}</b>\n"
            f"👉 <b>{pk['label']} @ {item['final_odds']:.2f}</b>（實時 EV {live_ev:+.1f}%）\n"
            f"💰 建議注碼：<b>{item['stake_badge']}</b>（{item['split_hint']}）\n"
            f"📈 水位走勢：<code>{traj}</code>\n"
            f"🛡️ 官方正選核實：{'；'.join(notes)}\n"
            f"📌 {pk['rationale']}"
            + (f"\n{sim_line}" if sim_line else "")
        )
    else:
        msg = (
            f"🚨 <b>T-45m 臨場紅線警報｜CANCEL 撤回唔買！</b>\n"
            f"⏰ <code>{item['ko_hkt']} HKT</code>（尚餘 {int(mins)} 分鐘開波）\n"
            f"⚽ 【{item['league_zh']}】<b>{item['home_ch']} v {item['away_ch']}</b>\n"
            f"原候選：{pk['label']}｜水位：<code>{traj}</code>\n"
            f"❌ <b>撤回原因：{'；'.join(cancel_reasons)}</b>\n"
            f"🛑 <b>策略紀律：[CANCEL] = 0 注空倉觀望，嚴禁反手買對家！</b>（莊家已即時調價＋高抽水，反買必屬負 EV）"
        )

    subj = f"[Argon][{verdict}] {item['home_ch']} v {item['away_ch']} ({pk['label']} @ {item['final_odds']:.2f})"
    notify_res = _notify_all(subj, msg, dry_run=dry_run)
    return {"fid": item["fid"], "verdict": verdict, "notify": notify_res, "message": msg}


def _update_closing_odds_for_clv(
    state: dict[str, Any],
    hkjc_by_fid: dict[str, dict[str, Any]],
    now_utc: datetime,
) -> None:
    """於開波前 3–90 分鐘自動刷新追蹤中場次嘅最新收盤價（Closing Odds），供完場計算 CLV%。"""
    for fid, item in (state.get("active_picks") or {}).items():
        ko = _parse_iso(item.get("kickOffTime", ""))
        if not ko:
            continue
        mins = (ko - now_utc).total_seconds() / 60.0
        if 3.0 <= mins <= 90.0:
            live_o = _find_live_odds_for_pick(hkjc_by_fid, item)
            if live_o:
                item["closing_odds"] = round(float(live_o), 2)

    for fid, entry in (state.get("stage_tracker") or {}).items():
        if entry.get("settled"):
            continue
        ko = _parse_iso(entry.get("kickOffTime", ""))
        if not ko:
            continue
        mins = (ko - now_utc).total_seconds() / 60.0
        if not (3.0 <= mins <= 90.0):
            continue
        for st_snap in (entry.get("stages") or {}).values():
            if not st_snap.get("market"):
                continue
            proxy_item = {"fid": fid, "pick": st_snap}
            live_o = _find_live_odds_for_pick(hkjc_by_fid, proxy_item)
            if live_o:
                st_snap["closing_odds"] = round(float(live_o), 2)


def run_multistage_pipeline(
    state: dict[str, Any],
    dry_run: bool = False,
    force_heartbeat: bool = False,
) -> dict[str, Any]:
    """Argon v5.0 多階段主巡邏：10 大聯賽第二層球員情報＋全球尖端盤後驗共振＋T-45m 22人正選重算＋雙向自學帳本。"""
    now_utc = _now_utc()
    now_hkt = now_utc.astimezone(HKT)
    as_of_str = now_hkt.strftime("%Y-%m-%d")

    leagues_cfg = load_leagues_config()["leagues"]
    params = load_model_params()
    try:
        all_hkjc = fetch_hkjc_live_matches()
        state["hkjc_consecutive_failures"] = 0
        state.pop("hkjc_last_error", None)
    except Exception as exc:
        fails = int(state.get("hkjc_consecutive_failures", 0)) + 1
        state["hkjc_consecutive_failures"] = fails
        state["hkjc_last_error"] = f"{now_hkt.strftime('%Y-%m-%d %H:%M HKT')} {type(exc).__name__}: {exc}"
        if fails >= 3:
            _save_state(state)
            raise
        print(
            f"[WARN] HKJC live fetch transiently failed ({fails}/3): {type(exc).__name__}: {exc} "
            "— skipping scan this cycle, keeping existing dashboard/state intact."
        )
        return {
            "upcoming_24h": 0,
            "in_window": 0,
            "t6h_new": 0,
            "t2h_confirmed": 0,
            "t2h_cancelled": 0,
            "t45m_decisions": 0,
            "notifications": [],
            "skipped_transient": True,
            "error": str(exc),
        }
    hkjc_by_fid = {m["fid"]: m for m in all_hkjc}
    ensure_opening_odds_recorded(state, all_hkjc, now_utc, now_hkt.strftime("%m-%d %H:%M"))
    active = state.setdefault("active_picks", {})
    learning_rows = load_learning_ledger(LEARNING_LEDGER_PATH)
    learning_by_fid: dict[str, dict[str, Any]] = {str(r["fid"]): r for r in learning_rows if r.get("fid")}

    # 持續更新開波前 3–90 分鐘追蹤場次嘅 Closing Odds（供完場計算 CLV%）
    _update_closing_odds_for_clv(state, hkjc_by_fid, now_utc)

    # 1. 主戰場鎖死「10 大 100% 真實 HxG＋高透明聯賽」（8 歐洲夜波＋2 亞太晏晝波）；4 個冬歇候選聯賽僅入靜默擴容測試區（絕不落注／絕不推主區 GO！）
    in_window: list[tuple[str, float, dict[str, Any]]] = []
    upcoming_24h: list[dict[str, Any]] = []
    staging_24h: list[dict[str, Any]] = []
    for m in all_hkjc:
        lg = m.get("league")
        if not lg or lg not in leagues_cfg:
            continue
        is_core = lg in CORE_XG_LEAGUES
        is_staging = lg in STAGING_TEST_LEAGUES
        if not is_core and not is_staging:
            continue
        ko = _parse_iso(m.get("kickOffTime", ""))
        if not ko:
            continue
        mins = (ko - now_utc).total_seconds() / 60.0
        if mins < 3.0 or mins > 24 * 60:
            continue
        m["league_zh"] = leagues_cfg[lg].get("name_zh") or m["tourn_ch"] or lg
        m["espn_slug"] = leagues_cfg[lg].get("espn_slug") or ""
        if is_staging:
            staging_24h.append(m)
            continue
        upcoming_24h.append(m)
        stage = classify_stage_window(mins)
        if stage:
            in_window.append((stage, mins, m))

    # 0. 先清除已開波的過期排雷與 xG 雷達紀錄，保證看板永遠只顯示未開波新比賽
    state["recent_traps"] = _prune_expired_traps(state.get("recent_traps") or [], now_utc)
    state["xg_radar"] = _prune_expired_traps(state.get("xg_radar") or [], now_utc)

    # 檢查是否要發每日朝早（08:00–10:30 HKT，兼容 GitHub cron 延遲）早安狀態＋今日排雷快報
    today_str = now_hkt.strftime("%Y-%m-%d")
    in_morning_window = (now_hkt.hour in (8, 9)) or (now_hkt.hour == 10 and now_hkt.minute <= 30)
    do_scheduled_heartbeat = in_morning_window and (state.get("last_heartbeat_date") != today_str)
    do_heartbeat = force_heartbeat or do_scheduled_heartbeat

    # 當未來 24 小時賽程名單有變（舊波完場／新波上架）、早報觸發、或有未入學習帳本嘅場次時自動全掃
    radar_sig = ",".join(sorted(m["fid"] for m in upcoming_24h))
    has_unlogged_learning = any(str(m["fid"]) not in learning_by_fid for m in upcoming_24h)
    refresh_radar = (
        do_heartbeat
        or (radar_sig != state.get("radar_sig"))
        or (bool(upcoming_24h) and not state.get("upcoming_radar"))
        or has_unlogged_learning
    )

    # 擴容測試區場次只在「未建檔」或「臨場前 90 分鐘內更新收盤價」時靜默評估
    staging_to_eval: list[dict[str, Any]] = []
    for sm in staging_24h:
        sko = _parse_iso(sm.get("kickOffTime", ""))
        smins = (sko - now_utc).total_seconds() / 60.0 if sko else 999.0
        if str(sm["fid"]) not in learning_by_fid or smins <= 90.0:
            staging_to_eval.append(sm)

    # 只為當前窗口（或需要更新 24h 雷達／全量學習帳本／擴容測試區）內真正有比賽的聯賽跑純足球評分＋批量抓取全球尖端盤先驗！
    pending_active_matches = [
        hkjc_by_fid[fid]
        for fid, it in active.items()
        if it.get("status") == "PENDING" and fid in hkjc_by_fid
    ]
    target_matches_for_model = (upcoming_24h if refresh_radar else [m for _, _, m in in_window]) + staging_to_eval + pending_active_matches
    needed_leagues = sorted({m["league"] for m in target_matches_for_model if m.get("league")})
    models, histories = _fit_needed_leagues(needed_leagues, as_of_str, params)
    fatigue_map = detect_midweek_continental_fatigue(now_utc) if needed_leagues else {}
    global_mkt_map = fetch_espn_global_market_map(target_matches_for_model) if target_matches_for_model else {}
    eval_cache: dict[str, tuple[str | None, str | None, Any, dict[str, Any] | None, dict[str, Any] | None, str | None, str | None]] = {}

    def _model_eval(
        m: dict[str, Any],
        *,
        staging_test: bool = False,
    ) -> tuple[str | None, str | None, Any, dict[str, Any] | None, dict[str, Any] | None, str | None, str | None]:
        fid_k = str(m["fid"])
        if fid_k in eval_cache:
            return eval_cache[fid_k]
        lg = m["league"]
        rm = models.get(lg)
        if not rm:
            return None, None, None, None, None, None, None
        hid = _fuzzy_match_team(m["home_en"], rm.teams)
        aid = _fuzzy_match_team(m["away_en"], rm.teams)
        if not hid or not aid:
            return None, None, None, None, None, None, None
        if float(getattr(rm.teams[hid], "effective_matches", 0.0)) < 8.0 or float(getattr(rm.teams[aid], "effective_matches", 0.0)) < 8.0:
            return None, None, None, None, None, None, None
        h_fat = fatigue_map.get(hid)
        a_fat = fatigue_map.get(aid)
        rr_h = _team_red_card_rate(histories[lg], hid, is_home=True)
        rr_a = _team_red_card_rate(histories[lg], aid, is_home=False)
        since_dt = f"{now_hkt.year}-01-01" if lg in CALENDAR_YEAR_LEAGUES else f"{now_hkt.year if now_hkt.month >= 7 else now_hkt.year - 1}-07-01"
        h_split = _season_splits(histories[lg], hid, since_dt)
        a_split = _season_splits(histories[lg], aid, since_dt)
        h_rest = _days_since_last_match(histories[lg], hid, m["kickOffTime"])
        a_rest = _days_since_last_match(histories[lg], aid, m["kickOffTime"])
        h_14d = _matches_played_last_14d(histories[lg], hid, m["kickOffTime"])
        a_14d = _matches_played_last_14d(histories[lg], aid, m["kickOffTime"])

        # v5.0：全階段接通第二層純足球動態情報（球員賽季產出／傷停名單／短休密集度／死球角球相剋／近10場運氣回歸）
        espn_slug = m.get("espn_slug") or ""
        h_core = fetch_team_core_profile(espn_slug, m.get("home_en") or "") if espn_slug else {}
        a_core = fetch_team_core_profile(espn_slug, m.get("away_en") or "") if espn_slug else {}
        intel = build_match_intelligence(
            home_profile=rm.get_team(hid),
            away_profile=rm.get_team(aid),
            league_avg_corners=float(getattr(rm, "league_avg_corners", 5.0) or 5.0),
            intel_cfg=params.get("intelligence") or {},
            home_roster=h_core.get("player_stats") or (),
            away_roster=a_core.get("player_stats") or (),
            home_rest_days=float(h_rest) if h_rest is not None else None,
            away_rest_days=float(a_rest) if a_rest is not None else None,
            home_matches_14d=h_14d,
            away_matches_14d=a_14d,
        )

        lg_params = get_effective_league_params(lg, params)
        pred = predict_match_pure_football(
            rating_model=rm,
            home_team=hid,
            away_team=aid,
            match_date=as_of_str,
            sim_cfg=lg_params["simulator"],
            intel=intel,
            kickoff_utc=m["kickOffTime"],
            minute_sim_weight=0.50,
            home_red_rate=rr_h,
            away_red_rate=rr_a,
            home_fatigue=bool(h_fat),
            away_fatigue=bool(a_fat),
        )
        best_opt, trap_note, blocked_cands = evaluate_candidates_with_gate_audit(
            m,
            pred,
            h_split,
            a_split,
            h_fat,
            a_fat,
            h_rest_days=h_rest,
            a_rest_days=a_rest,
            global_mkt=global_mkt_map.get(fid_k),
            state=state,
        )
        # 雙向閉環學習：全量記錄每一場預測＋Power-Devig 收盤基準＋所有被攔截正 EV 影子候選（擴容測試區獨立標記 staging_test=True）
        record_learning_snapshot(
            rows_by_fid=learning_by_fid,
            m=m,
            pred=pred,
            passed_pick=best_opt,
            blocked_candidates=blocked_cands,
            now_utc=now_utc,
            league_params_tag=f"{lg}:Gen{lg_params.get('_league_gen', 0)}",
            staging_test=staging_test,
        )
        res_t = (hid, aid, pred, best_opt, trap_note, h_fat, a_fat)
        eval_cache[fid_k] = res_t
        return res_t

    def _make_t45m_xi_recalc(m_obj: dict[str, Any], item_obj: dict[str, Any]) -> Any:
        def _recalc(guard_obj: dict[str, Any], live_odds_val: float) -> dict[str, Any] | None:
            lg_k = m_obj.get("league") or item_obj.get("league") or ""
            rm_k = models.get(lg_k)
            if not rm_k:
                return None
            hid_k = item_obj.get("hid") or _fuzzy_match_team(item_obj["home_en"], rm_k.teams)
            aid_k = item_obj.get("aid") or _fuzzy_match_team(item_obj["away_en"], rm_k.teams)
            if not hid_k or not aid_k:
                return None
            hist_k = histories.get(lg_k) or []
            ko_s = item_obj["kickOffTime"]
            h_rest_k = _days_since_last_match(hist_k, hid_k, ko_s)
            a_rest_k = _days_since_last_match(hist_k, aid_k, ko_s)
            h_14d_k = _matches_played_last_14d(hist_k, hid_k, ko_s)
            a_14d_k = _matches_played_last_14d(hist_k, aid_k, ko_s)
            h_rep_k = guard_obj.get("home") or {}
            a_rep_k = guard_obj.get("away") or {}
            slug_k = item_obj.get("espn_slug") or ""
            h_roster_k = h_rep_k.get("player_stats") or (fetch_team_core_profile(slug_k, item_obj["home_en"]).get("player_stats") if slug_k else ()) or ()
            a_roster_k = a_rep_k.get("player_stats") or (fetch_team_core_profile(slug_k, item_obj["away_en"]).get("player_stats") if slug_k else ()) or ()
            xi_intel = build_match_intelligence(
                home_profile=rm_k.get_team(hid_k),
                away_profile=rm_k.get_team(aid_k),
                league_avg_corners=float(getattr(rm_k, "league_avg_corners", 5.0) or 5.0),
                intel_cfg=params.get("intelligence") or {},
                home_roster=h_roster_k,
                away_roster=a_roster_k,
                home_starters=h_rep_k.get("starter_names") or (),
                away_starters=a_rep_k.get("starter_names") or (),
                home_rest_days=float(h_rest_k) if h_rest_k is not None else None,
                away_rest_days=float(a_rest_k) if a_rest_k is not None else None,
                home_matches_14d=h_14d_k,
                away_matches_14d=a_14d_k,
            )
            lg_p = get_effective_league_params(lg_k, params)
            rr_hk = _team_red_card_rate(hist_k, hid_k, is_home=True)
            rr_ak = _team_red_card_rate(hist_k, aid_k, is_home=False)
            pred_xi = predict_match_pure_football(
                rating_model=rm_k,
                home_team=hid_k,
                away_team=aid_k,
                match_date=as_of_str,
                sim_cfg=lg_p["simulator"],
                intel=xi_intel,
                kickoff_utc=ko_s,
                minute_sim_weight=0.50,
                home_red_rate=rr_hk,
                away_red_rate=rr_ak,
                home_fatigue=bool(fatigue_map.get(hid_k)),
                away_fatigue=bool(fatigue_map.get(aid_k)),
                home_backup_gk=bool(h_rep_k.get("regular_gk_missing")),
                away_backup_gk=bool(a_rep_k.get("regular_gk_missing")),
            )
            return _evaluate_single_pick_on_prediction(
                m=m_obj,
                pk=item_obj["pick"],
                pred_xi=pred_xi,
                live_odds=live_odds_val,
                global_mkt=global_mkt_map.get(str(item_obj["fid"])),
                state=state,
            )

        return _recalc

    # 靜默執行擴容測試區紙面追蹤（嚴禁進入 active_picks / stage_tracker / Telegram 主區通知！）
    for sm in staging_to_eval:
        _model_eval(sm, staging_test=True)

    t6h_new: list[dict[str, Any]] = []
    t2h_confirmed: list[dict[str, Any]] = []
    t2h_cancelled: list[dict[str, Any]] = []
    t45m_decisions: list[dict[str, Any]] = []
    traps_found: list[dict[str, Any]] = []

    # 2. 處理每場已進入 T-6h / T-2h / T-45m 窗口的賽事
    for stage, mins, m in sorted(in_window, key=lambda x: x[1]):
        fid = m["fid"]
        existing = active.get(fid)

        # === STAGE T-6h（開波前 4–8 小時初篩）===
        if stage == "T6H":
            if existing:
                continue  # 已經追蹤中
            hid, aid, pred, best_opt, trap_note, h_fat, a_fat = _model_eval(m)
            if trap_note:
                traps_found.append(trap_note)
            if best_opt and hid and aid and pred is not None:
                rec = _build_item_record(m, hid, aid, pred, best_opt, h_fat, a_fat, "T-6h", now_utc)
                active[fid] = rec
                t6h_new.append(rec)
                record_stage_snapshot(
                    state=state,
                    meta=rec,
                    stage_key="T6H",
                    action="BUY",
                    pick=best_opt,
                    odds=best_opt["odds"],
                    model_p=best_opt.get("eff_p"),
                    ev_pct=best_opt.get("ev_pct"),
                    now_utc=now_utc,
                )
            elif fid in (state.get("stage_tracker") or {}):
                record_stage_snapshot(
                    state=state,
                    meta=m,
                    stage_key="T6H",
                    action="SKIP",
                    pick=None,
                    odds=None,
                    model_p=None,
                    ev_pct=None,
                    now_utc=now_utc,
                    reason="T-6h 重算未達閘口",
                )

        # === STAGE T-2h（開波前 1.4–3.5 小時二次重算＋新機會發掘）===
        elif stage == "T2H":
            if existing and existing.get("status") in ("GO", "CANCEL", "SETTLED"):
                continue
            if existing and existing.get("t2h_done"):
                continue

            hid, aid, pred, best_opt, trap_note, h_fat, a_fat = _model_eval(m)
            if trap_note:
                traps_found.append(trap_note)

            if existing and existing.get("status") == "PENDING":
                # 覆核原本 T-6h 候選嘅最新賠率與走勢！
                pk = existing["pick"]
                live_odds = _find_live_odds_for_pick(hkjc_by_fid, existing)
                init_odds = float(existing.get("initial_odds") or pk["odds"])
                drift = round((live_odds - init_odds), 2) if live_odds else 0.0
                live_ev = round(pk["ev_pct"] + drift * pk["eff_p"] * 100.0, 1) if live_odds else -99.0
                existing["t2h_done"] = True
                if live_odds:
                    _append_odds_point(existing, "T-2h", live_odds, live_ev, now_hkt)

                if live_odds is None or drift >= 0.08 or live_ev < 0.0:
                    existing["status"] = "CANCEL"
                    existing["final_reason"] = f"T-2h 提早走水／轉負 EV（{init_odds:.2f} → {live_odds if live_odds else '封盤'}，EV {live_ev:+.1f}%）"
                    t2h_cancelled.append(existing)
                    append_runtime_gate_block(learning_by_fid, existing, ["LINE_DRIFT_AGAINST"], closing_odds=live_odds or init_odds)
                    record_stage_snapshot(
                        state=state,
                        meta=existing,
                        stage_key="T2H",
                        action="CANCEL",
                        pick=pk,
                        odds=live_odds or init_odds,
                        model_p=pk.get("eff_p"),
                        ev_pct=live_ev,
                        now_utc=now_utc,
                        reason=existing["final_reason"],
                    )
                else:
                    # 若有更新更好水位／資料一併更新
                    existing["pick"]["odds"] = live_odds
                    existing["pick"]["ev_pct"] = live_ev
                    t2h_confirmed.append(existing)
                    record_stage_snapshot(
                        state=state,
                        meta=existing,
                        stage_key="T2H",
                        action="BUY",
                        pick=existing["pick"],
                        odds=live_odds,
                        model_p=pk.get("eff_p"),
                        ev_pct=live_ev,
                        now_utc=now_utc,
                    )
            elif not existing and best_opt and hid and aid and pred is not None:
                # 方向 A2：T-2h 遲到新浮現嚴防「接飛刀」（初盤逆向走水 >= +0.03 或 EV < +9.0% 一律攔截）
                fk_blocked, fk_reason, _ = evaluate_t2h_late_discovery_guard(state, fid, best_opt)
                if fk_blocked:
                    tmp_rec = _build_item_record(m, hid, aid, pred, best_opt, h_fat, a_fat, "T-2h", now_utc)
                    append_runtime_gate_block(learning_by_fid, tmp_rec, ["LINE_DRIFT_AGAINST"], closing_odds=best_opt["odds"])
                    if fid in (state.get("stage_tracker") or {}):
                        record_stage_snapshot(
                            state=state,
                            meta=m,
                            stage_key="T2H",
                            action="SKIP",
                            pick=None,
                            odds=None,
                            model_p=None,
                            ev_pct=None,
                            now_utc=now_utc,
                            reason=fk_reason,
                        )
                else:
                    rec = _build_item_record(m, hid, aid, pred, best_opt, h_fat, a_fat, "T-2h", now_utc)
                    rec["t2h_done"] = True
                    active[fid] = rec
                    t2h_confirmed.append(rec)
                    record_stage_snapshot(
                        state=state,
                        meta=rec,
                        stage_key="T2H",
                        action="BUY",
                        pick=best_opt,
                        odds=best_opt["odds"],
                        model_p=best_opt.get("eff_p"),
                        ev_pct=best_opt.get("ev_pct"),
                        now_utc=now_utc,
                    )
            elif not existing and fid in (state.get("stage_tracker") or {}):
                record_stage_snapshot(
                    state=state,
                    meta=m,
                    stage_key="T2H",
                    action="SKIP",
                    pick=None,
                    odds=None,
                    model_p=None,
                    ev_pct=None,
                    now_utc=now_utc,
                    reason="T-2h 重算未達閘口",
                )

        # === STAGE T-45m（開波前 10–80 分鐘官方 22 人正選動態重算＋最終拍板）===
        elif stage == "T45M":
            # 無論有否活躍候選，都於 T-45m 刷新學習帳本內之最新馬會 Power-Devig 收盤價！
            _model_eval(m)
            if existing and existing.get("status") == "PENDING":
                dec = _run_t45m_guard_for_item(
                    existing,
                    hkjc_by_fid,
                    mins,
                    now_utc,
                    dry_run=dry_run,
                    late_discovery=False,
                    state=state,
                    learning_by_fid=learning_by_fid,
                    recalc_xi_fn=_make_t45m_xi_recalc(m, existing),
                )
                if dec:
                    t45m_decisions.append(dec)
            elif not existing and 12.0 <= mins <= 75.0:
                # 臨場突發超值發掘：只在 EV >= +5.5% 且官方 22 人正選全主力重算通過先推！
                hid, aid, pred, best_opt, trap_note, h_fat, a_fat = _model_eval(m)
                if trap_note:
                    traps_found.append(trap_note)
                if best_opt and best_opt["ev_pct"] >= 5.5 and hid and aid and pred is not None:
                    rec = _build_item_record(m, hid, aid, pred, best_opt, h_fat, a_fat, "T-45m", now_utc)
                    dec = _run_t45m_guard_for_item(
                        rec,
                        hkjc_by_fid,
                        mins,
                        now_utc,
                        dry_run=dry_run,
                        late_discovery=True,
                        state=state,
                        learning_by_fid=learning_by_fid,
                        recalc_xi_fn=_make_t45m_xi_recalc(m, rec),
                    )
                    if dec and dec["verdict"] == "GO":
                        active[fid] = rec
                        t45m_decisions.append(dec)

    # 3. 補漏：檢查已在 active_picks 但尚未處理且已進入 T-45m（或已開波過期）的場次
    missed_t45m: list[dict[str, Any]] = []
    for fid, item in list(active.items()):
        if item.get("status") != "PENDING":
            continue
        ko = _parse_iso(item.get("kickOffTime", ""))
        if not ko:
            continue
        mins = (ko - now_utc).total_seconds() / 60.0
        if mins < 3.0:
            item["status"] = "MISSED"
            item["final_reason"] = "GitHub 排程延遲錯過開波前 T-45m 安檢窗口（未發出 GO 確認，亦不冒充臨場避雷）"
            pk = item["pick"]
            record_stage_snapshot(
                state=state,
                meta=item,
                stage_key="T45M",
                action="MISSED",
                pick=pk,
                odds=pk.get("odds"),
                model_p=pk.get("eff_p"),
                ev_pct=pk.get("ev_pct"),
                now_utc=now_utc,
                reason=item["final_reason"],
            )
            missed_t45m.append(item)
        elif 3.0 <= mins < 10.0:
            m_catch = hkjc_by_fid.get(fid) or item
            dec = _run_t45m_guard_for_item(
                item,
                hkjc_by_fid,
                mins,
                now_utc,
                dry_run=dry_run,
                late_discovery=False,
                state=state,
                learning_by_fid=learning_by_fid,
                recalc_xi_fn=_make_t45m_xi_recalc(m_catch, item),
            )
            if dec:
                t45m_decisions.append(dec)

    # 清理開波已過 3 小時的 CANCEL / MISSED / SETTLED 舊場（stage_tracker 保留至已核銷滿 72 小時或開波滿 96 小時，絕不遺失紀錄）
    cutoff_old = now_utc - timedelta(hours=3)
    for fid in list(active.keys()):
        ko_dt = _parse_iso(active[fid].get("kickOffTime", ""))
        if ko_dt and ko_dt < cutoff_old and active[fid].get("status") in ("CANCEL", "MISSED", "SETTLED"):
            del active[fid]
    tracker = state.setdefault("stage_tracker", {})
    cutoff_settled = now_utc - timedelta(hours=72)
    cutoff_stale = now_utc - timedelta(hours=96)
    for fid in list(tracker.keys()):
        ko_dt = _parse_iso(tracker[fid].get("kickOffTime", ""))
        if not ko_dt:
            continue
        if (tracker[fid].get("settled") and ko_dt < cutoff_settled) or ko_dt < cutoff_stale:
            del tracker[fid]

    # 4. 發送各階段精準 Telegram 推送（零空訊息轟炸！）
    notifications: list[dict[str, Any]] = []

    if missed_t45m:
        lines = [
            f"⚠️ <b>T-45m 排程延遲警示（{now_hkt.strftime('%m/%d %H:%M')} HKT）</b>",
            "GitHub 免費排程剛才延遲，錯過以下場次開波前正選安檢窗口（<b>未發 GO，亦不會在圖表冒充 CANCEL 避雷</b>）：",
        ]
        for item in missed_t45m:
            pk = item["pick"]
            lines.append(f"• <code>{item['ko_hkt']}</code> 【{item['league_zh']}】<b>{item['home_ch']} v {item['away_ch']}</b>（原候選：{pk['label']}）")
        msg = "\n".join(lines)
        subj = f"[Argon][排程延遲警示] {len(missed_t45m)} 場錯過 T-45m 正選安檢窗口"
        notifications.append({"stage": "MISSED_T45M", "res": _notify_all(subj, msg, dry_run=dry_run), "message": msg})

    if t6h_new:
        lines = [f"📋 <b>T-6h 早盤初選預告（v5.0｜{now_hkt.strftime('%m/%d %H:%M')} HKT）</b>"]
        for item in t6h_new[:3]:
            pk = item["pick"]
            sim_line = _format_sim_line(item.get("sim_summary"))
            s_badge = item.get("stake_badge") or "⭐ B級標準 1.0u"
            s_hint = item.get("split_hint") or "建議分批：T-6h 先鎖 0.5u 底倉 → T-45m 綠燈補 0.5u"
            lines.append(
                f"• <code>{item['ko_hkt']}</code> 【{item['league_zh']}】<b>{item['home_ch']} v {item['away_ch']}</b>\n"
                f"  👉 <b>{pk['label']} @ {pk['odds']:.2f}</b>（勝率 {pk['eff_p']*100:.0f}%｜EV {pk['ev_pct']:+.1f}%）\n"
                f"  💰 建議注碼：<b>{s_badge}</b>（{s_hint}）\n"
                f"  📌 {pk['rationale']}"
                + (f"\n  {sim_line}" if sim_line else "")
            )
        lines.append("⏱ 系統會於開波前 <b>2 小時</b>重算賠率，並於開波前 <b>45 分鐘</b>以 22 人官方正選動態重算＋核對後衛紅線再叮你 GO/黃旗輕注/CANCEL！")
        msg = "\n".join(lines)
        subj = f"[Argon v5.0][T-6h初選] {len(t6h_new)} 場精選候選（{now_hkt.strftime('%m/%d %H:%M')} HKT）"
        notifications.append({"stage": "T6H", "res": _notify_all(subj, msg, dry_run=dry_run), "message": msg})

    if t2h_confirmed or t2h_cancelled:
        lines = [f"🔔 <b>T-2h 賽前二次覆核（v5.0｜{now_hkt.strftime('%m/%d %H:%M')} HKT）</b>"]
        for item in t2h_confirmed[:3]:
            pk = item["pick"]
            traj = format_odds_trajectory(item.get("odds_history") or [])
            sim_line = _format_sim_line(item.get("sim_summary"))
            s_badge = item.get("stake_badge") or "⭐ B級標準 1.0u"
            lines.append(
                f"✅ <b>續留／新發現</b>：<code>{item['ko_hkt']}</code> 【{item['league_zh']}】<b>{item['home_ch']} v {item['away_ch']}</b>\n"
                f"  👉 <b>{pk['label']} @ {pk['odds']:.2f}</b>（EV {pk['ev_pct']:+.1f}%）｜<b>{s_badge}</b>｜走勢：<code>{traj}</code>\n"
                f"  📌 {pk['rationale']}"
                + (f"\n  {sim_line}" if sim_line else "")
            )
        for item in t2h_cancelled:
            traj = format_odds_trajectory(item.get("odds_history") or [])
            lines.append(
                f"⚠️ <b>提前撤回</b>：<code>{item['ko_hkt']}</code> 【{item['league_zh']}】{item['home_ch']} v {item['away_ch']}\n"
                f"  ❌ {item.get('final_reason','')}（<code>{traj}</code>）\n"
                f"  🛑 [CANCEL] = 0 注空倉觀望，嚴禁反手買對家！"
            )
        if t2h_confirmed:
            lines.append("⏱ 下一步：約 1 小時後出官方 22 人正選即自動動態重算並叮你最終 <b>GO / 黃旗輕注 / CANCEL</b>！")
        msg = "\n".join(lines)
        subj = f"[Argon v5.0][T-2h覆核] {len(t2h_confirmed)} 留 / {len(t2h_cancelled)} 撤（{now_hkt.strftime('%m/%d %H:%M')} HKT）"
        notifications.append({"stage": "T2H", "res": _notify_all(subj, msg, dry_run=dry_run), "message": msg})

    # 5. 自動刷新未來 24h 賽程雷達與雙分區副雷達（當賽程變動或每日早報觸發時）
    if refresh_radar:
        hb_traps: list[dict[str, Any]] = []
        hb_preview: list[dict[str, Any]] = []
        hb_xg_radar: list[dict[str, Any]] = []
        radar_rows: list[dict[str, Any]] = []
        early_meta_by_fid: dict[str, tuple[float, dict[str, Any]]] = {}
        for m in sorted(upcoming_24h, key=lambda x: x["kickOffTime"]):
            ko_dt = _parse_iso(m["kickOffTime"])
            mins = (ko_dt - now_utc).total_seconds() / 60.0 if ko_dt else 999.0
            st_win = classify_stage_window(mins)
            hid, aid, pred, best_opt, trap_note, h_fat, a_fat = _model_eval(m)
            had_c = ((m.get("pools") or {}).get("HAD") or [{}])[0].get("combs") or {}
            had_txt = f"{had_c.get('H','-')} / {had_c.get('D','-')} / {had_c.get('A','-')}"
            if ko_dt:
                t6_hkt = (ko_dt - timedelta(hours=8)).astimezone(HKT).strftime("%m-%d %H:%M")
            else:
                t6_hkt = "-"
            if st_win:
                stage_txt = f"正在 {st_win} 覆核窗口"
            elif mins > 480.0:
                stage_txt = f"將於 {t6_hkt} HKT 起啟動 T-6h"
            elif mins > 210.0:
                t2_hkt = (ko_dt - timedelta(hours=3, minutes=30)).astimezone(HKT).strftime("%H:%M") if ko_dt else "-"
                stage_txt = f"待 {t2_hkt} HKT 起進入 T-2h"
            else:
                stage_txt = "待開波前 T-45m 正選安檢"

            if hid and aid and histories.get(m["league"]):
                since_dt_r = f"{now_hkt.year if now_hkt.month >= 7 else now_hkt.year - 1}-07-01"
                h_wp_r = compute_team_whole_picture(histories[m["league"]], hid, since_dt_r, m["kickOffTime"])
                a_wp_r = compute_team_whole_picture(histories[m["league"]], aid, since_dt_r, m["kickOffTime"])
                h_sp_r = _season_splits(histories[m["league"]], hid, since_dt_r)
                a_sp_r = _season_splits(histories[m["league"]], aid, since_dt_r)
                hb_xg_radar.extend(evaluate_xg_divergence_radar(m, h_wp_r, a_wp_r, h_split=h_sp_r, a_split=a_sp_r))

            radar_rows.append(
                {
                    "fid": m["fid"],
                    "kickOffTime": m["kickOffTime"],
                    "ko_hkt": _fmt_hkt(m["kickOffTime"]),
                    "league_zh": m["league_zh"],
                    "match_zh": f"{m['home_ch']} v {m['away_ch']}",
                    "had": had_txt,
                    "stage_note": stage_txt,
                    "has_preview": bool(best_opt),
                    "has_trap": bool(trap_note),
                }
            )
            if trap_note:
                hb_traps.append(trap_note)
            if best_opt:
                early_meta_by_fid[m["fid"]] = (mins, m)
                hb_preview.append(
                    {
                        "fid": m["fid"],
                        "kickOffTime": m["kickOffTime"],
                        "ko_hkt": _fmt_hkt(m["kickOffTime"]),
                        "t6_hkt": t6_hkt,
                        "league": m["league"],
                        "league_zh": m["league_zh"],
                        "match_zh": f"{m['home_ch']} v {m['away_ch']}",
                        "pick": best_opt,
                        "sim_summary": dict(getattr(pred, "minute_sim_summary", None) or {}),
                    }
                )
        hb_preview.sort(key=lambda x: x["pick"]["score"], reverse=True)
        hb_xg_radar.sort(key=lambda x: abs(float(x.get("luck_delta") or 0.0)), reverse=True)
        state["recent_traps"] = hb_traps[:6]
        state["xg_radar"] = hb_xg_radar[:8]
        state["upcoming_preview"] = hb_preview[:4]
        state["upcoming_radar"] = radar_rows[:20]
        state["radar_sig"] = radar_sig

        # 鎖定早盤（>6h，即開波前 >480 分鐘）正式展示給用戶的重點候選，供完場多階段對比！
        for p_item in hb_preview[:4]:
            info_m = early_meta_by_fid.get(p_item["fid"])
            if info_m and info_m[0] > 480.0:
                pk_e = p_item["pick"]
                record_stage_snapshot(
                    state=state,
                    meta=info_m[1],
                    stage_key="EARLY",
                    action="BUY",
                    pick=pk_e,
                    odds=pk_e["odds"],
                    model_p=pk_e.get("eff_p"),
                    ev_pct=pk_e.get("ev_pct"),
                    now_utc=now_utc,
                )

        if do_heartbeat:
            if do_scheduled_heartbeat:
                state["last_heartbeat_date"] = today_str

            lines = [
                f"🌅 <b>Argon v5.0 四層情報＋全球尖端盤共振巡邏快報（{now_hkt.strftime('%m/%d %H:%M')} HKT）</b>",
                f"未來 24 小時共有 <b>{len(upcoming_24h)}</b> 場 <b>10 大 HxG 主戰場（8 歐洲夜波＋☀️2 亞太晏晝波）</b>賽事（已接通第二層球員情報與全球尖端盤後驗過濾，全量寫入雙向學習帳本）！",
                "",
            ]
            if hb_preview[:4]:
                lines.append("🎯 <b>主區早盤重點候選（1.78–2.25 低抽水後驗盤｜將於開波前自動覆核）：</b>")
                for item in sorted(hb_preview[:4], key=lambda x: x["ko_hkt"]):
                    pk = item["pick"]
                    sim_line = _format_sim_line(item.get("sim_summary"))
                    lines.append(
                        f"• <code>{item['ko_hkt']}</code> 【{item['league_zh']}】<b>{item['match_zh']}</b> — {pk['label']} @ {pk['odds']:.2f}（EV {pk['ev_pct']:+.1f}%）"
                        + (f"\n  {sim_line}" if sim_line else "")
                    )
            else:
                lines.append("🛑 <b>暫時未來 24 小時 10 大主戰場未見合規候選（盃賽及無真實 HxG 聯賽已隔離至純觀察區）。</b>")

            if hb_xg_radar[:4]:
                lines.append("")
                lines.append("💎 <b>獨立副區：xG 背離錯價雷達（唔混入主帳本）：</b>")
                for xr in hb_xg_radar[:4]:
                    icon = "📈 欠運反彈" if xr.get("kind") == "REBOUND" else "⚠️ 假熱門"
                    lines.append(f"• [{icon}] <code>{xr['ko_hkt']}</code> 【{xr['league_zh']}】{xr['match_zh']} — {xr['summary']}")

            if hb_traps[:5]:
                lines.append("")
                lines.append("🛡️ <b>未來 24 小時焦點熱門排雷警示（勿盲追！）：</b>")
                for t in hb_traps[:5]:
                    lines.append(f"• <code>{t['ko_hkt']}</code> 【{t['league_zh']}】{t['match_zh']} — 勿追 {t['fav_zh']}（{t['reason']}）")

            msg = "\n".join(lines)
            subj = f"[Argon v5.0][雙分區巡邏快報] {now_hkt.strftime('%m/%d %H:%M')} HKT（主區 {len(hb_preview[:4])} / 雷達 {len(hb_xg_radar[:4])} / 排雷 {len(hb_traps[:5])}）"
            notifications.append({"stage": "HEARTBEAT", "res": _notify_all(subj, msg, dry_run=dry_run), "message": msg})
    elif traps_found:
        existing_traps = _prune_expired_traps(state.get("recent_traps") or [], now_utc)
        seen_fids = {t["fid"] for t in existing_traps}
        for t in traps_found:
            if t["fid"] not in seen_fids:
                existing_traps.append(t)
                seen_fids.add(t["fid"])
        state["recent_traps"] = existing_traps[-6:]

    # 保底同步：若 upcoming_preview 已有 >6h 候選但尚未寫入 stage_tracker，即時補鎖 EARLY 快照
    for p_item in (state.get("upcoming_preview") or [])[:4]:
        pfid = p_item.get("fid")
        if not pfid or pfid in (state.get("stage_tracker") or {}):
            continue
        ko_dt = _parse_iso(p_item.get("kickOffTime", ""))
        mins_p = (ko_dt - now_utc).total_seconds() / 60.0 if ko_dt else 0.0
        m_full = hkjc_by_fid.get(pfid)
        if m_full and mins_p > 480.0 and p_item.get("pick"):
            lg_code = m_full.get("league")
            if lg_code and lg_code in leagues_cfg:
                m_full = dict(m_full)
                m_full["league_zh"] = leagues_cfg[lg_code].get("name_zh") or m_full.get("tourn_ch") or lg_code
                m_full["espn_slug"] = leagues_cfg[lg_code].get("espn_slug") or ""
                pk_p = p_item["pick"]
                record_stage_snapshot(
                    state=state,
                    meta=m_full,
                    stage_key="EARLY",
                    action="BUY",
                    pick=pk_p,
                    odds=pk_p["odds"],
                    model_p=pk_p.get("eff_p"),
                    ev_pct=pk_p.get("ev_pct"),
                    now_utc=now_utc,
                )

    # 儲存全量雙向學習帳本（按開波時間排序）
    if learning_by_fid:
        ordered_learning = sorted(learning_by_fid.values(), key=lambda x: x.get("kickOffTime", ""))
        save_learning_ledger(ordered_learning, LEARNING_LEDGER_PATH)

    # 6. 自動產出 100% 純客觀、無模型結論之全賽程原始資料包（視野擴闊至未來 42 小時，異常時軟降級避免阻斷主巡邏）
    raw_info: dict[str, Any] = {}
    try:
        if not fatigue_map and all_hkjc:
            fatigue_map = detect_midweek_continental_fatigue(now_utc)
        raw_info = build_and_write_raw_packet(
            all_hkjc=all_hkjc,
            leagues_cfg=leagues_cfg,
            existing_histories=histories,
            fatigue_map=fatigue_map,
            state=state,
            now_utc=now_utc,
            fuzzy_match_fn=_fuzzy_match_team,
            season_splits_fn=_season_splits,
            red_rate_fn=_team_red_card_rate,
            horizon_hours=42.0,
        )
    except Exception as exc:
        print(f"[WARN] build_and_write_raw_packet failed transiently: {type(exc).__name__}: {exc}")
        raw_info = {"error": str(exc)}

    return {
        "upcoming_24h": len(upcoming_24h),
        "in_window": len(in_window),
        "t6h_new": len(t6h_new),
        "t2h_confirmed": len(t2h_confirmed),
        "t2h_cancelled": len(t2h_cancelled),
        "t45m_decisions": len(t45m_decisions),
        "raw_packet": raw_info,
        "notifications": notifications,
    }


def _settle_unit_pnl(pk: dict[str, Any], odds: float, hg: int, ag: int) -> tuple[str, float]:
    mkt, side = pk["market"], pk["side"]
    if mkt == "HAD":
        won = (side == "H" and hg > ag) or (side == "D" and hg == ag) or (side == "A" and ag > hg)
        return ("✅ 全贏", round(odds - 1.0, 2)) if won else ("❌ 全輸", -1.0)
    if mkt == "HDC":
        lv = float(pk["line"])
        diff = (hg - ag + lv) if side == "H" else (ag - hg - lv)
        if diff >= 0.5:
            return "✅ 全贏", round(odds - 1.0, 2)
        if abs(diff - 0.25) < 1e-6:
            return "✅ 贏半", round((odds - 1.0) * 0.5, 2)
        if abs(diff) < 1e-6:
            return "➖ 走盤", 0.0
        if abs(diff + 0.25) < 1e-6:
            return "⚠️ 輸半", -0.5
        return "❌ 全輸", -1.0
    if mkt == "HIL":
        lv = float(pk["line"])
        tot = hg + ag
        diff = (tot - lv) if side == "Over" else (lv - tot)
        if diff >= 0.5:
            return "✅ 全贏", round(odds - 1.0, 2)
        if abs(diff - 0.25) < 1e-6:
            return "✅ 贏半", round((odds - 1.0) * 0.5, 2)
        if abs(diff) < 1e-6:
            return "➖ 走盤", 0.0
        if abs(diff + 0.25) < 1e-6:
            return "⚠️ 輸半", -0.5
        return "❌ 全輸", -1.0
    return "❓ 未知", 0.0


def _verify_process_honestly(pk: dict[str, Any], pnl: float, box: dict[str, Any]) -> str:
    try:
        hs = int(box.get("home_shots") or 0)
        as_ = int(box.get("away_shots") or 0)
        hsot = int(box.get("home_sot") or 0)
        asot = int(box.get("away_sot") or 0)
    except (TypeError, ValueError):
        return "（官方暫缺射門統計）"

    stat_str = f"控球 {box.get('home_poss','?')}%–{box.get('away_poss','?')}%｜射門 {hs}({hsot}中) vs {as_}({asot}中)"
    tot_sot = hsot + asot
    mkt, side = pk["market"], pk["side"]

    if mkt == "HIL" and side == "Under":
        if pnl > 0:
            tag = "✅ 過程高度吻合" if tot_sot <= 8 else "⚠️ 誠實評估：勝出但帶門將運氣（中目標偏多）"
        else:
            tag = "❌ 節奏失控／攻門開放"
    elif mkt == "HIL" and side == "Over":
        if pnl > 0:
            tag = "✅ 過程高度吻合" if tot_sot >= 9 else "⚠️ 射門效率偏高帶運"
        else:
            tag = "❌ 攻勢比預期悶"
    else:
        backed_sot = hsot if side == "H" else asot
        opp_sot = asot if side == "H" else hsot
        if pnl > 0:
            tag = "✅ 真實力壓制吻合" if backed_sot >= opp_sot else "⚠️ 誠實評估：贏波但場面受壓帶運"
        else:
            tag = "⚠️ 場面佔優但防線／把握力失守" if backed_sot >= opp_sot else "❌ 過程與結果均不符，需檢討"
    return f"{tag}（{stat_str}）"


def settle_stage_tracker(
    state: dict[str, Any],
    now_utc: datetime | None = None,
    stage_ledger_path: Any = STAGE_LEDGER_PATH,
    fetch_box_fn: Any = fetch_official_boxscore,
    box_cache: dict[str, dict[str, Any] | None] | None = None,
) -> list[dict[str, Any]]:
    """完場後為所有曾於 EARLY / T6H / T2H / T45M 觸發買入之場次（即使後期被 CANCEL）全階段獨立核銷。"""
    now_dt = now_utc or _now_utc()
    tracker = state.get("stage_tracker") or {}
    cache = box_cache if box_cache is not None else {}

    existing_fids: set[str] = set()
    if stage_ledger_path.exists():
        for line in stage_ledger_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("fid"):
                    existing_fids.add(str(rec["fid"]))
            except Exception:
                continue

    stage_settled: list[dict[str, Any]] = []
    for fid, entry in list(tracker.items()):
        if entry.get("settled"):
            continue
        stages = entry.get("stages") or {}
        if not any(s.get("action") == "BUY" for s in stages.values()):
            continue
        ko = _parse_iso(entry.get("kickOffTime", ""))
        if not ko or now_dt < ko + timedelta(minutes=110):
            continue

        if fid in existing_fids:
            entry["settled"] = True
            continue

        if fid not in cache:
            cache[fid] = fetch_box_fn(
                entry.get("espn_slug") or "",
                entry.get("home_en") or "",
                entry.get("away_en") or "",
                entry.get("kickOffTime") or "",
            )
        box = cache[fid]
        if not box:
            continue

        hg, ag = int(box["home_goals"]), int(box["away_goals"])
        settled_stages: dict[str, dict[str, Any]] = {}
        ref_buy_stage: dict[str, Any] | None = None

        for sk in STAGE_KEYS:
            if sk not in stages:
                continue
            st_snap = dict(stages[sk])
            act = st_snap.get("action")
            if act == "BUY" and st_snap.get("market") and st_snap.get("odds") is not None:
                res_tag, pnl = _settle_unit_pnl(st_snap, float(st_snap["odds"]), hg, ag)
                st_snap["result"] = res_tag
                st_snap["pnl_u"] = pnl
                close_o = st_snap.get("closing_odds")
                if close_o is None and "T45M" in stages and stages["T45M"].get("odds") is not None:
                    close_o = stages["T45M"].get("odds")
                if close_o is not None:
                    st_snap["closing_odds"] = round(float(close_o), 2)
                    st_snap["clv_pct"] = compute_clv_pct(st_snap.get("odds"), close_o)
                ref_buy_stage = st_snap
            elif act == "CANCEL" and st_snap.get("market") and st_snap.get("odds") is not None:
                av_res, av_pnl = _settle_unit_pnl(st_snap, float(st_snap["odds"]), hg, ag)
                st_snap["result"] = "⏭️ 取消"
                st_snap["pnl_u"] = 0.0
                st_snap["avoided_result"] = av_res
                st_snap["avoided_pnl_u"] = av_pnl
            elif act == "MISSED":
                st_snap["result"] = "⏱️ 錯過窗口"
                st_snap["pnl_u"] = 0.0
            else:
                st_snap["result"] = "➖ 略過"
                st_snap["pnl_u"] = 0.0
            settled_stages[sk] = st_snap

        if ref_buy_stage is not None:
            proc_txt = _verify_process_honestly(ref_buy_stage, float(ref_buy_stage.get("pnl_u", 0.0)), box)
        else:
            proc_txt = "（無買入階段）"

        ko_date_hkt = ko.astimezone(HKT).strftime("%Y-%m-%d")
        row = {
            "fid": fid,
            "ko_hkt": entry.get("ko_hkt") or _fmt_hkt(entry.get("kickOffTime", "")),
            "date": ko_date_hkt,
            "league": entry.get("league") or "",
            "league_zh": entry.get("league_zh") or entry.get("league") or "",
            "match": f"{entry.get('home_ch','')} v {entry.get('away_ch','')}",
            "score": f"{hg}-{ag}",
            "final_status": entry.get("final_status") or "TRACKING",
            "final_reason": entry.get("final_reason") or "",
            "process_audit": proc_txt,
            "settled_utc": now_dt.isoformat(),
            "stages": settled_stages,
        }

        stage_ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with stage_ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

        entry["settled"] = True
        entry["settlement_score"] = f"{hg}-{ag}"
        stage_settled.append(row)

    return stage_settled


def run_settle(state: dict[str, Any], dry_run: bool = False) -> list[dict[str, Any]]:
    now_utc = _now_utc()
    active = state.get("active_picks") or {}
    settled_rows: list[dict[str, Any]] = []
    box_cache: dict[str, dict[str, Any] | None] = {}

    for fid, item in list(active.items()):
        if item.get("status") != "GO":
            continue
        ko = _parse_iso(item.get("kickOffTime", ""))
        if not ko or now_utc < ko + timedelta(minutes=110):
            continue
        box = fetch_official_boxscore(
            item.get("espn_slug") or "",
            item["home_en"],
            item["away_en"],
            item["kickOffTime"],
        )
        box_cache[fid] = box
        if not box:
            continue

        odds = float(item.get("final_odds") or item["pick"]["odds"])
        close_odds = float(item.get("closing_odds") or odds)
        clv_pct = compute_clv_pct(odds, close_odds)
        res_tag, pnl = _settle_unit_pnl(item["pick"], odds, box["home_goals"], box["away_goals"])
        stake_u = float(item.get("stake_u") or 1.0)
        weighted_pnl = round(pnl * stake_u, 2)
        proc_txt = _verify_process_honestly(item["pick"], pnl, box)

        item["status"] = "SETTLED"
        item["settlement"] = {
            "score": f"{box['home_goals']}-{box['away_goals']}",
            "result": res_tag,
            "pnl_u": pnl,
            "stake_u": stake_u,
            "weighted_pnl_u": weighted_pnl,
            "closing_odds": round(close_odds, 2),
            "clv_pct": clv_pct,
            "process_audit": proc_txt,
            "boxscore": box,
            "settled_utc": now_utc.isoformat(),
        }

        LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
        ko_date_hkt = ko.astimezone(HKT).strftime("%Y-%m-%d") if ko else _now_hkt().strftime("%Y-%m-%d")
        with LEDGER_PATH.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "fid": fid,
                        "ko_hkt": item["ko_hkt"],
                        "date": ko_date_hkt,
                        "league": item["league"],
                        "league_zh": item.get("league_zh") or item["league"],
                        "match": f"{item['home_ch']} v {item['away_ch']}",
                        "pick": item["pick"]["label"],
                        "odds_history": item.get("odds_history"),
                        "final_odds": odds,
                        "closing_odds": round(close_odds, 2),
                        "clv_pct": clv_pct,
                        "score": f"{box['home_goals']}-{box['away_goals']}",
                        "result": res_tag,
                        "pnl_u": pnl,
                        "stake_u": stake_u,
                        "weighted_pnl_u": weighted_pnl,
                        "era": "strict_v30",
                        "process_audit": proc_txt,
                        "settled_utc": now_utc.isoformat(),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
        settled_rows.append(item)

    # 同步結算全部 4 時間段追蹤場次（包含早期話入但臨場 CANCEL 嘅場！）
    stage_settled = settle_stage_tracker(state, now_utc=now_utc, box_cache=box_cache)
    # 同步全量核銷 10 大聯賽雙向學習帳本（Model RPS vs Power-Devig Market RPS ＋ 12 閘口避雷/走寶）
    settle_learning_ledger(now_utc=now_utc, box_cache=box_cache)
    go_fids = {r["fid"] for r in settled_rows}
    early_only_settled = [r for r in stage_settled if r["fid"] not in go_fids]

    if settled_rows or early_only_settled:
        tot_pnl = sum(r["settlement"]["pnl_u"] for r in settled_rows)
        lines = [
            f"📊 <b>Argon v5.0 自動完場覆盤＋全時間段核銷（{_now_hkt().strftime('%m/%d %H:%M')} HKT）</b>",
        ]
        if settled_rows:
            lines.append(f"臨場 GO 核銷 <b>{len(settled_rows)}</b> 場｜平注淨盈虧：<b>{tot_pnl:+.2f}u</b>")
            lines.append("")
            for r in settled_rows:
                st = r["settlement"]
                clv_s = f"｜CLV {st['clv_pct']:+.1f}%" if st.get("clv_pct") is not None else ""
                lines.append(
                    f"• 【{r['league_zh']}】<b>{r['home_ch']} {st['score']} {r['away_ch']}</b>\n"
                    f"  推介：{r['pick']['label']} @ {r['final_odds']:.2f} → <b>{st['result']} ({st['pnl_u']:+.2f}u{clv_s})</b>\n"
                    f"  🔍 {st['process_audit']}"
                )
        if early_only_settled:
            if settled_rows:
                lines.append("")
            lines.append(f"⏱ <b>早段追蹤／後期撤回場次賽果回報（{len(early_only_settled)} 場）</b>")
            stage_zh = {"EARLY": "早盤>6h", "T6H": "T-6h", "T2H": "T-2h", "T45M": "T-45m"}
            for sr in early_only_settled:
                st_bits: list[str] = []
                for sk in STAGE_KEYS:
                    sd = (sr.get("stages") or {}).get(sk)
                    if not sd:
                        continue
                    if sd.get("action") == "BUY":
                        st_bits.append(f"{stage_zh[sk]}:{sd['result']}({sd['pnl_u']:+.2f}u)")
                    elif sd.get("action") == "CANCEL":
                        st_bits.append(f"{stage_zh[sk]}:撤回")
                    elif sd.get("action") == "MISSED":
                        st_bits.append(f"{stage_zh[sk]}:錯過窗口")
                lines.append(
                    f"• 【{sr['league_zh']}】<b>{sr['match']} ({sr['score']})</b>\n"
                    f"  各時段：{' ｜ '.join(st_bits)}\n"
                    f"  🔍 {sr['process_audit']}"
                )
        subj = f"[Argon v5.0][完場覆盤] GO {len(settled_rows)} 場 ({tot_pnl:+.2f}u) / 早段追蹤 {len(early_only_settled)} 場"
        _notify_all(subj, "\n".join(lines), dry_run=dry_run)

    return settled_rows


def _filter_visible_active(active: dict[str, Any], now_utc: datetime) -> list[dict[str, Any]]:
    """過濾已開波超過 3 小時且完結／取消的舊場，讓看板只保留活躍與剛完場賽事。"""
    cutoff = now_utc - timedelta(hours=3)
    kept: list[dict[str, Any]] = []
    for item in active.values():
        ko_dt = _parse_iso(item.get("kickOffTime", ""))
        st = item.get("status", "PENDING")
        if ko_dt and ko_dt < cutoff and st in ("CANCEL", "MISSED", "SETTLED"):
            continue
        kept.append(item)
    kept.sort(key=lambda x: x.get("kickOffTime", ""))
    return kept


def _write_latest_markdown(state: dict[str, Any]) -> None:
    now_utc = _now_utc()
    now_hkt = now_utc.astimezone(HKT).strftime("%Y-%m-%d %H:%M HKT")
    visible_active = _filter_visible_active(state.get("active_picks") or {}, now_utc)
    active_fids = {item.get("fid") for item in visible_active}
    previews = [
        p for p in _prune_expired_traps(state.get("upcoming_preview") or [], now_utc)
        if p.get("fid") not in active_fids
    ]
    xg_radar = _prune_expired_traps(state.get("xg_radar") or [], now_utc)
    traps = _prune_expired_traps(state.get("recent_traps") or [], now_utc)
    radar = _prune_expired_traps(state.get("upcoming_radar") or [], now_utc)

    test_issue_url = (
        "https://github.com/cuckoodown911-cmd/argon-football-v2/issues/new"
        "?title=%5BTEST%5D+%E7%AB%8B%E5%8D%B3%E6%B8%AC%E8%A9%A6+Argon+v5.0+%E6%8E%83%E6%8F%8F%E4%B8%A6%E7%99%BC%E9%80%81+Telegram+%E5%90%8C+Muse"
        "&body=%E7%9B%B4%E6%8E%A5%E6%92%B3%E4%B8%8B%E9%9D%A2%E7%B6%A0%E8%89%B2%E3%80%8CCreate%E3%80%8D%E6%88%96%E3%80%8CSubmit+new+issue%E3%80%8D%E6%8E%A3%E5%8D%B3%E5%8F%AF%EF%BC%88%E4%B8%8D%E5%BF%85%E6%94%B9%E4%BB%BB%E4%BD%95%E5%AD%97%EF%BC%89%E3%80%82%E9%9B%B2%E7%AB%AF%E6%9C%83%E6%96%BC+15+%E7%A7%92%E5%85%A7%E9%87%8D%E8%B7%91+v5.0+%E6%8E%83%E6%8F%8F%E3%80%81%E7%99%BC%E9%80%81%E6%B8%AC%E8%A9%A6%E9%80%9A%E7%9F%A5%E5%8E%BB+Telegram+%E5%90%8C+Muse%EF%BC%8C%E5%AE%8C%E6%88%90%E5%BE%8C%E6%9C%83%E8%87%AA%E5%8B%95%E5%9B%9E%E8%A6%86%E4%B8%A6%E9%97%9C%E9%96%89%E6%AD%A4%E6%B8%AC%E8%A9%A6%E5%96%AE%E3%80%82"
    )
    actions_url = "https://github.com/cuckoodown911-cmd/argon-football-v2/actions/workflows/autopilot_247.yml"

    lines = [
        "# Argon v5.0 四層情報・全球尖端盤共振與雙向自學看板",
        "",
        (
            f"[![TEST v5.0 一鍵掃描＋推送 Telegram & Muse](https://img.shields.io/badge/TEST_v5.0-Run_Scan_%2B_Push_Telegram_%26_Muse-16a34a?style=for-the-badge)]({test_issue_url}) "
            "[![雙向自學與錯題本](https://img.shields.io/badge/Learning_%26_Error_Book-v5.0_Dual_Loop-9333ea?style=for-the-badge)](./learning_report.md) "
            "[![戰績與 CLV 圖表](https://img.shields.io/badge/Results_%26_CLV-Charts-0284c7?style=for-the-badge)](./results.md) "
            "[![盲測原始資料包](https://img.shields.io/badge/Blind_Raw_Packet-42h_5_Groups-4f46e5?style=for-the-badge)](./daily_raw_packet.md) "
            f"[![GitHub Actions 手動跑](https://img.shields.io/badge/GitHub_Actions-Workflow-334155?style=for-the-badge)]({actions_url})"
        ),
        "",
        "> 💡 **一鍵即測用法（免識 GitHub）**：撳上面綠色 **「TEST v5.0｜RUN SCAN + PUSH TELEGRAM & MUSE」** 掣 → 跳去預填好嘅頁面直接撳綠色 **Create** 掣（唔使改任何字）→ 約 15 秒內雲端會重跑 v5.0、推送測試快報去 **Telegram 同 Muse**、刷新看板並自動關閉測試單。",
        "> 🛑 **鐵律**：`[CANCEL]` 永遠只代表 **0 注空倉觀望，嚴禁反手買對家**！",
        "",
        f"- 最後巡邏：`{now_hkt}`（鎖定 **10 大 HxG 主戰場：8 歐洲夜波＋☀️2 亞太晏晝波**｜`全階段第二層球員情報＋全球尖端盤後驗共振 → T-2h 接飛刀攔截 → T-45m 22人官方正選重算＆雙後衛硬紅線 → FT + CLV`）",
        "- 🧠 雙向閉環自學與錯題本（含 4 聯賽擴容測試區）：[learning_report.md](./learning_report.md) ｜ 📊 實戰戰績與 CLV：[results.md](./results.md) ｜ 📦 42h 盲測原始包：[daily_raw_packet.md](./daily_raw_packet.md)",
        f"- 未來 24 小時 10 大主戰場賽程：**{len(radar)} 場**（比甲／德乙／蘇超／土超正於 🧪 擴容測試區靜默紙面追蹤，絕不進入主區落注；其餘聯賽降級純觀察）",
        "",
        "## 🎯 主區：低抽水後驗價值盤追蹤（1.78–2.25｜亞洲盤優先｜已進入 T-6h / T-2h / T-45m / FT）",
    ]
    if not visible_active:
        lines.append("- 目前暫無已進入覆核窗口並通過零無謂風險閘口之主戰場活躍場次（已完場／取消場次均已自動歸檔至 [results.md](./results.md)）。")
    else:
        for item in visible_active:
            pk = item["pick"]
            st = item.get("status", "PENDING")
            traj = format_odds_trajectory(item.get("odds_history") or [])
            sim_line = _format_sim_line(item.get("sim_summary"))
            s_badge = item.get("stake_badge") or "⭐ B級標準 1.0u"
            lines.append(
                f"- **[{st}]** `{item['ko_hkt']}` 【{item['league_zh']}】{item['home_ch']} v {item['away_ch']} — "
                f"**{pk['label']}**（`{traj}`｜EV {pk['ev_pct']:+.1f}%｜{s_badge}）"
                + (f" ｜ {item.get('final_reason','')}" if item.get("final_reason") else "")
            )
            if sim_line:
                lines.append(f"  - {sim_line}")

    if previews:
        lines.extend(["", "## 👀 主區早盤重點候選（10 大聯賽自動倒數中）"])
        for p in sorted(previews, key=lambda x: x.get("kickOffTime", "")):
            pk = p["pick"]
            sim_line = _format_sim_line(p.get("sim_summary"))
            s_info = compute_stake_tier(pk, str(p.get("league") or ""), drift=0.0)
            lines.append(
                f"- 🔎 `{p['ko_hkt']}` 【{p['league_zh']}】**{p['match_zh']}** — "
                f"**{pk['label']} @ {pk['odds']:.2f}**（勝率 {pk['eff_p']*100:.0f}%｜EV {pk['ev_pct']:+.1f}%｜{s_info['badge']}｜"
                f"預計 `{p.get('t6_hkt', '-')}` 起進入 T-6h 自動覆核）"
            )
            if sim_line:
                lines.append(f"  - {sim_line}")

    lines.extend(
        [
            "",
            "## 💎 獨立副區：xG 背離錯價雷達（欠運反彈 1.85–3.20 ／ 假熱門 1.35–2.10｜防線漏水硬紅線優先）",
        ]
    )
    if xg_radar:
        rebounds = [x for x in xg_radar if x.get("kind") == "REBOUND"]
        overfavs = [x for x in xg_radar if x.get("kind") == "OVERPERFORM_FAV"]
        for x in sorted(rebounds, key=lambda r: r.get("kickOffTime", "")):
            lines.append(f"- 📈 **[欠運反彈觀察]** `{x['ko_hkt']}` 【{x['league_zh']}】{x['match_zh']} — {x['summary']}")
        for x in sorted(overfavs, key=lambda r: r.get("kickOffTime", "")):
            lines.append(f"- ⚠️ **[靠運假熱門]** `{x['ko_hkt']}` 【{x['league_zh']}】{x['match_zh']} — {x['summary']}")
    else:
        lines.append("- 未來 24 小時 10 大主戰場暫無顯著近 6 場真實／射門 HxG 運氣背離信號。")

    lines.extend(["", "## 🛡️ 未來 24 小時焦點熱門自動排雷區（抽水過重／歐戰疲勞）"])
    if traps:
        for t in sorted(traps, key=lambda x: x.get("kickOffTime", "")):
            lines.append(f"- 🚨 `{t['ko_hkt']}` 【{t['league_zh']}】{t['match_zh']}：勿追 {t['fav_zh']}（{t['reason']}）")
    else:
        lines.append("- 未來 24 小時暫無高危抽水／歐戰疲勞熱門警報。")

    if radar:
        lines.extend(
            [
                "",
                "## 📅 未來 24 小時 10 大主戰場已掃描賽程表",
                "| 開波 (HKT) | 聯賽 | 對賽 | 馬會主客和 | 自動重算進度 |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for r in radar:
            badge = "👀 " if r.get("has_preview") else ("🚨 " if r.get("has_trap") else "")
            lines.append(
                f"| `{r['ko_hkt']}` | {r['league_zh']} | {badge}{r['match_zh']} | `{r['had']}` | {r['stage_note']} |"
            )

    md = "\n".join(lines) + "\n"
    LATEST_MD_PATH.parent.mkdir(parents=True, exist_ok=True)
    LATEST_MD_PATH.write_text(md, encoding="utf-8")

    gh_sum = os.environ.get("GITHUB_STEP_SUMMARY")
    if gh_sum:
        try:
            with open(gh_sum, "a", encoding="utf-8") as f:
                f.write(md)
        except Exception:
            pass


def main() -> None:
    socket.setdefaulttimeout(20.0)
    parser = argparse.ArgumentParser(description="Argon Football v5.0 Four-Layer Intelligence & Sharp Market Posterior Autopilot")
    parser.add_argument("--mode", choices=["auto", "scan", "precheck", "settle"], default="auto")
    parser.add_argument("--dry-run", action="store_true", help="Do not send Telegram messages, print summary only")
    parser.add_argument("--force-notify", action="store_true", help="Force sending a 24h overview heartbeat immediately")
    parser.add_argument(
        "--min-gap-minutes",
        type=float,
        default=0.0,
        help="Skip patrol if last successful run was less than N minutes ago (used by peak-hour backup workflow)",
    )
    args = parser.parse_args()

    state = _load_state()
    if args.min_gap_minutes > 0.0 and not args.force_notify:
        last_dt = _parse_iso(str(state.get("last_run_utc") or ""))
        if last_dt is not None:
            gap_mins = (_now_utc() - last_dt).total_seconds() / 60.0
            if gap_mins < args.min_gap_minutes:
                print(
                    f"[SKIP] Last patrol ran {gap_mins:.1f}m ago (< {args.min_gap_minutes:.1f}m threshold) "
                    "— primary schedule healthy, skipping backup run."
                )
                return

    try:
        settled = run_settle(state, dry_run=args.dry_run)
        print(f"[SETTLE] settled={len(settled)}")
    except Exception as exc:
        print(f"[WARN] run_settle failed transiently: {type(exc).__name__}: {exc}")

    skipped_transient = False
    if args.mode in ("auto", "scan", "precheck"):
        res = run_multistage_pipeline(
            state,
            dry_run=args.dry_run,
            force_heartbeat=bool(args.force_notify or args.mode == "scan"),
        )
        skipped_transient = bool(res.get("skipped_transient"))
        print(
            f"[PIPELINE] upcoming_24h={res['upcoming_24h']} in_window={res['in_window']} "
            f"t6h_new={res['t6h_new']} t2h_ok={res['t2h_confirmed']} t2h_cancel={res['t2h_cancelled']} "
            f"t45m={res['t45m_decisions']} skipped_transient={skipped_transient} "
            f"alerts={[(n['stage'], n['res'].get('sent')) for n in res['notifications']]}"
        )
        if args.dry_run:
            for n in res["notifications"]:
                print(f"\n--- DRY RUN [{n['stage']}] ---\n{n['message']}")

    _save_state(state)
    if not skipped_transient:
        _write_latest_markdown(state)

    try:
        chart_info = generate_results_artifacts()
    except Exception as exc:
        print(f"[WARN] generate_results_artifacts failed transiently: {type(exc).__name__}: {exc}")
        chart_info = {"total": 0, "all_stats": {"net_u": 0.0}, "strict_stats": {"net_u": 0.0}}

    try:
        learn_info = generate_learning_artifacts()
    except Exception as exc:
        print(f"[WARN] generate_learning_artifacts failed transiently: {type(exc).__name__}: {exc}")
        learn_info = {"diagnostics": {"total_logged": 0, "settled_n": 0, "avg_model_rps": None, "avg_market_rps": None}}

    ld = learn_info["diagnostics"]
    print(
        f"[RESULTS] total={chart_info['total']} all_net={chart_info['all_stats']['net_u']:+.2f}u "
        f"strict_net={chart_info['strict_stats']['net_u']:+.2f}u | "
        f"[LEARNING] logged={ld['total_logged']} settled={ld['settled_n']} rps={ld['avg_model_rps']} mkt={ld['avg_market_rps']}"
    )


if __name__ == "__main__":
    main()
