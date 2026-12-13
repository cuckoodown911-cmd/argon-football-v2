"""Argon Football v2.7 — 24/7 全自動無人值守掃描、臨場 45 分鐘正選安檢、完場過程驗屍與 Telegram 推送引擎。

設計原則（永久執行）：
1. 100% 賠率盲測純足球評分；馬會賠率只於最後一步計 EV 及走水審計。
2. 寧缺勿濫・零無謂風險：
   - 嚴禁弱隊博冷、嚴禁作客深盤（<= -1.25）、嚴禁英冠/英甲乙低水直勝（< 1.80）。
   - 漏水防線閘口：主/客場均失 >= 1.60 球熱門禁推讓球／直勝。
   - 近況對齊閘口：近 4 輪聯賽 0 勝熱門禁推；大細波必與今季實戰入球走勢吻合。
   - 歐戰／亞冠近 4 日雙賽疲勞自動偵測。
3. 臨場 T-45 分鐘自動安檢：
   - 自動比對 ESPN 官方 11 人正選 vs 過去 5 場常規主力：換後備門將或主力缺陣 >= 3 人立即 CANCEL！
   - 自動比對馬會即時賠率 vs 候選初盤：臨場異常走水 >= +0.10 或 EV 轉負立即 CANCEL！
4. 完場自動抓取 ESPN 官方比分與射門／中目標／控球統計，誠實標註「過程吻合」或「帶運」。
"""

from __future__ import annotations

import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from football_v2 import DATA_DIR, ROOT_DIR, load_leagues_config
from football_v2.evolution import load_model_params
from football_v2.hkjc_live import fetch_hkjc_live_matches, parse_hkjc_line
from football_v2.ingestion import MatchRecord, load_merged_league_history
from football_v2.lineup_guard import (
    detect_midweek_continental_fatigue,
    fetch_official_boxscore,
    inspect_prematch_lineups,
)
from football_v2.predictor import predict_match_pure_football
from football_v2.ratings import fit_league_ratings
from football_v2.team_names import canonical_team_id
from football_v2.telegram_notify import send_telegram_message

HKT = timezone(timedelta(hours=8))
STATE_PATH = DATA_DIR / "autopilot_state.json"
LEDGER_PATH = DATA_DIR / "autopilot_ledger.jsonl"
LATEST_MD_PATH = ROOT_DIR / "docs" / "autopilot_latest.md"

ESPN_ONLY_LEAGUES = frozenset({"ALEAGUE", "SAUDI", "LEAGUE1", "LEAGUE2", "UCL", "UEL", "UECL", "ACL"})
EFL_NO_SHORT_FAV = frozenset({"CHAMPIONSHIP", "LEAGUE1", "LEAGUE2"})
CALENDAR_YEAR_LEAGUES = frozenset({"NORWAY", "SWEDEN", "FINLAND", "MLS", "BRASILEIRAO"})
MARQUEE_LEAGUES = frozenset({"EPL", "SERIEA", "LALIGA", "BUNDESLIGA", "LIGUE1", "UCL", "UEL", "JLEAGUE"})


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


def _load_state() -> dict[str, Any]:
    if STATE_PATH.exists():
        try:
            return json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "schema_version": "2.7.0",
        "last_scan_utc": None,
        "last_scan_slot": None,
        "last_scan_sig": None,
        "active_picks": {},
        "recent_traps": [],
    }


def _save_state(state: dict[str, Any]) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def _dedup_matches(matches: list[MatchRecord]) -> list[MatchRecord]:
    """去除 football-data 與 ESPN 重疊的重複比賽紀錄。"""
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
    """高準確度隊名對映（優先選用有效樣本 eff 更高的正規球隊 ID）。"""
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


def _season_splits(
    clean_matches: list[MatchRecord],
    team: str,
    since_date: str,
) -> dict[str, Any]:
    """計算球隊今季真實總戰績、主/客場均入失球與近 5 場走勢（防模型受舊季拖累）。"""
    cur = [m for m in clean_matches if m.match_date >= since_date]
    all_g = [m for m in cur if m.home_team == team or m.away_team == team]
    home_g = [m for m in cur if m.home_team == team]
    away_g = [m for m in cur if m.away_team == team]

    def _agg(arr: list[MatchRecord]) -> dict[str, Any]:
        if not arr:
            return {"gp": 0, "gf_avg": 0.0, "ga_avg": 0.0, "tot_avg": 0.0, "u25_rate": 0.5, "o25_rate": 0.5, "wins": 0}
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


def _evaluate_pick_options(
    m: dict[str, Any],
    pred: Any,
    h_split: dict[str, Any],
    a_split: dict[str, Any],
    h_fatigue: str | None,
    a_fatigue: str | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """嚴格執行永久「寧缺勿濫・零無謂風險」閘口，回傳 (最佳候選盤口或None, 高危熱門排雷警示或None)。"""
    lg = m["league"]
    pools = m.get("pools") or {}
    had_combs = (pools.get("HAD") or [{}])[0].get("combs") or {}

    # 1. 檢查是否屬於「焦點熱門抽水／疲勞大伏」以便寫入排雷區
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
                        "ko_hkt": _fmt_hkt(m["kickOffTime"]),
                        "league_zh": m["league_zh"],
                        "match_zh": f"{m['home_ch']} v {m['away_ch']}",
                        "fav_zh": f"{team_zh} @ {o:.2f}",
                        "reason": "＋".join(reasons),
                    }
                    break

    # 2. 北歐／年曆制聯賽尾輪煞科（GP >= 29）自動跳過（防刷波失真）
    if lg in CALENDAR_YEAR_LEAGUES and (h_split["all"]["gp"] >= 29 or a_split["all"]["gp"] >= 29):
        return None, trap_note

    candidates: list[dict[str, Any]] = []

    # === A. 審查主客和 HAD（嚴禁弱隊博冷、嚴禁漏水防線、嚴禁4輪0勝、嚴禁周中歐戰疲勞強隊）===
    for side, prob, team_zh, team_split, opp_split, venue_key, fat in [
        ("H", pred.prob_home_win, m["home_ch"], h_split, a_split, "home", h_fatigue),
        ("A", pred.prob_away_win, m["away_ch"], a_split, h_split, "away", a_fatigue),
    ]:
        o = had_combs.get(side)
        if not o or o < 1.50 or prob < 0.50:
            continue
        if lg in EFL_NO_SHORT_FAV and o < 1.80:
            continue
        ev_pct = (prob * o - 1.0) * 100.0
        if ev_pct < 5.0:
            continue
        # 漏水防線閘口（場均失 >= 1.60 禁買直勝）
        v_stat = team_split[venue_key]
        if v_stat["gp"] >= 5 and v_stat["ga_avg"] >= 1.60:
            continue
        if team_split["l5_gp"] >= 4 and (team_split["l4_wins"] == 0 or team_split["l5_ga_avg"] >= 1.80):
            continue
        if fat:
            continue
        candidates.append(
            {
                "market": "HAD",
                "side": side,
                "cond": "0.0",
                "line": 0.0,
                "label": f"{team_zh}{'主勝' if side == 'H' else '客勝'}",
                "odds": round(o, 2),
                "eff_p": round(prob, 4),
                "ev_pct": round(ev_pct, 1),
                "score": ev_pct + prob * 20.0,
                "backed_side": side,
                "rationale": f"模型勝率 {prob*100:.0f}%，今季{'主場' if side=='H' else '作客'}場均失僅 {v_stat['ga_avg']:.2f} 球（近4輪{team_split['l4_wins']}勝）",
            }
        )

    # === B. 審查讓球 HDC（嚴禁作客深盤 <= -1.25、嚴禁弱隊受讓博冷、嚴禁漏水防線）===
    for ln in pools.get("HDC") or []:
        cond = ln.get("cond") or ""
        lv = parse_hkjc_line(cond)
        if lv is None:
            continue
        row = pred.ah_home_fair_table.get(f"{lv:+g}")
        if not row:
            continue
        for side, team_zh, p_win, team_split, venue_key, fat in [
            ("H", m["home_ch"], pred.prob_home_win, h_split, "home", h_fatigue),
            ("A", m["away_ch"], pred.prob_away_win, a_split, "away", a_fatigue),
        ]:
            o = (ln.get("combs") or {}).get(side)
            if not o or o < 1.55:
                continue
            # 嚴禁弱隊博冷：所支持一方必屬模型優勢方（p_win >= 0.48）
            if p_win < 0.48:
                continue
            # 換算該隊自己承受的讓球盤口（負數=讓波，正數=受讓）
            own_line = lv if side == "H" else -lv
            if side == "A" and own_line <= -1.25:
                continue  # 棄作客深讓
            if own_line > 0.0:
                continue  # 零無謂風險：不推受讓弱方
            if lg in EFL_NO_SHORT_FAV and o < 1.80:
                continue
            if side == "H":
                ev_pct = (row["p_win"] * (o - 1) + row["p_half_win"] * (o - 1) * 0.5 - row["p_half_loss"] * 0.5 - row["p_loss"]) * 100.0
                ep = row["effective_home_prob"]
            else:
                ev_pct = (row["p_loss"] * (o - 1) + row["p_half_loss"] * (o - 1) * 0.5 - row["p_half_win"] * 0.5 - row["p_win"]) * 100.0
                ep = row["effective_away_prob"]
            if ev_pct < 5.0 or ep < 0.56:
                continue
            v_stat = team_split[venue_key]
            if v_stat["gp"] >= 5 and v_stat["ga_avg"] >= 1.60:
                continue
            if team_split["l5_gp"] >= 4 and (team_split["l4_wins"] == 0 or team_split["l5_ga_avg"] >= 1.80):
                continue
            if fat:
                continue
            candidates.append(
                {
                    "market": "HDC",
                    "side": side,
                    "cond": cond,
                    "line": lv,
                    "label": f"{team_zh} 讓球 ({own_line:+g})",
                    "odds": round(o, 2),
                    "eff_p": round(ep, 4),
                    "ev_pct": round(ev_pct, 1),
                    "score": ev_pct + ep * 22.0,
                    "backed_side": side,
                    "rationale": f"模型有效勝率 {ep*100:.0f}%，今季{'主場' if side=='H' else '作客'}場均失 {v_stat['ga_avg']:.2f} 球（防線穩健）",
                }
            )

    # === C. 審查入球大細 HIL（必須與今季實際入球頻率雙向吻合！）===
    for ln in pools.get("HIL") or []:
        cond = ln.get("cond") or ""
        lv = parse_hkjc_line(cond)
        if lv is None:
            continue
        row = pred.ou_fair_table.get(f"{lv:g}")
        if not row:
            continue
        for sc, sn in [("H", "Over"), ("L", "Under")]:
            o = (ln.get("combs") or {}).get(sc)
            if not o or o < 1.48:
                continue
            if sc == "H":
                ev_pct = (row["p_over"] * (o - 1) + row["p_half_over"] * (o - 1) * 0.5 - row["p_half_under"] * 0.5 - row["p_under"]) * 100.0
                ep = row["effective_over_prob"]
            else:
                ev_pct = (row["p_under"] * (o - 1) + row["p_half_under"] * (o - 1) * 0.5 - row["p_half_over"] * 0.5 - row["p_over"]) * 100.0
                ep = row["effective_under_prob"]
            if ev_pct < 3.5 or ep < 0.58:
                continue

            # 今季實戰入球真實度閘口（徹底封殺 Sandefjord / Servette / FC東京大屠殺陷阱！）
            if sn == "Under":
                if h_split["l5_gp"] >= 4 and (h_split["l5_tot_avg"] > lv + 0.75 or h_split["l5_ga_avg"] >= 2.20):
                    continue
                if a_split["l5_gp"] >= 4 and (a_split["l5_tot_avg"] > lv + 0.75 or a_split["l5_ga_avg"] >= 2.20):
                    continue
                # 防止強隊單方面 3-0 / 4-0 屠殺
                if h_split["home"]["gp"] >= 5 and h_split["home"]["blowout_gf3"] >= 2 and lv <= 2.75:
                    continue
                if a_split["away"]["gp"] >= 5 and a_split["away"]["blowout_gf3"] >= 2 and lv <= 2.75:
                    continue
                rat_txt = (
                    f"模型總xG {pred.expected_total_goals:.2f}｜主近5場均{h_split['l5_tot_avg']:.1f}球、客近5場均{a_split['l5_tot_avg']:.1f}球"
                )
            else:
                # Over 閘口：雙方不可處於明顯悶戰潮
                if h_split["l5_gp"] >= 4 and h_split["l5_u25_cnt"] >= 4:
                    continue
                if a_split["l5_gp"] >= 4 and a_split["l5_u25_cnt"] >= 4:
                    continue
                if h_split["l5_gp"] >= 4 and a_split["l5_gp"] >= 4 and (h_split["l5_tot_avg"] + a_split["l5_tot_avg"]) / 2.0 < lv - 0.15:
                    continue
                if h_fatigue and a_fatigue:
                    continue  # 雙方均周中歐戰消耗，不博大波
                rat_txt = (
                    f"模型總xG {pred.expected_total_goals:.2f}｜主近5場均{h_split['l5_tot_avg']:.1f}球、客近5場均{a_split['l5_tot_avg']:.1f}球"
                )

            if h_fatigue or a_fatigue:
                fat_tags = [x for x in [f"主({h_fatigue})" if h_fatigue else "", f"客({a_fatigue})" if a_fatigue else ""] if x]
                rat_txt += f"｜歐戰疲勞:{'/'.join(fat_tags)}"

            # 副線分半盤保護額外加權（如 2.5/3.0 優於純 2.5）
            quarter_bonus = 2.0 if "/" in cond else 0.0
            candidates.append(
                {
                    "market": "HIL",
                    "side": sn,
                    "cond": cond,
                    "line": lv,
                    "label": f"入球{'大' if sn == 'Over' else '細'} {cond} 球",
                    "odds": round(o, 2),
                    "eff_p": round(ep, 4),
                    "ev_pct": round(ev_pct, 1),
                    "score": ev_pct + ep * 24.0 + quarter_bonus,
                    "backed_side": "BOTH",
                    "rationale": rat_txt,
                }
            )

    if not candidates:
        return None, trap_note
    candidates.sort(key=lambda x: x["score"], reverse=True)
    return candidates[0], trap_note


def run_daily_scan(state: dict[str, Any], dry_run: bool = False, force_notify: bool = False) -> dict[str, Any]:
    """全盤掃描未來 24 小時全部馬會賽事，產出精兵候選名單與排雷清單。"""
    now_utc = _now_utc()
    now_hkt = now_utc.astimezone(HKT)
    as_of_str = now_hkt.strftime("%Y-%m-%d")
    window_end = now_utc + timedelta(hours=24)

    leagues_cfg = load_leagues_config()["leagues"]
    params = load_model_params()
    all_hkjc = fetch_hkjc_live_matches()

    # 篩出未來 24 小時內尚未開波、屬支援聯賽的馬會場次
    upcoming: list[dict[str, Any]] = []
    for m in all_hkjc:
        lg = m.get("league")
        if not lg or lg not in leagues_cfg:
            continue
        ko = _parse_iso(m.get("kickOffTime", ""))
        if not ko or ko <= now_utc + timedelta(minutes=15) or ko > window_end:
            continue
        m["league_zh"] = leagues_cfg[lg].get("name_zh") or m["tourn_ch"] or lg
        m["espn_slug"] = leagues_cfg[lg].get("espn_slug") or ""
        upcoming.append(m)

    needed_leagues = sorted({m["league"] for m in upcoming})
    fatigue_map = detect_midweek_continental_fatigue(now_utc)

    # 並行載入所需聯賽歷史並擬合純足球盲測評分
    def _fit_one(lg: str) -> tuple[str, Any, list[MatchRecord]]:
        try:
            hist = load_merged_league_history(lg, include_espn_recent=True, force_refresh=False)
            clean = _dedup_matches(hist)
            rm = fit_league_ratings(
                clean,
                league=lg,
                as_of_date=as_of_str,
                ratings_cfg=params["ratings"],
                current_season="2627",
            )
            return lg, rm, clean
        except Exception:
            return lg, None, []

    models: dict[str, Any] = {}
    histories: dict[str, list[MatchRecord]] = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        for lg, rm, clean in ex.map(_fit_one, needed_leagues):
            if rm is not None:
                models[lg] = rm
                histories[lg] = clean

    shortlist: list[dict[str, Any]] = []
    traps: list[dict[str, Any]] = []

    for m in sorted(upcoming, key=lambda x: x["kickOffTime"]):
        lg = m["league"]
        rm = models.get(lg)
        if not rm:
            continue
        hid = _fuzzy_match_team(m["home_en"], rm.teams)
        aid = _fuzzy_match_team(m["away_en"], rm.teams)
        if not hid or not aid:
            continue
        h_eff = float(getattr(rm.teams[hid], "effective_matches", 0.0))
        a_eff = float(getattr(rm.teams[aid], "effective_matches", 0.0))
        if h_eff < 8.0 or a_eff < 8.0:
            continue

        pred = predict_match_pure_football(
            rating_model=rm,
            home_team=hid,
            away_team=aid,
            match_date=as_of_str,
            sim_cfg=params["simulator"],
            kickoff_utc=m["kickOffTime"],
        )
        since_dt = f"{now_hkt.year}-01-01" if lg in CALENDAR_YEAR_LEAGUES else f"{now_hkt.year if now_hkt.month >= 7 else now_hkt.year - 1}-07-01"
        h_split = _season_splits(histories[lg], hid, since_dt)
        a_split = _season_splits(histories[lg], aid, since_dt)
        h_fat = fatigue_map.get(hid)
        a_fat = fatigue_map.get(aid)

        best_opt, trap_note = _evaluate_pick_options(m, pred, h_split, a_split, h_fat, a_fat)
        if trap_note:
            traps.append(trap_note)
        if best_opt:
            shortlist.append(
                {
                    "fid": m["fid"],
                    "kickOffTime": m["kickOffTime"],
                    "ko_hkt": _fmt_hkt(m["kickOffTime"]),
                    "league": lg,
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
                    "initial_odds": best_opt["odds"],
                    "h_fatigue": h_fat,
                    "a_fatigue": a_fat,
                    "status": "PENDING",
                    "created_utc": now_utc.isoformat(),
                }
            )

    # 寧缺勿濫：24 小時內最多嚴選 Top 4 最高品質候選，按開波排序
    shortlist.sort(key=lambda x: x["pick"]["score"], reverse=True)
    top_picks = sorted(shortlist[:4], key=lambda x: x["kickOffTime"])

    # 合併進 state（保留已被臨場確認 GO/CANCEL 或已完場的場次狀態！）
    active = state.setdefault("active_picks", {})
    for item in top_picks:
        fid = item["fid"]
        if fid in active and active[fid].get("status") in ("GO", "CANCEL", "SETTLED"):
            continue
        if fid in active and active[fid].get("status") == "PENDING":
            # 保留最初鎖定嘅 initial_odds 以便偵測走水
            item["initial_odds"] = active[fid].get("initial_odds", item["initial_odds"])
            item["created_utc"] = active[fid].get("created_utc", item["created_utc"])
        active[fid] = item

    # 清理超過 48 小時前已完結嘅舊場次
    cutoff_old = now_utc - timedelta(hours=48)
    for fid in list(active.keys()):
        ko_dt = _parse_iso(active[fid].get("kickOffTime", ""))
        if ko_dt and ko_dt < cutoff_old and active[fid].get("status") in ("CANCEL", "SETTLED"):
            del active[fid]

    state["recent_traps"] = traps[:6]
    state["last_scan_utc"] = now_utc.isoformat()
    sig = "|".join(f"{x['fid']}:{x['pick']['market']}:{x['pick']['side']}:{x['pick']['cond']}" for x in top_picks)

    # 組裝香港粵語 Telegram 訊息（零誇張字眼）
    lines = [
        f"📡 <b>Argon 24/7 自動全盤掃描（{now_hkt.strftime('%m/%d %H:%M')} HKT）</b>",
        f"已掃描未來 24 小時 <b>{len(upcoming)}</b> 場馬會開盤賽事｜嚴選 <b>{len(top_picks)}</b> 場精兵候選",
        "",
    ]
    if top_picks:
        lines.append("🎯 <b>精兵候選（開波前 ~45 分鐘會自動核對官方 11 人正選再叮你 GO/CANCEL！）</b>")
        for i, item in enumerate(top_picks, 1):
            pk = item["pick"]
            lines.append(
                f"{i}. <code>{item['ko_hkt']}</code> 【{item['league_zh']}】<b>{item['home_ch']} v {item['away_ch']}</b>\n"
                f"   👉 <b>{pk['label']} @ {pk['odds']:.2f}</b>（勝率 {pk['eff_p']*100:.0f}%｜EV {pk['ev_pct']:+.1f}%）\n"
                f"   📌 {pk['rationale']}"
            )
    else:
        lines.append("🛑 <b>未來 24 小時暫無同時過關「正 EV＋近況吻合＋防線穩健」的零無謂風險場次，保持觀望！</b>")

    if traps[:5]:
        lines.append("")
        lines.append("🛡️ <b>焦點熱門自動排雷警示（跳過！）</b>")
        for t in traps[:5]:
            lines.append(f"• <code>{t['ko_hkt']}</code> 【{t['league_zh']}】{t['match_zh']} — 勿追 {t['fav_zh']}（{t['reason']}）")

    msg = "\n".join(lines)
    should_notify = force_notify or (sig != state.get("last_scan_sig") and bool(top_picks))
    notify_res = {"sent": False, "reason": "unchanged_slate"}
    if should_notify:
        notify_res = send_telegram_message(msg, dry_run=dry_run)
        state["last_scan_sig"] = sig

    return {
        "upcoming_count": len(upcoming),
        "shortlisted": len(top_picks),
        "traps": len(traps),
        "notify": notify_res,
        "message": msg,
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


def run_precheck(state: dict[str, Any], dry_run: bool = False) -> list[dict[str, Any]]:
    """開波前 5–80 分鐘自動巡邏：官方 11 人正選對比常規主力＋正選門將檢查＋馬會走水雷達。"""
    now_utc = _now_utc()
    active = state.get("active_picks") or {}
    due_fids: list[tuple[str, float]] = []
    for fid, item in active.items():
        if item.get("status") != "PENDING":
            continue
        ko = _parse_iso(item.get("kickOffTime", ""))
        if not ko:
            continue
        mins = (ko - now_utc).total_seconds() / 60.0
        if 3.0 <= mins <= 80.0:
            due_fids.append((fid, mins))
        elif mins < 3.0:
            # 已經開波而未能取得陣容 -> 標記錯過不重覆檢查
            item["status"] = "CANCEL"
            item["final_reason"] = "開波前未能確認官方陣容，自動跳過"

    if not due_fids:
        return []

    hkjc_by_fid = {m["fid"]: m for m in fetch_hkjc_live_matches()}
    decisions: list[dict[str, Any]] = []

    for fid, mins in due_fids:
        item = active[fid]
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

        # 未出官方 11 人正選且距離開波仍 > 25 分鐘 -> 繼續等下一次 30 分鐘巡邏！
        if not guard.get("lineups_ready") and mins > 25.0:
            # 除非已經出現極端異常走水（>= +0.12），否則等出陣先拍板
            if drift < 0.12:
                continue

        cancel_reasons: list[str] = []
        notes: list[str] = []

        # 1. 馬會臨場異常走水檢查
        if live_odds is None:
            cancel_reasons.append("馬會已封盤／取消該盤口")
        else:
            if drift >= 0.10 or (init_odds > 1.05 and drift / (init_odds - 1.0) >= 0.12):
                cancel_reasons.append(f"臨場異常走水（{init_odds:.2f} → {live_odds:.2f}）")
            if live_ev < -1.0:
                cancel_reasons.append(f"最新賠率已轉負 EV（{live_ev:+.1f}%）")

        # 2. 官方 11 人正選對比過去 5 場常規主力＋正選門將紅線檢查
        if guard.get("lineups_ready"):
            h_rep = guard["home"]
            a_rep = guard["away"]
            backed = pk.get("backed_side", "BOTH")

            if backed in ("H", "BOTH"):
                if h_rep["regular_gk_missing"]:
                    cancel_reasons.append(f"主隊換後備龍門（正選 {h_rep['regular_gk']} 缺陣）")
                if h_rep["missing_count"] >= 3:
                    cancel_reasons.append(f"主隊缺 {h_rep['missing_count']} 名常規主力（{', '.join(h_rep['missing_regulars'][:4])}）")
                else:
                    notes.append(f"主正選穩陣（缺 {h_rep['missing_count']} 主力，龍門 {h_rep['today_gk']}）")

            if backed in ("A", "BOTH"):
                if a_rep["regular_gk_missing"]:
                    cancel_reasons.append(f"客隊換後備龍門（正選 {a_rep['regular_gk']} 缺陣）")
                if a_rep["missing_count"] >= 3:
                    cancel_reasons.append(f"客隊缺 {a_rep['missing_count']} 名常規主力（{', '.join(a_rep['missing_regulars'][:4])}）")
                else:
                    notes.append(f"客正選穩陣（缺 {a_rep['missing_count']} 主力，龍門 {a_rep['today_gk']}）")
        else:
            # 距離開波 <= 25 分鐘仍無 ESPN 正選資料
            espn_inj = guard.get("espn_injuries") or {}
            if len(espn_inj.get("home", [])) >= 3 or len(espn_inj.get("away", [])) >= 3:
                cancel_reasons.append("ESPN 傷停報告顯示單邊缺陣 >= 3 人")
            elif drift >= 0.06:
                cancel_reasons.append(f"無官方名單源且臨場走水（{init_odds:.2f} → {live_odds:.2f}）")
            else:
                notes.append("小聯賽 ESPN 未提供正選陣容，但馬會盤口企穩無異動")

        verdict = "CANCEL" if cancel_reasons else "GO"
        item["status"] = verdict
        item["final_odds"] = live_odds or init_odds
        item["final_ev"] = live_ev
        item["checked_utc"] = now_utc.isoformat()
        item["lineup_report"] = guard
        item["final_reason"] = "；".join(cancel_reasons) if cancel_reasons else "；".join(notes)

        if verdict == "GO":
            msg = (
                f"✅ <b>臨場安檢通過｜GO 照買確認</b>\n"
                f"⏰ <code>{item['ko_hkt']} HKT</code>（尚餘 {int(mins)} 分鐘開波）\n"
                f"⚽ 【{item['league_zh']}】<b>{item['home_ch']} v {item['away_ch']}</b>\n"
                f"👉 <b>{pk['label']} @ {item['final_odds']:.2f}</b>（初盤 {init_odds:.2f}｜實時 EV {live_ev:+.1f}%）\n"
                f"🛡️ 陣容核實：{'；'.join(notes)}\n"
                f"📌 {pk['rationale']}"
            )
        else:
            msg = (
                f"🚨 <b>臨場紅線警報｜CANCEL 撤回唔買！</b>\n"
                f"⏰ <code>{item['ko_hkt']} HKT</code>（尚餘 {int(mins)} 分鐘開波）\n"
                f"⚽ 【{item['league_zh']}】<b>{item['home_ch']} v {item['away_ch']}</b>\n"
                f"原候選：{pk['label']}（初盤 {init_odds:.2f} → 現 {live_odds if live_odds else '封盤'}）\n"
                f"❌ <b>撤回原因：{'；'.join(cancel_reasons)}</b>\n"
                f"🛑 嚴守零無謂風險標準，果斷跳過！"
            )

        notify_res = send_telegram_message(msg, dry_run=dry_run)
        decisions.append({"fid": fid, "verdict": verdict, "notify": notify_res, "message": msg})

    return decisions


def _settle_unit_pnl(pk: dict[str, Any], odds: float, hg: int, ag: int) -> tuple[str, float]:
    """精準計算全贏／贏半／走盤／輸半／全輸之平注盈虧（單位 u）。"""
    mkt, side = pk["market"], pk["side"]
    if mkt == "HAD":
        won = (side == "H" and hg > ag) or (side == "D" and hg == ag) or (side == "A" and ag > hg)
        return ("✅ 全贏", round(odds - 1.0, 2)) if won else ("❌ 全輸", -1.0)

    if mkt == "HDC":
        lv = float(pk["line"])  # Home handicap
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
    """根據 ESPN 官方全場射門／中目標／控球數據，誠實評估過程真實度。"""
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


def run_settle(state: dict[str, Any], dry_run: bool = False) -> list[dict[str, Any]]:
    """自動核銷所有已完場之 GO 精選，記錄到帳本並推送過程驗屍覆盤。"""
    now_utc = _now_utc()
    active = state.get("active_picks") or {}
    settled_rows: list[dict[str, Any]] = []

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
        if not box:
            continue

        odds = float(item.get("final_odds") or item["pick"]["odds"])
        res_tag, pnl = _settle_unit_pnl(item["pick"], odds, box["home_goals"], box["away_goals"])
        proc_txt = _verify_process_honestly(item["pick"], pnl, box)

        item["status"] = "SETTLED"
        item["settlement"] = {
            "score": f"{box['home_goals']}-{box['away_goals']}",
            "result": res_tag,
            "pnl_u": pnl,
            "process_audit": proc_txt,
            "boxscore": box,
            "settled_utc": now_utc.isoformat(),
        }

        LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LEDGER_PATH.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "fid": fid,
                        "ko_hkt": item["ko_hkt"],
                        "league": item["league"],
                        "match": f"{item['home_ch']} v {item['away_ch']}",
                        "pick": item["pick"]["label"],
                        "initial_odds": item.get("initial_odds"),
                        "final_odds": odds,
                        "score": f"{box['home_goals']}-{box['away_goals']}",
                        "result": res_tag,
                        "pnl_u": pnl,
                        "process_audit": proc_txt,
                        "settled_utc": now_utc.isoformat(),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
        settled_rows.append(item)

    if settled_rows:
        tot_pnl = sum(r["settlement"]["pnl_u"] for r in settled_rows)
        lines = [
            f"📊 <b>Argon 自動完場覆盤＋過程驗屍（{_now_hkt().strftime('%m/%d %H:%M')} HKT）</b>",
            f"本次核銷 <b>{len(settled_rows)}</b> 場｜淨盈虧：<b>{tot_pnl:+.2f}u</b>",
            "",
        ]
        for r in settled_rows:
            st = r["settlement"]
            lines.append(
                f"• 【{r['league_zh']}】<b>{r['home_ch']} {st['score']} {r['away_ch']}</b>\n"
                f"  推介：{r['pick']['label']} @ {r['final_odds']:.2f} → <b>{st['result']} ({st['pnl_u']:+.2f}u)</b>\n"
                f"  🔍 {st['process_audit']}"
            )
        send_telegram_message("\n".join(lines), dry_run=dry_run)

    return settled_rows


def _write_latest_markdown(state: dict[str, Any]) -> None:
    """同步輸出最新狀態至 docs/autopilot_latest.md 與 GitHub Actions Summary。"""
    now_hkt = _now_hkt().strftime("%Y-%m-%d %H:%M HKT")
    active = state.get("active_picks") or {}
    lines = [
        f"# Argon 24/7 自動預測與臨場安檢看板",
        f"- 最後更新：`{now_hkt}`",
        "",
        "## 當前追蹤場次（PENDING / GO / CANCEL / SETTLED）",
    ]
    if not active:
        lines.append("- 目前暫無符合零無謂風險標準之活躍精選。")
    else:
        for item in sorted(active.values(), key=lambda x: x.get("kickOffTime", "")):
            pk = item["pick"]
            st = item.get("status", "PENDING")
            odds_s = f"{item.get('final_odds', pk['odds']):.2f}"
            lines.append(
                f"- **[{st}]** `{item['ko_hkt']}` 【{item['league_zh']}】{item['home_ch']} v {item['away_ch']} — **{pk['label']} @ {odds_s}**（EV {pk['ev_pct']:+.1f}%）"
                + (f" ｜ {item.get('final_reason','')}" if item.get("final_reason") else "")
            )
    traps = state.get("recent_traps") or []
    if traps:
        lines.extend(["", "## 焦點熱門自動排雷區"])
        for t in traps:
            lines.append(f"- 🚨 `{t['ko_hkt']}` 【{t['league_zh']}】{t['match_zh']}：勿追 {t['fav_zh']}（{t['reason']}）")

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
    parser = argparse.ArgumentParser(description="Argon Football v2.7 24/7 Autopilot")
    parser.add_argument("--mode", choices=["auto", "scan", "precheck", "settle"], default="auto")
    parser.add_argument("--dry-run", action="store_true", help="Do not send Telegram messages, print summary only")
    parser.add_argument("--force-notify", action="store_true", help="Send Telegram scan message even if slate unchanged")
    args = parser.parse_args()

    state = _load_state()
    now_utc = _now_utc()
    now_hkt = now_utc.astimezone(HKT)

    if args.mode in ("auto", "settle"):
        settled = run_settle(state, dry_run=args.dry_run)
        print(f"[SETTLE] settled={len(settled)}")

    if args.mode == "scan":
        res = run_daily_scan(state, dry_run=args.dry_run, force_notify=args.force_notify)
        print(f"[SCAN] upcoming={res['upcoming_count']} shortlisted={res['shortlisted']} traps={res['traps']} notify={res['notify']}")
        if args.dry_run:
            print("\n--- DRY RUN TELEGRAM SCAN MESSAGE ---\n" + res["message"])
    elif args.mode == "auto":
        # 每 4 小時或三大黃金時段（08:00 / 17:00 / 21:00 HKT）自動全盤重掃一次
        last_scan = _parse_iso(state.get("last_scan_utc") or "")
        slot_key = None
        if now_hkt.hour in (8, 17, 21):
            slot_key = f"{now_hkt.strftime('%Y-%m-%d')}-{now_hkt.hour:02d}"
        need_scan = (
            args.force_notify
            or last_scan is None
            or (now_utc - last_scan) >= timedelta(hours=4)
            or (slot_key is not None and state.get("last_scan_slot") != slot_key)
        )
        if need_scan:
            res = run_daily_scan(state, dry_run=args.dry_run, force_notify=bool(slot_key or args.force_notify))
            if slot_key:
                state["last_scan_slot"] = slot_key
            print(f"[AUTO-SCAN] upcoming={res['upcoming_count']} shortlisted={res['shortlisted']} traps={res['traps']} notify={res['notify']}")

    if args.mode in ("auto", "precheck"):
        decs = run_precheck(state, dry_run=args.dry_run)
        print(f"[PRECHECK] decisions={len(decs)}")
        for d in decs:
            print(f"  -> {d['fid']}: {d['verdict']} ({d['notify']})")
            if args.dry_run:
                print("\n--- DRY RUN PRECHECK MESSAGE ---\n" + d["message"])

    _save_state(state)
    _write_latest_markdown(state)


if __name__ == "__main__":
    main()
