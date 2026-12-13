"""開波前臨場自動安檢引擎（官方 11 人正選對比常規主力＋正選龍門監察＋歐戰疲勞＋完場過程驗屍）。

100% 免費公開 ESPN Soccer API，零收費金鑰、零莊家賠率依賴：
1. 歐戰／亞冠近 4 日雙賽疲勞自動偵測（UCL / UEL / UECL / ACL）。
2. 官方 11 人正選名單（開波前 45–65 分鐘公佈）與兩隊過去 5 場常規正選自動比對：
   - 偵測正選一號門將是否缺陣（例如臨時換後備龍門 -> 細波／讓球立即亮紅燈）。
   - 偵測過去 5 場常規主力（正選 >= 3 次）今場缺陣人數（>= 3 人觸發傷停／輪換紅線）。
3. 完場自動抓取官方比分＋射門／中目標／控球統計，供每日誠實過程驗屍覆盤。
"""

from __future__ import annotations

import json
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import Any

from football_v2.team_names import canonical_team_id

ESPN_BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer"
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) ArgonFootballV2/2.7"

CONTINENTAL_SLUGS: list[tuple[str, str]] = [
    ("uefa.champions", "歐聯"),
    ("uefa.europa", "歐霸"),
    ("uefa.europa.conf", "歐協聯"),
    ("afc.champions", "亞冠"),
]


def _fetch_json(url: str, timeout: int = 12) -> dict[str, Any] | None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def _norm_tokens(name: str) -> set[str]:
    cid = canonical_team_id(name or "")
    toks = {t for t in cid.split("_") if len(t) >= 3 and t not in {"fc", "sc", "cf", "ac", "sv", "afc", "rcd", "cd", "ud", "fk", "sk", "kv", "kaa", "st"}}
    return toks or {cid}


def _teams_match(name_a: str, name_b: str) -> bool:
    if not name_a or not name_b:
        return False
    ca, cb = canonical_team_id(name_a), canonical_team_id(name_b)
    if ca == cb or ca in cb or cb in ca:
        return True
    ta, tb = _norm_tokens(name_a), _norm_tokens(name_b)
    return bool(ta & tb)


def detect_midweek_continental_fatigue(
    ref_utc: datetime | None = None,
    lookback_days: int = 5,
) -> dict[str, str]:
    """掃描過去 5 日歐聯／歐霸／歐協聯／亞冠賽果，回傳 {canonical_team_id: '歐聯 12-08'}。"""
    now = ref_utc or datetime.now(timezone.utc)
    dates = [(now - timedelta(days=d)).strftime("%Y%m%d") for d in range(1, lookback_days + 1)]
    tasks = [(slug, label, dt) for slug, label in CONTINENTAL_SLUGS for dt in dates]

    def _query(task: tuple[str, str, str]) -> list[tuple[str, str]]:
        slug, label, dt = task
        data = _fetch_json(f"{ESPN_BASE}/{slug}/scoreboard?dates={dt}", timeout=10)
        if not data:
            return []
        found: list[tuple[str, str]] = []
        mmdd = f"{dt[4:6]}-{dt[6:8]}"
        for ev in data.get("events") or []:
            comps = ev.get("competitions") or []
            if not comps:
                continue
            for c in comps[0].get("competitors") or []:
                tname = (c.get("team") or {}).get("displayName") or ""
                if tname:
                    found.append((canonical_team_id(tname), f"{label} {mmdd}"))
        return found

    fatigued: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_query, tasks):
            for cid, tag in res:
                fatigued.setdefault(cid, tag)
    return fatigued


def find_espn_event(
    espn_slug: str,
    home_en: str,
    away_en: str,
    kickoff_iso: str,
) -> dict[str, Any] | None:
    """按聯賽 slug、開波日期（±1 日防時區跨日）及隊名精準定位 ESPN event。"""
    if not espn_slug:
        return None
    try:
        dt_ko = datetime.fromisoformat(kickoff_iso.replace("Z", "+00:00")).astimezone(timezone.utc)
    except Exception:
        dt_ko = datetime.now(timezone.utc)

    candidate_dates = [
        dt_ko.strftime("%Y%m%d"),
        (dt_ko - timedelta(days=1)).strftime("%Y%m%d"),
        (dt_ko + timedelta(days=1)).strftime("%Y%m%d"),
    ]
    for dstr in candidate_dates:
        sb = _fetch_json(f"{ESPN_BASE}/{espn_slug}/scoreboard?dates={dstr}", timeout=10)
        if not sb:
            continue
        for ev in sb.get("events") or []:
            comps = ev.get("competitions") or []
            if not comps:
                continue
            comp = comps[0]
            cs = comp.get("competitors") or []
            h_list = [c for c in cs if c.get("homeAway") == "home"]
            a_list = [c for c in cs if c.get("homeAway") == "away"]
            if not h_list or not a_list:
                continue
            h_name = (h_list[0].get("team") or {}).get("displayName") or ""
            a_name = (a_list[0].get("team") or {}).get("displayName") or ""
            if _teams_match(home_en, h_name) and _teams_match(away_en, a_name):
                return {
                    "event_id": str(ev.get("id") or ""),
                    "home_team_id": str((h_list[0].get("team") or {}).get("id") or ""),
                    "away_team_id": str((a_list[0].get("team") or {}).get("id") or ""),
                    "home_display": h_name,
                    "away_display": a_name,
                    "status_short": ((comp.get("status") or {}).get("type") or {}).get("shortDetail") or "",
                    "completed": bool(((comp.get("status") or {}).get("type") or {}).get("completed")),
                    "home_score": h_list[0].get("score"),
                    "away_score": a_list[0].get("score"),
                }
    return None


def _extract_starters_from_summary(summary: dict[str, Any], team_id: str) -> tuple[list[dict[str, str]], str | None]:
    """從 ESPN summary 提取指定球隊嘅官方 11 人正選名單同門將姓名。"""
    for r in summary.get("rosters") or []:
        tid = str((r.get("team") or {}).get("id") or "")
        if tid != str(team_id):
            continue
        starters: list[dict[str, str]] = []
        gk_name: str | None = None
        for p in r.get("roster") or []:
            if not p.get("starter"):
                continue
            ath = p.get("athlete") or {}
            name = str(ath.get("displayName") or "").strip()
            pid = str(ath.get("id") or name)
            pos = str((p.get("position") or {}).get("abbreviation") or "").upper()
            if name:
                starters.append({"id": pid, "name": name, "pos": pos})
                if pos == "G" and gk_name is None:
                    gk_name = name
        if gk_name is None and starters:
            gk_name = starters[0]["name"]
        return starters, gk_name
    return [], None


def _get_team_regular_baseline(
    espn_slug: str,
    team_id: str,
    exclude_event_id: str,
    last_n: int = 5,
) -> dict[str, Any]:
    """抓取球隊過去 5 場已完成聯賽正選名單，自動計算一號門將及常規核心主力。"""
    sch = _fetch_json(f"{ESPN_BASE}/{espn_slug}/teams/{team_id}/schedule", timeout=10)
    if not sch:
        return {"games_checked": 0, "regular_gk": None, "regular_starters": []}

    completed_events: list[dict[str, Any]] = []
    for ev in sch.get("events") or []:
        eid = str(ev.get("id") or "")
        if not eid or eid == str(exclude_event_id):
            continue
        comps = ev.get("competitions") or []
        if not comps:
            continue
        if ((comps[0].get("status") or {}).get("type") or {}).get("completed"):
            completed_events.append(ev)

    # ESPN schedule 順序不保證遞增，強制按日期由新到舊排序取最近 N 場
    completed_events.sort(key=lambda e: str(e.get("date") or ""), reverse=True)
    recent = completed_events[:last_n]
    if not recent:
        return {"games_checked": 0, "regular_gk": None, "regular_starters": []}

    def _fetch_ev(ev: dict[str, Any]) -> tuple[list[dict[str, str]], str | None]:
        eid = str(ev.get("id") or "")
        sd = _fetch_json(f"{ESPN_BASE}/{espn_slug}/summary?event={eid}", timeout=10)
        if not sd:
            return [], None
        return _extract_starters_from_summary(sd, team_id)

    starts_counter: Counter[str] = Counter()
    id_to_name: dict[str, str] = {}
    gk_counter: Counter[str] = Counter()
    games_with_xi = 0

    with ThreadPoolExecutor(max_workers=5) as ex:
        for starters, gk_name in ex.map(_fetch_ev, recent):
            if len(starters) < 9:
                continue
            games_with_xi += 1
            for s in starters:
                starts_counter[s["id"]] += 1
                id_to_name[s["id"]] = s["name"]
            if gk_name:
                gk_counter[gk_name] += 1

    if games_with_xi == 0:
        return {"games_checked": 0, "regular_gk": None, "regular_starters": []}

    min_req = 3 if games_with_xi >= 4 else 2
    regular_starters = [
        {"id": pid, "name": id_to_name[pid], "starts": cnt}
        for pid, cnt in starts_counter.most_common()
        if cnt >= min_req
    ]
    regular_gk = None
    if gk_counter:
        top_gk, gk_cnt = gk_counter.most_common(1)[0]
        if gk_cnt >= 2:
            regular_gk = top_gk

    return {
        "games_checked": games_with_xi,
        "regular_gk": regular_gk,
        "regular_starters": regular_starters,
    }


def inspect_prematch_lineups(
    espn_slug: str,
    home_en: str,
    away_en: str,
    kickoff_iso: str,
) -> dict[str, Any]:
    """臨場官方 11 人正選對比過去 5 場常規主力，輸出自動紅線檢測報告。"""
    ev = find_espn_event(espn_slug, home_en, away_en, kickoff_iso)
    if not ev:
        return {"status": "event_not_found", "lineups_ready": False}

    sd = _fetch_json(f"{ESPN_BASE}/{espn_slug}/summary?event={ev['event_id']}", timeout=12)
    if not sd:
        return {"status": "summary_unavailable", "lineups_ready": False, "event_id": ev["event_id"]}

    h_xi, h_gk = _extract_starters_from_summary(sd, ev["home_team_id"])
    a_xi, a_gk = _extract_starters_from_summary(sd, ev["away_team_id"])

    # 順手檢查 ESPN pre-match injuries（即使未出正選亦能早發現傷停潮）
    espn_injuries: dict[str, list[str]] = {"home": [], "away": []}
    for inj_grp in sd.get("injuries") or []:
        tid = str((inj_grp.get("team") or {}).get("id") or "")
        side = "home" if tid == ev["home_team_id"] else ("away" if tid == ev["away_team_id"] else None)
        if not side:
            continue
        for item in inj_grp.get("injuries") or []:
            st = str(item.get("status") or "").lower()
            if any(k in st for k in ("out", "suspend", "injur", "doubt")):
                aname = ((item.get("athlete") or {}).get("displayName") or "").strip()
                if aname:
                    espn_injuries[side].append(f"{aname}({st})")

    if len(h_xi) < 11 or len(a_xi) < 11:
        return {
            "status": "lineups_pending",
            "lineups_ready": False,
            "event_id": ev["event_id"],
            "espn_injuries": espn_injuries,
        }

    # 兩隊官方 11 人正選已出 -> 並行計算過去 5 場常規主力並做 Diff！
    with ThreadPoolExecutor(max_workers=2) as ex:
        f_h = ex.submit(_get_team_regular_baseline, espn_slug, ev["home_team_id"], ev["event_id"])
        f_a = ex.submit(_get_team_regular_baseline, espn_slug, ev["away_team_id"], ev["event_id"])
        h_base = f_h.result()
        a_base = f_a.result()

    def _diff(xi: list[dict[str, str]], gk_today: str | None, base: dict[str, Any]) -> dict[str, Any]:
        xi_ids = {s["id"] for s in xi}
        xi_names = {s["name"] for s in xi}
        missing = [
            reg["name"]
            for reg in base["regular_starters"]
            if reg["id"] not in xi_ids and reg["name"] not in xi_names
        ]
        reg_gk = base.get("regular_gk")
        gk_missing = bool(reg_gk and gk_today and reg_gk != gk_today and reg_gk not in xi_names)
        return {
            "games_checked": base["games_checked"],
            "today_gk": gk_today,
            "regular_gk": reg_gk,
            "regular_gk_missing": gk_missing,
            "missing_regulars": missing,
            "missing_count": len(missing),
            "starters_count": len(xi),
        }

    return {
        "status": "lineups_confirmed",
        "lineups_ready": True,
        "event_id": ev["event_id"],
        "home": _diff(h_xi, h_gk, h_base),
        "away": _diff(a_xi, a_gk, a_base),
        "espn_injuries": espn_injuries,
    }


def fetch_official_boxscore(
    espn_slug: str,
    home_en: str,
    away_en: str,
    kickoff_iso: str,
) -> dict[str, Any] | None:
    """抓取已完場賽事的官方比分與全場技術統計（控球／射門／中目標／角球）。"""
    ev = find_espn_event(espn_slug, home_en, away_en, kickoff_iso)
    if not ev or not ev.get("completed"):
        return None
    try:
        hg = int(ev["home_score"])
        ag = int(ev["away_score"])
    except (TypeError, ValueError):
        return None

    stats: dict[str, dict[str, Any]] = {"home": {}, "away": {}}
    sd = _fetch_json(f"{ESPN_BASE}/{espn_slug}/summary?event={ev['event_id']}", timeout=12)
    if sd:
        for bt in (sd.get("boxscore") or {}).get("teams") or []:
            ha = bt.get("homeAway")
            if ha in ("home", "away"):
                stats[ha] = {s.get("name"): s.get("displayValue") for s in (bt.get("statistics") or [])}

    return {
        "event_id": ev["event_id"],
        "home_goals": hg,
        "away_goals": ag,
        "home_poss": stats["home"].get("possessionPct"),
        "away_poss": stats["away"].get("possessionPct"),
        "home_shots": stats["home"].get("totalShots"),
        "home_sot": stats["home"].get("shotsOnTarget"),
        "away_shots": stats["away"].get("totalShots"),
        "away_sot": stats["away"].get("shotsOnTarget"),
        "home_corners": stats["home"].get("wonCorners"),
        "away_corners": stats["away"].get("wonCorners"),
    }
