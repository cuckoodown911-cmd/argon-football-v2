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

from football_v2.ingestion import PlayerSeasonStat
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


AMBIGUOUS_TEAM_TOKENS: frozenset[str] = frozenset({
    "fc", "sc", "cf", "ac", "sv", "afc", "rcd", "cd", "ud", "fk", "sk", "kv", "kaa", "st",
    "as", "ss", "us", "tsg", "vfl", "vfb", "fsv", "rb", "al", "el", "la", "de", "do", "da", "di",
    "west", "east", "north", "south", "man", "manchester", "city", "united", "utd",
    "real", "madrid", "milan", "sheffield", "paris", "athletic", "atletico", "sporting",
    "club", "town", "rovers", "albion", "wanderers", "county", "olympique", "saint",
    "inter", "union", "deportivo", "racing", "vitoria", "santa", "fortuna", "borussia",
    "eintracht", "sparta", "bristol", "forest", "palace", "villa", "park", "rangers",
    "royal", "central", "red", "star", "sport", "calcio", "hotspur", "wednesday",
    "melbourne", "sydney", "western", "tokyo", "osaka", "yokohama", "newcastle",
})


def _distinctive_tokens(name: str) -> set[str]:
    cid = canonical_team_id(name or "")
    return {t for t in cid.split("_") if len(t) >= 3 and t not in AMBIGUOUS_TEAM_TOKENS}


def _teams_match(name_a: str, name_b: str) -> bool:
    """嚴格防碰撞隊名比對（杜絕 West Ham 誤配 West Brom、Man City 誤配 Man Utd 等假命中）。"""
    if not name_a or not name_b:
        return False
    ca, cb = canonical_team_id(name_a), canonical_team_id(name_b)
    if not ca or not cb:
        return False
    if ca == cb:
        return True
    ta, tb = _distinctive_tokens(name_a), _distinctive_tokens(name_b)
    if ta and tb:
        # 若雙方均有獨特關鍵詞（如 ham vs brom、city/utd 已剔除），必須獨特關鍵詞完全有交集且不衝突
        if ta == tb or (len(ta & tb) >= 1 and (ta.issubset(tb) or tb.issubset(ta))):
            return True
    return False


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


_ESPN_TEAMS_CACHE: dict[str, list[dict[str, str]]] = {}
_ESPN_CORE_CACHE: dict[tuple[str, str], dict[str, Any]] = {}


# 針對跨聯賽／易撞名球會嘅顯式 (espn_slug, canonical_id) -> espn_team_id 靜態對照（防止任何模糊誤配）
EXPLICIT_ESPN_TEAM_IDS: dict[tuple[str, str], str] = {
    ("eng.1", "man_city"): "382",
    ("eng.1", "man_united"): "360",
    ("eng.1", "west_ham"): "371",
    ("eng.2", "west_ham"): "371",
    ("eng.2", "west_brom"): "383",
    ("eng.1", "west_brom"): "383",
    ("eng.2", "sheffield_united"): "398",
    ("eng.2", "sheffield_wednesday"): "399",
    ("ita.1", "inter"): "110",
    ("ita.1", "ac_milan"): "103",
    ("esp.1", "real_madrid"): "86",
    ("esp.1", "atletico_madrid"): "1068",
    ("esp.1", "real_sociedad"): "89",
    ("esp.1", "real_betis"): "244",
    ("fra.1", "psg"): "160",
    ("fra.1", "paris_fc"): "6851",
}


def resolve_espn_team_id(espn_slug: str, team_en: str) -> str | None:
    """透過顯式靜態表 → 精確 canonical_team_id → 唯一獨特詞三階段解析 ESPN 球隊 ID（零撞名風險）。"""
    if not espn_slug or not team_en:
        return None
    target_cid = canonical_team_id(team_en)
    explicit_id = EXPLICIT_ESPN_TEAM_IDS.get((espn_slug, target_cid))
    if explicit_id:
        return explicit_id

    teams = _ESPN_TEAMS_CACHE.get(espn_slug)
    if teams is None:
        data = _fetch_json(f"{ESPN_BASE}/{espn_slug}/teams", timeout=10)
        teams = []
        if data:
            for sp in data.get("sports") or []:
                for lg in sp.get("leagues") or []:
                    for tw in lg.get("teams") or []:
                        t = tw.get("team") or {}
                        tid = str(t.get("id") or "")
                        dname = str(t.get("displayName") or "")
                        sname = str(t.get("shortDisplayName") or "")
                        if tid and dname:
                            teams.append({"id": tid, "name": dname, "short": sname})
        _ESPN_TEAMS_CACHE[espn_slug] = teams

    # Pass 1：全聯賽精確 canonical_team_id 比對（最高優先，絕不誤配別隊）
    for t in teams:
        if canonical_team_id(t["name"]) == target_cid or (t["short"] and canonical_team_id(t["short"]) == target_cid):
            return t["id"]

    # Pass 2：嚴格唯一獨特詞比對（只有剛好命中 1 隊先接受；>=2 隊即視為撞名，安全返回 None）
    matched_ids = [
        t["id"]
        for t in teams
        if _teams_match(team_en, t["name"]) or (t["short"] and _teams_match(team_en, t["short"]))
    ]
    if len(matched_ids) == 1:
        return matched_ids[0]
    return None


def fetch_team_core_profile(
    espn_slug: str,
    team_id_or_name: str,
    *,
    is_id: bool = False,
) -> dict[str, Any]:
    """從 ESPN 公開 roster?enable=stats 提取：
    1) Top 3 進攻核心（姓名、入球、助攻、佔全隊 G+A 火力百分比）
    2) Top 2 主力後衛（按聯賽實際正選次數 = appearances - subIns 排序）
    3) 全隊貢獻者火力佔比對照表（供 T-75m/T-45m 精準計算缺陣火力 %）
    """
    empty: dict[str, Any] = {
        "team_id": None,
        "total_team_ga": 0,
        "top3_attackers": [],
        "top2_defenders": [],
        "share_by_id": {},
        "share_by_name": {},
        "player_stats": [],
    }
    if not espn_slug or not team_id_or_name:
        return empty
    tid = str(team_id_or_name) if is_id else resolve_espn_team_id(espn_slug, team_id_or_name)
    if not tid:
        return empty
    cache_key = (espn_slug, tid)
    if cache_key in _ESPN_CORE_CACHE:
        return _ESPN_CORE_CACHE[cache_key]

    data = _fetch_json(f"{ESPN_BASE}/{espn_slug}/teams/{tid}/roster?enable=stats", timeout=10)
    if not data:
        return empty

    attackers: list[dict[str, Any]] = []
    defenders: list[dict[str, Any]] = []
    player_stats: list[PlayerSeasonStat] = []
    total_ga = 0.0

    for ath in data.get("athletes") or []:
        pid = str(ath.get("id") or "")
        name = str(ath.get("displayName") or "").strip()
        if not name:
            continue
        pos_obj = ath.get("position") or {}
        pos_abbr = str(pos_obj.get("abbreviation") or "").upper()
        pos_disp = str(pos_obj.get("displayName") or "").lower()
        norm_pos = "G" if pos_abbr in ("G", "GK") else ("D" if (pos_abbr == "D" or "defen" in pos_disp) else ("F" if pos_abbr in ("F", "FW") else "M"))

        st_map: dict[str, float] = {}
        for cat in ((ath.get("statistics") or {}).get("splits") or {}).get("categories") or []:
            for s in cat.get("stats") or []:
                sname = s.get("name")
                if sname:
                    try:
                        st_map[sname] = float(s.get("value") or 0.0)
                    except (TypeError, ValueError):
                        pass

        goals = int(round(st_map.get("totalGoals", 0.0)))
        assists = int(round(st_map.get("goalAssists", 0.0)))
        shots = int(round(st_map.get("totalShots", 0.0)))
        sot = int(round(st_map.get("shotsOnTarget", 0.0)))
        apps = int(round(st_map.get("appearances", 0.0)))
        sub_ins = int(round(st_map.get("subIns", 0.0)))
        saves = int(round(st_map.get("saves", 0.0)))
        gc = int(round(st_map.get("goalsConceded", 0.0)))
        yc = int(round(st_map.get("yellowCards", 0.0)))
        rc = int(round(st_map.get("redCards", 0.0)))
        starts = max(0, apps - sub_ins)
        ga = goals + assists
        total_ga += ga

        injs = ath.get("injuries") or []
        inj_status = ""
        is_inj = False
        if injs and isinstance(injs[0], dict):
            inj_status = str(injs[0].get("status") or "")
            is_inj = any(k in inj_status.lower() for k in ("out", "suspend", "injur"))

        player_stats.append(
            PlayerSeasonStat(
                player_id=pid or name,
                name=name,
                position=norm_pos,
                appearances=apps,
                sub_ins=sub_ins,
                goals=goals,
                assists=assists,
                shots=shots,
                shots_on_target=sot,
                saves=saves,
                goals_conceded=gc,
                yellow_cards=yc,
                red_cards=rc,
                injured=is_inj,
                injury_status=inj_status,
            )
        )

        if ga > 0 or sot > 0:
            attackers.append(
                {
                    "id": pid,
                    "name": name,
                    "pos": pos_abbr,
                    "goals": goals,
                    "assists": assists,
                    "ga": ga,
                    "sot": sot,
                    "starts": starts,
                }
            )
        if pos_abbr == "D" or "defen" in pos_disp:
            defenders.append(
                {
                    "id": pid,
                    "name": name,
                    "starts": starts,
                    "apps": apps,
                }
            )

    denom = total_ga if total_ga > 0 else 1.0
    share_by_id: dict[str, float] = {}
    share_by_name: dict[str, float] = {}
    for p in attackers:
        sh = round(p["ga"] / denom * 100.0, 1) if p["ga"] > 0 else 0.0
        p["share_pct"] = sh
        if sh > 0:
            if p["id"]:
                share_by_id[p["id"]] = sh
            share_by_name[p["name"]] = sh

    attackers.sort(key=lambda x: (x["ga"], x["goals"], x["sot"], x["starts"]), reverse=True)
    defenders.sort(key=lambda x: (x["starts"], x["apps"]), reverse=True)

    profile = {
        "team_id": tid,
        "total_team_ga": int(round(total_ga)),
        "top3_attackers": [
            {
                "id": p["id"],
                "name": p["name"],
                "goals": p["goals"],
                "assists": p["assists"],
                "ga": p["ga"],
                "share_pct": p["share_pct"],
            }
            for p in attackers[:3]
            if p["ga"] > 0
        ],
        "top2_defenders": [
            {"id": d["id"], "name": d["name"], "starts": d["starts"], "apps": d["apps"]}
            for d in defenders[:2]
            if d["apps"] > 0
        ],
        "share_by_id": share_by_id,
        "share_by_name": share_by_name,
        "player_stats": player_stats,
    }
    _ESPN_CORE_CACHE[cache_key] = profile
    return profile


def inspect_prematch_lineups(
    espn_slug: str,
    home_en: str,
    away_en: str,
    kickoff_iso: str,
) -> dict[str, Any]:
    """臨場官方 11 人正選對比過去 5 場常規主力＋Top 3 核心火力佔比＋Top 2 主力後衛，輸出自動紅線檢測報告。"""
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
    espn_injury_names: dict[str, list[str]] = {"home": [], "away": []}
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
                    espn_injury_names[side].append(aname)

    if len(h_xi) < 11 or len(a_xi) < 11:
        return {
            "status": "lineups_pending",
            "lineups_ready": False,
            "event_id": ev["event_id"],
            "espn_injuries": espn_injuries,
            "espn_injury_names": espn_injury_names,
        }

    # 兩隊官方 11 人正選已出 -> 並行計算過去 5 場常規主力 ＋ 本季 Top 3 火力核心＆Top 2 後衛！
    with ThreadPoolExecutor(max_workers=4) as ex:
        f_h = ex.submit(_get_team_regular_baseline, espn_slug, ev["home_team_id"], ev["event_id"])
        f_a = ex.submit(_get_team_regular_baseline, espn_slug, ev["away_team_id"], ev["event_id"])
        f_hc = ex.submit(fetch_team_core_profile, espn_slug, ev["home_team_id"], is_id=True)
        f_ac = ex.submit(fetch_team_core_profile, espn_slug, ev["away_team_id"], is_id=True)
        h_base = f_h.result()
        a_base = f_a.result()
        h_core = f_hc.result()
        a_core = f_ac.result()

    def _diff(
        xi: list[dict[str, str]],
        gk_today: str | None,
        base: dict[str, Any],
        core: dict[str, Any],
    ) -> dict[str, Any]:
        xi_ids = {s["id"] for s in xi}
        xi_names = {s["name"] for s in xi}
        missing_regs = [
            reg
            for reg in base["regular_starters"]
            if reg["id"] not in xi_ids and reg["name"] not in xi_names
        ]
        missing_names = [r["name"] for r in missing_regs]
        reg_gk = base.get("regular_gk")
        gk_missing = bool(reg_gk and gk_today and reg_gk != gk_today and reg_gk not in xi_names)

        # 計算缺陣進攻火力 %（只統計「常規主力」或「隊內 Top 3 得分核心」缺陣者，防止冷板凳球員虛增）
        share_by_id = core.get("share_by_id") or {}
        share_by_name = core.get("share_by_name") or {}
        counted_keys: set[str] = set()
        missing_fp = 0.0
        missing_top3: list[str] = []

        for atk in core.get("top3_attackers") or []:
            aid, aname = atk.get("id", ""), atk.get("name", "")
            if aid not in xi_ids and aname not in xi_names:
                sh = float(atk.get("share_pct") or 0.0)
                missing_fp += sh
                counted_keys.add(aid or aname)
                counted_keys.add(aname)
                missing_top3.append(f"{aname}({sh:.0f}%)")

        for reg in missing_regs:
            rid, rname = reg.get("id", ""), reg.get("name", "")
            if rid in counted_keys or rname in counted_keys:
                continue
            sh = float(share_by_id.get(rid) or share_by_name.get(rname) or 0.0)
            if sh > 0:
                missing_fp += sh
                counted_keys.add(rid or rname)
                counted_keys.add(rname)

        top2_defs = core.get("top2_defenders") or []
        missing_top2_defs = [
            d["name"]
            for d in top2_defs
            if d.get("id") not in xi_ids and d.get("name") not in xi_names
        ]

        return {
            "games_checked": base["games_checked"],
            "today_gk": gk_today,
            "regular_gk": reg_gk,
            "regular_gk_missing": gk_missing,
            "missing_regulars": missing_names,
            "missing_count": len(missing_names),
            "missing_firepower_pct": round(min(100.0, missing_fp), 1),
            "missing_top3_attackers": missing_top3,
            "top2_defenders": [d["name"] for d in top2_defs],
            "missing_top2_defenders": missing_top2_defs,
            "starters_count": len(xi),
            "starter_names": [s["name"] for s in xi],
            "player_stats": list(core.get("player_stats") or []),
        }

    return {
        "status": "lineups_confirmed",
        "lineups_ready": True,
        "event_id": ev["event_id"],
        "home": _diff(h_xi, h_gk, h_base, h_core),
        "away": _diff(a_xi, a_gk, a_base, a_core),
        "espn_injuries": espn_injuries,
        "espn_injury_names": espn_injury_names,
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
