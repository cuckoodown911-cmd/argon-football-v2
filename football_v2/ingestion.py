"""純足球情報數據採集層（100% 賠率隔離）。

數據來源（均為公開、無需付費金鑰、直接結構化資料）：
1. football-data.co.uk（歐洲五大聯賽 24/25、25/26、26/27 賽季歷史與今屆技術統計，含 26/27 真實 HxG/AxG）
   -> 強制白名單解析：只讀取真實比賽比數與技術統計欄位，徹底忽略並丟棄一切莊家賠率欄位！
2. ESPN Soccer Public API（五大聯賽最新已完場補齊、未來賽程、官方 22 人正選名單、球員個人全季統計與傷停、球隊賽程休息日數）
   -> 強制忽略 `odds` 及 `pickcenter` 節點！

所有遠端資料均支援本地 JSON/CSV 快取，支援完全離線回測與單元測試。
"""

from __future__ import annotations

import csv
import io
import json
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from football_v2 import CACHE_DIR, ROOT_DIR, load_leagues_config
from football_v2.team_names import canonical_team_id

USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) ArgonFootballV2/2.0"
ESPN_STATS_LEAGUES = frozenset({"JLEAGUE", "ALEAGUE"})
ESPN_BOXSCORE_CACHE_PATH = ROOT_DIR / "data" / "espn_boxscore_cache.json"

# 嚴格白名單：絕對不允許讀取任何莊家賠率欄位（B365/PS/BW/IW/WH/Avg/Max/AHh 等一律丟棄）
ALLOWED_FD_COLUMNS = frozenset({
    "Div", "Date", "Time", "HomeTeam", "AwayTeam",
    "FTHG", "FTAG", "HTHG", "HTAG", "Referee",
    "HxG", "AxG", "HS", "AS", "HST", "AST",
    "HC", "AC", "HF", "AF", "HY", "AY", "HR", "AR",
})

FORBIDDEN_ODDS_KEY_FRAGMENTS = (
    "b365", "ps", "pinnacle", "max", "avg", "bw", "iw", "wh", "vc",
    "odds", "pickcenter", "ahh", "bbav", "bbmx", "1xb", "bfd",
)


@dataclass(frozen=True)
class MatchRecord:
    """單場已完場純足球紀錄（不含任何莊家賠率）。"""

    match_id: str
    league: str
    season: str
    match_date: str  # YYYY-MM-DD
    home_team: str   # canonical_team_id
    away_team: str   # canonical_team_id
    home_goals: int
    away_goals: int
    home_xg: float | None = None
    away_xg: float | None = None
    home_shots: int | None = None
    away_shots: int | None = None
    home_sot: int | None = None
    away_sot: int | None = None
    home_corners: int | None = None
    away_corners: int | None = None
    home_fouls: int | None = None
    away_fouls: int | None = None
    home_yellow: int | None = None
    away_yellow: int | None = None
    home_red: int | None = None
    away_red: int | None = None
    home_possession: float | None = None
    away_possession: float | None = None
    source: str = "football-data"


@dataclass(frozen=True)
class PlayerSeasonStat:
    """單名球員全季表現統計（由 ESPN 陣容接口採集）。"""

    player_id: str
    name: str
    position: str  # G / D / M / F
    appearances: int
    sub_ins: int
    goals: int
    assists: int
    shots: int
    shots_on_target: int
    saves: int
    goals_conceded: int
    yellow_cards: int
    red_cards: int
    injured: bool = False
    injury_status: str = ""

    @property
    def starts(self) -> int:
        return max(0, self.appearances - self.sub_ins)


@dataclass
class UpcomingFixture:
    """未來或進行前賽事之純足球情報包（100% 不含賠率）。"""

    event_id: str
    league: str
    kickoff_utc: str
    match_date: str
    home_team: str
    away_team: str
    home_espn_id: str
    away_espn_id: str
    status: str  # pre / in / post
    venue: str = ""
    home_starters: list[str] = field(default_factory=list)
    away_starters: list[str] = field(default_factory=list)
    official_xi_confirmed: bool = False
    home_score: int | None = None
    away_score: int | None = None
    home_rest_days: float | None = None
    away_rest_days: float | None = None
    home_matches_14d: int | None = None
    away_matches_14d: int | None = None
    home_roster: list[PlayerSeasonStat] = field(default_factory=list)
    away_roster: list[PlayerSeasonStat] = field(default_factory=list)
    news_headlines: list[str] = field(default_factory=list)


def _http_get_text(url: str, timeout: int = 12) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8-sig", errors="replace")


def _parse_int(val: Any) -> int | None:
    if val is None or str(val).strip() == "":
        return None
    try:
        return int(float(str(val).strip()))
    except ValueError:
        return None


def _parse_float(val: Any) -> float | None:
    if val is None or str(val).strip() == "":
        return None
    try:
        return float(str(val).strip())
    except ValueError:
        return None


def _parse_fd_date(raw: str) -> str | None:
    s = raw.strip()
    for fmt in ("%d/%m/%Y", "%d/%m/%y", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def sanitize_no_odds_dict(raw: dict[str, Any]) -> dict[str, Any]:
    """安全過濾器：移除任何疑似賠率或莊家欄位，防止數據洩漏。"""
    clean: dict[str, Any] = {}
    for k, v in raw.items():
        kl = k.lower()
        if any(frag in kl for frag in FORBIDDEN_ODDS_KEY_FRAGMENTS):
            continue
        clean[k] = v
    return clean


def parse_football_data_csv(
    csv_text: str,
    league: str,
    season: str,
) -> list[MatchRecord]:
    """僅讀取純足球比賽欄位，完全丟棄所有莊家賠率欄位。"""
    records: list[MatchRecord] = []
    reader = csv.DictReader(io.StringIO(csv_text))
    for row in reader:
        # 嚴格白名單過濾
        safe = {k: row[k] for k in ALLOWED_FD_COLUMNS if k in row}
        m_date = _parse_fd_date(safe.get("Date", ""))
        h_raw = (safe.get("HomeTeam") or "").strip()
        a_raw = (safe.get("AwayTeam") or "").strip()
        hg = _parse_int(safe.get("FTHG"))
        ag = _parse_int(safe.get("FTAG"))
        if not m_date or not h_raw or not a_raw or hg is None or ag is None:
            continue
        h_id = canonical_team_id(h_raw)
        a_id = canonical_team_id(a_raw)
        rec = MatchRecord(
            match_id=f"{league}|{m_date}|{h_id}|{a_id}",
            league=league,
            season=season,
            match_date=m_date,
            home_team=h_id,
            away_team=a_id,
            home_goals=hg,
            away_goals=ag,
            home_xg=_parse_float(safe.get("HxG")),
            away_xg=_parse_float(safe.get("AxG")),
            home_shots=_parse_int(safe.get("HS")),
            away_shots=_parse_int(safe.get("AS")),
            home_sot=_parse_int(safe.get("HST")),
            away_sot=_parse_int(safe.get("AST")),
            home_corners=_parse_int(safe.get("HC")),
            away_corners=_parse_int(safe.get("AC")),
            home_fouls=_parse_int(safe.get("HF")),
            away_fouls=_parse_int(safe.get("AF")),
            home_yellow=_parse_int(safe.get("HY")),
            away_yellow=_parse_int(safe.get("AY")),
            home_red=_parse_int(safe.get("HR")),
            away_red=_parse_int(safe.get("AR")),
            source="football-data",
        )
        records.append(rec)
    return records


def sync_football_data_league(
    league: str,
    cache_dir: Path = CACHE_DIR,
    force_refresh: bool = False,
) -> list[MatchRecord]:
    """下載並快取單一聯賽多季純足球歷史資料（絕不儲存賠率欄）。"""
    cfg = load_leagues_config()["leagues"][league]
    fd_code = cfg.get("fd_code")
    if not fd_code:
        return []
    seasons = cfg["seasons_history"]
    out_dir = cache_dir / "fd" / league
    out_dir.mkdir(parents=True, exist_ok=True)

    all_records: list[MatchRecord] = []
    for season in seasons:
        cache_file = out_dir / f"{season}.json"
        if cache_file.exists() and not force_refresh:
            raw_list = json.loads(cache_file.read_text(encoding="utf-8"))
            all_records.extend(MatchRecord(**item) for item in raw_list)
            continue

        url = f"https://www.football-data.co.uk/mmz4281/{season}/{fd_code}.csv"
        try:
            csv_text = _http_get_text(url)
            recs = parse_football_data_csv(csv_text, league=league, season=season)
            cache_file.write_text(
                json.dumps([asdict(r) for r in recs], ensure_ascii=False),
                encoding="utf-8",
            )
            all_records.extend(recs)
        except Exception:
            if cache_file.exists():
                raw_list = json.loads(cache_file.read_text(encoding="utf-8"))
                all_records.extend(MatchRecord(**item) for item in raw_list)
    return all_records


ALLOWED_FD_EXTRA_COLUMNS = frozenset({"Country", "League", "Season", "Date", "Time", "Home", "Away", "HG", "AG"})


def parse_football_data_extra_csv(
    csv_text: str,
    league: str,
    cutoff_year: int = 2024,
) -> list[MatchRecord]:
    """解析 football-data.co.uk/new/*.csv（全球額外聯賽），嚴格白名單丟棄一切 PSCH/MaxCH 等賠率欄。"""
    records: list[MatchRecord] = []
    reader = csv.DictReader(io.StringIO(csv_text))
    for row in reader:
        safe = {k: row[k] for k in ALLOWED_FD_EXTRA_COLUMNS if k in row}
        m_date = _parse_fd_date(safe.get("Date", ""))
        if not m_date or int(m_date[:4]) < cutoff_year:
            continue
        h_raw = (safe.get("Home") or "").strip()
        a_raw = (safe.get("Away") or "").strip()
        hg = _parse_int(safe.get("HG"))
        ag = _parse_int(safe.get("AG"))
        if not h_raw or not a_raw or hg is None or ag is None:
            continue
        h_id = canonical_team_id(h_raw)
        a_id = canonical_team_id(a_raw)
        raw_season = str(safe.get("Season", "")).strip()
        season = "2627" if ("2026" in raw_season or m_date >= "2026-07-01") else "2526"
        records.append(
            MatchRecord(
                match_id=f"{league}|{m_date}|{h_id}|{a_id}",
                league=league,
                season=season,
                match_date=m_date,
                home_team=h_id,
                away_team=a_id,
                home_goals=hg,
                away_goals=ag,
                source="football-data-extra",
            )
        )
    return records


def sync_football_data_extra_league(
    league: str,
    cache_dir: Path = CACHE_DIR,
    force_refresh: bool = False,
) -> list[MatchRecord]:
    """下載並快取 football-data.co.uk/new/*.csv 全球聯賽純足球賽果（僅保留 2024 年至今，零賠率欄）。"""
    cfg = load_leagues_config()["leagues"][league]
    extra_code = cfg.get("fd_extra_code")
    if not extra_code:
        return []
    out_dir = cache_dir / "fd_extra"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_file = out_dir / f"{league}.json"
    if cache_file.exists() and not force_refresh:
        raw_list = json.loads(cache_file.read_text(encoding="utf-8"))
        return [MatchRecord(**item) for item in raw_list]

    url = f"https://www.football-data.co.uk/new/{extra_code}.csv"
    try:
        csv_text = _http_get_text(url, timeout=10)
        recs = parse_football_data_extra_csv(csv_text, league=league, cutoff_year=2024)
        cache_file.write_text(json.dumps([asdict(r) for r in recs], ensure_ascii=False), encoding="utf-8")
        return recs
    except Exception:
        if cache_file.exists():
            raw_list = json.loads(cache_file.read_text(encoding="utf-8"))
            return [MatchRecord(**item) for item in raw_list]
        return []


def fetch_espn_season_history(
    league: str,
    cache_dir: Path = CACHE_DIR,
    force_refresh: bool = False,
) -> list[MatchRecord]:
    """針對無 football-data CSV 之全球／洲際聯賽（如歐聯、亞冠、日職、澳職、美職等），由 ESPN 各隊賽程彙整本季純足球賽果。"""
    cfg = load_leagues_config()["leagues"][league]
    slug = cfg.get("espn_slug")
    if not slug:
        return []
    cache_file = cache_dir / "espn" / f"{league}_season_history.json"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    if cache_file.exists() and not force_refresh:
        raw_list = json.loads(cache_file.read_text(encoding="utf-8"))
        return [MatchRecord(**item) for item in raw_list]

    teams_data = json.loads(
        _http_get_text(f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/teams", timeout=8)
    )
    team_items = teams_data.get("sports", [{}])[0].get("leagues", [{}])[0].get("teams", [])
    by_eid: dict[str, MatchRecord] = {}

    for t_wrap in team_items:
        tid = str(t_wrap.get("team", {}).get("id", ""))
        if not tid:
            continue
        try:
            sch = json.loads(
                _http_get_text(
                    f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/teams/{tid}/schedule",
                    timeout=6,
                )
            )
        except Exception:
            continue
        for ev in sch.get("events", []):
            eid = str(ev.get("id", ""))
            if not eid or eid in by_eid:
                continue
            comp = (ev.get("competitions") or [{}])[0]
            state = comp.get("status", {}).get("type", {}).get("state", "")
            if state != "post":
                continue
            comps = comp.get("competitors", [])
            home_c = next((c for c in comps if c.get("homeAway") == "home"), None)
            away_c = next((c for c in comps if c.get("homeAway") == "away"), None)
            if not home_c or not away_c:
                continue
            h_sc = home_c.get("score")
            a_sc = away_c.get("score")
            hg = _parse_int(h_sc.get("value") if isinstance(h_sc, dict) else h_sc)
            ag = _parse_int(a_sc.get("value") if isinstance(a_sc, dict) else a_sc)
            if hg is None or ag is None:
                continue
            m_date = str(ev.get("date", ""))[:10]
            h_id = canonical_team_id(home_c["team"]["displayName"])
            a_id = canonical_team_id(away_c["team"]["displayName"])
            by_eid[eid] = MatchRecord(
                match_id=f"{league}|{m_date}|{h_id}|{a_id}",
                league=league,
                season="2627",
                match_date=m_date,
                home_team=h_id,
                away_team=a_id,
                home_goals=hg,
                away_goals=ag,
                source="espn-season",
            )

    records = sorted(by_eid.values(), key=lambda x: (x.match_date, x.home_team))
    cache_file.write_text(json.dumps([asdict(r) for r in records], ensure_ascii=False), encoding="utf-8")
    return records


def fetch_espn_recent_completed_matches(
    league: str,
    days_back: int = 8,
    cache_dir: Path = CACHE_DIR,
    force_refresh: bool = False,
    skip_keys: set[tuple[str, str, str]] | None = None,
) -> list[MatchRecord]:
    """由 ESPN 補齊最近數日剛完場、football-data 尚未更新嘅純足球賽果與技術統計。"""
    cfg = load_leagues_config()["leagues"][league]
    slug = cfg.get("espn_slug")
    if not slug:
        return []
    cache_file = cache_dir / "espn" / f"{league}_recent_completed.json"
    cache_file.parent.mkdir(parents=True, exist_ok=True)

    if cache_file.exists() and not force_refresh:
        raw_list = json.loads(cache_file.read_text(encoding="utf-8"))
        return [MatchRecord(**item) for item in raw_list]

    today = datetime.now(timezone.utc).date()
    all_events: list[dict[str, Any]] = []
    seen_ev_ids: set[str] = set()
    for d_off in range(days_back, -1, -1):
        day_s = (today - timedelta(days=d_off)).strftime("%Y%m%d")
        url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard?dates={day_s}"
        try:
            day_data = json.loads(_http_get_text(url, timeout=6))
            for ev in day_data.get("events", []):
                eid = str(ev.get("id", ""))
                if eid and eid not in seen_ev_ids:
                    seen_ev_ids.add(eid)
                    all_events.append(ev)
        except Exception:
            continue

    records: list[MatchRecord] = []
    for ev in all_events:
        comp = (ev.get("competitions") or [{}])[0]
        state = comp.get("status", {}).get("type", {}).get("state", "")
        if state != "post":
            continue
        comps = comp.get("competitors", [])
        home_c = next((c for c in comps if c.get("homeAway") == "home"), None)
        away_c = next((c for c in comps if c.get("homeAway") == "away"), None)
        if not home_c or not away_c:
            continue
        hg = _parse_int(home_c.get("score"))
        ag = _parse_int(away_c.get("score"))
        if hg is None or ag is None:
            continue

        m_date = str(ev.get("date", ""))[:10]
        h_id = canonical_team_id(home_c["team"]["displayName"])
        a_id = canonical_team_id(away_c["team"]["displayName"])

        # 若 football-data 已經收錄該場（含真實 HxG/AxG），無需重複打 ESPN summary API
        if skip_keys:
            d_obj = date.fromisoformat(m_date)
            if any(((d_obj + timedelta(days=dt)).isoformat(), h_id, a_id) in skip_keys for dt in (-1, 0, 1)):
                continue

        # 僅為新增完場賽事抽取純技術統計（完全無視 odds/pickcenter）
        h_stats: dict[str, Any] = {}
        a_stats: dict[str, Any] = {}
        try:
            sm = json.loads(
                _http_get_text(
                    f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/summary?event={ev['id']}",
                    timeout=6,
                )
            )
            for bt in sm.get("boxscore", {}).get("teams", []):
                tid_match = canonical_team_id(bt.get("team", {}).get("displayName", ""))
                smap = {s["name"]: s.get("displayValue") for s in bt.get("statistics", [])}
                if tid_match == h_id:
                    h_stats = smap
                elif tid_match == a_id:
                    a_stats = smap
        except Exception:
            pass

        records.append(
            MatchRecord(
                match_id=f"{league}|{m_date}|{h_id}|{a_id}",
                league=league,
                season="2627",
                match_date=m_date,
                home_team=h_id,
                away_team=a_id,
                home_goals=hg,
                away_goals=ag,
                home_xg=None,
                away_xg=None,
                home_shots=_parse_int(h_stats.get("totalShots")),
                away_shots=_parse_int(a_stats.get("totalShots")),
                home_sot=_parse_int(h_stats.get("shotsOnTarget")),
                away_sot=_parse_int(a_stats.get("shotsOnTarget")),
                home_corners=_parse_int(h_stats.get("wonCorners")),
                away_corners=_parse_int(a_stats.get("wonCorners")),
                home_fouls=_parse_int(h_stats.get("foulsCommitted")),
                away_fouls=_parse_int(a_stats.get("foulsCommitted")),
                home_yellow=_parse_int(h_stats.get("yellowCards")),
                away_yellow=_parse_int(a_stats.get("yellowCards")),
                home_red=_parse_int(h_stats.get("redCards")),
                away_red=_parse_int(a_stats.get("redCards")),
                home_possession=_parse_float(h_stats.get("possessionPct")),
                away_possession=_parse_float(a_stats.get("possessionPct")),
                source="espn",
            )
        )

    cache_file.write_text(
        json.dumps([asdict(r) for r in records], ensure_ascii=False),
        encoding="utf-8",
    )
    return records


def _shot_based_xg(shots: int | None, sot: int | None, corners: int | None) -> float | None:
    """由 ESPN 官方單場射門／射正／角球計算與 ratings.py 一致之射門合成 HxG/AxG。"""
    if shots is None or sot is None:
        return None
    off_target = max(0, shots - sot)
    c = float(corners) if corners is not None else 4.5
    val = 0.14 + 0.215 * float(sot) + 0.042 * float(off_target) + 0.032 * c
    return round(max(0.05, min(5.5, val)), 3)


def _load_boxscore_cache(path: Path = ESPN_BOXSCORE_CACHE_PATH) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _save_boxscore_cache(cache: dict[str, dict[str, Any]], path: Path = ESPN_BOXSCORE_CACHE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def sync_espn_season_boxscores(
    league: str,
    min_date: str = "2026-02-01",
    cache_path: Path = ESPN_BOXSCORE_CACHE_PATH,
    refresh_remote: bool = True,
    max_workers: int = 10,
) -> list[MatchRecord]:
    """增量抓取日職／澳職等聯賽之 ESPN 單場射門、射正、角球與紅黃牌統計，生成射門合成 xG 並永久快取。

    每次執行僅對「尚未快取」之新完場 event_id 呼叫 ESPN summary API，確保 GitHub Actions 1–3 秒內完成。
    """
    from concurrent.futures import ThreadPoolExecutor

    cfg = load_leagues_config()["leagues"].get(league) or {}
    slug = cfg.get("espn_slug")
    if not slug:
        return []

    cache = _load_boxscore_cache(cache_path)
    prefix = f"{league}:"

    if refresh_remote:
        try:
            teams_data = json.loads(
                _http_get_text(f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/teams", timeout=8)
            )
            team_items = teams_data.get("sports", [{}])[0].get("leagues", [{}])[0].get("teams", [])
            tids = [str(t.get("team", {}).get("id", "")) for t in team_items if t.get("team", {}).get("id")]

            def _fetch_sch(tid: str) -> list[dict[str, Any]]:
                try:
                    sch = json.loads(
                        _http_get_text(
                            f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/teams/{tid}/schedule",
                            timeout=6,
                        )
                    )
                    return sch.get("events") or []
                except Exception:
                    return []

            discovered: dict[str, dict[str, Any]] = {}
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                for evs in pool.map(_fetch_sch, tids):
                    for ev in evs:
                        eid = str(ev.get("id", ""))
                        if not eid or eid in discovered:
                            continue
                        comp = (ev.get("competitions") or [{}])[0]
                        if comp.get("status", {}).get("type", {}).get("state") != "post":
                            continue
                        m_date = str(ev.get("date", ""))[:10]
                        if not m_date or m_date < min_date:
                            continue
                        comps = comp.get("competitors", [])
                        home_c = next((c for c in comps if c.get("homeAway") == "home"), None)
                        away_c = next((c for c in comps if c.get("homeAway") == "away"), None)
                        if not home_c or not away_c:
                            continue
                        h_sc = home_c.get("score")
                        a_sc = away_c.get("score")
                        hg = _parse_int(h_sc.get("value") if isinstance(h_sc, dict) else h_sc)
                        ag = _parse_int(a_sc.get("value") if isinstance(a_sc, dict) else a_sc)
                        if hg is None or ag is None:
                            continue
                        discovered[eid] = {
                            "eid": eid,
                            "match_date": m_date,
                            "home_team": canonical_team_id(home_c["team"]["displayName"]),
                            "away_team": canonical_team_id(away_c["team"]["displayName"]),
                            "home_goals": hg,
                            "away_goals": ag,
                        }

            missing_eids = [eid for eid in discovered if (prefix + eid) not in cache]

            def _fetch_box(eid: str) -> tuple[str, dict[str, Any] | None]:
                meta = discovered[eid]
                h_stats: dict[str, Any] = {}
                a_stats: dict[str, Any] = {}
                try:
                    sm = json.loads(
                        _http_get_text(
                            f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/summary?event={eid}",
                            timeout=8,
                        )
                    )
                    for bt in sm.get("boxscore", {}).get("teams", []):
                        ha = bt.get("homeAway")
                        smap = {s["name"]: s.get("displayValue") for s in bt.get("statistics", [])}
                        if ha == "home":
                            h_stats = smap
                        elif ha == "away":
                            a_stats = smap
                        else:
                            tid_match = canonical_team_id(bt.get("team", {}).get("displayName", ""))
                            if tid_match == meta["home_team"]:
                                h_stats = smap
                            elif tid_match == meta["away_team"]:
                                a_stats = smap
                except Exception:
                    return eid, None

                hs = _parse_int(h_stats.get("totalShots"))
                as_ = _parse_int(a_stats.get("totalShots"))
                hst = _parse_int(h_stats.get("shotsOnTarget"))
                ast = _parse_int(a_stats.get("shotsOnTarget"))
                hc = _parse_int(h_stats.get("wonCorners"))
                ac = _parse_int(a_stats.get("wonCorners"))
                m_date = meta["match_date"]
                season = "2627" if m_date >= "2026-07-01" else "2526"
                rec = MatchRecord(
                    match_id=f"{league}|{m_date}|{meta['home_team']}|{meta['away_team']}",
                    league=league,
                    season=season,
                    match_date=m_date,
                    home_team=meta["home_team"],
                    away_team=meta["away_team"],
                    home_goals=meta["home_goals"],
                    away_goals=meta["away_goals"],
                    home_xg=_shot_based_xg(hs, hst, hc),
                    away_xg=_shot_based_xg(as_, ast, ac),
                    home_shots=hs,
                    away_shots=as_,
                    home_sot=hst,
                    away_sot=ast,
                    home_corners=hc,
                    away_corners=ac,
                    home_fouls=_parse_int(h_stats.get("foulsCommitted")),
                    away_fouls=_parse_int(a_stats.get("foulsCommitted")),
                    home_yellow=_parse_int(h_stats.get("yellowCards")),
                    away_yellow=_parse_int(a_stats.get("yellowCards")),
                    home_red=_parse_int(h_stats.get("redCards")),
                    away_red=_parse_int(a_stats.get("redCards")),
                    home_possession=_parse_float(h_stats.get("possessionPct")),
                    away_possession=_parse_float(a_stats.get("possessionPct")),
                    source="espn-stats",
                )
                return eid, asdict(rec)

            changed = False
            if missing_eids:
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    for eid, payload in pool.map(_fetch_box, missing_eids):
                        if payload is not None:
                            cache[prefix + eid] = payload
                            changed = True
            if changed:
                _save_boxscore_cache(cache, cache_path)
        except Exception:
            pass

    out: list[MatchRecord] = []
    for k, v in cache.items():
        if not k.startswith(prefix):
            continue
        try:
            # 強制重新正規化隊名（若 team_names 字典更新過，歷史快取立即自動對齊）
            h_id = canonical_team_id(str(v.get("home_team", "")))
            a_id = canonical_team_id(str(v.get("away_team", "")))
            item = dict(v)
            item["home_team"] = h_id
            item["away_team"] = a_id
            item["match_id"] = f"{league}|{item['match_date']}|{h_id}|{a_id}"
            out.append(MatchRecord(**item))
        except Exception:
            continue
    return sorted(out, key=lambda x: (x.match_date, x.home_team, x.away_team))


def load_merged_league_history(
    league: str,
    cache_dir: Path = CACHE_DIR,
    include_espn_recent: bool = True,
    force_refresh: bool = False,
) -> list[MatchRecord]:
    """合併 football-data 主庫／全球額外庫、ESPN 完整射門統計庫及最新剛完場賽果，按日期排序並去重。"""
    cfg = load_leagues_config()["leagues"][league]
    if cfg.get("fd_code"):
        base_recs = sync_football_data_league(league, cache_dir=cache_dir, force_refresh=force_refresh)
    elif cfg.get("fd_extra_code"):
        base_recs = sync_football_data_extra_league(league, cache_dir=cache_dir, force_refresh=force_refresh)
    else:
        base_recs = fetch_espn_season_history(league, cache_dir=cache_dir, force_refresh=force_refresh)

    by_key: dict[tuple[str, str, str], MatchRecord] = {}
    for r in base_recs:
        h_id = canonical_team_id(r.home_team)
        a_id = canonical_team_id(r.away_team)
        if h_id != r.home_team or a_id != r.away_team:
            r = MatchRecord(**{**asdict(r), "home_team": h_id, "away_team": a_id, "match_id": f"{league}|{r.match_date}|{h_id}|{a_id}"})
        by_key[(r.match_date, r.home_team, r.away_team)] = r

    # 亞太晏晝主戰場（日職 J1 / 澳職 A-League）：以 ESPN 單場射門／射正／角球合成 xG 覆寫純入球紀錄
    if league in ESPN_STATS_LEAGUES and cfg.get("espn_slug"):
        try:
            box_recs = sync_espn_season_boxscores(
                league,
                refresh_remote=bool(include_espn_recent or force_refresh),
            )
            for br in box_recs:
                d_obj = date.fromisoformat(br.match_date)
                matched_key = None
                for delta in (0, -1, 1):
                    chk = ((d_obj + timedelta(days=delta)).isoformat(), br.home_team, br.away_team)
                    if chk in by_key:
                        matched_key = chk
                        break
                if matched_key is not None:
                    # 保留更高精度（具射門與合成 xG）之 ESPN 單場統計紀錄
                    del by_key[matched_key]
                by_key[(br.match_date, br.home_team, br.away_team)] = br
        except Exception:
            pass

    if include_espn_recent and cfg.get("espn_slug") and league not in ESPN_STATS_LEAGUES:
        try:
            espn_recs = fetch_espn_recent_completed_matches(
                league,
                cache_dir=cache_dir,
                force_refresh=force_refresh,
                skip_keys=set(by_key.keys()),
            )
            for er in espn_recs:
                d_obj = date.fromisoformat(er.match_date)
                dup = False
                for delta in (-1, 0, 1):
                    chk = (d_obj + timedelta(days=delta)).isoformat()
                    if (chk, er.home_team, er.away_team) in by_key:
                        dup = True
                        break
                if not dup:
                    by_key[(er.match_date, er.home_team, er.away_team)] = er
        except Exception:
            pass

    merged = sorted(by_key.values(), key=lambda x: (x.match_date, x.home_team, x.away_team))
    return merged


def scan_daily_global_fixtures(
    days_ahead: int = 2,
    tiers: tuple[str, ...] = ("core_top5", "europe_extended", "global_fd_extra", "global_espn"),
    enrich_details: bool = True,
    cache_dir: Path = CACHE_DIR,
    force_refresh: bool = False,
) -> dict[str, list[UpcomingFixture]]:
    """並發掃描全部 36 個全球主流聯賽未來 `days_ahead` 日內未開波賽事（覆蓋馬會絕大部分每日賽程）。"""
    from concurrent.futures import ThreadPoolExecutor

    leagues_cfg = load_leagues_config()["leagues"]
    target_leagues = [
        lg for lg, meta in leagues_cfg.items()
        if meta.get("tier") in tiers and meta.get("espn_slug")
    ]

    def _scan_one(lg: str) -> tuple[str, list[UpcomingFixture]]:
        try:
            # 先快速拉賽程清單（未開波場次）
            raw = fetch_upcoming_fixtures(
                lg, days_ahead=days_ahead, enrich_details=False, cache_dir=cache_dir, force_refresh=force_refresh
            )
            upcoming = [fx for fx in raw if fx.status != "post"]
            if not upcoming:
                return (lg, [])
            if enrich_details:
                # 僅對確有賽程嘅聯賽抓正選／球員統計／休息日數
                full = fetch_upcoming_fixtures(
                    lg, days_ahead=days_ahead, enrich_details=True, cache_dir=cache_dir, force_refresh=force_refresh
                )
                return (lg, [fx for fx in full if fx.status != "post"])
            return (lg, upcoming)
        except Exception:
            return (lg, [])

    results: dict[str, list[UpcomingFixture]] = {}
    with ThreadPoolExecutor(max_workers=10) as pool:
        for lg, fxs in pool.map(_scan_one, target_leagues):
            if fxs:
                results[lg] = fxs
    return results


def fetch_espn_team_roster(
    league: str,
    espn_team_id: str,
    cache_dir: Path = CACHE_DIR,
    force_refresh: bool = False,
) -> list[PlayerSeasonStat]:
    """採集球隊全部球員本季實戰數據（正選次數、入球、助攻、射正、撲救、傷停）。"""
    slug = load_leagues_config()["leagues"][league]["espn_slug"]
    cache_file = cache_dir / "espn" / "rosters" / f"{league}_{espn_team_id}.json"
    cache_file.parent.mkdir(parents=True, exist_ok=True)

    if cache_file.exists() and not force_refresh:
        raw = json.loads(cache_file.read_text(encoding="utf-8"))
        return [PlayerSeasonStat(**p) for p in raw]

    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/teams/{espn_team_id}/roster"
    data = json.loads(_http_get_text(url))
    players: list[PlayerSeasonStat] = []
    for ath in data.get("athletes", []):
        smap: dict[str, float] = {}
        for cat in ath.get("statistics", {}).get("splits", {}).get("categories", []):
            for st in cat.get("stats", []):
                if st.get("value") is not None:
                    smap[st["name"]] = float(st["value"])
        injs = ath.get("injuries", []) or []
        inj_status = str(injs[0].get("status", "")) if injs else ""
        players.append(
            PlayerSeasonStat(
                player_id=str(ath.get("id", "")),
                name=str(ath.get("displayName", "")),
                position=str(ath.get("position", {}).get("abbreviation", "M")),
                appearances=int(smap.get("appearances", 0)),
                sub_ins=int(smap.get("subIns", 0)),
                goals=int(smap.get("totalGoals", 0)),
                assists=int(smap.get("goalAssists", 0)),
                shots=int(smap.get("totalShots", 0)),
                shots_on_target=int(smap.get("shotsOnTarget", 0)),
                saves=int(smap.get("saves", 0)),
                goals_conceded=int(smap.get("goalsConceded", 0)),
                yellow_cards=int(smap.get("yellowCards", 0)),
                red_cards=int(smap.get("redCards", 0)),
                injured=len(injs) > 0,
                injury_status=inj_status,
            )
        )

    cache_file.write_text(
        json.dumps([asdict(p) for p in players], ensure_ascii=False),
        encoding="utf-8",
    )
    return players


def fetch_espn_team_rest_profile(
    league: str,
    espn_team_id: str,
    reference_date_str: str,
    cache_dir: Path = CACHE_DIR,
    force_refresh: bool = False,
) -> tuple[float | None, int]:
    """由球隊賽程表計算距離上一場之精準休息日數，以及近 14 日作賽密度。"""
    slug = load_leagues_config()["leagues"][league]["espn_slug"]
    cache_file = cache_dir / "espn" / "schedules" / f"{league}_{espn_team_id}.json"
    cache_file.parent.mkdir(parents=True, exist_ok=True)

    if cache_file.exists() and not force_refresh:
        data = json.loads(cache_file.read_text(encoding="utf-8"))
    else:
        url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/teams/{espn_team_id}/schedule"
        data = json.loads(_http_get_text(url))
        cache_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    ref_date = date.fromisoformat(reference_date_str[:10])
    prior_dates: list[date] = []
    for ev in data.get("events", []):
        ev_date_str = str(ev.get("date", ""))[:10]
        if not ev_date_str:
            continue
        ev_d = date.fromisoformat(ev_date_str)
        if ev_d < ref_date:
            prior_dates.append(ev_d)

    if not prior_dates:
        return (None, 0)
    last_match = max(prior_dates)
    rest_days = float((ref_date - last_match).days)
    recent_14d = sum(1 for d in prior_dates if (ref_date - d).days <= 14)
    return (rest_days, recent_14d)


def fetch_upcoming_fixtures(
    league: str,
    days_ahead: int = 3,
    enrich_details: bool = True,
    cache_dir: Path = CACHE_DIR,
    force_refresh: bool = False,
) -> list[UpcomingFixture]:
    """獲取未來數日歐洲五大聯賽賽程及官方正選／球員統計／休息日數情報包（完全不碰賠率）。"""
    slug = load_leagues_config()["leagues"][league]["espn_slug"]
    today = datetime.now(timezone.utc).date()
    all_events: list[dict[str, Any]] = []
    seen_ev_ids: set[str] = set()
    for d_off in range(0, days_ahead + 1):
        day_s = (today + timedelta(days=d_off)).strftime("%Y%m%d")
        url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard?dates={day_s}"
        try:
            day_data = json.loads(_http_get_text(url, timeout=6))
            for ev in day_data.get("events", []):
                eid = str(ev.get("id", ""))
                if eid and eid not in seen_ev_ids:
                    seen_ev_ids.add(eid)
                    all_events.append(ev)
        except Exception:
            continue

    fixtures: list[UpcomingFixture] = []
    for ev in all_events:
        comp = (ev.get("competitions") or [{}])[0]
        state = comp.get("status", {}).get("type", {}).get("state", "pre")
        comps = comp.get("competitors", [])
        home_c = next((c for c in comps if c.get("homeAway") == "home"), None)
        away_c = next((c for c in comps if c.get("homeAway") == "away"), None)
        if not home_c or not away_c:
            continue

        kickoff = str(ev.get("date", ""))
        m_date = kickoff[:10]
        h_name = home_c["team"]["displayName"]
        a_name = away_c["team"]["displayName"]
        h_id = canonical_team_id(h_name)
        a_id = canonical_team_id(a_name)
        h_espn_id = str(home_c["team"]["id"])
        a_espn_id = str(away_c["team"]["id"])
        venue = str(comp.get("venue", {}).get("fullName", ""))

        fx = UpcomingFixture(
            event_id=str(ev["id"]),
            league=league,
            kickoff_utc=kickoff,
            match_date=m_date,
            home_team=h_id,
            away_team=a_id,
            home_espn_id=h_espn_id,
            away_espn_id=a_espn_id,
            status=state,
            venue=venue,
            home_score=_parse_int(home_c.get("score")) if state != "pre" else None,
            away_score=_parse_int(away_c.get("score")) if state != "pre" else None,
        )

        if enrich_details:
            # 1. 官方正選名單與賽前新聞（強制丟棄 odds / pickcenter）
            try:
                sm_raw = json.loads(
                    _http_get_text(
                        f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/summary?event={ev['id']}"
                    )
                )
                sm = sanitize_no_odds_dict(sm_raw)
                for r_block in sm.get("rosters", []):
                    t_cid = canonical_team_id(r_block.get("team", {}).get("displayName", ""))
                    starters = [
                        a["athlete"]["displayName"]
                        for a in r_block.get("roster", [])
                        if a.get("starter") and a.get("athlete", {}).get("displayName")
                    ]
                    if t_cid == h_id:
                        fx.home_starters = starters
                    elif t_cid == a_id:
                        fx.away_starters = starters
                fx.official_xi_confirmed = (len(fx.home_starters) == 11 and len(fx.away_starters) == 11)
                for art in (sm.get("news", {}) or {}).get("articles", [])[:3]:
                    hl = str(art.get("headline", "")).strip()
                    if hl:
                        fx.news_headlines.append(hl)
            except Exception:
                pass

            # 2. 球員全季統計＋傷停名單
            try:
                fx.home_roster = fetch_espn_team_roster(
                    league, h_espn_id, cache_dir=cache_dir, force_refresh=force_refresh
                )
                fx.away_roster = fetch_espn_team_roster(
                    league, a_espn_id, cache_dir=cache_dir, force_refresh=force_refresh
                )
            except Exception:
                pass

            # 3. 精準休息日數與 14 日作賽密度
            try:
                fx.home_rest_days, fx.home_matches_14d = fetch_espn_team_rest_profile(
                    league, h_espn_id, m_date, cache_dir=cache_dir, force_refresh=force_refresh
                )
                fx.away_rest_days, fx.away_matches_14d = fetch_espn_team_rest_profile(
                    league, a_espn_id, m_date, cache_dir=cache_dir, force_refresh=force_refresh
                )
            except Exception:
                pass

        fixtures.append(fx)
    return fixtures
