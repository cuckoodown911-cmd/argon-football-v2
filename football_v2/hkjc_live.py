"""實時香港賽馬會（HKJC）GraphQL 賠率抓取模組。

僅於純足球模型預測完成後用作「賠率審計與正 EV 計算」，絕不回流至純足球評分。
"""

from __future__ import annotations

import gzip
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from football_v2 import CONFIG_DIR

HKJC_GRAPHQL_URL = "https://info.cld.hkjc.com/graphql/base/"
HKJC_QUERY_PATH = CONFIG_DIR / "hkjc_matches_query.graphql"

# HKJC 英文聯賽名 -> Argon config/leagues.json 聯賽代碼
HKJC_TOURNAMENT_MAP: dict[str, str] = {
    "English Premier League": "EPL",
    "English Championship": "CHAMPIONSHIP",
    "English League 1": "LEAGUE1",
    "English League 2": "LEAGUE2",
    "German Division 1": "BUNDESLIGA",
    "German Division 2": "BUNDESLIGA2",
    "Spanish Division 1": "LALIGA",
    "Spanish Division 2": "SEGUNDA",
    "Italian Division 1": "SERIEA",
    "Italian Division 2": "SERIEB",
    "French Division 1": "LIGUE1",
    "French Division 2": "LIGUE2",
    "Dutch Division 1": "EREDIVISIE",
    "Portuguese Premier": "LIGA_PORTUGAL",
    "Scottish Premier": "SCOTLAND",
    "Belgian Division 1": "BELGIUM",
    "Turkish Super League": "TURKEY",
    "Greek Super League": "GREECE",
    "Japanese Division 1": "JLEAGUE",
    "US Major League Soccer": "MLS",
    "Mexican Premier": "LIGAMX",
    "Brazilian Division 1": "BRASILEIRAO",
    "Argentine Division 1": "ARGENTINA",
    "Austrian Division 1": "AUSTRIA",
    "Danish Division 1": "DENMARK",
    "Norwegian Division 1": "NORWAY",
    "Swedish Division 1": "SWEDEN",
    "Swiss Super League": "SWITZERLAND",
    "Australian Division 1": "ALEAGUE",
    "A-League Men": "ALEAGUE",
    "Australian A-League": "ALEAGUE",
    "Saudi Pro League": "SAUDI",
    "UEFA Champions League": "UCL",
    "UEFA Europa League": "UEL",
    "UEFA Conference League": "UECL",
    "AFC Champions League Elite": "ACL",
}


def parse_hkjc_line(cond: str | None) -> float | None:
    """將馬會盤口字串（如 '2.5/3.0'、'0.0/-0.5'、'+1.0'）解析為標準數值盤口。"""
    if not cond:
        return None
    text = str(cond).strip().replace(" ", "")
    if not text:
        return None
    parts = text.split("/")
    try:
        vals = [float(p.replace("+", "")) for p in parts]
        return sum(vals) / len(vals)
    except ValueError:
        return None


def fetch_hkjc_live_matches(
    odds_types: tuple[str, ...] = ("HAD", "HDC", "HIL"),
    timeout: int = 20,
    max_retries: int = 3,
    retry_delays: tuple[float, ...] = (2.0, 5.0),
) -> list[dict[str, Any]]:
    """拉取全部當前開盤的馬會足球賽事及實時賠率（HAD / HDC / HIL），內置短暫 403/429/5xx 退避重試。"""
    query_str = HKJC_QUERY_PATH.read_text(encoding="utf-8").strip()
    payload = json.dumps(
        {
            "operationName": "matchList",
            "variables": {
                "startIndex": None,
                "endIndex": None,
                "fbOddsTypes": list(odds_types),
                "fbOddsTypesM": list(odds_types),
                "inplayOnly": False,
                "featuredMatchesOnly": False,
                "frontEndIds": None,
                "earlySettlementOnly": False,
                "showAllMatch": False,
                "tournIds": None,
                "tournProfileId": None,
                "subType": None,
                "startDate": None,
                "endDate": None,
                "matchIds": None,
                "oddsType": None,
            },
            "query": query_str,
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        HKJC_GRAPHQL_URL,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "en-US,en;q=0.9,zh-HK;q=0.8",
            "Accept-Encoding": "gzip",
            "Origin": "https://bet.hkjc.com",
            "Referer": "https://bet.hkjc.com/",
            "User-Agent": (
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
            ),
        },
    )
    retryable_codes = {403, 408, 429, 500, 502, 503, 504}
    raw: bytes | None = None
    last_exc: Exception | None = None
    attempts = max(1, int(max_retries))
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
            break
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code not in retryable_codes or attempt >= attempts - 1:
                raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_exc = exc
            if attempt >= attempts - 1:
                raise
        delay = retry_delays[min(attempt, len(retry_delays) - 1)] if retry_delays else 0.0
        if delay > 0:
            time.sleep(delay)

    if raw is None:
        raise last_exc or RuntimeError("HKJC GraphQL empty response")
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    data = json.loads(raw.decode("utf-8"))
    if "errors" in data and data["errors"]:
        raise RuntimeError(f"HKJC GraphQL error: {data['errors']}")

    raw_matches = (data.get("data") or {}).get("matches") or []
    out: list[dict[str, Any]] = []
    for x in raw_matches:
        tourn = x.get("tournament") or {}
        home = x.get("homeTeam") or {}
        away = x.get("awayTeam") or {}
        # HKJC GraphQL fields are snake_case (name_en / name_ch)
        tourn_en = tourn.get("name_en") or tourn.get("nameEN") or ""
        tourn_ch = tourn.get("name_ch") or tourn.get("nameCH") or ""
        home_en = home.get("name_en") or home.get("nameEN") or ""
        home_ch = home.get("name_ch") or home.get("nameCH") or ""
        away_en = away.get("name_en") or away.get("nameEN") or ""
        away_ch = away.get("name_ch") or away.get("nameCH") or ""

        pools: dict[str, list[dict[str, Any]]] = {}
        for pl in x.get("foPools") or []:
            ot = pl.get("oddsType")
            if not ot:
                continue
            lines: list[dict[str, Any]] = []
            for ln in pl.get("lines") or []:
                combs: dict[str, float] = {}
                for c in ln.get("combinations") or []:
                    key = c.get("str")
                    val = c.get("currentOdds")
                    if key and val:
                        try:
                            combs[str(key)] = float(val)
                        except (TypeError, ValueError):
                            pass
                lines.append(
                    {
                        "cond": ln.get("condition") or "",
                        "main": bool(ln.get("main")),
                        "combs": combs,
                    }
                )
            pools[str(ot)] = lines

        out.append(
            {
                "fid": str(x.get("frontEndId") or ""),
                "match_id": str(x.get("id") or ""),
                "kickOffTime": str(x.get("kickOffTime") or ""),
                "status": str(x.get("status") or ""),
                "tourn_en": tourn_en,
                "tourn_ch": tourn_ch,
                "league": HKJC_TOURNAMENT_MAP.get(tourn_en),
                "home_en": home_en,
                "home_ch": home_ch,
                "away_en": away_en,
                "away_ch": away_ch,
                "pools": pools,
            }
        )
    return out
