"""第四層（決策層）：全球尖端市場先驗（ESPN Global Sharp Market）＋ 馬會雙邊去水與資金流向引擎。

嚴格隔離紀律：
- 第一至第三層（`ingestion.py` / `ratings.py` / `intelligence.py` / `predictor.py`）保持 100% 純足球零賠率。
- 本模組僅於第四層落注決策（`autopilot.py`）使用，專門破解 Winner's Curse（模型盲區選擇偏差）：
  1. 馬會同盤雙邊 Power-Devig 去水（精準計算 `HAD` 11–13% 抽水 vs `HDC` / `HIL` 6.5–7.5% 低抽水池之真實市場機率）。
  2. 免費免金鑰抓取 ESPN 公開全球盤口（`moneyline` / `pointSpread` / `total` 之初盤 `open` 與即市 `close`），
     提取全球市場真實去水機率與即市資金流向（Global Steam = `curr_p - open_p`）。
  3. 兩階段貝葉斯後驗融合（Two-Stage Benter / Starlizard Posterior）：
     以 `win_share_post = w_model * win_share_model + (1 - w_model) * p_market_ref` 計算真實後驗期望值
     `post_ev_pct = (1 - push_weight) * (win_share_post * odds - 1) * 100%`（精確兼容整盤／半盤／四分盤），
     專門捕捉「純足球模型 ＋ 全球尖端盤共識」一致認為香港馬會滯後／定錯價之高價值盤口。
"""

from __future__ import annotations

import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import Any

from football_v2.learning_ledger import power_devig_1x2
from football_v2.lineup_guard import ESPN_BASE, USER_AGENT, _teams_match

_GLOBAL_SCOREBOARD_CACHE: dict[tuple[str, str], dict[str, Any] | None] = {}


def american_to_decimal(raw: Any) -> float | None:
    """將美式賠率（如 '-120', '+255', 105.0, 'EVEN'）轉換為歐洲十進制賠率。"""
    if raw is None:
        return None
    s = str(raw).strip().upper()
    if not s:
        return None
    if s in ("EVEN", "EV", "PK"):
        return 2.0
    try:
        val = float(s.replace("+", ""))
    except ValueError:
        return None
    if abs(val) < 1e-9:
        return None
    # 若本身已是十進制賠率（例如 1.05 ~ 25.0 且小於 100）
    if 1.01 <= val < 80.0 and not str(raw).strip().startswith(("+", "-")):
        return round(val, 4)
    if val >= 100.0:
        return round(1.0 + val / 100.0, 4)
    if val <= -100.0:
        return round(1.0 + 100.0 / abs(val), 4)
    return None


def power_devig_two_way(odds_a: Any, odds_b: Any) -> tuple[float, float, float] | None:
    """雙邊盤口（亞洲讓球 HDC ／ 大小球 HIL）Power-Method 去水，回傳 (p_a, p_b, vig_pct)。"""
    try:
        oa = float(odds_a)
        ob = float(odds_b)
    except (TypeError, ValueError):
        return None
    if oa <= 1.01 or ob <= 1.01:
        return None
    inv_a, inv_b = 1.0 / oa, 1.0 / ob
    overround = inv_a + inv_b
    vig_pct = round((overround - 1.0) * 100.0, 2)
    if overround <= 1.0001:
        s = max(1e-9, overround)
        return (round(inv_a / s, 5), round(inv_b / s, 5), max(0.0, vig_pct))

    lo, hi = 0.5, 4.0
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        if (inv_a ** mid + inv_b ** mid) > 1.0:
            lo = mid
        else:
            hi = mid
    k = 0.5 * (lo + hi)
    pa = inv_a ** k
    pb = inv_b ** k
    s = max(1e-9, pa + pb)
    return (round(pa / s, 5), round(pb / s, 5), vig_pct)


def extract_hkjc_devig_and_vig(
    m: dict[str, Any],
    market: str,
    side: str,
    cond: str = "0.0",
) -> dict[str, float | None]:
    """提取馬會該盤口同線雙邊／三邊去水後之真實市場隱含機率與抽水率 %。"""
    pools = m.get("pools") or {}
    if market == "HAD":
        had_c = ((pools.get("HAD") or [{}])[0].get("combs") or {})
        oh, od, oa = had_c.get("H"), had_c.get("D"), had_c.get("A")
        probs = power_devig_1x2(oh, od, oa)
        if not probs:
            return {"p_hkjc": None, "vig_pct": None}
        vig = round(((1.0 / float(oh)) + (1.0 / float(od)) + (1.0 / float(oa)) - 1.0) * 100.0, 2)
        idx = {"H": 0, "D": 1, "A": 2}.get(side, 0)
        return {"p_hkjc": probs[idx], "vig_pct": vig}

    if market == "HDC":
        for ln in pools.get("HDC") or []:
            if str(ln.get("cond") or "") == str(cond):
                combs = ln.get("combs") or {}
                res = power_devig_two_way(combs.get("H"), combs.get("A"))
                if res:
                    return {"p_hkjc": res[0] if side == "H" else res[1], "vig_pct": res[2]}
        return {"p_hkjc": None, "vig_pct": None}

    if market == "HIL":
        for ln in pools.get("HIL") or []:
            if str(ln.get("cond") or "") == str(cond):
                combs = ln.get("combs") or {}
                res = power_devig_two_way(combs.get("H"), combs.get("L"))
                if res:
                    return {"p_hkjc": res[0] if side == "Over" else res[1], "vig_pct": res[2]}
        return {"p_hkjc": None, "vig_pct": None}

    return {"p_hkjc": None, "vig_pct": None}


def ensure_opening_odds_recorded(
    state: dict[str, Any],
    all_hkjc: list[dict[str, Any]],
    now_utc: datetime,
    now_hkt_str: str,
) -> None:
    """於每次巡邏起首即鎖定所有未開波賽事之初盤雙邊賠率（HAD / HDC / HIL），供計算馬會資金流向 Steam。"""
    raw_open: dict[str, dict[str, Any]] = state.setdefault("raw_odds_open", {})
    for fid in list(raw_open.keys()):
        ko_s = str(raw_open[fid].get("kickOffTime") or "")
        try:
            ko_dt = datetime.fromisoformat(ko_s.replace("Z", "+00:00")).astimezone(timezone.utc)
        except Exception:
            ko_dt = None
        if not ko_dt or ko_dt <= now_utc - timedelta(hours=3):
            del raw_open[fid]

    for m in all_hkjc:
        fid = str(m.get("fid") or "")
        if not fid:
            continue
        pools = m.get("pools") or {}
        had_c = dict(((pools.get("HAD") or [{}])[0].get("combs") or {}))
        hil_u = {
            str(ln.get("cond", "")): (ln.get("combs") or {}).get("L")
            for ln in (pools.get("HIL") or [])
            if ln.get("cond") and (ln.get("combs") or {}).get("L") is not None
        }
        hil_o = {
            str(ln.get("cond", "")): (ln.get("combs") or {}).get("H")
            for ln in (pools.get("HIL") or [])
            if ln.get("cond") and (ln.get("combs") or {}).get("H") is not None
        }
        hdc_o = {
            f"{ln.get('cond', '')}:{s_k}": val
            for ln in (pools.get("HDC") or [])
            for s_k, val in (ln.get("combs") or {}).items()
            if ln.get("cond") and val is not None
        }
        if fid not in raw_open:
            raw_open[fid] = {
                "kickOffTime": m.get("kickOffTime", ""),
                "first_seen_hkt": now_hkt_str,
                "had": had_c,
                "hil_u": hil_u,
                "hil_o": hil_o,
                "hdc": hdc_o,
            }
        else:
            ro = raw_open[fid]
            if not ro.get("had") and had_c:
                ro["had"] = had_c
            ro.setdefault("hil_u", {}).update({k: v for k, v in hil_u.items() if k not in ro.get("hil_u", {})})
            ro.setdefault("hil_o", {}).update({k: v for k, v in hil_o.items() if k not in ro.get("hil_o", {})})
            ro.setdefault("hdc", {}).update({k: v for k, v in hdc_o.items() if k not in ro.get("hdc", {})})


def compute_hkjc_opening_steam(
    state: dict[str, Any] | None,
    fid: str,
    market: str,
    side: str,
    cond: str,
    p_hkjc_curr: float | None,
) -> float | None:
    """計算馬會該盤口由初盤至當刻之去水機率變化（正值 = 資金流入支持我方；負值 = 逆向走水）。"""
    if not state or p_hkjc_curr is None:
        return None
    ro = (state.get("raw_odds_open") or {}).get(str(fid))
    if not isinstance(ro, dict):
        return None
    p_open: float | None = None
    if market == "HAD":
        had = ro.get("had") or {}
        probs = power_devig_1x2(had.get("H"), had.get("D"), had.get("A"))
        if probs:
            p_open = probs[{"H": 0, "D": 1, "A": 2}.get(side, 0)]
    elif market == "HDC":
        hdc = ro.get("hdc") or {}
        res = power_devig_two_way(hdc.get(f"{cond}:H"), hdc.get(f"{cond}:A"))
        if res:
            p_open = res[0] if side == "H" else res[1]
    elif market == "HIL":
        hu = (ro.get("hil_u") or {}).get(str(cond))
        ho = (ro.get("hil_o") or {}).get(str(cond))
        res = power_devig_two_way(ho, hu)
        if res:
            p_open = res[0] if side == "Over" else res[1]
    if p_open is None:
        return None
    return round(p_hkjc_curr - p_open, 4)


def _parse_espn_odds_node(od: dict[str, Any]) -> dict[str, Any]:
    """解析單場 ESPN scoreboard odds[0] 節點，回傳去水後之 1X2 / AH / OU 初盤、即市機率與全球資金流向 Steam。"""
    out: dict[str, Any] = {}

    # 1. 1X2 Moneyline
    ml = od.get("moneyline") or {}
    h_open = american_to_decimal(((ml.get("home") or {}).get("open") or {}).get("odds"))
    d_open = american_to_decimal(((ml.get("draw") or {}).get("open") or {}).get("odds"))
    a_open = american_to_decimal(((ml.get("away") or {}).get("open") or {}).get("odds"))
    h_curr = american_to_decimal(((ml.get("home") or {}).get("close") or {}).get("odds")) or american_to_decimal((od.get("homeTeamOdds") or {}).get("moneyLine"))
    d_curr = american_to_decimal(((ml.get("draw") or {}).get("close") or {}).get("odds")) or american_to_decimal((od.get("drawOdds") or {}).get("moneyLine"))
    a_curr = american_to_decimal(((ml.get("away") or {}).get("close") or {}).get("odds")) or american_to_decimal((od.get("awayTeamOdds") or {}).get("moneyLine"))

    p_curr_1x2 = power_devig_1x2(h_curr, d_curr, a_curr)
    p_open_1x2 = power_devig_1x2(h_open, d_open, a_open)
    if p_curr_1x2:
        out["1x2_curr"] = {"H": p_curr_1x2[0], "D": p_curr_1x2[1], "A": p_curr_1x2[2]}
        if p_open_1x2:
            out["1x2_open"] = {"H": p_open_1x2[0], "D": p_open_1x2[1], "A": p_open_1x2[2]}
            out["1x2_steam"] = {
                "H": round(p_curr_1x2[0] - p_open_1x2[0], 4),
                "D": round(p_curr_1x2[1] - p_open_1x2[1], 4),
                "A": round(p_curr_1x2[2] - p_open_1x2[2], 4),
            }

    # 2. Total Over/Under
    tot = od.get("total") or {}
    ou_line = od.get("overUnder")
    try:
        ou_line_f = float(ou_line) if ou_line is not None else None
    except (TypeError, ValueError):
        ou_line_f = None
    ov_open = american_to_decimal(((tot.get("over") or {}).get("open") or {}).get("odds"))
    un_open = american_to_decimal(((tot.get("under") or {}).get("open") or {}).get("odds"))
    ov_curr = american_to_decimal(((tot.get("over") or {}).get("close") or {}).get("odds")) or american_to_decimal(od.get("overOdds"))
    un_curr = american_to_decimal(((tot.get("under") or {}).get("close") or {}).get("odds")) or american_to_decimal(od.get("underOdds"))
    p_ou_c = power_devig_two_way(ov_curr, un_curr)
    p_ou_o = power_devig_two_way(ov_open, un_open)
    if ou_line_f is not None and p_ou_c:
        out["ou_line"] = ou_line_f
        out["ou_curr"] = {"Over": p_ou_c[0], "Under": p_ou_c[1]}
        if p_ou_o:
            out["ou_steam"] = {
                "Over": round(p_ou_c[0] - p_ou_o[0], 4),
                "Under": round(p_ou_c[1] - p_ou_o[1], 4),
            }

    # 3. Point Spread / Asian Handicap
    ps = od.get("pointSpread") or {}
    h_sp_close = (ps.get("home") or {}).get("close") or {}
    a_sp_close = (ps.get("away") or {}).get("close") or {}
    h_sp_open = (ps.get("home") or {}).get("open") or {}
    a_sp_open = (ps.get("away") or {}).get("open") or {}
    raw_hl = h_sp_close.get("line")
    try:
        ah_line_f = float(str(raw_hl).replace("PK", "0")) if raw_hl is not None else None
    except (TypeError, ValueError):
        ah_line_f = None
    ah_hc = american_to_decimal(h_sp_close.get("odds"))
    ah_ac = american_to_decimal(a_sp_close.get("odds"))
    ah_ho = american_to_decimal(h_sp_open.get("odds"))
    ah_ao = american_to_decimal(a_sp_open.get("odds"))
    p_ah_c = power_devig_two_way(ah_hc, ah_ac)
    p_ah_o = power_devig_two_way(ah_ho, ah_ao)
    if ah_line_f is not None and p_ah_c:
        out["ah_home_line"] = ah_line_f
        out["ah_curr"] = {"H": p_ah_c[0], "A": p_ah_c[1]}
        if p_ah_o and h_sp_open.get("line") == raw_hl:
            out["ah_steam"] = {
                "H": round(p_ah_c[0] - p_ah_o[0], 4),
                "A": round(p_ah_c[1] - p_ah_o[1], 4),
            }

    return out


def fetch_espn_global_market_map(
    matches: list[dict[str, Any]],
    timeout: int = 8,
) -> dict[str, dict[str, Any]]:
    """批量抓取未來賽事之全球公開盤口基準與資金流向（每聯賽每日期僅 1 次請求，無網絡時安全降級返回空字典）。"""
    if not matches:
        return {}
    tasks: set[tuple[str, str]] = set()
    for m in matches:
        slug = str(m.get("espn_slug") or "")
        ko_s = str(m.get("kickOffTime") or "")
        if not slug or not ko_s:
            continue
        try:
            dt_utc = datetime.fromisoformat(ko_s.replace("Z", "+00:00")).astimezone(timezone.utc)
        except Exception:
            continue
        tasks.add((slug, dt_utc.strftime("%Y%m%d")))

    missing = [t for t in tasks if t not in _GLOBAL_SCOREBOARD_CACHE]

    def _fetch_one(task: tuple[str, str]) -> tuple[tuple[str, str], dict[str, Any] | None]:
        slug, dstr = task
        url = f"{ESPN_BASE}/{slug}/scoreboard?dates={dstr}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return task, json.loads(resp.read().decode("utf-8"))
        except Exception:
            return task, None

    if missing:
        with ThreadPoolExecutor(max_workers=6) as ex:
            for tk, payload in ex.map(_fetch_one, missing):
                _GLOBAL_SCOREBOARD_CACHE[tk] = payload

    by_fid: dict[str, dict[str, Any]] = {}
    for m in matches:
        fid = str(m.get("fid") or "")
        slug = str(m.get("espn_slug") or "")
        ko_s = str(m.get("kickOffTime") or "")
        if not fid or not slug or not ko_s:
            continue
        try:
            dt_utc = datetime.fromisoformat(ko_s.replace("Z", "+00:00")).astimezone(timezone.utc)
        except Exception:
            continue
        sb = _GLOBAL_SCOREBOARD_CACHE.get((slug, dt_utc.strftime("%Y%m%d")))
        if not sb:
            continue
        for ev in sb.get("events") or []:
            comp = (ev.get("competitions") or [{}])[0]
            cs = comp.get("competitors") or []
            hc = next((c for c in cs if c.get("homeAway") == "home"), None)
            ac = next((c for c in cs if c.get("homeAway") == "away"), None)
            if not hc or not ac:
                continue
            h_name = (hc.get("team") or {}).get("displayName") or ""
            a_name = (ac.get("team") or {}).get("displayName") or ""
            if _teams_match(m.get("home_en", ""), h_name) and _teams_match(m.get("away_en", ""), a_name):
                odds_arr = comp.get("odds") or []
                if odds_arr and isinstance(odds_arr[0], dict):
                    parsed = _parse_espn_odds_node(odds_arr[0])
                    if parsed:
                        by_fid[fid] = parsed
                break
    return by_fid


def evaluate_posterior_market_edge(
    *,
    m: dict[str, Any],
    market: str,
    side: str,
    cond: str,
    line: float,
    odds: float,
    win_share_model: float,
    push_weight: float = 0.0,
    global_mkt: dict[str, Any] | None = None,
    state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """計算兩階段貝葉斯後驗勝率、後驗淨 EV%、馬會抽水率及全球／馬會雙向資金流向共振狀態。"""
    hkjc_info = extract_hkjc_devig_and_vig(m, market, side, cond)
    p_hkjc = hkjc_info["p_hkjc"]
    vig_pct = hkjc_info["vig_pct"]
    hkjc_steam = compute_hkjc_opening_steam(state, str(m.get("fid") or ""), market, side, cond, p_hkjc)

    p_global: float | None = None
    global_steam: float | None = None
    gm = global_mkt or {}

    if market == "HAD":
        g_curr = gm.get("1x2_curr") or {}
        g_stm = gm.get("1x2_steam") or {}
        p_global = g_curr.get(side)
        global_steam = g_stm.get(side)
    elif market == "HDC":
        if gm.get("ah_home_line") is not None and abs(float(gm["ah_home_line"]) - float(line)) < 1e-6:
            p_global = (gm.get("ah_curr") or {}).get(side)
            global_steam = (gm.get("ah_steam") or {}).get(side)
        else:
            # 即使讓球線相差 0.25 格，全球 1X2 資金流向仍直接反映同一方向強弱變化
            global_steam = (gm.get("1x2_steam") or {}).get(side)
    elif market == "HIL":
        if gm.get("ou_line") is not None and abs(float(gm["ou_line"]) - float(line)) < 1e-6:
            p_global = (gm.get("ou_curr") or {}).get(side)
            global_steam = (gm.get("ou_steam") or {}).get(side)
        else:
            global_steam = (gm.get("ou_steam") or {}).get(side)

    # 建立市場先驗基準 p_market_ref（當有全球基準時給予 65% 權重以捕捉香港馬會轉盤滯後！）
    if p_global is not None and p_hkjc is not None:
        p_mkt_ref = 0.65 * p_global + 0.35 * p_hkjc
        w_model = 0.55
    elif p_global is not None:
        p_mkt_ref = p_global
        w_model = 0.58
    elif p_hkjc is not None:
        # 若只有馬會去水價，並結合全球同向資金流修正
        adj = max(-0.025, min(0.025, float(global_steam or 0.0) * 0.6))
        p_mkt_ref = max(0.05, min(0.95, p_hkjc + adj))
        w_model = 0.62
    else:
        p_mkt_ref = win_share_model
        w_model = 1.0

    win_share_post = max(0.02, min(0.98, w_model * win_share_model + (1.0 - w_model) * p_mkt_ref))
    post_ev_pct = round((1.0 - push_weight) * (win_share_post * odds - 1.0) * 100.0, 2)

    # 逆向聰明錢護盾：全球或馬會去水勝率明確逆向跌 >= 3.0%
    steam_against = bool(
        (global_steam is not None and global_steam <= -0.030)
        or (hkjc_steam is not None and hkjc_steam <= -0.030)
    )
    # 順向共振／馬會滯後紅利：全球去水機率高於馬會 >= 2.0%，或雙市場資金正向流入 >= +1.5%
    hkjc_lag_edge = round((p_global - p_hkjc) * 100.0, 2) if (p_global is not None and p_hkjc is not None) else None
    steam_confirmed = bool(
        (hkjc_lag_edge is not None and hkjc_lag_edge >= 2.0)
        or (global_steam is not None and global_steam >= 0.015)
        or (hkjc_steam is not None and hkjc_steam >= 0.015)
    )

    return {
        "win_share_post": round(win_share_post, 4),
        "post_ev_pct": post_ev_pct,
        "p_hkjc_devig": p_hkjc,
        "p_global_devig": p_global,
        "hkjc_vig_pct": vig_pct,
        "hkjc_steam": hkjc_steam,
        "global_steam": global_steam,
        "hkjc_lag_edge_pct": hkjc_lag_edge,
        "steam_against": steam_against,
        "steam_confirmed": steam_confirmed,
    }
