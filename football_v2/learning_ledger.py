"""Argon Football v5.0 — 全量 10 大聯賽預測＋雙向閘口反事實學習帳本（Dual-Sided Learning Ledger）。

核心設計（100% 純 Python 標準庫）：
1. Power-Method Devig（馬會收盤價去水法）：精準計出市場隱含真實 1X2 機率與 Market RPS 基準線，
   正面檢驗 Argon 模型有冇真正比馬會收盤價估得更準。
2. 全量鎖定（40–80 場/週）：所有 10 大真實 HxG 主戰場聯賽進入開波前 24 小時即鎖定完整預測與盤口。
3. 12 個標準化閘口代碼（GATE_CODES）＋ sole_blocker / co_blocker 分層審計：
   - 記錄每一張 EV >= +4% 但被閘口攔截嘅「影子候選」，精確標記 sole_blocker（單一阻攔）定 co_blocker（聯同防線漏水／走水等紅線共同阻攔）。
   - 完場後全量結算預測誤差（Model RPS vs Market RPS、O/U Brier、入球誤差）＋每條閘口嘅「避雷值 vs 走寶值」！
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from football_v2 import DATA_DIR
from football_v2.evolution import ranked_probability_score_1x2
from football_v2.lineup_guard import fetch_official_boxscore

HKT = timezone(timedelta(hours=8))
LEARNING_LEDGER_PATH = DATA_DIR / "learning_ledger.jsonl"

# 12 個標準化閘口代碼（v5.0 同步全球尖端盤去水走水 >= 3.0% 與 22 人正選重算紅線）
GATE_CODE_LABELS: dict[str, str] = {
    "BAN_UNDERDOG_HDC": "封殺受讓盤 (HDC > 0)",
    "BAN_AWAY_DEEP_HDC": "封殺作客深讓 (-1.25 或更深)",
    "EV_CAP_EXCEEDED": "帳面 EV 超過安全上限 (>22%)",
    "ODDS_OUT_OF_RANGE": "賠率超出主區 (1.78–2.25) 或深大盤 (>3.0)",
    "PROB_BELOW_FLOOR": "條件贏面或後驗 EV 低於門檻",
    "LEAKY_DEFENSE_GA": "防線漏水 (主客場均失>=1.60 / 近5>=1.80)",
    "LOW_L4_WINS": "近 4 輪勝場數不足",
    "HIL_L5_TEMPO_MISMATCH": "大小球與雙邊近 5 場節奏／低位死守背離",
    "UNDER_LINE_FLOOR": "低線細波攔截 (2.5 球且組合λ>2.40)",
    "FATIGUE_CONTINENTAL": "5 日內歐戰疲勞或快車短休 (<=3日禁大球)",
    "LINE_DRIFT_AGAINST": "全球／馬會去水逆向走水 (>= 3.0%) 或臨場異常升水",
    "T45M_LINEUP_CANCEL": "T-45m 22人正選重算／龍門／火力／雙後衛紅線",
}

ALL_GATE_CODES: tuple[str, ...] = tuple(GATE_CODE_LABELS.keys())


def power_devig_1x2(o_h: float | None, o_d: float | None, o_a: float | None) -> tuple[float, float, float] | None:
    """Power Method 去水法：求解 (1/O_H)^k + (1/O_D)^k + (1/O_A)^k = 1，修正長冷門偏差。"""
    if not o_h or not o_d or not o_a:
        return None
    if o_h <= 1.01 or o_d <= 1.01 or o_a <= 1.01:
        return None
    inv = (1.0 / float(o_h), 1.0 / float(o_d), 1.0 / float(o_a))
    raw_sum = sum(inv)
    if raw_sum <= 1.0:
        return (round(inv[0] / raw_sum, 4), round(inv[1] / raw_sum, 4), round(inv[2] / raw_sum, 4))

    lo, hi = 1.0, 4.0
    for _ in range(55):
        mid = 0.5 * (lo + hi)
        val = inv[0] ** mid + inv[1] ** mid + inv[2] ** mid
        if val > 1.0:
            lo = mid
        else:
            hi = mid
    k = 0.5 * (lo + hi)
    ps = [x ** k for x in inv]
    s = sum(ps)
    return (round(ps[0] / s, 4), round(ps[1] / s, 4), round(ps[2] / s, 4))


def _compute_clv_pct(bet_odds: float | None, closing_odds: float | None) -> float | None:
    if not bet_odds or not closing_odds or bet_odds <= 1.0 or closing_odds <= 1.0:
        return None
    return round((float(bet_odds) / float(closing_odds) - 1.0) * 100.0, 2)


def settle_market_pnl(pk: dict[str, Any], odds: float, hg: int, ag: int) -> tuple[str, float]:
    """獨立結算 HAD / HDC / HIL（含四分盤贏半／輸半／走盤）平注 1u 盈虧。"""
    mkt, side = pk.get("market"), pk.get("side")
    lv = float(pk.get("line") or 0.0)
    if mkt == "HAD":
        won = (side == "H" and hg > ag) or (side == "A" and ag > hg) or (side == "D" and hg == ag)
        return ("✅ 全贏", round(odds - 1.0, 2)) if won else ("❌ 全輸", -1.0)

    if mkt == "HIL":
        tot = hg + ag
        diff = (tot - lv) if side == "Over" else (lv - tot)
    else:
        adj_diff = (hg - ag) + lv
        diff = adj_diff if side == "H" else -adj_diff

    if diff > 0.25 + 1e-6:
        return ("✅ 全贏", round(odds - 1.0, 2))
    if abs(diff - 0.25) < 1e-6:
        return ("✅ 贏半", round((odds - 1.0) * 0.5, 2))
    if abs(diff) < 1e-6:
        return ("➖ 走盤", 0.0)
    if abs(diff + 0.25) < 1e-6:
        return ("⚠️ 輸半", -0.5)
    return ("❌ 全輸", -1.0)


def load_learning_ledger(path: Path = LEARNING_LEDGER_PATH) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            continue
    return rows


def save_learning_ledger(rows: list[dict[str, Any]], path: Path = LEARNING_LEDGER_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else "")
    path.write_text(text, encoding="utf-8")


def _extract_pick_odds_from_pools(pools: dict[str, Any], pk: dict[str, Any]) -> float | None:
    mkt = pk.get("market")
    if mkt == "HAD":
        return ((pools.get("HAD") or [{}])[0].get("combs") or {}).get(pk.get("side"))
    if mkt == "HDC":
        for ln in pools.get("HDC") or []:
            if ln.get("cond") == pk.get("cond"):
                return (ln.get("combs") or {}).get(pk.get("side"))
    if mkt == "HIL":
        sc = "H" if pk.get("side") == "Over" else "L"
        for ln in pools.get("HIL") or []:
            if ln.get("cond") == pk.get("cond"):
                return (ln.get("combs") or {}).get(sc)
    return None


def _parse_iso(ts: str) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(timezone.utc)
    except Exception:
        return None


def record_learning_snapshot(
    rows_by_fid: dict[str, dict[str, Any]],
    m: dict[str, Any],
    pred: Any,
    passed_pick: dict[str, Any] | None,
    blocked_candidates: list[dict[str, Any]],
    now_utc: datetime,
    league_params_tag: str = "default",
    staging_test: bool = False,
) -> None:
    """鎖定單場 10 大聯賽（或擴容測試區影子場次）全量賽前預測＋馬會 Power-Devig 基準＋被攔截影子候選。"""
    fid = str(m.get("fid") or "")
    if not fid:
        return
    existing = rows_by_fid.get(fid)
    if existing and existing.get("settled"):
        return

    ko_dt = _parse_iso(m.get("kickOffTime", ""))
    mins_to_ko = (ko_dt - now_utc).total_seconds() / 60.0 if ko_dt else 999.0
    if mins_to_ko < 2.0:
        return  # 已開波，絕不污染賽前預測！

    pools = m.get("pools") or {}
    had_combs = (pools.get("HAD") or [{}])[0].get("combs") or {}
    devig = power_devig_1x2(had_combs.get("H"), had_combs.get("D"), had_combs.get("A"))
    ou25_row = (getattr(pred, "ou_fair_table", None) or {}).get("2.5") or {}
    p_over25 = round(float(ou25_row.get("effective_over_prob", getattr(pred, "prob_over_25", 0.5))), 4)

    if existing is None:
        ko_hkt = ko_dt.astimezone(HKT).strftime("%m-%d %H:%M") if ko_dt else ""
        ko_date = ko_dt.astimezone(HKT).strftime("%Y-%m-%d") if ko_dt else ""
        rec: dict[str, Any] = {
            "fid": fid,
            "kickOffTime": m.get("kickOffTime", ""),
            "ko_hkt": ko_hkt,
            "date": ko_date,
            "league": m.get("league", ""),
            "league_zh": m.get("league_zh", m.get("league", "")),
            "espn_slug": m.get("espn_slug", ""),
            "home_en": m.get("home_en", ""),
            "away_en": m.get("away_en", ""),
            "home_ch": m.get("home_ch", ""),
            "away_ch": m.get("away_ch", ""),
            "staging_test": bool(staging_test),
            "locked_utc": now_utc.isoformat(),
            "params_tag": league_params_tag,
            "model_p_h": round(float(pred.prob_home_win), 4),
            "model_p_d": round(float(pred.prob_draw), 4),
            "model_p_a": round(float(pred.prob_away_win), 4),
            "model_p_over25": p_over25,
            "model_xg_h": round(float(pred.lambda_home), 3),
            "model_xg_a": round(float(pred.lambda_away), 3),
            "model_xg_tot": round(float(pred.expected_total_goals), 3),
            "open_had": {k: round(float(v), 2) for k, v in had_combs.items() if k in ("H", "D", "A") and v},
            "closing_had": {k: round(float(v), 2) for k, v in had_combs.items() if k in ("H", "D", "A") and v},
            "market_devig_1x2": list(devig) if devig else None,
            "passed_pick": (
                {
                    "market": passed_pick["market"],
                    "side": passed_pick["side"],
                    "cond": passed_pick["cond"],
                    "line": passed_pick["line"],
                    "label": passed_pick["label"],
                    "odds": round(float(passed_pick["odds"]), 2),
                    "closing_odds": round(float(passed_pick["odds"]), 2),
                    "eff_p": round(float(passed_pick["eff_p"]), 4),
                    "ev_pct": round(float(passed_pick["ev_pct"]), 1),
                }
                if passed_pick
                else None
            ),
            "blocked_candidates": [],
            "settled": False,
        }
        for bc in blocked_candidates:
            rec["blocked_candidates"].append(
                {
                    "key": f"{bc['market']}:{bc['side']}:{bc['cond']}",
                    "market": bc["market"],
                    "side": bc["side"],
                    "cond": bc["cond"],
                    "line": bc["line"],
                    "label": bc["label"],
                    "odds": round(float(bc["odds"]), 2),
                    "closing_odds": round(float(bc["odds"]), 2),
                    "eff_p": round(float(bc["eff_p"]), 4),
                    "ev_pct": round(float(bc["ev_pct"]), 1),
                    "gate_codes": list(bc["gate_codes"]),
                    "blocker_type": "sole_blocker" if len(bc["gate_codes"]) == 1 else "co_blocker",
                }
            )
        rows_by_fid[fid] = rec
    else:
        # 開波前 90 分鐘內自動更新最新收盤價與 Power-Devig 基準，以及每張候選嘅 closing_odds
        if mins_to_ko <= 90.0:
            if had_combs:
                existing["closing_had"] = {k: round(float(v), 2) for k, v in had_combs.items() if k in ("H", "D", "A") and v}
            if devig:
                existing["market_devig_1x2"] = list(devig)
            if existing.get("passed_pick"):
                live_o = _extract_pick_odds_from_pools(pools, existing["passed_pick"])
                if live_o:
                    existing["passed_pick"]["closing_odds"] = round(float(live_o), 2)
            for bc in existing.get("blocked_candidates") or []:
                live_o = _extract_pick_odds_from_pools(pools, bc)
                if live_o:
                    bc["closing_odds"] = round(float(live_o), 2)

        # 若新掃描發現之前未記錄嘅影子候選，安全補入（不重複）
        seen_keys = {bc.get("key") for bc in (existing.get("blocked_candidates") or [])}
        for bc in blocked_candidates:
            k = f"{bc['market']}:{bc['side']}:{bc['cond']}"
            if k not in seen_keys:
                existing.setdefault("blocked_candidates", []).append(
                    {
                        "key": k,
                        "market": bc["market"],
                        "side": bc["side"],
                        "cond": bc["cond"],
                        "line": bc["line"],
                        "label": bc["label"],
                        "odds": round(float(bc["odds"]), 2),
                        "closing_odds": round(float(bc["odds"]), 2),
                        "eff_p": round(float(bc["eff_p"]), 4),
                        "ev_pct": round(float(bc["ev_pct"]), 1),
                        "gate_codes": list(bc["gate_codes"]),
                        "blocker_type": "sole_blocker" if len(bc["gate_codes"]) == 1 else "co_blocker",
                    }
                )
                seen_keys.add(k)


def append_runtime_gate_block(
    rows_by_fid: dict[str, dict[str, Any]],
    item: dict[str, Any],
    gate_codes: list[str],
    closing_odds: float | None = None,
) -> None:
    """於 T-2h / T-45m 觸發 CANCEL（LINE_DRIFT_AGAINST / T45M_LINEUP_CANCEL）時寫入雙向學習帳本。"""
    fid = str(item.get("fid") or "")
    rec = rows_by_fid.get(fid)
    if not rec or rec.get("settled") or not gate_codes:
        return
    pk = item.get("pick") or {}
    if not pk.get("market"):
        return
    uniq_codes = list(dict.fromkeys(gate_codes))
    key = f"RT:{pk['market']}:{pk['side']}:{pk.get('cond', '0.0')}"
    b_list = rec.setdefault("blocked_candidates", [])
    for ex in b_list:
        if ex.get("key") == key:
            merged = list(dict.fromkeys(list(ex.get("gate_codes") or []) + uniq_codes))
            ex["gate_codes"] = merged
            ex["blocker_type"] = "sole_blocker" if len(merged) == 1 else "co_blocker"
            if closing_odds:
                ex["closing_odds"] = round(float(closing_odds), 2)
            return
    init_o = float(item.get("initial_odds") or pk.get("odds") or 0.0)
    b_list.append(
        {
            "key": key,
            "market": pk["market"],
            "side": pk["side"],
            "cond": pk.get("cond", "0.0"),
            "line": float(pk.get("line") or 0.0),
            "label": pk.get("label", ""),
            "odds": round(init_o, 2),
            "closing_odds": round(float(closing_odds or init_o), 2),
            "eff_p": round(float(pk.get("eff_p") or 0.0), 4),
            "ev_pct": round(float(pk.get("ev_pct") or 0.0), 1),
            "gate_codes": uniq_codes,
            "blocker_type": "sole_blocker" if len(uniq_codes) == 1 else "co_blocker",
        }
    )


def settle_learning_ledger(
    now_utc: datetime | None = None,
    ledger_path: Path = LEARNING_LEDGER_PATH,
    fetch_box_fn: Any = fetch_official_boxscore,
    box_cache: dict[str, dict[str, Any] | None] | None = None,
) -> list[dict[str, Any]]:
    """完場後全量核銷 8 大聯賽預測誤差（Model RPS vs Power-Devig Market RPS）及所有影子閘口盈虧。"""
    now_dt = now_utc or datetime.now(timezone.utc)
    rows = load_learning_ledger(ledger_path)
    if not rows:
        return []
    cache = box_cache if box_cache is not None else {}
    newly_settled: list[dict[str, Any]] = []
    dirty = False

    for rec in rows:
        if rec.get("settled"):
            continue
        ko = _parse_iso(rec.get("kickOffTime", ""))
        if not ko or now_dt < ko + timedelta(minutes=110):
            continue
        fid = str(rec.get("fid") or "")
        if fid not in cache:
            cache[fid] = fetch_box_fn(
                rec.get("espn_slug") or "",
                rec.get("home_en") or "",
                rec.get("away_en") or "",
                rec.get("kickOffTime") or "",
            )
        box = cache[fid]
        if not box:
            continue

        hg, ag = int(box["home_goals"]), int(box["away_goals"])
        tot_g = hg + ag
        m_rps = ranked_probability_score_1x2(
            float(rec["model_p_h"]), float(rec["model_p_d"]), float(rec["model_p_a"]), hg, ag
        )
        mkt_devig = rec.get("market_devig_1x2")
        mkt_rps = (
            ranked_probability_score_1x2(float(mkt_devig[0]), float(mkt_devig[1]), float(mkt_devig[2]), hg, ag)
            if mkt_devig and len(mkt_devig) == 3
            else None
        )
        rps_edge = round(mkt_rps - m_rps, 4) if mkt_rps is not None else None
        ou_actual = 1.0 if tot_g >= 3 else 0.0
        ou_brier = round((float(rec.get("model_p_over25", 0.5)) - ou_actual) ** 2, 4)
        goals_err = round(tot_g - float(rec.get("model_xg_tot", 2.5)), 3)

        rec["score"] = f"{hg}-{ag}"
        rec["home_goals"] = hg
        rec["away_goals"] = ag
        rec["model_rps"] = round(m_rps, 4)
        rec["market_rps"] = round(mkt_rps, 4) if mkt_rps is not None else None
        rec["rps_edge"] = rps_edge
        rec["ou25_brier"] = ou_brier
        rec["goals_error"] = goals_err
        rec["settled_utc"] = now_dt.isoformat()
        rec["settled"] = True

        if rec.get("passed_pick"):
            pp = rec["passed_pick"]
            res_t, pnl = settle_market_pnl(pp, float(pp["odds"]), hg, ag)
            pp["result"] = res_t
            pp["pnl_u"] = pnl
            pp["clv_pct"] = _compute_clv_pct(pp.get("odds"), pp.get("closing_odds"))

        for bc in rec.get("blocked_candidates") or []:
            res_t, pnl = settle_market_pnl(bc, float(bc["odds"]), hg, ag)
            bc["result"] = res_t
            bc["pnl_u"] = pnl
            bc["clv_pct"] = _compute_clv_pct(bc.get("odds"), bc.get("closing_odds"))

        newly_settled.append(rec)
        dirty = True

    if dirty:
        save_learning_ledger(rows, ledger_path)
    return newly_settled


def _grade_gate_bucket(items: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(items)
    wins = sum(1 for x in items if float(x.get("pnl_u", 0.0)) > 0)
    losses = sum(1 for x in items if float(x.get("pnl_u", 0.0)) < 0)
    pushes = sum(1 for x in items if abs(float(x.get("pnl_u", 0.0))) < 1e-9)
    decided = wins + losses
    wr = round((wins / decided * 100.0), 1) if decided > 0 else 0.0
    hypo_pnl = round(sum(float(x.get("pnl_u", 0.0)) for x in items), 2)
    clvs = [float(x["clv_pct"]) for x in items if x.get("clv_pct") is not None]
    avg_clv = round(sum(clvs) / len(clvs), 2) if clvs else None

    if n < 10:
        verdict = f"⏳ 累積樣本中 ({n}/10)"
    elif hypo_pnl <= -1.5:
        verdict = "🛡️ 有效避雷神器（保留）"
    elif wr >= 58.0 and hypo_pnl >= 2.0 and (avg_clv is None or avg_clv >= -0.5):
        verdict = "💎 疑似走寶元兇（建議放寬）"
    else:
        verdict = "⚖️ 中性觀察"

    return {
        "n": n,
        "wins": wins,
        "pushes": pushes,
        "losses": losses,
        "win_rate": wr,
        "hypo_pnl_u": hypo_pnl,
        "shield_saved_u": round(-hypo_pnl, 2),
        "avg_clv_pct": avg_clv,
        "verdict": verdict,
    }


def compute_learning_diagnostics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """統計雙向閉環學習總覽：全量 RPS vs Market RPS、聯賽分佈、校準曲線、12 閘口審計＋擴容測試區隔離統計。"""
    core_rows = [r for r in rows if not r.get("staging_test")]
    staging_rows = [r for r in rows if r.get("staging_test")]
    settled = [r for r in core_rows if r.get("settled")]
    pending = [r for r in core_rows if not r.get("settled")]

    m_rps_list = [float(r["model_rps"]) for r in settled if r.get("model_rps") is not None]
    mkt_rps_list = [float(r["market_rps"]) for r in settled if r.get("market_rps") is not None]
    paired_edge = [
        float(r["market_rps"]) - float(r["model_rps"])
        for r in settled
        if r.get("model_rps") is not None and r.get("market_rps") is not None
    ]
    ou_list = [float(r["ou25_brier"]) for r in settled if r.get("ou25_brier") is not None]
    g_errs = [float(r["goals_error"]) for r in settled if r.get("goals_error") is not None]

    # 按聯賽分組（僅主戰場 10 大聯賽）
    per_league: dict[str, dict[str, Any]] = {}
    for r in settled:
        lg = str(r.get("league") or "OTHER")
        grp = per_league.setdefault(
            lg,
            {"league": lg, "league_zh": r.get("league_zh") or lg, "n": 0, "m_rps": [], "mkt_rps": [], "ou": [], "g_err": []},
        )
        grp["n"] += 1
        if r.get("model_rps") is not None:
            grp["m_rps"].append(float(r["model_rps"]))
        if r.get("market_rps") is not None:
            grp["mkt_rps"].append(float(r["market_rps"]))
        if r.get("ou25_brier") is not None:
            grp["ou"].append(float(r["ou25_brier"]))
        if r.get("goals_error") is not None:
            grp["g_err"].append(float(r["goals_error"]))

    league_summary: dict[str, dict[str, Any]] = {}
    for lg, g in per_league.items():
        mr = round(sum(g["m_rps"]) / len(g["m_rps"]), 4) if g["m_rps"] else None
        kr = round(sum(g["mkt_rps"]) / len(g["mkt_rps"]), 4) if g["mkt_rps"] else None
        league_summary[lg] = {
            "league": lg,
            "league_zh": g["league_zh"],
            "n": g["n"],
            "model_rps": mr,
            "market_rps": kr,
            "rps_edge": round(kr - mr, 4) if (mr is not None and kr is not None) else None,
            "ou25_brier": round(sum(g["ou"]) / len(g["ou"]), 4) if g["ou"] else None,
            "goals_bias": round(sum(g["g_err"]) / len(g["g_err"]), 2) if g["g_err"] else None,
        }

    # 擴容測試區（Staging Shadow Test）完全獨立統計
    st_acc: dict[str, dict[str, Any]] = {}
    for r in staging_rows:
        lg = str(r.get("league") or "OTHER")
        g = st_acc.setdefault(
            lg,
            {"settled_n": 0, "pending_n": 0, "m_rps": [], "mkt_rps": [], "pick_n": 0, "pick_wins": 0, "pick_pnl": 0.0},
        )
        if r.get("settled"):
            g["settled_n"] += 1
            if r.get("model_rps") is not None:
                g["m_rps"].append(float(r["model_rps"]))
            if r.get("market_rps") is not None:
                g["mkt_rps"].append(float(r["market_rps"]))
            pp = r.get("passed_pick")
            if isinstance(pp, dict) and pp.get("pnl_u") is not None:
                g["pick_n"] += 1
                pnl_v = float(pp["pnl_u"])
                if pnl_v > 0:
                    g["pick_wins"] += 1
                g["pick_pnl"] += pnl_v
        else:
            g["pending_n"] += 1

    staging_per_league: dict[str, dict[str, Any]] = {}
    for lg, g in st_acc.items():
        mr = round(sum(g["m_rps"]) / len(g["m_rps"]), 4) if g["m_rps"] else None
        kr = round(sum(g["mkt_rps"]) / len(g["mkt_rps"]), 4) if g["mkt_rps"] else None
        pn = g["pick_n"]
        staging_per_league[lg] = {
            "settled_n": g["settled_n"],
            "pending_n": g["pending_n"],
            "model_rps": mr,
            "market_rps": kr,
            "rps_edge": round(kr - mr, 4) if (mr is not None and kr is not None) else None,
            "pick_n": pn,
            "pick_wins": g["pick_wins"],
            "pick_wr": round(g["pick_wins"] / pn * 100.0, 1) if pn > 0 else 0.0,
            "pick_pnl_u": round(g["pick_pnl"], 2),
        }

    # 概率校準分桶（最高預測結果命中率）
    cal_buckets = [
        ("<50%", 0.0, 0.50),
        ("50–58%", 0.50, 0.58),
        ("58–65%", 0.58, 0.65),
        ("65%+", 0.65, 1.01),
    ]
    calibration: list[dict[str, Any]] = []
    for lbl, lo, hi in cal_buckets:
        preds_p: list[float] = []
        hits: list[float] = []
        for r in settled:
            hg, ag = r.get("home_goals"), r.get("away_goals")
            if hg is None or ag is None:
                continue
            probs = [("H", float(r["model_p_h"])), ("D", float(r["model_p_d"])), ("A", float(r["model_p_a"]))]
            top_s, top_p = max(probs, key=lambda x: x[1])
            if lo <= top_p < hi:
                preds_p.append(top_p * 100.0)
                actual_s = "H" if hg > ag else ("D" if hg == ag else "A")
                hits.append(100.0 if top_s == actual_s else 0.0)
        calibration.append(
            {
                "bucket": lbl,
                "n": len(preds_p),
                "avg_pred_pct": round(sum(preds_p) / len(preds_p), 1) if preds_p else None,
                "actual_hit_pct": round(sum(hits) / len(hits), 1) if hits else None,
            }
        )

    # 12 個閘口反事實審計：嚴格分拆 sole_blocker vs co_blocker！
    sole_map: dict[str, list[dict[str, Any]]] = {c: [] for c in ALL_GATE_CODES}
    co_map: dict[str, list[dict[str, Any]]] = {c: [] for c in ALL_GATE_CODES}
    missed_winners: list[dict[str, Any]] = []
    for r in settled:
        for bc in r.get("blocked_candidates") or []:
            if bc.get("pnl_u") is None:
                continue
            codes = list(bc.get("gate_codes") or [])
            btype = bc.get("blocker_type") or ("sole_blocker" if len(codes) == 1 else "co_blocker")
            for c in codes:
                if c not in sole_map:
                    sole_map[c] = []
                    co_map[c] = []
                if btype == "sole_blocker":
                    sole_map[c].append(bc)
                else:
                    co_map[c].append(bc)
            if float(bc.get("pnl_u", 0.0)) > 0:
                missed_winners.append(
                    {
                        "ko_hkt": r.get("ko_hkt", ""),
                        "league_zh": r.get("league_zh", ""),
                        "match": f"{r.get('home_ch','')} v {r.get('away_ch','')}",
                        "score": r.get("score", ""),
                        "label": bc.get("label", ""),
                        "odds": bc.get("odds", 0.0),
                        "pnl_u": bc.get("pnl_u", 0.0),
                        "clv_pct": bc.get("clv_pct"),
                        "blocker_type": btype,
                        "gate_codes": codes,
                    }
                )

    gate_scorecard: dict[str, dict[str, Any]] = {}
    for c in ALL_GATE_CODES:
        s_items = sole_map.get(c, [])
        co_items = co_map.get(c, [])
        gate_scorecard[c] = {
            "code": c,
            "label": GATE_CODE_LABELS.get(c, c),
            "sole": _grade_gate_bucket(s_items),
            "co": _grade_gate_bucket(co_items),
            "combined": _grade_gate_bucket(s_items + co_items),
        }

    # 最嚴重預測失誤（Type I）與最高價值走寶（Type II）
    worst_misses = sorted(
        [r for r in settled if r.get("model_rps") is not None],
        key=lambda x: float(x["model_rps"]),
        reverse=True,
    )[:5]
    missed_winners.sort(key=lambda x: (x["blocker_type"] == "sole_blocker", float(x["pnl_u"])), reverse=True)

    return {
        "total_logged": len(core_rows),
        "settled_n": len(settled),
        "pending_n": len(pending),
        "staging_logged": len(staging_rows),
        "staging_per_league": staging_per_league,
        "avg_model_rps": round(sum(m_rps_list) / len(m_rps_list), 4) if m_rps_list else None,
        "avg_market_rps": round(sum(mkt_rps_list) / len(mkt_rps_list), 4) if mkt_rps_list else None,
        "avg_rps_edge": round(sum(paired_edge) / len(paired_edge), 4) if paired_edge else None,
        "avg_ou25_brier": round(sum(ou_list) / len(ou_list), 4) if ou_list else None,
        "goals_mae": round(sum(abs(x) for x in g_errs) / len(g_errs), 2) if g_errs else None,
        "goals_bias": round(sum(g_errs) / len(g_errs), 2) if g_errs else None,
        "per_league": league_summary,
        "calibration": calibration,
        "gate_scorecard": gate_scorecard,
        "worst_misses": worst_misses,
        "top_missed_winners": missed_winners[:6],
    }
