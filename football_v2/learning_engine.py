"""Argon Football v4.0 — 8 大聯賽獨立 Walk-Forward 自學進化引擎（Per-League Closed-Loop Evolution）。

設計核心：
1. 打破 8 大聯賽共用一套寫死參數嘅局限，為五大聯賽＋英冠＋荷甲＋葡超各自獨立學習參數並存於
   `config/league_params.json`。
2. 嚴格按時間順序做 Walk-Forward 樣本外驗證（完全零未來數據洩漏）：
   - 搜尋範圍受 L2 收縮護欄約束，並對 `temperature >= 0.80` 設硬底線防止小樣本過度銳化。
   - 唯有當樣本外 RPS 嚴格改善（`new_rps <= old_rps - 0.0005`）且 O/U 2.5 Brier 未明顯惡化
     （`new_ou_brier <= old_ou_brier + 0.002`）且樣本數 >= 60 場，先自動晉升升級並寫入 `evolution_history`。
3. 支援單聯賽或全 8 聯賽命令列執行：`python3 -m football_v2.learning_engine`（逢星期二 GitHub Actions 自動運行）。
"""

from __future__ import annotations

import copy
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from football_v2 import CONFIG_DIR, load_model_params
from football_v2.evolution import ranked_probability_score_1x2
from football_v2.ingestion import MatchRecord, load_merged_league_history
from football_v2.predictor import dixon_coles_matrix
from football_v2.ratings import fit_league_ratings
from football_v2.raw_packet import CORE_XG_LEAGUES

LEAGUE_PARAMS_PATH = CONFIG_DIR / "league_params.json"
TEMPERATURE_HARD_FLOOR = 0.80

DEFAULT_LEAGUE_OVERRIDES: dict[str, float] = {
    "half_life_days": 140.0,
    "xg_weight": 0.70,
    "home_adv_scale": 1.00,
    "rho": -0.08,
    "temperature": 0.90,
    "goal_bias_scale": 1.00,
}


def load_all_league_params(path: Path = LEAGUE_PARAMS_PATH) -> dict[str, Any]:
    if not path.exists():
        return {"schema_version": "4.0.0", "updated_utc": None, "leagues": {}, "evolution_history": []}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"schema_version": "4.0.0", "updated_utc": None, "leagues": {}, "evolution_history": []}


def save_all_league_params(data: dict[str, Any], path: Path = LEAGUE_PARAMS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def get_effective_league_params(league: str, base_params: dict[str, Any], path: Path = LEAGUE_PARAMS_PATH) -> dict[str, Any]:
    """將該聯賽已晉升之自學參數合併入基礎模型設定（安全套用 temperature >= 0.80 硬底線）。"""
    merged = copy.deepcopy(base_params)
    store = load_all_league_params(path)
    lg_entry = (store.get("leagues") or {}).get(league) or {}
    learned = lg_entry.get("params") or {}

    r_cfg = merged.setdefault("ratings", {})
    s_cfg = merged.setdefault("simulator", {})
    if "half_life_days" in learned:
        r_cfg["half_life_days"] = float(learned["half_life_days"])
    if "xg_weight" in learned:
        r_cfg["xg_weight"] = float(learned["xg_weight"])
    if "home_adv_scale" in learned:
        s_cfg["home_adv_scale"] = float(learned["home_adv_scale"])
    if "rho" in learned:
        s_cfg["rho"] = float(learned["rho"])
    if "temperature" in learned:
        s_cfg["temperature_1x2"] = max(TEMPERATURE_HARD_FLOOR, float(learned["temperature"]))
    if "goal_bias_scale" in learned:
        s_cfg["goal_bias_scale"] = float(learned["goal_bias_scale"])
    merged["_league_gen"] = int(lg_entry.get("generation", 0))
    return merged


def _sharpen_1x2(ph: float, pd: float, pa: float, temperature: float) -> tuple[float, float, float]:
    t = max(TEMPERATURE_HARD_FLOOR, float(temperature))
    if abs(t - 1.0) < 1e-6:
        return ph, pd, pa
    eps = 1e-9
    p_h = max(eps, ph) ** (1.0 / t)
    p_d = max(eps, pd) ** (1.0 / t)
    p_a = max(eps, pa) ** (1.0 / t)
    s = p_h + p_d + p_a
    return p_h / s, p_d / s, p_a / s


def _dedup_matches(matches: Sequence[MatchRecord]) -> list[MatchRecord]:
    seen: set[tuple[str, str, str]] = set()
    out: list[MatchRecord] = []
    for m in sorted(matches, key=lambda x: (x.match_date, x.home_team, x.away_team)):
        key = (m.match_date, m.home_team, m.away_team)
        if key not in seen:
            seen.add(key)
            out.append(m)
    return out


def _collect_walk_forward_lambdas(
    clean: list[MatchRecord],
    league: str,
    ratings_cfg: dict[str, Any],
    eval_season: str = "2627",
    min_prior_matches: int = 80,
    refit_every_n_days: int = 7,
) -> list[tuple[float, float, int, int]]:
    """嚴格時間順序滾動重訓，收集所有樣本外場次嘅基礎 (lambda_h, lambda_a, hg, ag)。"""
    eval_matches = [m for m in clean if m.season == eval_season]
    if not eval_matches:
        return []
    eval_dates = sorted({m.match_date for m in eval_matches})
    by_date: dict[str, list[MatchRecord]] = {}
    for m in eval_matches:
        by_date.setdefault(m.match_date, []).append(m)

    samples: list[tuple[float, float, int, int]] = []
    cached_rm = None
    last_fit_idx = -999

    for d_idx, d_str in enumerate(eval_dates):
        prior = [m for m in clean if m.match_date < d_str]
        if len(prior) < min_prior_matches:
            continue
        if cached_rm is None or (d_idx - last_fit_idx) >= refit_every_n_days:
            try:
                cached_rm = fit_league_ratings(
                    prior,
                    league=league,
                    as_of_date=d_str,
                    ratings_cfg=ratings_cfg,
                    current_season=eval_season,
                )
                last_fit_idx = d_idx
            except Exception:
                continue
        for m in by_date[d_str]:
            if m.home_team not in cached_rm.teams or m.away_team not in cached_rm.teams:
                continue
            hp = cached_rm.get_team(m.home_team)
            ap = cached_rm.get_team(m.away_team)
            lh = cached_rm.base_away_rate * cached_rm.home_advantage * hp.home_attack * ap.away_defense
            la = cached_rm.base_away_rate * ap.away_attack * hp.home_defense
            samples.append((lh, la, m.home_goals, m.away_goals))
    return samples


def evaluate_sim_params_on_samples(
    samples: Sequence[tuple[float, float, int, int]],
    home_adv_scale: float = 1.00,
    rho: float = -0.08,
    temperature: float = 1.00,
    goal_bias_scale: float = 1.00,
) -> dict[str, float]:
    """於已收集嘅樣本外 (lambda_h, lambda_a, hg, ag) 精準計算 RPS、O/U 2.5 Brier 與 Goals MAE。"""
    if not samples:
        return {"n": 0, "rps": 1.0, "ou25_brier": 1.0, "goals_mae": 9.9, "goals_bias": 0.0}
    rps_sum = 0.0
    ou_sum = 0.0
    mae_sum = 0.0
    bias_sum = 0.0
    t_eff = max(TEMPERATURE_HARD_FLOOR, float(temperature))

    for lh_raw, la_raw, hg, ag in samples:
        lh = max(0.15, lh_raw * goal_bias_scale * home_adv_scale)
        la = max(0.15, la_raw * goal_bias_scale / math.sqrt(max(0.5, home_adv_scale)))
        mat = dixon_coles_matrix(lh, la, rho=rho, max_goals=8)
        ph = sum(mat[i][j] for i in range(9) for j in range(i))
        pd = sum(mat[k][k] for k in range(9))
        pa = sum(mat[i][j] for i in range(9) for j in range(i + 1, 9))
        ph, pd, pa = _sharpen_1x2(ph, pd, pa, t_eff)

        p_u25 = sum(mat[i][j] for i in range(9) for j in range(9) if i + j <= 2)
        p_o25 = max(0.0, min(1.0, 1.0 - p_u25))
        actual_o25 = 1.0 if (hg + ag) >= 3 else 0.0

        rps_sum += ranked_probability_score_1x2(ph, pd, pa, hg, ag)
        ou_sum += (p_o25 - actual_o25) ** 2
        pred_tot = lh + la
        mae_sum += abs((hg + ag) - pred_tot)
        bias_sum += (hg + ag) - pred_tot

    n = len(samples)
    return {
        "n": n,
        "rps": round(rps_sum / n, 5),
        "ou25_brier": round(ou_sum / n, 5),
        "goals_mae": round(mae_sum / n, 4),
        "goals_bias": round(bias_sum / n, 4),
    }


def evolve_single_league(
    league: str,
    clean_history: list[MatchRecord],
    base_params: dict[str, Any],
    current_entry: dict[str, Any] | None = None,
    eval_season: str = "2627",
    min_oos_matches: int = 60,
) -> dict[str, Any]:
    """對單一聯賽執行嚴格 L2 收縮 Walk-Forward 進化，僅於樣本外嚴格勝出時晉升參數。"""
    cur_p = dict(DEFAULT_LEAGUE_OVERRIDES)
    if current_entry and current_entry.get("params"):
        cur_p.update(current_entry["params"])
    else:
        cur_p["half_life_days"] = float(base_params["ratings"].get("half_life_days", 140.0))
        cur_p["xg_weight"] = float(base_params["ratings"].get("xg_weight", 0.65))
        cur_p["rho"] = float(base_params["simulator"].get("dixon_coles_rho", -0.08))
        cur_p["temperature"] = max(TEMPERATURE_HARD_FLOOR, float(base_params["simulator"].get("temperature", 1.0)))

    # 1) 計算目前基準表現（季初小樣本聯賽如澳職自動調降熱身門檻以產出真實 OOS 診斷，仍維持 >=60 場才晉升）
    base_rcfg = dict(base_params["ratings"])
    base_rcfg["half_life_days"] = cur_p["half_life_days"]
    base_rcfg["xg_weight"] = cur_p["xg_weight"]
    prior_req = 18 if len(clean_history) < 120 else 80
    base_samples = _collect_walk_forward_lambdas(
        clean_history, league, base_rcfg, eval_season=eval_season, min_prior_matches=prior_req
    )
    base_metrics = evaluate_sim_params_on_samples(
        base_samples,
        home_adv_scale=cur_p["home_adv_scale"],
        rho=cur_p["rho"],
        temperature=cur_p["temperature"],
        goal_bias_scale=cur_p["goal_bias_scale"],
    )

    if base_metrics["n"] < min_oos_matches:
        return {
            "league": league,
            "promoted": False,
            "reason": f"樣本外場數不足 ({base_metrics['n']} < {min_oos_matches})",
            "generation": int((current_entry or {}).get("generation", 0)),
            "params": cur_p,
            "metrics": base_metrics,
        }

    # 2) 搜尋 L2 收縮候選格點（嚴格遵守 temperature >= 0.80 硬底線）
    best_obj = base_metrics["rps"] + 0.15 * base_metrics["ou25_brier"]
    best_cand = dict(cur_p)
    best_metrics = dict(base_metrics)

    rating_grid = [
        (hl, xgw)
        for hl in (110.0, 140.0, 180.0)
        for xgw in (0.65, 0.70, 0.75)
    ]
    sim_grid = [
        (has, rh, tmp, gbs)
        for has in (0.96, 1.00, 1.04)
        for rh in (-0.12, -0.08, -0.04)
        for tmp in (0.80, 0.85, 0.90, 0.95, 1.00)
        for gbs in (0.96, 1.00, 1.04)
    ]

    for hl, xgw in rating_grid:
        rcfg = dict(base_params["ratings"])
        rcfg["half_life_days"] = hl
        rcfg["xg_weight"] = xgw
        if abs(hl - cur_p["half_life_days"]) < 1e-6 and abs(xgw - cur_p["xg_weight"]) < 1e-6:
            samps = base_samples
        else:
            samps = _collect_walk_forward_lambdas(clean_history, league, rcfg, eval_season=eval_season)
        if len(samps) < min_oos_matches:
            continue
        for has, rh, tmp, gbs in sim_grid:
            m = evaluate_sim_params_on_samples(samps, home_adv_scale=has, rho=rh, temperature=tmp, goal_bias_scale=gbs)
            # 輕微 L2 正則懲罰（偏向穩定預設值，避免追逐微小雜訊）
            l2_pen = (
                0.0002 * ((xgw - 0.70) / 0.05) ** 2
                + 0.0002 * ((has - 1.00) / 0.04) ** 2
                + 0.0002 * ((gbs - 1.00) / 0.04) ** 2
                + 0.0001 * ((tmp - 0.90) / 0.10) ** 2
            )
            obj = m["rps"] + 0.15 * m["ou25_brier"] + l2_pen
            if obj < best_obj:
                best_obj = obj
                best_cand = {
                    "half_life_days": hl,
                    "xg_weight": xgw,
                    "home_adv_scale": has,
                    "rho": rh,
                    "temperature": max(TEMPERATURE_HARD_FLOOR, tmp),
                    "goal_bias_scale": gbs,
                }
                best_metrics = m

    # 3) 嚴格晉升護欄：RPS 必須至少降 0.0005 且 O/U Brier 不惡化 > 0.002
    rps_gain = round(base_metrics["rps"] - best_metrics["rps"], 5)
    ou_delta = round(best_metrics["ou25_brier"] - base_metrics["ou25_brier"], 5)
    promoted = (rps_gain >= 0.0005) and (ou_delta <= 0.002)
    old_gen = int((current_entry or {}).get("generation", 0))

    return {
        "league": league,
        "promoted": promoted,
        "reason": (
            f"晉升成功：OOS RPS {base_metrics['rps']:.4f} → {best_metrics['rps']:.4f} (-{rps_gain:.4f}), O/U Brier {ou_delta:+.4f}"
            if promoted
            else f"維持原參數（最佳候選 RPS 差 -{rps_gain:.4f} 未達 0.0005 晉升門檻）"
        ),
        "generation": old_gen + 1 if promoted else old_gen,
        "params": best_cand if promoted else cur_p,
        "metrics": best_metrics if promoted else base_metrics,
        "baseline_metrics": base_metrics,
    }


def evolve_all_core_leagues(
    leagues: Sequence[str] | None = None,
    params_path: Path = LEAGUE_PARAMS_PATH,
    eval_season: str = "2627",
) -> dict[str, Any]:
    """對全部 8 大真實 HxG 核心聯賽執行獨立 Walk-Forward 進化並更新 config/league_params.json。"""
    base_params = load_model_params()
    store = load_all_league_params(params_path)
    target_leagues = sorted(leagues or CORE_XG_LEAGUES)
    now_iso = datetime.now(timezone.utc).isoformat()
    results: dict[str, Any] = {}
    promoted_list: list[str] = []

    for lg in target_leagues:
        try:
            raw_hist = load_merged_league_history(lg, include_espn_recent=True, force_refresh=False)
            clean = _dedup_matches(raw_hist)
        except Exception as exc:
            results[lg] = {"league": lg, "promoted": False, "reason": f"載入歷史失敗: {exc}"}
            continue
        cur_entry = (store.get("leagues") or {}).get(lg)
        res = evolve_single_league(lg, clean, base_params, current_entry=cur_entry, eval_season=eval_season)
        results[lg] = res
        store.setdefault("leagues", {})[lg] = {
            "generation": res["generation"],
            "params": res["params"],
            "metrics": res["metrics"],
            "last_checked_utc": now_iso,
            "last_verdict": res["reason"],
        }
        if res["promoted"]:
            promoted_list.append(lg)

    store["schema_version"] = "4.0.0"
    store["updated_utc"] = now_iso
    hist = store.setdefault("evolution_history", [])
    hist.append(
        {
            "run_utc": now_iso,
            "eval_season": eval_season,
            "leagues_checked": len(target_leagues),
            "promoted_leagues": promoted_list,
            "summary": {
                lg: {
                    "gen": r.get("generation", 0),
                    "rps": (r.get("metrics") or {}).get("rps"),
                    "ou25_brier": (r.get("metrics") or {}).get("ou25_brier"),
                    "promoted": r.get("promoted", False),
                }
                for lg, r in results.items()
            },
        }
    )
    store["evolution_history"] = hist[-30:]
    save_all_league_params(store, params_path)
    return {"updated_utc": now_iso, "promoted": promoted_list, "results": results}


if __name__ == "__main__":
    out = evolve_all_core_leagues()
    print(f"[EVOLUTION v4.0] promoted={out['promoted']}")
    for lg, r in out["results"].items():
        m = r.get("metrics") or {}
        print(f"  {lg:14s} gen={r.get('generation',0)} n={m.get('n',0):3d} rps={m.get('rps')} ou={m.get('ou25_brier')} | {r.get('reason')}")
