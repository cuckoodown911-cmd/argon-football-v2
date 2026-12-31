"""第三層：100% 獨立於莊家賠率之純足球波膽與機率模擬器。

嚴格原則：
- 函數介面完全唔接受任何莊家賠率參數。
- 直接由第一層（對手修正攻守戰力）＋第二層（球員正選／體能／死球／把握力回歸）合成主客預期入球 `λ_home, λ_away`。
- 透過 Dixon-Coles 低比數相關修正雙變量泊松矩陣產生完整 `P(h, a)` 分佈，再進行對稱溫度校準，輸出：
  - 主勝 / 和局 / 客勝真實機率與公平隱含賠率（僅供理解機率強度，非莊家報價）
  - 完整亞洲讓球盤公平機率表（-2.0 到 +2.0，涵蓋半勝/走水/半輸）
  - 完整入球大細公平機率表（1.5 到 4.5）
  - 頭 5 大最可能波膽
  - 雙方入球（BTTS）機率與逐項特徵歸因報告
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from football_v2.intelligence import MatchIntelligenceBundle
from football_v2.ratings import LeagueRatingModel, TeamRatingProfile
from football_v2.team_names import team_display_zh


@dataclass
class MatchPrediction:
    """單場純足球獨立預測完整結果（100% 唔含莊家賠率）。"""

    prediction_id: str
    league: str
    match_date: str
    kickoff_utc: str
    home_team: str
    away_team: str
    home_name_zh: str
    away_name_zh: str
    official_xi_confirmed: bool
    lambda_home: float
    lambda_away: float
    expected_total_goals: float
    # 1X2 獨立機率
    prob_home_win: float
    prob_draw: float
    prob_away_win: float
    # BTTS & 主要入球線
    prob_btts_yes: float
    prob_over_25: float
    prob_under_25: float
    # 頭 5 大波膽
    top_scorelines: list[dict[str, Any]]
    # 完整亞洲讓球線公平機率表（主隊視角，如 -0.5, -0.75, +0.25）
    ah_home_fair_table: dict[str, dict[str, float]]
    # 完整入球大細公平機率表
    ou_fair_table: dict[str, dict[str, float]]
    # 最具信心之純足球方向摘要
    primary_leaning_zh: str
    confidence_band_zh: str
    # 完整透明歸因
    home_power_index: float
    away_power_index: float
    attribution_home: dict[str, float]
    attribution_away: dict[str, float]
    home_lineup_notes: list[str]
    away_lineup_notes: list[str]
    tactical_notes_zh: list[str]
    news_headlines: list[str] = field(default_factory=list)
    minute_sim_summary: dict[str, Any] = field(default_factory=dict)


def _poisson_pmf(k: int, lam: float) -> float:
    return math.exp(-lam + k * math.log(max(1e-12, lam)) - math.lgamma(k + 1))


def dixon_coles_matrix(
    lam_h: float,
    lam_a: float,
    rho: float = -0.10,
    max_goals: int = 10,
) -> list[list[float]]:
    """建立經 Dixon-Coles (1997) 低比數相關修正之歸一化波膽機率矩陣。"""
    pmf_h = [_poisson_pmf(i, lam_h) for i in range(max_goals + 1)]
    pmf_a = [_poisson_pmf(j, lam_a) for j in range(max_goals + 1)]
    mat = [[pmf_h[i] * pmf_a[j] for j in range(max_goals + 1)] for i in range(max_goals + 1)]

    # 保護 tau 非負
    rho_safe = max(-0.25, min(0.25, rho))
    tau00 = max(0.05, 1.0 - lam_h * lam_a * rho_safe)
    tau01 = max(0.05, 1.0 + lam_h * rho_safe)
    tau10 = max(0.05, 1.0 + lam_a * rho_safe)
    tau11 = max(0.05, 1.0 - rho_safe)

    mat[0][0] *= tau00
    mat[0][1] *= tau01
    mat[1][0] *= tau10
    mat[1][1] *= tau11

    total = sum(sum(row) for row in mat)
    if total <= 0:
        raise ValueError("波膽矩陣機率總和無效")
    return [[p / total for p in row] for row in mat]


def _temp_scale_probs(probs: list[float], temperature: float) -> list[float]:
    """對稱多分類溫度校準（保留排序與對稱性，修正過度自信或保守）。"""
    t = max(0.4, min(3.0, temperature))
    eps = 1e-12
    logits = [math.log(max(eps, p)) / t for p in probs]
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps)
    return [e / s for e in exps]


def _single_ah_outcomes(
    matrix: list[list[float]],
    home_line: float,
) -> dict[str, float]:
    """由波膽矩陣計算主隊視角單一讓球線（支援 0.25/0.75 四分盤）之五級機率與有效勝率。"""
    # 拆解四分盤為兩條半盤平均
    frac = round((home_line * 4.0) % 4)
    if frac in (1, 3):
        sub_lines = [home_line - 0.25, home_line + 0.25]
    else:
        sub_lines = [home_line]

    p_win = p_hwin = p_push = p_hloss = p_loss = 0.0
    for h, row in enumerate(matrix):
        for a, prob in enumerate(row):
            # 計算該比數在兩條子線上的平均得分 (1=贏, 0.5=走水, 0=輸)
            scores = []
            for sl in sub_lines:
                diff = (h - a) + sl
                if diff > 1e-9:
                    scores.append(1.0)
                elif abs(diff) <= 1e-9:
                    scores.append(0.5)
                else:
                    scores.append(0.0)
            avg_s = sum(scores) / len(scores)
            if abs(avg_s - 1.0) < 1e-9:
                p_win += prob
            elif abs(avg_s - 0.75) < 1e-9:
                p_hwin += prob
            elif abs(avg_s - 0.5) < 1e-9:
                p_push += prob
            elif abs(avg_s - 0.25) < 1e-9:
                p_hloss += prob
            else:
                p_loss += prob

    # 有效勝率（走水不計勝負，即決勝負條件下之期望贏面；push_weight 精確兼容整盤／半盤／四分盤）
    eff_home = p_win + 0.75 * p_hwin + 0.5 * p_push + 0.25 * p_hloss
    push_w = p_push + 0.5 * (p_hwin + p_hloss)
    eff_no_push = (p_win + 0.5 * p_hwin) / max(1e-9, (1.0 - push_w))
    return {
        "p_win": round(p_win, 4),
        "p_half_win": round(p_hwin, 4),
        "p_push": round(p_push, 4),
        "p_half_loss": round(p_hloss, 4),
        "p_loss": round(p_loss, 4),
        "push_weight": round(push_w, 4),
        "effective_home_prob": round(eff_home, 4),
        "effective_away_prob": round(1.0 - eff_home, 4),
        "ex_push_home_prob": round(eff_no_push, 4),
        "ex_push_away_prob": round(1.0 - eff_no_push, 4),
        "fair_home_odds": round(1.0 / max(0.02, eff_no_push), 3),
        "fair_away_odds": round(1.0 / max(0.02, 1.0 - eff_no_push), 3),
    }


def _single_ou_outcomes(
    matrix: list[list[float]],
    line: float,
) -> dict[str, float]:
    """由波膽矩陣計算單一入球大細線（支援 2.25/2.75 四分盤）之機率。"""
    frac = round((line * 4.0) % 4)
    sub_lines = [line - 0.25, line + 0.25] if frac in (1, 3) else [line]

    p_over = p_hover = p_push = p_hunder = p_under = 0.0
    for h, row in enumerate(matrix):
        for a, prob in enumerate(row):
            tot = h + a
            scores = []
            for sl in sub_lines:
                diff = tot - sl
                if diff > 1e-9:
                    scores.append(1.0)
                elif abs(diff) <= 1e-9:
                    scores.append(0.5)
                else:
                    scores.append(0.0)
            avg_s = sum(scores) / len(scores)
            if abs(avg_s - 1.0) < 1e-9:
                p_over += prob
            elif abs(avg_s - 0.75) < 1e-9:
                p_hover += prob
            elif abs(avg_s - 0.5) < 1e-9:
                p_push += prob
            elif abs(avg_s - 0.25) < 1e-9:
                p_hunder += prob
            else:
                p_under += prob

    eff_over = p_over + 0.75 * p_hover + 0.5 * p_push + 0.25 * p_hunder
    push_w = p_push + 0.5 * (p_hover + p_hunder)
    ex_push_over = (p_over + 0.5 * p_hover) / max(1e-9, (1.0 - push_w))
    return {
        "p_over": round(p_over, 4),
        "p_half_over": round(p_hover, 4),
        "p_push": round(p_push, 4),
        "p_half_under": round(p_hunder, 4),
        "p_under": round(p_under, 4),
        "push_weight": round(push_w, 4),
        "effective_over_prob": round(eff_over, 4),
        "effective_under_prob": round(1.0 - eff_over, 4),
        "ex_push_over_prob": round(ex_push_over, 4),
        "ex_push_under_prob": round(1.0 - ex_push_over, 4),
        "fair_over_odds": round(1.0 / max(0.02, ex_push_over), 3),
        "fair_under_odds": round(1.0 / max(0.02, 1.0 - ex_push_over), 3),
    }


def predict_match_pure_football(
    rating_model: LeagueRatingModel,
    home_team: str,
    away_team: str,
    match_date: str,
    sim_cfg: dict[str, Any],
    intel: MatchIntelligenceBundle | None = None,
    kickoff_utc: str = "",
    news_headlines: list[str] | None = None,
    neutral_venue: bool = False,
    minute_sim_weight: float | None = None,
    home_red_rate: float | None = None,
    away_red_rate: float | None = None,
    home_fatigue: bool = False,
    away_fatigue: bool = False,
    home_backup_gk: bool = False,
    away_backup_gk: bool = False,
) -> MatchPrediction:
    """執行 100% 賠率盲測之純足球預測（v5.0 支援低位死守節奏下限阻尼與分鐘級馬爾可夫融合）。"""
    hp: TeamRatingProfile = rating_model.get_team(home_team)
    ap: TeamRatingProfile = rating_model.get_team(away_team)

    home_adv_scale = 1.0 if neutral_venue else float(sim_cfg.get("home_adv_scale", 1.0))
    goal_bias_scale = float(sim_cfg.get("goal_bias_scale", 1.0))
    home_adv = 1.0 if neutral_venue else rating_model.home_advantage * home_adv_scale
    # 基礎對手修正預期入球（主客場分拆評分＋聯賽獨立自學偏差修正）
    base_lam_h = rating_model.base_away_rate * home_adv * hp.home_attack * ap.away_defense * goal_bias_scale
    base_lam_a = rating_model.base_away_rate * ap.away_attack * hp.home_defense * goal_bias_scale

    # v5.0 對賽節奏下限阻尼（Pace Min-Damping）：當任一方屬低位死守慢節奏隊（pace_index < 0.90）
    # 且原始乘數總球偏高（> 2.65）時，按比例壓抑雙邊節奏，保留主客強弱比與對稱性，防止大波幻覺！
    h_pace = float(getattr(hp, "pace_index", 1.0))
    a_pace = float(getattr(ap, "pace_index", 1.0))
    min_pace = min(h_pace, a_pace)
    if min_pace < 0.90 and (base_lam_h + base_lam_a) > 2.65:
        pace_damp = max(0.86, 1.0 - 0.55 * (0.90 - min_pace))
        base_lam_h *= pace_damp
        base_lam_a *= pace_damp

    # 乘上第二層純足球臨場情報乘數
    h_mult = intel.home_lambda_mult if intel is not None else 1.0
    a_mult = intel.away_lambda_mult if intel is not None else 1.0

    min_lam = float(sim_cfg.get("min_lambda", 0.25))
    max_lam = float(sim_cfg.get("max_lambda", 4.20))
    lam_h = max(min_lam, min(max_lam, base_lam_h * h_mult))
    lam_a = max(min_lam, min(max_lam, base_lam_a * a_mult))

    rho = float(sim_cfg.get("rho", -0.10))
    max_goals = int(sim_cfg.get("max_goals", 10))
    temp_1x2 = float(sim_cfg.get("temperature_1x2", 1.0))

    mat = dixon_coles_matrix(lam_h, lam_a, rho=rho, max_goals=max_goals)
    min_w = float(sim_cfg.get("minute_sim_weight", 0.0)) if minute_sim_weight is None else float(minute_sim_weight)
    min_summary: dict[str, Any] = {}

    if min_w > 0.0:
        from football_v2.minute_simulator import (
            MinuteSimConfig,
            blend_score_matrices,
            simulate_match_exact_markov,
        )

        sim_c = MinuteSimConfig(max_goals=min(8, max_goals))
        rr_h = (0.088 if neutral_venue else sim_c.base_home_red_rate) if home_red_rate is None else home_red_rate
        rr_a = (0.088 if neutral_venue else sim_c.base_away_red_rate) if away_red_rate is None else away_red_rate
        ms = simulate_match_exact_markov(
            lam_h,
            lam_a,
            home_red_rate=rr_h,
            away_red_rate=rr_a,
            home_fatigue=home_fatigue,
            away_fatigue=away_fatigue,
            home_backup_gk=home_backup_gk,
            away_backup_gk=away_backup_gk,
            preserve_mean=True,
            cfg=sim_c,
        )
        # 對齊矩陣維度並進行已驗證之 50/50 混合融合
        padded_min = [[0.0] * (max_goals + 1) for _ in range(max_goals + 1)]
        ms_n = len(ms.score_matrix)
        for i in range(ms_n):
            for j in range(ms_n):
                padded_min[i][j] = ms.score_matrix[i][j]
        mat = blend_score_matrices(mat, padded_min, minute_weight=min_w)
        any_red_pct = round((1.0 - (1.0 - rr_h) * (1.0 - rr_a)) * 100.0, 1)
        min_summary = {
            "minute_weight": round(min_w, 2),
            "ht_draw_pct": round(ms.ht_prob_draw * 100.0, 1),
            "ht_00_pct": round(ms.ht_prob_0_0 * 100.0, 1),
            "late_76_90_xg": round(ms.phase_expected_goals.get("76-90+'", 0.0), 2),
            "red_risk_pct": any_red_pct,
            "if_ht_00_u25_pct": round(ms.if_ht_0_0_ft.get("prob_under_25", 0.0) * 100.0, 1),
            "phase_xg": ms.phase_expected_goals,
        }

    raw_h = sum(mat[h][a] for h in range(max_goals + 1) for a in range(h))
    raw_d = sum(mat[k][k] for k in range(max_goals + 1))
    raw_a = sum(mat[h][a] for h in range(max_goals + 1) for a in range(h + 1, max_goals + 1))

    p_h, p_d, p_a = _temp_scale_probs([raw_h, raw_d, raw_a], temp_1x2)

    btts = sum(mat[h][a] for h in range(1, max_goals + 1) for a in range(1, max_goals + 1))
    ou25 = _single_ou_outcomes(mat, 2.5)

    # 頭 5 大波膽
    scores = [
        (mat[h][a], f"{h}:{a}")
        for h in range(max_goals + 1)
        for a in range(max_goals + 1)
    ]
    scores.sort(key=lambda x: x[0], reverse=True)
    top5 = [{"score": sc, "prob_pct": round(pr * 100.0, 2)} for pr, sc in scores[:5]]
    if min_summary:
        min_summary["top3_scores"] = " / ".join(f"{s['score']}({s['prob_pct']:.0f}%)" for s in top5[:3])

    # 常用讓球線表（主隊視角）
    ah_lines = [-1.5, -1.25, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
    ah_table = {f"{ln:+g}": _single_ah_outcomes(mat, ln) for ln in ah_lines}

    # 常用入球大細表
    ou_lines = [1.5, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5]
    ou_table = {f"{ln:g}": _single_ou_outcomes(mat, ln) for ln in ou_lines}

    h_zh = team_display_zh(home_team)
    a_zh = team_display_zh(away_team)

    # 純足球主導方向與信心分級（嚴禁誇大字眼）
    max_p = max(p_h, p_d, p_a)
    if p_h >= p_a + 0.10:
        leaning = f"純球賽偏向主勝（{h_zh} {p_h*100:.1f}% vs 和 {p_d*100:.1f}% vs 客 {p_a*100:.1f}%）"
    elif p_a >= p_h + 0.10:
        leaning = f"純球賽偏向客勝（{a_zh} {p_a*100:.1f}% vs 和 {p_d*100:.1f}% vs 主 {p_h*100:.1f}%）"
    else:
        leaning = f"兩隊戰力接近・勢均力敵（主 {p_h*100:.1f}% / 和 {p_d*100:.1f}% / 客 {p_a*100:.1f}%）"

    if max_p >= 0.62:
        conf = "高分化度（戰力差距明顯）"
    elif max_p >= 0.48:
        conf = "中分化度（存在結構優勢）"
    else:
        conf = "低分化度（高方差膠著局）"

    exp_h_out = sum(h * mat[h][a] for h in range(max_goals + 1) for a in range(max_goals + 1)) if min_w > 0.0 else lam_h
    exp_a_out = sum(a * mat[h][a] for h in range(max_goals + 1) for a in range(max_goals + 1)) if min_w > 0.0 else lam_a

    return MatchPrediction(
        prediction_id=f"{rating_model.league}|{match_date[:10]}|{home_team}|{away_team}",
        league=rating_model.league,
        match_date=match_date[:10],
        kickoff_utc=kickoff_utc,
        home_team=home_team,
        away_team=away_team,
        home_name_zh=h_zh,
        away_name_zh=a_zh,
        official_xi_confirmed=bool(intel.home_lineup.xi_confirmed and intel.away_lineup.xi_confirmed) if intel else False,
        lambda_home=round(exp_h_out, 3),
        lambda_away=round(exp_a_out, 3),
        expected_total_goals=round(exp_h_out + exp_a_out, 3),
        prob_home_win=round(p_h, 4),
        prob_draw=round(p_d, 4),
        prob_away_win=round(p_a, 4),
        prob_btts_yes=round(btts, 4),
        prob_over_25=ou25["effective_over_prob"],
        prob_under_25=ou25["effective_under_prob"],
        top_scorelines=top5,
        ah_home_fair_table=ah_table,
        ou_fair_table=ou_table,
        primary_leaning_zh=leaning,
        confidence_band_zh=conf,
        home_power_index=hp.power_index,
        away_power_index=ap.power_index,
        attribution_home=intel.attribution_home if intel else {},
        attribution_away=intel.attribution_away if intel else {},
        home_lineup_notes=intel.home_lineup.notes_zh if intel else [],
        away_lineup_notes=intel.away_lineup.notes_zh if intel else [],
        tactical_notes_zh=intel.tactical_notes_zh if intel else [],
        news_headlines=list(news_headlines or []),
        minute_sim_summary=min_summary,
    )
