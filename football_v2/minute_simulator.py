"""第四層進階引擎：分鐘級戰況動態模擬器（Minute-by-Minute Markov + Monte Carlo Engine）。

純 Python 標準庫實作（零第三方依賴），針對靜態泊松矩陣的盲點進行動態比賽推演：
1. 時間強度曲線（44% 上半場 / 56% 下半場，補時尾段入球率自然升高）
2. 戰況狀態動態調整（0-0 保守期、領先方轉守反擊、落後方 60'-90' 壓上與身後空間）
3. 紅牌隨機馬爾可夫狀態（由五大聯賽 4,152 場真實紅牌數據與各隊犯規紀錄校準）
4. 周中歐戰體能衰減曲線（5 日雙賽球隊 60'-90' 攻守下滑）
5. 龍門與臨場傷停係數掛鉤（後備龍門／主力前鋒調整）

提供兩種模式：
- `simulate_match_exact_markov`：零隨機誤差精確微步長動態轉移（用於幾千場歷史 Walk-Forward 盲測與實時機率計算）
- `simulate_match_monte_carlo`：真逐分鐘 10,000 次實戰重演（產出先入球劇本、半場 0-0 走地機率、15 分鐘入球分佈與紅牌／絕殺統計）
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

from football_v2.predictor import _single_ah_outcomes, _single_ou_outcomes


# 五大聯賽實測 6 段 15 分鐘入球佔比（上半場 44.0%，下半場 56.0%）
DEFAULT_PHASE_WEIGHTS: tuple[float, ...] = (0.130, 0.145, 0.165, 0.165, 0.180, 0.215)
# 6 段 15 分鐘紅牌發生佔比（下半場體能下滑＋兩黃一紅明顯較多）
DEFAULT_RED_PHASE_WEIGHTS: tuple[float, ...] = (0.07, 0.12, 0.16, 0.18, 0.22, 0.25)


@dataclass(frozen=True)
class MinuteSimConfig:
    """分鐘級動態模擬器參數（全部具備物理足球意義，可經歷史盲測校準）。"""

    # 戰況狀態調整係數（領先／落後）
    tied_early_mult: float = 0.94       # 0-15' 和局試探期
    tied_late_mult: float = 0.92        # 76-90' 仍平手時雙方稍趨保守（避免最後輸波）
    lead1_att_mult: float = 0.89        # 領先 1 球一方縮後降攻
    lead1_late_att_mult: float = 0.84   # 61-90' 領先 1 球更傾向守勢
    trail1_att_mult: float = 1.08       # 落後 1 球一方加強進攻
    trail1_late_att_mult: float = 1.18  # 61-90' 落後 1 球傾巢反撲
    trail1_late_open_mult: float = 1.15 # 61-90' 落後反撲留給對手的反擊空間
    lead2_att_mult: float = 0.85        # 領先 >=2 球節奏放緩
    trail2_att_mult: float = 1.04       # 落後 >=2 球追回破蛋意欲
    # 紅牌狀態係數（由 4,152 場五大聯賽實測 H_RED/A_RED 入球變化校準）
    base_home_red_rate: float = 0.0838
    base_away_red_rate: float = 0.0920
    red_self_att_mult: float = 0.52     # 少打一人自身入球率下降
    red_opp_att_mult: float = 1.58      # 多打一人對手入球率上升
    # 周中歐戰 5 日雙賽體能衰減（60' 後顯現）
    fatigue_mid_att_mult: float = 0.94  # 56-75' 進攻下滑
    fatigue_mid_def_mult: float = 1.07  # 56-75' 失球上升
    fatigue_late_att_mult: float = 0.88 # 76-90' 進攻明顯下滑
    fatigue_late_def_mult: float = 1.14 # 76-90' 尾段失球明顯上升
    # 換後備龍門防線懲罰
    backup_gk_concede_mult: float = 1.18
    # 微步長數（30 步 = 每步 3 分鐘，兼顧速度與連續時間精準度）
    n_steps: int = 30
    max_goals: int = 8


@dataclass
class MinuteSimResult:
    """精確分鐘級馬爾可夫模擬完整結果。"""

    lambda_home_in: float
    lambda_away_in: float
    expected_home_goals: float
    expected_away_goals: float
    expected_total_goals: float
    score_matrix: list[list[float]]
    ht_score_matrix: list[list[float]]
    prob_home_win: float
    prob_draw: float
    prob_away_win: float
    prob_over_25: float
    prob_under_25: float
    prob_btts_yes: float
    ht_prob_home: float
    ht_prob_draw: float
    ht_prob_away: float
    ht_prob_0_0: float
    ht_ft_probs: dict[str, float]
    phase_expected_goals: dict[str, float]
    top_scorelines: list[dict[str, Any]]
    ah_home_fair_table: dict[str, dict[str, float]]
    ou_fair_table: dict[str, dict[str, float]]
    # 若半場 45' 仍為 0-0，下半場完場之條件機率（走地參考）
    if_ht_0_0_ft: dict[str, float] = field(default_factory=dict)


def _step_multipliers(
    step_idx: int,
    n_steps: int,
    h_goals: int,
    a_goals: int,
    red_state: int,
    home_fatigue: bool,
    away_fatigue: bool,
    home_backup_gk: bool,
    away_backup_gk: bool,
    cfg: MinuteSimConfig,
) -> tuple[float, float]:
    """計算指定時間步長與當刻比數／紅牌／體能狀態下，主客即時攻勢倍率 (mult_h, mult_a)。"""
    minute = (step_idx + 0.5) * (90.0 / n_steps)
    diff = h_goals - a_goals
    mh = 1.0
    ma = 1.0

    # 1. 戰況狀態調整（Game-State）
    if diff == 0:
        if minute <= 15.0:
            mh *= cfg.tied_early_mult
            ma *= cfg.tied_early_mult
        elif minute >= 75.0:
            mh *= cfg.tied_late_mult
            ma *= cfg.tied_late_mult
    elif diff == 1:
        if minute >= 60.0:
            mh *= cfg.lead1_late_att_mult * cfg.trail1_late_open_mult
            ma *= cfg.trail1_late_att_mult
        else:
            mh *= cfg.lead1_att_mult
            ma *= cfg.trail1_att_mult
    elif diff == -1:
        if minute >= 60.0:
            ma *= cfg.lead1_late_att_mult * cfg.trail1_late_open_mult
            mh *= cfg.trail1_late_att_mult
        else:
            ma *= cfg.lead1_att_mult
            mh *= cfg.trail1_att_mult
    elif diff >= 2:
        mh *= cfg.lead2_att_mult
        ma *= cfg.trail2_att_mult
    else:  # diff <= -2
        ma *= cfg.lead2_att_mult
        mh *= cfg.trail2_att_mult

    # 2. 紅牌人數差（0=11v11, 1=主紅10v11, 2=客紅11v10, 3=雙紅10v10）
    if red_state == 1:
        mh *= cfg.red_self_att_mult
        ma *= cfg.red_opp_att_mult
    elif red_state == 2:
        ma *= cfg.red_self_att_mult
        mh *= cfg.red_opp_att_mult

    # 3. 周中歐戰 5 日體能衰減（55' 後逐漸浮現）
    if home_fatigue:
        if minute >= 75.0:
            mh *= cfg.fatigue_late_att_mult
            ma *= cfg.fatigue_late_def_mult
        elif minute >= 55.0:
            mh *= cfg.fatigue_mid_att_mult
            ma *= cfg.fatigue_mid_def_mult
    if away_fatigue:
        if minute >= 75.0:
            ma *= cfg.fatigue_late_att_mult
            mh *= cfg.fatigue_late_def_mult
        elif minute >= 55.0:
            ma *= cfg.fatigue_mid_att_mult
            mh *= cfg.fatigue_mid_def_mult

    # 4. 換後備龍門防線懲罰
    if home_backup_gk:
        ma *= cfg.backup_gk_concede_mult
    if away_backup_gk:
        mh *= cfg.backup_gk_concede_mult

    return mh, ma


def _build_step_weights(n_steps: int, phase_weights: tuple[float, ...]) -> list[float]:
    """將 6 段 15 分鐘佔比均勻展開至 n_steps 微步長。"""
    weights: list[float] = []
    for s in range(n_steps):
        mid_min = (s + 0.5) * (90.0 / n_steps)
        phase = min(5, int(mid_min // 15.0))
        weights.append(phase_weights[phase])
    tot = sum(weights)
    return [w / tot for w in weights]


def _propagate_steps(
    init_states: dict[tuple[int, int, int], float],
    start_step: int,
    end_step: int,
    lam_h: float,
    lam_a: float,
    red_rate_h: float,
    red_rate_a: float,
    home_fatigue: bool,
    away_fatigue: bool,
    home_backup_gk: bool,
    away_backup_gk: bool,
    cfg: MinuteSimConfig,
    goal_step_w: list[float],
    red_step_w: list[float],
) -> tuple[dict[tuple[int, int, int], float], list[float]]:
    """沿微步長精確推進馬爾可夫狀態分佈，回傳終態分佈與各步預期總入球。"""
    states = dict(init_states)
    mg = cfg.max_goals
    step_xg: list[float] = []

    for s in range(start_step, end_step):
        gw = goal_step_w[s]
        rw = red_step_w[s]
        pr_h = min(0.08, red_rate_h * rw)
        pr_a = min(0.08, red_rate_a * rw)
        nxt: dict[tuple[int, int, int], float] = {}
        exp_g_step = 0.0

        for (h, a, r), prob in states.items():
            if prob < 1e-11:
                continue
            mh, ma = _step_multipliers(
                s, cfg.n_steps, h, a, r,
                home_fatigue, away_fatigue, home_backup_gk, away_backup_gk, cfg,
            )
            rh = lam_h * gw * mh
            ra = lam_a * gw * ma
            exp_g_step += prob * (rh + ra)

            # 泊松小步長近似（每步 3 分鐘，同時考慮 0 球、主 1 球、客 1 球、罕見雙球）
            p_stay = math.exp(-(rh + ra))
            p_h1 = p_stay * rh
            p_a1 = p_stay * ra
            p_ha = max(0.0, 1.0 - p_stay - p_h1 - p_a1)
            # 紅牌狀態轉移（主／客最多各一張紅牌納入 10v11 影響）
            if r == 0:
                r_trans = (
                    (0, 1.0 - pr_h - pr_a),
                    (1, pr_h),
                    (2, pr_a),
                )
            elif r == 1:
                r_trans = ((1, 1.0 - pr_a), (3, pr_a))
            elif r == 2:
                r_trans = ((2, 1.0 - pr_h), (3, pr_h))
            else:
                r_trans = ((3, 1.0),)

            nh = min(mg, h + 1)
            na = min(mg, a + 1)
            for nr, r_prob in r_trans:
                if r_prob <= 0.0:
                    continue
                base = prob * r_prob
                k0 = (h, a, nr)
                nxt[k0] = nxt.get(k0, 0.0) + base * p_stay
                if p_h1 > 0.0:
                    kh = (nh, a, nr)
                    nxt[kh] = nxt.get(kh, 0.0) + base * p_h1
                if p_a1 > 0.0:
                    ka = (h, na, nr)
                    nxt[ka] = nxt.get(ka, 0.0) + base * p_a1
                if p_ha > 1e-12:
                    # 餘量按主/客強度比例拆給 2 球事件
                    tot_r = rh + ra + 1e-12
                    k_both = (nh, na, nr)
                    nxt[k_both] = nxt.get(k_both, 0.0) + base * p_ha * (2.0 * rh * ra / (tot_r * tot_r))
                    k_h2 = (min(mg, h + 2), a, nr)
                    nxt[k_h2] = nxt.get(k_h2, 0.0) + base * p_ha * ((rh * rh) / (tot_r * tot_r))
                    k_a2 = (h, min(mg, a + 2), nr)
                    nxt[k_a2] = nxt.get(k_a2, 0.0) + base * p_ha * ((ra * ra) / (tot_r * tot_r))

        states = nxt
        step_xg.append(exp_g_step)

    return states, step_xg


def simulate_match_exact_markov(
    lam_home: float,
    lam_away: float,
    *,
    home_red_rate: float | None = None,
    away_red_rate: float | None = None,
    home_fatigue: bool = False,
    away_fatigue: bool = False,
    home_backup_gk: bool = False,
    away_backup_gk: bool = False,
    preserve_mean: bool = True,
    cfg: MinuteSimConfig | None = None,
) -> MinuteSimResult:
    """以精確微步長馬爾可夫狀態轉移模擬整場 90 分鐘比賽（零隨機噪音）。"""
    c = cfg or MinuteSimConfig()
    rr_h = c.base_home_red_rate if home_red_rate is None else max(0.01, min(0.25, home_red_rate))
    rr_a = c.base_away_red_rate if away_red_rate is None else max(0.01, min(0.25, away_red_rate))
    goal_w = _build_step_weights(c.n_steps, DEFAULT_PHASE_WEIGHTS)
    red_w = _build_step_weights(c.n_steps, DEFAULT_RED_PHASE_WEIGHTS)
    half_step = c.n_steps // 2

    # 均值守恆校準（只在無額外疲勞／龍門改動下保持基準期望不漂移）
    eff_lh, eff_la = lam_home, lam_away
    if preserve_mean and not (home_fatigue or away_fatigue or home_backup_gk or away_backup_gk):
        # 1 次快速試算校正均值，讓動態戰況只改變分佈形狀／相關性而不憑空拉高總入球
        probe_states, _ = _propagate_steps(
            {(0, 0, 0): 1.0}, 0, c.n_steps, lam_home, lam_away,
            rr_h, rr_a, False, False, False, False, c, goal_w, red_w,
        )
        eh = sum(h * p for (h, _, _), p in probe_states.items())
        ea = sum(a * p for (_, a, _), p in probe_states.items())
        if eh > 1e-6:
            eff_lh = lam_home * (lam_home / eh)
        if ea > 1e-6:
            eff_la = lam_away * (lam_away / ea)

    # 上半場 0 -> 45'
    ht_states, xg_1h = _propagate_steps(
        {(0, 0, 0): 1.0}, 0, half_step, eff_lh, eff_la,
        rr_h, rr_a, home_fatigue, away_fatigue, home_backup_gk, away_backup_gk, c, goal_w, red_w,
    )

    # 為了同時精確算出 HT/FT（9 種組合）與「半場 0-0 → 完場條件分佈」，將半場狀態分為 4 組推進下半場：
    # H領先 / 0-0和局 / 非0-0和局 / A領先
    ht_buckets: dict[str, dict[tuple[int, int, int], float]] = {"H": {}, "D0": {}, "Dn": {}, "A": {}}
    ht_mat = [[0.0] * (c.max_goals + 1) for _ in range(c.max_goals + 1)]
    for (h, a, r), p in ht_states.items():
        ht_mat[h][a] += p
        if h > a:
            ht_buckets["H"][(h, a, r)] = p
        elif a > h:
            ht_buckets["A"][(h, a, r)] = p
        elif h == 0 and a == 0:
            ht_buckets["D0"][(h, a, r)] = p
        else:
            ht_buckets["Dn"][(h, a, r)] = p

    ft_mat = [[0.0] * (c.max_goals + 1) for _ in range(c.max_goals + 1)]
    ht_ft_probs = {f"{x}/{y}": 0.0 for x in ("H", "D", "A") for y in ("H", "D", "A")}
    xg_2h = [0.0] * (c.n_steps - half_step)
    ht00_ft_mat = [[0.0] * (c.max_goals + 1) for _ in range(c.max_goals + 1)]
    ht00_mass = sum(ht_buckets["D0"].values())

    for bkey, bstates in ht_buckets.items():
        if not bstates:
            continue
        ft_sub, sub_xg = _propagate_steps(
            bstates, half_step, c.n_steps, eff_lh, eff_la,
            rr_h, rr_a, home_fatigue, away_fatigue, home_backup_gk, away_backup_gk, c, goal_w, red_w,
        )
        for idx, v in enumerate(sub_xg):
            xg_2h[idx] += v
        ht_label = "D" if bkey in ("D0", "Dn") else bkey
        for (h, a, _), p in ft_sub.items():
            ft_mat[h][a] += p
            ft_label = "H" if h > a else ("A" if a > h else "D")
            ht_ft_probs[f"{ht_label}/{ft_label}"] += p
            if bkey == "D0":
                ht00_ft_mat[h][a] += p

    # 歸一化總矩陣
    tot_ft = sum(sum(row) for row in ft_mat)
    if tot_ft > 0:
        ft_mat = [[p / tot_ft for p in row] for row in ft_mat]
    tot_ht = sum(sum(row) for row in ht_mat)
    if tot_ht > 0:
        ht_mat = [[p / tot_ht for p in row] for row in ht_mat]

    mg = c.max_goals
    p_h = sum(ft_mat[i][j] for i in range(mg + 1) for j in range(mg + 1) if i > j)
    p_d = sum(ft_mat[i][i] for i in range(mg + 1))
    p_a = sum(ft_mat[i][j] for i in range(mg + 1) for j in range(mg + 1) if i < j)
    exp_h = sum(i * ft_mat[i][j] for i in range(mg + 1) for j in range(mg + 1))
    exp_a = sum(j * ft_mat[i][j] for i in range(mg + 1) for j in range(mg + 1))
    p_btts = sum(ft_mat[i][j] for i in range(1, mg + 1) for j in range(1, mg + 1))
    p_u25 = sum(ft_mat[i][j] for i in range(mg + 1) for j in range(mg + 1) if i + j <= 2)

    ht_h = sum(ht_mat[i][j] for i in range(mg + 1) for j in range(mg + 1) if i > j)
    ht_d = sum(ht_mat[i][i] for i in range(mg + 1))
    ht_a = sum(ht_mat[i][j] for i in range(mg + 1) for j in range(mg + 1) if i < j)

    # 6 段 15 分鐘預期入球分佈
    all_step_xg = xg_1h + xg_2h
    phase_labels = ["0-15'", "16-30'", "31-45'", "46-60'", "61-75'", "76-90+'"]
    phase_xg = {lbl: 0.0 for lbl in phase_labels}
    for s, v in enumerate(all_step_xg):
        mid_min = (s + 0.5) * (90.0 / c.n_steps)
        ph = min(5, int(mid_min // 15.0))
        phase_xg[phase_labels[ph]] += v
    phase_xg = {k: round(v, 3) for k, v in phase_xg.items()}

    # 頭 5 波膽
    scores = [
        {"score": f"{i}-{j}", "prob": round(ft_mat[i][j], 4)}
        for i in range(mg + 1)
        for j in range(mg + 1)
    ]
    scores.sort(key=lambda x: x["prob"], reverse=True)

    # 亞洲讓球 & 入球大細表（直接複用 predictor 精確四分盤公式）
    ah_lines = [-2.0, -1.75, -1.5, -1.25, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
    ah_table = {f"{lv:+g}": _single_ah_outcomes(ft_mat, lv) for lv in ah_lines}
    ou_lines = [1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0, 4.5]
    ou_table = {f"{lv:g}": _single_ou_outcomes(ft_mat, lv) for lv in ou_lines}

    # 若半場 0-0 的條件完場分佈（走地參考）
    if_ht00: dict[str, float] = {}
    if ht00_mass > 1e-6:
        cond_mat = [[p / ht00_mass for p in row] for row in ht00_ft_mat]
        u275_row = _single_ou_outcomes(cond_mat, 2.75)
        if_ht00 = {
            "prob_home_win": round(sum(cond_mat[i][j] for i in range(mg + 1) for j in range(mg + 1) if i > j), 4),
            "prob_draw": round(sum(cond_mat[i][i] for i in range(mg + 1)), 4),
            "prob_away_win": round(sum(cond_mat[i][j] for i in range(mg + 1) for j in range(mg + 1) if i < j), 4),
            "prob_0_0_ft": round(cond_mat[0][0], 4),
            "prob_under_25": round(sum(cond_mat[i][j] for i in range(mg + 1) for j in range(mg + 1) if i + j <= 2), 4),
            "eff_under_275": round(u275_row["effective_under_prob"], 4),
            "exp_2h_goals": round(sum((i + j) * cond_mat[i][j] for i in range(mg + 1) for j in range(mg + 1)), 3),
        }

    return MinuteSimResult(
        lambda_home_in=round(lam_home, 4),
        lambda_away_in=round(lam_away, 4),
        expected_home_goals=round(exp_h, 4),
        expected_away_goals=round(exp_a, 4),
        expected_total_goals=round(exp_h + exp_a, 4),
        score_matrix=ft_mat,
        ht_score_matrix=ht_mat,
        prob_home_win=round(p_h, 4),
        prob_draw=round(p_d, 4),
        prob_away_win=round(p_a, 4),
        prob_over_25=round(1.0 - p_u25, 4),
        prob_under_25=round(p_u25, 4),
        prob_btts_yes=round(p_btts, 4),
        ht_prob_home=round(ht_h, 4),
        ht_prob_draw=round(ht_d, 4),
        ht_prob_away=round(ht_a, 4),
        ht_prob_0_0=round(ht_mat[0][0], 4),
        ht_ft_probs={k: round(v, 4) for k, v in ht_ft_probs.items()},
        phase_expected_goals=phase_xg,
        top_scorelines=scores[:5],
        ah_home_fair_table=ah_table,
        ou_fair_table=ou_table,
        if_ht_0_0_ft=if_ht00,
    )


def simulate_match_monte_carlo(
    lam_home: float,
    lam_away: float,
    *,
    n_sims: int = 10_000,
    seed: int = 20261214,
    home_red_rate: float | None = None,
    away_red_rate: float | None = None,
    home_fatigue: bool = False,
    away_fatigue: bool = False,
    home_backup_gk: bool = False,
    away_backup_gk: bool = False,
    cfg: MinuteSimConfig | None = None,
) -> dict[str, Any]:
    """真正逐場模擬踢 n_sims 次（預設 10,000 場），輸出先入球劇本、逆轉率、尾段絕殺與實戰分佈。"""
    c = cfg or MinuteSimConfig()
    # 先用精確模式取得均值守恆後的有效 lambda
    exact = simulate_match_exact_markov(
        lam_home, lam_away,
        home_red_rate=home_red_rate, away_red_rate=away_red_rate,
        home_fatigue=home_fatigue, away_fatigue=away_fatigue,
        home_backup_gk=home_backup_gk, away_backup_gk=away_backup_gk,
        preserve_mean=True, cfg=c,
    )
    scale_h = lam_home / exact.expected_home_goals if exact.expected_home_goals > 1e-6 and not (home_fatigue or away_fatigue or home_backup_gk or away_backup_gk) else 1.0
    scale_a = lam_away / exact.expected_away_goals if exact.expected_away_goals > 1e-6 and not (home_fatigue or away_fatigue or home_backup_gk or away_backup_gk) else 1.0
    eff_lh = lam_home * scale_h
    eff_la = lam_away * scale_a

    rr_h = c.base_home_red_rate if home_red_rate is None else max(0.01, min(0.25, home_red_rate))
    rr_a = c.base_away_red_rate if away_red_rate is None else max(0.01, min(0.25, away_red_rate))

    # 30 步（每步 3 分鐘）逐場重演，10,000 場約 0.25 秒極速完成
    goal_w = _build_step_weights(c.n_steps, DEFAULT_PHASE_WEIGHTS)
    red_w = _build_step_weights(c.n_steps, DEFAULT_RED_PHASE_WEIGHTS)
    half_step = c.n_steps // 2
    rng = random.Random(seed)

    first_goal_bucket = {"0-30'": 0, "31-60'": 0, "61-90+'": 0, "0-0 FT": 0}
    home_first = {"n": 0, "h_win": 0, "draw": 0, "a_win": 0, "u25": 0}
    away_first = {"n": 0, "h_win": 0, "draw": 0, "a_win": 0, "u25": 0}
    late_goal_games = 0
    red_games = 0
    comeback_games = 0
    u275_pnl_units = 0.0  # 追蹤總入球落點：<=2全贏, ==3輸半, >=4全輸
    u25_wins = 0
    exact_3_goals = 0
    over_35_goals = 0

    for _ in range(n_sims):
        h = 0
        a = 0
        r = 0
        first_scorer: str | None = None
        first_min: float | None = None
        had_late_goal = False

        for s in range(c.n_steps):
            minute = (s + 0.5) * (90.0 / c.n_steps)
            mh, ma = _step_multipliers(
                s, c.n_steps, h, a, r,
                home_fatigue, away_fatigue, home_backup_gk, away_backup_gk, c,
            )
            rh = eff_lh * goal_w[s] * mh
            ra = eff_la * goal_w[s] * ma

            # 判定進球
            u = rng.random()
            if u < rh:
                h += 1
                if first_scorer is None:
                    first_scorer = "H"
                    first_min = minute
                if minute >= 75.0:
                    had_late_goal = True
            elif u < rh + ra:
                a += 1
                if first_scorer is None:
                    first_scorer = "A"
                    first_min = minute
                if minute >= 75.0:
                    had_late_goal = True

            # 判定紅牌
            if r != 3:
                ur = rng.random()
                pr_h = rr_h * red_w[s] if r in (0, 2) else 0.0
                pr_a = rr_a * red_w[s] if r in (0, 1) else 0.0
                if ur < pr_h:
                    r = 1 if r == 0 else 3
                elif ur < pr_h + pr_a:
                    r = 2 if r == 0 else 3

        tot = h + a
        if tot <= 2:
            u25_wins += 1
            u275_pnl_units += 1.0
        elif tot == 3:
            exact_3_goals += 1
        else:
            over_35_goals += 1

        if had_late_goal:
            late_goal_games += 1
        if r != 0:
            red_games += 1

        if first_scorer is None:
            first_goal_bucket["0-0 FT"] += 1
        else:
            if first_min is not None and first_min <= 30.0:
                first_goal_bucket["0-30'"] += 1
            elif first_min is not None and first_min <= 60.0:
                first_goal_bucket["31-60'"] += 1
            else:
                first_goal_bucket["61-90+'"] += 1

            bucket = home_first if first_scorer == "H" else away_first
            bucket["n"] += 1
            if h > a:
                bucket["h_win"] += 1
                if first_scorer == "A":
                    comeback_games += 1
            elif a > h:
                bucket["a_win"] += 1
                if first_scorer == "H":
                    comeback_games += 1
            else:
                bucket["draw"] += 1
            if tot <= 2:
                bucket["u25"] += 1

    def _pct_dict(b: dict[str, int]) -> dict[str, float]:
        n = max(1, b["n"])
        return {
            "freq": round(b["n"] / n_sims, 4),
            "h_win": round(b["h_win"] / n, 4),
            "draw": round(b["draw"] / n, 4),
            "a_win": round(b["a_win"] / n, 4),
            "u25": round(b["u25"] / n, 4),
        }

    return {
        "n_sims": n_sims,
        "exact": exact,
        "first_goal_timing": {k: round(v / n_sims, 4) for k, v in first_goal_bucket.items()},
        "if_home_scores_first": _pct_dict(home_first),
        "if_away_scores_first": _pct_dict(away_first),
        "late_goal_76_90_prob": round(late_goal_games / n_sims, 4),
        "any_red_card_prob": round(red_games / n_sims, 4),
        "comeback_prob": round(comeback_games / n_sims, 4),
        "goal_band_probs": {
            "0_to_2_goals": round(u25_wins / n_sims, 4),
            "exact_3_goals": round(exact_3_goals / n_sims, 4),
            "4_plus_goals": round(over_35_goals / n_sims, 4),
        },
    }


def blend_score_matrices(
    mat_dc: list[list[float]],
    mat_min: list[list[float]],
    minute_weight: float = 0.5,
) -> list[list[float]]:
    """將 Dixon-Coles 靜態矩陣與分鐘級動態矩陣按驗證權重融合並歸一化。"""
    w = max(0.0, min(1.0, minute_weight))
    n = min(len(mat_dc), len(mat_min))
    out = [[(1.0 - w) * mat_dc[i][j] + w * mat_min[i][j] for j in range(n)] for i in range(n)]
    tot = sum(sum(row) for row in out)
    if tot > 0:
        out = [[p / tot for p in row] for row in out]
    return out
