"""第一層：對手強度修正・時間衰減・主客分拆攻守戰力評分引擎（100% 獨立於賠率）。

核心原理：
1. 複合入球表現（Composite Effective xG）：
   - 當比賽擁有真實 `HxG / AxG` 時：`eff = xg_blend * real_xg + (1 - xg_blend) * goals`
   - 當歷史賽季缺乏 `HxG` 時，使用以真實射正數（SOT）、偏射數（HS-HST）、角球數（HC）擬合之合成 `synth_xg`，再與真實入球混合。
   -> 大幅降低「1 腳遠射偷雞贏 1:0」或「4:0 偶然大炒」嘅雜訊，同時保留真實把握力訊號。
2. 時間指數衰減 ＋ 跨季衰減：
   - 每場權重 `w = exp(-ln(2) * delta_days / half_life_days) * season_mult`
3. L2 正則化泊松聯立極大似然估計（Opponent-Adjusted Poisson Ratings）：
   - 聯立求解每支球隊嘅進攻評分 `att[i]`、防守評分 `def[i]`（數值愈高代表失球愈多）及聯賽主場優勢 `home_adv`：
     `E[home_eff] = base_rate * home_adv * att[home] * def[away]`
     `E[away_eff] = base_rate * att[away] * def[home]`
   - 透過 L2 先驗收縮（shrinkage toward 1.0）防止升班馬或小樣本過擬合；
   - 並額外估計主／客場分拆微調（venue_shrinkage）以及戰術風格檔案（角球威脅、控球／射正壓制、近 8 場把握力運氣偏離度 `goals - xG`）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Any, Sequence

from football_v2.ingestion import MatchRecord


@dataclass
class TeamRatingProfile:
    """單支球隊之對手修正攻守戰力與戰術風格檔案。"""

    team_id: str
    attack: float            # 進攻倍數（1.0 = 聯賽平均，>1 越強）
    defense: float           # 防守失球倍數（1.0 = 聯賽平均，<1 防守越穩）
    home_attack: float       # 主場進攻倍數
    away_attack: float       # 作客進攻倍數
    home_defense: float      # 主場防守失球倍數
    away_defense: float      # 作客防守失球倍數
    power_index: float       # log(attack / defense)，綜合實力指數（0 = 聯賽平均）
    effective_matches: float # 時間衰減後有效場數
    # 戰術風格與回歸指標（由近 10 場計算）
    recent_xg_for: float
    recent_xg_against: float
    recent_goals_for: float
    recent_goals_against: float
    finishing_luck_delta: float  # 近 10 場 (進球 - xG) / 場，正值代表近期超常發揮有回歸風險
    corners_for_avg: float
    corners_against_avg: float
    sot_ratio: float             # 射正佔比（壓制力指標）
    pace_index: float = 1.0      # 比賽節奏指數（<0.90 代表低位死守／慢節奏，>1.08 代表大開大合）


@dataclass
class LeagueRatingModel:
    """單一聯賽在指定截止日期 `as_of_date` 前訓練完成之對手修正評分模型。"""

    league: str
    as_of_date: str
    base_away_rate: float    # 聯賽客隊場均入球基準
    home_advantage: float    # 聯賽主場入球倍數（通常 ~1.20-1.30）
    league_avg_corners: float
    teams: dict[str, TeamRatingProfile]
    matches_used: int

    def get_team(self, team_id: str) -> TeamRatingProfile:
        if team_id in self.teams:
            return self.teams[team_id]
        # 未知升班馬回退至聯賽略偏弱先驗（防呆且合理）
        return TeamRatingProfile(
            team_id=team_id,
            attack=0.90,
            defense=1.10,
            home_attack=0.90,
            away_attack=0.90,
            home_defense=1.10,
            away_defense=1.10,
            power_index=math.log(0.90 / 1.10),
            effective_matches=0.0,
            recent_xg_for=1.10,
            recent_xg_against=1.45,
            recent_goals_for=1.10,
            recent_goals_against=1.45,
            finishing_luck_delta=0.0,
            corners_for_avg=self.league_avg_corners * 0.90,
            corners_against_avg=self.league_avg_corners * 1.10,
            sot_ratio=0.45,
        )


def compute_synthetic_xg(
    shots: int | None,
    sot: int | None,
    corners: int | None,
    goals: int,
    synth_cfg: dict[str, Any],
) -> float:
    """當歷史賽季未提供真實 HxG/AxG 時，以射正、偏射與角球計算合成 xG。"""
    if sot is None or shots is None:
        return float(goals)
    off_target = max(0, shots - sot)
    c = float(corners) if corners is not None else 4.5
    val = (
        float(synth_cfg.get("intercept", 0.14))
        + float(synth_cfg.get("sot_coef", 0.215)) * float(sot)
        + float(synth_cfg.get("off_target_coef", 0.042)) * float(off_target)
        + float(synth_cfg.get("corner_coef", 0.032)) * c
    )
    return max(0.05, min(5.5, val))


def effective_match_xg(
    rec: MatchRecord,
    xg_blend_weight: float,
    synth_cfg: dict[str, Any],
) -> tuple[float, float]:
    """回傳單場主客隊之複合有效預期入球（真實 xG 優先，缺乏則用合成 xG）。"""
    h_xg = (
        rec.home_xg
        if rec.home_xg is not None
        else compute_synthetic_xg(rec.home_shots, rec.home_sot, rec.home_corners, rec.home_goals, synth_cfg)
    )
    a_xg = (
        rec.away_xg
        if rec.away_xg is not None
        else compute_synthetic_xg(rec.away_shots, rec.away_sot, rec.away_corners, rec.away_goals, synth_cfg)
    )
    w = max(0.0, min(1.0, xg_blend_weight))
    eff_h = w * h_xg + (1.0 - w) * float(rec.home_goals)
    eff_a = w * a_xg + (1.0 - w) * float(rec.away_goals)
    return (max(0.02, eff_h), max(0.02, eff_a))


def fit_league_ratings(
    matches: Sequence[MatchRecord],
    league: str,
    as_of_date: str,
    ratings_cfg: dict[str, Any],
    current_season: str = "2627",
) -> LeagueRatingModel:
    """嚴格只使用 `match_date < as_of_date` 之比賽，求解對手強度修正攻守戰力。"""
    ref_d = date.fromisoformat(as_of_date[:10])
    half_life = max(15.0, float(ratings_cfg.get("half_life_days", 150.0)))
    season_mult = max(0.1, min(1.0, float(ratings_cfg.get("season_decay_multiplier", 0.55))))
    xg_blend = float(ratings_cfg.get("xg_blend_weight", 0.65))
    l2_reg = max(0.2, float(ratings_cfg.get("l2_regularization", 1.8)))
    venue_shrink = max(0.0, min(1.0, float(ratings_cfg.get("venue_shrinkage", 0.35))))
    max_iter = int(ratings_cfg.get("max_iterations", 45))
    synth_cfg = ratings_cfg.get("synthetic_xg_weights", {})

    ln2 = math.log(2.0)
    # 嚴格時間過濾：杜絕任何未來數據洩漏
    usable: list[tuple[MatchRecord, float, float, float]] = []
    team_set: set[str] = set()

    for m in matches:
        if m.match_date >= as_of_date[:10]:
            continue
        md = date.fromisoformat(m.match_date)
        delta_days = (ref_d - md).days
        if delta_days <= 0:
            continue
        w = math.exp(-ln2 * delta_days / half_life)
        if m.season != current_season:
            w *= season_mult
        if w < 1e-4:
            continue
        eff_h, eff_a = effective_match_xg(m, xg_blend, synth_cfg)
        usable.append((m, w, eff_h, eff_a))
        team_set.add(m.home_team)
        team_set.add(m.away_team)

    if not usable:
        return LeagueRatingModel(
            league=league,
            as_of_date=as_of_date[:10],
            base_away_rate=1.20,
            home_advantage=1.24,
            league_avg_corners=4.8,
            teams={},
            matches_used=0,
        )

    teams = sorted(team_set)
    # 聯賽加權平均主客入球基準
    sum_w = sum(w for _, w, _, _ in usable)
    mean_h = sum(w * eh for _, w, eh, _ in usable) / sum_w
    mean_a = sum(w * ea for _, w, _, ea in usable) / sum_w
    base_away = max(0.5, mean_a)
    home_adv = max(1.02, min(1.55, mean_h / base_away))

    # 聯賽平均角球數
    corner_vals = [
        (w, float(m.home_corners + m.away_corners) / 2.0)
        for m, w, _, _ in usable
        if m.home_corners is not None and m.away_corners is not None
    ]
    league_avg_corners = (
        sum(w * c for w, c in corner_vals) / sum(w for w, _ in corner_vals)
        if corner_vals
        else 4.8
    )

    # 聯立極大似然迭代求解（Gamma 先驗縮減等價於 L2 正則化，保證正定與收斂）
    att: dict[str, float] = {t: 1.0 for t in teams}
    dfn: dict[str, float] = {t: 1.0 for t in teams}
    prior_goals_for = l2_reg * ((mean_h + mean_a) / 2.0)
    prior_goals_ag = l2_reg * ((mean_h + mean_a) / 2.0)

    for _ in range(max_iter):
        max_delta = 0.0
        # 1. 更新每隊進攻評分 att[i]
        num_att = {t: prior_goals_for for t in teams}
        den_att = {t: prior_goals_for for t in teams}
        for m, w, eh, ea in usable:
            num_att[m.home_team] += w * eh
            den_att[m.home_team] += w * base_away * home_adv * dfn[m.away_team]
            num_att[m.away_team] += w * ea
            den_att[m.away_team] += w * base_away * dfn[m.home_team]

        new_att = {t: max(0.35, min(2.80, num_att[t] / max(1e-9, den_att[t]))) for t in teams}
        gmean_att = math.exp(sum(math.log(v) for v in new_att.values()) / len(teams))
        for t in teams:
            nxt = 0.70 * (new_att[t] / gmean_att) + 0.30 * att[t]
            max_delta = max(max_delta, abs(nxt - att[t]))
            att[t] = nxt

        # 2. 更新每隊防守評分 dfn[i]（越低越穩固）
        num_def = {t: prior_goals_ag for t in teams}
        den_def = {t: prior_goals_ag for t in teams}
        for m, w, eh, ea in usable:
            num_def[m.home_team] += w * ea
            den_def[m.home_team] += w * base_away * att[m.away_team]
            num_def[m.away_team] += w * eh
            den_def[m.away_team] += w * base_away * home_adv * att[m.home_team]

        new_def = {t: max(0.35, min(2.80, num_def[t] / max(1e-9, den_def[t]))) for t in teams}
        gmean_def = math.exp(sum(math.log(v) for v in new_def.values()) / len(teams))
        for t in teams:
            nxt = 0.70 * (new_def[t] / gmean_def) + 0.30 * dfn[t]
            max_delta = max(max_delta, abs(nxt - dfn[t]))
            dfn[t] = nxt

        # 3. 同步更新主場優勢 home_adv 與 base_away
        num_h = sum(w * eh for _, w, eh, _ in usable)
        den_h = sum(w * att[m.home_team] * dfn[m.away_team] for m, w, _, _ in usable)
        num_a = sum(w * ea for _, w, _, ea in usable)
        den_a = sum(w * att[m.away_team] * dfn[m.home_team] for m, w, _, _ in usable)
        if den_a > 1e-9 and den_h > 1e-9:
            base_away = max(0.5, num_a / den_a)
            home_adv = max(1.02, min(1.55, (num_h / den_h) / base_away))

        if max_delta < 5e-4:
            break

    # 主／客場分拆微調（以整體 att/dfn 為強先驗收縮，捕捉真正主場龍／作客蟲特徵）
    venue_prior = max(3.0, l2_reg * 2.5)
    h_att_num = {t: venue_prior * att[t] * mean_h for t in teams}
    h_att_den = {t: venue_prior * mean_h for t in teams}
    a_att_num = {t: venue_prior * att[t] * mean_a for t in teams}
    a_att_den = {t: venue_prior * mean_a for t in teams}
    h_def_num = {t: venue_prior * dfn[t] * mean_a for t in teams}
    h_def_den = {t: venue_prior * mean_a for t in teams}
    a_def_num = {t: venue_prior * dfn[t] * mean_h for t in teams}
    a_def_den = {t: venue_prior * mean_h for t in teams}
    eff_w_team = {t: 0.0 for t in teams}

    for m, w, eh, ea in usable:
        eff_w_team[m.home_team] += w
        eff_w_team[m.away_team] += w
        h_att_num[m.home_team] += w * eh
        h_att_den[m.home_team] += w * base_away * home_adv * dfn[m.away_team]
        a_att_num[m.away_team] += w * ea
        a_att_den[m.away_team] += w * base_away * dfn[m.home_team]
        h_def_num[m.home_team] += w * ea
        h_def_den[m.home_team] += w * base_away * att[m.away_team]
        a_def_num[m.away_team] += w * eh
        a_def_den[m.away_team] += w * base_away * home_adv * att[m.home_team]

    # 計算各隊近 10 場戰術風格與把握力回歸指標
    by_team_recent: dict[str, list[tuple[str, float, float, int, int, int | None, int | None, int | None, int | None]]] = {
        t: [] for t in teams
    }
    for m, _, _, _ in usable:
        h_xg = (
            m.home_xg
            if m.home_xg is not None
            else compute_synthetic_xg(m.home_shots, m.home_sot, m.home_corners, m.home_goals, synth_cfg)
        )
        a_xg = (
            m.away_xg
            if m.away_xg is not None
            else compute_synthetic_xg(m.away_shots, m.away_sot, m.away_corners, m.away_goals, synth_cfg)
        )
        by_team_recent[m.home_team].append(
            (m.match_date, h_xg, a_xg, m.home_goals, m.away_goals, m.home_corners, m.away_corners, m.home_sot, m.away_sot, m.home_shots, m.away_shots)
        )
        by_team_recent[m.away_team].append(
            (m.match_date, a_xg, h_xg, m.away_goals, m.home_goals, m.away_corners, m.home_corners, m.away_sot, m.home_sot, m.away_shots, m.home_shots)
        )

    shot_totals = [
        (w, float(m.home_shots + m.away_shots))
        for m, w, _, _ in usable
        if m.home_shots is not None and m.away_shots is not None
    ]
    lg_tot_shots = (
        sum(w * st for w, st in shot_totals) / sum(w for w, _ in shot_totals)
        if shot_totals
        else 24.5
    )
    lg_tot_xg = max(1.6, mean_h + mean_a)

    profiles: dict[str, TeamRatingProfile] = {}
    for t in teams:
        raw_ha = h_att_num[t] / max(1e-9, h_att_den[t])
        raw_aa = a_att_num[t] / max(1e-9, a_att_den[t])
        raw_hd = h_def_num[t] / max(1e-9, h_def_den[t])
        raw_ad = a_def_num[t] / max(1e-9, a_def_den[t])

        home_att = att[t] * (1.0 - venue_shrink) + raw_ha * venue_shrink
        away_att = att[t] * (1.0 - venue_shrink) + raw_aa * venue_shrink
        home_def = dfn[t] * (1.0 - venue_shrink) + raw_hd * venue_shrink
        away_def = dfn[t] * (1.0 - venue_shrink) + raw_ad * venue_shrink

        rec10 = sorted(by_team_recent[t], key=lambda x: x[0])[-10:]
        n10 = max(1, len(rec10))
        r_xgf = sum(x[1] for x in rec10) / n10
        r_xga = sum(x[2] for x in rec10) / n10
        r_gf = sum(x[3] for x in rec10) / n10
        r_ga = sum(x[4] for x in rec10) / n10
        luck = r_gf - r_xgf

        c_for = [x[5] for x in rec10 if x[5] is not None]
        c_ag = [x[6] for x in rec10 if x[6] is not None]
        cf_avg = sum(c_for) / len(c_for) if c_for else league_avg_corners
        ca_avg = sum(c_ag) / len(c_ag) if c_ag else league_avg_corners

        sot_f = sum(x[7] for x in rec10 if x[7] is not None)
        sot_a = sum(x[8] for x in rec10 if x[8] is not None)
        sot_ratio = (sot_f + 1.0) / (sot_f + sot_a + 2.0)

        # 計算收縮後比賽節奏指數 pace_index（綜合近10場雙方總xG與總射門量，先驗權重=5場防噪）
        xg_pace = (n10 * (r_xgf + r_xga) + 5.0 * lg_tot_xg) / ((n10 + 5.0) * lg_tot_xg)
        sh_pairs = [float(x[9] + x[10]) for x in rec10 if x[9] is not None and x[10] is not None]
        if sh_pairs:
            n_sh = len(sh_pairs)
            sh_pace = (sum(sh_pairs) + 5.0 * lg_tot_shots) / ((n_sh + 5.0) * max(10.0, lg_tot_shots))
            pace_idx = 0.60 * xg_pace + 0.40 * sh_pace
        else:
            pace_idx = xg_pace
        pace_idx = max(0.72, min(1.30, pace_idx))

        profiles[t] = TeamRatingProfile(
            team_id=t,
            attack=round(att[t], 4),
            defense=round(dfn[t], 4),
            home_attack=round(home_att, 4),
            away_attack=round(away_att, 4),
            home_defense=round(home_def, 4),
            away_defense=round(away_def, 4),
            power_index=round(math.log(att[t] / max(1e-9, dfn[t])), 4),
            effective_matches=round(eff_w_team[t], 2),
            recent_xg_for=round(r_xgf, 3),
            recent_xg_against=round(r_xga, 3),
            recent_goals_for=round(r_gf, 3),
            recent_goals_against=round(r_ga, 3),
            finishing_luck_delta=round(luck, 3),
            corners_for_avg=round(cf_avg, 2),
            corners_against_avg=round(ca_avg, 2),
            sot_ratio=round(sot_ratio, 3),
            pace_index=round(pace_idx, 3),
        )

    return LeagueRatingModel(
        league=league,
        as_of_date=as_of_date[:10],
        base_away_rate=round(base_away, 4),
        home_advantage=round(home_adv, 4),
        league_avg_corners=round(league_avg_corners, 2),
        teams=profiles,
        matches_used=len(usable),
    )


# 純足球結構性聯賽強度系數（僅作洲際盃跨聯賽攻守尺度對齊，100% 唔含任何莊家賠率）
# 數值代表該聯賽平均隊伍相對於歐洲五大聯賽平均水準之攻守綜合尺度
LEAGUE_STRENGTH_SCALE: dict[str, float] = {
    "EPL": 1.06,
    "LALIGA": 1.01,
    "BUNDESLIGA": 1.00,
    "SERIEA": 1.00,
    "LIGUE1": 0.96,
    "LIGA_PORTUGAL": 0.89,
    "EREDIVISIE": 0.86,
    "BELGIUM": 0.84,
    "TURKEY": 0.83,
    "CHAMPIONSHIP": 0.82,
    "SCOTLAND": 0.80,
    "GREECE": 0.80,
    "AUSTRIA": 0.78,
    "SWITZERLAND": 0.79,
    "DENMARK": 0.77,
    "NORWAY": 0.73,
    "SWEDEN": 0.72,
    "FINLAND": 0.68,
    "SAUDI": 0.90,
    "JLEAGUE": 0.84,
    "CHINA": 0.76,
    "ALEAGUE": 0.74,
}


def blend_continental_with_domestic_ratings(
    cup_model: LeagueRatingModel,
    domestic_models: dict[str, LeagueRatingModel],
    prior_matches: float = 12.0,
) -> LeagueRatingModel:
    """將洲際盃（歐聯／歐霸／歐協聯／亞冠）小樣本評分與各隊本國聯賽大樣本（含真實 xG）評分融合。

    權重公式：`w_cup = eff_cup / (eff_cup + prior_matches)`
    - 例：歐聯只踢 5 場時，`w_cup ≈ 5 / 17 ≈ 29%`，本國聯賽 50–90 場大樣本佔 ~71%，徹底避免小樣本極端波動。
    - 同時繼承本國聯賽之真實 `finishing_luck_delta` 與角球威脅，取代洲際盃空白統計。
    """
    is_afc = cup_model.league == "ACL"
    ref_scale = 0.84 if is_afc else 0.98

    # 建立 team_id -> (league_code, TeamRatingProfile) 快速索引
    dom_index: dict[str, tuple[str, TeamRatingProfile]] = {}
    for lg_code, dmod in domestic_models.items():
        if lg_code in ("UCL", "UEL", "UECL", "ACL"):
            continue
        for tid, prof in dmod.teams.items():
            # 若同隊跨聯賽出現，取有效場數較多者
            prev = dom_index.get(tid)
            if prev is None or prof.effective_matches > prev[1].effective_matches:
                dom_index[tid] = (lg_code, prof)

    blended_teams: dict[str, TeamRatingProfile] = {}
    all_tids = set(cup_model.teams.keys())
    for tid in all_tids:
        cprof = cup_model.teams[tid]
        dom_hit = dom_index.get(tid)
        if dom_hit is None or dom_hit[1].effective_matches < 5.0:
            blended_teams[tid] = cprof
            continue

        dom_lg, dprof = dom_hit
        lg_scale = LEAGUE_STRENGTH_SCALE.get(dom_lg, ref_scale)
        # 轉為相對於該洲際盃基準之攻守縮放（強聯賽進攻上調、失球下調）
        rel = max(0.75, min(1.25, lg_scale / ref_scale))
        d_att = dprof.attack * rel
        d_def = dprof.defense / rel
        d_hatt = dprof.home_attack * rel
        d_aatt = dprof.away_attack * rel
        d_hdef = dprof.home_defense / rel
        d_adef = dprof.away_defense / rel

        w_cup = cprof.effective_matches / max(1e-9, cprof.effective_matches + prior_matches)
        w_dom = 1.0 - w_cup

        def _geo(a: float, b: float) -> float:
            return math.exp(w_cup * math.log(max(0.2, a)) + w_dom * math.log(max(0.2, b)))

        b_att = _geo(cprof.attack, d_att)
        b_def = _geo(cprof.defense, d_def)
        b_hatt = _geo(cprof.home_attack, d_hatt)
        b_aatt = _geo(cprof.away_attack, d_aatt)
        b_hdef = _geo(cprof.home_defense, d_hdef)
        b_adef = _geo(cprof.away_defense, d_adef)

        # 若盃賽無把握力／角球數據，直接沿用本國聯賽真實 xG 檔案
        luck = dprof.finishing_luck_delta if abs(cprof.finishing_luck_delta) < 1e-6 else (
            w_cup * cprof.finishing_luck_delta + w_dom * dprof.finishing_luck_delta
        )
        blended_teams[tid] = TeamRatingProfile(
            team_id=tid,
            attack=round(b_att, 4),
            defense=round(b_def, 4),
            home_attack=round(b_hatt, 4),
            away_attack=round(b_aatt, 4),
            home_defense=round(b_hdef, 4),
            away_defense=round(b_adef, 4),
            power_index=round(math.log(b_att / max(1e-9, b_def)), 4),
            effective_matches=round(cprof.effective_matches + 0.5 * dprof.effective_matches, 2),
            recent_xg_for=round(w_cup * cprof.recent_xg_for + w_dom * dprof.recent_xg_for, 3),
            recent_xg_against=round(w_cup * cprof.recent_xg_against + w_dom * dprof.recent_xg_against, 3),
            recent_goals_for=round(w_cup * cprof.recent_goals_for + w_dom * dprof.recent_goals_for, 3),
            recent_goals_against=round(w_cup * cprof.recent_goals_against + w_dom * dprof.recent_goals_against, 3),
            finishing_luck_delta=round(luck, 3),
            corners_for_avg=round(dprof.corners_for_avg, 2),
            corners_against_avg=round(dprof.corners_against_avg, 2),
            sot_ratio=round(w_cup * cprof.sot_ratio + w_dom * dprof.sot_ratio, 3),
        )

    return LeagueRatingModel(
        league=cup_model.league,
        as_of_date=cup_model.as_of_date,
        base_away_rate=cup_model.base_away_rate,
        home_advantage=cup_model.home_advantage,
        league_avg_corners=cup_model.league_avg_corners,
        teams=blended_teams,
        matches_used=cup_model.matches_used,
    )

