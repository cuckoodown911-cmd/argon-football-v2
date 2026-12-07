"""第二層：球員級正選陣容強度、體能賽程負荷、戰術相剋與運氣回歸雷達（100% 獨立於賠率）。

完全唔再使用粗疏嘅「-1 前鋒 / -1 後衛」手工標籤：
1. 球員級正選強度比（Player-Level XI Impact）：
   - 由 ESPN 全季球員真實統計（正選次數、入球、助攻、射正、門將撲救與失球）計算每名球員嘅進攻貢獻與防守/門將結構價值。
   - 比較「今場官方確認 11 名正選」vs「球隊全季慣常最佳 11 人正選」，自動量化主力缺陣嘅真實戰力損耗，並列出關鍵缺陣名單與賽季數據。
   - 若開波前尚未公佈 22 人正選，則自動以「健康主力陣容（扣除傷停名單）」作賽前預估，並明確標記 `xi_status="預計正選（待官方確認）"`。
2. 體能與賽程密度（Rest & Congestion）：
   - 精準休息日數（`<= 3.5 日` 觸發短休疲勞係數）＋近 14 日作賽密集度。
3. 戰術風格相剋與回歸雷達（Tactical & Regression）：
   - 死球／角球壓迫力對比（我方角球產出 vs 對方角球失守）；
   - 近 10 場把握力運氣偏離（`goals - xG`）：若某隊近期大幅超常入球（運氣透支），模型會給予溫和回歸扣減；若長期製造大量 `xG` 卻入波偏少，給予正向回歸訊號。
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Sequence

from football_v2.ingestion import PlayerSeasonStat
from football_v2.ratings import TeamRatingProfile


@dataclass
class LineupImpactReport:
    """單隊陣容強度量化與關鍵缺陣明細。"""

    xi_confirmed: bool
    attack_mult: float
    defense_leak_mult: float  # >1 代表防守變弱（對手入球增加），<1 代表防守更穩
    attack_coverage_ratio: float
    defense_coverage_ratio: float
    gk_factor: float
    missing_key_players: list[str] = field(default_factory=list)
    notes_zh: list[str] = field(default_factory=list)


@dataclass
class MatchIntelligenceBundle:
    """單場賽事主客雙方完整臨場情報修正乘數與逐項歸因明細。"""

    home_lineup: LineupImpactReport
    away_lineup: LineupImpactReport
    home_lambda_mult: float
    away_lambda_mult: float
    home_rest_days: float | None
    away_rest_days: float | None
    home_matches_14d: int | None
    away_matches_14d: int | None
    attribution_home: dict[str, float]  # 各項對主隊預期入球之百分比貢獻
    attribution_away: dict[str, float]  # 各項對客隊預期入球之百分比貢獻
    tactical_notes_zh: list[str] = field(default_factory=list)


def _norm_player_name(name: str) -> str:
    norm = unicodedata.normalize("NFKD", name)
    no_acc = "".join(ch for ch in norm if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", " ", no_acc.lower()).strip()


def _match_player_in_set(player_name: str, starter_norms: set[str]) -> bool:
    p_norm = _norm_player_name(player_name)
    if p_norm in starter_norms:
        return True
    parts = p_norm.split()
    if not parts:
        return False
    last = parts[-1]
    if len(last) >= 4:
        for sn in starter_norms:
            sp = sn.split()
            if sp and sp[-1] == last and (len(parts) == 1 or sp[0][:1] == parts[0][:1]):
                return True
    return False


def _player_attack_value(p: PlayerSeasonStat) -> float:
    """以全季真實產出量化球員進攻價值（正選穩定度 + 入球 + 助攻 + 射正）。"""
    if p.position == "G":
        return 0.0
    base_involvement = p.starts * 0.22 + p.sub_ins * 0.06
    output = p.goals * 1.15 + p.assists * 0.85 + p.shots_on_target * 0.14 + p.shots * 0.03
    pos_w = {"F": 1.25, "M": 1.00, "D": 0.45}.get(p.position, 0.90)
    return (base_involvement + output) * pos_w


def _player_defense_value(p: PlayerSeasonStat) -> float:
    """以正選核心地位量化後衛與中場結構防守價值。"""
    if p.position == "G":
        return 0.0
    pos_w = {"D": 1.35, "M": 0.95, "F": 0.25}.get(p.position, 0.70)
    return (p.starts * 1.0 + p.sub_ins * 0.25) * pos_w


def evaluate_lineup_impact(
    roster: Sequence[PlayerSeasonStat],
    confirmed_starters: Sequence[str],
    intel_cfg: dict[str, Any],
) -> LineupImpactReport:
    """比較今場正選 11 人 vs 球隊全季慣常最佳 11 人，量化真實攻守影響。"""
    if not roster:
        return LineupImpactReport(
            xi_confirmed=len(confirmed_starters) == 11,
            attack_mult=1.0,
            defense_leak_mult=1.0,
            attack_coverage_ratio=1.0,
            defense_coverage_ratio=1.0,
            gk_factor=1.0,
            notes_zh=["暫無球員賽季細項數據，陣容係數維持 1.00"],
        )

    att_sens = float(intel_cfg.get("lineup_att_sensitivity", 0.35))
    def_sens = float(intel_cfg.get("lineup_def_sensitivity", 0.30))
    gk_sens = float(intel_cfg.get("gk_save_sensitivity", 0.18))
    max_shift = float(intel_cfg.get("max_lineup_shift", 0.22))

    # 建立球隊慣常最佳 11 人（1 門將 + 10 名正選次數最高非門將）
    gks = sorted([p for p in roster if p.position == "G"], key=lambda x: (x.starts, x.saves), reverse=True)
    outfield = sorted([p for p in roster if p.position != "G"], key=lambda x: (x.starts, x.goals + x.assists), reverse=True)

    normal_gk = gks[0] if gks else None
    normal_outfield = outfield[:10]
    if not normal_outfield or sum(p.starts for p in normal_outfield) == 0:
        return LineupImpactReport(
            xi_confirmed=len(confirmed_starters) == 11,
            attack_mult=1.0,
            defense_leak_mult=1.0,
            attack_coverage_ratio=1.0,
            defense_coverage_ratio=1.0,
            gk_factor=1.0,
            notes_zh=["季初樣本不足，陣容係數維持 1.00"],
        )

    xi_confirmed = len(confirmed_starters) == 11
    if xi_confirmed:
        starter_norms = {_norm_player_name(n) for n in confirmed_starters}
        active_players = [p for p in roster if _match_player_in_set(p.name, starter_norms)]
        active_gk = next((p for p in active_players if p.position == "G"), normal_gk)
        active_outfield = [p for p in active_players if p.position != "G"]
    else:
        # 未公佈官方正選時：取全隊健康球員中最強 10 名非門將 + 最強健康門將
        healthy_gks = [p for p in gks if not p.injured]
        healthy_out = [p for p in outfield if not p.injured]
        active_gk = healthy_gks[0] if healthy_gks else normal_gk
        active_outfield = healthy_out[:10] if healthy_out else normal_outfield

    norm_att = max(1e-6, sum(_player_attack_value(p) for p in normal_outfield))
    act_att = sum(_player_attack_value(p) for p in active_outfield)
    att_cov = max(0.45, min(1.25, act_att / norm_att))

    norm_def = max(1e-6, sum(_player_defense_value(p) for p in normal_outfield))
    act_def = sum(_player_defense_value(p) for p in active_outfield)
    def_cov = max(0.45, min(1.25, act_def / norm_def))

    # 門將撲救影響（一號門將缺陣時由副選頂上之額外失球風險）
    gk_leak = 1.0
    notes: list[str] = []
    if normal_gk and active_gk and normal_gk.player_id != active_gk.player_id and normal_gk.starts >= 4:
        norm_sv_rate = (normal_gk.saves + 2.0) / (normal_gk.saves + normal_gk.goals_conceded + 3.0)
        act_sv_rate = (active_gk.saves + 2.0) / (active_gk.saves + active_gk.goals_conceded + 3.0) if active_gk.appearances > 0 else 0.64
        gk_gap = max(0.02, norm_sv_rate - act_sv_rate)
        gk_leak = min(1.14, 1.0 + gk_sens * (0.45 + gk_gap * 2.5))
        notes.append(f"主力門將 {normal_gk.name}（{normal_gk.starts}次正選）缺陣，副選把關提高失球風險")

    # 找出缺陣嘅慣常主力（正選 >= 3 次且未入今場陣容）
    active_ids = {p.player_id for p in active_outfield}
    missing_keys: list[str] = []
    for p in normal_outfield:
        if p.player_id not in active_ids and p.starts >= 3:
            tag = f"{p.name}({p.position}, {p.starts}正選"
            if p.goals or p.assists:
                tag += f" {p.goals}球{p.assists}助"
            tag += ")"
            missing_keys.append(tag)

    att_shift = max(-max_shift, min(max_shift, (att_cov - 1.0) * att_sens))
    def_shift = max(-max_shift, min(max_shift, (1.0 - def_cov) * def_sens))
    attack_mult = round(max(1.0 - max_shift, min(1.0 + max_shift, 1.0 + att_shift)), 4)
    defense_leak_mult = round(max(1.0 - max_shift, min(1.0 + max_shift, (1.0 + def_shift) * gk_leak)), 4)

    if missing_keys:
        prefix = "官方正選缺少主力：" if xi_confirmed else "傷停名單缺陣主力："
        notes.append(prefix + "、".join(missing_keys[:4]))
    else:
        notes.append("主力骨幹齊整" if xi_confirmed else "暫無主要核心傷停報告（仍待官方 22 人正選確認）")

    return LineupImpactReport(
        xi_confirmed=xi_confirmed,
        attack_mult=attack_mult,
        defense_leak_mult=defense_leak_mult,
        attack_coverage_ratio=round(att_cov, 3),
        defense_coverage_ratio=round(def_cov, 3),
        gk_factor=round(gk_leak, 4),
        missing_key_players=missing_keys,
        notes_zh=notes,
    )


def _fatigue_multipliers(
    rest_days: float | None,
    matches_14d: int | None,
    intel_cfg: dict[str, Any],
) -> tuple[float, float, str | None]:
    """計算短休疲勞與密集賽程對攻守表現之乘數。"""
    att_delta = 0.0
    def_leak = 0.0
    note: str | None = None

    short_th = float(intel_cfg.get("short_rest_days_threshold", 3.5))
    short_att = float(intel_cfg.get("short_rest_att_penalty", -0.055))
    short_def = float(intel_cfg.get("short_rest_def_leak", 0.055))
    cong_th = int(intel_cfg.get("congestion_14d_threshold", 4))
    cong_pen = float(intel_cfg.get("congestion_penalty_per_extra_match", 0.03))

    if rest_days is not None and rest_days <= short_th:
        att_delta += short_att
        def_leak += short_def
        note = f"僅休 {rest_days:.0f} 日（短休疲勞影響攻守強度）"
    if matches_14d is not None and matches_14d >= cong_th:
        extra = matches_14d - cong_th + 1
        att_delta -= extra * cong_pen * 0.6
        def_leak += extra * cong_pen * 0.6
        c_txt = f"近 14 日已踢 {matches_14d} 場（賽程密集）"
        note = f"{note}；{c_txt}" if note else c_txt

    return (1.0 + att_delta, 1.0 + def_leak, note)


def build_match_intelligence(
    home_profile: TeamRatingProfile,
    away_profile: TeamRatingProfile,
    league_avg_corners: float,
    intel_cfg: dict[str, Any],
    home_roster: Sequence[PlayerSeasonStat] = (),
    away_roster: Sequence[PlayerSeasonStat] = (),
    home_starters: Sequence[str] = (),
    away_starters: Sequence[str] = (),
    home_rest_days: float | None = None,
    away_rest_days: float | None = None,
    home_matches_14d: int | None = None,
    away_matches_14d: int | None = None,
) -> MatchIntelligenceBundle:
    """整合球員正選、體能賽程、死球戰術相剋與把握力回歸，輸出透明歸因乘數。"""
    h_lu = evaluate_lineup_impact(home_roster, home_starters, intel_cfg)
    a_lu = evaluate_lineup_impact(away_roster, away_starters, intel_cfg)

    h_fat_att, h_fat_def, h_fat_note = _fatigue_multipliers(home_rest_days, home_matches_14d, intel_cfg)
    a_fat_att, a_fat_def, a_fat_note = _fatigue_multipliers(away_rest_days, away_matches_14d, intel_cfg)

    # 死球／角球戰術相剋：我方角球壓迫 vs 對方角球防守漏點
    sp_w = float(intel_cfg.get("set_piece_weight", 0.035))
    c_base = max(2.5, league_avg_corners)
    h_sp_edge = ((home_profile.corners_for_avg / c_base) - 1.0) + ((away_profile.corners_against_avg / c_base) - 1.0)
    a_sp_edge = ((away_profile.corners_for_avg / c_base) - 1.0) + ((home_profile.corners_against_avg / c_base) - 1.0)
    h_sp_mult = 1.0 + max(-0.08, min(0.08, h_sp_edge * sp_w))
    a_sp_mult = 1.0 + max(-0.08, min(0.08, a_sp_edge * sp_w))

    # 近期把握力運氣回歸雷達（finishing_luck_delta = goals - xG；超常發揮給予溫和負回歸）
    reg_w = float(intel_cfg.get("finishing_regression_weight", 0.04))
    h_reg_mult = 1.0 + max(-0.06, min(0.06, -home_profile.finishing_luck_delta * reg_w))
    a_reg_mult = 1.0 + max(-0.06, min(0.06, -away_profile.finishing_luck_delta * reg_w))

    # 合成主客隊總情報乘數（含邊界保護）
    max_total = float(intel_cfg.get("max_total_context_shift", 0.28))
    raw_h_mult = h_lu.attack_mult * a_lu.defense_leak_mult * h_fat_att * a_fat_def * h_sp_mult * h_reg_mult
    raw_a_mult = a_lu.attack_mult * h_lu.defense_leak_mult * a_fat_att * h_fat_def * a_sp_mult * a_reg_mult

    h_mult = round(max(1.0 - max_total, min(1.0 + max_total, raw_h_mult)), 4)
    a_mult = round(max(1.0 - max_total, min(1.0 + max_total, raw_a_mult)), 4)

    attr_h = {
        "己方正選進攻": round((h_lu.attack_mult - 1.0) * 100.0, 2),
        "對方防線／門將缺損": round((a_lu.defense_leak_mult - 1.0) * 100.0, 2),
        "體能與休息差": round((h_fat_att * a_fat_def - 1.0) * 100.0, 2),
        "角球／死球相剋": round((h_sp_mult - 1.0) * 100.0, 2),
        "把握力回歸修正": round((h_reg_mult - 1.0) * 100.0, 2),
    }
    attr_a = {
        "己方正選進攻": round((a_lu.attack_mult - 1.0) * 100.0, 2),
        "對方防線／門將缺損": round((h_lu.defense_leak_mult - 1.0) * 100.0, 2),
        "體能與休息差": round((a_fat_att * h_fat_def - 1.0) * 100.0, 2),
        "角球／死球相剋": round((a_sp_mult - 1.0) * 100.0, 2),
        "把握力回歸修正": round((a_reg_mult - 1.0) * 100.0, 2),
    }

    notes: list[str] = []
    if h_fat_note:
        notes.append(f"主隊體能：{h_fat_note}")
    if a_fat_note:
        notes.append(f"客隊體能：{a_fat_note}")
    if abs(home_profile.finishing_luck_delta) >= 0.30:
        direction = "近期入球遠高於 xG（存在回落風險）" if home_profile.finishing_luck_delta > 0 else "近期創造大量 xG 但欠運未轉化（存在反彈空間）"
        notes.append(f"主隊把握力雷達：{direction}（差值 {home_profile.finishing_luck_delta:+.2f}/場）")
    if abs(away_profile.finishing_luck_delta) >= 0.30:
        direction = "近期入球遠高於 xG（存在回落風險）" if away_profile.finishing_luck_delta > 0 else "近期創造大量 xG 但欠運未轉化（存在反彈空間）"
        notes.append(f"客隊把握力雷達：{direction}（差值 {away_profile.finishing_luck_delta:+.2f}/場）")
    if h_sp_edge >= 0.25:
        notes.append(f"死球相剋：主隊場均角球 {home_profile.corners_for_avg:.1f} 次壓制客隊防守（客場均失 {away_profile.corners_against_avg:.1f} 角）")
    elif a_sp_edge >= 0.25:
        notes.append(f"死球相剋：客隊場均角球 {away_profile.corners_for_avg:.1f} 次具死球威脅（主場均失 {home_profile.corners_against_avg:.1f} 角）")

    return MatchIntelligenceBundle(
        home_lineup=h_lu,
        away_lineup=a_lu,
        home_lambda_mult=h_mult,
        away_lambda_mult=a_mult,
        home_rest_days=home_rest_days,
        away_rest_days=away_rest_days,
        home_matches_14d=home_matches_14d,
        away_matches_14d=away_matches_14d,
        attribution_home=attr_h,
        attribution_away=attr_a,
        tactical_notes_zh=notes,
    )
