"""可選最終對照層：僅在用戶主動查詢派彩值搏率時使用（預設關閉，絕不反向影響預測模型）。

設計原則：
1. 本模組只接受「已鎖定之純足球獨立預測結果（MatchPrediction）」及用戶提供之香港馬會實盤賠率。
2. 完全唔讀取外圍莊家（Pinnacle 等）賠率，唔做外圍去水，只問一個問題：
   「以我哋自己由純足球情報推出嚟嘅獨立機率，馬會開出嘅派彩倍數有冇正期望值？」
"""

from __future__ import annotations

from dataclasses import dataclass

from football_v2.predictor import MatchPrediction


@dataclass(frozen=True)
class HKJCPayoutCheck:
    """純足球獨立機率對比馬會實盤派彩之期望值檢核結果。"""

    prediction_id: str
    market: str         # AH / OU
    selection_zh: str
    line_label: str
    hkjc_odds: float
    model_win_prob: float
    model_fair_odds: float
    expected_value_pct: float
    official_xi_confirmed: bool
    verdict_zh: str


def check_hkjc_payout_against_prediction(
    pred: MatchPrediction,
    market: str,
    side: str,
    home_or_ou_line: float,
    hkjc_odds: float,
    min_ev_pct: float = 3.0,
    min_prob: float = 0.50,
) -> HKJCPayoutCheck:
    """將已鎖定之純足球機率直接對比馬會實盤賠率，計算獨立期望值（支援四分盤）。"""
    mkt = market.strip().upper()
    sd = side.strip().lower()
    if mkt == "AH":
        key = f"{home_or_ou_line:+g}"
        if key not in pred.ah_home_fair_table:
            raise ValueError(f"讓球線 {key} 未在預設表內")
        row = pred.ah_home_fair_table[key]
        if sd in ("home", "主"):
            ev = (
                row["p_win"] * (hkjc_odds - 1.0)
                + row["p_half_win"] * (hkjc_odds - 1.0) * 0.5
                - row["p_half_loss"] * 0.5
                - row["p_loss"] * 1.0
            )
            eff_p = row["effective_home_prob"]
            fair_o = row["fair_home_odds"]
            sel_zh = f"{pred.home_name_zh} [{key}]"
        else:
            # 客隊贏即主隊輸
            ev = (
                row["p_loss"] * (hkjc_odds - 1.0)
                + row["p_half_loss"] * (hkjc_odds - 1.0) * 0.5
                - row["p_half_win"] * 0.5
                - row["p_win"] * 1.0
            )
            eff_p = row["effective_away_prob"]
            fair_o = row["fair_away_odds"]
            opp_key = f"{-home_or_ou_line:+g}"
            sel_zh = f"{pred.away_name_zh} [{opp_key}]"
    elif mkt == "OU":
        key = f"{home_or_ou_line:g}"
        if key not in pred.ou_fair_table:
            raise ValueError(f"入球線 {key} 未在預設表內")
        row = pred.ou_fair_table[key]
        if sd in ("over", "大"):
            ev = (
                row["p_over"] * (hkjc_odds - 1.0)
                + row["p_half_over"] * (hkjc_odds - 1.0) * 0.5
                - row["p_half_under"] * 0.5
                - row["p_under"] * 1.0
            )
            eff_p = row["effective_over_prob"]
            fair_o = row["fair_over_odds"]
            sel_zh = f"入球大 [{key}]"
        else:
            ev = (
                row["p_under"] * (hkjc_odds - 1.0)
                + row["p_half_under"] * (hkjc_odds - 1.0) * 0.5
                - row["p_half_over"] * 0.5
                - row["p_over"] * 1.0
            )
            eff_p = row["effective_under_prob"]
            fair_o = row["fair_under_odds"]
            sel_zh = f"入球細 [{key}]"
    else:
        raise ValueError("僅支援讓球（AH）或入球大細（OU）對照")

    ev_pct = round(ev * 100.0, 2)
    reasons: list[str] = []
    if not pred.official_xi_confirmed:
        reasons.append("尚未核實官方 22 人正選")
    if eff_p < min_prob:
        reasons.append(f"獨立有效贏面 {eff_p*100:.1f}% < {min_prob*100:.0f}%")
    if ev_pct < min_ev_pct:
        reasons.append(f"期望值 {ev_pct:+.2f}% < +{min_ev_pct:.1f}% 安全邊際")

    if not reasons:
        verdict = f"具備正期望值（+{ev_pct:.2f}%），可按個人紀律考慮平注"
    else:
        verdict = "暫不建議落注（" + "；".join(reasons) + "）"

    return HKJCPayoutCheck(
        prediction_id=pred.prediction_id,
        market=mkt,
        selection_zh=sel_zh,
        line_label=key,
        hkjc_odds=hkjc_odds,
        model_win_prob=round(eff_p, 4),
        model_fair_odds=fair_o,
        expected_value_pct=ev_pct,
        official_xi_confirmed=pred.official_xi_confirmed,
        verdict_zh=verdict,
    )
