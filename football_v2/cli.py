"""Argon 純足球情報與賽果預測引擎 v2 統一命令列介面。

支援指令：
  python3 -m football_v2.cli run-all [--days-ahead 4] [--sync-sheets] [--force-refresh]
  python3 -m football_v2.cli sync [--force-refresh]
  python3 -m football_v2.cli evolve
  python3 -m football_v2.cli predict [--days-ahead 4]
  python3 -m football_v2.cli settle
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from football_v2 import (
    FORBIDDEN_HYPE_WORDS,
    REPORTS_DIR,
    load_leagues_config,
    load_model_params,
)
from football_v2.evolution import (
    BacktestMetrics,
    evolve_model_parameters,
    run_walk_forward_backtest,
    settle_predictions_from_history,
    upsert_prediction_ledger,
)
from football_v2.ingestion import (
    MatchRecord,
    fetch_upcoming_fixtures,
    load_merged_league_history,
)
from football_v2.intelligence import build_match_intelligence
from football_v2.predictor import MatchPrediction, predict_match_pure_football
from football_v2.ratings import (
    LeagueRatingModel,
    blend_continental_with_domestic_ratings,
    fit_league_ratings,
)
from football_v2.sheets_sync import sync_all_to_google_sheets
from football_v2.team_names import team_display_zh


def _guard_no_hype_words(text: str) -> None:
    for w in FORBIDDEN_HYPE_WORDS:
        if w in text:
            raise ValueError(f"報告觸發禁詞防護：{w}")


def load_all_top5_histories(force_refresh: bool = False) -> dict[str, list[MatchRecord]]:
    leagues_cfg = load_leagues_config()["leagues"]
    leagues = [lg for lg, meta in leagues_cfg.items() if meta.get("tier") == "core_top5"]
    return {
        lg: load_merged_league_history(lg, include_espn_recent=True, force_refresh=force_refresh)
        for lg in leagues
    }


def build_current_ratings(
    histories: dict[str, list[MatchRecord]],
    params: dict[str, Any],
) -> dict[str, LeagueRatingModel]:
    tomorrow = (datetime.now(timezone.utc).date() + timedelta(days=1)).isoformat()
    return {
        lg: fit_league_ratings(
            recs,
            league=lg,
            as_of_date=tomorrow,
            ratings_cfg=params["ratings"],
            current_season="2627",
        )
        for lg, recs in histories.items()
    }


def generate_upcoming_predictions(
    rating_models: dict[str, LeagueRatingModel],
    params: dict[str, Any],
    days_ahead: int = 4,
    global_days_ahead: int = 2,
    include_global_daily: bool = True,
    force_refresh: bool = False,
    log_to_ledger: bool = True,
) -> list[MatchPrediction]:
    """自動產生歐洲五大聯賽（未來 5 日）＋ 全球 36 個馬會主流聯賽（未來 48 小時）全部純足球預測。"""
    from football_v2.ingestion import scan_daily_global_fixtures

    preds_by_id: dict[str, MatchPrediction] = {}
    tomorrow = (datetime.now(timezone.utc).date() + timedelta(days=1)).isoformat()

    # 1. 歐洲五大聯賽（未來 days_ahead 日）
    for lg, model in rating_models.items():
        try:
            fixtures = fetch_upcoming_fixtures(
                lg, days_ahead=days_ahead, enrich_details=True, force_refresh=force_refresh
            )
        except Exception:
            continue
        for fx in fixtures:
            if fx.status == "post":
                continue
            intel = build_match_intelligence(
                home_profile=model.get_team(fx.home_team),
                away_profile=model.get_team(fx.away_team),
                league_avg_corners=model.league_avg_corners,
                intel_cfg=params["intelligence"],
                home_roster=fx.home_roster,
                away_roster=fx.away_roster,
                home_starters=fx.home_starters,
                away_starters=fx.away_starters,
                home_rest_days=fx.home_rest_days,
                away_rest_days=fx.away_rest_days,
                home_matches_14d=fx.home_matches_14d,
                away_matches_14d=fx.away_matches_14d,
            )
            pred = predict_match_pure_football(
                rating_model=model,
                home_team=fx.home_team,
                away_team=fx.away_team,
                match_date=fx.match_date,
                sim_cfg=params["simulator"],
                intel=intel,
                kickoff_utc=fx.kickoff_utc,
                news_headlines=fx.news_headlines,
            )
            preds_by_id[pred.prediction_id] = pred
            if log_to_ledger:
                upsert_prediction_ledger(pred)

    # 2. 全球 31 個延伸馬會主流聯賽（未來 48 小時有開波嘅全部自動拉入並建立對手修正模型）
    if include_global_daily and global_days_ahead >= 0:
        global_fxs = scan_daily_global_fixtures(
            days_ahead=global_days_ahead,
            tiers=("europe_extended", "global_fd_extra", "global_espn"),
            enrich_details=True,
            force_refresh=force_refresh,
        )
        for lg, fxs in global_fxs.items():
            try:
                recs = load_merged_league_history(lg, include_espn_recent=False, force_refresh=force_refresh)
                if len(recs) < 12:
                    continue
                model = fit_league_ratings(
                    recs, league=lg, as_of_date=tomorrow, ratings_cfg=params["ratings"], current_season="2627"
                )
                if lg in ("UCL", "UEL", "UECL", "ACL"):
                    model = blend_continental_with_domestic_ratings(model, rating_models, prior_matches=12.0)
            except Exception:
                continue
            for fx in fxs:
                if fx.status == "post":
                    continue
                if fx.home_team not in model.teams and fx.away_team not in model.teams:
                    continue
                intel = build_match_intelligence(
                    home_profile=model.get_team(fx.home_team),
                    away_profile=model.get_team(fx.away_team),
                    league_avg_corners=model.league_avg_corners,
                    intel_cfg=params["intelligence"],
                    home_roster=fx.home_roster,
                    away_roster=fx.away_roster,
                    home_starters=fx.home_starters,
                    away_starters=fx.away_starters,
                    home_rest_days=fx.home_rest_days,
                    away_rest_days=fx.away_rest_days,
                    home_matches_14d=fx.home_matches_14d,
                    away_matches_14d=fx.away_matches_14d,
                )
                pred = predict_match_pure_football(
                    rating_model=model,
                    home_team=fx.home_team,
                    away_team=fx.away_team,
                    match_date=fx.match_date,
                    sim_cfg=params["simulator"],
                    intel=intel,
                    kickoff_utc=fx.kickoff_utc,
                    news_headlines=fx.news_headlines,
                )
                preds_by_id[pred.prediction_id] = pred
                if log_to_ledger:
                    upsert_prediction_ledger(pred)

    preds = sorted(preds_by_id.values(), key=lambda p: (p.kickoff_utc, p.league, p.home_team))
    return preds


def write_evolution_report(
    params: dict[str, Any],
    metrics: BacktestMetrics,
    rating_models: dict[str, LeagueRatingModel],
    predictions: list[MatchPrediction],
    sheet_info: dict[str, Any] | None = None,
    out_path: Path = REPORTS_DIR / "evolution_report.md",
) -> Path:
    leagues_cfg = load_leagues_config()["leagues"]
    hkt_now = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M HKT")
    lines: list[str] = [
        "# Argon 純足球情報與賽果預測引擎 v2 — 自我進化與五大聯賽報告",
        "",
        f"- **更新時間**：{hkt_now}",
        "- **賠率隔離審計**：100% 獨立於莊家賠率（數據採集、攻守戰力、球員陣容、體能賽程、波膽模擬與自我進化全程零莊家賠率輸入）",
        f"- **已進化核心參數**：半衰期 `{params['ratings']['half_life_days']} 日` ｜ xG 混合權重 `{params['ratings']['xg_blend_weight']}` ｜ L2 收縮 `{params['ratings']['l2_regularization']}` ｜ 1X2 溫度 `{params['simulator']['temperature_1x2']}`",
    ]
    if sheet_info:
        lines.append(f"- **Google Sheets 試算表**：[{sheet_info['title']}]({sheet_info['url']})")

    lines.extend([
        "",
        "## 一、五大聯賽 2026/27 樣本外滾動驗證（Walk-Forward）",
        "",
        f"共嚴格按比賽日順序樣本外測試 **`{metrics.matches_evaluated}`** 場（完全零未來數據洩漏）：",
        "",
        "| 評分指標 | v2 純足球引擎 | 基準 A（聯賽歷史先驗） | 基準 B（舊版 v1 簡易泊松） |",
        "| :--- | :---: | :---: | :---: |",
        f"| **1X2 RPS（越低越好）** | **`{metrics.rps_1x2:.5f}`** | `{metrics.baseline_prior_rps:.5f}`（誤差降 `{metrics.rps_skill_vs_prior_pct:+.2f}%`） | `{metrics.baseline_v1_poisson_rps:.5f}`（誤差降 `{metrics.rps_skill_vs_v1_pct:+.2f}%`） |",
        f"| 1X2 Brier / Log-Loss | `{metrics.brier_1x2:.5f}` / `{metrics.logloss_1x2:.5f}` | — | — |",
        f"| 入球大細 2.5 Brier | `{metrics.brier_ou25:.5f}` | — | — |",
        f"| 單隊入球 MAE / 實戰 xG MAE | `{metrics.goals_mae:.4f}` / `{metrics.xg_mae}` | — | — |",
        f"| 1X2 最高機率方向命中率 | `{metrics.accuracy_1x2_pct:.2f}%` | — | — |",
        "",
        "### 各聯賽樣本外對比",
        "",
        "| 聯賽 | 樣本外場數 | v2 RPS | 舊版 v1 RPS | 相對舊版進步 | 大細 2.5 Brier |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for lg, st in metrics.per_league.items():
        lg_zh = leagues_cfg[lg]["name_zh"]
        lines.append(
            f"| {lg_zh} | {int(st['matches'])} | `{st['rps']:.4f}` | `{st['v1_poisson_rps']:.4f}` | `{st['skill_vs_v1_pct']:+.2f}%` | `{st['ou25_brier']:.4f}` |"
        )

    lines.extend(["", "## 二、五大聯賽最新對手修正戰力三甲", ""])
    for lg in ("EPL", "BUNDESLIGA", "LALIGA", "SERIEA", "LIGUE1"):
        model = rating_models.get(lg)
        if not model:
            continue
        top3 = sorted(
            [t for t in model.teams.values() if t.effective_matches >= 3.0],
            key=lambda x: x.power_index,
            reverse=True,
        )[:3]
        top_str = " ｜ ".join(
            f"{i}. {team_display_zh(t.team_id)}（戰力 `{t.power_index:+.3f}`，攻 `{t.attack:.2f}` / 防 `{t.defense:.2f}`）"
            for i, t in enumerate(top3, start=1)
        )
        lines.append(f"- **{leagues_cfg[lg]['name_zh']}**：{top_str}")

    lines.extend(["", "## 三、即將開波之五大聯賽純足球預測", ""])
    if not predictions:
        lines.append("- 目前查詢視窗內暫無未開波之五大聯賽賽事。")
    else:
        for p in predictions:
            lg_zh = leagues_cfg[p.league]["name_zh"]
            top3 = " / ".join(f"{s['score']}({s['prob_pct']}%)" for s in p.top_scorelines[:3])
            xi_str = "官方 22 人已確認" if p.official_xi_confirmed else "賽前預估（待官方 22 人正選）"
            lines.append(
                f"- **[{lg_zh}] {p.home_name_zh} vs {p.away_name_zh}**（`{p.kickoff_utc[:16].replace('T',' ')} UTC`｜{xi_str}）："
                f"預期入球 `{p.lambda_home:.2f}:{p.lambda_away:.2f}`｜主 `{p.prob_home_win*100:.1f}%` / 和 `{p.prob_draw*100:.1f}%` / 客 `{p.prob_away_win*100:.1f}%`｜大 2.5 `{p.prob_over_25*100:.1f}%`｜頭三波膽 `{top3}`"
            )

    content = "\n".join(lines) + "\n"
    _guard_no_hype_words(content)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(content, encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Argon 純足球情報與賽果預測引擎 v2")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_all = sub.add_parser("run-all", help="一鍵同步數據、自我進化驗證、預測未來賽事並同步 Google Sheets")
    p_all.add_argument("--days-ahead", type=int, default=4)
    p_all.add_argument("--sync-sheets", action="store_true")
    p_all.add_argument("--force-refresh", action="store_true")
    p_all.add_argument("--skip-evolve", action="store_true")

    p_sync = sub.add_parser("sync", help="同步五大聯賽純足球數據快取")
    p_sync.add_argument("--force-refresh", action="store_true")

    sub.add_parser("evolve", help="執行 2026/27 樣本外滾動驗證與自我進化")

    p_pred = sub.add_parser("predict", help="預測未來數日五大聯賽賽事")
    p_pred.add_argument("--days-ahead", type=int, default=4)
    p_pred.add_argument("--force-refresh", action="store_true")

    sub.add_parser("settle", help="自動核銷已完場之純足球預測帳本")

    args = parser.parse_args()

    if args.cmd == "sync":
        hist = load_all_top5_histories(force_refresh=args.force_refresh)
        summary = {lg: len(recs) for lg, recs in hist.items()}
        print(json.dumps({"synced_matches": summary}, ensure_ascii=False, indent=2))
        return

    if args.cmd == "evolve":
        hist = load_all_top5_histories(force_refresh=False)
        params, before_m, after_m, upgraded = evolve_model_parameters(hist, apply_upgrade=True)
        print(json.dumps({
            "upgraded": upgraded,
            "matches_evaluated": after_m.matches_evaluated,
            "rps_before": before_m.rps_1x2,
            "rps_after": after_m.rps_1x2,
            "baseline_prior_rps": after_m.baseline_prior_rps,
            "baseline_v1_rps": after_m.baseline_v1_poisson_rps,
            "skill_vs_v1_pct": after_m.rps_skill_vs_v1_pct,
        }, ensure_ascii=False, indent=2))
        return

    if args.cmd == "predict":
        hist = load_all_top5_histories(force_refresh=False)
        params = load_model_params()
        models = build_current_ratings(hist, params)
        preds = generate_upcoming_predictions(models, params, days_ahead=args.days_ahead, force_refresh=args.force_refresh)
        print(json.dumps([
            {
                "id": p.prediction_id,
                "kickoff": p.kickoff_utc,
                "match": f"{p.home_name_zh} vs {p.away_name_zh}",
                "xi": p.official_xi_confirmed,
                "lambda": f"{p.lambda_home}:{p.lambda_away}",
                "probs": [p.prob_home_win, p.prob_draw, p.prob_away_win],
                "top3": p.top_scorelines[:3],
            }
            for p in preds
        ], ensure_ascii=False, indent=2))
        return

    if args.cmd == "settle":
        hist = load_all_top5_histories(force_refresh=True)
        settled = settle_predictions_from_history(hist)
        print(json.dumps({"newly_settled": len(settled)}, ensure_ascii=False, indent=2))
        return

    if args.cmd == "run-all":
        hist = load_all_top5_histories(force_refresh=args.force_refresh)
        if args.skip_evolve:
            params = load_model_params()
            metrics = run_walk_forward_backtest(hist, params, eval_season="2627")
            upgraded = False
        else:
            params, _, metrics, upgraded = evolve_model_parameters(hist, apply_upgrade=True)

        settled = settle_predictions_from_history(hist)
        models = build_current_ratings(hist, params)
        preds = generate_upcoming_predictions(
            models, params, days_ahead=args.days_ahead, force_refresh=args.force_refresh, log_to_ledger=True
        )

        sheet_info = None
        if args.sync_sheets:
            sheet_info = sync_all_to_google_sheets(params, metrics, models, preds)

        from football_v2.sheets_sync import load_sheets_state
        from football_v2.web_publish import publish_site_data

        sheet_url = (sheet_info or {}).get("url") or load_sheets_state().get("url")
        site_json_path = publish_site_data(params, metrics, models, preds, sheet_url=sheet_url)
        report_path = write_evolution_report(params, metrics, models, preds, sheet_info=sheet_info)
        print(json.dumps({
            "upgraded_params": upgraded,
            "oos_matches": metrics.matches_evaluated,
            "oos_rps": metrics.rps_1x2,
            "baseline_prior_rps": metrics.baseline_prior_rps,
            "baseline_v1_rps": metrics.baseline_v1_poisson_rps,
            "skill_vs_prior_pct": metrics.rps_skill_vs_prior_pct,
            "skill_vs_v1_pct": metrics.rps_skill_vs_v1_pct,
            "newly_settled": len(settled),
            "upcoming_predictions": len(preds),
            "report_path": str(report_path),
            "site_data_path": str(site_json_path),
            "google_sheet": sheet_info,
        }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
