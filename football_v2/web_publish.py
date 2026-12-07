"""靜態網站資料發佈層（輸出至 docs/data/site_data.json 供 GitHub Pages 即時讀取）。

每次引擎跑完新分析、自我進化或處理完用戶網站請求，均會呼叫本模組：
1. 維護 `docs/data/posts.json`（純足球分析動態牆，按時間倒序）；
2. 輸出完整 `docs/data/site_data.json`（包含系統狀態、653+ 場樣本外驗證、五大聯賽 100 隊戰力榜、未來賽事純足球預測及帳本核銷紀錄）。
全程嚴格維持 100% 賠率隔離與零誇大禁詞審計。
"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

from football_v2 import (
    FORBIDDEN_HYPE_WORDS,
    PREDICTIONS_LEDGER_PATH,
    ROOT_DIR,
    load_leagues_config,
)
from football_v2.evolution import BacktestMetrics
from football_v2.predictor import MatchPrediction
from football_v2.ratings import LeagueRatingModel
from football_v2.team_names import team_display_zh

DOCS_DIR = ROOT_DIR / "docs"
DOCS_DATA_DIR = DOCS_DIR / "data"
POSTS_PATH = DOCS_DATA_DIR / "posts.json"
SITE_DATA_PATH = DOCS_DATA_DIR / "site_data.json"
REPO_FULL_NAME = "cuckoodown911-cmd/argon-football-v2"


def _hkt_now_iso() -> str:
    hkt = timezone(timedelta(hours=8))
    return datetime.now(hkt).strftime("%Y-%m-%d %H:%M HKT")


def _guard_text(text: str) -> None:
    for word in FORBIDDEN_HYPE_WORDS:
        if word in text:
            raise ValueError(f"網站發佈內容觸發禁詞防護：{word}")


def load_posts(posts_path: Path = POSTS_PATH) -> list[dict[str, Any]]:
    if not posts_path.exists():
        return []
    return json.loads(posts_path.read_text(encoding="utf-8"))


def append_analysis_post(
    title: str,
    summary_zh: str,
    body_markdown: str,
    category: str = "純足球分析",
    tags: Sequence[str] = (),
    source_issue_number: int | None = None,
    posts_path: Path = POSTS_PATH,
) -> dict[str, Any]:
    """新增一篇純足球分析動態至網站動態牆（按最新排最前，最多保留 60 篇）。"""
    _guard_text(title)
    _guard_text(summary_zh)
    _guard_text(body_markdown)

    posts_path.parent.mkdir(parents=True, exist_ok=True)
    posts = load_posts(posts_path)
    now_utc = datetime.now(timezone.utc)
    post = {
        "id": f"post-{now_utc.strftime('%Y%m%d%H%M%S')}",
        "published_at_hkt": _hkt_now_iso(),
        "published_at_utc": now_utc.isoformat(timespec="seconds"),
        "category": category,
        "title": title,
        "summary_zh": summary_zh,
        "body_markdown": body_markdown,
        "tags": list(tags),
        "source_issue_number": source_issue_number,
    }
    posts.insert(0, post)
    posts = posts[:60]
    posts_path.write_text(json.dumps(posts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return post


def publish_site_data(
    params: dict[str, Any],
    metrics: BacktestMetrics,
    rating_models: dict[str, LeagueRatingModel],
    predictions: Sequence[MatchPrediction],
    sheet_url: str | None = None,
    ledger_path: Path = PREDICTIONS_LEDGER_PATH,
    posts_path: Path = POSTS_PATH,
    out_path: Path = SITE_DATA_PATH,
) -> Path:
    """輸出完整前端網站 JSON 數據包至 `docs/data/site_data.json`。"""
    leagues_cfg = load_leagues_config()["leagues"]

    # 1. 五大聯賽 100 隊對手修正戰力榜
    ratings_list: list[dict[str, Any]] = []
    for lg_code in ("EPL", "BUNDESLIGA", "LALIGA", "SERIEA", "LIGUE1"):
        model = rating_models.get(lg_code)
        if not model:
            continue
        lg_zh = leagues_cfg[lg_code]["name_zh"]
        active = sorted(
            [tp for tp in model.teams.values() if tp.effective_matches >= 3.0],
            key=lambda x: x.power_index,
            reverse=True,
        )[:20]
        for rank, tp in enumerate(active, start=1):
            if tp.finishing_luck_delta >= 0.30:
                radar = "超常把握（防回落）"
                radar_code = "over"
            elif tp.finishing_luck_delta <= -0.30:
                radar = "xG 欠運（有反彈）"
                radar_code = "under"
            else:
                radar = "表現吻合"
                radar_code = "neutral"
            ratings_list.append(
                {
                    "league": lg_code,
                    "league_zh": lg_zh,
                    "rank": rank,
                    "team_id": tp.team_id,
                    "team_zh": team_display_zh(tp.team_id),
                    "power_index": tp.power_index,
                    "attack": tp.attack,
                    "defense": tp.defense,
                    "home_attack": tp.home_attack,
                    "away_attack": tp.away_attack,
                    "home_defense": tp.home_defense,
                    "away_defense": tp.away_defense,
                    "recent_xg_for": tp.recent_xg_for,
                    "recent_xg_against": tp.recent_xg_against,
                    "recent_goals_for": tp.recent_goals_for,
                    "finishing_luck_delta": tp.finishing_luck_delta,
                    "corners_for_avg": tp.corners_for_avg,
                    "corners_against_avg": tp.corners_against_avg,
                    "sot_ratio_pct": round(tp.sot_ratio * 100.0, 1),
                    "radar_zh": radar,
                    "radar_code": radar_code,
                }
            )

    # 2. 聯賽基準係數（供前端即時雙隊模擬器使用）
    league_baselines: dict[str, dict[str, Any]] = {}
    for lg_code, model in rating_models.items():
        league_baselines[lg_code] = {
            "name_zh": leagues_cfg[lg_code]["name_zh"],
            "base_away_rate": model.base_away_rate,
            "home_advantage": model.home_advantage,
            "league_avg_corners": model.league_avg_corners,
            "matches_used": model.matches_used,
        }

    # 3. 未來賽事純足球預測
    pred_dicts: list[dict[str, Any]] = []
    for p in predictions:
        d = asdict(p)
        d["league_zh"] = leagues_cfg.get(p.league, {}).get("name_zh", p.league)
        # 轉為香港時間易讀字串
        try:
            dt_utc = datetime.fromisoformat(p.kickoff_utc.replace("Z", "+00:00"))
            d["kickoff_hkt"] = dt_utc.astimezone(timezone(timedelta(hours=8))).strftime("%m-%d %H:%M HKT")
        except Exception:
            d["kickoff_hkt"] = p.match_date
        pred_dicts.append(d)

    # 4. 預測核銷帳本
    ledger_items: list[dict[str, Any]] = []
    if ledger_path.exists():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                row["league_zh"] = leagues_cfg.get(row.get("league", ""), {}).get("name_zh", row.get("league", ""))
                ledger_items.append(row)
    ledger_items.sort(key=lambda x: (x.get("match_date", ""), x.get("prediction_id", "")), reverse=True)

    # 5. 分析動態牆
    posts = load_posts(posts_path)

    payload = {
        "meta": {
            "engine_name": params.get("engine_name", "Argon 純足球情報與賽果預測引擎 v2"),
            "updated_at_hkt": _hkt_now_iso(),
            "updated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "strict_odds_blind": True,
            "repo": REPO_FULL_NAME,
            "repo_url": f"https://github.com/{REPO_FULL_NAME}",
            "issues_url": f"https://github.com/{REPO_FULL_NAME}/issues",
            "pages_url": "https://cuckoodown911-cmd.github.io/argon-football-v2/",
            "google_sheet_url": sheet_url,
            "evolved_params": {
                "half_life_days": params["ratings"]["half_life_days"],
                "xg_blend_weight": params["ratings"]["xg_blend_weight"],
                "l2_regularization": params["ratings"]["l2_regularization"],
                "rho": params["simulator"]["rho"],
                "temperature_1x2": params["simulator"]["temperature_1x2"],
            },
        },
        "evolution": {
            "matches_evaluated": metrics.matches_evaluated,
            "rps_1x2": metrics.rps_1x2,
            "brier_1x2": metrics.brier_1x2,
            "logloss_1x2": metrics.logloss_1x2,
            "brier_ou25": metrics.brier_ou25,
            "goals_mae": metrics.goals_mae,
            "xg_mae": metrics.xg_mae,
            "accuracy_1x2_pct": metrics.accuracy_1x2_pct,
            "baseline_prior_rps": metrics.baseline_prior_rps,
            "baseline_v1_poisson_rps": metrics.baseline_v1_poisson_rps,
            "rps_skill_vs_prior_pct": metrics.rps_skill_vs_prior_pct,
            "rps_skill_vs_v1_pct": metrics.rps_skill_vs_v1_pct,
            "per_league": [
                {
                    "league": lg,
                    "league_zh": leagues_cfg.get(lg, {}).get("name_zh", lg),
                    **st,
                }
                for lg, st in metrics.per_league.items()
            ],
        },
        "league_baselines": league_baselines,
        "posts": posts,
        "predictions": pred_dicts,
        "ratings": ratings_list,
        "ledger": ledger_items[:120],
    }

    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    _guard_text(text)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    return out_path
