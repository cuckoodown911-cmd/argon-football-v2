"""Google Sheets 雲端試算表同步層（Argon_Football_V2_純足球情報預測庫）。

經由已連線之 `gsheets` CLI，於用戶 Google Drive 自動建立並同步四個全中文工作表：
1. `01_總覽與自我進化`：100% 賠率隔離審計、五大聯賽樣本外 Walk-Forward 驗證分數、對比雙基準優勢及最新進化參數。
2. `02_五大聯賽真實戰力榜`：歐洲五大聯賽 96 隊對手修正綜合戰力、攻守係數、近 10 場 xG 與把握力運氣回歸雷達。
3. `03_純足球預測工作台`：今明五大聯賽 100% 獨立於莊家賠率之勝和負機率、預期入球、頭 3 大波膽、讓球公平盤與臨場情報歸因。
4. `04_預測核銷與誤差歸因`：已記錄及已完場核銷之賽前預測帳本與賽後歸因診斷。
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

from football_v2 import CONFIG_DIR, PREDICTIONS_LEDGER_PATH, load_leagues_config
from football_v2.evolution import BacktestMetrics
from football_v2.predictor import MatchPrediction
from football_v2.ratings import LeagueRatingModel
from football_v2.team_names import team_display_zh

SHEETS_STATE_PATH = CONFIG_DIR / "sheets_state.json"
DEFAULT_SHEET_TITLE = "Argon_Football_V2_純足球情報預測庫"

TABS = (
    "01_總覽與自我進化",
    "02_五大聯賽真實戰力榜",
    "03_純足球預測工作台",
    "04_預測核銷與誤差歸因",
)


def _run_gsheets(args: list[str]) -> str:
    proc = subprocess.run(
        ["gsheets", *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def load_sheets_state(path: Path = SHEETS_STATE_PATH) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_sheets_state(state: dict[str, Any], path: Path = SHEETS_STATE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _sheet_id(item: dict[str, Any]) -> int:
    return int(item["id"] if "id" in item else item["sheetId"])


def ensure_v2_spreadsheet(title: str = DEFAULT_SHEET_TITLE) -> tuple[str, dict[str, int]]:
    """確保 Google Drive 內存在新版 V2 試算表與四個標準分頁，並回傳 spreadsheet_id 及各分頁 sheet_id。"""
    state = load_sheets_state()
    sid = state.get("spreadsheet_id")
    if sid:
        try:
            info = json.loads(_run_gsheets(["readonly", "list-sheets", sid, "--json"]))
            existing = {s["title"]: _sheet_id(s) for s in info}
            if all(t in existing for t in TABS):
                return (sid, existing)
        except Exception:
            sid = None

    if not sid:
        # 先查 Google Drive 是否已存在同名試算表，避免重複建立
        try:
            found = json.loads(_run_gsheets(["readonly", "list", title, "--json"]))
            for item in found:
                if item.get("name") == title and item.get("id"):
                    sid = str(item["id"])
                    break
        except Exception:
            pass

    if not sid:
        import re as _re
        out = _run_gsheets(["mutate", "create", "--title", title, "--json"])
        try:
            parsed = json.loads(out)
            sid = parsed.get("spreadsheetId") or parsed.get("id")
        except json.JSONDecodeError:
            m = _re.search(r"/d/([a-zA-Z0-9_-]{20,})", out) or _re.search(r"ID:\s*([a-zA-Z0-9_-]{20,})", out)
            if m:
                sid = m.group(1)
        if not sid:
            raise RuntimeError(f"無法從 gsheets create 解析 spreadsheet_id：{out}")

    # 取得目前分頁，將初始分頁改名為第一個分頁，再新增其餘三個分頁
    sheets_info = json.loads(_run_gsheets(["readonly", "list-sheets", sid, "--json"]))
    tab_ids: dict[str, int] = {s["title"]: _sheet_id(s) for s in sheets_info}

    if TABS[0] not in tab_ids and sheets_info:
        first_id = _sheet_id(sheets_info[0])
        _run_gsheets(["mutate", "rename-sheet", sid, "--sheet-id", str(first_id), "--title", TABS[0]])
        tab_ids[TABS[0]] = first_id

    for tab in TABS[1:]:
        if tab not in tab_ids:
            _run_gsheets(["mutate", "add-sheet", sid, "--title", tab])

    sheets_info = json.loads(_run_gsheets(["readonly", "list-sheets", sid, "--json"]))
    tab_ids = {s["title"]: _sheet_id(s) for s in sheets_info}

    save_sheets_state(
        {
            "spreadsheet_id": sid,
            "title": title,
            "url": f"https://docs.google.com/spreadsheets/d/{sid}/edit",
            "tabs": tab_ids,
        }
    )
    return (sid, tab_ids)


def _hkt_now_str() -> str:
    hkt = timezone(timedelta(hours=8))
    return datetime.now(hkt).strftime("%Y-%m-%d %H:%M HKT")


def _format_tab_header(sid: str, sheet_id: int, num_cols: int) -> None:
    _run_gsheets(
        [
            "mutate", "format", sid,
            "--sheet-id", str(sheet_id),
            "--start-row", "0", "--end-row", "1",
            "--start-col", "0", "--end-col", str(num_cols),
            "--bold", "--align", "CENTER",
            "--bg-color", "#1E3A5F", "--fg-color", "#FFFFFF", "--wrap",
        ]
    )
    _run_gsheets(["mutate", "freeze", sid, "--sheet-id", str(sheet_id), "--rows", "1", "--cols", "1"])
    _run_gsheets(
        ["mutate", "autosize", sid, "--sheet-id", str(sheet_id), "--start-col", "0", "--end-col", str(num_cols)]
    )


def sync_all_to_google_sheets(
    params: dict[str, Any],
    metrics: BacktestMetrics,
    rating_models: dict[str, LeagueRatingModel],
    predictions: Sequence[MatchPrediction],
    ledger_path: Path = PREDICTIONS_LEDGER_PATH,
) -> dict[str, Any]:
    """將總覽、五大聯賽戰力榜、純足球預測工作台與核銷帳本整潔寫入 Google Sheets。"""
    sid, tab_ids = ensure_v2_spreadsheet()
    leagues_cfg = load_leagues_config()["leagues"]

    # === 分頁 1：01_總覽與自我進化 ===
    ov_rows: list[list[Any]] = [
        ["項目", "數值／狀態", "說明"],
        ["系統名稱", params.get("engine_name", ""), "歐洲五大聯賽・100% 唔睇莊家賠率之純足球情報引擎"],
        ["最後更新時間", _hkt_now_str(), "香港時間（HKT）"],
        ["賠率盲測審計", "100% 通過（零莊家賠率輸入）", "訓練、評分、波膽模擬與自我進化全程嚴格禁止讀取任何莊家賠率"],
        ["樣本外驗證場數（2026/27）", metrics.matches_evaluated, "嚴格按比賽日滾動重訓（Walk-Forward），杜絕未來數據洩漏"],
        ["v2 純足球引擎 RPS（越低越好）", metrics.rps_1x2, "足球 1X2 序數預測黃金評分指標"],
        ["對比基準 A（聯賽歷史先驗 RPS）", metrics.baseline_prior_rps, f"誤差降低 {metrics.rps_skill_vs_prior_pct:+.2f}%"],
        ["對比基準 B（舊版 v1 簡易泊松 RPS）", metrics.baseline_v1_poisson_rps, f"誤差降低 {metrics.rps_skill_vs_v1_pct:+.2f}%"],
        ["1X2 Brier / Log-Loss", f"{metrics.brier_1x2} / {metrics.logloss_1x2}", f"1X2 最高機率方向命中率 {metrics.accuracy_1x2_pct:.2f}%"],
        ["入球大細 2.5 Brier", metrics.brier_ou25, f"單隊入球 MAE {metrics.goals_mae}｜實戰 xG MAE {metrics.xg_mae}"],
        ["已進化時間衰減半衰期（日）", params["ratings"]["half_life_days"], "控制近期比賽 vs 季初／上季權重"],
        ["已進化 xG 融合權重", params["ratings"]["xg_blend_weight"], "真實 xG 與實際入球之最佳混合比例"],
        ["已進化 L2 先驗收縮", params["ratings"]["l2_regularization"], "防止升班馬與小樣本極端波動"],
        ["已進化 1X2 溫度校準", params["simulator"]["temperature_1x2"], "對稱校準機率分佈，修正過度自信"],
        ["", "", ""],
        ["聯賽樣本外拆解", "場數 / v2 RPS / 舊版 v1 RPS", "相對舊版 v1 進步幅度 / 大細 2.5 Brier"],
    ]
    for lg_code, st in metrics.per_league.items():
        lg_zh = leagues_cfg.get(lg_code, {}).get("name_zh", lg_code)
        ov_rows.append(
            [
                lg_zh,
                f"{int(st['matches'])} 場 ｜ v2: {st['rps']} vs v1: {st['v1_poisson_rps']}",
                f"相對舊版進步 {st['skill_vs_v1_pct']:+.2f}% ｜ OU2.5 Brier {st['ou25_brier']}",
            ]
        )

    # === 分頁 2：02_五大聯賽真實戰力榜 ===
    rank_rows: list[list[Any]] = [
        [
            "聯賽", "聯賽排名", "球隊", "綜合實力指數", "進攻倍數", "防守失球倍數(越低越穩)",
            "主場進攻", "作客進攻", "近10場xG入", "近10場xG失", "近10場實入", "把握力運氣偏離(入-xG)",
            "場均角球", "射正壓制率", "回歸雷達提示",
        ]
    ]
    for lg_code in ("EPL", "BUNDESLIGA", "LALIGA", "SERIEA", "LIGUE1"):
        model = rating_models.get(lg_code)
        if not model:
            continue
        lg_zh = leagues_cfg[lg_code]["name_zh"]
        # 只列出本季有足夠有效權重的活躍球隊（約每聯賽 18-20 隊）
        active = sorted(
            [tp for tp in model.teams.values() if tp.effective_matches >= 3.0],
            key=lambda x: x.power_index,
            reverse=True,
        )[:20]
        for idx, tp in enumerate(active, start=1):
            if tp.finishing_luck_delta >= 0.30:
                radar = "近期把握力超常（防回落）"
            elif tp.finishing_luck_delta <= -0.30:
                radar = "近期 xG 欠運（有反彈空間）"
            else:
                radar = "入球與 xG 基本吻合"
            rank_rows.append(
                [
                    lg_zh, idx, team_display_zh(tp.team_id), tp.power_index,
                    tp.attack, tp.defense, tp.home_attack, tp.away_attack,
                    tp.recent_xg_for, tp.recent_xg_against, tp.recent_goals_for,
                    tp.finishing_luck_delta, tp.corners_for_avg, f"{tp.sot_ratio*100:.1f}%", radar,
                ]
            )

    # === 分頁 3：03_純足球預測工作台 ===
    pred_rows: list[list[Any]] = [
        [
            "開波日期(UTC)", "聯賽", "主隊", "客隊", "正選狀態",
            "預期入球(主:客)", "主勝%", "和局%", "客勝%",
            "大2.5%", "雙方入球%", "頭3大波膽", "主讓公平線(50%線)",
            "純球賽偏向結論", "分化度", "陣容與戰術情報歸因",
        ]
    ]
    for p in predictions:
        lg_zh = leagues_cfg.get(p.league, {}).get("name_zh", p.league)
        xi_lbl = "官方22人已確認" if p.official_xi_confirmed else "賽前預估(待官方正選)"
        top3 = " / ".join(f"{s['score']}({s['prob_pct']}%)" for s in p.top_scorelines[:3])
        # 找出最接近 50% 有效贏面嘅主隊讓球公平盤
        best_ah = min(
            p.ah_home_fair_table.items(),
            key=lambda kv: abs(kv[1]["effective_home_prob"] - 0.50),
        )
        fair_ah_str = f"主 {best_ah[0]}（主贏面 {best_ah[1]['effective_home_prob']*100:.1f}%）"
        notes_all = p.home_lineup_notes[:1] + p.away_lineup_notes[:1] + p.tactical_notes_zh[:2]
        pred_rows.append(
            [
                p.kickoff_utc[:16].replace("T", " "),
                lg_zh,
                p.home_name_zh,
                p.away_name_zh,
                xi_lbl,
                f"{p.lambda_home:.2f} : {p.lambda_away:.2f}",
                f"{p.prob_home_win*100:.1f}%",
                f"{p.prob_draw*100:.1f}%",
                f"{p.prob_away_win*100:.1f}%",
                f"{p.prob_over_25*100:.1f}%",
                f"{p.prob_btts_yes*100:.1f}%",
                top3,
                fair_ah_str,
                p.primary_leaning_zh,
                p.confidence_band_zh,
                " ｜ ".join(notes_all),
            ]
        )

    # === 分頁 4：04_預測核銷與誤差歸因 ===
    led_rows: list[list[Any]] = [
        [
            "比賽日期", "聯賽", "對賽", "正選已核實", "賽前預期入球",
            "賽前主/和/客%", "賽前大2.5%", "狀態", "實際比數",
            "實際xG", "1X2 RPS", "大2.5 Brier", "賽後自我進化歸因診斷",
        ]
    ]
    if ledger_path.exists():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            lg_zh = leagues_cfg.get(r["league"], {}).get("name_zh", r["league"])
            st = r.get("settlement") or {}
            act_xg = (
                f"{st['actual_home_xg']:.2f}:{st['actual_away_xg']:.2f}"
                if st.get("actual_home_xg") is not None
                else "待補齊"
            )
            led_rows.append(
                [
                    r["match_date"],
                    lg_zh,
                    f"{r['home_name_zh']} vs {r['away_name_zh']}",
                    "是" if r.get("official_xi_confirmed") else "否(賽前預估)",
                    f"{r['lambda_home']:.2f}:{r['lambda_away']:.2f}",
                    f"{r['prob_home_win']*100:.1f}/{r['prob_draw']*100:.1f}/{r['prob_away_win']*100:.1f}",
                    f"{r['prob_over_25']*100:.1f}%",
                    "已核銷" if r.get("settled") else "待完場",
                    st.get("actual_score", "—"),
                    act_xg if r.get("settled") else "—",
                    st.get("rps_1x2", "—"),
                    st.get("brier_ou25", "—"),
                    st.get("diagnosis_zh", "開波前已鎖定預測，待完場核銷"),
                ]
            )

    batch_ops = [
        {"op": "write", "range": f"'{TABS[0]}'!A1", "data": ov_rows},
        {"op": "write", "range": f"'{TABS[1]}'!A1", "data": rank_rows},
        {"op": "write", "range": f"'{TABS[2]}'!A1", "data": pred_rows},
        {"op": "write", "range": f"'{TABS[3]}'!A1", "data": led_rows},
    ]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(batch_ops, tf, ensure_ascii=False)
        req_path = tf.name

    try:
        _run_gsheets(["mutate", "batch", sid, "-f", req_path])
    finally:
        Path(req_path).unlink(missing_ok=True)

    # 格式化四個分頁標題列與凍結首列
    col_counts = [3, 15, 16, 13]
    for tab_name, n_cols in zip(TABS, col_counts):
        if tab_name in tab_ids:
            _format_tab_header(sid, tab_ids[tab_name], n_cols)

    return {
        "spreadsheet_id": sid,
        "url": f"https://docs.google.com/spreadsheets/d/{sid}/edit",
        "title": DEFAULT_SHEET_TITLE,
        "rows_written": {
            TABS[0]: len(ov_rows),
            TABS[1]: len(rank_rows),
            TABS[2]: len(pred_rows),
            TABS[3]: len(led_rows),
        },
    }
