import unittest

from datetime import datetime, timezone

from football_v2.autopilot import (
    _prune_expired_traps,
    _settle_unit_pnl,
    _verify_process_honestly,
    classify_stage_window,
    format_odds_trajectory,
)
from football_v2.hkjc_live import parse_hkjc_line
from football_v2.team_names import canonical_team_id


class TestAutopilotV28(unittest.TestCase):
    def test_parse_hkjc_line(self) -> None:
        self.assertEqual(parse_hkjc_line("2.5"), 2.5)
        self.assertEqual(parse_hkjc_line("2.5/3.0"), 2.75)
        self.assertEqual(parse_hkjc_line("0.0/-0.5"), -0.25)
        self.assertEqual(parse_hkjc_line("+0.5/+1.0"), 0.75)
        self.assertIsNone(parse_hkjc_line(""))

    def test_stage_window_classification(self) -> None:
        self.assertEqual(classify_stage_window(360.0), "T6H")
        self.assertEqual(classify_stage_window(250.0), "T6H")
        self.assertEqual(classify_stage_window(180.0), "T2H")
        self.assertEqual(classify_stage_window(120.0), "T2H")
        self.assertEqual(classify_stage_window(45.0), "T45M")
        self.assertEqual(classify_stage_window(12.0), "T45M")
        self.assertIsNone(classify_stage_window(225.0))
        self.assertIsNone(classify_stage_window(5.0))

    def test_prune_expired_traps(self) -> None:
        now = datetime(2026, 12, 13, 22, 50, tzinfo=timezone.utc)
        traps = [
            {"fid": "OLD1", "kickOffTime": "2026-12-13T17:00:00Z"},
            {"fid": "LEGACY_NO_KO"},
            {"fid": "NEW1", "kickOffTime": "2026-12-14T17:30:00Z"},
        ]
        kept = _prune_expired_traps(traps, now)
        self.assertEqual([t["fid"] for t in kept], ["NEW1"])

    def test_filter_visible_active_hides_old_finished_games(self) -> None:
        from football_v2.autopilot import _filter_visible_active

        now = datetime(2026, 12, 15, 11, 50, tzinfo=timezone.utc)  # 19:50 HKT
        active = {
            "OLD_CANCEL": {"fid": "OLD_CANCEL", "status": "CANCEL", "kickOffTime": "2026-12-15T04:00:00+08:00"},
            "RECENT_CANCEL": {"fid": "RECENT_CANCEL", "status": "CANCEL", "kickOffTime": "2026-12-15T18:00:00+08:00"},
            "LIVE_GO": {"fid": "LIVE_GO", "status": "GO", "kickOffTime": "2026-12-15T18:30:00+08:00"},
            "UPCOMING": {"fid": "UPCOMING", "status": "PENDING", "kickOffTime": "2026-12-16T03:45:00+08:00"},
        }
        visible = _filter_visible_active(active, now)
        self.assertEqual([x["fid"] for x in visible], ["RECENT_CANCEL", "LIVE_GO", "UPCOMING"])

    def test_new_team_aliases(self) -> None:
        self.assertEqual(canonical_team_id("Manchester Utd"), "man_united")
        self.assertEqual(canonical_team_id("Guadalajara Chivas"), "guadalajara")
        self.assertEqual(canonical_team_id("Guadalajara"), "guadalajara")

    def test_odds_trajectory_formatting(self) -> None:
        hist = [
            {"stage": "T-6h", "odds": 1.51},
            {"stage": "T-2h", "odds": 1.53},
            {"stage": "T-45m", "odds": 1.51},
        ]
        self.assertEqual(format_odds_trajectory(hist), "T-6h 1.51 → T-2h 1.53 → T-45m 1.51")

    def test_quarter_line_settlement_math(self) -> None:
        pk_u = {"market": "HIL", "side": "Under", "line": 2.75}
        self.assertEqual(_settle_unit_pnl(pk_u, 1.89, 1, 0), ("✅ 全贏", 0.89))
        self.assertEqual(_settle_unit_pnl(pk_u, 1.89, 2, 1), ("⚠️ 輸半", -0.5))
        self.assertEqual(_settle_unit_pnl(pk_u, 1.89, 2, 2), ("❌ 全輸", -1.0))

        pk_u325 = {"market": "HIL", "side": "Under", "line": 3.25}
        self.assertEqual(_settle_unit_pnl(pk_u325, 1.78, 2, 1), ("✅ 贏半", 0.39))

        pk_h = {"market": "HDC", "side": "H", "line": -0.25}
        self.assertEqual(_settle_unit_pnl(pk_h, 1.88, 2, 1), ("✅ 全贏", 0.88))
        self.assertEqual(_settle_unit_pnl(pk_h, 1.88, 1, 1), ("⚠️ 輸半", -0.5))
        self.assertEqual(_settle_unit_pnl(pk_h, 1.88, 1, 3), ("❌ 全輸", -1.0))

    def test_honest_process_verification(self) -> None:
        pk_u = {"market": "HIL", "side": "Under", "line": 2.5}
        clean_box = {"home_poss": "48", "away_poss": "52", "home_shots": "8", "home_sot": "2", "away_shots": "5", "away_sot": "1"}
        lucky_box = {"home_poss": "45", "away_poss": "55", "home_shots": "5", "home_sot": "3", "away_shots": "14", "away_sot": "8"}
        self.assertIn("過程高度吻合", _verify_process_honestly(pk_u, 0.87, clean_box))
        self.assertIn("帶門將運氣", _verify_process_honestly(pk_u, 0.74, lucky_box))

    def test_raw_packet_is_strictly_blind(self) -> None:
        import tempfile
        from pathlib import Path
        from football_v2.autopilot import _fuzzy_match_team, _season_splits, _team_red_card_rate
        from football_v2.ingestion import MatchRecord
        from football_v2.raw_packet import build_and_write_raw_packet

        now = datetime(2026, 12, 14, 17, 0, tzinfo=timezone.utc)
        sample_hkjc = [
            {
                "fid": "FB0467",
                "kickOffTime": "2026-12-14T20:00:00Z",
                "league": "EPL",
                "tourn_ch": "英超",
                "home_en": "Hull City",
                "home_ch": "侯城",
                "away_en": "Tottenham",
                "away_ch": "熱刺",
                "pools": {
                    "HAD": [{"combs": {"H": 3.75, "D": 3.30, "A": 1.78}}],
                    "HDC": [{"cond": "+0.5/+1.0", "combs": {"H": 1.69, "A": 2.15}}],
                    "HIL": [{"cond": "2.5/3.0", "combs": {"H": 2.01, "L": 1.71}}],
                },
            },
            {
                "fid": "FB0606",
                "kickOffTime": "2026-12-15T20:00:00Z",
                "league": None,
                "tourn_ch": "英聯盃",
                "home_en": "Man City",
                "home_ch": "曼城",
                "away_en": "Bradford",
                "away_ch": "巴拉福特",
                "pools": {"HAD": [{"combs": {"H": 1.05, "D": 9.0, "A": 19.0}}]},
            },
        ]
        hist = [
            MatchRecord(
                "m1", "EPL", "2627", "2026-12-01", "hull", "brighton", 2, 0,
                home_xg=1.45, away_xg=0.72, home_shots=13, away_shots=8,
                home_sot=5, away_sot=2, home_corners=6, away_corners=3,
                home_fouls=11, away_fouls=12, home_red=0, away_red=0,
            ),
            MatchRecord(
                "m2", "EPL", "2627", "2026-12-06", "tottenham", "arsenal", 1, 1,
                home_xg=1.60, away_xg=1.10, home_shots=15, away_shots=11,
                home_sot=6, away_sot=4, home_corners=7, away_corners=5,
                home_fouls=10, away_fouls=9, home_red=0, away_red=0,
            ),
        ]

        def _fake_core(_slug: str, team_en: str) -> dict:
            if "Hull" in team_en:
                return {
                    "top3_attackers": [{"name": "O. McBurnie", "goals": 7, "assists": 3, "share_pct": 32.0}],
                    "top2_defenders": [{"name": "S. Ajayi", "starts": 15}, {"name": "L. Coyle", "starts": 13}],
                }
            return {
                "top3_attackers": [{"name": "M. Kudus", "goals": 4, "assists": 4, "share_pct": 28.0}],
                "top2_defenders": [{"name": "M. van de Ven", "starts": 14}, {"name": "C. Romero", "starts": 12}],
            }

        state: dict = {"raw_odds_open": {"FB0467": {"kickOffTime": "2026-12-14T20:00:00Z", "had": {"H": 4.05, "D": 3.50, "A": 1.68}, "hil_u": {"2.5/3.0": 1.71}}}}
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "daily_raw_packet.md"
            info = build_and_write_raw_packet(
                all_hkjc=sample_hkjc,
                leagues_cfg={"EPL": {"name_zh": "英超", "espn_slug": "eng.1"}},
                existing_histories={"EPL": hist},
                fatigue_map={},
                state=state,
                now_utc=now,
                fuzzy_match_fn=_fuzzy_match_team,
                season_splits_fn=_season_splits,
                red_rate_fn=_team_red_card_rate,
                output_path=out_p,
                fetch_core_fn=_fake_core,
                inspect_lineups_fn=None,
            )
            txt = out_p.read_text(encoding="utf-8")
            self.assertEqual(info["supported_count"], 1)
            self.assertEqual(info["other_count"], 1)
            self.assertIn("侯城 (Hull City) v 熱刺 (Tottenham)", txt)
            self.assertIn("主3.75(開4.05)", txt)
            self.assertIn("真實HxG", txt)
            self.assertIn("運氣背離", txt)
            self.assertIn("Top3火力", txt)
            self.assertIn("Top2後衛", txt)
            self.assertIn("O. McBurnie(7入3助/32%)", txt)
            self.assertIn("巴拉福特", txt)
            # 確保正文中零模型結論劇透（允許客觀歷史真實 HxG，禁止模型預期/勝率/EV/推介）
            body = txt.split("## 一、", 1)[1]
            for forbidden in ("EV +", "模型勝率", "模型總xG", "勿追", "GO 照買", "CANCEL", "推介"):
                self.assertNotIn(forbidden, body)

    def test_results_chart_and_ledger_stats(self) -> None:
        import json
        import tempfile
        from pathlib import Path
        from football_v2.results_chart import LEDGER_PATH, generate_results_artifacts

        with tempfile.TemporaryDirectory() as td:
            svg_p = Path(td) / "results_chart.svg"
            md_p = Path(td) / "results.md"

            # 1) 驗證實盤帳本整體結構（隨未來完場核銷增加永遠通過）
            stage_svg_p = Path(td) / "stage_chart.svg"
            live_info = generate_results_artifacts(
                ledger_path=LEDGER_PATH,
                svg_path=svg_p,
                md_path=md_p,
                stage_svg_path=stage_svg_p,
            )
            self.assertGreaterEqual(live_info["total"], 22)
            a_st = live_info["all_stats"]
            self.assertEqual(a_st["wins"] + a_st["pushes"] + a_st["losses"], a_st["total"])
            self.assertTrue(stage_svg_p.read_text(encoding="utf-8").startswith("<svg "))

            # 2) 驗證 12/10–12/13 基準 22 場精確盈虧與勝率
            base_lines = [ln for ln in LEDGER_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()][:22]
            base_ledger = Path(td) / "base22.jsonl"
            base_ledger.write_text("\n".join(base_lines) + "\n", encoding="utf-8")
            info = generate_results_artifacts(
                ledger_path=base_ledger,
                svg_path=svg_p,
                md_path=md_p,
                stage_svg_path=stage_svg_p,
            )

            self.assertEqual(info["total"], 22)
            self.assertEqual(info["all_stats"]["net_u"], 1.46)
            self.assertEqual(info["all_stats"]["win_rate"], 61.9)
            self.assertEqual(info["strict_stats"]["total"], 12)
            self.assertEqual(info["strict_stats"]["net_u"], 3.83)
            self.assertEqual(info["strict_stats"]["win_rate"], 75.0)
            self.assertEqual(info["post12_stats"]["total"], 8)
            self.assertEqual(info["post12_stats"]["net_u"], 4.10)
            self.assertEqual(info["post12_stats"]["win_rate"], 87.5)

            svg_txt = svg_p.read_text(encoding="utf-8")
            md_txt = md_p.read_text(encoding="utf-8")
            self.assertTrue(svg_txt.startswith("<svg "))
            self.assertIn("</svg>", svg_txt)
            self.assertIn("+1.46u", svg_txt)
            self.assertIn("+3.83u", svg_txt)
            self.assertIn("![Argon 實戰盈虧與勝率走勢圖](./results_chart.svg)", md_txt)
            self.assertIn("![Argon 四時間段入市策略多線對比圖](./stage_chart.svg)", md_txt)
            self.assertIn("京都不死鳥 v 千葉市原", md_txt)

            # 3) 跨年測試：確保 2027-01-02 紀錄正確歸入 2026-12-12 後階段
            cross_ledger = Path(td) / "cross.jsonl"
            cross_ledger.write_text(
                "\n".join(base_lines)
                + "\n"
                + json.dumps(
                    {
                        "fid": "FB9999",
                        "ko_hkt": "01-02 23:00",
                        "date": "2027-01-02",
                        "league": "EPL",
                        "league_zh": "英超",
                        "match": "測試主 v 測試客",
                        "pick": "入球細 2.5 球",
                        "final_odds": 1.80,
                        "score": "1-0",
                        "result": "✅ 全贏",
                        "pnl_u": 0.80,
                        "era": "strict_v29",
                        "process_audit": "✅ 測試跨年",
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            cross_info = generate_results_artifacts(
                ledger_path=cross_ledger,
                svg_path=svg_p,
                md_path=md_p,
                stage_svg_path=stage_svg_p,
            )
            self.assertEqual(cross_info["post12_stats"]["total"], 9)
            self.assertEqual(cross_info["post12_stats"]["net_u"], 4.90)

    def test_four_stage_locking_settlement_and_chart_rendering(self) -> None:
        import tempfile
        from pathlib import Path
        from football_v2.autopilot import record_stage_snapshot, settle_stage_tracker
        from football_v2.results_chart import compute_stage_stats, load_ledger, render_stage_comparison_svg

        state: dict = {"stage_tracker": {}}
        t0 = datetime(2026, 12, 14, 11, 11, tzinfo=timezone.utc)
        t1 = datetime(2026, 12, 14, 12, 52, tzinfo=timezone.utc)
        t2 = datetime(2026, 12, 14, 16, 39, tzinfo=timezone.utc)
        t3 = datetime(2026, 12, 14, 19, 41, tzinfo=timezone.utc)
        t_ft = datetime(2026, 12, 14, 23, 0, tzinfo=timezone.utc)

        hull_meta = {
            "fid": "FB0467",
            "kickOffTime": "2026-12-15T04:00:00+08:00",
            "league": "EPL",
            "league_zh": "英超",
            "espn_slug": "eng.1",
            "home_en": "Hull City",
            "away_en": "Tottenham",
            "home_ch": "侯城",
            "away_ch": "熱刺",
        }
        hull_pk = {"market": "HIL", "side": "Under", "line": 2.75, "cond": "2.5/3.0", "label": "入球細 2.5/3.0 球"}
        record_stage_snapshot(state, hull_meta, "EARLY", "BUY", hull_pk, 1.71, 0.6604, 14.4, t0)
        # 重複寫入同一階段不得覆蓋原先鎖定嘅機率與水位！
        record_stage_snapshot(state, hull_meta, "EARLY", "BUY", hull_pk, 1.55, 0.7200, 11.0, t1)
        self.assertEqual(state["stage_tracker"]["FB0467"]["stages"]["EARLY"]["odds"], 1.71)
        self.assertEqual(state["stage_tracker"]["FB0467"]["stages"]["EARLY"]["model_p"], 0.6604)

        record_stage_snapshot(state, hull_meta, "T6H", "BUY", hull_pk, 1.71, 0.6636, 14.9, t1)
        record_stage_snapshot(state, hull_meta, "T2H", "BUY", hull_pk, 1.71, 0.6636, 14.9, t2)
        record_stage_snapshot(state, hull_meta, "T45M", "CANCEL", hull_pk, 1.64, 0.6636, 10.3, t3, reason="主力輪換")

        benf_meta = {
            "fid": "FB0544",
            "kickOffTime": "2026-12-15T04:15:00+08:00",
            "league": "LIGA_PORTUGAL",
            "league_zh": "葡超",
            "espn_slug": "por.1",
            "home_en": "Benfica",
            "away_en": "Braga",
            "home_ch": "賓菲加",
            "away_ch": "布拉加",
        }
        benf_pk = {"market": "HIL", "side": "Under", "line": 3.25, "cond": "3.0/3.5", "label": "入球細 3.0/3.5 球"}
        record_stage_snapshot(state, benf_meta, "T6H", "BUY", benf_pk, 1.77, 0.6252, 11.9, t1)
        record_stage_snapshot(state, benf_meta, "T2H", "CANCEL", benf_pk, 1.88, 0.6252, 18.8, t2, reason="走水")

        def _fake_box(_slug: str, home_en: str, _away_en: str, _ko: str) -> dict:
            if home_en == "Hull City":
                return {"home_goals": 2, "away_goals": 0, "home_poss": "20", "away_poss": "80", "home_shots": "11", "home_sot": "5", "away_shots": "21", "away_sot": "6"}
            return {"home_goals": 3, "away_goals": 2, "home_poss": "61", "away_poss": "39", "home_shots": "27", "home_sot": "10", "away_shots": "12", "away_sot": "5"}

        with tempfile.TemporaryDirectory() as td:
            sl_path = Path(td) / "stage_ledger.jsonl"
            settled = settle_stage_tracker(state, now_utc=t_ft, stage_ledger_path=sl_path, fetch_box_fn=_fake_box)
            self.assertEqual(len(settled), 2)
            # 重跑不得重複寫入！
            settled_again = settle_stage_tracker(state, now_utc=t_ft, stage_ledger_path=sl_path, fetch_box_fn=_fake_box)
            self.assertEqual(len(settled_again), 0)

            rows = load_ledger(sl_path)
            st = compute_stage_stats(rows)
            self.assertEqual(st["by_stage"]["EARLY"]["net_u"], 0.71)
            self.assertEqual(st["by_stage"]["EARLY"]["win_rate"], 100.0)
            self.assertEqual(st["by_stage"]["T6H"]["net_u"], -0.29)
            self.assertEqual(st["by_stage"]["T6H"]["win_rate"], 50.0)
            self.assertEqual(st["by_stage"]["T2H"]["net_u"], 0.71)
            self.assertEqual(st["by_stage"]["T2H"]["cancel_saved_u"], 1.0)
            self.assertEqual(st["by_stage"]["T45M"]["total"], 0)
            self.assertEqual(st["by_stage"]["T45M"]["cancel_saved_u"], -0.64)
            self.assertEqual(st["total_saved_u"], 0.36)

            svg = render_stage_comparison_svg(rows, "2026-12-15 09:10 HKT")
            self.assertTrue(svg.startswith("<svg "))
            self.assertIn("</svg>", svg)
            self.assertIn("+0.36u", svg)
            self.assertIn("-0.29u", svg)

    def test_v291_ev_cap_efl_midweek_and_team_aliases(self) -> None:
        from types import SimpleNamespace
        from football_v2.autopilot import _days_since_last_match, _evaluate_pick_options
        from football_v2.ingestion import MatchRecord

        # 1) football-data E2/E3 短隊名 ↔ ESPN 全名必須 100% 對齊
        self.assertEqual(canonical_team_id("Peterboro"), canonical_team_id("Peterborough United"))
        self.assertEqual(canonical_team_id("Oxford"), canonical_team_id("Oxford United"))
        self.assertEqual(canonical_team_id("Doncaster"), canonical_team_id("Doncaster Rovers"))
        self.assertEqual(canonical_team_id("Sheffield Weds"), canonical_team_id("Sheffield Wednesday"))
        self.assertEqual(canonical_team_id("Bristol Rvs"), canonical_team_id("Bristol Rovers"))

        # 2) 周中 3 日快車偵測
        recs = [MatchRecord("m1", "LEAGUE1", "2627", "2026-12-12", "peterborough_united", "barnsley", 0, 0)]
        self.assertEqual(_days_since_last_match(recs, "peterborough_united", "2026-12-15T19:45:00Z"), 3)

        # 3) 過度誇張 EV (+48%) 與英甲周中快車／英甲客勝均必須被硬閘口攔截
        split_ok = {
            "all": {"gp": 18, "ga_avg": 1.1},
            "home": {"gp": 9, "ga_avg": 1.0, "blowout_gf3": 0},
            "away": {"gp": 9, "ga_avg": 1.1, "blowout_gf3": 0},
            "l5_gp": 5,
            "l4_wins": 3,
            "l5_tot_avg": 2.0,
            "l5_u25_cnt": 3,
            "l5_ga_avg": 1.0,
        }
        pred_absurd = SimpleNamespace(
            prob_home_win=0.25,
            prob_away_win=0.62,
            expected_total_goals=1.60,
            ah_home_fair_table={},
            ou_fair_table={
                "2.5": {
                    "p_over": 0.21,
                    "p_half_over": 0.0,
                    "p_half_under": 0.0,
                    "p_under": 0.79,
                    "effective_over_prob": 0.21,
                    "effective_under_prob": 0.79,
                }
            },
        )
        m_l1 = {
            "fid": "FB0601",
            "kickOffTime": "2026-12-15T19:45:00Z",
            "league": "LEAGUE1",
            "league_zh": "英甲",
            "home_ch": "彼德堡",
            "away_ch": "諾士郡",
            "pools": {
                "HAD": [{"combs": {"H": 2.11, "D": 3.25, "A": 1.95}}],
                "HIL": [{"cond": "2.5", "combs": {"H": 1.80, "L": 1.93}}],
            },
        }
        # 即使無周中疲勞，+52% EV 同英甲客勝都必須被攔截
        opt_absurd, _ = _evaluate_pick_options(m_l1, pred_absurd, split_ok, split_ok, None, None, h_rest_days=7, a_rest_days=7)
        self.assertIsNone(opt_absurd)

        # 合理 EV (+10%) 喺非周中可以過關，但遇上英甲 3 天快車必須被攔截！
        pred_sane = SimpleNamespace(
            prob_home_win=0.40,
            prob_away_win=0.30,
            expected_total_goals=2.15,
            ah_home_fair_table={},
            ou_fair_table={
                "2.5": {
                    "p_over": 0.40,
                    "p_half_over": 0.0,
                    "p_half_under": 0.0,
                    "p_under": 0.60,
                    "effective_over_prob": 0.40,
                    "effective_under_prob": 0.60,
                }
            },
        )
        opt_ok, _ = _evaluate_pick_options(m_l1, pred_sane, split_ok, split_ok, None, None, h_rest_days=7, a_rest_days=7)
        self.assertIsNotNone(opt_ok)
        opt_midweek, _ = _evaluate_pick_options(m_l1, pred_sane, split_ok, split_ok, None, None, h_rest_days=3, a_rest_days=3)
        self.assertIsNone(opt_midweek)

    def test_v30_dual_zone_radar_clv_and_smart_t45m_guard(self) -> None:
        from unittest.mock import patch
        import football_v2.autopilot as ap
        from football_v2.raw_packet import CORE_XG_LEAGUES
        from football_v2.results_chart import compute_stage_stats

        # 1) 主戰場必須嚴格鎖死 10 大高透明 HxG 聯賽（8 歐洲夜波＋2 亞太晏晝波：日職 J1／澳職）
        self.assertEqual(
            CORE_XG_LEAGUES,
            {
                "EPL", "LALIGA", "SERIEA", "BUNDESLIGA", "LIGUE1",
                "CHAMPIONSHIP", "EREDIVISIE", "LIGA_PORTUGAL",
                "JLEAGUE", "ALEAGUE",
            },
        )
        self.assertNotIn("LEAGUE1", CORE_XG_LEAGUES)
        self.assertNotIn("LEAGUE2", CORE_XG_LEAGUES)
        self.assertNotIn("SAUDI", CORE_XG_LEAGUES)

        # 2) CLV 計算與統計表加總
        self.assertEqual(ap.compute_clv_pct(1.71, 1.64), 4.27)
        self.assertEqual(ap.compute_clv_pct(1.77, 1.88), -5.85)
        self.assertIsNone(ap.compute_clv_pct(None, 1.80))
        st_clv = compute_stage_stats([
            {"stages": {"T6H": {"action": "BUY", "pnl_u": 0.71, "clv_pct": 4.27, "model_p": 0.66}}},
            {"stages": {"T6H": {"action": "BUY", "pnl_u": -1.0, "clv_pct": -5.85, "model_p": 0.62}}},
        ])
        self.assertEqual(st_clv["by_stage"]["T6H"]["clv_n"], 2)
        self.assertEqual(st_clv["by_stage"]["T6H"]["avg_clv_pct"], -0.79)

        # 3) 獨立副區：xG 背離錯價雷達（欠運反彈 2.10-3.20 + 靠運假熱門 <= 1.85）
        m_radar = {
            "fid": "FB9001",
            "kickOffTime": "2026-12-20T15:00:00Z",
            "league_zh": "英超",
            "home_ch": "布萊頓",
            "away_ch": "熱刺",
            "pools": {"HAD": [{"combs": {"H": 2.55, "D": 3.30, "A": 1.78}}]},
        }
        h_unlucky = {"l6_xg_n": 6, "l6_xgd": 3.2, "l6_gd": 0, "l6_luck_delta": -3.2}
        a_lucky = {"l6_xg_n": 6, "l6_xgd": 0.2, "l6_gd": 4, "l6_luck_delta": 3.8}
        alerts = ap.evaluate_xg_divergence_radar(m_radar, h_unlucky, a_lucky)
        kinds = {a["kind"] for a in alerts}
        self.assertEqual(kinds, {"REBOUND", "OVERPERFORM_FAV"})

        # 4) 智能 T-45m 陣容安檢：Under 容忍欠缺進攻手，但頭 2 名主力後衛齊缺必須 CANCEL；HAD 缺火力 >=30% 必須 CANCEL
        now = datetime(2026, 12, 20, 14, 20, tzinfo=timezone.utc)
        hkjc_map = {
            "FB9002": {
                "fid": "FB9002",
                "pools": {
                    "HIL": [{"cond": "2.5", "combs": {"H": 1.95, "L": 1.82}}],
                    "HAD": [{"combs": {"H": 1.85, "D": 3.40, "A": 4.00}}],
                },
            }
        }
        base_item_u = {
            "fid": "FB9002",
            "kickOffTime": "2026-12-20T15:00:00Z",
            "ko_hkt": "12-20 23:00",
            "league": "EPL",
            "league_zh": "英超",
            "espn_slug": "eng.1",
            "home_en": "Arsenal",
            "away_en": "Everton",
            "home_ch": "阿仙奴",
            "away_ch": "愛華頓",
            "initial_odds": 1.82,
            "odds_history": [],
            "pick": {"market": "HIL", "side": "Under", "cond": "2.5", "line": 2.5, "odds": 1.82, "eff_p": 0.62, "ev_pct": 12.8, "backed_side": "BOTH", "label": "入球細 2.5 球", "rationale": "測試理由"},
        }
        guard_fwd_missing = {
            "lineups_ready": True,
            "home": {"regular_gk_missing": False, "regular_gk": "Raya", "today_gk": "Raya", "missing_count": 3, "missing_regulars": ["FwdA", "FwdB", "MidC"], "missing_firepower_pct": 38.0, "missing_top3_attackers": ["FwdA(38%)"], "missing_top2_defenders": []},
            "away": {"regular_gk_missing": False, "regular_gk": "Pickford", "today_gk": "Pickford", "missing_count": 1, "missing_regulars": ["Bench1"], "missing_firepower_pct": 5.0, "missing_top3_attackers": [], "missing_top2_defenders": []},
        }
        guard_def_missing = {
            "lineups_ready": True,
            "home": {"regular_gk_missing": False, "regular_gk": "Raya", "today_gk": "Raya", "missing_count": 2, "missing_regulars": ["Gabriel", "Saliba"], "missing_firepower_pct": 4.0, "missing_top3_attackers": [], "missing_top2_defenders": ["Gabriel", "Saliba"]},
            "away": {"regular_gk_missing": False, "regular_gk": "Pickford", "today_gk": "Pickford", "missing_count": 0, "missing_regulars": [], "missing_firepower_pct": 0.0, "missing_top3_attackers": [], "missing_top2_defenders": []},
        }
        with patch.object(ap, "inspect_prematch_lineups", return_value=guard_fwd_missing):
            item_u_go = dict(base_item_u, odds_history=[])
            res_u_go = ap._run_t45m_guard_for_item(item_u_go, hkjc_map, 40.0, now, dry_run=True)
            self.assertEqual(res_u_go["verdict"], "GO")

            # v4.2 盤口確認：缺 38% 火力但盤口完全企穩（1.85→1.85）→ 降級 0.5u 黃旗輕注 GO；若逆向走水（1.85→1.89）則必須 CANCEL！
            item_had_yellow = dict(
                base_item_u,
                initial_odds=1.85,
                odds_history=[],
                pick={"market": "HAD", "side": "H", "cond": "0.0", "line": 0.0, "odds": 1.85, "eff_p": 0.61, "ev_pct": 12.8, "backed_side": "H", "label": "阿仙奴主勝", "rationale": "測試理由"},
            )
            res_had_y = ap._run_t45m_guard_for_item(item_had_yellow, hkjc_map, 40.0, now, dry_run=True)
            self.assertEqual(res_had_y["verdict"], "GO")
            self.assertEqual(item_had_yellow["stake_u"], 0.5)
            self.assertIn("C級輕注 0.5u", res_had_y["message"])

            hkjc_drift = {"FB9002": {"fid": "FB9002", "pools": {"HAD": [{"combs": {"H": 1.89, "D": 3.40, "A": 3.80}}]}}}
            item_had_cancel = dict(
                base_item_u,
                initial_odds=1.85,
                odds_history=[],
                pick={"market": "HAD", "side": "H", "cond": "0.0", "line": 0.0, "odds": 1.85, "eff_p": 0.61, "ev_pct": 12.8, "backed_side": "H", "label": "阿仙奴主勝", "rationale": "測試理由"},
            )
            res_had = ap._run_t45m_guard_for_item(item_had_cancel, hkjc_drift, 40.0, now, dry_run=True)
            self.assertEqual(res_had["verdict"], "CANCEL")
            self.assertIn("進攻火力", item_had_cancel["final_reason"])

        with patch.object(ap, "inspect_prematch_lineups", return_value=guard_def_missing):
            item_u_cancel = dict(base_item_u, odds_history=[])
            res_u_cancel = ap._run_t45m_guard_for_item(item_u_cancel, hkjc_map, 40.0, now, dry_run=True)
            self.assertEqual(res_u_cancel["verdict"], "CANCEL")
            self.assertIn("頭2名主力後衛齊缺", item_u_cancel["final_reason"])


if __name__ == "__main__":
    unittest.main()
