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
            MatchRecord("m1", "EPL", "2627", "2026-12-01", "hull", "brighton", 2, 0, home_red=0, away_red=0),
            MatchRecord("m2", "EPL", "2627", "2026-12-06", "tottenham", "arsenal", 1, 1, home_red=0, away_red=0),
        ]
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
            )
            txt = out_p.read_text(encoding="utf-8")
            self.assertEqual(info["supported_count"], 1)
            self.assertEqual(info["other_count"], 1)
            self.assertIn("侯城 (Hull City) v 熱刺 (Tottenham)", txt)
            self.assertIn("主3.75(開4.05)", txt)
            self.assertIn("巴拉福特", txt)
            # 確保正文中零模型結論劇透（真正盲測！）
            body = txt.split("## 一、", 1)[1]
            for forbidden in ("EV +", "模型勝率", "勿追", "GO 照買", "CANCEL", "xG"):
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
            live_info = generate_results_artifacts(ledger_path=LEDGER_PATH, svg_path=svg_p, md_path=md_p)
            self.assertGreaterEqual(live_info["total"], 22)
            a_st = live_info["all_stats"]
            self.assertEqual(a_st["wins"] + a_st["pushes"] + a_st["losses"], a_st["total"])

            # 2) 驗證 12/10–12/13 基準 22 場精確盈虧與勝率
            base_lines = [ln for ln in LEDGER_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()][:22]
            base_ledger = Path(td) / "base22.jsonl"
            base_ledger.write_text("\n".join(base_lines) + "\n", encoding="utf-8")
            info = generate_results_artifacts(ledger_path=base_ledger, svg_path=svg_p, md_path=md_p)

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
            cross_info = generate_results_artifacts(ledger_path=cross_ledger, svg_path=svg_p, md_path=md_p)
            self.assertEqual(cross_info["post12_stats"]["total"], 9)
            self.assertEqual(cross_info["post12_stats"]["net_u"], 4.90)


if __name__ == "__main__":
    unittest.main()
