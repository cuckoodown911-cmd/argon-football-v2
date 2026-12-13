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


if __name__ == "__main__":
    unittest.main()
