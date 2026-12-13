import unittest

from football_v2.autopilot import _settle_unit_pnl, _verify_process_honestly
from football_v2.hkjc_live import parse_hkjc_line


class TestAutopilotV27(unittest.TestCase):
    def test_parse_hkjc_line(self) -> None:
        self.assertEqual(parse_hkjc_line("2.5"), 2.5)
        self.assertEqual(parse_hkjc_line("2.5/3.0"), 2.75)
        self.assertEqual(parse_hkjc_line("0.0/-0.5"), -0.25)
        self.assertEqual(parse_hkjc_line("+0.5/+1.0"), 0.75)
        self.assertIsNone(parse_hkjc_line(""))

    def test_quarter_line_settlement_math(self) -> None:
        # Under 2.5/3.0 @ 1.89
        pk_u = {"market": "HIL", "side": "Under", "line": 2.75}
        self.assertEqual(_settle_unit_pnl(pk_u, 1.89, 1, 0), ("✅ 全贏", 0.89))
        self.assertEqual(_settle_unit_pnl(pk_u, 1.89, 2, 1), ("⚠️ 輸半", -0.5))
        self.assertEqual(_settle_unit_pnl(pk_u, 1.89, 2, 2), ("❌ 全輸", -1.0))

        # Under 3.0/3.5 @ 1.78
        pk_u325 = {"market": "HIL", "side": "Under", "line": 3.25}
        self.assertEqual(_settle_unit_pnl(pk_u325, 1.78, 2, 1), ("✅ 贏半", 0.39))

        # Home -0.25 @ 1.88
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
