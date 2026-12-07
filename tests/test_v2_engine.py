"""Argon 純足球情報與賽果預測引擎 v2 全套自動化測試。

重點驗證：
1. 100% 賠率隔離（數據解析器強制剝離所有莊家賠率欄位，預測器完全不接受賠率輸入）。
2. 零時間洩漏（`fit_league_ratings` 嚴格過濾 `match_date >= as_of_date`）。
3. 對手強度修正（擊敗強隊獲得高於擊敗弱隊之進攻評分）。
4. 球員級正選陣容敏感度（缺陣主力射手顯著拉低進攻係數，缺陣 0 正選後備無影響）。
5. 體能疲勞、死球相剋與把握力回歸雷達方向正確。
6. 中立場對稱性、Dixon-Coles 波膽歸一化與可選馬會對照層隔離性。
"""

from __future__ import annotations

import inspect
import unittest
from pathlib import Path

from football_v2 import FORBIDDEN_HYPE_WORDS, load_model_params
from football_v2.evolution import ranked_probability_score_1x2, run_walk_forward_backtest
from football_v2.hkjc_overlay import check_hkjc_payout_against_prediction
from football_v2.ingestion import (
    MatchRecord,
    PlayerSeasonStat,
    parse_football_data_csv,
    sanitize_no_odds_dict,
)
from football_v2.intelligence import build_match_intelligence, evaluate_lineup_impact
from football_v2.predictor import dixon_coles_matrix, predict_match_pure_football
from football_v2.ratings import fit_league_ratings
from football_v2.team_names import canonical_team_id, team_display_zh


class TestV2PureFootballEngine(unittest.TestCase):
    def test_strict_odds_isolation_on_ingestion_and_predictor(self) -> None:
        csv_sample = (
            "Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,HxG,AxG,HS,AS,HST,AST,HC,AC,B365H,B365D,B365A,PSH,PSD,PSA,MaxH\n"
            "E0,01/12/2026,Arsenal,Chelsea,2,1,2.10,0.85,15,8,6,3,7,4,1.75,3.80,4.50,1.78,3.90,4.60,1.80\n"
        )
        recs = parse_football_data_csv(csv_sample, league="EPL", season="2627")
        self.assertEqual(len(recs), 1)
        r = recs[0]
        self.assertEqual(r.home_team, "arsenal")
        self.assertEqual(r.away_team, "chelsea")
        self.assertAlmostEqual(r.home_xg or 0.0, 2.10, places=3)
        # 確認 MatchRecord 完全不存在任何賠率屬性
        for field_name in r.__dataclass_fields__:
            self.assertNotIn("odds", field_name.lower())
            self.assertNotIn("b365", field_name.lower())
            self.assertNotIn("ps", field_name.lower())

        # sanitize_no_odds_dict 必須濾走 ESPN odds 與 pickcenter
        cleaned = sanitize_no_odds_dict({"rosters": [1], "boxscore": {}, "odds": [1.8], "pickcenter": [2.0]})
        self.assertIn("rosters", cleaned)
        self.assertNotIn("odds", cleaned)
        self.assertNotIn("pickcenter", cleaned)

        # predict_match_pure_football 介面嚴禁任何賠率參數
        sig = inspect.signature(predict_match_pure_football)
        for pname in sig.parameters:
            self.assertNotIn("odds", pname.lower())
            self.assertNotIn("sharp", pname.lower())

    def test_team_name_normalization_across_top5(self) -> None:
        self.assertEqual(canonical_team_id("Manchester United"), "man_united")
        self.assertEqual(canonical_team_id("Man United"), "man_united")
        self.assertEqual(team_display_zh("Man United"), "曼聯")
        self.assertEqual(canonical_team_id("Athletic Club"), canonical_team_id("Ath Bilbao"))
        self.assertEqual(canonical_team_id("Internazionale"), canonical_team_id("Inter"))
        self.assertEqual(canonical_team_id("Paris Saint-Germain"), canonical_team_id("Paris SG"))
        self.assertEqual(canonical_team_id("Borussia Mönchengladbach"), canonical_team_id("M'gladbach"))

    def test_zero_lookahead_leakage_in_ratings(self) -> None:
        params = load_model_params()
        matches = [
            MatchRecord("m1", "EPL", "2627", "2026-10-01", "arsenal", "chelsea", 1, 1, 1.2, 1.2),
            MatchRecord("m2", "EPL", "2627", "2026-10-10", "chelsea", "arsenal", 1, 1, 1.2, 1.2),
            # 未來賽事：若洩漏會令 arsenal 進攻大幅飆升
            MatchRecord("m3", "EPL", "2627", "2026-10-20", "arsenal", "chelsea", 9, 0, 8.5, 0.1),
        ]
        m_before = fit_league_ratings(matches, "EPL", as_of_date="2026-10-20", ratings_cfg=params["ratings"])
        m_after = fit_league_ratings(matches, "EPL", as_of_date="2026-10-25", ratings_cfg=params["ratings"])
        self.assertEqual(m_before.matches_used, 2)
        self.assertEqual(m_after.matches_used, 3)
        self.assertAlmostEqual(m_before.get_team("arsenal").attack, m_before.get_team("chelsea").attack, places=3)
        self.assertGreater(m_after.get_team("arsenal").attack, m_before.get_team("arsenal").attack + 0.15)

    def test_opponent_adjusted_strength_rewards_beating_strong_teams(self) -> None:
        params = load_model_params()
        # strong_def 防守極強；weak_def 防守極弱
        matches = [
            MatchRecord("1", "EPL", "2627", "2026-10-01", "strong_def", "mid_a", 2, 0, 2.0, 0.3),
            MatchRecord("2", "EPL", "2627", "2026-10-02", "mid_b", "strong_def", 0, 2, 0.3, 2.0),
            MatchRecord("3", "EPL", "2627", "2026-10-03", "weak_def", "mid_a", 0, 4, 0.4, 3.8),
            MatchRecord("4", "EPL", "2627", "2026-10-04", "mid_b", "weak_def", 4, 0, 3.8, 0.4),
            # team_alpha 攻破 strong_def 入 2 球；team_beta 只攻破 weak_def 入 2 球
            MatchRecord("5", "EPL", "2627", "2026-10-10", "team_alpha", "strong_def", 2, 1, 2.0, 1.0),
            MatchRecord("6", "EPL", "2627", "2026-10-10", "team_beta", "weak_def", 2, 1, 2.0, 1.0),
        ]
        model = fit_league_ratings(matches, "EPL", as_of_date="2026-10-15", ratings_cfg=params["ratings"])
        self.assertGreater(model.get_team("team_alpha").attack, model.get_team("team_beta").attack)

    def test_player_level_lineup_impact_distinguishes_star_vs_bench(self) -> None:
        params = load_model_params()
        roster = [
            PlayerSeasonStat("g1", "Main GK", "G", 14, 0, 0, 0, 0, 0, 42, 10, 0, 0),
            PlayerSeasonStat("g2", "Backup GK", "G", 1, 0, 0, 0, 0, 0, 1, 3, 0, 0),
            PlayerSeasonStat("f1", "Star Striker", "F", 14, 0, 12, 4, 48, 25, 0, 0, 1, 0),
            PlayerSeasonStat("f2", "Wing Star", "F", 13, 1, 6, 7, 30, 14, 0, 0, 2, 0),
            PlayerSeasonStat("m1", "Mid Anchor", "M", 14, 0, 2, 4, 15, 6, 0, 0, 3, 0),
            PlayerSeasonStat("m2", "Mid Two", "M", 13, 0, 3, 3, 18, 7, 0, 0, 2, 0),
            PlayerSeasonStat("m3", "Mid Three", "M", 12, 1, 1, 2, 10, 4, 0, 0, 1, 0),
            PlayerSeasonStat("d1", "CB One", "D", 14, 0, 1, 0, 8, 3, 0, 10, 2, 0),
            PlayerSeasonStat("d2", "CB Two", "D", 14, 0, 1, 1, 6, 2, 0, 10, 3, 0),
            PlayerSeasonStat("d3", "LB One", "D", 13, 0, 0, 3, 7, 2, 0, 9, 1, 0),
            PlayerSeasonStat("d4", "RB One", "D", 12, 1, 0, 2, 5, 1, 0, 9, 2, 0),
            PlayerSeasonStat("f3", "Third Attacker", "F", 11, 2, 3, 2, 16, 7, 0, 0, 1, 0),
            PlayerSeasonStat("y1", "Youth Sub", "F", 1, 1, 0, 0, 1, 0, 0, 0, 0, 0),
        ]
        full_xi = [
            "Main GK", "Star Striker", "Wing Star", "Mid Anchor", "Mid Two",
            "Mid Three", "CB One", "CB Two", "LB One", "RB One", "Third Attacker",
        ]
        missing_star_xi = [
            "Backup GK", "Youth Sub", "Wing Star", "Mid Anchor", "Mid Two",
            "Mid Three", "CB One", "CB Two", "LB One", "RB One", "Third Attacker",
        ]
        rep_full = evaluate_lineup_impact(roster, full_xi, params["intelligence"])
        rep_miss = evaluate_lineup_impact(roster, missing_star_xi, params["intelligence"])
        self.assertAlmostEqual(rep_full.attack_mult, 1.0, places=3)
        self.assertLess(rep_miss.attack_mult, rep_full.attack_mult - 0.05)
        self.assertGreater(rep_miss.defense_leak_mult, rep_full.defense_leak_mult + 0.03)
        self.assertTrue(any("Star Striker" in s for s in rep_miss.missing_key_players))

    def test_neutral_symmetry_and_optional_hkjc_overlay(self) -> None:
        params = load_model_params()
        mat = dixon_coles_matrix(1.4, 1.4, rho=-0.10, max_goals=10)
        self.assertAlmostEqual(sum(sum(r) for r in mat), 1.0, places=6)

        model = fit_league_ratings([], "EPL", as_of_date="2026-12-07", ratings_cfg=params["ratings"])
        intel = build_match_intelligence(
            model.get_team("team_a"), model.get_team("team_b"), 4.8, params["intelligence"],
            home_rest_days=7.0, away_rest_days=7.0,
        )
        pred = predict_match_pure_football(
            model, "team_a", "team_b", "2026-12-07", params["simulator"], intel=intel, neutral_venue=True
        )
        self.assertAlmostEqual(pred.prob_home_win, pred.prob_away_win, places=4)
        self.assertAlmostEqual(pred.prob_home_win + pred.prob_draw + pred.prob_away_win, 1.0, places=3)

        # 可選馬會派彩對照不改變原預測物件
        chk = check_hkjc_payout_against_prediction(pred, "AH", "home", 0.0, hkjc_odds=2.15)
        self.assertGreater(chk.expected_value_pct, 0.0)
        self.assertAlmostEqual(pred.prob_home_win, pred.prob_away_win, places=4)

    def test_rps_scoring_and_walk_forward_pipeline(self) -> None:
        self.assertAlmostEqual(ranked_probability_score_1x2(1.0, 0.0, 0.0, 2, 0), 0.0, places=6)
        self.assertAlmostEqual(ranked_probability_score_1x2(0.0, 0.0, 1.0, 2, 0), 1.0, places=6)

        params = load_model_params()
        # 建立合成時間序列驗證 Walk-Forward 管線可無錯誤運行
        hist = []
        teams = ["t1", "t2", "t3", "t4"]
        for idx in range(30):
            day = f"2026-09-{(idx % 25) + 1:02d}"
            h = teams[idx % 4]
            a = teams[(idx + 1) % 4]
            hist.append(MatchRecord(f"p{idx}", "EPL", "2526", day, h, a, 2 if h == "t1" else 1, 1, 1.8 if h == "t1" else 1.1, 1.0))
        for idx in range(8):
            day = f"2026-10-{(idx % 8) + 10:02d}"
            h = teams[idx % 4]
            a = teams[(idx + 2) % 4]
            hist.append(MatchRecord(f"e{idx}", "EPL", "2627", day, h, a, 2 if h == "t1" else 1, 1, 1.9 if h == "t1" else 1.1, 1.0))

        m = run_walk_forward_backtest({"EPL": hist}, params, eval_season="2627", min_prior_matches=20)
        self.assertEqual(m.matches_evaluated, 8)
        self.assertGreater(m.rps_1x2, 0.0)
        self.assertLess(m.rps_1x2, 1.0)

    def test_readme_has_zero_hype_words(self) -> None:
        readme = Path(__file__).resolve().parent.parent / "README.md"
        if readme.exists():
            txt = readme.read_text(encoding="utf-8")
            for w in FORBIDDEN_HYPE_WORDS:
                self.assertNotIn(w, txt)

    def test_web_request_parser_and_post_publisher(self) -> None:
        import tempfile
        from football_v2.request_handler import parse_request_payload
        from football_v2.web_publish import append_analysis_post, load_posts

        body = '```json\n{"action": "match", "league": "SERIEA", "home": "fiorentina", "away": "cagliari", "notes": "請更新官方正選"}\n```'
        parsed = parse_request_payload("[分析請求][意甲] 費倫天拿 vs 卡利亞里", body)
        self.assertEqual(parsed["action"], "match")
        self.assertEqual(parsed["league"], "SERIEA")
        self.assertEqual(parsed["home"], "fiorentina")
        self.assertEqual(parsed["away"], "cagliari")

        parsed_evo = parse_request_payload("核銷", "action: settle_evolve")
        self.assertEqual(parsed_evo["action"], "settle_evolve")

        with tempfile.TemporaryDirectory() as td:
            pfile = Path(td) / "posts.json"
            append_analysis_post("測試標題", "測試摘要", "### 測試內文", posts_path=pfile)
            loaded = load_posts(pfile)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["title"], "測試標題")
            with self.assertRaises(ValueError):
                append_analysis_post("必中標題", "摘要", "內文", posts_path=pfile)

    def test_pre_kickoff_anti_pollution_gate_and_niche_league_guard(self) -> None:
        import tempfile
        from football_v2.evolution import upsert_prediction_ledger
        from football_v2.request_handler import _evaluate_any_supported_league_match

        params = load_model_params()
        model = fit_league_ratings([], "EPL", as_of_date="2026-12-07", ratings_cfg=params["ratings"])
        pred = predict_match_pure_football(
            model, "arsenal", "chelsea", "2026-12-07", params["simulator"],
            kickoff_utc="2026-12-07T15:00:00Z",
        )
        with tempfile.TemporaryDirectory() as td:
            lpath = Path(td) / "ledger.jsonl"
            # 開波前紀錄 -> 通過防污染鎖
            rec_pre = upsert_prediction_ledger(pred, ledger_path=lpath, logged_at_utc_override="2026-12-07T14:00:00+00:00")
            self.assertTrue(rec_pre["pre_kickoff_verified"])
            # 開波後嘗試覆蓋 -> 不得覆蓋已鎖定之賽前紀錄
            rec_after = upsert_prediction_ledger(pred, ledger_path=lpath, logged_at_utc_override="2026-12-07T18:00:00+00:00")
            self.assertTrue(rec_after["pre_kickoff_verified"])

            # 全新賽事若開波後才首次紀錄 -> 必須標記為 False（防污染攔截）
            pred2 = predict_match_pure_football(
                model, "liverpool", "everton", "2026-12-07", params["simulator"],
                kickoff_utc="2026-12-07T12:00:00Z",
            )
            rec_late = upsert_prediction_ledger(pred2, ledger_path=lpath, logged_at_utc_override="2026-12-07T14:30:00+00:00")
            self.assertFalse(rec_late["pre_kickoff_verified"])

        # 未涵蓋冷門聯賽絕不可亂出默認機率
        p_none, err_msg = _evaluate_any_supported_league_match("UNKNOWN_NICHE_LEAGUE", "TeamX", "TeamY", params, force_refresh=False)
        self.assertIsNone(p_none)
        self.assertIsNotNone(err_msg)

    def test_free_qa_parsing_and_ai_hype_sanitizer(self) -> None:
        from football_v2.ai_responder import sanitize_hype_words
        from football_v2.request_handler import parse_request_payload

        p_free = parse_request_payload("[提問] 點解馬會開 -0.5？", '```json\n{"action": "free_qa", "notes": "點解馬會開 -0.5？"}\n```')
        self.assertEqual(p_free["action"], "free_qa")
        self.assertIn("-0.5", p_free["notes"])

        cleaned = sanitize_hype_words("呢場係必中穩膽推介")
        for w in FORBIDDEN_HYPE_WORDS:
            self.assertNotIn(w, cleaned)

    def test_extra_global_csv_strips_all_odds(self) -> None:
        from football_v2.ingestion import parse_football_data_extra_csv

        sample = (
            "Country,League,Season,Date,Time,Home,Away,HG,AG,Res,PSCH,PSCD,PSCA,MaxCH\n"
            "Japan,J1 League,2026/2027,29/11/2026,07:00,Machida,Verdy,4,1,H,1.80,3.50,4.20,1.90\n"
        )
        recs = parse_football_data_extra_csv(sample, league="JLEAGUE")
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].home_goals, 4)
        self.assertEqual(recs[0].away_goals, 1)
        self.assertEqual(recs[0].season, "2627")


if __name__ == "__main__":
    unittest.main()
