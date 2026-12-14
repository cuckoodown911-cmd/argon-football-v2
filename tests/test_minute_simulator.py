import unittest

from football_v2.autopilot import _format_sim_line, _team_red_card_rate
from football_v2.ingestion import MatchRecord
from football_v2.minute_simulator import (
    blend_score_matrices,
    simulate_match_exact_markov,
    simulate_match_monte_carlo,
)
from football_v2.predictor import dixon_coles_matrix, predict_match_pure_football
from football_v2.ratings import LeagueRatingModel, TeamRatingProfile
from football_v2.team_names import canonical_team_id


class TestMinuteSimulatorV29(unittest.TestCase):
    def test_exact_markov_probability_conservation_and_phases(self) -> None:
        res = simulate_match_exact_markov(1.40, 1.10)
        self.assertAlmostEqual(res.prob_home_win + res.prob_draw + res.prob_away_win, 1.0, places=3)
        self.assertAlmostEqual(sum(res.ht_ft_probs.values()), 1.0, places=3)
        # 下半場預期入球應高於上半場（實證 56% vs 44%）
        xg_1h = res.phase_expected_goals["0-15'"] + res.phase_expected_goals["16-30'"] + res.phase_expected_goals["31-45'"]
        xg_2h = res.phase_expected_goals["46-60'"] + res.phase_expected_goals["61-75'"] + res.phase_expected_goals["76-90+'"]
        self.assertGreater(xg_2h, xg_1h)
        self.assertGreater(res.if_ht_0_0_ft["prob_under_25"], res.prob_under_25)

    def test_fatigue_and_backup_gk_directional_impact(self) -> None:
        base = simulate_match_exact_markov(1.30, 1.30, preserve_mean=False)
        fat_h = simulate_match_exact_markov(1.30, 1.30, home_fatigue=True, preserve_mean=False)
        gk_h = simulate_match_exact_markov(1.30, 1.30, home_backup_gk=True, preserve_mean=False)
        # 主隊疲勞 -> 主隊入球略跌、客隊入球上升、客勝升
        self.assertLess(fat_h.expected_home_goals, base.expected_home_goals)
        self.assertGreater(fat_h.expected_away_goals, base.expected_away_goals)
        self.assertGreater(fat_h.prob_away_win, base.prob_away_win)
        # 主隊換後備龍門 -> 客隊預期入球顯著上升
        self.assertGreater(gk_h.expected_away_goals, base.expected_away_goals + 0.15)

    def test_monte_carlo_consistency_with_exact(self) -> None:
        mc = simulate_match_monte_carlo(1.15, 1.10, n_sims=4000, seed=12345)
        ex = mc["exact"]
        self.assertAlmostEqual(mc["goal_band_probs"]["0_to_2_goals"], ex.prob_under_25, delta=0.025)
        self.assertGreater(mc["if_home_scores_first"]["h_win"], 0.60)
        self.assertGreater(mc["if_away_scores_first"]["a_win"], 0.60)

    def test_hybrid_blending_in_predictor(self) -> None:
        mat_dc = dixon_coles_matrix(1.2, 1.1, rho=-0.10, max_goals=8)
        ms = simulate_match_exact_markov(1.2, 1.1)
        blended = blend_score_matrices(mat_dc, ms.score_matrix, minute_weight=0.50)
        self.assertAlmostEqual(sum(sum(r) for r in blended), 1.0, places=6)

        tp = TeamRatingProfile(
            team_id="hull",
            attack=1.0,
            defense=0.95,
            home_attack=1.05,
            away_attack=0.95,
            home_defense=0.92,
            away_defense=0.98,
            power_index=55.0,
            effective_matches=14.0,
            recent_xg_for=1.2,
            recent_xg_against=1.0,
            recent_goals_for=1.3,
            recent_goals_against=0.9,
            finishing_luck_delta=0.05,
            corners_for_avg=5.0,
            corners_against_avg=4.5,
            sot_ratio=0.35,
        )
        tp2 = TeamRatingProfile(
            team_id="tottenham",
            attack=1.02,
            defense=0.94,
            home_attack=1.05,
            away_attack=0.98,
            home_defense=0.92,
            away_defense=0.96,
            power_index=56.0,
            effective_matches=14.0,
            recent_xg_for=1.2,
            recent_xg_against=0.9,
            recent_goals_for=1.1,
            recent_goals_against=0.9,
            finishing_luck_delta=-0.05,
            corners_for_avg=5.5,
            corners_against_avg=4.2,
            sot_ratio=0.36,
        )
        rm = LeagueRatingModel(
            league="EPL",
            as_of_date="2026-12-14",
            base_away_rate=1.20,
            home_advantage=1.12,
            league_avg_corners=10.2,
            teams={"hull": tp, "tottenham": tp2},
            matches_used=300,
        )
        pred = predict_match_pure_football(
            rating_model=rm,
            home_team="hull",
            away_team="tottenham",
            match_date="2026-12-14",
            sim_cfg={"rho": -0.10, "max_goals": 8, "temperature_1x2": 1.0},
            minute_sim_weight=0.50,
            home_red_rate=0.055,
            away_red_rate=0.055,
        )
        self.assertIn("top3_scores", pred.minute_sim_summary)
        self.assertIn("ht_draw_pct", pred.minute_sim_summary)
        self.assertIn("分鐘模擬(v2.9)", _format_sim_line(pred.minute_sim_summary))

    def test_red_card_bayesian_shrinkage_and_andorra_alias(self) -> None:
        self.assertEqual(canonical_team_id("FC Andorra"), "andorra")
        self.assertEqual(canonical_team_id("Andorra"), "andorra")
        recs = [
            MatchRecord(
                match_id=f"m{i}",
                league="EPL",
                season="2627",
                match_date="2026-11-01",
                home_team="hull",
                away_team="arsenal",
                home_goals=1,
                away_goals=1,
                home_red=0,
                away_red=1,
            )
            for i in range(15)
        ]
        # 15 場 0 紅牌應明顯低於基準 8.38%，而 15 場次次食紅應高於基準
        self.assertLess(_team_red_card_rate(recs, "hull", is_home=True), 0.06)
        self.assertGreater(_team_red_card_rate(recs, "arsenal", is_home=False), 0.30)


if __name__ == "__main__":
    unittest.main()
