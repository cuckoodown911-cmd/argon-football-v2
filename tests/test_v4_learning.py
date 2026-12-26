import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import football_v2.autopilot as ap
from football_v2.learning_chart import generate_learning_artifacts
from football_v2.learning_engine import (
    TEMPERATURE_HARD_FLOOR,
    get_effective_league_params,
    save_all_league_params,
)
from football_v2.learning_ledger import (
    ALL_GATE_CODES,
    append_runtime_gate_block,
    compute_learning_diagnostics,
    load_learning_ledger,
    power_devig_1x2,
    record_learning_snapshot,
    save_learning_ledger,
    settle_learning_ledger,
)
from football_v2.lineup_guard import EXPLICIT_ESPN_TEAM_IDS, _teams_match, resolve_espn_team_id
from football_v2.team_names import canonical_team_id


class TestArgonV4Learning(unittest.TestCase):
    def test_p0_no_fuzzy_team_name_collision(self) -> None:
        # 杜絕 West Ham 誤配 West Bromwich Albion、Man City 誤配 Man Utd、Sheffield Utd 誤配 Sheffield Wed
        self.assertFalse(_teams_match("West Ham", "West Bromwich Albion"))
        self.assertFalse(_teams_match("West Ham United", "West Bromwich"))
        self.assertFalse(_teams_match("Man City", "Manchester United"))
        self.assertFalse(_teams_match("Sheffield United", "Sheffield Wednesday"))
        self.assertFalse(_teams_match("AC Milan", "Inter Milan"))
        self.assertFalse(_teams_match("Real Madrid", "Atletico Madrid"))
        self.assertFalse(_teams_match("Real Madrid", "Real Sociedad"))
        self.assertTrue(_teams_match("West Ham", "West Ham United"))
        self.assertTrue(_teams_match("West Bromwich", "West Bromwich Albion"))
        self.assertEqual(canonical_team_id("Monchengladbach"), "mgladbach")
        self.assertEqual(canonical_team_id("West Bromwich"), "west_brom")
        self.assertEqual(resolve_espn_team_id("eng.2", "West Ham"), EXPLICIT_ESPN_TEAM_IDS[("eng.2", "west_ham")])
        self.assertEqual(resolve_espn_team_id("eng.2", "West Bromwich"), EXPLICIT_ESPN_TEAM_IDS[("eng.2", "west_brom")])

    def test_p1_power_devig_and_temperature_floor(self) -> None:
        probs = power_devig_1x2(1.80, 3.60, 4.20)
        self.assertIsNotNone(probs)
        self.assertAlmostEqual(sum(probs), 1.0, places=3)
        # Power devig 應比簡單比例去水更偏向熱門（壓縮冷門抽水）
        raw_inv = [1 / 1.80, 1 / 3.60, 1 / 4.20]
        prop_h = raw_inv[0] / sum(raw_inv)
        self.assertGreater(probs[0], prop_h)

        # Temperature 硬底線 >= 0.80 必須嚴格生效
        with tempfile.TemporaryDirectory() as td:
            p_path = Path(td) / "league_params.json"
            save_all_league_params(
                {
                    "schema_version": "4.0.0",
                    "leagues": {
                        "EPL": {
                            "generation": 2,
                            "params": {
                                "half_life_days": 110.0,
                                "xg_weight": 0.75,
                                "home_adv_scale": 1.00,
                                "rho": -0.08,
                                "temperature": 0.60,  # 故意設低過 0.80
                                "goal_bias_scale": 0.96,
                            },
                        }
                    },
                },
                p_path,
            )
            eff = get_effective_league_params("EPL", {"ratings": {}, "simulator": {}}, p_path)
            self.assertEqual(eff["simulator"]["temperature_1x2"], TEMPERATURE_HARD_FLOOR)
            self.assertEqual(eff["ratings"]["xg_weight"], 0.75)
            self.assertEqual(eff["simulator"]["goal_bias_scale"], 0.96)

    def test_p2_all_12_gate_codes_sole_vs_co_blocker_and_hard_precedence(self) -> None:
        self.assertEqual(len(ALL_GATE_CODES), 12)
        for code in ("BAN_UNDERDOG_HDC", "BAN_AWAY_DEEP_HDC", "LINE_DRIFT_AGAINST", "UNDER_LINE_FLOOR", "T45M_LINEUP_CANCEL"):
            self.assertIn(code, ALL_GATE_CODES)

        # 測試 sole_blocker vs co_blocker 精確拆帳 + UNDER_LINE_FLOOR
        split_clean = {
            "all": {"gp": 15, "ga_avg": 1.0},
            "home": {"gp": 8, "ga_avg": 1.0, "blowout_gf3": 0},
            "away": {"gp": 7, "ga_avg": 1.1, "blowout_gf3": 0},
            "l5_gp": 5, "l4_wins": 2, "l5_tot_avg": 2.4, "l5_u25_cnt": 3, "l5_ga_avg": 1.0,
        }
        split_leaky = {
            "all": {"gp": 15, "ga_avg": 2.0},
            "home": {"gp": 8, "ga_avg": 2.0, "blowout_gf3": 0},
            "away": {"gp": 7, "ga_avg": 2.1, "blowout_gf3": 0},
            "l5_gp": 5, "l4_wins": 1, "l5_tot_avg": 3.0, "l5_u25_cnt": 1, "l5_ga_avg": 2.2,
        }
        pred = SimpleNamespace(
            prob_home_win=0.45,
            prob_draw=0.27,
            prob_away_win=0.28,
            expected_total_goals=2.55,
            lambda_home=1.35,
            lambda_away=1.20,
            ah_home_fair_table={
                "-0.75": {"p_win": 0.30, "p_half_win": 0.10, "p_half_loss": 0.10, "p_loss": 0.50, "effective_home_prob": 0.38, "effective_away_prob": 0.62},
            },
            ou_fair_table={
                "2.5": {"p_over": 0.38, "p_half_over": 0.0, "p_half_under": 0.0, "p_under": 0.62, "effective_over_prob": 0.38, "effective_under_prob": 0.62},
            },
        )
        m = {
            "fid": "FB9100",
            "kickOffTime": "2026-12-20T15:00:00Z",
            "league": "EPL",
            "league_zh": "英超",
            "home_ch": "賓福特",
            "away_ch": "紐卡素",
            "pools": {
                "HAD": [{"combs": {"H": 1.76, "D": 3.60, "A": 3.90}}],
                "HDC": [{"cond": "-0.5/-1.0", "combs": {"H": 2.00, "A": 1.85}}],
                "HIL": [{"cond": "2.5", "combs": {"H": 1.95, "L": 1.80}}],
            },
        }
        # 客隊乾淨防線受讓 +0.75 -> 應為 BAN_UNDERDOG_HDC sole_blocker；Under 2.5 (λ=2.55 > 2.40) -> UNDER_LINE_FLOOR sole_blocker
        opt1, _, blocked1 = ap.evaluate_candidates_with_gate_audit(m, pred, split_clean, split_clean, None, None, 7, 7)
        self.assertIsNone(opt1)
        by_key1 = {f"{b['market']}:{b['side']}": b for b in blocked1}
        self.assertEqual(by_key1["HDC:A"]["gate_codes"], ["BAN_UNDERDOG_HDC"])
        self.assertEqual(by_key1["HDC:A"]["blocker_type"], "sole_blocker")
        self.assertEqual(by_key1["HIL:Under"]["gate_codes"], ["UNDER_LINE_FLOOR"])
        self.assertEqual(by_key1["HIL:Under"]["blocker_type"], "sole_blocker")

        # 客隊漏水防線受讓 +0.75 -> 必須變為 co_blocker（BAN_UNDERDOG_HDC + LEAKY_DEFENSE_GA）
        _, _, blocked2 = ap.evaluate_candidates_with_gate_audit(m, pred, split_clean, split_leaky, None, None, 7, 7)
        by_key2 = {f"{b['market']}:{b['side']}": b for b in blocked2}
        self.assertEqual(by_key2["HDC:A"]["blocker_type"], "co_blocker")
        self.assertIn("BAN_UNDERDOG_HDC", by_key2["HDC:A"]["gate_codes"])
        self.assertIn("LEAKY_DEFENSE_GA", by_key2["HDC:A"]["gate_codes"])

        # Hard Precedence：漏水防線隊就算 xG 運氣背離 -4.62，絕不可出 REBOUND 觀察！
        m_rad = {
            "fid": "FB9101",
            "kickOffTime": "2026-12-20T15:00:00Z",
            "league_zh": "英冠",
            "home_ch": "西布朗",
            "away_ch": "拉素",
            "pools": {"HAD": [{"combs": {"H": 1.92, "D": 3.20, "A": 1.91}}]},
        }
        wp_h = {"l6_xg_n": 6, "l6_xgd": 8.62, "l6_gd": 4, "l6_luck_delta": -4.62}
        wp_a = {"l6_xg_n": 6, "l6_xgd": -0.23, "l6_gd": 6, "l6_luck_delta": 6.23}
        # 乾淨防線西布朗 @1.92 應觸發 REBOUND；拉素 @1.91 應觸發 OVERPERFORM_FAV
        r_clean = ap.evaluate_xg_divergence_radar(m_rad, wp_h, wp_a, h_split=split_clean, a_split=split_clean)
        self.assertEqual({x["kind"] for x in r_clean}, {"REBOUND", "OVERPERFORM_FAV"})
        # 若西布朗防線漏水，REBOUND 必須被 Hard Precedence 屏蔽
        r_leaky = ap.evaluate_xg_divergence_radar(m_rad, wp_h, wp_a, h_split=split_leaky, a_split=split_clean)
        self.assertEqual([x["kind"] for x in r_leaky], ["OVERPERFORM_FAV"])

    def test_p3_cancel_no_flip_and_full_learning_loop(self) -> None:
        now_pre = datetime(2026, 12, 20, 14, 20, tzinfo=timezone.utc)
        now_ft = datetime(2026, 12, 20, 17, 30, tzinfo=timezone.utc)
        m = {
            "fid": "FB9200",
            "kickOffTime": "2026-12-20T15:00:00Z",
            "league": "EPL",
            "league_zh": "英超",
            "espn_slug": "eng.1",
            "home_en": "Liverpool",
            "away_en": "Tottenham",
            "home_ch": "利物浦",
            "away_ch": "熱刺",
            "pools": {
                "HAD": [{"combs": {"H": 1.75, "D": 3.70, "A": 3.90}}],
                "HIL": [{"cond": "3.0/3.5", "combs": {"H": 1.80, "L": 1.97}}],
            },
        }
        pred = SimpleNamespace(
            prob_home_win=0.58,
            prob_draw=0.22,
            prob_away_win=0.20,
            lambda_home=1.80,
            lambda_away=1.10,
            expected_total_goals=2.90,
            ou_fair_table={"2.5": {"effective_over_prob": 0.56}},
        )
        rows_by_fid: dict = {}
        record_learning_snapshot(
            rows_by_fid,
            m,
            pred,
            passed_pick=None,
            blocked_candidates=[
                {
                    "market": "HDC", "side": "A", "cond": "-0.5/-1.0", "line": -0.75,
                    "label": "熱刺 讓球 (+0.75)", "odds": 1.85, "eff_p": 0.60, "ev_pct": 11.0,
                    "gate_codes": ["BAN_UNDERDOG_HDC"], "blocker_type": "sole_blocker",
                }
            ],
            now_utc=now_pre,
            league_params_tag="EPL:Gen1",
        )
        # 驗證 P3：T-45m 走水取消必須明示「0 注空倉觀望，嚴禁反手買對家」並寫入 LINE_DRIFT_AGAINST
        item = {
            "fid": "FB9200", "kickOffTime": "2026-12-20T15:00:00Z", "ko_hkt": "12-20 23:00",
            "league": "EPL", "league_zh": "英超", "espn_slug": "eng.1",
            "home_en": "Liverpool", "away_en": "Tottenham", "home_ch": "利物浦", "away_ch": "熱刺",
            "initial_odds": 1.74, "odds_history": [],
            "pick": {"market": "HIL", "side": "Under", "cond": "3.0/3.5", "line": 3.25, "odds": 1.74, "eff_p": 0.65, "ev_pct": 14.0, "backed_side": "BOTH", "label": "入球細 3.0/3.5 球", "rationale": "測試"},
        }
        guard_ok = {
            "lineups_ready": True,
            "home": {"regular_gk_missing": False, "regular_gk": "Alisson", "today_gk": "Alisson", "missing_count": 0, "missing_regulars": [], "missing_firepower_pct": 0.0, "missing_top3_attackers": [], "missing_top2_defenders": []},
            "away": {"regular_gk_missing": False, "regular_gk": "Vicario", "today_gk": "Vicario", "missing_count": 0, "missing_regulars": [], "missing_firepower_pct": 0.0, "missing_top3_attackers": [], "missing_top2_defenders": []},
        }
        with patch.object(ap, "inspect_prematch_lineups", return_value=guard_ok):
            dec = ap._run_t45m_guard_for_item(item, {"FB9200": m}, 40.0, now_pre, dry_run=True, learning_by_fid=rows_by_fid)
            self.assertEqual(dec["verdict"], "CANCEL")
            self.assertIn("嚴禁反手買對家", dec["message"])

        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "learning_ledger.jsonl"
            svg_p = Path(td) / "learning_chart.svg"
            md_p = Path(td) / "learning_report.md"
            save_learning_ledger(list(rows_by_fid.values()), lp)
            settled = settle_learning_ledger(
                now_utc=now_ft,
                ledger_path=lp,
                fetch_box_fn=lambda *_a: {"home_goals": 2, "away_goals": 1},
            )
            self.assertEqual(len(settled), 1)
            diag = compute_learning_diagnostics(load_learning_ledger(lp))
            self.assertEqual(diag["settled_n"], 1)
            self.assertIsNotNone(diag["avg_model_rps"])
            self.assertIsNotNone(diag["avg_market_rps"])
            self.assertEqual(diag["gate_scorecard"]["LINE_DRIFT_AGAINST"]["sole"]["n"], 1)
            self.assertEqual(diag["gate_scorecard"]["BAN_UNDERDOG_HDC"]["sole"]["n"], 1)

            art = generate_learning_artifacts(ledger_path=lp, svg_path=svg_p, md_path=md_p)
            self.assertTrue(svg_p.read_text(encoding="utf-8").startswith("<svg "))
            md_txt = md_p.read_text(encoding="utf-8")
            self.assertIn("給 Gemini 嘅《本週雙向錯題本與走寶清單》", md_txt)
            self.assertIn("BAN_UNDERDOG_HDC", md_txt)
            self.assertIn("嚴禁反手買對家", md_txt)

    def test_apac_afternoon_leagues_and_bilbao_t45m_fix(self) -> None:
        from football_v2.ingestion import _shot_based_xg
        from football_v2.lineup_guard import _teams_match
        from football_v2.raw_packet import APAC_AFTERNOON_LEAGUES, CORE_XG_LEAGUES
        from football_v2.team_names import canonical_team_id

        # 1. 日職 J1 & 澳職正式列入 10 大主戰場且隊名跨源零碰撞
        self.assertTrue({"JLEAGUE", "ALEAGUE"}.issubset(CORE_XG_LEAGUES))
        self.assertEqual(APAC_AFTERNOON_LEAGUES, frozenset({"JLEAGUE", "ALEAGUE"}))
        self.assertEqual(canonical_team_id("Tokyo Verdy 1969"), canonical_team_id("Tokyo Verdy"))
        self.assertEqual(canonical_team_id("Mito Hollyhock"), canonical_team_id("Mito"))
        self.assertEqual(canonical_team_id("Adelaide United FC"), canonical_team_id("Adelaide United"))
        self.assertFalse(_teams_match("Melbourne City FC", "Melbourne Victory"))
        self.assertFalse(_teams_match("FC Tokyo", "Tokyo Verdy 1969"))
        self.assertAlmostEqual(_shot_based_xg(14, 6, 5), 1.926, places=3)

        # 2. 畢爾包 T-45m 修復：33% 單核輪休（龍門/後衛齊整＋盤口順勢跌水 1.86→1.83）不應誤斬；
        #    但若同時逆向走水 (+0.05) 或火力缺 >= 40% 仍嚴格取消！
        now_pre = datetime(2026, 12, 21, 19, 15, tzinfo=timezone.utc)
        m_ok = {
            "fid": "FB0806",
            "kickOffTime": "2026-12-21T20:00:00Z",
            "league": "LALIGA",
            "league_zh": "西甲",
            "espn_slug": "esp.1",
            "home_en": "Athletic Club",
            "away_en": "Real Betis",
            "home_ch": "畢爾包",
            "away_ch": "貝迪斯",
            "pools": {"HAD": [{"combs": {"H": 1.83, "D": 3.40, "A": 3.30}}]},
        }
        item = {
            "fid": "FB0806", "kickOffTime": "2026-12-21T20:00:00Z", "ko_hkt": "12-22 04:00",
            "league": "LALIGA", "league_zh": "西甲", "espn_slug": "esp.1",
            "home_en": "Athletic Club", "away_en": "Real Betis", "home_ch": "畢爾包", "away_ch": "貝迪斯",
            "initial_odds": 1.86, "odds_history": [],
            "pick": {"market": "HAD", "side": "H", "cond": "0.0", "line": 0.0, "odds": 1.86, "eff_p": 0.58, "ev_pct": 7.3, "backed_side": "H", "label": "畢爾包主勝", "rationale": "測試"},
        }
        guard_33 = {
            "lineups_ready": True,
            "home": {"regular_gk_missing": False, "regular_gk": "Unai Simón", "today_gk": "Unai Simón", "missing_count": 2, "missing_regulars": ["Álex Berenguer", "X"], "missing_firepower_pct": 33.0, "missing_top3_attackers": ["Álex Berenguer(29%)"], "missing_top2_defenders": []},
            "away": {"regular_gk_missing": False, "regular_gk": "Álvaro Vallés", "today_gk": "Álvaro Vallés", "missing_count": 3, "missing_regulars": ["A", "B", "C"], "missing_firepower_pct": 20.0, "missing_top3_attackers": [], "missing_top2_defenders": []},
        }
        with patch.object(ap, "inspect_prematch_lineups", return_value=guard_33):
            dec_go = ap._run_t45m_guard_for_item(dict(item), {"FB0806": m_ok}, 45.0, now_pre, dry_run=True)
            self.assertEqual(dec_go["verdict"], "GO")
            self.assertIn("留意缺火力 33%", dec_go["message"])

            # 若逆向走水 +0.05（1.86 → 1.91）配合 33% 缺火力 -> 必須 CANCEL
            m_drift = dict(m_ok, pools={"HAD": [{"combs": {"H": 1.91, "D": 3.40, "A": 3.10}}]})
            dec_cancel_drift = ap._run_t45m_guard_for_item(dict(item), {"FB0806": m_drift}, 45.0, now_pre, dry_run=True)
            self.assertEqual(dec_cancel_drift["verdict"], "CANCEL")

        guard_42 = {
            "lineups_ready": True,
            "home": dict(guard_33["home"], missing_firepower_pct=42.0),
            "away": guard_33["away"],
        }
        with patch.object(ap, "inspect_prematch_lineups", return_value=guard_42):
            item_42 = dict(item)
            dec_42 = ap._run_t45m_guard_for_item(item_42, {"FB0806": m_ok}, 45.0, now_pre, dry_run=True)
            self.assertEqual(dec_42["verdict"], "GO")
            self.assertEqual(item_42["stake_u"], 0.5)

        guard_52 = {
            "lineups_ready": True,
            "home": dict(guard_33["home"], missing_firepower_pct=52.0),
            "away": guard_33["away"],
        }
        with patch.object(ap, "inspect_prematch_lineups", return_value=guard_52):
            dec_cancel_52 = ap._run_t45m_guard_for_item(dict(item), {"FB0806": m_ok}, 45.0, now_pre, dry_run=True)
            self.assertEqual(dec_cancel_52["verdict"], "CANCEL")

    def test_hkjc_transient_403_retry_and_soft_skip_guard(self) -> None:
        import io
        import json
        import urllib.error
        from football_v2 import hkjc_live

        # 1. HKJC 403 短暫拒絕應自動重試並在第二次成功
        ok_body = json.dumps({"data": {"matches": []}}).encode("utf-8")

        class _FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return ok_body

        calls = {"n": 0}

        def _flaky_urlopen(req, timeout=20):
            calls["n"] += 1
            if calls["n"] == 1:
                raise urllib.error.HTTPError(req.full_url, 403, "Forbidden", {}, io.BytesIO(b""))
            return _FakeResp()

        with patch.object(hkjc_live.urllib.request, "urlopen", side_effect=_flaky_urlopen):
            res = hkjc_live.fetch_hkjc_live_matches(max_retries=3, retry_delays=(0.0, 0.0))
            self.assertEqual(res, [])
            self.assertEqual(calls["n"], 2)

        # 2. Autopilot 連續 1–2 次 HKJC 失聯應軟降級返回（exit 0、保留舊狀態）；第 3 次起拋錯報警
        st: dict = {"active_picks": {"FB1": {"status": "PENDING"}}}
        err_403 = urllib.error.HTTPError("https://info.cld.hkjc.com/graphql/base/", 403, "Forbidden", {}, io.BytesIO(b""))
        with patch.object(ap, "fetch_hkjc_live_matches", side_effect=err_403), patch.object(ap, "_save_state"):
            r1 = ap.run_multistage_pipeline(st, dry_run=True)
            self.assertTrue(r1["skipped_transient"])
            self.assertEqual(st["hkjc_consecutive_failures"], 1)
            self.assertIn("FB1", st["active_picks"])

            r2 = ap.run_multistage_pipeline(st, dry_run=True)
            self.assertTrue(r2["skipped_transient"])
            self.assertEqual(st["hkjc_consecutive_failures"], 2)

            with self.assertRaises(urllib.error.HTTPError):
                ap.run_multistage_pipeline(st, dry_run=True)
            self.assertEqual(st["hkjc_consecutive_failures"], 3)

    def test_v42_stake_tiers_t2h_falling_knife_over_gate_and_staging_isolation(self) -> None:
        from football_v2.learning_chart import generate_learning_artifacts
        from football_v2.raw_packet import CORE_XG_LEAGUES, STAGING_TEST_LEAGUES

        # 1. 分級注碼：A 級共振 1.5u / B 級標準 1.0u / C 級輕注 0.5u（黃旗或澳職）
        t_a = ap.compute_stake_tier({"ev_pct": 13.0, "eff_p": 0.64}, "EPL", drift=-0.02)
        self.assertEqual((t_a["tier"], t_a["stake_u"]), ("A", 1.5))
        t_b = ap.compute_stake_tier({"ev_pct": 7.5, "eff_p": 0.58}, "EPL", drift=0.0)
        self.assertEqual((t_b["tier"], t_b["stake_u"]), ("B", 1.0))
        t_c_au = ap.compute_stake_tier({"ev_pct": 14.0, "eff_p": 0.65}, "ALEAGUE", drift=-0.02)
        self.assertEqual((t_c_au["tier"], t_c_au["stake_u"]), ("C", 0.5))
        t_c_yf = ap.compute_stake_tier({"ev_pct": 14.0, "eff_p": 0.65}, "EPL", drift=0.0, t45_yellow_flag=True)
        self.assertEqual((t_c_yf["tier"], t_c_yf["stake_u"]), ("C", 0.5))

        # 2. T-2h 接飛刀攔截：初盤逆向走水 >= +0.03 或遲到 EV < 9% 必須攔截；高 EV + 企穩/順勢放行
        st_fk = {
            "raw_odds_open": {
                "FB701": {"had": {"H": 1.80}, "hil_u": {"3.5": 1.68}, "hil_o": {"2.5": 1.90}, "hdc": {"-0.5:H": 1.85}}
            }
        }
        blk1, rsn1, d1 = ap.evaluate_t2h_late_discovery_guard(
            st_fk, "FB701", {"market": "HIL", "side": "Under", "cond": "3.5", "odds": 1.73, "ev_pct": 10.5}
        )
        self.assertTrue(blk1)
        self.assertAlmostEqual(d1, 0.05, places=2)
        self.assertIn("逆向走水", rsn1)

        blk2, rsn2, _ = ap.evaluate_t2h_late_discovery_guard(
            st_fk, "FB701", {"market": "HAD", "side": "H", "cond": "0.0", "odds": 1.80, "ev_pct": 6.5}
        )
        self.assertTrue(blk2)
        self.assertIn("安全邊際", rsn2)

        blk3, _, d3 = ap.evaluate_t2h_late_discovery_guard(
            st_fk, "FB701", {"market": "HAD", "side": "H", "cond": "0.0", "odds": 1.78, "ev_pct": 10.2}
        )
        self.assertFalse(blk3)
        self.assertAlmostEqual(d3, -0.02, places=2)

        # 3. 方向 B：HIL 大球 L5 放寬（主客場均 2.6 球允許過閘）＋ 客勝 HAD 收緊至 53%
        pred_b = SimpleNamespace(
            prob_home_win=0.26, prob_draw=0.22, prob_away_win=0.52,
            lambda_home=1.45, lambda_away=1.65, expected_total_goals=3.10,
            prob_over_25=0.61,
            ou_fair_table={
                "2.5": {"p_over": 0.61, "p_half_over": 0.0, "p_half_under": 0.0, "p_under": 0.39, "effective_over_prob": 0.61, "effective_under_prob": 0.39},
            },
            ah_home_fair_table={},
        )
        m_b = {
            "fid": "FB_DIRB", "kickOffTime": "2026-12-26T15:00:00Z", "league": "EPL", "league_zh": "英超",
            "espn_slug": "eng.1", "home_en": "Team A", "away_en": "Team B", "home_ch": "主隊", "away_ch": "客隊",
            "pools": {
                "HAD": [{"combs": {"H": 3.40, "D": 3.50, "A": 2.08}}],  # Away p=0.52 < 0.53 -> blocked!
                "HIL": [{"cond": "2.5", "combs": {"H": 1.82, "L": 1.95}}],  # Over 2.5 p=0.61, EV=+11% -> allowed!
            },
        }
        sp_ok = {
            "all": {"gp": 10, "ga_avg": 1.3},
            "home": {"gp": 5, "ga_avg": 1.2, "blowout_gf3": 0},
            "away": {"gp": 5, "ga_avg": 1.2, "blowout_gf3": 0},
            "l5_gp": 5, "l4_wins": 2, "l5_tot_avg": 2.6, "l5_u25_cnt": 2, "l5_ga_avg": 1.2,
        }
        best_b, _, blocked_b = ap.evaluate_candidates_with_gate_audit(m_b, pred_b, sp_ok, sp_ok, None, None)
        self.assertIsNotNone(best_b)
        self.assertEqual((best_b["market"], best_b["side"]), ("HIL", "Over"))
        # Away HAD 52% 應被 53% 門檻攔截
        self.assertTrue(any(bc["market"] == "HAD" and bc["side"] == "A" for bc in blocked_b))

        # 4. 擴容測試區聯賽與 10 大主戰場零重疊，且學習帳本統計完全隔離不污染主區！
        self.assertEqual(STAGING_TEST_LEAGUES, frozenset({"BELGIUM", "BUNDESLIGA2", "SCOTLAND", "TURKEY"}))
        self.assertTrue(STAGING_TEST_LEAGUES.isdisjoint(CORE_XG_LEAGUES))

        pred_s = SimpleNamespace(
            prob_home_win=0.60, prob_draw=0.22, prob_away_win=0.18,
            lambda_home=1.9, lambda_away=0.9, expected_total_goals=2.8, prob_over_25=0.55,
        )
        now_t = datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc)
        rows_map: dict = {}
        m_core = {
            "fid": "FB_CORE_1", "kickOffTime": "2026-12-26T15:00:00Z", "league": "EPL", "league_zh": "英超",
            "espn_slug": "eng.1", "home_en": "Arsenal", "away_en": "Everton", "home_ch": "阿仙奴", "away_ch": "愛華頓",
            "pools": {"HAD": [{"combs": {"H": 1.75, "D": 3.50, "A": 4.20}}]},
        }
        m_stage = {
            "fid": "FB_STG_1", "kickOffTime": "2026-12-26T15:00:00Z", "league": "BELGIUM", "league_zh": "比甲",
            "espn_slug": "bel.1", "home_en": "Club Brugge", "away_en": "Genk", "home_ch": "布魯日", "away_ch": "亨克",
            "pools": {"HAD": [{"combs": {"H": 1.80, "D": 3.50, "A": 3.90}}]},
        }
        pick_pass = {"market": "HAD", "side": "H", "cond": "0.0", "line": 0.0, "odds": 1.80, "eff_p": 0.60, "ev_pct": 8.0, "label": "布魯日主勝"}
        record_learning_snapshot(rows_map, m_core, pred_s, None, [], now_t, "EPL:Gen0", staging_test=False)
        record_learning_snapshot(rows_map, m_stage, pred_s, pick_pass, [], now_t, "BELGIUM:Gen0", staging_test=True)

        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "learning.jsonl"
            svg_p = Path(td) / "learning.svg"
            md_p = Path(td) / "learning.md"
            save_learning_ledger(list(rows_map.values()), lp)
            settle_learning_ledger(
                now_utc=datetime(2026, 12, 26, 18, 0, tzinfo=timezone.utc),
                ledger_path=lp,
                fetch_box_fn=lambda slug, h, a, ko: {"home_goals": 2, "away_goals": 0},
            )
            art = generate_learning_artifacts(ledger_path=lp, svg_path=svg_p, md_path=md_p)
            diag = art["diagnostics"]
            # 核心主區只計 FB_CORE_1（1 場），絕不混入比甲！
            self.assertEqual(diag["total_logged"], 1)
            self.assertEqual(diag["settled_n"], 1)
            self.assertEqual(diag["staging_logged"], 1)
            self.assertIn("BELGIUM", diag["staging_per_league"])
            self.assertEqual(diag["staging_per_league"]["BELGIUM"]["settled_n"], 1)
            self.assertEqual(diag["staging_per_league"]["BELGIUM"]["pick_wins"], 1)
            self.assertAlmostEqual(diag["staging_per_league"]["BELGIUM"]["pick_pnl_u"], 0.80, places=2)
            md_txt = md_p.read_text(encoding="utf-8")
            self.assertIn("四、擴容測試區（Staging Shadow Test", md_txt)
            self.assertIn("比甲", md_txt)


if __name__ == "__main__":
    unittest.main()
