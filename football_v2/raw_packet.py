"""Argon v3.0 全賽程純客觀原始資料包生成器（docs/daily_raw_packet.md）。

設計目的（雙軌盲測 Double-Blind + Whole Picture 架構）：
- 100% 隱藏 Argon 模型預測勝率、預測 xG、EV、推介或排雷結論（零錨定偏見）。
- 嚴格劃分「8 大 100% 真實 xG 主戰場聯賽（五大聯賽＋英冠＋荷甲＋葡超）」與「純觀察賽事（無真實 xG 聯賽／英甲英乙／盃賽）」。
- 為 8 大主戰場聯賽每場賽事提供 5 組純客觀 Whole Picture 數據：
  1. 馬會主客和／讓球／入球大細即時盤口 ＋ 開盤至今水位走勢
  2. 全季與主客分拆「實際入失球」並列「真實 HxG / AxG」
  3. 近 6 場 xG 運氣背離（實際淨勝球 GD vs 真實 xG 淨勝差 xGD）＋ 近 5 場逐場比分連單場真實 xG
  4. 戰術節奏標籤（場均射門／被射門、射正／被射正、角球壓迫、犯規強度、紅牌率、休息日數、5 日歐戰疲勞）
  5. ESPN Top 3 進攻核心火力佔比 ＋ Top 2 主力後衛（距開波 <= 75 分鐘自動附上官方 11 人正選核對：正選龍門、缺陣進攻火力 %、頭 2 名主力後衛是否缺陣）
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from football_v2 import ROOT_DIR
from football_v2.ingestion import MatchRecord, load_merged_league_history
from football_v2.lineup_guard import fetch_team_core_profile, inspect_prematch_lineups

HKT = timezone(timedelta(hours=8))
RAW_PACKET_PATH = ROOT_DIR / "docs" / "daily_raw_packet.md"
CALENDAR_YEAR_LEAGUES = frozenset({"NORWAY", "SWEDEN", "FINLAND", "MLS", "BRASILEIRAO"})
APAC_AFTERNOON_LEAGUES = frozenset({"JLEAGUE", "ALEAGUE"})
CORE_XG_LEAGUES = frozenset(
    {
        "EPL",
        "LALIGA",
        "SERIEA",
        "BUNDESLIGA",
        "LIGUE1",
        "CHAMPIONSHIP",
        "EREDIVISIE",
        "LIGA_PORTUGAL",
        "JLEAGUE",
        "ALEAGUE",
    }
)
# 擴容測試區（純影子實盤驗證 Model RPS vs 馬會收盤價與模擬盈虧，絕不觸發主區 GO 或推送落注！）
STAGING_TEST_LEAGUES = frozenset(
    {
        "BELGIUM",
        "BUNDESLIGA2",
        "SCOTLAND",
        "TURKEY",
    }
)


def _parse_iso(ts: str) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(timezone.utc)
    except Exception:
        return None


def _dedup(matches: list[MatchRecord]) -> list[MatchRecord]:
    seen: set[tuple[str, str, str]] = set()
    out: list[MatchRecord] = []
    for m in matches:
        key = (m.match_date, m.home_team, m.away_team)
        if key not in seen:
            seen.add(key)
            out.append(m)
    return out


def compute_team_whole_picture(
    clean: list[MatchRecord],
    team: str,
    since_date: str,
    ko_utc_iso: str = "",
) -> dict[str, Any]:
    """從歷史實戰紀錄計算單隊 Whole Picture 純客觀指標（全季/主客真實 xG、近 6 場運氣背離、戰術節奏、休息日數與近 5 場單場 xG）。"""
    season_games = [
        m for m in clean
        if m.match_date >= since_date and (m.home_team == team or m.away_team == team)
    ]

    def _agg_xg(gs: list[MatchRecord]) -> dict[str, Any]:
        xg_vals = [
            (float(g.home_xg), float(g.away_xg)) if g.home_team == team else (float(g.away_xg), float(g.home_xg))
            for g in gs
            if g.home_xg is not None and g.away_xg is not None
        ]
        n = len(xg_vals)
        if n == 0:
            return {"n": 0, "xgf_avg": None, "xga_avg": None}
        return {
            "n": n,
            "xgf_avg": round(sum(x[0] for x in xg_vals) / n, 2),
            "xga_avg": round(sum(x[1] for x in xg_vals) / n, 2),
        }

    home_games = [g for g in season_games if g.home_team == team]
    away_games = [g for g in season_games if g.away_team == team]

    # 近 6 場運氣背離（只對有真實 xG 嘅比賽計入對照，確保蘋果比蘋果！）
    l6_all = season_games[-6:]
    l6_xg_games = [g for g in l6_all if g.home_xg is not None and g.away_xg is not None]
    if l6_xg_games:
        l6_gf = sum(g.home_goals if g.home_team == team else g.away_goals for g in l6_xg_games)
        l6_ga = sum(g.away_goals if g.home_team == team else g.home_goals for g in l6_xg_games)
        l6_xgf = round(sum(float(g.home_xg) if g.home_team == team else float(g.away_xg) for g in l6_xg_games), 2)
        l6_xga = round(sum(float(g.away_xg) if g.home_team == team else float(g.home_xg) for g in l6_xg_games), 2)
        l6_gd = l6_gf - l6_ga
        l6_xgd = round(l6_xgf - l6_xga, 2)
        l6_luck_delta: float | None = round(l6_gd - l6_xgd, 2)
    else:
        l6_gf = sum(g.home_goals if g.home_team == team else g.away_goals for g in l6_all)
        l6_ga = sum(g.away_goals if g.home_team == team else g.home_goals for g in l6_all)
        l6_gd = l6_gf - l6_ga
        l6_xgf = l6_xga = l6_xgd = None
        l6_luck_delta = None

    # 戰術節奏標籤（全季平均射門／被射門、射正、角球、犯規）
    def _mean_pair(fn_f: Any, fn_a: Any) -> tuple[float | None, float | None]:
        vf = [float(v) for g in season_games if (v := fn_f(g)) is not None]
        va = [float(v) for g in season_games if (v := fn_a(g)) is not None]
        return (
            round(sum(vf) / len(vf), 1) if vf else None,
            round(sum(va) / len(va), 1) if va else None,
        )

    sh_f, sh_a = _mean_pair(
        lambda g: g.home_shots if g.home_team == team else g.away_shots,
        lambda g: g.away_shots if g.home_team == team else g.home_shots,
    )
    sot_f, sot_a = _mean_pair(
        lambda g: g.home_sot if g.home_team == team else g.away_sot,
        lambda g: g.away_sot if g.home_team == team else g.home_sot,
    )
    cor_f, cor_a = _mean_pair(
        lambda g: g.home_corners if g.home_team == team else g.away_corners,
        lambda g: g.away_corners if g.home_team == team else g.home_corners,
    )
    fl_f, _ = _mean_pair(
        lambda g: g.home_fouls if g.home_team == team else g.away_fouls,
        lambda g: g.away_fouls if g.home_team == team else g.home_fouls,
    )

    # 休息日數（對上輪聯賽距今）
    rest_days: int | None = None
    ko_dt = _parse_iso(ko_utc_iso)
    if ko_dt and season_games:
        ko_day = ko_dt.date()
        prev = [
            datetime.strptime(g.match_date[:10], "%Y-%m-%d").date()
            for g in season_games
            if g.match_date
        ]
        before = [d for d in prev if d < ko_day]
        if before:
            rest_days = (ko_day - max(before)).days

    # 近 5 場逐場比分連單場真實 xG
    l5_parts: list[str] = []
    for g in season_games[-5:]:
        base_txt = f"{g.match_date[5:]} {g.home_team[:12]} {g.home_goals}-{g.away_goals} {g.away_team[:12]}"
        if g.home_xg is not None and g.away_xg is not None:
            base_txt += f"(HxG {float(g.home_xg):.1f}-{float(g.away_xg):.1f})"
        l5_parts.append(base_txt)

    return {
        "xg_all": _agg_xg(season_games),
        "xg_home": _agg_xg(home_games),
        "xg_away": _agg_xg(away_games),
        "l6_n": len(l6_xg_games) if l6_xg_games else len(l6_all),
        "l6_xg_n": len(l6_xg_games),
        "l6_gd": l6_gd,
        "l6_xgf": l6_xgf,
        "l6_xga": l6_xga,
        "l6_xgd": l6_xgd,
        "l6_luck_delta": l6_luck_delta,
        "shots_for": sh_f,
        "shots_against": sh_a,
        "sot_for": sot_f,
        "sot_against": sot_a,
        "corners_for": cor_f,
        "corners_against": cor_a,
        "fouls_for": fl_f,
        "rest_days": rest_days,
        "l5_with_xg": "；".join(l5_parts) if l5_parts else "（暫無今季紀錄）",
    }


def _format_had_with_open(had: dict[str, float], open_had: dict[str, float] | None) -> str:
    segs: list[str] = []
    for k, zh in [("H", "主"), ("D", "和"), ("A", "客")]:
        cur = had.get(k)
        if cur is None:
            continue
        op = (open_had or {}).get(k)
        if op is not None and abs(cur - op) >= 0.03:
            segs.append(f"{zh}{cur:.2f}(開{op:.2f})")
        else:
            segs.append(f"{zh}{cur:.2f}")
    return " / ".join(segs) if segs else "-"


def _format_hdc(pools: dict[str, Any]) -> str:
    rows = pools.get("HDC") or []
    if not rows:
        return "-"
    parts = []
    for ln in rows[:2]:
        c = ln.get("combs") or {}
        parts.append(f"({ln.get('cond','?')}) 主{c.get('H','-')} / 客{c.get('A','-')}")
    return "；".join(parts)


def _format_hil(pools: dict[str, Any], open_hil: dict[str, float] | None) -> str:
    rows = pools.get("HIL") or []
    if not rows:
        return "-"
    parts = []
    for ln in rows[:3]:
        cond = ln.get("cond", "?")
        c = ln.get("combs") or {}
        o_h = c.get("H")
        o_l = c.get("L")
        if o_h is None or o_l is None:
            continue
        op_l = (open_hil or {}).get(cond)
        if op_l is not None and abs(o_l - op_l) >= 0.03:
            parts.append(f"[{cond}] 大{o_h:.2f} / 細{o_l:.2f}(開{op_l:.2f})")
        else:
            parts.append(f"[{cond}] 大{o_h:.2f} / 細{o_l:.2f}")
    return "；".join(parts) if parts else "-"


def _format_core_squad_line(core: dict[str, Any]) -> str:
    atks = core.get("top3_attackers") or []
    defs = core.get("top2_defenders") or []
    if not atks and not defs:
        return "（ESPN 暫無本季個人數據）"
    atk_txt = (
        "、".join(f"{p['name']}({p['goals']}入{p['assists']}助/{p['share_pct']:.0f}%)" for p in atks)
        if atks
        else "暫無"
    )
    def_txt = (
        "、".join(f"{d['name']}({d['starts']}正選)" for d in defs)
        if defs
        else "暫無"
    )
    return f"Top3火力：{atk_txt} ｜ Top2後衛：{def_txt}"


def _format_team_block(
    side_zh: str,
    team_ch: str,
    split: dict[str, Any],
    venue_key: str,
    venue_zh: str,
    wp: dict[str, Any],
    red_pct: float,
    fatigue: str,
    core: dict[str, Any],
) -> list[str]:
    xg_all = wp["xg_all"]
    xg_v = wp["xg_home"] if venue_key == "home" else wp["xg_away"]
    xg_all_txt = f"｜真實HxG均 {xg_all['xgf_avg']:.2f}/{xg_all['xga_avg']:.2f}" if xg_all["xgf_avg"] is not None else ""
    xg_v_txt = f"（真實HxG {xg_v['xgf_avg']:.2f}/{xg_v['xga_avg']:.2f}）" if xg_v["xgf_avg"] is not None else ""

    if wp["l6_luck_delta"] is not None:
        luck_txt = (
            f"近{wp['l6_xg_n']}場實際淨球 {wp['l6_gd']:+d} vs 真實HxG淨差 {wp['l6_xgd']:+.2f} "
            f"→ 運氣背離 {wp['l6_luck_delta']:+.2f}"
        )
    else:
        luck_txt = f"近{wp['l6_n']}場實際淨球 {wp['l6_gd']:+d}（暫無真實HxG）"

    tempo_bits: list[str] = []
    if wp["shots_for"] is not None and wp["shots_against"] is not None:
        tempo_bits.append(f"射門 {wp['shots_for']:.1f}/{wp['shots_against']:.1f}")
    if wp["sot_for"] is not None and wp["sot_against"] is not None:
        tempo_bits.append(f"射正 {wp['sot_for']:.1f}/{wp['sot_against']:.1f}")
    if wp["corners_for"] is not None:
        tempo_bits.append(f"角球 {wp['corners_for']:.1f}")
    if wp["fouls_for"] is not None:
        tempo_bits.append(f"犯規 {wp['fouls_for']:.1f}")
    rest_txt = f"{wp['rest_days']}日" if wp["rest_days"] is not None else "-"
    tempo_str = "｜".join(tempo_bits) if tempo_bits else "暫缺射門統計"

    return [
        f"- **{side_zh}（{team_ch}）**：今季 {split['all']['gp']} 場 均入 {split['all']['gf_avg']:.2f} / 均失 {split['all']['ga_avg']:.2f}{xg_all_txt}；"
        f"{venue_zh} {split[venue_key]['gp']} 戰 均入 {split[venue_key]['gf_avg']:.2f} / 均失 {split[venue_key]['ga_avg']:.2f}{xg_v_txt}",
        f"  - 運氣與近況：{luck_txt} ｜ 近4輪 {split['l4_wins']} 勝 ｜ 近5場均總球 {split['l5_tot_avg']:.1f}（細2.5：{split['l5_u25_cnt']}/{split['l5_gp']}、均失 {split['l5_ga_avg']:.1f}）",
        f"  - 戰術節奏：{tempo_str} ｜ 紅牌率 {red_pct:.1f}% ｜ 距上輪休息 {rest_txt} ｜ 5日歐戰：{fatigue}",
        f"  - 核心陣容：{_format_core_squad_line(core)}",
        f"  - 近5場實戰：`{wp['l5_with_xg']}`",
    ]


def _load_missing_histories(
    needed_leagues: list[str],
    existing_histories: dict[str, list[MatchRecord]],
) -> dict[str, list[MatchRecord]]:
    out = dict(existing_histories)
    missing = [lg for lg in needed_leagues if lg not in out]
    if not missing:
        return out

    def _fetch_one(lg: str) -> tuple[str, list[MatchRecord]]:
        try:
            hist = load_merged_league_history(lg, include_espn_recent=True, force_refresh=False)
            return lg, _dedup(hist)
        except Exception:
            return lg, []

    with ThreadPoolExecutor(max_workers=6) as ex:
        for lg, clean in ex.map(_fetch_one, missing):
            if clean:
                out[lg] = clean
    return out


def build_and_write_raw_packet(
    *,
    all_hkjc: list[dict[str, Any]],
    leagues_cfg: dict[str, Any],
    existing_histories: dict[str, list[MatchRecord]],
    fatigue_map: dict[str, str],
    state: dict[str, Any],
    now_utc: datetime,
    fuzzy_match_fn: Any,
    season_splits_fn: Any,
    red_rate_fn: Any,
    horizon_hours: float = 30.0,
    output_path: Path = RAW_PACKET_PATH,
    fetch_core_fn: Any = fetch_team_core_profile,
    inspect_lineups_fn: Any = inspect_prematch_lineups,
) -> dict[str, Any]:
    """生成 Argon v3.0 100% 純客觀、無模型結論劇透之全賽程 Whole Picture 資料包並寫入 docs/daily_raw_packet.md。"""
    now_hkt = now_utc.astimezone(HKT)
    core_rows: list[tuple[float, datetime, dict[str, Any]]] = []
    watch_rows: list[tuple[float, datetime, dict[str, Any]]] = []

    raw_open: dict[str, dict[str, Any]] = state.setdefault("raw_odds_open", {})
    for fid in list(raw_open.keys()):
        ko_old = _parse_iso(raw_open[fid].get("kickOffTime", ""))
        if not ko_old or ko_old <= now_utc:
            del raw_open[fid]

    for m in all_hkjc:
        ko = _parse_iso(m.get("kickOffTime", ""))
        if not ko:
            continue
        mins = (ko - now_utc).total_seconds() / 60.0
        if mins < 3.0 or mins > horizon_hours * 60.0:
            continue

        fid = m["fid"]
        pools = m.get("pools") or {}
        had_c = ((pools.get("HAD") or [{}])[0].get("combs") or {})
        hil_u = {
            ln.get("cond", ""): (ln.get("combs") or {}).get("L")
            for ln in (pools.get("HIL") or [])
            if ln.get("cond") and (ln.get("combs") or {}).get("L") is not None
        }
        hil_o = {
            ln.get("cond", ""): (ln.get("combs") or {}).get("H")
            for ln in (pools.get("HIL") or [])
            if ln.get("cond") and (ln.get("combs") or {}).get("H") is not None
        }
        hdc_o = {
            f"{ln.get('cond', '')}:{side}": val
            for ln in (pools.get("HDC") or [])
            for side, val in (ln.get("combs") or {}).items()
            if ln.get("cond") and val is not None
        }
        if fid not in raw_open:
            raw_open[fid] = {
                "kickOffTime": m["kickOffTime"],
                "first_seen_hkt": now_hkt.strftime("%m-%d %H:%M"),
                "had": dict(had_c),
                "hil_u": hil_u,
                "hil_o": hil_o,
                "hdc": hdc_o,
            }
        else:
            raw_open[fid].setdefault("hil_o", hil_o)
            raw_open[fid].setdefault("hdc", hdc_o)

        lg = m.get("league")
        if lg and lg in CORE_XG_LEAGUES and lg in leagues_cfg:
            core_rows.append((mins, ko, m))
        else:
            watch_rows.append((mins, ko, m))

    core_rows.sort(key=lambda x: x[0])
    watch_rows.sort(key=lambda x: x[0])

    needed_lgs = sorted({m["league"] for _, _, m in core_rows if m.get("league")})
    histories = _load_missing_histories(needed_lgs, existing_histories)

    # 並行抓取 8 大主戰場球隊的 ESPN Top 3 核心火力＋Top 2 後衛（純客觀統計）
    core_tasks: list[tuple[str, str]] = []
    seen_ct: set[tuple[str, str]] = set()
    for _, _, m in core_rows:
        slug = (leagues_cfg.get(m["league"]) or {}).get("espn_slug") or ""
        if not slug:
            continue
        for tn in (m.get("home_en") or "", m.get("away_en") or ""):
            key = (slug, tn)
            if tn and key not in seen_ct:
                seen_ct.add(key)
                core_tasks.append(key)

    core_profiles: dict[tuple[str, str], dict[str, Any]] = {}
    if core_tasks and fetch_core_fn is not None:
        def _run_core(k: tuple[str, str]) -> tuple[tuple[str, str], dict[str, Any]]:
            try:
                return k, fetch_core_fn(k[0], k[1])
            except Exception:
                return k, {}

        with ThreadPoolExecutor(max_workers=6) as ex:
            for k, prof in ex.map(_run_core, core_tasks):
                core_profiles[k] = prof

    lines: list[str] = [
        "# Argon v4.0 全賽程純客觀 Whole Picture 原始資料包（雙盲專用・不含模型結論）",
        f"- 更新時間：`{now_hkt.strftime('%Y-%m-%d %H:%M HKT')}`（覆蓋未來 {int(horizon_hours)} 小時香港馬會全場開盤賽事）",
        f"- 賽程分層：**10 大高透明 HxG 主戰場聯賽 {len(core_rows)} 場**（8 歐洲夜波＋2 亞太晏晝波：日職 J1／澳職） ＋ **純觀察賽事 {len(watch_rows)} 場**（共 **{len(core_rows) + len(watch_rows)} 場**）",
        "- ⚠️ **盲測隔離聲明**：本檔案只提供客觀賠率、歷史真實／射門 HxG/AxG、近 6 場運氣背離、戰術節奏、ESPN 核心火力佔比與官方正選名單，**刻意隱藏所有模型預測勝率、預測總入球、EV 及推介標籤**，供獨立分析後再與 `docs/autopilot_latest.md` 對牌。",
        "",
        "## 一、10 大高透明 HxG 主戰場（8 歐洲夜波 ＋ ☀️ 2 亞太晏晝波・完整 5 組客觀數據）",
    ]

    if not core_rows:
        lines.append("- 未來 42 小時暫無 10 大主戰場聯賽（五大聯賽＋英冠＋荷甲＋葡超＋日職 J1＋澳職）開盤賽事。")
    else:
        for mins, ko, m in core_rows:
            lg = m["league"]
            lg_zh = leagues_cfg[lg].get("name_zh") or m.get("tourn_ch") or lg
            espn_slug = leagues_cfg[lg].get("espn_slug") or ""
            ko_hkt = ko.astimezone(HKT).strftime("%m-%d %H:%M")
            pools = m.get("pools") or {}
            had_c = ((pools.get("HAD") or [{}])[0].get("combs") or {})
            op = raw_open.get(m["fid"]) or {}
            apac_tag = "☀️ " if lg in APAC_AFTERNOON_LEAGUES else ""

            lines.append(
                f"### {apac_tag}`{ko_hkt} HKT` | `{m['fid']}` 【{lg_zh}】{m['home_ch']} ({m['home_en']}) v {m['away_ch']} ({m['away_en']})"
            )
            lines.append(
                f"- **馬會盤口**：主客和 `{_format_had_with_open(had_c, op.get('had'))}` ｜ 讓球 `{_format_hdc(pools)}` ｜ 大細 `{_format_hil(pools, op.get('hil_u'))}`"
            )

            clean = histories.get(lg) or []
            if clean:
                team_index = {t: type("_T", (), {"effective_matches": 15.0})() for t in ({r.home_team for r in clean} | {r.away_team for r in clean})}
                hid = fuzzy_match_fn(m["home_en"], team_index)
                aid = fuzzy_match_fn(m["away_en"], team_index)
            else:
                hid = aid = None

            h_core = core_profiles.get((espn_slug, m.get("home_en") or "")) or {}
            a_core = core_profiles.get((espn_slug, m.get("away_en") or "")) or {}

            if hid and aid and hid != aid:
                since_dt = f"{now_hkt.year}-01-01" if lg in CALENDAR_YEAR_LEAGUES else f"{now_hkt.year if now_hkt.month >= 7 else now_hkt.year - 1}-07-01"
                hs = season_splits_fn(clean, hid, since_dt)
                as_ = season_splits_fn(clean, aid, since_dt)
                h_wp = compute_team_whole_picture(clean, hid, since_dt, m["kickOffTime"])
                a_wp = compute_team_whole_picture(clean, aid, since_dt, m["kickOffTime"])
                rr_h = red_rate_fn(clean, hid, True) * 100.0
                rr_a = red_rate_fn(clean, aid, False) * 100.0
                h_fat = fatigue_map.get(hid) or "無"
                a_fat = fatigue_map.get(aid) or "無"

                lines.extend(_format_team_block("主隊", m["home_ch"], hs, "home", "主場", h_wp, rr_h, h_fat, h_core))
                lines.extend(_format_team_block("客隊", m["away_ch"], as_, "away", "作客", a_wp, rr_a, a_fat, a_core))
            else:
                lines.append("- **歷史數據**：部分升班馬或跨源隊名暫缺完整今季場次，請以即時搜尋補核。")
                lines.append(f"  - 主核心：{_format_core_squad_line(h_core)} ｜ 客核心：{_format_core_squad_line(a_core)}")

            # 若距離開波 <= 75 分鐘，填入官方 11 人正選核對（龍門 ＋ 缺陣進攻火力 % ＋ Top 2 主力後衛缺陣）
            if mins <= 75.0 and espn_slug and inspect_lineups_fn is not None:
                try:
                    g = inspect_lineups_fn(espn_slug, m["home_en"], m["away_en"], m["kickOffTime"])
                    if g.get("lineups_ready"):
                        hr = g["home"]
                        ar = g["away"]
                        h_gk = f"{hr['today_gk']}（{'⚠️後備！常規:' + str(hr['regular_gk']) if hr['regular_gk_missing'] else '正選'}）"
                        a_gk = f"{ar['today_gk']}（{'⚠️後備！常規:' + str(ar['regular_gk']) if ar['regular_gk_missing'] else '正選'}）"
                        h_def_miss = "、".join(hr.get("missing_top2_defenders") or []) or "齊整"
                        a_def_miss = "、".join(ar.get("missing_top2_defenders") or []) or "齊整"
                        lines.append(
                            f"- **官方11人正選核對（已出）**：\n"
                            f"  - 主：龍門 {h_gk} ｜ 缺陣進攻火力 **{hr.get('missing_firepower_pct', 0.0):.1f}%** ｜ Top2主力後衛缺陣：**{h_def_miss}** ｜ 缺常規主力 {hr['missing_count']} 人（{', '.join(hr['missing_regulars'][:5]) or '無'}）\n"
                            f"  - 客：龍門 {a_gk} ｜ 缺陣進攻火力 **{ar.get('missing_firepower_pct', 0.0):.1f}%** ｜ Top2主力後衛缺陣：**{a_def_miss}** ｜ 缺常規主力 {ar['missing_count']} 人（{', '.join(ar['missing_regulars'][:5]) or '無'}）"
                        )
                except Exception:
                    pass
            lines.append("")

    if watch_rows:
        lines.extend(
            [
                "## 二、純觀察賽事（無真實 HxG 聯賽／英甲英乙／盃賽 — 不入自動落注主戰場）",
                "| 開波 (HKT) | 場次 | 賽事 | 對賽 | 主客和 | 讓球 | 入球大細 |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for _, ko, m in watch_rows:
            ko_hkt = ko.astimezone(HKT).strftime("%m-%d %H:%M")
            pools = m.get("pools") or {}
            had_c = ((pools.get("HAD") or [{}])[0].get("combs") or {})
            op = raw_open.get(m["fid"]) or {}
            tourn = m.get("tourn_ch") or m.get("tourn_en") or "其他"
            lines.append(
                f"| `{ko_hkt}` | `{m['fid']}` | {tourn} | {m['home_ch']} v {m['away_ch']} | "
                f"`{_format_had_with_open(had_c, op.get('had'))}` | `{_format_hdc(pools)}` | `{_format_hil(pools, op.get('hil_u'))}` |"
            )

    md = "\n".join(lines) + "\n"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(md, encoding="utf-8")
    return {
        "supported_count": len(core_rows),
        "other_count": len(watch_rows),
        "bytes": len(md.encode("utf-8")),
        "path": str(output_path),
    }
