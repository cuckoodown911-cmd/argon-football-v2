"""全賽程純客觀原始資料包生成器（docs/daily_raw_packet.md）。

設計目的（雙軌盲測 Double-Blind 架構）：
- 100% 隱藏 Argon v2.9 模型機率、xG、EV、推介或排雷結論（零錨定偏見）。
- 每次 GitHub 24/7 巡邏自動將未來 30 小時香港馬會「全部球賽」的純客觀數據濃縮成輕量 Markdown：
  1. 馬會即時主客和／讓球／入球大細賠率 ＋ 開盤至今水位變化
  2. 雙邊今季全季與主客分拆場均入失球、近 4 輪勝數、近 5 場均球／細 2.5 次數／均失球、紅牌率
  3. 雙邊近 5 場真實聯賽賽果比分
  4. 5 天內歐戰／洲際賽疲勞標記
  5. 距離開波 <= 75 分鐘賽事自動填入 ESPN 官方 11 人正選對比（門將＋缺陣常規主力）
  6. 其餘全部未建模型盃賽／次級聯賽完整賠率清單
供外部 AI（例如 Gemini App）先獨立盲測＋搜尋最新新聞，再揭牌與 autopilot_latest.md 對決！
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from football_v2 import ROOT_DIR
from football_v2.ingestion import MatchRecord, load_merged_league_history
from football_v2.lineup_guard import inspect_prematch_lineups

HKT = timezone(timedelta(hours=8))
RAW_PACKET_PATH = ROOT_DIR / "docs" / "daily_raw_packet.md"
CALENDAR_YEAR_LEAGUES = frozenset({"NORWAY", "SWEDEN", "FINLAND", "MLS", "BRASILEIRAO"})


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


def _team_l5_scorelines(clean: list[MatchRecord], team: str, since_date: str) -> str:
    games = [m for m in clean if m.match_date >= since_date and (m.home_team == team or m.away_team == team)][-5:]
    if not games:
        return "（暫無今季紀錄）"
    parts: list[str] = []
    for g in games:
        parts.append(f"{g.match_date[5:]} {g.home_team[:6]} {g.home_goals}-{g.away_goals} {g.away_team[:6]}")
    return "；".join(parts)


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
) -> dict[str, Any]:
    """生成 100% 純客觀、無模型結論劇透之全賽程資料包並寫入 docs/daily_raw_packet.md。"""
    now_hkt = now_utc.astimezone(HKT)
    supported_rows: list[tuple[float, datetime, dict[str, Any]]] = []
    other_rows: list[tuple[float, datetime, dict[str, Any]]] = []

    # 更新並清理開盤基準水位追蹤字典（僅記錄未來賽事）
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
        if fid not in raw_open:
            raw_open[fid] = {
                "kickOffTime": m["kickOffTime"],
                "first_seen_hkt": now_hkt.strftime("%m-%d %H:%M"),
                "had": dict(had_c),
                "hil_u": hil_u,
            }

        lg = m.get("league")
        if lg and lg in leagues_cfg:
            supported_rows.append((mins, ko, m))
        else:
            other_rows.append((mins, ko, m))

    supported_rows.sort(key=lambda x: x[0])
    other_rows.sort(key=lambda x: x[0])

    needed_lgs = sorted({m["league"] for _, _, m in supported_rows if m.get("league")})
    histories = _load_missing_histories(needed_lgs, existing_histories)

    lines: list[str] = [
        "# Argon 全賽程純客觀原始資料包（盲測專用・不含模型結論）",
        f"- 更新時間：`{now_hkt.strftime('%Y-%m-%d %H:%M HKT')}`（覆蓋未來 {int(horizon_hours)} 小時香港馬會全場開盤賽事）",
        f"- 賽程統計：核心數據聯賽 **{len(supported_rows)} 場** ＋ 其他賽事／盃賽 **{len(other_rows)} 場**（共 **{len(supported_rows) + len(other_rows)} 場**）",
        "- ⚠️ **盲測隔離聲明**：本檔案刻意隱藏所有模型勝率、xG、EV 及推介標籤，只提供客觀賠率、主客數據、近 5 場實績、歐戰疲勞與臨場名單，供 AI 獨立分析後再與 `docs/autopilot_latest.md` 對牌。",
        "",
        "## 一、核心數據聯賽完整客觀資料",
    ]

    if not supported_rows:
        lines.append("- 未來 30 小時暫無核心支援聯賽開盤賽事。")
    else:
        for mins, ko, m in supported_rows:
            lg = m["league"]
            lg_zh = leagues_cfg[lg].get("name_zh") or m.get("tourn_ch") or lg
            espn_slug = leagues_cfg[lg].get("espn_slug") or ""
            ko_hkt = ko.astimezone(HKT).strftime("%m-%d %H:%M")
            pools = m.get("pools") or {}
            had_c = ((pools.get("HAD") or [{}])[0].get("combs") or {})
            op = raw_open.get(m["fid"]) or {}

            lines.append(
                f"### `{ko_hkt} HKT` | `{m['fid']}` 【{lg_zh}】{m['home_ch']} ({m['home_en']}) v {m['away_ch']} ({m['away_en']})"
            )
            lines.append(
                f"- **馬會盤口**：主客和 `{_format_had_with_open(had_c, op.get('had'))}` ｜ 讓球 `{_format_hdc(pools)}` ｜ 大細 `{_format_hil(pools, op.get('hil_u'))}`"
            )

            clean = histories.get(lg) or []
            if clean:
                # 建輕量隊名索引供 fuzzy match
                team_index = {t: type("_T", (), {"effective_matches": 15.0})() for t in ({r.home_team for r in clean} | {r.away_team for r in clean})}
                hid = fuzzy_match_fn(m["home_en"], team_index)
                aid = fuzzy_match_fn(m["away_en"], team_index)
            else:
                hid = aid = None

            if hid and aid and hid != aid:
                since_dt = f"{now_hkt.year}-01-01" if lg in CALENDAR_YEAR_LEAGUES else f"{now_hkt.year if now_hkt.month >= 7 else now_hkt.year - 1}-07-01"
                hs = season_splits_fn(clean, hid, since_dt)
                as_ = season_splits_fn(clean, aid, since_dt)
                rr_h = red_rate_fn(clean, hid, True) * 100.0
                rr_a = red_rate_fn(clean, aid, False) * 100.0
                h_fat = fatigue_map.get(hid) or "無"
                a_fat = fatigue_map.get(aid) or "無"

                lines.append(
                    f"- **主隊（{m['home_ch']}）**：今季 {hs['all']['gp']} 場（均入 {hs['all']['gf_avg']:.2f} / 均失 {hs['all']['ga_avg']:.2f}；"
                    f"主場 {hs['home']['gp']} 戰 均入 {hs['home']['gf_avg']:.2f} / 均失 {hs['home']['ga_avg']:.2f}）｜"
                    f"近4輪 {hs['l4_wins']} 勝｜近5場均總球 {hs['l5_tot_avg']:.1f}（細2.5：{hs['l5_u25_cnt']}/{hs['l5_gp']}、均失 {hs['l5_ga_avg']:.1f}）｜紅牌率 {rr_h:.1f}%｜5日歐戰：{h_fat}"
                )
                lines.append(f"  - 主近5場：`{_team_l5_scorelines(clean, hid, since_dt)}`")
                lines.append(
                    f"- **客隊（{m['away_ch']}）**：今季 {as_['all']['gp']} 場（均入 {as_['all']['gf_avg']:.2f} / 均失 {as_['all']['ga_avg']:.2f}；"
                    f"作客 {as_['away']['gp']} 戰 均入 {as_['away']['gf_avg']:.2f} / 均失 {as_['away']['ga_avg']:.2f}）｜"
                    f"近4輪 {as_['l4_wins']} 勝｜近5場均總球 {as_['l5_tot_avg']:.1f}（細2.5：{as_['l5_u25_cnt']}/{as_['l5_gp']}、均失 {as_['l5_ga_avg']:.1f}）｜紅牌率 {rr_a:.1f}%｜5日歐戰：{a_fat}"
                )
                lines.append(f"  - 客近5場：`{_team_l5_scorelines(clean, aid, since_dt)}`")
            else:
                lines.append("- **歷史數據**：部分升班馬或跨源隊名暫缺完整今季場次，請以即時搜尋補核。")

            # 若距離開波 <= 75 分鐘，順手查 ESPN 官方 11 人正選對比（純事實，無結論！）
            if mins <= 75.0 and espn_slug:
                try:
                    g = inspect_prematch_lineups(espn_slug, m["home_en"], m["away_en"], m["kickOffTime"])
                    if g.get("lineups_ready"):
                        hr = g["home"]
                        ar = g["away"]
                        h_gk = f"{hr['today_gk']}（{'⚠️後備！常規:' + str(hr['regular_gk']) if hr['regular_gk_missing'] else '正選'}）"
                        a_gk = f"{ar['today_gk']}（{'⚠️後備！常規:' + str(ar['regular_gk']) if ar['regular_gk_missing'] else '正選'}）"
                        lines.append(
                            f"- **官方11人正選核對（已出）**：主龍門 {h_gk}，缺 {hr['missing_count']} 常規主力（{', '.join(hr['missing_regulars'][:5]) or '無'}）｜"
                            f"客龍門 {a_gk}，缺 {ar['missing_count']} 常規主力（{', '.join(ar['missing_regulars'][:5]) or '無'}）"
                        )
                except Exception:
                    pass
            lines.append("")

    if other_rows:
        lines.extend(
            [
                "## 二、其他馬會開盤賽事（盃賽／次級／未建歷史模型聯賽）",
                "| 開波 (HKT) | 場次 | 賽事 | 對賽 | 主客和 | 讓球 | 入球大細 |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for _, ko, m in other_rows:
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
        "supported_count": len(supported_rows),
        "other_count": len(other_rows),
        "bytes": len(md.encode("utf-8")),
        "path": str(output_path),
    }
