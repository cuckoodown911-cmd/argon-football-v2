"""Argon Football v2.9 — 實戰戰績圖表（純標準庫 SVG）與公開戰績看板自動生成器。

功能：
- 讀取 data/autopilot_ledger.jsonl 全部真實核銷紀錄（絕不隱瞞任何輸單）。
- 自動繪製高解析度深色向量圖表 docs/results_chart.svg：
  1. 4 張核心 KPI 卡（總戰績／12-11 零無謂風險新標準／12-12 傷停紅線後／近 5 場走勢）
  2. 累積淨盈虧走勢曲線（標註 12/11 新標準里程碑與逐單盈虧點）
  3. 每日淨盈虧柱狀圖 ＋ 新舊標準勝率對比條
- 自動生成 docs/results.md（直接內嵌 results_chart.svg 與完整逐場實戰核銷表），
  讓用戶可直接分享 GitHub 連結給朋友即時查看最新戰績圖表！
"""

from __future__ import annotations

import html
import json
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from football_v2 import DATA_DIR, ROOT_DIR

HKT = timezone(timedelta(hours=8))
LEDGER_PATH = DATA_DIR / "autopilot_ledger.jsonl"
CHART_SVG_PATH = ROOT_DIR / "docs" / "results_chart.svg"
RESULTS_MD_PATH = ROOT_DIR / "docs" / "results.md"


def load_ledger(ledger_path: Path = LEDGER_PATH) -> list[dict[str, Any]]:
    if not ledger_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            continue
    return rows


def compute_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    wins = sum(1 for r in rows if float(r.get("pnl_u", 0.0)) > 0)
    losses = sum(1 for r in rows if float(r.get("pnl_u", 0.0)) < 0)
    pushes = sum(1 for r in rows if abs(float(r.get("pnl_u", 0.0))) < 1e-9)
    total = len(rows)
    decided = wins + losses
    win_rate = (wins / decided * 100.0) if decided > 0 else 0.0
    net_u = round(sum(float(r.get("pnl_u", 0.0)) for r in rows), 2)
    roi = (net_u / total * 100.0) if total > 0 else 0.0
    return {
        "total": total,
        "wins": wins,
        "pushes": pushes,
        "losses": losses,
        "win_rate": round(win_rate, 1),
        "net_u": net_u,
        "roi": round(roi, 1),
    }


def _row_iso_date(r: dict[str, Any]) -> str:
    d = str(r.get("date") or "").strip()
    if len(d) >= 10 and d[4] == "-" and d[7] == "-":
        return d[:10]
    su = str(r.get("settled_utc") or "").strip()
    if len(su) >= 10:
        try:
            dt = datetime.fromisoformat(su.replace("Z", "+00:00")).astimezone(HKT)
            return dt.strftime("%Y-%m-%d")
        except Exception:
            return su[:10]
    ko = str(r.get("ko_hkt") or "").strip()
    if len(ko) >= 5 and ko[2] == "-":
        return f"2026-{ko[:5]}"
    return "0000-00-00"


def _row_date_label(r: dict[str, Any]) -> str:
    iso = _row_iso_date(r)
    if len(iso) == 10 and iso != "0000-00-00":
        return iso[5:10]
    ko = str(r.get("ko_hkt") or "")
    if len(ko) >= 5:
        return ko[:5]
    return "??"


def _fmt_u(v: float) -> str:
    return f"{v:+.2f}u"


def render_results_svg(rows: list[dict[str, Any]], updated_hkt: str) -> str:
    """用純 Python 繪製 1120x600 向量戰績圖表 SVG（GitHub 原生高清晰支援）。"""
    W, H = 1120, 600
    all_st = compute_stats(rows)
    strict_rows = [r for r in rows if r.get("era") != "legacy_v26"]
    strict_st = compute_stats(strict_rows)
    post12_rows = [r for r in strict_rows if _row_iso_date(r) >= "2026-12-12"]
    post12_st = compute_stats(post12_rows)

    # 計算累積曲線序列 (index 0 = 起點 0.00u, index 1..N = 每單之後)
    cum_pts: list[tuple[int, float, float, str]] = [(0, 0.0, 0.0, "start")]
    acc = 0.0
    strict_start_idx: int | None = None
    for idx, r in enumerate(rows, start=1):
        if strict_start_idx is None and r.get("era") != "legacy_v26":
            strict_start_idx = idx
        pnl = float(r.get("pnl_u", 0.0))
        acc = round(acc + pnl, 2)
        cum_pts.append((idx, acc, pnl, _row_date_label(r)))

    # 每日淨盈虧統計（按 YYYY-MM-DD 保留時間順序，最多顯示最近 8 日）
    daily_map: OrderedDict[str, tuple[str, float]] = OrderedDict()
    for r in rows:
        iso = _row_iso_date(r)
        dlbl = _row_date_label(r)
        prev_val = daily_map[iso][1] if iso in daily_map else 0.0
        daily_map[iso] = (dlbl, round(prev_val + float(r.get("pnl_u", 0.0)), 2))
    daily_items = list(daily_map.values())[-8:]

    # 左圖（累積盈虧曲線）座標區（右側預留 74px 給終點盈虧浮動標籤，永不遮擋任何高點！）
    lx0, ly0, lw, lh = 56, 232, 574, 296
    ys = [p[1] for p in cum_pts]
    y_min = min(min(ys), -1.0) - 0.6
    y_max = max(max(ys), 1.5) + 0.7
    if abs(y_max - y_min) < 1e-6:
        y_min, y_max = -2.0, 2.0
    n_pts = max(1, len(cum_pts) - 1)

    def _cx(i: float) -> float:
        return lx0 + (i / n_pts) * lw

    def _cy(val: float) -> float:
        return ly0 + lh - ((val - y_min) / (y_max - y_min)) * lh

    zero_y = _cy(0.0)
    poly_coords = " ".join(f"{_cx(i):.1f},{_cy(v):.1f}" for i, v, _, _ in cum_pts)
    area_coords = (
        f"{_cx(0):.1f},{zero_y:.1f} "
        + poly_coords
        + f" {_cx(n_pts):.1f},{zero_y:.1f}"
    )

    # 格線 Y 軸刻度
    grid_lines: list[str] = []
    step_y = 1.0 if (y_max - y_min) <= 9 else 2.0
    cur_g = int(y_min // step_y) * step_y
    while cur_g <= y_max + 1e-6:
        gy = _cy(cur_g)
        if ly0 - 2 <= gy <= ly0 + lh + 2:
            is_zero = abs(cur_g) < 1e-6
            stroke = "#64748b" if is_zero else "#1e293b"
            dash = ' stroke-dasharray="5,4"' if is_zero else ""
            sw = "1.5" if is_zero else "1"
            grid_lines.append(
                f'<line x1="{lx0}" y1="{gy:.1f}" x2="{lx0 + lw}" y2="{gy:.1f}" stroke="{stroke}" stroke-width="{sw}"{dash}/>'
            )
            grid_lines.append(
                f'<text x="{lx0 - 8}" y="{gy + 4:.1f}" fill="#94a3b8" font-size="11" text-anchor="end">{cur_g:+.0f}u</text>'
            )
        cur_g += step_y

    # 里程碑標示線（12/11 啟用零無謂風險新標準）
    milestone_svg = ""
    if strict_start_idx is not None and strict_start_idx > 1:
        mx = _cx(strict_start_idx - 0.5)
        box_w = 170
        box_x = min(mx + 8, lx0 + lw - box_w - 4)
        milestone_svg = (
            f'<line x1="{mx:.1f}" y1="{ly0}" x2="{mx:.1f}" y2="{ly0 + lh}" stroke="#f59e0b" stroke-width="1.5" stroke-dasharray="4,4"/>'
            f'<rect x="{box_x:.1f}" y="{ly0 + 4}" width="{box_w}" height="22" rx="6" fill="#451a03" stroke="#f59e0b" stroke-width="1"/>'
            f'<text x="{box_x + box_w / 2:.1f}" y="{ly0 + 19}" fill="#fcd34d" font-size="11" font-weight="600" text-anchor="middle">⚡ 12/11 啟用零無謂風險</text>'
        )

    # 逐單圓點
    dot_svgs: list[str] = []
    for i, val, pnl, _ in cum_pts[1:]:
        px, py = _cx(i), _cy(val)
        col = "#22c55e" if pnl > 0 else ("#ef4444" if pnl < 0 else "#94a3b8")
        dot_svgs.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.3" fill="{col}" stroke="#0f172a" stroke-width="1.5"/>')

    # 終點右側專屬標籤（永不遮擋曲線上的任何波峰或圓點）
    end_label_svg = ""
    if rows:
        last_x, last_y = _cx(n_pts), _cy(cum_pts[-1][1])
        end_col = "#22c55e" if all_st["net_u"] >= 0 else "#ef4444"
        end_bg = "#052e16" if all_st["net_u"] >= 0 else "#450a0a"
        ex = last_x + 10
        ey = max(ly0 + 2, min(ly0 + lh - 24, last_y - 11))
        end_label_svg = (
            f'<line x1="{last_x + 4.5:.1f}" y1="{last_y:.1f}" x2="{ex:.1f}" y2="{ey + 11:.1f}" stroke="{end_col}" stroke-width="1.2" stroke-dasharray="2,2"/>'
            f'<rect x="{ex:.1f}" y="{ey:.1f}" width="66" height="22" rx="6" fill="{end_bg}" stroke="{end_col}" stroke-width="1.2"/>'
            f'<text x="{ex + 33:.1f}" y="{ey + 15:.1f}" fill="{end_col}" font-size="12" font-weight="700" text-anchor="middle">{_fmt_u(all_st["net_u"])}</text>'
        )

    # X 軸編號標籤（疏密均勻，避免尾端擠迫）
    x_labels: list[str] = []
    if rows:
        step_x = max(1, round(n_pts / 7))
        ticks = list(range(1, n_pts + 1, step_x))
        if ticks[-1] != n_pts:
            if n_pts - ticks[-1] < max(2, step_x * 0.6):
                ticks[-1] = n_pts
            else:
                ticks.append(n_pts)
        for i in ticks:
            lbl_col = "#94a3b8" if i == n_pts else "#64748b"
            x_labels.append(
                f'<text x="{_cx(i):.1f}" y="{ly0 + lh + 18}" fill="{lbl_col}" font-size="11" text-anchor="middle">#{i}</text>'
            )

    # 右上：每日淨盈虧柱狀圖
    rx0, ry0, rw, rh = 750, 232, 322, 162
    d_vals = [v for _, v in daily_items] or [0.0]
    d_abs_max = max(max(abs(v) for v in d_vals), 1.5) * 1.28
    d_zero_y = ry0 + rh / 2.0
    bar_svgs: list[str] = [
        f'<line x1="{rx0}" y1="{d_zero_y:.1f}" x2="{rx0 + rw}" y2="{d_zero_y:.1f}" stroke="#475569" stroke-width="1.2"/>'
    ]
    n_days = max(1, len(daily_items))
    slot_w = rw / n_days
    bar_w = min(40.0, slot_w * 0.56)
    for idx, (dlbl, dv) in enumerate(daily_items):
        bx = rx0 + idx * slot_w + (slot_w - bar_w) / 2.0
        bh = (abs(dv) / d_abs_max) * (rh * 0.43)
        bh = max(4.0, bh) if abs(dv) > 1e-6 else 2.0
        if dv >= 0:
            by = d_zero_y - bh
            bcol = "#22c55e"
            ty = by - 5
        else:
            by = d_zero_y
            bcol = "#ef4444"
            ty = by + bh + 13
        bar_svgs.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="4" fill="{bcol}"/>')
        bar_svgs.append(
            f'<text x="{bx + bar_w / 2:.1f}" y="{ty:.1f}" fill="{bcol}" font-size="10.5" font-weight="600" text-anchor="middle">{dv:+.2f}u</text>'
        )
        bar_svgs.append(
            f'<text x="{bx + bar_w / 2:.1f}" y="{ry0 + rh + 17}" fill="#94a3b8" font-size="10.5" text-anchor="middle">{html.escape(dlbl)}</text>'
        )

    # 右下：勝率對比堆疊橫條（全部 vs 零無謂風險新標準）
    def _stacked_bar(title: str, st: dict[str, Any], y_top: float, clip_id: str) -> str:
        tot = max(1, st["total"])
        w_w = (st["wins"] / tot) * rw
        p_w = (st["pushes"] / tot) * rw
        l_w = max(0.0, rw - w_w - p_w)
        return (
            f'<text x="{rx0}" y="{y_top}" fill="#cbd5e1" font-size="11.5" font-weight="600">'
            f'{html.escape(title)}：{st["wins"]}贏 / {st["pushes"]}走 / {st["losses"]}輸（勝率 {st["win_rate"]:.1f}%）</text>'
            f'<clipPath id="{clip_id}"><rect x="{rx0}" y="{y_top + 8}" width="{rw}" height="14" rx="4"/></clipPath>'
            f'<g clip-path="url(#{clip_id})">'
            f'<rect x="{rx0}" y="{y_top + 8}" width="{w_w:.1f}" height="14" fill="#22c55e"/>'
            + (f'<rect x="{rx0 + w_w:.1f}" y="{y_top + 8}" width="{p_w:.1f}" height="14" fill="#64748b"/>' if p_w > 0.5 else "")
            + f'<rect x="{rx0 + w_w + p_w:.1f}" y="{y_top + 8}" width="{l_w:.1f}" height="14" fill="#ef4444"/>'
            + "</g>"
        )

    bars_compare = (
        _stacked_bar("新標準 (12/11起)", strict_st, 456, "barClipStrict")
        + _stacked_bar("全部實戰總計", all_st, 506, "barClipAll")
    )

    # 最近 5 場走勢圓徽章（含每場盈虧）
    last5 = rows[-5:]
    l5_pills: list[str] = []
    px_start = 846
    for idx, r in enumerate(last5):
        pnl = float(r.get("pnl_u", 0.0))
        tag, bg, fg = ("W", "#14532d", "#4ade80") if pnl > 0 else (("L", "#450a0a", "#f87171") if pnl < 0 else ("P", "#334155", "#cbd5e1"))
        cx = px_start + idx * 46
        l5_pills.append(
            f'<rect x="{cx}" y="118" width="38" height="24" rx="6" fill="{bg}" stroke="{fg}" stroke-width="1"/>'
            f'<text x="{cx + 19}" y="134" fill="{fg}" font-size="12" font-weight="700" text-anchor="middle">{tag}</text>'
            f'<text x="{cx + 19}" y="158" fill="#94a3b8" font-size="10" text-anchor="middle">{pnl:+.2f}</text>'
        )

    def _kpi_card(x: int, title: str, big: str, sub: str, accent: str) -> str:
        return (
            f'<rect x="{x}" y="86" width="250" height="84" rx="12" fill="#1e293b" stroke="#334155" stroke-width="1"/>'
            f'<rect x="{x + 6}" y="98" width="4" height="60" rx="2" fill="{accent}"/>'
            f'<text x="{x + 20}" y="108" fill="#94a3b8" font-size="11.5" font-weight="600">{html.escape(title)}</text>'
            f'<text x="{x + 20}" y="137" fill="{accent}" font-size="21" font-weight="700">{html.escape(big)}</text>'
            f'<text x="{x + 20}" y="158" fill="#cbd5e1" font-size="11">{html.escape(sub)}</text>'
        )

    c1_col = "#4ade80" if all_st["net_u"] >= 0 else "#f87171"
    c2_col = "#38bdf8" if strict_st["net_u"] >= 0 else "#f87171"
    c3_col = "#fbbf24" if post12_st["net_u"] >= 0 else "#f87171"

    cards_svg = (
        _kpi_card(
            32,
            "全部馬會實戰總計（平注 1u）",
            f'{_fmt_u(all_st["net_u"])} ({all_st["win_rate"]:.1f}%)',
            f'{all_st["wins"]}贏 · {all_st["pushes"]}走 · {all_st["losses"]}輸 ｜ ROI {all_st["roi"]:+.1f}%',
            c1_col,
        )
        + _kpi_card(
            298,
            "零無謂風險新標準（12/11 起）",
            f'{_fmt_u(strict_st["net_u"])} ({strict_st["win_rate"]:.1f}%)',
            f'{strict_st["wins"]}贏 · {strict_st["pushes"]}走 · {strict_st["losses"]}輸 ｜ ROI {strict_st["roi"]:+.1f}%',
            c2_col,
        )
        + _kpi_card(
            564,
            "傷停紅線鎖死後（12/12 起）",
            f'{_fmt_u(post12_st["net_u"])} ({post12_st["win_rate"]:.1f}%)',
            f'{post12_st["wins"]}贏 · {post12_st["pushes"]}走 · {post12_st["losses"]}輸 ｜ ROI {post12_st["roi"]:+.1f}%',
            c3_col,
        )
        + (
            '<rect x="830" y="86" width="258" height="84" rx="12" fill="#1e293b" stroke="#334155" stroke-width="1"/>'
            '<text x="846" y="106" fill="#94a3b8" font-size="11.5" font-weight="600">最近 5 場實戰走勢（左舊 → 右新）</text>'
            + "".join(l5_pills)
        )
    )

    pos_clip_h = max(0.0, zero_y - ly0)
    neg_clip_h = max(0.0, (ly0 + lh) - zero_y)

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans TC', 'PingFang HK', sans-serif">
  <defs>
    <linearGradient id="bgGrad" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#0b1120"/>
      <stop offset="100%" stop-color="#0f172a"/>
    </linearGradient>
    <linearGradient id="areaPosGrad" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#22c55e" stop-opacity="0.32"/>
      <stop offset="100%" stop-color="#22c55e" stop-opacity="0.03"/>
    </linearGradient>
    <linearGradient id="areaNegGrad" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#ef4444" stop-opacity="0.04"/>
      <stop offset="100%" stop-color="#ef4444" stop-opacity="0.28"/>
    </linearGradient>
    <clipPath id="clipPos">
      <rect x="{lx0}" y="{ly0}" width="{lw}" height="{pos_clip_h:.1f}"/>
    </clipPath>
    <clipPath id="clipNeg">
      <rect x="{lx0}" y="{zero_y:.1f}" width="{lw}" height="{neg_clip_h:.1f}"/>
    </clipPath>
  </defs>

  <rect width="{W}" height="{H}" rx="16" fill="url(#bgGrad)"/>

  <!-- 頂部標題 -->
  <text x="32" y="40" fill="#f8fafc" font-size="22" font-weight="700">📊 Argon Football v2.9 實戰戰績與累積盈虧走勢圖</text>
  <text x="32" y="64" fill="#94a3b8" font-size="12.5">100% 實事求是全紀錄（含全部輸單與射門過程驗屍｜完場自動刷新）</text>
  <text x="{W - 32}" y="42" fill="#64748b" font-size="12" text-anchor="end">更新：{html.escape(updated_hkt)}</text>

  <!-- 4 張 KPI 摘要卡 -->
  {cards_svg}

  <!-- 左側主面板：累積盈虧曲線 -->
  <rect x="32" y="190" width="688" height="384" rx="12" fill="#111827" stroke="#1e293b" stroke-width="1"/>
  <text x="52" y="216" fill="#e2e8f0" font-size="14" font-weight="700">📈 累積淨盈虧走勢曲線（Cumulative P&amp;L · 平注 1u）</text>
  {"".join(grid_lines)}
  {milestone_svg}
  <polygon points="{area_coords}" fill="url(#areaPosGrad)" clip-path="url(#clipPos)"/>
  <polygon points="{area_coords}" fill="url(#areaNegGrad)" clip-path="url(#clipNeg)"/>
  <polyline fill="none" stroke="#38bdf8" stroke-width="2.8" stroke-linejoin="round" stroke-linecap="round" points="{poly_coords}"/>
  {"".join(dot_svgs)}
  {end_label_svg}
  {"".join(x_labels)}
  <text x="{lx0 + lw / 2:.1f}" y="{ly0 + lh + 38}" fill="#64748b" font-size="11" text-anchor="middle">累計實戰場次序號（綠點＝贏／贏半｜灰點＝走盤｜紅點＝輸）</text>

  <!-- 右側面板：每日盈虧柱狀圖 + 勝率對比 -->
  <rect x="734" y="190" width="354" height="384" rx="12" fill="#111827" stroke="#1e293b" stroke-width="1"/>
  <text x="750" y="216" fill="#e2e8f0" font-size="14" font-weight="700">📅 每日淨盈虧分佈（Daily P&amp;L）</text>
  {"".join(bar_svgs)}
  <line x1="750" y1="428" x2="1072" y2="428" stroke="#1e293b" stroke-width="1"/>
  {bars_compare}
  <text x="750" y="556" fill="#64748b" font-size="10.5">註：按馬會 90 分鐘法定時間結算，含贏半/走盤/輸半換算。</text>
</svg>
'''
    return svg


def generate_results_artifacts(
    ledger_path: Path = LEDGER_PATH,
    svg_path: Path = CHART_SVG_PATH,
    md_path: Path = RESULTS_MD_PATH,
) -> dict[str, Any]:
    """讀取最新核銷帳本，自動生成 docs/results_chart.svg 與 docs/results.md。"""
    rows = load_ledger(ledger_path)
    now_hkt = datetime.now(timezone.utc).astimezone(HKT).strftime("%Y-%m-%d %H:%M HKT")
    all_st = compute_stats(rows)
    strict_rows = [r for r in rows if r.get("era") != "legacy_v26"]
    strict_st = compute_stats(strict_rows)
    post12_rows = [r for r in strict_rows if _row_iso_date(r) >= "2026-12-12"]
    post12_st = compute_stats(post12_rows)

    svg_content = render_results_svg(rows, now_hkt)
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    svg_path.write_text(svg_content, encoding="utf-8")

    md_lines = [
        "# 📊 Argon Football v2.9 實戰勝率與盈虧全紀錄",
        f"- 最後更新：`{now_hkt}`（每次完場自動核銷並重新繪製圖表，零隱瞞輸單）",
        "- 👉 返回查看今日最新心水與排雷看板：[autopilot_latest.md](./autopilot_latest.md) ｜ 全場原始數據：[daily_raw_packet.md](./daily_raw_packet.md)",
        "",
        "![Argon 實戰盈虧與勝率走勢圖](./results_chart.svg)",
        "",
        "## 📈 分階段核心戰績總覽（平注 1u）",
        "| 階段 | 總場數 | 贏（含贏半） | 走盤 | 輸（含輸半） | 去走盤勝率 | 累積淨盈虧 | ROI |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| **全部馬會實戰總計（12/10 起）** | {all_st['total']} | {all_st['wins']} | {all_st['pushes']} | {all_st['losses']} | **{all_st['win_rate']:.1f}%** | **{_fmt_u(all_st['net_u'])}** | **{all_st['roi']:+.1f}%** |",
        f"| **⚡ 啟用「零無謂風險」新標準（12/11 起）** | {strict_st['total']} | {strict_st['wins']} | {strict_st['pushes']} | {strict_st['losses']} | **{strict_st['win_rate']:.1f}%** | **{_fmt_u(strict_st['net_u'])}** | **{strict_st['roi']:+.1f}%** |",
        f"| **🛡️ 鎖死「傷停紅線＋棄作客深盤」（12/12 起）** | {post12_st['total']} | {post12_st['wins']} | {post12_st['pushes']} | {post12_st['losses']} | **{post12_st['win_rate']:.1f}%** | **{_fmt_u(post12_st['net_u'])}** | **{post12_st['roi']:+.1f}%** |",
        "",
        "## 🧾 完整逐場核銷帳本（最新排最前）",
        "| # | 日期 (HKT) | 聯賽 | 對賽 | 推介盤口 @ 賠率 | 比數 | 結算與盈虧 | 誠實過程驗屍與檢討 |",
        "| :---: | :---: | :---: | --- | --- | :---: | :---: | --- |",
    ]
    for idx in range(len(rows), 0, -1):
        r = rows[idx - 1]
        lg_disp = r.get("league_zh") or r.get("league") or "-"
        odds_v = float(r.get("final_odds") or 0.0)
        pnl_v = float(r.get("pnl_u") or 0.0)
        audit = str(r.get("process_audit") or "-").replace("|", "｜")
        md_lines.append(
            f"| {idx} | `{r.get('ko_hkt', _row_date_label(r))}` | {lg_disp} | {r.get('match','-')} | "
            f"{r.get('pick','-')} `@ {odds_v:.2f}` | `{r.get('score','-')}` | "
            f"**{r.get('result','-')} ({pnl_v:+.2f}u)** | {audit} |"
        )

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {
        "total": all_st["total"],
        "all_stats": all_st,
        "strict_stats": strict_st,
        "post12_stats": post12_st,
        "svg_path": str(svg_path),
        "md_path": str(md_path),
    }
