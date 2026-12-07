"""Argon 純足球情報與賽果預測引擎 v2（歐洲五大聯賽・100% 獨立於莊家賠率）。

設計鐵律：
1. 預測階段 100% 唔讀取、唔依賴任何莊家賠率或外圍盤口。
2. 全部戰力評分、球員影響、體能賽程、戰術相剋及自我進化均由真實球賽數據驅動。
3. 僅當用戶主動要求對比派彩時，方經由 `hkjc_overlay.py` 將已鎖定之獨立預測機率與馬會實盤比較。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT_DIR / "config"
DATA_DIR = ROOT_DIR / "data"
CACHE_DIR = DATA_DIR / "cache"
REPORTS_DIR = ROOT_DIR / "reports"

LEAGUES_CONFIG_PATH = CONFIG_DIR / "leagues.json"
MODEL_PARAMS_PATH = CONFIG_DIR / "model_params.json"
PREDICTIONS_LEDGER_PATH = DATA_DIR / "predictions_ledger.jsonl"

FORBIDDEN_HYPE_WORDS = (
    "必中",
    "穩膽",
    "皇牌",
    "包贏",
    "鐵膽",
    "十拿九穩",
    "必過",
    "重心爆賺",
)


def load_leagues_config(path: Path = LEAGUES_CONFIG_PATH) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_model_params(path: Path = MODEL_PARAMS_PATH) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save_model_params(params: dict[str, Any], path: Path = MODEL_PARAMS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(params, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
