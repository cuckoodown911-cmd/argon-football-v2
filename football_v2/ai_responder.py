"""24/7 自由問答與即時情報 AI 回覆引擎（Gemini API ＋ Google Search 實時搜尋）。

設計原則：
1. 全程純 Python 標準庫（`urllib.request`），零外部套件依賴，直接喺 GitHub Actions 雲端穩定運行。
2. 結合我哋自家 100% 獨立於莊家賠率嘅純足球數學模型輸出（若屬 25 個結構化聯賽，先跑數學模型再把精準數據交由 AI 解讀），並啟用 Google Search 實時搜尋處理冷門聯賽（如泰超、韓職、港超）與突發新聞／正選／傷停。
3. 強制 100% 香港書面粵語回覆，嚴格執行零誇大禁詞過濾（禁用「必中／穩膽／皇牌／包贏／鐵膽／十拿九穩／必過／重心爆賺」）。
4. 若尚未於 GitHub Secrets 設定 `GEMINI_API_KEY`，安全回傳 None 讓系統平順退回純數學模式，絕不崩潰。
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

from football_v2 import FORBIDDEN_HYPE_WORDS

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"

SYSTEM_INSTRUCTION_ZH = """你是「Argon 純足球情報與賽果預測引擎 v2」嘅專屬足球情報分析員。

你必須嚴格遵守以下鐵律：
1. 全程只使用自然、精準嘅香港書面粵語（繁體中文）回覆。
2. 絕對禁止出現任何誇大或誘導字眼：必中、穩膽、皇牌、包贏、鐵膽、十拿九穩、必過、重心爆賺。
3. 堅持「先講球賽本身、唔靠莊家賠率估波」原則：先用實時搜尋核實球隊近況、積分、主客表現、傷停正選、體能賽程、戰術風格同對賽往績，做出獨立純足球判斷；只有當用戶主動問到馬會盤口或賠率（例如「點解馬會開 -0.5？」）時，先由莊家定價邏輯同獨立機率期望值角度客觀解釋。
4. 嚴格防賽果污染：若用戶問一場已經完場嘅比賽，必須明確標記「此場已完場，屬賽後覆盤而非賽前預測」。
5. 如果系統同時提供了自家純足球數學模型嘅計算結果（預期入球 λ、主/和/客機率、頭5大波膽、讓球公平線），必須直接引用並重點解讀，不可胡亂篡改數字。
6. 回覆保持結構清晰、重點鮮明（使用 Markdown 小標題同清單），避免空泛廢話。"""


def sanitize_hype_words(text: str) -> str:
    cleaned = text
    for w in FORBIDDEN_HYPE_WORDS:
        cleaned = cleaned.replace(w, "高關注")
    return cleaned


def is_ai_configured() -> bool:
    return bool(os.environ.get("GEMINI_API_KEY", "").strip())


def ask_gemini_with_search(
    user_question: str,
    model_context_md: str = "",
    conversation_history: list[dict[str, str]] | None = None,
    api_key: str | None = None,
    model_name: str | None = None,
    timeout: int = 45,
) -> tuple[str | None, str | None]:
    """呼叫 Gemini REST API（附帶 Google Search 實時搜尋）回答任何自由足球問題。

    回傳 `(reply_markdown, error_message)`。
    """
    key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    if not key:
        return (None, "未設定 GEMINI_API_KEY")

    mdl = (model_name or os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)).strip()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent?key={key}"

    contents: list[dict[str, Any]] = []
    if conversation_history:
        for turn in conversation_history[-8:]:
            role = "model" if turn.get("role") == "model" else "user"
            txt = str(turn.get("text", "")).strip()
            if txt:
                contents.append({"role": role, "parts": [{"text": txt}]})

    prompt_parts = []
    if model_context_md.strip():
        prompt_parts.append(
            "【以下係 Argon v2 純足球數學模型剛計算出嚟嘅獨立數據，請以此為準解讀】：\n"
            + model_context_md.strip()
        )
    prompt_parts.append("【用戶今次提問／請求】：\n" + user_question.strip())

    contents.append({"role": "user", "parts": [{"text": "\n\n".join(prompt_parts)}]})

    payload: dict[str, Any] = {
        "system_instruction": {"parts": [{"text": SYSTEM_INSTRUCTION_ZH}]},
        "contents": contents,
        "tools": [{"google_search": {}}],
        "generationConfig": {
            "temperature": 0.4,
            "maxOutputTokens": 1800,
        },
    }

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        return (None, f"Gemini API HTTP {exc.code}: {detail}")
    except Exception as exc:
        return (None, f"Gemini API 連線失敗：{type(exc).__name__}: {exc}")

    candidates = data.get("candidates") or []
    if not candidates:
        return (None, "Gemini API 未回傳候選內容")

    parts = candidates[0].get("content", {}).get("parts") or []
    texts = [str(p.get("text", "")) for p in parts if p.get("text")]
    answer = "\n".join(texts).strip()
    if not answer:
        return (None, "Gemini API 回覆內容為空")

    # 抽取 Google Search Grounding 來源連結（透明標註情報出處）
    grounding = candidates[0].get("groundingMetadata") or {}
    chunks = grounding.get("groundingChunks") or []
    sources: list[str] = []
    seen_urls: set[str] = set()
    for ch in chunks:
        web = ch.get("web") or {}
        u = str(web.get("uri", "")).strip()
        t = str(web.get("title", "")).strip() or u
        if u and u not in seen_urls:
            seen_urls.add(u)
            sources.append(f"[{t}]({u})")
        if len(sources) >= 4:
            break

    answer = sanitize_hype_words(answer)
    if sources:
        answer += "\n\n---\n**即時核實情報參考來源**：" + " ｜ ".join(sources)

    return (answer, None)
