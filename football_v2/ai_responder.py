"""24/7 自由問答與即時情報 AI 回覆引擎（香港免 VPN 多供應商支援 ＋ 免金鑰實時網頁搜尋）。

自動支援順序（純 Python 標準庫，零外部依賴）：
1. `AI_API_KEY`（香港 100% 免 VPN 直連推薦）：
   - 自動識別前綴，零額外設定：
     - `sk-or-...` -> OpenRouter（免信用卡免費額度，香港直連）
     - `gsk_...` -> Groq（免費高速，香港直連）
     - `sk-...` -> DeepSeek 官方（香港直連、粵語極佳）
   - 亦可選配環境變數 `AI_BASE_URL` 與 `AI_MODEL` 自訂任何 OpenAI 相容端點（如 Qwen／矽基流動／OpenAI）。
2. `GEMINI_API_KEY`（Google Gemini REST API 附內建 Google Search Grounding）。
3. `GITHUB_TOKEN`（GitHub Actions 內建免費 GitHub Models 回退，無需額外金鑰）。

凡使用 OpenAI 相容模型（OpenRouter / DeepSeek / Groq / GitHub Models），系統會自動先經由免費
Bing RSS 實時搜尋抓取最新賽績、傷停、正選與冷門聯賽（如泰超、韓職、港超）情報，連同我哋自家
25 聯賽純足球數學模型結果一併餵入 AI，杜絕胡亂編造！
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any

from football_v2 import FORBIDDEN_HYPE_WORDS

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"

SYSTEM_INSTRUCTION_ZH = """你是「Argon 純足球情報與賽果預測引擎 v2」嘅專屬足球情報分析員。

你必須嚴格遵守以下鐵律：
1. 全程只使用自然、精準嘅香港書面粵語（繁體中文）回覆。
2. 絕對禁止出現任何誇大或誘導字眼：必中、穩膽、皇牌、包贏、鐵膽、十拿九穩、必過、重心爆賺。
3. 堅持「先講球賽本身、唔靠莊家賠率估波」原則：先結合實時搜尋情報核實球隊近況、積分、主客表現、傷停正選、體能賽程、戰術風格同對賽往績，做出獨立純足球判斷；只有當用戶主動問到馬會盤口或賠率（例如「點解馬會開 -0.5？」）時，先由莊家定價邏輯同獨立機率期望值角度客觀解釋。
4. 嚴格防賽果污染：若實時搜尋顯示比賽已經完場，必須明確標記「此場已完場，屬賽後覆盤而非賽前預測」。
5. 如果系統同時提供了自家純足球數學模型嘅計算結果（預期入球 λ、主/和/客機率、頭5大波膽、讓球公平線），必須直接引用並重點解讀，不可胡亂篡改數字。
6. 回覆保持結構清晰、重點鮮明（使用 Markdown 小標題同清單），避免空泛廢話。"""


def sanitize_hype_words(text: str) -> str:
    cleaned = text
    for w in FORBIDDEN_HYPE_WORDS:
        cleaned = cleaned.replace(w, "高關注")
    return cleaned


def search_live_web_bing_rss(query: str, max_results: int = 6, timeout: int = 8) -> list[dict[str, str]]:
    """免金鑰實時網頁搜尋（Bing RSS XML），供雲端 AI 抓取最新傷停、正選與冷門聯賽情報。"""
    q = urllib.parse.quote(query.strip())
    url = f"https://www.bing.com/search?q={q}&format=rss"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            xml_bytes = resp.read()
        root = ET.fromstring(xml_bytes)
    except Exception:
        return []

    results: list[dict[str, str]] = []
    for item in root.findall(".//item")[:max_results]:
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        desc = (item.findtext("description") or "").strip()
        if title and link:
            results.append({"title": title, "url": link, "snippet": desc})
    return results


def _detect_openai_compat_provider() -> tuple[str, str, str, str] | None:
    """自動偵測香港免 VPN 可用之 OpenAI 相容端點，回傳 (provider_name, url, api_key, model)。"""
    key = os.environ.get("AI_API_KEY", "").strip()
    custom_url = os.environ.get("AI_BASE_URL", "").strip()
    custom_model = os.environ.get("AI_MODEL", "").strip()

    if key:
        if custom_url:
            url = custom_url.rstrip("/")
            if not url.endswith("/chat/completions"):
                url += "/chat/completions"
            return ("Custom-AI", url, key, custom_model or "deepseek-chat")
        if key.startswith("sk-or-"):
            return (
                "OpenRouter",
                "https://openrouter.ai/api/v1/chat/completions",
                key,
                custom_model or "openrouter/free",
            )
        if key.startswith("gsk_"):
            return (
                "Groq",
                "https://api.groq.com/openai/v1/chat/completions",
                key,
                custom_model or "llama-3.3-70b-versatile",
            )
        # 預設 sk- 視為 DeepSeek 官方（香港 100% 免 VPN 直連）
        return (
            "DeepSeek",
            "https://api.deepseek.com/chat/completions",
            key,
            custom_model or "deepseek-chat",
        )

    gh_tok = os.environ.get("GITHUB_MODELS_TOKEN", "").strip() or os.environ.get("GITHUB_TOKEN", "").strip()
    if gh_tok and os.environ.get("ENABLE_GITHUB_MODELS", "1") == "1":
        return (
            "GitHub-Models",
            "https://models.github.ai/inference/chat/completions",
            gh_tok,
            custom_model or "openai/gpt-4.1-mini",
        )
    return None


def is_ai_configured() -> bool:
    return bool(
        os.environ.get("AI_API_KEY", "").strip()
        or os.environ.get("GEMINI_API_KEY", "").strip()
        or (os.environ.get("GITHUB_TOKEN", "").strip() and os.environ.get("ENABLE_GITHUB_MODELS", "1") == "1")
    )


def _call_openai_compat(
    provider: str,
    url: str,
    api_key: str,
    model_name: str,
    user_question: str,
    model_context_md: str = "",
    conversation_history: list[dict[str, str]] | None = None,
    timeout: int = 45,
) -> tuple[str | None, str | None]:
    # 先進行免金鑰實時網頁搜尋，確保 AI 掌握最新賽績／傷停／冷門聯賽事實
    search_hits = search_live_web_bing_rss(f"{user_question[:120]} football 2026", max_results=6)
    web_ctx = ""
    sources: list[str] = []
    if search_hits:
        lines = []
        for idx, h in enumerate(search_hits, start=1):
            lines.append(f"{idx}. {h['title']} — {h['snippet']}")
            if len(sources) < 4:
                sources.append(f"[{h['title'][:36]}]({h['url']})")
        web_ctx = "【實時網頁搜尋最新情報（僅供事實參考）】：\n" + "\n".join(lines)

    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_INSTRUCTION_ZH}]
    if conversation_history:
        for turn in conversation_history[-8:]:
            role = "assistant" if turn.get("role") in ("model", "assistant") else "user"
            txt = str(turn.get("text", "")).strip()
            if txt:
                messages.append({"role": role, "content": txt})

    parts = []
    if model_context_md.strip():
        parts.append("【Argon v2 純足球數學模型獨立計算結果】：\n" + model_context_md.strip())
    if web_ctx:
        parts.append(web_ctx)
    parts.append("【用戶今次提問／請求】：\n" + user_question.strip())
    messages.append({"role": "user", "content": "\n\n".join(parts)})

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        "User-Agent": "ArgonFootballV2/2.3",
    }
    if provider == "OpenRouter":
        headers["HTTP-Referer"] = "https://cuckoodown911-cmd.github.io/argon-football-v2/"
        headers["X-Title"] = "Argon Football Intelligence v2"
    elif provider == "GitHub-Models":
        headers["Accept"] = "application/vnd.github+json"
        headers["X-GitHub-Api-Version"] = "2022-11-28"

    payload = {
        "model": model_name,
        "messages": messages,
        "temperature": 0.4,
        "max_tokens": 1600,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:260]
        return (None, f"{provider} HTTP {exc.code}: {detail}")
    except Exception as exc:
        return (None, f"{provider} 連線失敗：{type(exc).__name__}: {exc}")

    choices = data.get("choices") or []
    if not choices:
        return (None, f"{provider} 未回傳回覆內容")
    answer = str(choices[0].get("message", {}).get("content", "")).strip()
    if not answer:
        return (None, f"{provider} 回覆內容為空")

    answer = sanitize_hype_words(answer)
    if sources:
        answer += "\n\n---\n**即時核實情報參考來源**：" + " ｜ ".join(sources)
    return (answer, None)


def _call_gemini_native(
    api_key: str,
    user_question: str,
    model_context_md: str = "",
    conversation_history: list[dict[str, str]] | None = None,
    model_name: str | None = None,
    timeout: int = 45,
) -> tuple[str | None, str | None]:
    mdl = (model_name or os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)).strip()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent?key={api_key}"

    contents: list[dict[str, Any]] = []
    if conversation_history:
        for turn in conversation_history[-8:]:
            role = "model" if turn.get("role") in ("model", "assistant") else "user"
            txt = str(turn.get("text", "")).strip()
            if txt:
                contents.append({"role": role, "parts": [{"text": txt}]})

    prompt_parts = []
    if model_context_md.strip():
        prompt_parts.append("【Argon v2 純足球數學模型獨立計算結果】：\n" + model_context_md.strip())
    prompt_parts.append("【用戶今次提問／請求】：\n" + user_question.strip())
    contents.append({"role": "user", "parts": [{"text": "\n\n".join(prompt_parts)}]})

    payload: dict[str, Any] = {
        "system_instruction": {"parts": [{"text": SYSTEM_INSTRUCTION_ZH}]},
        "contents": contents,
        "tools": [{"google_search": {}}],
        "generationConfig": {"temperature": 0.4, "maxOutputTokens": 1800},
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
        detail = exc.read().decode("utf-8", errors="replace")[:260]
        return (None, f"Gemini API HTTP {exc.code}: {detail}")
    except Exception as exc:
        return (None, f"Gemini API 連線失敗：{type(exc).__name__}: {exc}")

    candidates = data.get("candidates") or []
    if not candidates:
        return (None, "Gemini API 未回傳候選內容")
    parts = candidates[0].get("content", {}).get("parts") or []
    answer = "\n".join(str(p.get("text", "")) for p in parts if p.get("text")).strip()
    if not answer:
        return (None, "Gemini API 回覆內容為空")

    grounding = candidates[0].get("groundingMetadata") or {}
    sources: list[str] = []
    seen: set[str] = set()
    for ch in grounding.get("groundingChunks") or []:
        web = ch.get("web") or {}
        u = str(web.get("uri", "")).strip()
        t = str(web.get("title", "")).strip() or u
        if u and u not in seen:
            seen.add(u)
            sources.append(f"[{t}]({u})")
        if len(sources) >= 4:
            break

    answer = sanitize_hype_words(answer)
    if sources:
        answer += "\n\n---\n**即時核實情報參考來源**：" + " ｜ ".join(sources)
    return (answer, None)


def ask_gemini_with_search(
    user_question: str,
    model_context_md: str = "",
    conversation_history: list[dict[str, str]] | None = None,
    api_key: str | None = None,
    model_name: str | None = None,
    timeout: int = 45,
) -> tuple[str | None, str | None]:
    """統一 AI 自由問答入口：依序嘗試香港免 VPN 供應商（OpenRouter/DeepSeek/Groq）-> Gemini -> GitHub Models。"""
    errors: list[str] = []

    # 1. 若有 AI_API_KEY（OpenRouter / DeepSeek / Groq / 自訂 OpenAI 相容）優先使用
    if os.environ.get("AI_API_KEY", "").strip():
        prov = _detect_openai_compat_provider()
        if prov:
            ans, err = _call_openai_compat(*prov, user_question, model_context_md, conversation_history, timeout=timeout)
            if ans:
                return (ans, None)
            if err:
                errors.append(err)

    # 2. 若有 GEMINI_API_KEY
    g_key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    if g_key:
        ans, err = _call_gemini_native(g_key, user_question, model_context_md, conversation_history, model_name=model_name, timeout=timeout)
        if ans:
            return (ans, None)
        if err:
            errors.append(err)

    # 3. 嘗試免額外設定之 GitHub Models（若尚未在步驟 1 嘗試過）
    if not os.environ.get("AI_API_KEY", "").strip():
        prov = _detect_openai_compat_provider()
        if prov:
            ans, err = _call_openai_compat(*prov, user_question, model_context_md, conversation_history, timeout=timeout)
            if ans:
                return (ans, None)
            if err:
                errors.append(err)

    return (None, " ； ".join(errors) if errors else "未設定任何 AI API 金鑰（建議於 GitHub Secrets 新增免費香港免 VPN 嘅 AI_API_KEY，如 OpenRouter 或 DeepSeek）")
