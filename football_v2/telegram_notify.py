"""Telegram Bot 主動推送模組（純 Python 標準庫，支援超長分段及乾跑模式）。"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any


def _split_chunks(text: str, max_len: int = 3900) -> list[str]:
    if len(text) <= max_len:
        return [text]
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for line in text.splitlines(keepends=True):
        if cur_len + len(line) > max_len and cur:
            chunks.append("".join(cur).rstrip())
            cur = [line]
            cur_len = len(line)
        else:
            cur.append(line)
            cur_len += len(line)
    if cur:
        chunks.append("".join(cur).rstrip())
    return chunks


def send_telegram_message(
    text: str,
    parse_mode: str = "HTML",
    disable_preview: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """發送訊息到 Telegram；如未設定 Secrets 或 dry_run，安全跳過不崩潰。"""
    token = (os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (os.environ.get("TELEGRAM_CHAT_ID") or "").strip()

    if dry_run or not token or not chat_id:
        reason = "dry_run" if dry_run else "missing_telegram_secrets"
        return {"sent": False, "reason": reason, "chars": len(text)}

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    chunks = _split_chunks(text)
    sent_ids: list[int] = []
    for chunk in chunks:
        payload = json.dumps(
            {
                "chat_id": chat_id,
                "text": chunk,
                "parse_mode": parse_mode,
                "disable_web_page_preview": disable_preview,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                if body.get("ok"):
                    sent_ids.append(int((body.get("result") or {}).get("message_id", 0)))
                else:
                    return {"sent": False, "reason": f"telegram_api_error: {body}"}
        except urllib.error.HTTPError as e:
            err_txt = e.read().decode("utf-8", errors="ignore")[:300]
            return {"sent": False, "reason": f"http_{e.code}: {err_txt}"}
        except Exception as e:
            return {"sent": False, "reason": str(e)}

    return {"sent": True, "chunks": len(chunks), "message_ids": sent_ids}
