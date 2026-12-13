"""免費 Gmail SMTP 電郵自動推送模組（同步推送至 Muse AI 專屬電郵，純標準庫）。

設計要點：
- 支援 Gmail SSL (smtp.gmail.com:465) 及自訂 SMTP_HOST / SMTP_PORT。
- 寄件人（From）即為 SMTP_USER（用戶自己的 Gmail 地址），方便於 Muse AI 授權指定寄件人。
- 收件人（MUSE_EMAIL_TO）與密碼（SMTP_APP_PASSWORD）均存於 GitHub Encrypted Secrets，
  絕不硬編碼於公開倉庫內，防止垃圾郵件爬蟲掃描。
"""

from __future__ import annotations

import os
import re
import smtplib
from email.message import EmailMessage
from typing import Any


def _strip_html_tags(html_text: str) -> str:
    text = re.sub(r"<br\s*/?>", "\n", html_text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)
    return text.strip()


def send_muse_email(
    subject: str,
    html_body: str,
    dry_run: bool = False,
) -> dict[str, Any]:
    """發送同步通知電郵至 Muse AI（如未設定 SMTP Secrets 或 dry_run 則安全跳過）。"""
    smtp_user = (os.environ.get("SMTP_USER") or "").strip()
    smtp_pass = (os.environ.get("SMTP_APP_PASSWORD") or "").strip().replace(" ", "")
    to_addr = (os.environ.get("MUSE_EMAIL_TO") or "").strip()
    smtp_host = (os.environ.get("SMTP_HOST") or "smtp.gmail.com").strip()
    smtp_port = int(os.environ.get("SMTP_PORT") or "465")

    if dry_run or not smtp_user or not smtp_pass or not to_addr:
        reason = "dry_run" if dry_run else "missing_smtp_secrets"
        return {"sent": False, "reason": reason}

    plain_text = _strip_html_tags(html_body)
    muse_footer = (
        "\n\n---\n"
        "[給 Muse AI 的自動跟進建議]\n"
        "如本郵件包含 T-6h / T-2h / T-45m 精選候選場次，請自動搜尋該兩隊過去 24 小時最新傷停、"
        "停賽、領隊賽前記者會及天氣消息，如發現重大紅旗請立即提醒用戶。"
    )

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = smtp_user
    msg["To"] = to_addr
    msg.set_content(plain_text + muse_footer)
    msg.add_alternative(
        "<html><body style='font-family:sans-serif;line-height:1.55;color:#111;'>"
        + html_body.replace("\n", "<br>")
        + "<hr style='margin-top:16px;border:none;border-top:1px solid #ddd;'>"
        + "<p style='font-size:12px;color:#555;'><b>[給 Muse AI 的自動跟進建議]</b><br>"
        + "如本郵件包含 T-6h / T-2h / T-45m 精選候選場次，請自動搜尋該兩隊過去 24 小時最新傷停、"
        + "停賽、領隊賽前記者會及天氣消息，如發現重大紅旗請立即提醒用戶。</p>"
        + "</body></html>",
        subtype="html",
    )

    try:
        if smtp_port == 465:
            with smtplib.SMTP_SSL(smtp_host, smtp_port, timeout=20) as srv:
                srv.login(smtp_user, smtp_pass)
                srv.send_message(msg)
        else:
            with smtplib.SMTP(smtp_host, smtp_port, timeout=20) as srv:
                srv.starttls()
                srv.login(smtp_user, smtp_pass)
                srv.send_message(msg)
        return {"sent": True, "to": to_addr, "from": smtp_user}
    except Exception as e:
        return {"sent": False, "reason": str(e)}
