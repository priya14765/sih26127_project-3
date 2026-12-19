"""
integrations/notify_api.py

API #2: Telegram Bot API -- sends an instant alert when a traffic reviewer
CONFIRMS an AI-flagged violation. Free, takes about 2 minutes to set up,
no paid account needed.

WHY THIS MATTERS FOR THE PROJECT:
  Right now, confirming a violation on the Fines dashboard just updates its
  status in the database -- nothing actually happens. This closes that
  loop: the moment a human reviewer clicks "Confirm", the traffic
  authority's Telegram channel/group gets an instant message with the
  vehicle, route, and measured speed -- exactly the kind of "last mile"
  notification a real enforcement system needs (before a real e-challan or
  SMS-to-owner integration takes over).

MOCK MODE (default, no setup required):
  If TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID aren't set, this module doesn't
  fail or block anything -- it just prints the alert to the console/log
  instead of sending it, so the Confirm button still works immediately
  with zero configuration for a demo.

TO USE THE REAL API (free, ~2 minutes):
  1. Message @BotFather on Telegram -> /newbot -> follow prompts -> get a
     bot token like "123456:ABC-DEF1234ghIkl-zyx57W2v1u123ew11".
  2. Add your bot to a group/channel (or DM it directly), send it any
     message, then visit:
       https://api.telegram.org/bot<TOKEN>/getUpdates
     to find your chat_id in the response.
  3. Set both as environment variables before running the app:
       export TELEGRAM_BOT_TOKEN="123456:ABC-DEF..."
       export TELEGRAM_CHAT_ID="-100123456789"
  4. That's it -- no code changes needed. Real alerts start flowing
     automatically; MOCK MODE is used otherwise.
"""

import os
import requests

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")
REQUEST_TIMEOUT_SEC = 4


def _mock_mode_active():
    return not (TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID)


def send_violation_alert(violation: dict) -> bool:
    """
    Sends (or mock-logs) an alert for a CONFIRMED violation.
    `violation` is one record as returned by violations.list_violations().
    Returns True if a real message was sent, False if running in mock mode
    or the send failed (never raises -- a notification failure should
    never break the review workflow).
    """
    message = (
        f"\U0001F6A8 Traffic Violation Confirmed\n"
        f"Vehicle: #{violation['vehicle_id']} ({violation['plate_text']})\n"
        f"Type: {violation['violation_type']}\n"
        f"Route: {violation['origin_camera']} \u2192 {violation['dest_camera']}\n"
        f"Speed: {violation['measured_speed_kmph']} km/h "
        f"(limit {violation['speed_limit_kmph']} km/h)\n"
        f"Date: {violation['violation_date']}"
    )

    if _mock_mode_active():
        print(f"[notify_api] MOCK MODE (no Telegram credentials set) -- would send:\n{message}\n")
        return False

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    try:
        resp = requests.post(
            url, json={"chat_id": TELEGRAM_CHAT_ID, "text": message}, timeout=REQUEST_TIMEOUT_SEC
        )
        resp.raise_for_status()
        return True
    except requests.RequestException as e:
        print(f"[notify_api] Telegram send failed ({e}) -- continuing without blocking the app.")
        return False
