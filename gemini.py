import json
import os
import urllib.request

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


def get_gemini_url(model=None):
    chosen = (model or os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip()
    return f"https://generativelanguage.googleapis.com/v1beta/models/{chosen}:generateContent"


def ask_gemini(prompt, model=None):
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0, "responseMimeType": "application/json"},
    }
    req = urllib.request.Request(
        get_gemini_url(model=model),
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": os.environ["GEMINI_API_KEY"],
        },
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read())
    candidates = data.get("candidates") or []
    if not candidates:
        return '{"items": []}'
    parts = (candidates[0].get("content") or {}).get("parts") or []
    return parts[0].get("text", '{"items": []}') if parts else '{"items": []}'
