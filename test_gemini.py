import json
import os
import urllib.request

URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent"

body = {"contents": [{"parts": [{"text": "只回一个字：好"}]}]}
req = urllib.request.Request(
    URL,
    data=json.dumps(body).encode("utf-8"),
    headers={
        "Content-Type": "application/json",
        "x-goog-api-key": os.environ["GEMINI_API_KEY"],
    },
)
with urllib.request.urlopen(req, timeout=30) as resp:
    data = json.loads(resp.read())
print(data["candidates"][0]["content"]["parts"][0]["text"])