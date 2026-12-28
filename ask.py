import json
import os
import urllib.parse
import urllib.request

# 锁死本机 Ollama 地址，确保经历卡与 Agent 对话绝不发往任何外部服务
URL = "http://localhost:11434/api/generate"
ALLOWED_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}

# 可通过环境变量切换模型，方便后续换模型做对比
MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5-coder:7b")
AGENT_MODEL = os.environ.get("AGENT_MODEL", MODEL)


def get_agent_model(override=None):
    if override and str(override).strip():
        return str(override).strip()
    return os.environ.get("AGENT_MODEL") or os.environ.get("OLLAMA_MODEL") or MODEL


def _ensure_local_url(url):
    parsed = urllib.parse.urlparse(url)
    if parsed.hostname not in ALLOWED_LOCAL_HOSTS:
        raise ValueError(f"安全限制：本地模型地址只能为本机回环地址，拒绝访问 {url}")


def ask(prompt, as_json=False, model=None, temperature=0, num_predict=1500, timeout=300):
    _ensure_local_url(URL)
    chosen_model = model or os.environ.get("OLLAMA_MODEL") or MODEL
    payload = {
        "model": chosen_model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature, "seed": 42, "num_predict": num_predict},
    }
    if as_json:
        payload["format"] = "json"
    body = json.dumps(payload)
    req = urllib.request.Request(
        URL,
        data=body.encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())["response"]


if __name__ == "__main__":
    print(f"当前默认模型：{MODEL}，Agent 模型：{get_agent_model()}")
    print(ask("用一句话介绍你自己"))
