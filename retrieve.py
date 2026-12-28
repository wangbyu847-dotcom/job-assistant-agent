import json
import os
import re

VALID_LEVELS = ("做过", "只用过一下")

# 精确同义词组：每组第 1 个词同时作为后续去重的标准名
BASE_SYNONYM_GROUPS = [
    ["大语言模型", "大模型", "LLM"],
    ["算法", "协同过滤"],
    ["代码仓库", "开源", "开源项目", "GitHub"],
    ["Agent", "AI Agent", "智能体"],
]

# 方案 4-A+ 白名单（严格 6 组中英/严格等价同义词，不把词表里的宽泛主题归类组当打分同义词）
WHITELIST_SYNONYM_GROUPS = [
    ["代码评审", "代码审查", "Code Review"],
    ["问题排查", "排查问题", "问题定位", "定位问题", "故障排查", "Debug", "Troubleshooting"],
    ["Plugin", "Plugins", "插件"],
    ["工具调用", "函数调用", "Function Calling", "Tool Calling", "Tool Use"],
    ["自动化工具", "自动化脚本"],
    ["Harness", "Agent Harness"],
]

SYNONYM_GROUPS = BASE_SYNONYM_GROUPS + WHITELIST_SYNONYM_GROUPS

SKILL_PATTERN = re.compile(r"^(.*?)\s*[（(]([^（）()]+)[）)]\s*$")
ASCII_TOKEN_CHAR = r"[A-Za-z0-9_+#.]"


def normalize_term(term):
    return re.sub(r"\s+", " ", str(term or "").strip()).lower()


def load_cards(path="cards.json"):
    if not os.path.isabs(path) and not os.path.exists(path):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        candidate = os.path.join(base_dir, path)
        if os.path.exists(candidate):
            path = candidate
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)


def parse_skill(raw_skill):
    text = str(raw_skill or "").strip()
    match = SKILL_PATTERN.match(text)
    if match:
        name = match.group(1).strip()
        level = match.group(2).strip()
        if level in VALID_LEVELS:
            return {"name": name, "level": level, "labeled": True, "raw": text}
        # 括号里不是规定两档，按未标档处理
        return {"name": name or text, "level": "只用过一下", "labeled": False, "raw": text}
    return {"name": text, "level": "只用过一下", "labeled": False, "raw": text}


def canonical_name(keyword):
    norm = normalize_term(keyword)
    for group in SYNONYM_GROUPS:
        if any(normalize_term(w) == norm for w in group):
            return group[0]
    return str(keyword or "").strip()


def expand_keywords(keyword):
    """按精确词项展开同义词，避免 Git 误扩到 GitHub、大模型API 误扩到 大模型。"""
    kw = str(keyword or "").strip()
    norm = normalize_term(kw)
    words = [kw]
    seen = {norm}
    for group in SYNONYM_GROUPS:
        if any(normalize_term(w) == norm for w in group):
            for w in group:
                wn = normalize_term(w)
                if wn not in seen:
                    words.append(w)
                    seen.add(wn)
    return words


def token_in_text(word, text):
    """边界安全匹配：ASCII 英文词加词边界，防止 Git 命中 GitHub、Java 命中 JavaScript。"""
    w = str(word or "").strip()
    if not w:
        return False
    escaped = re.escape(w)
    prefix = f"(?<!{ASCII_TOKEN_CHAR})" if re.match(ASCII_TOKEN_CHAR, w[0]) else ""
    suffix = f"(?!{ASCII_TOKEN_CHAR})" if re.match(ASCII_TOKEN_CHAR, w[-1]) else ""
    return re.search(prefix + escaped + suffix, str(text or ""), re.IGNORECASE) is not None


def match_skills(keyword, cards):
    """仅检索经历卡的 skills 技能栏，严格按精确词项+同义词表匹配。"""
    target_norms = {normalize_term(w) for w in expand_keywords(keyword)}
    hits = []
    for card in cards:
        for raw_skill in card.get("skills", []):
            parsed = parse_skill(raw_skill)
            if normalize_term(parsed["name"]) in target_norms:
                hits.append({
                    "card_id": card["id"],
                    "card_title": card.get("title", ""),
                    "skill_name": parsed["name"],
                    "level": parsed["level"],
                    "labeled": parsed["labeled"],
                    "raw": parsed["raw"],
                })
    return hits


def search(keyword, cards):
    """供旧模型判断模式或正文线索检索使用：搜标题、技能、正文，并做好英文词边界防护。"""
    words = expand_keywords(keyword)
    hits = []
    for card in cards:
        text = " ".join([
            card.get("title", ""),
            " ".join(card.get("skills", [])),
            card.get("text", ""),
        ])
        if any(token_in_text(w, text) for w in words):
            hits.append(card["id"])
    return hits


if __name__ == "__main__":
    cards = load_cards()
    for word in ["Flask", "linux", "RAG", "Git", "Java"]:
        print(word, "→ 技能栏命中:", [h["card_id"] for h in match_skills(word, cards)], "全文命中:", search(word, cards))
