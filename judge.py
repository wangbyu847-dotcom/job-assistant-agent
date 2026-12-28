import json
import re

from ask import ask
from retrieve import expand_keywords, load_cards, match_skills, token_in_text

# 了解档触发词表（“理解”并入了解档）
BASIC_WORDS = ["了解", "理解", "知晓", "接触过"]

# 高阶排除词表：同分句内一旦命中，强制按实战档算，不被“了解/理解”误放宽
STRICT_WORDS = [
    "深入理解", "深刻理解", "透彻理解", "全面理解", "深入了解", "全面了解",
    "精通", "熟练", "熟悉", "掌握", "实战",
    "项目经验", "开发经验", "工作经验", "落地经验", "封装经验",
    "独立完成", "能够基于", "能够独立", "具备开发",
]

CLAUSE_SPLIT = re.compile(r"[，,；;。！？!?]+")

# 清理掉原有“调用过一次大模型不等于有Agent开发经验”的污染示例，仅保留通用判断标准
LLM_PROMPT = """你是严格的审核员，只根据下面给出的经历判断候选人是否满足要求，不许补充经历里没有的内容。
判断标准：
对上：经历里明确写了做过这件事，且熟练度符合要求。
沾边：只是用过一下或仅初步接触，不足以证明达到岗位要求的深度。
没有：经历里看不出来。
拿不准时，往低一档判。
evidence 必须从经历里原样复制一小段（不超过30个字），一个字都不能改；判“没有”时 evidence 留空。
reason 只能说 evidence 里有的内容，不许照抄要求里的词。
只输出JSON，格式：{"evidence": "从经历里原样复制的一小段", "result": "对上", "reason": "一句话理由"}
要求原话：%s
本次只判断其中这一项：%s（原话里的其他技能不用管）
经历：
%s
"""


def is_basic_requirement(quote, keyword=""):
    """判断该条要求是否属于“了解档”：先按分句定位关键词所在子句，排除高阶词再查了解词表。"""
    text = str(quote or "").strip()
    if not text:
        return False

    clauses = [c.strip() for c in CLAUSE_SPLIT.split(text) if c.strip()]
    words = expand_keywords(keyword) if keyword else []
    matched_clauses = [
        c for c in clauses if any(token_in_text(w, c) for w in words)
    ] if words else []
    target_clauses = matched_clauses or [text]

    for clause in target_clauses:
        if any(sw in clause for sw in STRICT_WORDS):
            return False
    return any(any(bw in clause for bw in BASIC_WORDS) for clause in target_clauses)


def depth_of(quote, keyword=""):
    return "了解档" if is_basic_requirement(quote, keyword) else "实战档"


def _format_hit(hit):
    if hit["labeled"]:
        return f"{hit['card_id']}「{hit['skill_name']}（{hit['level']}）」"
    return f"{hit['card_id']}「{hit['skill_name']}（未标档，按只用过一下算）」"


def judge_by_rules(quote, cards, keyword=""):
    """代码查表判断（默认模式）：仅认技能栏档位，结果确定、可解释、零幻觉。"""
    basic = is_basic_requirement(quote, keyword)
    depth = "了解档" if basic else "实战档"
    hits = match_skills(keyword, cards)

    if not hits:
        return {
            "result": "没有",
            "evidence": [],
            "depth": depth,
            "unlabeled": False,
            "reason": f"经历卡技能栏中未找到与「{keyword}」匹配的技能。",
        }

    # 按卡去重保留命中证据，若同卡重复命中则保留较高熟练度
    best_by_card = {}
    for hit in hits:
        cid = hit["card_id"]
        prev = best_by_card.get(cid)
        if prev is None or (prev["level"] != "做过" and hit["level"] == "做过"):
            best_by_card[cid] = hit
    dedup_hits = list(best_by_card.values())

    has_done = any(h["level"] == "做过" for h in dedup_hits)
    if has_done:
        deciding_hits = [h for h in dedup_hits if h["level"] == "做过"]
        best_level = "做过"
    else:
        deciding_hits = dedup_hits
        best_level = "只用过一下"

    has_unlabeled = any(not h["labeled"] for h in dedup_hits)
    all_deciding_unlabeled = all(not h["labeled"] for h in deciding_hits)

    if basic:
        result = "对上"
    elif best_level == "做过":
        result = "对上"
    else:
        result = "沾边"

    evidence_ids = [h["card_id"] for h in dedup_hits]
    hit_desc = "、".join(_format_hit(h) for h in dedup_hits)

    if basic:
        unlabeled_note = "（含未标档技能，按只用过一下计）" if has_unlabeled else ""
        reason = f"岗位属于了解档（了解/理解即可），技能栏命中 {hit_desc}{unlabeled_note}，判为对上。"
    elif result == "对上":
        reason = f"岗位属于实战档，技能栏命中 {hit_desc}，熟练度达到「做过」，判为对上。"
    else:
        if all_deciding_unlabeled:
            reason = f"岗位属于实战档，技能栏命中 {hit_desc}（未标档，按「只用过一下」算），判为沾边。"
        elif has_unlabeled:
            reason = f"岗位属于实战档，技能栏命中 {hit_desc}（含未标档技能，最高按「只用过一下」算），判为沾边。"
        else:
            reason = f"岗位属于实战档，技能栏命中 {hit_desc}，最高熟练度为「只用过一下」，判为沾边。"

    return {
        "result": result,
        "evidence": evidence_ids,
        "depth": depth,
        "unlabeled": has_unlabeled,
        "reason": reason,
    }


def judge_by_llm(quote, cards, keyword=""):
    """旧的本地模型判断模式（保留作对比开关）。"""
    text = "\n".join(
        card["title"] + "｜技能：" + "、".join(card["skills"]) + "｜" + card["text"]
        for card in cards
    )
    data = json.loads(ask(LLM_PROMPT % (quote, keyword, text), as_json=True))
    if data.get("result") not in ("对上", "沾边", "没有"):
        data["result"] = "没有"
    evidence = str(data.get("evidence") or "").strip()
    if data["result"] != "没有" and (evidence == "" or evidence not in text):
        data["result"] = "沾边" if data["result"] == "对上" else "没有"
    raw_reason = str(data.get("reason", "")).strip()
    if evidence:
        data["reason"] = f"证据「{evidence}」 {raw_reason}".strip()
    else:
        data["reason"] = raw_reason or "经历卡中未找到直接证据。"
    data["depth"] = depth_of(quote, keyword)
    data["unlabeled"] = False
    return data


def judge(quote, cards, keyword="", mode="rules"):
    if mode == "llm":
        return judge_by_llm(quote, cards, keyword)
    return judge_by_rules(quote, cards, keyword)


if __name__ == "__main__":
    cards = load_cards()
    for quote, kw in [("熟练使用Python", "Python"), ("了解大模型原理", "大模型"), ("精通Linux内核开发", "Linux")]:
        print(kw, "→", judge(quote, cards, kw))
