import copy
import datetime
import json
import os
import re
import shutil
import tempfile

from ask import ask, get_agent_model
from pipeline import analyze
from retrieve import VALID_LEVELS, expand_keywords, load_cards, normalize_term, parse_skill, token_in_text
from score import CREDIT, WEIGHTS, final_score, score_breakdown

EXAMPLE_CARDS_PATH = "cards.example.json"
EXAMPLE_PROFILE_PATH = "profile.example.json"

# 仅针对复合关键词在“预翻卡查标题/正文线索”时拆分子线索（绝不影响查表计分，只用于排序与提示）
CLUE_HINTS = {
    "大模型api": ["大模型", "Ollama", "API", "调用"],
    "接口调用": ["接口", "API", "调用", "在线"],
    "技术文档": ["文档", "报告", "手册", "README", "说明"],
    "代码仓库": ["代码仓库", "开源", "开源项目", "GitHub", "仓库"],
    "ai应用": ["大模型", "Ollama"],
}

# 跳过词（含直接回车空串）：不算“没有此经历”，不占追问次数，但本轮不再重复问
SKIP_ANSWERS = {"跳过", "略过", "先跳过", "暂跳过", "下一个", "pass"}

# 明确否定词：确认无此真实经历，不修改卡，占用本次追问次数
PURE_NEGATIVE_ANSWERS = {
    "没有", "没做过", "没用过", "不会", "真没有", "真没做过", "真不会",
    "无", "没接触过", "不需要", "不用", "没有相关经历",
}

# 仅由这些笼统肯定/语气词拼成的回答（不含具体项目和做了什么）直接拦下补充追问一次
VAGUE_POSITIVE_TOKENS = sorted(
    [
        "只用过一下", "用过一下", "用过一点", "用过几次", "做过一点", "会一点",
        "了解一点", "接触过一点", "确实做过", "确实用过", "确实会", "确实有",
        "有做过", "有用过", "接触过", "了解过", "漏写了", "写漏了", "忘写了",
        "是的", "对的", "就是", "其实", "做过", "用过", "了解", "熟悉", "掌握",
        "确实", "还行", "可以", "我", "也", "都", "挺", "就", "会", "有", "是",
        "对", "嗯", "算", "吧", "呀", "啊", "呢", "的", "了", "过",
    ],
    key=len,
    reverse=True,
)

# 额外修饰虚词：用于判断回答剥离笼统词后是否仍有实质动作/项目内容
VAGUE_FILLER_TOKENS = sorted(
    list(set(VAGUE_POSITIVE_TOKENS) | {
        "平时", "大概", "可能", "稍微", "简单", "基本", "应该", "一点", "一下", "几次", "稍微会",
    }),
    key=len,
    reverse=True,
)

DECIDE_PROMPT = """你是求职助手的本地核查 Agent。打分完成后，代码已经先对全部失分项翻查了一遍经历卡的标题和正文，并把“发现潜在线索”的条目排在了清单最前面。
何时结束核查由代码统一判定，你不需要也不允许决定结束；你只需要从未问失分项清单里选出下一个最值得追问的 1 个 keyword（具体问句由代码按 keyword 和预扫线索模板生成，你不需要写 question）。

铁律（必须遵守）：
- 绝不允许替用户编造任何经历，只能挖出用户真实做过或用过的内容。
- 只能从下方“当前待核查失分项”里挑选 1 个 keyword；已经追问过的不要再选。
- 优先关注排在前面（有翻卡线索且失分较高）的条目；带线索项问完后，从剩余无线索高失分项里继续挑选。
- 只输出合法 JSON，不要输出多余说明。

输出格式：
{"action": "ask_user", "keyword": "某个失分关键词", "thought": "一句话说明为什么先问这一条"}

当前匹配度：%s 分
剩余最多可追问次数：%s
当前待核查失分项（已按“有线索优先 + 失分从高到低”排序）：
%s

已有经历卡概览（编号 | 标题 | 技能栏）：
%s

已经追问过的关键词：%s
之前的核查记录：
%s
"""

EXTRACT_PROMPT = """你是严格的经历核实分类器。请对照下方“岗位要求原句”，只根据用户的真实回答判断属于以下四种结论中的哪一种，严禁脑补或编造：
- "confirmed"：用户描述了具体做法、实现动作或项目事实（即使没重复项目名称，只要说了具体做了什么，例如“运用算法然后链接本地模型出评语”“用代码去读使用者的卡然后匹配岗位”，就算具体回答，不算笼统），且在语义上确实符合岗位要求原句中的目标技能。
- "vague"：用户只说了“做过/会/有/用过/熟悉/接触过一点”这类笼统表态，没有任何具体做法或实现动作。
- "irrelevant"：用户描述了具体做法，但做的事情与岗位要求原句中的目标技能语义不对应。
- "negative"：用户明确表示没做过、不会、没有。

常见概念辨析（对照判断相关性，不要仅因字面沾边就放行）：
1. 写代码调用外部接口或模型 API，不等于让模型自主决策调用工具或函数。
2. 在普通环境运行脚本或程序，不等于隔离沙盒执行或底层容器机制。

规则：
1. 不要替用户决定写进哪张经历卡、技能名或熟练度档位，只需给出 verdict 和依据原话。
2. 只输出 JSON，格式：
{"verdict": "confirmed", "reason": "一句话依据（只能引用用户原话）"}

目标岗位技能：%s
岗位要求原句：%s
向用户提的问题：%s
用户的真实回答：%s
已有经历卡：
%s
"""

TITLE_SPLIT_RE = re.compile(r"[（()）【】\[\]\s、，,：:/—\-]+")
GENERIC_TITLE_TERMS = {"开源", "项目", "工具", "系统", "测试", "开发", "平台", "网站", "应用"}
TITLE_SUFFIXES = ("工具测试", "系统", "工具", "平台", "网站")


def suggest_card_ids(user_answer, keyword, cards, clues_by_keyword=None, question_clues=None):
    """纯代码返回全部建议经历卡编号列表（绝不采信模型输出，也绝不默认写第一张卡）。

    规则：
    1. 若问句引用了经历卡线索（question_clues），把引用的全部经历卡都列为建议；
    2. 再检查用户回答里字面出现卡片 id 或单卡独有标题词的卡片，合并加入建议列表；
    3. 若以上都为空，检查该 keyword 预翻卡线索命中的全部卡片。
    """
    answer_text = str(user_answer or "")
    answer_lower = answer_text.lower()
    valid_ids = {c["id"] for c in cards}

    suggested = []

    def _add(cid):
        if cid in valid_ids and cid not in suggested:
            suggested.append(cid)

    # 1. 问句引用的全部卡均列为建议
    for clue in question_clues or []:
        _add(clue.get("card_id", ""))

    # 2. 用户回答里字面命中的卡（过滤通用词及跨卡重名标题词）
    raw_terms_by_card = {}
    term_owners = {}
    for card in cards:
        cid = card["id"]
        terms = {cid}
        title = str(card.get("title", ""))
        for seg in TITLE_SPLIT_RE.split(title):
            seg = seg.strip()
            if len(seg) < 2:
                continue
            if seg not in GENERIC_TITLE_TERMS:
                terms.add(seg)
            for suffix in TITLE_SUFFIXES:
                if seg.endswith(suffix) and len(seg) - len(suffix) >= 3:
                    stem = seg[:-len(suffix)]
                    if stem not in GENERIC_TITLE_TERMS:
                        terms.add(stem)
        raw_terms_by_card[cid] = terms
        for t in terms:
            term_owners.setdefault(t.lower(), set()).add(cid)

    for card in cards:
        cid = card["id"]
        unique_terms = [
            t for t in raw_terms_by_card[cid]
            if len(term_owners.get(t.lower(), set())) == 1
        ]
        if any(t.lower() in answer_lower for t in unique_terms):
            _add(cid)

    # 3. 兜底看该 keyword 的预翻卡线索
    if not suggested:
        for clue in (clues_by_keyword or {}).get(normalize_term(keyword), []):
            _add(clue.get("card_id", ""))

    return suggested


def parse_card_selection_input(raw_text, num_cards):
    """解析 CLI 选卡输入（支持单选如 '1' 或多选如 '1,3' / '1 3' / '1、3'；禁止空回车）。

    返回 (status, indices):
    - status == "cancel": 用户输入 0 放弃
    - status == "ok": indices 为去重后的 1-based 整数列表
    - status == "empty": 空输入（不允许直接回车采用建议）
    - status == "invalid": 存在非数字或越界编号
    """
    text = str(raw_text or "").strip()
    if not text:
        return "empty", []
    if text == "0":
        return "cancel", []
    parts = [p for p in re.split(r"[,，、\s]+", text) if p]
    if not parts:
        return "empty", []
    indices = []
    for p in parts:
        if not p.isdigit():
            return "invalid", []
        val = int(p)
        if val == 0:
            return "cancel", []
        if val < 1 or val > num_cards:
            return "invalid", []
        if val not in indices:
            indices.append(val)
    return "ok", indices


def suggest_card_id(user_answer, keyword, cards, clues_by_keyword=None):
    """纯代码决定建议写入的 card_id（绝不采信模型输出，也绝不默认写第一张卡）。

    优先级：
    1. 用户回答里字面出现卡片 id 或单卡独有的标题词，且全局唯一命中 1 张卡；
    2. 否则看该关键词的预翻卡线索，仅当线索唯一命中 1 张卡时采用；
    3. 其余情况（0 张或命中 >=2 张）一律返回 ""，交由用户手动选择。
    """
    answer_text = str(user_answer or "")
    answer_lower = answer_text.lower()
    valid_ids = {c["id"] for c in cards}

    # 为每张卡收集标题词项，去掉通用词及在多张卡中重复出现的词，防误撞（如多卡都有“工具”）
    raw_terms_by_card = {}
    term_owners = {}
    for card in cards:
        cid = card["id"]
        terms = {cid}
        title = str(card.get("title", ""))
        for seg in TITLE_SPLIT_RE.split(title):
            seg = seg.strip()
            if len(seg) < 2:
                continue
            if seg not in GENERIC_TITLE_TERMS:
                terms.add(seg)
            for suffix in TITLE_SUFFIXES:
                if seg.endswith(suffix) and len(seg) - len(suffix) >= 3:
                    stem = seg[:-len(suffix)]
                    if stem not in GENERIC_TITLE_TERMS:
                        terms.add(stem)
        raw_terms_by_card[cid] = terms
        for t in terms:
            term_owners.setdefault(t.lower(), set()).add(cid)

    literal_hits = []
    for card in cards:
        cid = card["id"]
        unique_terms = [
            t for t in raw_terms_by_card[cid]
            if len(term_owners.get(t.lower(), set())) == 1
        ]
        if any(t.lower() in answer_lower for t in unique_terms):
            literal_hits.append(cid)

    if len(literal_hits) == 1:
        return literal_hits[0]
    if len(literal_hits) > 1:
        # 回答里同时提到多张卡，不擅自拍板
        return ""

    clues = (clues_by_keyword or {}).get(normalize_term(keyword), [])
    clue_card_ids = []
    for clue in clues:
        cid = clue.get("card_id", "")
        if cid in valid_ids and cid not in clue_card_ids:
            clue_card_ids.append(cid)
    if len(clue_card_ids) == 1:
        return clue_card_ids[0]
    return ""


def _strip_tokens(text, tokens):
    rem = re.sub(r"[。！!？?，,、；;：:\s]+", "", str(text or ""))
    changed = True
    while changed and rem:
        changed = False
        for token in tokens:
            if token in rem:
                rem = rem.replace(token, "", 1)
                changed = True
                break
    return rem


def _is_vague_positive_answer(answer):
    """判断回答是否只含“做过/会/有/用过”等笼统肯定词，缺少具体做法。"""
    cleaned = re.sub(r"[。！!？?，,、；;：:\s]+", "", str(answer or ""))
    if not cleaned:
        return False
    rem = cleaned
    changed = True
    while changed and rem:
        changed = False
        for token in VAGUE_POSITIVE_TOKENS:
            if rem.startswith(token):
                rem = rem[len(token):]
                changed = True
                break
    return rem == ""


def _has_concrete_action(answer):
    """放宽具体动作判定：剥离笼统肯定与口语虚词后仍有 >=4 个实词字符（如具体做法/项目动作），即不算笼统。"""
    cleaned = re.sub(r"[。！!？?，,、；;：:\s]+", "", str(answer or ""))
    if not cleaned or _is_vague_positive_answer(cleaned):
        return False
    rem = _strip_tokens(cleaned, VAGUE_FILLER_TOKENS)
    return len(rem) >= 4


def _text_bigrams(text):
    """剥离标点空格与虚词并转小写后切 2-gram 双字词片，用于纯代码可复现判断两句回答是否同一件事。"""
    core = _strip_tokens(str(text or "").lower(), VAGUE_FILLER_TOKENS)
    if len(core) < 2:
        return core, set()
    return core, {core[i : i + 2] for i in range(len(core) - 1)}


def _is_same_fact(answer_a, clue_keys_a, answer_b, clue_keys_b):
    """两道纯代码可复现规则判“同一件事”（任一命中即视为同一事实）：
    1. 命中了相同的经历卡线索句 (card_id, matched_sentence)；
    2. 剥离虚词后的回答 2-gram 重合率（交集 / 较短句长）>= 0.5，或较短核心串(>=4字)直接包含于另一串。
    """
    set_a = set(clue_keys_a or ())
    set_b = set(clue_keys_b or ())
    if set_a and set_b and (set_a & set_b):
        return True

    core_a, grams_a = _text_bigrams(answer_a)
    core_b, grams_b = _text_bigrams(answer_b)
    if not grams_a or not grams_b:
        return False
    if len(core_a) >= 4 and len(core_b) >= 4 and (core_a in core_b or core_b in core_a):
        return True
    overlap = len(grams_a & grams_b)
    denom = min(len(grams_a), len(grams_b))
    return denom > 0 and (overlap / denom) >= 0.5


def find_duplicate_evidence(answer_text, clue_keys, written_evidences, current_turn_id=None):
    """仅跨题（turn_id != current_turn_id）检查新回答依据是否与之前已写入依据属于同一件事。"""
    matched_keywords = []
    for item in written_evidences or []:
        if current_turn_id is not None and item.get("turn_id") == current_turn_id:
            continue
        if _is_same_fact(answer_text, clue_keys, item.get("answer_text", ""), item.get("clue_keys", [])):
            kw = item.get("keyword", "")
            if kw and kw not in matched_keywords:
                matched_keywords.append(kw)
    return matched_keywords


def _extract_json(raw_text):
    text = str(raw_text or "").strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.S)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                return {}
        return {}


SENTENCE_SPLIT_RE = re.compile(r"[。；;！？!?\n]+")
HOW_DONE_MARKERS = ("具体怎么", "具体做了", "怎么做的", "怎么做", "如何实现", "怎么实现", "如何做的")


def _extract_matched_sentence(text, matched_terms):
    """从正文中精准切出包含命中词的单句原文，避免带入无关句子。"""
    raw = str(text or "").strip()
    if not raw:
        return ""
    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(raw) if s.strip()]
    picked = [
        s for s in sentences
        if any(token_in_text(w, s) for w in matched_terms)
    ]
    if picked:
        return "；".join(picked)
    return raw


def _build_clue_question(keyword, clues):
    """规范构造单关键词有线索项的追问：必须引用卡里命中的原文并追问具体是怎么做的。"""
    shown = clues[:2]
    if len(shown) == 1:
        c = shown[0]
        sent = c.get("matched_sentence") or c.get("snippet", "")
        return f"你在「{c['card_id']}」{c['field']}里写了「{sent}」，围绕岗位要求的「{keyword}」，这部分具体是怎么做的？"
    parts = "，".join(
        f"「{c['card_id']}」{c['field']}里写了「{c.get('matched_sentence') or c.get('snippet', '')}」"
        for c in shown
    )
    return f"你在{parts}，围绕岗位要求的「{keyword}」，这些部分具体是怎么做的？"


def _build_merged_clue_question(keywords, clues):
    """规范构造共享线索句合并题的追问：一次引用共享原文，列出全部对应 keyword，只占 1 次追问。"""
    shown = clues[:2]
    if len(shown) == 1:
        c = shown[0]
        sent = c.get("matched_sentence") or c.get("snippet", "")
        clue_part = f"你在「{c['card_id']}」{c['field']}里写了「{sent}」"
    else:
        parts = "，".join(
            f"「{c['card_id']}」{c['field']}里写了「{c.get('matched_sentence') or c.get('snippet', '')}」"
            for c in shown
        )
        clue_part = f"你在{parts}"
    kw_list = "、".join(f"「{k}」" for k in keywords)
    return (
        f"{clue_part}，这条线索对应多个岗位要求：{kw_list}。"
        "这部分具体是怎么做的？（回答后你可以逐个勾选哪些要求成立并各自定档）"
    )


def _build_no_clue_question(keyword):
    """无线索项统一问句模板：技能名由代码按 keyword 填入。"""
    return f"岗位要求「{keyword}」，你的经历卡技能栏里没有写，你是真没做过，还是有真实经历漏写了？"


def _card_text_fragments(card):
    """提取经历卡标题与正文单句片段，用于校验无线索项不得硬套卡内原句。"""
    frags = []
    title = str(card.get("title", "")).strip()
    if len(title) >= 4:
        frags.append(title)
    text = str(card.get("text", "")).strip()
    for sent in SENTENCE_SPLIT_RE.split(text):
        sent = sent.strip()
        if len(sent) >= 6:
            frags.append(sent)
    return frags


def is_question_grounded(question, keyword, clues, cards):
    """代码校验问句合规性：
    1. 问句必须严格包含目标「keyword」；
    2. 无线索项严禁引用任何经历卡标题或正文句，只能走无线索模板；
    3. 有线索项必须引用预扫命中的卡内原文并追问具体做法，且不能引用未命中卡的原文。
    """
    q = str(question or "").strip()
    if f"「{keyword}」" not in q:
        return False

    if not clues:
        if q != _build_no_clue_question(keyword):
            return False
        for card in cards:
            for frag in _card_text_fragments(card):
                if frag in q:
                    return False
        return True

    clue_card_ids = {c["card_id"] for c in clues}
    quotes_hit = any((c.get("matched_sentence") or c.get("snippet", "")) in q for c in clues)
    asks_how = any(m in q for m in HOW_DONE_MARKERS)
    if not (quotes_hit and asks_how):
        return False

    for card in cards:
        if card["id"] in clue_card_ids:
            continue
        for frag in _card_text_fragments(card):
            if frag in q:
                return False
    return True


def enforce_question_grounding(question, keyword, clues, cards):
    """若问句未通过代码层引用校验，强制重置为合规模板（有线索引命中句 / 无线索走无线索模板）。"""
    if is_question_grounded(question, keyword, clues, cards):
        return question
    return _build_question(keyword, clues)


def _build_question(keyword, clues, cards=None):
    """最终问句一律由代码按 keyword 与预扫线索生成，并经引用校验守门。"""
    q = _build_clue_question(keyword, clues) if clues else _build_no_clue_question(keyword)
    if cards is not None:
        return enforce_question_grounding(q, keyword, clues, cards)
    return q


def inspect_cards(keyword, cards):
    """纯代码工具：翻查经历卡的标题和正文，精准记录命中的单句原文。"""
    words = expand_keywords(keyword)
    norm_kw = normalize_term(keyword)
    for extra in CLUE_HINTS.get(norm_kw, []):
        if all(normalize_term(extra) != normalize_term(w) for w in words):
            words.append(extra)

    clues = []
    for card in cards:
        title = card.get("title", "")
        text = card.get("text", "")
        title_hits = [w for w in words if token_in_text(w, title)]
        text_hits = [w for w in words if token_in_text(w, text)]
        if title_hits:
            clues.append({
                "card_id": card["id"],
                "card_title": title,
                "field": "标题",
                "matched_terms": title_hits,
                "matched_sentence": title.strip(),
                "snippet": title,
            })
        if text_hits:
            matched_sent = _extract_matched_sentence(text, text_hits)
            clues.append({
                "card_id": card["id"],
                "card_title": title,
                "field": "正文",
                "matched_terms": text_hits,
                "matched_sentence": matched_sent,
                "snippet": text,
            })
    return clues


def prescan_lost_clues(rows, cards):
    """对全部失分项预先跑一遍纯代码 inspect_cards，返回 {标准化关键词: clues}。"""
    bd = score_breakdown(rows)
    clues_map = {}
    for row in rows:
        group = row.get("group")
        if group:
            lost = float(bd["groups"].get(group, {}).get("lost", 0.0))
        else:
            lost = WEIGHTS[row["label"]] * (1.0 - CREDIT[row["result"]])
        if lost <= 0:
            continue
        kw = row["keyword"]
        norm = normalize_term(kw)
        if norm not in clues_map:
            clues_map[norm] = inspect_cards(kw, cards)
    return clues_map


def top_lost_items(rows, top_k=12, exclude_keywords=None, clues_by_keyword=None, cards=None):
    """按“有翻卡线索优先 + 实际失分权重从高到低”列出待核查项（兼容 4A 任选组剩余失分）。"""
    excluded = {normalize_term(k) for k in (exclude_keywords or [])}
    if clues_by_keyword is None and cards is not None:
        clues_by_keyword = prescan_lost_clues(rows, cards)
    clues_map = clues_by_keyword or {}

    bd = score_breakdown(rows)
    items = []

    for idx, row in enumerate(rows):
        kw = row["keyword"]
        norm = normalize_term(kw)
        if norm in excluded:
            continue
        group = row.get("group")
        if group:
            grp_info = bd["groups"].get(group, {})
            lost = float(grp_info.get("lost", 0.0))
        else:
            weight = WEIGHTS[row["label"]]
            lost = weight * (1.0 - CREDIT[row["result"]])

        if lost <= 0:
            continue
        clues = list(clues_map.get(norm, []))
        items.append({
            "index": idx,
            "keyword": kw,
            "label": row["label"],
            "depth": row.get("depth", "实战档"),
            "result": row["result"],
            "group": group,
            "lost": round(lost, 2),
            "quote": row.get("quote", ""),
            "clues": clues,
            "has_clue": bool(clues),
        })

    items.sort(key=lambda x: (-int(x["has_clue"]), -x["lost"], x["index"]))
    if top_k is None:
        return items
    return items[:top_k]


def backup_cards_file(cards_path, backup_dir=None):
    """写回 cards.json 前自动备份一份到 backups/ 目录。"""
    abs_cards = os.path.abspath(cards_path)
    if backup_dir is None:
        backup_dir = os.path.join(os.path.dirname(abs_cards), "backups")
    os.makedirs(backup_dir, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    stem = os.path.splitext(os.path.basename(abs_cards))[0]
    backup_path = os.path.join(backup_dir, f"{stem}_{ts}.json")
    shutil.copy2(abs_cards, backup_path)
    return backup_path


def _find_matching_skill(skills, skill_name):
    """查找卡内已有同名或等价同义技能，返回 (索引, parsed, raw)；不覆盖上下位词（如 协同过滤 ⊂ 算法）。"""
    target_norm = normalize_term(skill_name)
    for idx, raw in enumerate(skills):
        parsed = parse_skill(raw)
        if normalize_term(parsed["name"]) == target_norm:
            return idx, parsed, raw

    syn_norms = {normalize_term(w) for w in expand_keywords(skill_name)}
    for idx, raw in enumerate(skills):
        parsed = parse_skill(raw)
        pnorm = normalize_term(parsed["name"])
        if pnorm in syn_norms:
            # 保护上下位关系：卡里写具体子技能“协同过滤”，不要在写父词“算法”时改写掉
            if target_norm == normalize_term("算法") and pnorm == normalize_term("协同过滤"):
                continue
            return idx, parsed, raw
    return None, None, None


def describe_card_skill_change(cards, card_id, skill_name, level=None):
    """检查目标卡是否已存在同名或等价同义技能，返回新增或修改档位的醒目提示信息。"""
    target_card = next((c for c in cards if c["id"] == card_id), None)
    if target_card is None:
        return {"exists": False, "is_upgrade": False, "old_entry": None, "old_level": None, "warning": ""}

    idx, parsed, raw = _find_matching_skill(target_card.get("skills", []), skill_name)
    if idx is not None:
        old_level = parsed["level"] if parsed["labeled"] else "未标档（按只用过一下计）"
        same_syn_note = (
            f"（同义词，将更新为 {skill_name}）"
            if normalize_term(parsed["name"]) != normalize_term(skill_name)
            else ""
        )
        if level and level != parsed["level"] and level == "做过":
            warning = (
                f"【注意：修改已有技能档位】将把「{card_id}」中的 {parsed['name']} "
                f"从「{old_level}」升为「{level}」{same_syn_note}"
            )
            return {
                "exists": True,
                "is_upgrade": True,
                "old_entry": raw,
                "old_level": old_level,
                "warning": warning,
            }
        if level and parsed["labeled"] and level == parsed["level"]:
            warning = f"【提示】「{card_id}」中已有 {raw}，本次无需重复变更。"
        else:
            warning = (
                f"【注意：修改已有技能档位】「{card_id}」中已有 {raw}，"
                f"若选「做过」将把 {parsed['name']} 从「{old_level}」升为「做过」{same_syn_note}"
            )
        return {
            "exists": True,
            "is_upgrade": True,
            "old_entry": raw,
            "old_level": old_level,
            "warning": warning,
        }
    return {"exists": False, "is_upgrade": False, "old_entry": None, "old_level": None, "warning": ""}


def apply_skill_update_to_cards(cards, card_id, skill_name, level):
    """在内存经历卡列表中新增或更新一条带档技能（支持等价同义词原地升级防重复），返回 (新列表, 变更说明 dict)。"""
    if level not in VALID_LEVELS:
        raise ValueError(f"熟练度只能为 {VALID_LEVELS}，收到：{level}")
    skill_name = str(skill_name or "").strip()
    if not skill_name:
        raise ValueError("技能名不能为空")

    new_cards = copy.deepcopy(cards)
    target_card = next((c for c in new_cards if c["id"] == card_id), None)
    if target_card is None:
        raise ValueError(f"未找到编号为「{card_id}」的经历卡")

    formatted = f"{skill_name}（{level}）"
    skills = target_card.setdefault("skills", [])

    idx, parsed, old_raw = _find_matching_skill(skills, skill_name)
    if idx is not None:
        if parsed["labeled"] and parsed["level"] == "做过" and level == "只用过一下":
            return new_cards, {
                "changed": False,
                "action_type": "noop",
                "card_id": card_id,
                "old_entry": old_raw,
                "new_entry": old_raw,
                "message": f"「{card_id}」技能栏中已有更高档位的 {old_raw}，保持不变。",
            }
        if parsed["labeled"] and parsed["level"] == level:
            return new_cards, {
                "changed": False,
                "action_type": "noop",
                "card_id": card_id,
                "old_entry": old_raw,
                "new_entry": old_raw,
                "message": f"「{card_id}」技能栏中已存在同档位技能 {old_raw}，无需重复写入。",
            }
        skills[idx] = formatted
        return new_cards, {
            "changed": True,
            "action_type": "upgrade",
            "card_id": card_id,
            "old_entry": old_raw,
            "new_entry": formatted,
            "message": f"将「{card_id}」技能栏中的 {old_raw} 更新为 {formatted}。",
        }

    skills.append(formatted)
    return new_cards, {
        "changed": True,
        "action_type": "add",
        "card_id": card_id,
        "old_entry": None,
        "new_entry": formatted,
        "message": f"向「{card_id}」技能栏新增 {formatted}。",
    }


def is_protected_example_cards_path(cards_path):
    """判断路径是否指向只读模板文件 cards.example.json，禁止直接原地改写。"""
    return os.path.basename(os.path.abspath(str(cards_path or ""))).lower() == "cards.example.json"


def prepare_example_cards_copy(example_cards_path=EXAMPLE_CARDS_PATH, temp_dir=None):
    """复制示例卡到独立临时副本（默认系统临时目录），确保示例模式下写卡绝不改动 cards.json 或 cards.example.json。"""
    src = str(example_cards_path or EXAMPLE_CARDS_PATH)
    if not os.path.isabs(src) and not os.path.exists(src):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        candidate = os.path.join(base_dir, src)
        if os.path.exists(candidate):
            src = candidate
    src_abs = os.path.abspath(src)
    work_dir = temp_dir or tempfile.mkdtemp(prefix="job_assistant_example_")
    os.makedirs(work_dir, exist_ok=True)
    dst = os.path.join(work_dir, "cards.example.tmp.json")
    shutil.copy2(src_abs, dst)
    backup_dir = os.path.join(work_dir, "backups")
    return dst, backup_dir


def backup_and_save_card_update(cards_path, card_id, skill_name, level, backup_dir=None):
    """自动备份原卡文件后再落盘更新，返回 (更新后的 cards, 变更信息, 备份文件路径)。"""
    if is_protected_example_cards_path(cards_path):
        raise PermissionError(
            "禁止直接改写示例模板文件 cards.example.json；请使用示例模式（--example）自动在临时副本上写入。"
        )
    current_cards = load_cards(cards_path)
    updated_cards, change_info = apply_skill_update_to_cards(current_cards, card_id, skill_name, level)
    if not change_info["changed"]:
        return current_cards, change_info, None

    backup_path = backup_cards_file(cards_path, backup_dir=backup_dir)
    with open(cards_path, "w", encoding="utf-8") as f:
        json.dump(updated_cards, f, ensure_ascii=False, indent=2)
    return updated_cards, change_info, backup_path


class RecoveryAgentSession:
    """打分后的本地核查 Agent 会话（纯代码预翻卡排序；模型只决定问谁，问句/技能名/重复检测/何时结束/结束语均由代码生成）。"""

    def __init__(
        self,
        reqs,
        cards_path="cards.json",
        mode="rules",
        model=None,
        max_steps=None,
        max_questions=5,
        max_consecutive_skips=2,
        llm_fn=None,
        backup_dir=None,
    ):
        self.reqs = copy.deepcopy(reqs)
        self.cards_path = cards_path
        self.backup_dir = backup_dir
        self.mode = mode
        self.model = get_agent_model(model)
        self.max_questions = max(1, int(max_questions))
        self.max_consecutive_skips = max(1, int(max_consecutive_skips))
        self.max_steps = int(max_steps) if max_steps is not None else max(20, self.max_questions * 3)
        # 依赖注入 llm_fn 便于离线单测；默认走本机 Ollama ask()
        self._llm_fn = llm_fn

        self.cards = load_cards(self.cards_path)
        self.rows, _ = analyze(self.reqs, self.cards, mode=self.mode, verbose=False)
        self.initial_score, _ = final_score([], self.rows)
        self.current_score = self.initial_score

        self.step_count = 0
        self.turn_counter = 0
        self.asked_turn_count = 0
        self.question_count = 0
        self.consecutive_skips = 0
        self.asked_keywords = []
        self.skipped_keywords = []
        self.negative_keywords = []
        self.irrelevant_keywords = []
        self.written_evidences = []
        self.clues_by_keyword = {}
        self.trace = []
        self.status = "idle"
        self.current_question = None
        self.pending_update = None
        self.final_summary = ""
        # 单步回退快照：仅保留最近一步（只退一步）
        self._active_turn_record = None
        self._last_completed_turn = None

        # 打分后先用纯代码对全部失分项跑一遍翻卡，不花模型，有线索的排到最前面
        self._prescan_all_lost_items(record_trace=True)

    def _prescan_all_lost_items(self, record_trace=False):
        self.clues_by_keyword = prescan_lost_clues(self.rows, self.cards)
        all_lost = top_lost_items(self.rows, top_k=None, clues_by_keyword=self.clues_by_keyword)
        clue_items = [item for item in all_lost if item["has_clue"]]
        if record_trace:
            if clue_items:
                hit_names = "、".join(item["keyword"] for item in clue_items)
                detail = f"纯代码预翻卡扫描了 {len(all_lost)} 条失分项，在 {len(clue_items)} 条中发现标题/正文线索并置顶：{hit_names}。"
            else:
                detail = f"纯代码预翻卡扫描了 {len(all_lost)} 条失分项，未在经历卡标题或正文中发现额外线索。"
            self.trace.append({
                "step": 0,
                "action": "prescan_cards",
                "keyword": "",
                "thought": "翻卡为纯代码零成本操作，先对全部失分项完成线索扫描并排序，再交给模型选择追问对象",
                "detail": detail,
            })

    def _call_local_llm(self, prompt):
        if self._llm_fn is not None:
            return self._llm_fn(prompt, self.model)
        return ask(prompt, as_json=True, model=self.model)

    def _format_cards_brief(self):
        lines = []
        for c in self.cards:
            lines.append(f"- {c['id']}｜{c.get('title', '')}｜技能：{'、'.join(c.get('skills', []))}")
        return "\n".join(lines) or "（无经历卡）"

    def _format_trace_brief(self):
        if not self.trace:
            return "（尚未开始）"
        lines = []
        for t in self.trace[-8:]:
            lines.append(f"- 第{t['step']}步 [{t['action']}] {t.get('keyword', '')}：{t.get('detail', '')}")
        return "\n".join(lines)

    def _format_clue_summary(self, clues):
        if not clues:
            return "无线索"
        parts = [
            f"「{c['card_id']}」{c['field']}原文「{c.get('matched_sentence') or c['snippet']}」（命中{'/'.join(c['matched_terms'])}）"
            for c in clues
        ]
        return "有线索：" + "；".join(parts)

    def build_finish_summary(self, prefix=""):
        """纯代码统计生成结束语（分开统计“追问几题”与“涉及几个岗位要求”）。"""
        turns_n = self.asked_turn_count
        reqs_n = len(self.asked_keywords)
        written_desc = [
            f"{e['keyword']}→{e['card_id']}（{e.get('level', '')}）"
            for e in self.written_evidences
        ]
        remaining = top_lost_items(
            self.rows,
            top_k=None,
            exclude_keywords=self.asked_keywords,
            clues_by_keyword=self.clues_by_keyword,
        )
        # 未问失分项里，同名但不同深度档的条目显式标明档位（如 工具调用·了解档 / 工具调用·实战档），单次出现的保持原名并去重
        kw_counts = {}
        for item in remaining:
            norm = normalize_term(item["keyword"])
            kw_counts[norm] = kw_counts.get(norm, 0) + 1
        unasked_names = []
        seen_display = set()
        for item in remaining:
            norm = normalize_term(item["keyword"])
            depth = item.get("depth", "")
            label = f"{item['keyword']}·{depth}" if (kw_counts[norm] > 1 and depth) else item["keyword"]
            if label not in seen_display:
                seen_display.add(label)
                unasked_names.append(label)

        parts = []
        if prefix:
            parts.append(prefix.rstrip("。") + "。")
        turn_text = (
            f"本次共追问 {turns_n} 题（涉及 {reqs_n} 个岗位要求）"
            if turns_n == self.question_count
            else f"本次共追问 {turns_n} 题（其中有效 {self.question_count} 题，涉及 {reqs_n} 个岗位要求）"
        )
        parts.append(
            f"{turn_text}，"
            f"写入 {len(written_desc)} 条"
            + (f"（{'、'.join(written_desc)}）" if written_desc else "")
            + f"，跳过 {len(self.skipped_keywords)} 条"
            + (f"（{'、'.join(self.skipped_keywords)}）" if self.skipped_keywords else "")
            + f"，确认没有 {len(self.negative_keywords)} 条"
            + (f"（{'、'.join(self.negative_keywords)}）" if self.negative_keywords else "")
            + (
                f"，具体但不相关 {len(self.irrelevant_keywords)} 条（{'、'.join(self.irrelevant_keywords)}）"
                if self.irrelevant_keywords else ""
            )
            + "。"
        )
        if unasked_names:
            parts.append(f"尚未问到的失分项（{len(unasked_names)} 条）：{'、'.join(unasked_names)}。")
        else:
            parts.append("全部失分项均已核查完毕。")
        parts.append(f"匹配度：{self.initial_score} 分 → {self.current_score} 分。")
        return "".join(parts)

    def _decide_next_action(self):
        candidates = top_lost_items(
            self.rows,
            top_k=12,
            exclude_keywords=self.asked_keywords,
            clues_by_keyword=self.clues_by_keyword,
        )
        if not candidates:
            return {
                "action": "finish",
                "summary": self.build_finish_summary(),
                "thought": "失分项已全部问完",
            }
        remaining_q = max(0, self.max_questions - self.question_count)
        if remaining_q == 0:
            return {
                "action": "finish",
                "summary": self.build_finish_summary(),
                "thought": "追问次数已用完",
            }

        cand_lines = []
        for i, c in enumerate(candidates, 1):
            grp_tag = f"[{c['group']}]" if c["group"] else ""
            clue_tag = self._format_clue_summary(c["clues"])
            if c["clues"]:
                # 有线索项直接给经历卡命中原文，不附长岗位原话以防小模型照抄
                cand_lines.append(
                    f"{i}. [{c['label']}/{c['depth']}{grp_tag} 失分{c['lost']:g} 当前:{c['result']} | {clue_tag}] "
                    f"{c['keyword']}"
                )
            else:
                cand_lines.append(
                    f"{i}. [{c['label']}/{c['depth']}{grp_tag} 失分{c['lost']:g} 当前:{c['result']} | 无线索] "
                    f"{c['keyword']}｜岗位原话：{c['quote']}"
                )

        prompt = DECIDE_PROMPT % (
            self.current_score,
            remaining_q,
            "\n".join(cand_lines),
            self._format_cards_brief(),
            "、".join(self.asked_keywords) or "无",
            self._format_trace_brief(),
        )
        raw = self._call_local_llm(prompt)
        data = _extract_json(raw)
        return self._validate_decision(data, candidates)

    def _default_question(self, keyword):
        clues = self.clues_by_keyword.get(normalize_term(keyword), [])
        return _build_question(keyword, clues, cards=self.cards)

    def _validate_decision(self, data, candidates):
        cand_map = {normalize_term(c["keyword"]): c["keyword"] for c in candidates}
        asked_set = {normalize_term(k) for k in self.asked_keywords}
        unasked = [c["keyword"] for c in candidates if normalize_term(c["keyword"]) not in asked_set]

        if not unasked:
            return {
                "action": "finish",
                "summary": self.build_finish_summary(),
                "thought": "失分项已全部问完",
            }

        action = str(data.get("action") or "").strip()
        thought = str(data.get("thought") or "").strip()
        raw_kw = str(data.get("keyword") or "").strip()
        matched_kw = cand_map.get(normalize_term(raw_kw))

        # 结束完全由代码判定，不允许模型自主 finish；若模型返回 finish，改选下一个未问项
        if action == "finish":
            next_kw = unasked[0]
            return {
                "action": "ask_user",
                "keyword": next_kw,
                "question": self._default_question(next_kw),
                "thought": "结束由代码判定，不允许模型自主 finish，自动改选下一个未问项继续核查",
            }

        if action == "ask_user":
            if not matched_kw or normalize_term(matched_kw) in asked_set:
                matched_kw = unasked[0]
            question = self._default_question(matched_kw)
            return {
                "action": "ask_user",
                "keyword": matched_kw,
                "question": question,
                "thought": thought or "向用户核实该高失分项是否漏写",
            }

        # 模型输出异常 JSON 或无效动作时的安全降级：顺着排好序的首条未问项发起追问
        first_kw = unasked[0]
        return {
            "action": "ask_user",
            "keyword": first_kw,
            "question": self._default_question(first_kw),
            "thought": thought or "模型输出异常，按排序首项转为核实追问",
        }

    def _quotes_for_keyword(self, keyword):
        """汇总当前岗位要求中与该 keyword 对应的全部岗位原句，供相关性判断与确认前对照。"""
        norm = normalize_term(keyword)
        quotes = []
        for row in self.rows:
            if normalize_term(row["keyword"]) != norm:
                continue
            row_quotes = row.get("quotes") or ([row.get("quote", "")] if row.get("quote") else [])
            for q in row_quotes:
                q = str(q or "").strip()
                if q and q not in quotes:
                    quotes.append(q)
        return " / ".join(quotes)

    def _collect_clue_bundle(self, primary_kw):
        """找出与 primary_kw 共享同一经历卡线索句的全部未问失分项，合并成一题。"""
        primary_clues = self.clues_by_keyword.get(normalize_term(primary_kw), [])
        if not primary_clues:
            return [primary_kw], []

        primary_keys = {
            (c["card_id"], c["field"], c.get("matched_sentence") or c.get("snippet", ""))
            for c in primary_clues
        }
        all_unasked = top_lost_items(
            self.rows,
            top_k=None,
            exclude_keywords=self.asked_keywords,
            clues_by_keyword=self.clues_by_keyword,
        )
        bundle_kws = [primary_kw]
        seen_norms = {normalize_term(primary_kw)}
        union_clues = list(primary_clues)
        seen_clue_keys = set(primary_keys)

        for item in all_unasked:
            kw = item["keyword"]
            norm = normalize_term(kw)
            if norm in seen_norms or not item.get("clues"):
                continue
            item_keys = {
                (c["card_id"], c["field"], c.get("matched_sentence") or c.get("snippet", ""))
                for c in item["clues"]
            }
            if item_keys & primary_keys:
                bundle_kws.append(kw)
                seen_norms.add(norm)
                for c in item["clues"]:
                    ck = (c["card_id"], c["field"], c.get("matched_sentence") or c.get("snippet", ""))
                    if ck not in seen_clue_keys:
                        union_clues.append(c)
                        seen_clue_keys.add(ck)

        return bundle_kws, union_clues

    def _capture_turn_snapshot(self):
        """在某道新题刚呈现（等待作答）时拍摄完整状态快照，供“回退上一题”精准恢复。"""
        return {
            "turn_counter": self.turn_counter,
            "asked_turn_count": self.asked_turn_count,
            "question_count": self.question_count,
            "consecutive_skips": self.consecutive_skips,
            "asked_keywords": copy.deepcopy(self.asked_keywords),
            "skipped_keywords": copy.deepcopy(self.skipped_keywords),
            "negative_keywords": copy.deepcopy(self.negative_keywords),
            "irrelevant_keywords": copy.deepcopy(self.irrelevant_keywords),
            "written_evidences": copy.deepcopy(self.written_evidences),
            "current_question": copy.deepcopy(self.current_question),
        }

    def _finalize_active_turn(self, wrote_cards=False, restore_backup_path=None, written_summary=""):
        """本题处理结束（跳过/没做过/不相关/放弃/写卡完成）时，将本题记为唯一可回退的上一题。"""
        if self._active_turn_record is None:
            return
        self._last_completed_turn = {
            "snapshot": self._active_turn_record["snapshot"],
            "wrote_cards": bool(wrote_cards),
            "restore_backup_path": restore_backup_path,
            "written_summary": written_summary,
        }
        self._active_turn_record = None

    def _is_reanswer_current_stage(self):
        """处于当前题的确认页（选卡/选档）或免费补充追问态时，“返回”优先退回重答当前题。"""
        return self._active_turn_record is not None and (
            self.status == "waiting_confirm"
            or (self.status == "waiting_answer" and (self.current_question or {}).get("is_followup"))
        )

    def rollback_info(self):
        """查看当前是否可回退：确认页/补问态优先重答当前题，新题刚展示时才撤销上一题。"""
        if self._is_reanswer_current_stage():
            return {
                "can_rollback": True,
                "mode": "reanswer_current",
                "wrote_cards": False,
                "written_summary": "",
                "restore_backup_path": None,
            }
        if self._last_completed_turn is not None:
            target = self._last_completed_turn
            return {
                "can_rollback": True,
                "mode": "undo_previous",
                "wrote_cards": target["wrote_cards"],
                "written_summary": target["written_summary"],
                "restore_backup_path": target["restore_backup_path"],
            }
        return {
            "can_rollback": False,
            "mode": "none",
            "wrote_cards": False,
            "written_summary": "",
            "restore_backup_path": None,
        }

    def rollback_previous(self, confirm_undo_write=False):
        """回退操作：

        - 在确认页（选卡/选档）或补充追问态触发：退回重答当前题，不动上一题已保存结果；
        - 在新题刚展示（waiting_answer 且非补问）触发：回退一步到上一题（未写卡直接恢复状态；
          已写卡先提示确认，经确认后从最早备份还原并撤销该题已写依据，绝不删除任何备份文件）。
        """
        reanswer_current = self._is_reanswer_current_stage()
        if reanswer_current:
            target = {
                "snapshot": self._active_turn_record["snapshot"],
                "wrote_cards": False,
                "restore_backup_path": None,
                "written_summary": "",
            }
        elif self._last_completed_turn is not None:
            target = self._last_completed_turn
        else:
            return {
                "rolled_back": False,
                "needs_confirm": False,
                "message": "只能回退一步，当前没有可回退的上一题。",
                "state": self.get_state(),
            }

        if target["wrote_cards"] and not confirm_undo_write:
            return {
                "rolled_back": False,
                "needs_confirm": True,
                "written_summary": target["written_summary"],
                "restore_backup_path": target["restore_backup_path"],
                "message": (
                    f"上一题已写入「{target['written_summary']}」，"
                    "是否撤销本次写卡并从备份还原再回到上一题重答？（不会删除任何备份文件）"
                ),
                "state": self.get_state(),
            }

        old_score = self.current_score
        restored_note = ""
        if target["wrote_cards"]:
            bpath = target.get("restore_backup_path")
            if not bpath or not os.path.exists(bpath):
                raise RuntimeError(f"未找到可用于还原的备份文件：{bpath}")
            # 只复制还原，绝不删除任何备份文件
            shutil.copy2(bpath, self.cards_path)
            restored_note = f"已从备份 {os.path.basename(bpath)} 还原经历卡（原备份已保留），"

        snap = target["snapshot"]
        self.turn_counter = snap["turn_counter"]
        self.asked_turn_count = snap["asked_turn_count"]
        self.question_count = snap["question_count"]
        self.consecutive_skips = snap["consecutive_skips"]
        self.asked_keywords = copy.deepcopy(snap["asked_keywords"])
        self.skipped_keywords = copy.deepcopy(snap["skipped_keywords"])
        self.negative_keywords = copy.deepcopy(snap["negative_keywords"])
        self.irrelevant_keywords = copy.deepcopy(snap["irrelevant_keywords"])
        self.written_evidences = copy.deepcopy(snap["written_evidences"])
        self.current_question = copy.deepcopy(snap["current_question"])
        self.pending_update = None
        self.final_summary = ""
        self.status = "waiting_answer"

        # 仅在真正回退到上一题时清空 _last_completed_turn（保证只退一步）；重答当前题时保留上一题快照
        if not reanswer_current:
            self._last_completed_turn = None
        self._active_turn_record = {"snapshot": self._capture_turn_snapshot()}

        # 重新加载卡并重算分、刷新线索
        self.cards = load_cards(self.cards_path)
        self.rows, _ = analyze(self.reqs, self.cards, mode=self.mode, verbose=False)
        self.current_score, _ = final_score([], self.rows)
        self._prescan_all_lost_items(record_trace=False)

        kw_title = "、".join((self.current_question or {}).get("keywords") or [(self.current_question or {}).get("keyword", "")])
        if reanswer_current:
            detail = f"已退回重答当前题「{kw_title}」（上一题记录保持不变）。"
            thought = "用户在确认或补问阶段选择返回，退回重答当前题"
        else:
            score_note = f"匹配度：{old_score} 分 → {self.current_score} 分，" if target["wrote_cards"] else ""
            detail = f"{restored_note}{score_note}已回退到上一题「{kw_title}」重新作答。"
            thought = "用户在新题刚展示时选择回退上一题（只退一步），恢复上一题状态与计数器"
        self.trace.append({
            "step": self.step_count,
            "action": "rollback",
            "keyword": kw_title,
            "thought": thought,
            "detail": detail,
        })
        return {
            "rolled_back": True,
            "needs_confirm": False,
            "message": detail,
            "state": self.get_state(),
        }

    def step_until_pause(self):
        """执行本地模型决策（ask_user 或 finish）。"""
        if self.status in ("waiting_answer", "waiting_confirm", "finished"):
            return self.get_state()

        if self.step_count >= self.max_steps:
            self.status = "finished"
            self.final_summary = self.build_finish_summary("已达到最大核查步数上限，结束核查")
            self.trace.append({
                "step": self.step_count + 1,
                "action": "finish",
                "keyword": "",
                "thought": "已达到最大核查步数上限",
                "detail": self.final_summary,
            })
            return self.get_state()

        decision = self._decide_next_action()
        self.step_count += 1
        action = decision["action"]

        if action == "ask_user":
            primary_kw = decision["keyword"]
            bundle_kws, bundle_clues = self._collect_clue_bundle(primary_kw)
            is_merged = len(bundle_kws) > 1

            for kw in bundle_kws:
                if normalize_term(kw) not in {normalize_term(k) for k in self.asked_keywords}:
                    self.asked_keywords.append(kw)
            # 合并后的一题只按 1 次追问计数
            self.question_count += 1
            self.asked_turn_count += 1
            self.turn_counter += 1

            if is_merged:
                question_text = _build_merged_clue_question(bundle_kws, bundle_clues)
                kw_display = "、".join(bundle_kws)
            else:
                question_text = decision["question"]
                kw_display = primary_kw

            req_quotes = {kw: self._quotes_for_keyword(kw) for kw in bundle_kws}
            self.current_question = {
                "turn_id": self.turn_counter,
                "keyword": primary_kw,
                "keywords": bundle_kws,
                "is_merged": is_merged,
                "req_quote": req_quotes.get(primary_kw, ""),
                "req_quotes": req_quotes,
                "question": question_text,
                "thought": decision["thought"],
                "clues": bundle_clues,
                "is_followup": False,
                "followup_count": 0,
                "first_answer": "",
            }
            self.status = "waiting_answer"
            self._active_turn_record = {"snapshot": self._capture_turn_snapshot()}
            self.trace.append({
                "step": self.step_count,
                "action": "ask_user",
                "keyword": kw_display,
                "thought": decision["thought"] + ("（共享同一线索句，合并为 1 次追问）" if is_merged else ""),
                "detail": f"向你追问：{question_text}",
            })
            return self.get_state()

        # finish
        self.status = "finished"
        self.final_summary = decision["summary"]
        self.trace.append({
            "step": self.step_count,
            "action": "finish",
            "keyword": "",
            "thought": decision["thought"],
            "detail": self.final_summary,
        })
        return self.get_state()

    def submit_answer(self, user_answer):
        """接收用户的真实回答：笼统肯定回答免费补充追问一次（不占 max_questions）；只提取有具体依据的经历，绝不编造。"""
        if self.status != "waiting_answer" or not self.current_question:
            raise RuntimeError("当前没有等待回答的追问")

        q_info = self.current_question
        answer = str(user_answer or "").strip()
        kw = q_info["keyword"]
        bundle_kws = list(q_info.get("keywords") or [kw])
        is_merged = len(bundle_kws) > 1
        kw_display = "、".join(bundle_kws)
        question = q_info["question"]
        followup_count = int(q_info.get("followup_count", 0))
        first_answer = str(q_info.get("first_answer", "")).strip()

        norm_ans = re.sub(r"[。！!？?，,\s]+", "", answer).lower()
        if not norm_ans or norm_ans in SKIP_ANSWERS:
            self.current_question = None
            # 跳过不占追问次数，但本题涉及的所有 kw 仍留在 asked_keywords 中，本轮不再重复问
            self.question_count = max(0, self.question_count - 1)
            self.consecutive_skips += 1
            for item_kw in bundle_kws:
                if item_kw not in self.skipped_keywords:
                    self.skipped_keywords.append(item_kw)
            self.trace.append({
                "step": self.step_count,
                "action": "skip_question",
                "keyword": kw_display,
                "thought": "用户选择跳过，不判定为无此经历；不占用追问次数，本轮不再重复询问该项",
                "detail": f"你选择了跳过「{kw_display}」（未判定为没有此经历，不占追问次数，本轮不再重复问）。",
            })
            self._finalize_active_turn(wrote_cards=False)
            if self.consecutive_skips >= self.max_consecutive_skips:
                self.status = "finished"
                self.final_summary = self.build_finish_summary("连续跳过，结束核查")
                self.trace.append({
                    "step": self.step_count,
                    "action": "finish",
                    "keyword": "",
                    "thought": "连续跳过，结束核查",
                    "detail": self.final_summary,
                })
                return self.get_state()
            self.status = "running"
            return self.step_until_pause()

        # 只要用户做了非跳过回答，连续跳过计数清零
        self.consecutive_skips = 0

        if norm_ans in PURE_NEGATIVE_ANSWERS:
            self.current_question = None
            for item_kw in bundle_kws:
                if item_kw not in self.negative_keywords:
                    self.negative_keywords.append(item_kw)
            self.trace.append({
                "step": self.step_count,
                "action": "parse_answer",
                "keyword": kw_display,
                "thought": "用户确认没有该项经历，严禁编造，保持经历卡不变",
                "detail": f"你的回答：「{answer}」→ 确认没有「{kw_display}」相关经历，不修改经历卡。",
            })
            self._finalize_active_turn(wrote_cards=False)
            self.status = "running"
            return self.step_until_pause()

        combined_answer = f"{first_answer}；补充说明：{answer}" if first_answer else answer
        parsed = None
        concrete = _has_concrete_action(answer) or (bool(first_answer) and _has_concrete_action(combined_answer))
        verdict = "vague" if _is_vague_positive_answer(answer) else ""

        if verdict != "vague":
            req_quote = " / ".join(
                f"{k}：{q_info.get('req_quotes', {}).get(k) or self._quotes_for_keyword(k)}"
                for k in bundle_kws
            ) if is_merged else (q_info.get("req_quote") or self._quotes_for_keyword(kw))
            prompt = EXTRACT_PROMPT % (kw_display, req_quote, question, combined_answer, self._format_cards_brief())
            raw = self._call_local_llm(prompt)
            parsed = _extract_json(raw)

            raw_verdict = str(parsed.get("verdict") or "").strip().lower()
            if raw_verdict in ("confirmed", "vague", "irrelevant", "negative"):
                verdict = raw_verdict
            else:
                if parsed.get("has_experience") is True:
                    verdict = "vague" if parsed.get("has_concrete_detail") is False else "confirmed"
                elif concrete:
                    verdict = "irrelevant"
                else:
                    verdict = "negative"

            if verdict == "vague" and concrete:
                verdict = "confirmed"

        if verdict == "negative":
            self.current_question = None
            for item_kw in bundle_kws:
                if item_kw not in self.negative_keywords:
                    self.negative_keywords.append(item_kw)
            reason = str((parsed or {}).get("reason") or f"确认没有「{kw_display}」相关经历，不修改经历卡。").strip()
            self.trace.append({
                "step": self.step_count,
                "action": "parse_answer",
                "keyword": kw_display,
                "thought": "用户确认没有该项经历，严禁编造，保持经历卡不变",
                "detail": f"你的回答：「{answer}」→ 确认没有「{kw_display}」相关经历（{reason}），不修改经历卡。",
            })
            self._finalize_active_turn(wrote_cards=False)
            self.status = "running"
            return self.step_until_pause()

        if verdict == "irrelevant":
            self.current_question = None
            for item_kw in bundle_kws:
                if item_kw not in self.irrelevant_keywords:
                    self.irrelevant_keywords.append(item_kw)
            reason = str((parsed or {}).get("reason") or "所述具体做法与当前目标技能要求不直接对应").strip()
            self.trace.append({
                "step": self.step_count,
                "action": "parse_answer",
                "keyword": kw_display,
                "thought": "回答描述了具体做法，但与当前目标技能不直接相关，暂不写入该技能",
                "detail": f"你的回答：「{answer}」→ 属于具体经历，但与「{kw_display}」不直接相关（{reason}），暂不写入经历卡。",
            })
            self._finalize_active_turn(wrote_cards=False)
            self.status = "running"
            return self.step_until_pause()

        if verdict == "vague":
            if followup_count == 0:
                followup_q = (
                    f"你刚才回答「{answer}」偏笼统，暂时不能生成写卡提议。"
                    f"请补充一下：你在哪个项目或经历里用过「{kw_display}」，具体做了什么？"
                )
                self.current_question = {
                    "turn_id": q_info.get("turn_id", self.turn_counter),
                    "keyword": kw,
                    "keywords": bundle_kws,
                    "is_merged": is_merged,
                    "req_quote": q_info.get("req_quote") or self._quotes_for_keyword(kw),
                    "req_quotes": q_info.get("req_quotes") or {k: self._quotes_for_keyword(k) for k in bundle_kws},
                    "question": followup_q,
                    "thought": "回答偏笼统，缺少具体做法，免费补充追问一次（不占 max_questions）",
                    "clues": q_info.get("clues", []),
                    "is_followup": True,
                    "followup_count": 1,
                    "first_answer": answer,
                }
                self.status = "waiting_answer"
                self.trace.append({
                    "step": self.step_count,
                    "action": "followup_ask",
                    "keyword": kw_display,
                    "thought": "回答偏笼统，未说明具体做法，不生成写卡提议，免费补充追问一次（不占 max_questions）",
                    "detail": f"你的回答：「{answer}」→ 回答偏笼统，补充追问：{followup_q}",
                })
                return self.get_state()

            self.current_question = None
            self.trace.append({
                "step": self.step_count,
                "action": "parse_answer",
                "keyword": kw_display,
                "thought": "补充回答仍偏笼统，缺少具体做法，暂不生成写卡提议",
                "detail": f"你的补充回答：「{answer}」仍偏笼统、缺少具体做法，暂不修改经历卡。",
            })
            self._finalize_active_turn(wrote_cards=False)
            self.status = "running"
            return self.step_until_pause()

        self.current_question = None
        turn_id = q_info.get("turn_id", self.turn_counter)
        clues = q_info.get("clues", [])
        clue_keys = [
            (c["card_id"], c.get("matched_sentence") or c.get("snippet", ""))
            for c in clues
        ]
        reason = str((parsed or {}).get("reason") or f"依据你的回答「{combined_answer}」提取").strip()

        # 重复依据提示仅用于跨题（turn_id != current_turn_id）；合并题内部逐个勾选绝不重复弹提示
        dup_keywords = find_duplicate_evidence(
            combined_answer, clue_keys, self.written_evidences, current_turn_id=turn_id
        )
        dup_warning = ""
        if dup_keywords:
            dup_warning = (
                f"【重复依据提示】这条依据已用于「{'、'.join(dup_keywords)}」，"
                f"是否仍要写入「{kw_display}」？"
            )
            self.trace.append({
                "step": self.step_count,
                "action": "duplicate_notice",
                "keyword": kw_display,
                "thought": "纯代码检测到跨题重复依据，仅提示不拦截，由用户决定是否继续写入",
                "detail": dup_warning,
            })

        if is_merged:
            merged_items = []
            for item_kw in bundle_kws:
                # 合并题按 keyword 严格隔离建议卡：每个 keyword 只建议它自己预扫命中的经历卡
                item_clues = self.clues_by_keyword.get(normalize_term(item_kw), [])
                sug_cids = list(dict.fromkeys(c["card_id"] for c in item_clues))
                sug_cid = sug_cids[0] if len(sug_cids) == 1 else ""
                ex_warns = {}
                for c in self.cards:
                    info = describe_card_skill_change(self.cards, c["id"], item_kw)
                    if info["exists"]:
                        ex_warns[c["id"]] = info
                merged_items.append({
                    "keyword": item_kw,
                    "skill_name": item_kw,
                    "req_quote": (q_info.get("req_quotes") or {}).get(item_kw) or self._quotes_for_keyword(item_kw),
                    "card_id": sug_cid,
                    "suggested_card_ids": sug_cids,
                    "existing_warnings": ex_warns,
                })
            preview_msg = (
                f"本合并题涉及 {len(bundle_kws)} 个岗位要求（{kw_display}），"
                "请逐个勾选成立的技能，并分别为其选定经历卡（支持多选）与熟练度档位。"
            )
            all_sug_cids = []
            for it in merged_items:
                for cid in it["suggested_card_ids"]:
                    if cid not in all_sug_cids:
                        all_sug_cids.append(cid)
            self.pending_update = {
                "turn_id": turn_id,
                "is_merged": True,
                "keyword": kw,
                "keywords": bundle_kws,
                "items": merged_items,
                "req_quote": q_info.get("req_quote") or "",
                "card_id": merged_items[0]["card_id"],
                "suggested_card_ids": all_sug_cids,
                "skill_name": kw_display,
                "level": "",
                "preview_message": preview_msg,
                "existing_warnings": {},
                "duplicate_keywords": dup_keywords,
                "duplicate_warning": dup_warning,
                "clue_keys": clue_keys,
                "user_answer": combined_answer,
                # 合并题的“依据”直接显示并保存用户完整回答，绝不采用模型截断后的第一句摘要
                "reason": combined_answer,
            }
        else:
            skill_name = kw
            suggested_card_id = suggest_card_id(combined_answer, kw, self.cards, self.clues_by_keyword)
            suggested_card_ids = suggest_card_ids(
                combined_answer, kw, self.cards, self.clues_by_keyword, question_clues=clues
            )
            existing_warnings = {}
            for c in self.cards:
                info = describe_card_skill_change(self.cards, c["id"], skill_name)
                if info["exists"]:
                    existing_warnings[c["id"]] = info

            if suggested_card_ids:
                preview_msg = (
                    f"拟写入技能「{skill_name}」（建议卡：{'、'.join(suggested_card_ids)}；"
                    "支持选一张或多张卡，请显式输入编号并为每张卡分别选择熟练度）"
                )
            else:
                preview_msg = (
                    f"拟写入技能「{skill_name}」（未能自动确定经历卡，请手动选择目标经历卡与熟练度档位）"
                )

            self.pending_update = {
                "turn_id": turn_id,
                "is_merged": False,
                "keyword": kw,
                "keywords": [kw],
                "req_quote": q_info.get("req_quote") or self._quotes_for_keyword(kw),
                "card_id": suggested_card_id,
                "suggested_card_ids": suggested_card_ids,
                "skill_name": skill_name,
                "level": "",
                "preview_message": preview_msg,
                "existing_warnings": existing_warnings,
                "duplicate_keywords": dup_keywords,
                "duplicate_warning": dup_warning,
                "clue_keys": clue_keys,
                "user_answer": combined_answer,
                "reason": reason,
            }

        self.status = "waiting_confirm"
        shown_reason = self.pending_update["reason"]
        self.trace.append({
            "step": self.step_count,
            "action": "parse_answer",
            "keyword": kw_display,
            "thought": "已核实用户提供了具体经历细节，生成待确认提议，由用户亲手定卡与定档后再备份写卡",
            "detail": f"{preview_msg}（依据：{shown_reason}）",
        })
        return self.get_state()

    def confirm_update(self, approve=True, card_id=None, skill_name=None, level=None, selections=None):
        """用户确认或放弃拟修改（同时支持单题确认与合并题多 keyword 逐项勾选确认）。"""
        if self.status != "waiting_confirm" or not self.pending_update:
            raise RuntimeError("当前没有待确认的经历卡修改")

        proposal = self.pending_update
        kw_display = "、".join(proposal.get("keywords") or [proposal["keyword"]])

        if not approve:
            self.pending_update = None
            target_desc = f"「{proposal['card_id']}」" if proposal.get("card_id") else "经历卡"
            self.trace.append({
                "step": self.step_count,
                "action": "skip_update",
                "keyword": kw_display,
                "thought": "用户放弃了本次修改",
                "detail": f"已取消对{target_desc}的修改，原经历卡保持不变。",
            })
            self._finalize_active_turn(wrote_cards=False)
            self.status = "running"
            return self.step_until_pause()

        valid_ids = {c["id"] for c in self.cards}

        if proposal.get("is_merged") or selections is not None:
            if selections is None:
                raise ValueError("确认时请提供已选择的卡片与技能列表（selections）。")
            allowed_kws = {normalize_term(k): k for k in (proposal.get("keywords") or [proposal["keyword"]])}
            cleaned = []
            for sel in selections:
                raw_kw = sel.get("keyword") or proposal["keyword"]
                sel_kw = allowed_kws.get(normalize_term(raw_kw))
                if not sel_kw:
                    raise ValueError(f"无效的技能项：{raw_kw}")
                sel_cid = str(sel.get("card_id") or "").strip()
                sel_lvl = str(sel.get("level") or "").strip()
                if sel_cid not in valid_ids:
                    raise ValueError(f"技能「{sel_kw}」尚未选择有效的经历卡。")
                if sel_lvl not in VALID_LEVELS:
                    raise ValueError(f"技能「{sel_kw}」写入「{sel_cid}」时必须明确选择熟练度：「做过」或「只用过一下」。")
                cleaned.append({"keyword": sel_kw, "card_id": sel_cid, "level": sel_lvl})

            if not cleaned:
                self.pending_update = None
                self.trace.append({
                    "step": self.step_count,
                    "action": "skip_update",
                    "keyword": kw_display,
                    "thought": "未选择任何写入项，保持经历卡不变",
                    "detail": f"「{kw_display}」未选择任何写入项，原经历卡保持不变。",
                })
                self._finalize_active_turn(wrote_cards=False)
                self.status = "running"
                return self.step_until_pause()

            # 校验全通过后再消费 pending_update；每张卡分别备份、分别写入
            self.pending_update = None
            old_score = self.current_score
            change_msgs = []
            backup_paths = []
            actually_written = []
            for sel in cleaned:
                updated_cards, change_info, bpath = backup_and_save_card_update(
                    self.cards_path,
                    sel["card_id"],
                    sel["keyword"],
                    sel["level"],
                    backup_dir=self.backup_dir,
                )
                self.cards = updated_cards
                if bpath:
                    backup_paths.append(bpath)
                change_msgs.append(change_info["message"])
                # 仅在实际落盘发生变更时记录已写依据，noop 不得污染结束语和重复依据检测
                if change_info.get("changed"):
                    actually_written.append(sel)
                    self.written_evidences.append({
                        "turn_id": proposal.get("turn_id"),
                        "keyword": sel["keyword"],
                        "card_id": sel["card_id"],
                        "level": sel["level"],
                        "answer_text": proposal.get("user_answer", ""),
                        "clue_keys": list(proposal.get("clue_keys") or []),
                    })

            self.rows, _ = analyze(self.reqs, self.cards, mode=self.mode, verbose=False)
            self.current_score, _ = final_score([], self.rows)
            self._prescan_all_lost_items(record_trace=False)

            backup_note = f"（已分别自动备份 {len(backup_paths)} 份）" if backup_paths else ""
            unique_kws = list(dict.fromkeys(s["keyword"] for s in cleaned))
            self.trace.append({
                "step": self.step_count,
                "action": "confirm_update",
                "keyword": "、".join(unique_kws),
                "thought": "经用户逐卡选档并分别确认后，逐卡自动备份并写入更新，重新计分",
                "detail": (
                    " ".join(change_msgs) + f"{backup_note} "
                    f"重新算分：{old_score} 分 → {self.current_score} 分。"
                ),
                "backup_path": backup_paths[0] if backup_paths else None,
                "backup_paths": backup_paths,
            })
            written_summary = "、".join(
                f"{s['keyword']}→{s['card_id']}（{s['level']}）" for s in actually_written
            )
            self._finalize_active_turn(
                wrote_cards=bool(backup_paths),
                restore_backup_path=backup_paths[0] if backup_paths else None,
                written_summary=written_summary,
            )
            self.status = "running"
            return self.step_until_pause()

        final_card_id = str(card_id if card_id is not None else proposal["card_id"]).strip()
        # 写入技能名锁定为本题 keyword，不允许模型或外部改写成其他技能名
        final_skill = proposal["keyword"]
        final_level = str(level or "").strip()

        if final_card_id not in valid_ids:
            raise ValueError("请先选择要写入哪张经历卡（必须是已有经历卡编号）。")
        if final_level not in VALID_LEVELS:
            raise ValueError("请明确选择熟练度档位：「做过」或「只用过一下」。")
        if not final_skill:
            raise ValueError("技能名不能为空。")

        # 校验通过后再消费 pending_update 并执行自动备份写盘
        self.pending_update = None
        old_score = self.current_score
        updated_cards, change_info, backup_path = backup_and_save_card_update(
            self.cards_path,
            final_card_id,
            final_skill,
            final_level,
            backup_dir=self.backup_dir,
        )
        self.cards = updated_cards
        if change_info.get("changed"):
            self.written_evidences.append({
                "turn_id": proposal.get("turn_id"),
                "keyword": final_skill,
                "card_id": final_card_id,
                "level": final_level,
                "answer_text": proposal.get("user_answer", ""),
                "clue_keys": list(proposal.get("clue_keys") or []),
            })
        self.rows, _ = analyze(self.reqs, self.cards, mode=self.mode, verbose=False)
        self.current_score, _ = final_score([], self.rows)
        self._prescan_all_lost_items(record_trace=False)

        backup_note = f"（已自动备份至 {os.path.basename(backup_path)}）" if backup_path else ""
        self.trace.append({
            "step": self.step_count,
            "action": "confirm_update",
            "keyword": proposal["keyword"],
            "thought": "经用户明确选卡、选档并确认后，自动备份原卡、写入更新并重新计分",
            "detail": (
                f"{change_info['message']}{backup_note} "
                f"重新算分：{old_score} 分 → {self.current_score} 分。"
            ),
            "backup_path": backup_path,
        })
        self._finalize_active_turn(
            wrote_cards=bool(backup_path),
            restore_backup_path=backup_path,
            written_summary=f"{final_skill}→{final_card_id}（{final_level}）" if change_info.get("changed") else "",
        )
        self.status = "running"
        return self.step_until_pause()

    def get_state(self):
        return {
            "status": self.status,
            "model": self.model,
            "mode": self.mode,
            "initial_score": self.initial_score,
            "current_score": self.current_score,
            "rows": self.rows,
            "cards": self.cards,
            "current_question": self.current_question,
            "pending_update": self.pending_update,
            "final_summary": self.final_summary,
            "trace": self.trace,
            "question_count": self.question_count,
            "max_questions": self.max_questions,
            "skipped_keywords": list(self.skipped_keywords),
            "can_rollback": self.rollback_info()["can_rollback"],
            "rollback_info": self.rollback_info(),
        }


class _CliRollbackSignal(Exception):
    """CLI 在回答/选卡/选档任意提示处输入“返回”时触发回退上一题。"""


def _cli_handle_rollback(session, input_fn=input, print_fn=print):
    res = session.rollback_previous(confirm_undo_write=False)
    if res["needs_confirm"]:
        print_fn(res["message"])
        print_fn("是否撤销上一题写卡并从备份还原？(y/N)")
        yn = str(input_fn("> ")).strip().lower()
        if yn in ("y", "yes"):
            res = session.rollback_previous(confirm_undo_write=True)
            print_fn(res["message"])
        else:
            print_fn("已放弃：撤销上一题写卡 → 保留当前进度")
        return session.get_state()
    print_fn(res["message"])
    return res["state"]


def _cli_pick_cards_and_levels(cards, skill_name, suggested_cards, input_fn=input, print_fn=print):
    """选卡支持单选或多选（如 1,3 或 1 3），禁止直接回车采用建议；每张卡分别选档、分别确认；任意提示输入“返回”回退上一题。"""
    sug_list = list(suggested_cards or [])
    sug_text = "、".join(sug_list) if sug_list else "未确定（需你手动指定）"
    print_fn(f"建议经历卡：{sug_text}")
    print_fn("可选经历卡：")
    for idx, c in enumerate(cards, 1):
        mark = "（建议）" if c["id"] in sug_list else ""
        print_fn(f"  {idx}. {c['id']} — {c.get('title', '')}{mark}")
    print_fn("  0. 跳过/放弃此项")

    chosen_card_ids = None
    while chosen_card_ids is None:
        print_fn("请选择写入哪张卡（可输多个编号如 1,3 或 1 3；禁止直接回车；0 放弃；输入“返回”回到上一题）：")
        raw_card = str(input_fn("> ")).strip()
        if raw_card == "返回":
            raise _CliRollbackSignal()
        status, indices = parse_card_selection_input(raw_card, len(cards))
        if status == "cancel":
            print_fn(f"已放弃：{skill_name} → 未选卡")
            return []
        if status == "empty":
            print_fn("选卡不允许直接回车采用建议，必须输入编号（如 1 或 1,3），或输入 0 放弃。")
            continue
        if status == "invalid":
            print_fn(f"输入无效，请输入 1~{len(cards)} 之间的编号（多选可用逗号或空格分隔），或输入 0 放弃。")
            continue
        chosen_card_ids = [cards[i - 1]["id"] for i in indices]

    confirmed_entries = []
    for pos, cid in enumerate(chosen_card_ids, 1):
        if len(chosen_card_ids) > 1:
            print_fn(f"\n正在为第 {pos}/{len(chosen_card_ids)} 张卡「{cid}」选择「{skill_name}」熟练度：")
        print_fn("请选择熟练度档位（必须明确输入 1 或 2，不允许直接回车；输入“返回”回到上一题）：")
        print_fn("  1. 做过")
        print_fn("  2. 只用过一下")
        print_fn("  0. 跳过这张卡")

        chosen_level = None
        skip_card = False
        while chosen_level is None:
            print_fn(f"请输入「{cid}」的熟练度（1=做过，2=只用过一下，0=跳过这张卡，输入“返回”回退上一题）：")
            raw_level = str(input_fn("> ")).strip()
            if raw_level == "返回":
                raise _CliRollbackSignal()
            if raw_level == "0":
                skip_card = True
                break
            if raw_level == "1":
                chosen_level = "做过"
            elif raw_level == "2":
                chosen_level = "只用过一下"
            else:
                print_fn("熟练度必须明确输入 1 或 2（不允许回车默认），或输入 0 跳过这张卡。")

        if skip_card:
            print_fn(f"已放弃：{skill_name} → {cid}")
            continue

        change_preview = describe_card_skill_change(cards, cid, skill_name, chosen_level)
        if change_preview["exists"]:
            print_fn(change_preview["warning"])

        print_fn(f"即将向「{cid}」写入「{skill_name}（{chosen_level}）」，确认自动备份并写回？(y/N，输入“返回”回退上一题)")
        yn = str(input_fn("> ")).strip().lower()
        if yn == "返回":
            raise _CliRollbackSignal()
        if yn in ("y", "yes"):
            confirmed_entries.append({"keyword": skill_name, "card_id": cid, "level": chosen_level})
        else:
            print_fn(f"已放弃：{skill_name} → {cid}（{chosen_level}）")

    return confirmed_entries


def _cli_prompt_confirm(state, input_fn=input, print_fn=print):
    """命令行交互选择目标经历卡与熟练度（支持多卡、逐卡选档确认，支持同线索合并题逐项勾选，支持输入“返回”）。"""
    p = state["pending_update"]
    cards = state["cards"]

    if p.get("is_merged"):
        print_fn(f"\n本合并题对应 {len(p['items'])} 个岗位要求，请逐个勾选是否成立：")
        print_fn(f"依据：{p['reason']}")
        if p.get("duplicate_warning"):
            print_fn(p["duplicate_warning"])
        selections = []
        for idx, item in enumerate(p["items"], 1):
            print_fn(f"\n[{idx}/{len(p['items'])}] 技能：{item['skill_name']}")
            if item.get("req_quote"):
                print_fn(f"岗位要求原句（请对照确认是否一回事）：{item['req_quote']}")
            print_fn("这项是否成立并写入经历卡？(y/N，输入“返回”回退上一题)")
            pick = str(input_fn("> ")).strip().lower()
            if pick == "返回":
                raise _CliRollbackSignal()
            if pick not in ("y", "yes"):
                print_fn(f"已放弃：{item['skill_name']} → 未写入")
                continue
            entries = _cli_pick_cards_and_levels(
                cards,
                item["skill_name"],
                item.get("suggested_card_ids") or ([item["card_id"]] if item.get("card_id") else []),
                input_fn=input_fn,
                print_fn=print_fn,
            )
            selections.extend(entries)
        if not selections:
            return False, None, None, []
        return True, None, None, selections

    sug_cards = p.get("suggested_card_ids") or ([p["card_id"]] if p.get("card_id") else [])
    print_fn(f"\n拟更新技能：{p['skill_name']}")
    if p.get("req_quote"):
        print_fn(f"岗位要求原句（请对照确认是否一回事）：{p['req_quote']}")
    print_fn(f"依据：{p['reason']}")
    if p.get("duplicate_warning"):
        print_fn(p["duplicate_warning"])

    entries = _cli_pick_cards_and_levels(
        cards, p["skill_name"], sug_cards, input_fn=input_fn, print_fn=print_fn
    )
    if not entries:
        return False, None, None, None
    return True, None, None, entries


def run_cli(
    reqs_path="libang_reqs.json",
    cards_path="cards.json",
    model=None,
    max_questions=5,
    session=None,
    input_fn=input,
    print_fn=print,
    example=False,
    llm_fn=None,
    backup_dir=None,
    temp_dir=None,
):
    using_example = bool(example or is_protected_example_cards_path(cards_path))
    if session is None:
        with open(reqs_path, encoding="utf-8-sig") as f:
            reqs = json.load(f)
        effective_cards_path = cards_path
        effective_backup_dir = backup_dir
        if using_example:
            src_example = cards_path if is_protected_example_cards_path(cards_path) else EXAMPLE_CARDS_PATH
            effective_cards_path, tmp_bdir = prepare_example_cards_copy(src_example, temp_dir=temp_dir)
            effective_backup_dir = backup_dir or tmp_bdir
            print_fn(
                f"[示例模式] 已从 {os.path.basename(src_example)}（配套档案 {EXAMPLE_PROFILE_PATH}）创建临时副本："
                f"{effective_cards_path}；本次写卡仅落临时副本，绝不改动 cards.json 或 cards.example.json。"
            )
        session = RecoveryAgentSession(
            reqs,
            cards_path=effective_cards_path,
            model=model,
            max_questions=max_questions,
            llm_fn=llm_fn,
            backup_dir=effective_backup_dir,
        )

    print_fn(f"=== 本地核查 Agent 启动（模型：{session.model}，卡文件：{session.cards_path}）===")
    print_fn(f"初始匹配度：{session.initial_score} 分\n")

    state = session.step_until_pause()
    shown_trace = 0
    while True:
        for item in state["trace"][shown_trace:]:
            print_fn(f"[第{item['step']}步 {item['action']}] {item['detail']}")
            if item.get("thought"):
                print_fn(f"    思考(thought)：{item['thought']}")
        shown_trace = len(state["trace"])

        if state["status"] == "finished":
            print_fn(f"\n=== 核查结束：{state['final_summary']} ===")
            print_fn(f"最终匹配度：{state['current_score']} 分（初始 {state['initial_score']} 分）")
            return state

        if state["status"] == "waiting_answer":
            q = state["current_question"]
            prefix = "Agent 补充追问（不占次数）" if q.get("is_followup") else "Agent 追问"
            kw_title = "、".join(q.get("keywords") or [q["keyword"]])
            print_fn(f"\n{prefix}（{kw_title}）：{q['question']}")
            print_fn("你的回答（如实作答；直接回车跳过且不占次数；输入“没做过”确认无此经历；输入“返回”回到上一题）：")
            ans = str(input_fn("> ")).strip()
            if ans == "返回":
                state = _cli_handle_rollback(session, input_fn=input_fn, print_fn=print_fn)
                continue
            state = session.submit_answer(ans)
        elif state["status"] == "waiting_confirm":
            try:
                approve, chosen_card, chosen_level, selections = _cli_prompt_confirm(
                    state, input_fn=input_fn, print_fn=print_fn
                )
            except _CliRollbackSignal:
                state = _cli_handle_rollback(session, input_fn=input_fn, print_fn=print_fn)
                continue
            state = session.confirm_update(
                approve=approve,
                card_id=chosen_card,
                level=chosen_level,
                selections=selections,
            )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="求职助手：打分后本地核查 Agent（命令行模式）")
    parser.add_argument("--reqs", default="libang_reqs.json", help="岗位要求 JSON 路径")
    parser.add_argument("--cards", default="cards.json", help="经历卡 JSON 路径（默认 cards.json）")
    parser.add_argument(
        "--example",
        action="store_true",
        help="使用虚构示例卡（cards.example.json，自动复制到临时副本，绝不改动 cards.json 或 cards.example.json）",
    )
    parser.add_argument("--model", default=None, help="本地 Ollama 模型名（默认读 AGENT_MODEL / OLLAMA_MODEL）")
    parser.add_argument("--max-questions", type=int, default=5, help="最多追问轮数（默认 5）")
    args = parser.parse_args()
    if args.max_questions < 1:
        parser.error("--max-questions 必须大于等于 1")
    run_cli(
        reqs_path=args.reqs,
        cards_path=args.cards,
        model=args.model,
        max_questions=args.max_questions,
        example=args.example,
    )
