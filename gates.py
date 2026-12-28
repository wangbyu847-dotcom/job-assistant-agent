import json
import os
import re

DEFAULT_PROFILE_PATH = "profile.json"

ENGLISH_LEVEL_RANK = {
    "没过四级": 0,
    "四级": 1,
    "六级": 2,
}
ENGLISH_RANK_LABEL = {
    0: "没过四级",
    1: "四级（CET-4）",
    2: "六级（CET-6）",
}

DEFAULT_PROFILE = {
    "years_of_experience": 0,
    "english_level": "没过四级",
    "english_fluent": False,
}

# 整行级放宽词：出现在同行任意分句，表示对该行硬门槛可放宽（如“3年以上经验，优秀应届可放宽”）
LINE_RELAX = ["放宽"]
# 分句级软化词：仅放行同一分句内的要求，避免“3年以上经验，Python优先”被整行误放行
CLAUSE_SOFT = ["优先", "加分"]
# 豁免否定词：如“不要求四级”“无需CET-4”不误拦
EXEMPT = ["不要求", "无需", "无须", "不限", "不做要求", "无硬性要求"]

# 英语证书与流利度识别（方案 E1：证书与口语工作语言解耦）
CET6_RE = re.compile(r"(?<![A-Za-z])CET[\s\-]?6(?!\d)|六级")
CET4_RE = re.compile(r"(?<![A-Za-z])CET[\s\-]?4(?!\d)|四级|(?<![A-Za-z])CET(?![A-Za-z0-9]|[\s\-]?6)")
ENGLISH_CONTEXT_WORDS = ("英语", "英文", "ENGLISH")
NON_ENGLISH_LANG_WORDS = ("普通话", "中文", "汉语", "粤语")


def _clause_requires_english_fluency(clause, full_line):
    if "英语流利" in clause or "英文流利" in clause:
        return True
    if "工作语言" in clause:
        if any(w in clause for w in NON_ENGLISH_LANG_WORDS):
            return False
        line_upper = full_line.upper()
        return any(w in line_upper for w in ENGLISH_CONTEXT_WORDS)
    return False

# 仅匹配 1~99 年（避免误伤 2026年及以上 / 2024-2026年 等年份），支持 10年以上 / 3年+ / 至少2年 / 三年以上 / 3-5年
YEARS = re.compile(
    r"(?<!\d)([1-9]\d?(?!\d)|[一二两三四五六七八九十]+)\s*年(?:以上|及以上|\+)"
    r"|至少\s*([1-9]\d?(?!\d)|[一二两三四五六七八九十]+)\s*年"
    r"|(?<!\d)([1-9]\d?)\s*[-~～至到]\s*[1-9]\d?(?!\d)\s*年"
)
CLAUSE_SPLIT = re.compile(r"[，,；;。！？!?]+")

_CN_DIGIT = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


def _parse_cn_or_int(token):
    t = str(token or "").strip()
    if not t:
        return None
    if t.isdigit():
        return int(t)
    if t == "十":
        return 10
    if "十" in t:
        left, right = t.split("十", 1)
        tens = _CN_DIGIT.get(left, 1) if left else 1
        ones = _CN_DIGIT.get(right, 0) if right else 0
        return tens * 10 + ones
    if len(t) == 1 and t in _CN_DIGIT:
        return _CN_DIGIT[t]
    return None


def _format_years(val):
    num = float(val)
    if num.is_integer():
        return str(int(num))
    return f"{num:g}"


def normalize_profile(raw):
    if not isinstance(raw, dict):
        raise ValueError("个人档案必须是 JSON 对象。")
    years_raw = raw.get("years_of_experience", 0)
    try:
        years = float(years_raw)
    except (TypeError, ValueError):
        raise ValueError(f"无效的工作年限：{years_raw}")
    if years < 0:
        raise ValueError(f"工作年限不能小于 0：{years_raw}")
    if years.is_integer():
        years = int(years)

    eng_level = str(raw.get("english_level", "没过四级")).strip()
    if eng_level not in ENGLISH_LEVEL_RANK:
        raise ValueError(
            f"无效的英语成绩「{eng_level}」，可选值：{' / '.join(ENGLISH_LEVEL_RANK.keys())}"
        )

    eng_fluent = bool(raw.get("english_fluent", False))
    return {
        "years_of_experience": years,
        "english_level": eng_level,
        "english_fluent": eng_fluent,
    }


def format_profile_summary(profile):
    prof = normalize_profile(profile)
    fluent_text = "英语可作工作语言" if prof["english_fluent"] else "英语不可作工作语言"
    return f"{_format_years(prof['years_of_experience'])} 年经验、{prof['english_level']}、{fluent_text}"


def _resolve_profile_path(path=None):
    target = DEFAULT_PROFILE_PATH if path is None else path
    if not os.path.isabs(target) and not os.path.exists(target):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        candidate = os.path.join(base_dir, target)
        if os.path.exists(candidate):
            return os.path.abspath(candidate)
    return os.path.abspath(target)


def load_profile_with_meta(path=None, allow_missing_default=True):
    """读取个人档案并返回 (profile_dict, used_default)。未找到且允许回退时按默认档案执行并打印提示。"""
    resolved = _resolve_profile_path(path)
    if not os.path.exists(resolved):
        if allow_missing_default:
            print(
                f"提示：未找到个人档案 {resolved}，暂按默认档案"
                f"（{format_profile_summary(DEFAULT_PROFILE)}）检查门槛；可参考 profile.example.json 创建。",
                flush=True,
            )
            return dict(DEFAULT_PROFILE), True
        raise FileNotFoundError(f"未找到个人档案文件：{resolved}")

    with open(resolved, encoding="utf-8-sig") as f:
        data = json.load(f)
    return normalize_profile(data), False


def load_profile(path=None, allow_missing_default=True):
    profile, _ = load_profile_with_meta(path=path, allow_missing_default=allow_missing_default)
    return profile


def _is_soft_or_exempt(clause):
    return any(word in clause for word in CLAUSE_SOFT) or any(word in clause for word in EXEMPT)


def check_gates(jd, profile=None, profile_path=None, allow_missing_default=True):
    """对照个人档案检查硬性年限与英语门槛，返回未通过项列表（附档案值与岗位要求对比文案）。"""
    if profile is not None:
        prof = normalize_profile(profile)
    else:
        prof = load_profile(path=profile_path, allow_missing_default=allow_missing_default)

    user_years = prof["years_of_experience"]
    user_eng_level = prof["english_level"]
    user_eng_rank = ENGLISH_LEVEL_RANK[user_eng_level]
    user_fluent = prof["english_fluent"]

    # 跳过已识别的开头公司/产品介绍段，避免“成立10年以上”这类公司介绍误拦为个人年限门槛
    from parse import get_skipped_intro_lines
    intro_skip_set = set(get_skipped_intro_lines(jd))

    failed = []
    for raw_line in jd.splitlines():
        line = raw_line.strip()
        if not line or line in intro_skip_set:
            continue
        if any(word in line for word in LINE_RELAX):
            continue

        req_years = None
        req_cert_rank = 0
        req_fluent = False

        for clause in CLAUSE_SPLIT.split(line):
            clause = clause.strip()
            if not clause or _is_soft_or_exempt(clause):
                continue

            for m in YEARS.finditer(clause):
                num_tok = m.group(1) or m.group(2) or m.group(3)
                parsed_y = _parse_cn_or_int(num_tok)
                if parsed_y is not None:
                    req_years = parsed_y if req_years is None else max(req_years, parsed_y)

            clause_upper = clause.upper()
            if CET6_RE.search(clause_upper):
                req_cert_rank = max(req_cert_rank, 2)
            elif CET4_RE.search(clause_upper):
                req_cert_rank = max(req_cert_rank, 1)

            if _clause_requires_english_fluency(clause, line):
                req_fluent = True

        if req_years is not None and user_years < req_years:
            actual_str = f"{_format_years(user_years)} 年经验"
            req_str = f"{req_years}年以上"
            failed.append({
                "name": "年限",
                "passed": False,
                "quote": line,
                "required": req_str,
                "actual": actual_str,
                "comparison": f"你的档案：{actual_str}；岗位要求：{req_str}",
            })

        cert_failed = req_cert_rank > 0 and user_eng_rank < req_cert_rank
        fluent_failed = req_fluent and not user_fluent
        if cert_failed or fluent_failed:
            actual_parts = []
            req_parts = []
            if cert_failed:
                actual_parts.append(user_eng_level)
                req_parts.append(f"{ENGLISH_RANK_LABEL[req_cert_rank]}及以上")
            if fluent_failed:
                actual_parts.append("英语不可作工作语言")
                req_parts.append("英语流利 / 可作工作语言")
            actual_str = "、".join(actual_parts)
            req_str = "、".join(req_parts)
            failed.append({
                "name": "英语",
                "passed": False,
                "quote": line,
                "required": req_str,
                "actual": actual_str,
                "comparison": f"你的档案：{actual_str}；岗位要求：{req_str}",
            })

    return failed


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="求职助手：硬性门槛检查（命令行示例）")
    parser.add_argument("--example", action="store_true", help="使用虚构示例档案 profile.example.json")
    parser.add_argument("--profile", default=None, help="自定义个人档案 JSON 路径")
    args = parser.parse_args()
    target_profile = "profile.example.json" if args.example else args.profile

    jd = """1. 3年以上Python开发经验
2. 有5年以上经验者优先
3. 英语CET-6及以上
4. 能阅读英文技术文档"""
    for gate in check_gates(jd, profile_path=target_profile):
        print(gate["name"], "不过 |", gate["comparison"], "| 原话：", gate["quote"])
