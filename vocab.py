import json
import os
import re

DEFAULT_VOCAB_PATH = "skills_vocab-v2-2026-12-28.json"

_CN_RE = re.compile(r"[\u4e00-\u9fff]")
_ASCII_LETTER_RE = re.compile(r"[A-Za-z]")
_VOCAB_CACHE = {}


def has_chinese(text):
    return bool(_CN_RE.search(str(text or "")))


def is_pure_english_line(line):
    """整行不含中文字符且包含英文字母时，视作纯英文行（触发 english_caution 防护）。"""
    s = str(line or "")
    return bool(_ASCII_LETTER_RE.search(s)) and not has_chinese(s)


def _resolve_vocab_path(path=DEFAULT_VOCAB_PATH):
    if not os.path.isabs(path) and not os.path.exists(path):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        candidate = os.path.join(base_dir, path)
        if os.path.exists(candidate):
            return os.path.abspath(candidate)
    return os.path.abspath(path)


def _compile_english_pattern(word):
    """纯英文/数字/符号词按 match_rule 编译：前后不能紧挨英文字母，不区分大小写。"""
    parts = [re.escape(p) for p in re.split(r"\s+", word.strip()) if p]
    body = r"\s+".join(parts)
    return re.compile(r"(?<![A-Za-z])" + body + r"(?![A-Za-z])", re.IGNORECASE)


def load_vocab(path=DEFAULT_VOCAB_PATH):
    """加载技能词表，并按原样大小写剔除 risky 里的词（保留 React、剔除 ReAct 及精确重合词）。"""
    resolved = _resolve_vocab_path(path)
    if resolved in _VOCAB_CACHE:
        return _VOCAB_CACHE[resolved]

    with open(resolved, encoding="utf-8-sig") as f:
        data = json.load(f)

    groups = data.get("groups") or []
    raw_words = [str(w).strip() for g in groups for w in (g.get("words") or []) if str(w).strip()]
    # 按原样大小写精确比对 risky：确保 ReAct 不会误杀 React，同时剔除精确重合的 量化/标注/合规/告警
    risky_exact = {
        str(item.get("word", "")).strip()
        for item in (data.get("risky") or [])
        if str(item.get("word", "")).strip()
    }
    english_caution_lower = {
        str(w).strip().lower()
        for w in (data.get("english_caution") or [])
        if str(w).strip()
    }

    active_entries = []
    removed_risky = []
    for g_idx, grp in enumerate(groups):
        cat = str(grp.get("category", "")).strip()
        direction = str(grp.get("direction", "")).strip()
        for raw_w in grp.get("words") or []:
            w = str(raw_w).strip()
            if not w:
                continue
            if w in risky_exact:
                removed_risky.append(w)
                continue
            cn_flag = has_chinese(w)
            active_entries.append({
                "word": w,
                "category": cat,
                "direction": direction,
                "group_index": g_idx,
                "has_cn": cn_flag,
                "needle_cn": re.sub(r"\s+", "", w).lower() if cn_flag else "",
                "pattern_en": None if cn_flag else _compile_english_pattern(w),
                "is_english_caution": w.lower() in english_caution_lower,
                "sort_len": len(re.sub(r"\s+", "", w)) if cn_flag else len(w),
            })

    # 按有效长度降序排列：长词优先命中并占位，避免 大模型API 被重复拆成 大模型 + API
    active_entries.sort(key=lambda e: (-e["sort_len"], -len(e["word"]), e["group_index"]))

    vocab = {
        "path": resolved,
        "version": data.get("version", ""),
        "match_rule": data.get("match_rule", ""),
        "raw_group_count": len(groups),
        "raw_word_count": len(raw_words),
        "active_word_count": len(active_entries),
        "risky_exact": risky_exact,
        "removed_risky": removed_risky,
        "english_caution_lower": english_caution_lower,
        "active_entries": active_entries,
    }
    _VOCAB_CACHE[resolved] = vocab
    return vocab


def _build_nospace_index(text):
    chars = []
    orig_indices = []
    for idx, ch in enumerate(text):
        if not ch.isspace():
            chars.append(ch.lower())
            orig_indices.append(idx)
    return "".join(chars), orig_indices


def match_word_spans(word, text):
    """按词表 match_rule 返回某个词在文本中的所有 (start, end) 原文区间。"""
    w = str(word or "").strip()
    s = str(text or "")
    if not w or not s:
        return []
    if has_chinese(w):
        needle = re.sub(r"\s+", "", w).lower()
        if not needle:
            return []
        no_sp, orig_idx = _build_nospace_index(s)
        spans = []
        pos = 0
        while True:
            hit = no_sp.find(needle, pos)
            if hit == -1:
                break
            orig_s = orig_idx[hit]
            orig_e = orig_idx[hit + len(needle) - 1] + 1
            spans.append((orig_s, orig_e))
            pos = hit + 1
        return spans
    pat = _compile_english_pattern(w)
    return [m.span() for m in pat.finditer(s)]


def scan_vocab_in_text(text, vocab=None, skip_english_caution=None):
    """用词表扫描一段文本，返回按出现位置排序的命中列表（长词优先占位，risky 不参与）。"""
    s = str(text or "")
    if not s.strip():
        return []

    v = vocab if vocab is not None else load_vocab()
    if skip_english_caution is None:
        skip_english_caution = is_pure_english_line(s)

    used = [False] * len(s)
    no_sp, orig_idx = _build_nospace_index(s)
    hits = []

    for entry in v["active_entries"]:
        if skip_english_caution and entry["is_english_caution"]:
            continue

        if entry["has_cn"]:
            needle = entry["needle_cn"]
            pos = 0
            while True:
                hit = no_sp.find(needle, pos)
                if hit == -1:
                    break
                orig_s = orig_idx[hit]
                orig_e = orig_idx[hit + len(needle) - 1] + 1
                if not any(used[orig_s:orig_e]):
                    for i in range(orig_s, orig_e):
                        used[i] = True
                    hits.append({
                        "keyword": entry["word"],
                        "start": orig_s,
                        "end": orig_e,
                        "category": entry["category"],
                        "group_index": entry["group_index"],
                    })
                pos = hit + 1
        else:
            for m in entry["pattern_en"].finditer(s):
                orig_s, orig_e = m.span()
                if not any(used[orig_s:orig_e]):
                    for i in range(orig_s, orig_e):
                        used[i] = True
                    hits.append({
                        "keyword": entry["word"],
                        "start": orig_s,
                        "end": orig_e,
                        "category": entry["category"],
                        "group_index": entry["group_index"],
                    })

    hits.sort(key=lambda h: (h["start"], -(h["end"] - h["start"])))
    deduped = []
    seen_lower = set()
    for h in hits:
        key = re.sub(r"\s+", " ", h["keyword"]).strip().lower()
        if key not in seen_lower:
            seen_lower.add(key)
            deduped.append(h)
    return deduped


def extract_vocab_keywords(text, vocab=None, skip_english_caution=None):
    return [h["keyword"] for h in scan_vocab_in_text(text, vocab=vocab, skip_english_caution=skip_english_caution)]


if __name__ == "__main__":
    v = load_vocab()
    print(
        f"词表加载完成：{v['raw_group_count']} 组、{v['raw_word_count']} 词，"
        f"按原样大小写剔除 risky 重合词 {v['removed_risky']} 后剩余 {v['active_word_count']} 词"
    )
