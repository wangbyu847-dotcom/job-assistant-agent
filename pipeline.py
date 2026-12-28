from judge import depth_of, judge_by_llm, judge_by_rules
from parse import parse_jd
from retrieve import canonical_name, load_cards, normalize_term, search
from score import match_score

LABEL_RANK = {"必须": 3, "优先": 2, "加分": 1}


def deduplicate_requirements(requirements):
    """方案 3A 改版：只合并“同一标准名 + 同一深度档 + 同一作用域(group)”的条目。

    - 同档内标签取最高（必须 > 优先 > 加分）；
    - 所有合并的原话都保留在 quotes 中；
    - 绝不跨任选组(group)吞并，避免破坏 4A 的 OR 计分语义。
    """
    merged = []
    index_by_key = {}

    for req in requirements:
        kw = str(req["keyword"]).strip()
        quote = str(req.get("quote", "")).strip()
        label = req["label"]
        group = req.get("group") or None
        canon = canonical_name(kw)
        depth = depth_of(quote, kw)
        key = (normalize_term(canon), depth, group)

        src = str(req.get("source") or "").strip()
        if key not in index_by_key:
            item = {
                "keyword": kw,
                "canonical": canon,
                "label": label,
                "quote": quote,
                "quotes": [quote] if quote else [],
                "merged_keywords": [kw],
                "depth": depth,
            }
            if src:
                item["sources"] = [src]
                item["source"] = src
            if group:
                item["group"] = group
            index_by_key[key] = len(merged)
            merged.append(item)
        else:
            existing = merged[index_by_key[key]]
            if LABEL_RANK[label] > LABEL_RANK[existing["label"]]:
                existing["label"] = label
            if quote and quote not in existing["quotes"]:
                existing["quotes"].append(quote)
            if kw not in existing["merged_keywords"]:
                existing["merged_keywords"].append(kw)
            if src:
                sources = existing.setdefault("sources", [])
                if src not in sources:
                    sources.append(src)
                existing["source"] = "+".join(sources)
            # 发生近义词合并时，展示名统一为标准名
            existing["keyword"] = canon
            existing["quote"] = " / ".join(existing["quotes"])

    return merged


def analyze(requirements, cards, mode="rules", dedup=True, verbose=True):
    """分析岗位要求与经历卡的匹配度。

    mode="rules"（默认）：按技能栏档位查表判断。
    mode="llm"：调用本地 Ollama 模型判断，保留作对比开关。
    dedup=True（默认）：按同标准名+同深度档+同作用域去重。
    """
    if mode not in ("rules", "llm"):
        raise ValueError(f"不支持的判断模式：{mode}")

    work_reqs = deduplicate_requirements(requirements) if dedup else list(requirements)

    rows = []
    for req in work_reqs:
        if verbose:
            print(f"正在判断（{mode}）：", req["keyword"], flush=True)
        # 若经过去重合并，保留首条原话做深度检查（同组去重保证所有原话深度档一致）
        judge_quote = req["quotes"][0] if req.get("quotes") else req.get("quote", "")
        if mode == "rules":
            verdict = judge_by_rules(judge_quote, cards, req["keyword"])
            result = verdict["result"]
            reason = verdict["reason"]
            evidence = verdict["evidence"]
            depth = req.get("depth") or verdict["depth"]
            unlabeled = verdict["unlabeled"]
        else:
            hits = search(req["keyword"], cards)
            if hits:
                found = [card for card in cards if card["id"] in hits]
                verdict = judge_by_llm(judge_quote, found, req["keyword"])
                result = verdict["result"]
                reason = verdict.get("reason", "")
                evidence = hits if result != "没有" else []
                depth = req.get("depth") or verdict.get("depth", "实战档")
                unlabeled = False
            else:
                result = "没有"
                reason = "经历卡里没找到相关内容"
                evidence = []
                depth = req.get("depth") or depth_of(judge_quote, req["keyword"])
                unlabeled = False

        row = {
            "label": req["label"],
            "keyword": req["keyword"],
            "quote": req.get("quote", ""),
            "quotes": req.get("quotes", [req.get("quote", "")]),
            "result": result,
            "reason": reason,
            "evidence": evidence,
            "depth": depth,
            "unlabeled": unlabeled,
        }
        if req.get("merged_keywords") and len(req["merged_keywords"]) > 1:
            row["merged_keywords"] = req["merged_keywords"]
        if req.get("group"):
            row["group"] = req["group"]
        if req.get("source"):
            row["source"] = req["source"]
        rows.append(row)

    return rows, match_score(rows)


if __name__ == "__main__":
    import argparse
    import json

    from gates import check_gates
    from score import final_score

    parser = argparse.ArgumentParser(description="求职助手：命令行岗位匹配")
    parser.add_argument("--example", action="store_true", help="使用虚构示例卡（cards.example.json）与示例档案（profile.example.json）")
    parser.add_argument("--cards", default="cards.json", help="经历卡路径（默认 cards.json）")
    parser.add_argument("--reqs", default=None, help="离线要求 JSON 路径（传入时跳过 Gemini）")
    args = parser.parse_args()

    cards_path = "cards.example.json" if args.example else args.cards
    profile_path = "profile.example.json" if args.example else None

    if args.reqs:
        with open(args.reqs, encoding="utf-8-sig") as f:
            reqs = json.load(f)
        cards = load_cards(cards_path)
        rows, score = analyze(reqs, cards)
    else:
        jd = """任职要求：
1. 2年以上开发经验，英语CET-4及以上
2. 熟练使用Java或Python
3. 熟悉Spring Boot框架开发
4. 了解大模型API是加分项"""
        failed = check_gates(jd, profile_path=profile_path)
        if failed:
            score, reason = final_score(failed, [])
            print(f"未过门槛（{cards_path}）：0 分 | {reason}")
            raise SystemExit(0)
        cards = load_cards(cards_path)
        rows, score = analyze(parse_jd(jd), cards)

    print(f"当前用卡：{cards_path}")
    for row in rows:
        print(row["label"], row["keyword"], row["result"], row["evidence"], "|", row["reason"])
    print("匹配度", score)
