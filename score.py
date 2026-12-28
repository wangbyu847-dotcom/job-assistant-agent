WEIGHTS = {"必须": 3, "优先": 2, "加分": 1}
CREDIT = {"对上": 1, "沾边": 0.5, "没有": 0}


def score_breakdown(items):
    """计算得分明细：普通条目独立计权；同一 group（任选组）只计 1 份权重并取组内最高结果。"""
    total = 0.0
    got = 0.0
    groups = {}
    singles = []

    for item in items:
        group = item.get("group")
        if group:
            groups.setdefault(group, []).append(item)
        else:
            singles.append(item)

    for item in singles:
        weight = WEIGHTS[item["label"]]
        credit = CREDIT[item["result"]]
        total += weight
        got += weight * credit

    group_summary = {}
    for group_name, members in groups.items():
        group_weight = max(WEIGHTS[m["label"]] for m in members)
        group_credit = max(CREDIT[m["result"]] for m in members)
        best_result = max(members, key=lambda m: CREDIT[m["result"]])["result"]
        total += group_weight
        got += group_weight * group_credit
        group_summary[group_name] = {
            "weight": group_weight,
            "got": group_weight * group_credit,
            "lost": group_weight * (1 - group_credit),
            "best_result": best_result,
            "count": len(members),
        }

    score = 0 if total == 0 else round(got / total * 100)
    return {
        "score": score,
        "got": got,
        "total": total,
        "groups": group_summary,
    }


def match_score(items):
    return score_breakdown(items)["score"]


def final_score(gates, items):
    for gate in gates:
        if not gate["passed"]:
            return 0, gate["quote"]
    return match_score(items), None
