from score import final_score, match_score, score_breakdown

job_a = [
    {"label": "必须", "result": "对上"},
    {"label": "必须", "result": "没有"},
    {"label": "优先", "result": "对上"},
    {"label": "加分", "result": "对上"},
]
job_b = [
    {"label": "必须", "result": "对上"},
    {"label": "必须", "result": "对上"},
    {"label": "优先", "result": "没有"},
    {"label": "加分", "result": "对上"},
]
job_c = [
    {"label": "必须", "result": "对上"},
    {"label": "优先", "result": "沾边"},
]

score_a = match_score(job_a)
score_b = match_score(job_b)
score_c = match_score(job_c)
assert score_a == 67, f"岗位甲期望 67，实际 {score_a}"
assert score_b == 78, f"岗位乙期望 78，实际 {score_b}"
assert score_c == 80, f"岗位丙期望 80，实际 {score_c}"
assert match_score([]) == 0, "空要求列表应得 0 分"

# 4A 任选组（any_of）计分测试：同组只占 1 份权重，取组内最高结果
job_any_of_hit = [
    {"label": "必须", "result": "对上"},  # 3 / 3
    {"label": "优先", "result": "对上", "group": "任一优先#1"},
    {"label": "优先", "result": "没有", "group": "任一优先#1"},
    {"label": "优先", "result": "没有", "group": "任一优先#1"},
    {"label": "优先", "result": "没有", "group": "任一优先#1"},
]
bd_hit = score_breakdown(job_any_of_hit)
assert bd_hit["total"] == 5 and bd_hit["got"] == 5 and bd_hit["score"] == 100, bd_hit

job_any_of_half = [
    {"label": "必须", "result": "没有"},  # 0 / 3
    {"label": "优先", "result": "沾边", "group": "任一优先#1"},
    {"label": "优先", "result": "没有", "group": "任一优先#1"},
]
bd_half = score_breakdown(job_any_of_half)
assert bd_half["total"] == 5 and bd_half["got"] == 1.0 and bd_half["score"] == 20, bd_half

gates_ok = [{"name": "年限", "passed": True, "quote": "优秀应届可放宽"}]
gates_bad = [{"name": "年限", "passed": False, "quote": "3年以上工作经验"}]
res_ok = final_score(gates_ok, job_a)
res_bad = final_score(gates_bad, job_a)
assert res_ok == (67, None), f"过门槛期望 (67, None)，实际 {res_ok}"
assert res_bad == (0, "3年以上工作经验"), f"卡门槛期望 (0, '3年以上工作经验')，实际 {res_bad}"

print(f"岗位甲 {score_a}，岗位乙 {score_b}，岗位丙 {score_c}")
print(f"任选组满分 {bd_hit['score']}，任选组沾边 {bd_half['score']}")
print(f"过门槛 {res_ok}，卡门槛 {res_bad}")
print("check_score.py 全部断言通过")
