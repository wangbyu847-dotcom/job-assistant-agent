import json
import sys

from pipeline import analyze
from retrieve import load_cards
from score import score_breakdown


def run_libang(mode="rules", cards_path="cards.example.json", dedup=True):
    with open("libang_reqs.json", encoding="utf-8-sig") as f:
        reqs = json.load(f)
    cards = load_cards(cards_path)
    return analyze(reqs, cards, mode=mode, dedup=dedup, verbose=False)


if __name__ == "__main__":
    mode = "llm" if "--llm" in sys.argv else "rules"
    dedup = "--no-dedup" not in sys.argv
    cards_path = "cards.example.json"
    if "--cards" in sys.argv:
        idx = sys.argv.index("--cards")
        if idx + 1 < len(sys.argv):
            cards_path = sys.argv[idx + 1]

    rows, score = run_libang(mode=mode, cards_path=cards_path, dedup=dedup)
    bd = score_breakdown(rows)
    for idx, row in enumerate(rows, 1):
        tag = " [未标档]" if row.get("unlabeled") else ""
        grp = f" [{row['group']}]" if row.get("group") else ""
        merged = f" (合并:{'/'.join(row['merged_keywords'])})" if row.get("merged_keywords") else ""
        print(f"{idx:02d}. {row['label']} {row['keyword']}({row['depth']}){grp}{merged} {row['result']}{tag} {row['evidence']}")
        print("   ", row["reason"])
    print(f"用卡={cards_path}，模式={mode}，去重={dedup}，共 {len(rows)} 条，有效权重 {bd['got']}/{bd['total']}，匹配度 {score}")

    if mode == "rules" and dedup and cards_path == "cards.example.json":
        # 基于虚构示例卡 cards.example.json 的固定回归基线：
        # 21 条（任一优先#1 内 LLM 与 大模型 合并并保留 2 句原话），有效权重 9.5 / 45 = 21 分
        # 命中：Python(+2.0 对账脚本)、接口调用(+3.0 订单系统)、Git(+3.0 订单系统)、大模型API(+1.5 客服机器人沾边)
        assert len(rows) == 21, f"期望去重后 21 条，实际 {len(rows)}"
        assert bd["total"] == 45 and bd["got"] == 9.5, bd
        assert score == 21, f"期望匹配度 21，实际 {score}"

        # 确认第 1 条大语言模型（了解档）与任选组内大语言模型（实战档）因深度不同未错误合并，且大模型API不误匹配大语言模型
        llm_rows = [r for r in rows if r["keyword"] == "大语言模型"]
        assert len(llm_rows) == 2, f"期望保留了解档和实战档两条大语言模型，实际 {llm_rows}"
        assert llm_rows[0]["depth"] == "了解档" and llm_rows[0]["result"] == "没有"
        assert llm_rows[1]["depth"] == "实战档" and llm_rows[1]["result"] == "没有"
        assert llm_rows[1].get("group") == "任一优先#1"
        assert len(llm_rows[1]["quotes"]) == 2, f"合并后应保留两条原话：{llm_rows[1]['quotes']}"

        # 确认工具调用因了解档 vs 实战档未错误合并
        tool_rows = [r for r in rows if r["keyword"] == "工具调用"]
        assert len(tool_rows) == 2 and {r["depth"] for r in tool_rows} == {"了解档", "实战档"}, tool_rows

        by_kw = {(r["keyword"], r["depth"]): r for r in rows}
        assert by_kw[("Python", "实战档")]["result"] == "对上" and by_kw[("Python", "实战档")]["evidence"] == ["对账脚本"]
        assert by_kw[("接口调用", "实战档")]["result"] == "对上" and by_kw[("接口调用", "实战档")]["evidence"] == ["订单系统"]
        assert by_kw[("Git", "实战档")]["result"] == "对上" and by_kw[("Git", "实战档")]["evidence"] == ["订单系统"]
        assert by_kw[("大模型API", "实战档")]["result"] == "沾边" and by_kw[("大模型API", "实战档")]["evidence"] == ["客服机器人"]

        print("check_libang.py 示例卡代码查表 + 去重 + 任选组断言全部通过")
