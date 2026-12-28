from judge import depth_of, judge_by_rules
from pipeline import analyze
from retrieve import match_skills, search


def test_word_boundaries_git_and_java():
    cards = [
        {
            "id": "卡1",
            "title": "前端和开源项目",
            "skills": ["GitHub（做过）", "JavaScript（做过）", "C++（做过）"],
            "text": "在 GitHub 上维护 JavaScript 和 C++ 项目。",
        }
    ]
    # Git 不能匹配 GitHub，Java 不能匹配 JavaScript，C 不能匹配 C++
    assert match_skills("Git", cards) == [], "Git 不应匹配 GitHub"
    assert match_skills("Java", cards) == [], "Java 不应匹配 JavaScript"
    assert match_skills("C", cards) == [], "C 不应匹配 C++"
    assert search("Git", cards) == [], "全文搜索 Git 也不应误撞 GitHub"
    assert search("Java", cards) == [], "全文搜索 Java 也不应误撞 JavaScript"

    # 反向同样不能误撞
    cards_rev = [
        {"id": "卡2", "title": "后端", "skills": ["Git（做过）", "Java（做过）"], "text": "用 Git 和 Java"}
    ]
    assert match_skills("GitHub", cards_rev) == []
    assert match_skills("JavaScript", cards_rev) == []


def test_basic_vs_strict_depth():
    # 了解 & 理解 -> 了解档
    assert depth_of("1. 了解大语言模型（LLM）的基本原理。", "大语言模型") == "了解档"
    assert depth_of("2. 理解Agent、工具调用等基础概念。", "Agent") == "了解档"
    assert depth_of("3. 理解AI应用从原型开发、测试验证到部署迭代的基本过程。", "AI应用") == "了解档"

    # 高阶程度副词 -> 实战档
    assert depth_of("深入理解Linux内核原理", "Linux") == "实战档"
    assert depth_of("深刻理解大模型底层架构", "大模型") == "实战档"

    # 混合分句隔离：熟悉 Python，了解 Docker
    mixed = "熟悉Python，了解Docker容器部署"
    assert depth_of(mixed, "Python") == "实战档"
    assert depth_of(mixed, "Docker") == "了解档"


def test_rule_levels_and_unlabeled():
    cards = [
        {
            "id": "示例卡",
            "title": "某项目（开源）",
            "skills": ["Python（做过）", "Ollama（只用过一下）", "Redis"],
            "text": "开源项目，用过 Git 和 Redis。",
        }
    ]

    # 1. 做过 -> 实战档 & 了解档 都对上
    r1 = judge_by_rules("熟练掌握Python", cards, "Python")
    assert r1["result"] == "对上" and r1["unlabeled"] is False, r1

    # 2. 只用过一下 -> 了解档对上，实战档沾边
    r2_basic = judge_by_rules("了解Ollama基本用法", cards, "Ollama")
    assert r2_basic["result"] == "对上", r2_basic
    r2_strict = judge_by_rules("具备Ollama开发经验", cards, "Ollama")
    assert r2_strict["result"] == "沾边", r2_strict

    # 3. 未标档技能 Redis -> 按“只用过一下”计，结果写明“未标档”
    r3_strict = judge_by_rules("熟悉Redis缓存", cards, "Redis")
    assert r3_strict["result"] == "沾边" and r3_strict["unlabeled"] is True, r3_strict
    assert "未标档" in r3_strict["reason"], r3_strict

    r3_basic = judge_by_rules("了解Redis基本概念", cards, "Redis")
    assert r3_basic["result"] == "对上" and r3_basic["unlabeled"] is True, r3_basic
    assert "未标档" in r3_basic["reason"], r3_basic

    # 4. 规则 2A：只认技能栏，标题的“开源”和正文的“Git”不直接计分
    r4 = judge_by_rules("有代码仓库者优先", cards, "代码仓库")
    assert r4["result"] == "没有" and r4["evidence"] == [], r4
    r5 = judge_by_rules("熟悉Git协作", cards, "Git")
    assert r5["result"] == "没有" and r5["evidence"] == [], r5


def test_pipeline_invalid_mode():
    try:
        analyze([], [], mode="unknown", verbose=False)
        assert False, "未知模式应抛出 ValueError"
    except ValueError:
        pass


def test_whitelist_six_synonym_groups_and_isolation():
    from retrieve import WHITELIST_SYNONYM_GROUPS

    assert len(WHITELIST_SYNONYM_GROUPS) == 6, len(WHITELIST_SYNONYM_GROUPS)
    cards = [
        {
            "id": "卡白名单",
            "title": "工程实践",
            "skills": [
                "Code Review（做过）",
                "Debug（做过）",
                "插件（做过）",
                "Function Calling（做过）",
                "自动化脚本（做过）",
                "Agent Harness（做过）",
                "Requests（做过）",
                "Android SDK（做过）",
                "Codex（做过）",
            ],
            "text": "工程实践",
        }
    ]
    # 白名单 6 组内跨写法必须互通
    assert len(match_skills("代码审查", cards)) == 1
    assert len(match_skills("排查问题", cards)) == 1
    assert len(match_skills("Plugin", cards)) == 1
    assert len(match_skills("工具调用", cards)) == 1
    assert len(match_skills("自动化工具", cards)) == 1
    assert len(match_skills("Harness", cards)) == 1

    # 词表里非严格等价的主题归类组不得互认（避免判松）
    assert match_skills("pymysql", cards) == [], "Requests 不得误命中 pymysql"
    assert match_skills("iOS SDK", cards) == [], "Android SDK 不得误命中 iOS SDK"
    assert match_skills("Claude Code", cards) == [], "Codex 不得误命中 Claude Code"


def test_example_cards_and_profile_fixed_job_sample():
    from gates import check_gates
    from retrieve import load_cards
    from score import score_breakdown

    example_cards = load_cards("cards.example.json")
    assert [c["id"] for c in example_cards] == ["订单系统", "对账脚本", "客服机器人"], example_cards

    # 示例档案（2 年经验、四级、英语不可作工作语言）：2 年+CET-4 放行，3 年+CET-6 拦下
    assert check_gates("1. 2年以上Java后端开发经验\n2. 英语CET-4及以上", profile_path="profile.example.json") == []
    failed_strict = check_gates("1. 3年以上Java后端开发经验\n2. 英语CET-6", profile_path="profile.example.json")
    assert len(failed_strict) == 2

    # 固定岗位样本（10 条，覆盖 做过 / 只用过一下实战档 / 只用过一下了解档 / 没有 / 白名单同义词 / 任选组）
    fixed_java_reqs = [
        {"keyword": "Java", "quote": "熟练掌握 Java 后端开发", "label": "必须"},
        {"keyword": "Spring Boot", "quote": "熟悉 Spring Boot 框架开发", "label": "必须"},
        {"keyword": "MySQL", "quote": "熟悉 MySQL 数据库设计与开发", "label": "必须"},
        {"keyword": "Redis", "quote": "具备 Redis 缓存实战经验", "label": "必须"},
        {"keyword": "大模型API", "quote": "了解大模型API的基本调用方式", "label": "必须"},
        {"keyword": "自动化工具", "quote": "有自动化工具开发经验者优先", "label": "优先"},
        {"keyword": "排查问题", "quote": "具备线上独立排查问题能力者优先", "label": "优先"},
        {"keyword": "Docker", "quote": "熟悉 Docker 容器化部署", "label": "必须"},
        {"keyword": "Kafka", "quote": "熟悉 Kafka 或 RabbitMQ 消息队列者优先", "label": "优先", "group": "同行任选#1"},
        {"keyword": "RabbitMQ", "quote": "熟悉 Kafka 或 RabbitMQ 消息队列者优先", "label": "优先", "group": "同行任选#1"},
    ]
    rows, score = analyze(fixed_java_reqs, example_cards, mode="rules", dedup=True, verbose=False)
    bd = score_breakdown(rows)
    assert len(rows) == 10, f"期望固定样本 10 条，实际 {len(rows)}"
    assert bd["got"] == 17.5 and bd["total"] == 24.0, bd
    assert score == 73, f"期望示例卡固定样本 73 分，实际 {score}"

    by_kw = {r["keyword"]: r for r in rows}
    assert by_kw["Java"]["result"] == "对上" and by_kw["Java"]["evidence"] == ["订单系统"]
    assert by_kw["Redis"]["result"] == "沾边" and by_kw["Redis"]["evidence"] == ["订单系统"]
    assert by_kw["大模型API"]["result"] == "对上" and by_kw["大模型API"]["depth"] == "了解档"
    assert by_kw["自动化工具"]["result"] == "对上" and by_kw["自动化工具"]["evidence"] == ["对账脚本"]
    assert by_kw["排查问题"]["result"] == "对上" and by_kw["排查问题"]["evidence"] == ["对账脚本"]
    assert by_kw["Docker"]["result"] == "没有"


if __name__ == "__main__":
    test_word_boundaries_git_and_java()
    test_basic_vs_strict_depth()
    test_rule_levels_and_unlabeled()
    test_whitelist_six_synonym_groups_and_isolation()
    test_example_cards_and_profile_fixed_job_sample()
    test_pipeline_invalid_mode()
    print("check_rules.py 全部断言通过")
