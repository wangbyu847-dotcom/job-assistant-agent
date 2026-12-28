import json

from parse import analyze_jd_structure, is_pure_interest_line, parse_jd
from pipeline import deduplicate_requirements


def test_3a_revised_dedup_rules():
    reqs = [
        # 同标准名 + 同深度（实战档）+ 同作用域(None) -> 应合并，标签取最高（必须），保留两条原话
        {"keyword": "LLM", "quote": "熟悉LLM应用开发", "label": "优先"},
        {"keyword": "大模型", "quote": "具备大模型项目经验", "label": "必须"},
        # 同标准名但深度不同（了解档 vs 实战档） -> 不能合并！
        {"keyword": "大语言模型", "quote": "了解大语言模型基本原理", "label": "必须"},
        # 同标准名 + 同深度（实战档），但在任选组里 -> 不能跨组吞并！
        {"keyword": "LLM", "quote": "• LLM实战落地经验", "label": "优先", "group": "任一优先#1"},
        {"keyword": "大模型", "quote": "• 大模型系统集成经验", "label": "优先", "group": "任一优先#1"},
    ]
    out = deduplicate_requirements(reqs)
    assert len(out) == 3, f"期望去重后 3 条，实际 {len(out)}: {out}"

    # 第 1 条：独立区实战档合并，标签升为必须，保留两条原话
    assert out[0]["keyword"] == "大语言模型"
    assert out[0]["label"] == "必须"
    assert out[0]["depth"] == "实战档"
    assert out[0].get("group") is None
    assert len(out[0]["quotes"]) == 2

    # 第 2 条：独立区了解档独立保留
    assert out[1]["depth"] == "了解档"
    assert out[1]["label"] == "必须"

    # 第 3 条：任选组内部合并，不被独立区吞并
    assert out[2]["keyword"] == "大语言模型"
    assert out[2]["group"] == "任一优先#1"
    assert out[2]["label"] == "优先"
    assert len(out[2]["quotes"]) == 2


def test_4a_short_headers_numbered_and_any_of():
    jd = """任职要求：
1. 熟练使用Python
2. 有以下任一经历者优先：
• AI Agent / LLM应用开发项目经验
• skills或工具能力封装经验
3. 有可展示的代码仓库者优先。
加分项：
1. 熟悉Linux常用命令
2. 了解Docker基础概念"""
    entries = analyze_jd_structure(jd)
    content = [e for e in entries if not e["is_header"]]

    by_line = {e["line"]: e for e in content}
    assert by_line["1. 熟练使用Python"]["label"] == "必须"
    assert by_line["1. 熟练使用Python"]["group"] is None

    # 编号子标题下的项目符号应继承“优先”和同一“任一”组
    assert by_line["• AI Agent / LLM应用开发项目经验"]["label"] == "优先"
    assert by_line["• AI Agent / LLM应用开发项目经验"]["group"] == "任一优先#1"
    assert by_line["• skills或工具能力封装经验"]["group"] == "任一优先#1"

    # 遇到下一条顶级编号 3. 时，任选组应自动关闭
    assert by_line["3. 有可展示的代码仓库者优先。"]["label"] == "优先"
    assert by_line["3. 有可展示的代码仓库者优先。"]["group"] is None

    # 短标题“加分项：”（4个字）不再被过滤，且下面的数字编号能正常继承“加分”
    assert by_line["1. 熟悉Linux常用命令"]["label"] == "加分"
    assert by_line["2. 了解Docker基础概念"]["label"] == "加分"


def test_5a_interest_line_filter_and_mock_parse():
    # 纯兴趣句应被代码兜底拦住
    assert is_pure_interest_line("对大模型、AI Agent、前沿技术有浓厚兴趣，具备较强的自驱力和学习热情") is True
    assert is_pure_interest_line("对AI和大语言模型感兴趣，具备良好沟通学习能力") is True
    # 混合句（前半句真技能要求 + 后半句兴趣）不应被整行误删，留给模型只抽前半句
    assert is_pure_interest_line("熟悉Python，对大模型和AI有浓厚兴趣") is False
    # 纯技术要求不应被误判为兴趣
    assert is_pure_interest_line("1. 了解大语言模型（LLM）的基本原理及常见应用模式。") is False

    # 端到端 mock 测试 parse_jd（不花外部配额）
    jd = """加分项：
1. 对大模型、AI Agent有浓厚兴趣，有自驱力
2. 熟悉Linux常用命令
3. 有以下任一经历者优先：
• AI Agent项目经验
• 大模型集成经验"""

    def fake_gemini(prompt):
        # 确认纯兴趣行已经被代码过滤，没有发给模型
        assert "浓厚兴趣" not in prompt.split("岗位描述：")[-1], "纯兴趣行应被过滤"
        return json.dumps({
            "items": [
                {"id": 0, "keywords": ["Linux"]},
                {"id": 1, "keywords": ["AI Agent"]},
                {"id": 2, "keywords": ["大模型"]},
            ]
        }, ensure_ascii=False)

    reqs = parse_jd(jd, llm_fn=fake_gemini)
    assert len(reqs) == 3, reqs
    assert reqs[0] == {"keyword": "Linux", "quote": "2. 熟悉Linux常用命令", "label": "加分", "source": "gemini"}
    assert reqs[1]["label"] == "优先" and reqs[1]["group"] == "任一优先#1" and reqs[1]["source"] == "gemini"
    assert reqs[2]["label"] == "优先" and reqs[2]["group"] == "任一优先#1" and reqs[2]["source"] == "gemini"


def test_vocab_fallback_duty_skip_and_attitude_guards():
    from parse import is_pure_attitude_line, vocab_fallback_for_line

    # 1. 不调 Gemini：要求 6 的四条测试句经兜底扫描必须满足预期
    fb1 = vocab_fallback_for_line("能熟练使用 Agent 提升开发效率，同时具备代码审查和独立排查问题的能力。", existing_keywords=["Agent"])
    assert fb1 == ["代码审查", "排查问题"], fb1

    fb2 = vocab_fallback_for_line("有 Plugin、Agent、API 接入或自动化工具项目经验者优先。", existing_keywords=[])
    assert "Plugin" in fb2 and "自动化工具" in fb2 and "Agent" in fb2 and "API" in fb2, fb2

    fb3 = vocab_fallback_for_line("熟悉 Harness 的核心模块，理解它们怎样影响 Agent 的实际表现", existing_keywords=[])
    assert fb3 == ["Harness", "Agent"], fb3

    assert vocab_fallback_for_line("主观能动性高，不只做执行的事情", existing_keywords=[]) == []
    assert vocab_fallback_for_line("对产出有主人翁意识：代码可以由 Agent 生成，但质量不能由 Agent 代责。", existing_keywords=[]) == []
    assert vocab_fallback_for_line("重视真实测试结果和用户价值，不编造接口行为或验证结论。", existing_keywords=[]) == []

    # 2. 混合句不把后半句兴趣里的技术词捞回来；纯学历行不把专业名“大数据”当技术要求
    assert vocab_fallback_for_line("熟悉Python，对大模型和AI有浓厚兴趣", existing_keywords=["Python"]) == []
    assert vocab_fallback_for_line("本科及以上学历，计算机、大数据、人工智能相关专业优先", existing_keywords=[]) == []

    # 3. 态度词名单绝不能误杀带技术词的正常能力句
    normal_tech_with_attitude = [
        "熟悉 Agent 开发，对产出有主人翁意识",
        "具备代码审查和独立排查问题的能力，有责任心",
        "熟练使用 Python，具备良好的沟通能力和团队协作精神",
        "有 Plugin 项目经验，执行力强、抗压能力好、主观能动性高",
        "掌握 Docker 部署，具备较强学习能力",
    ]
    for s in normal_tech_with_attitude:
        assert is_pure_attitude_line(s) is False, f"正常能力句被态度名单误杀：{s}"
        assert is_pure_interest_line(s) is False, f"正常能力句被兴趣/态度名单误杀：{s}"
        assert len(vocab_fallback_for_line(s, existing_keywords=[])) >= 1, f"正常能力句未抽出技能：{s}"

    # 4. 岗位职责段（岗位职责、工作职责、工作内容、你会做什么）不做词表兜底；后续任职要求恢复兜底
    jd_duty = """你会做什么
负责搭建基于 Harness 和 Plugin 的自动化工具
岗位职责：
参与日常代码审查和问题排查
任职要求：
能熟练使用 Agent 提升开发效率，同时具备代码审查和独立排查问题的能力。
主观能动性高，不只做执行的事情"""

    def empty_gemini(prompt):
        # 模拟 Gemini 全空返回，验证职责段不被词表兜底补词，只有任职要求段触发词表兜底
        lines = prompt.split("岗位描述：")[-1].strip().splitlines()
        return json.dumps({"items": [{"id": i, "keywords": []} for i in range(len(lines))]}, ensure_ascii=False)

    reqs = parse_jd(jd_duty, llm_fn=empty_gemini)
    kws = [r["keyword"] for r in reqs]
    assert kws == ["Agent", "代码审查", "排查问题"], f"职责段不应触发词表兜底，实际：{reqs}"
    assert all("职责" not in r["quote"] and "负责搭建" not in r["quote"] for r in reqs)


def test_inline_any_of_groups_and_two_real_jobs():
    from pipeline import analyze
    from score import score_breakdown

    def empty_gemini(prompt):
        lines = prompt.split("岗位描述：")[-1].strip().splitlines()
        return json.dumps({"items": [{"id": i, "keywords": []} for i in range(len(lines))]}, ensure_ascii=False)

    # 1. 分句隔离：前半句独立必须，后半句 A 或 B / 包括但不限于 才编组；“不可或缺”不误触发
    jd_iso = """熟练使用 Python，具备 Docker 或 Kubernetes 经验
熟悉 Git（包括但不限于 GitHub、GitLab）
掌握 Linux 和 MySQL，具备不可或缺的工程排查能力"""
    reqs_iso = parse_jd(jd_iso, llm_fn=empty_gemini)
    by_kw = {r["keyword"]: r for r in reqs_iso}
    assert by_kw["Python"].get("group") is None
    assert by_kw["Docker"].get("group") == "同行任选#1" and by_kw["Kubernetes"].get("group") == "同行任选#1"
    assert by_kw["Git"].get("group") is None
    assert by_kw["GitHub"].get("group") == "同行任选#2" and by_kw["GitLab"].get("group") == "同行任选#2"
    assert by_kw["Linux"].get("group") is None and by_kw["MySQL"].get("group") is None

    # 2. 岗位一（5 行任职要求，严格对照改前预期表：12 条、总权重 23）
    job1 = """熟悉 Python 或 TypeScript，掌握 API、JSON、Git 等基础开发技能。
能熟练使用 Agent 提升开发效率，同时具备代码审查和独立排查问题的能力。
对产出有主人翁意识：代码可以由 Agent 生成，但质量不能由 Agent 代责。
重视真实测试结果和用户价值，不编造接口行为或验证结论。
有 Plugin、Agent、API 接入或自动化工具项目经验者优先。"""
    reqs1 = parse_jd(job1, llm_fn=empty_gemini)
    rows1, _ = analyze(reqs1, [], mode="rules", dedup=True, verbose=False)
    bd1 = score_breakdown(rows1)
    assert len(rows1) == 12, rows1
    assert bd1["total"] == 23, bd1
    assert [(r["keyword"], r["label"], r["depth"], r.get("group")) for r in rows1] == [
        ("Python", "必须", "实战档", "同行任选#1"),
        ("TypeScript", "必须", "实战档", "同行任选#1"),
        ("API", "必须", "实战档", None),
        ("JSON", "必须", "实战档", None),
        ("Git", "必须", "实战档", None),
        ("Agent", "必须", "实战档", None),
        ("代码审查", "必须", "实战档", None),
        ("排查问题", "必须", "实战档", None),
        ("Plugin", "优先", "实战档", "同行任选#2"),
        ("Agent", "优先", "实战档", "同行任选#2"),
        ("API", "优先", "实战档", "同行任选#2"),
        ("自动化工具", "优先", "实战档", "同行任选#2"),
    ], rows1

    # 3. 岗位二（2 行，纯词表兜底 5 条总权重 9；叠加 Gemini 抽出 Grok Bot/Muse 为 7 条、总权重仍为 9）
    job2 = """熟悉 Harness 的核心模块，理解它们怎样影响 Agent 的实际表现
是 AI 产品的重度用户，包括但不限于 Kimi、Codex、Claude Code、Grok Bot、Muse"""
    reqs2_vocab = parse_jd(job2, llm_fn=empty_gemini)
    rows2_vocab, _ = analyze(reqs2_vocab, [], mode="rules", dedup=True, verbose=False)
    bd2_vocab = score_breakdown(rows2_vocab)
    assert len(rows2_vocab) == 5 and bd2_vocab["total"] == 9, (rows2_vocab, bd2_vocab)
    assert [(r["keyword"], r["label"], r["depth"], r.get("group")) for r in rows2_vocab] == [
        ("Harness", "必须", "实战档", None),
        ("Agent", "必须", "了解档", None),
        ("Kimi", "必须", "实战档", "同行任选#1"),
        ("Codex", "必须", "实战档", "同行任选#1"),
        ("Claude Code", "必须", "实战档", "同行任选#1"),
    ], rows2_vocab

    def gemini_with_extra(prompt):
        return json.dumps({
            "items": [
                {"id": 0, "keywords": ["Agent"]},
                {"id": 1, "keywords": ["Kimi", "Grok Bot", "Muse"]},
            ]
        }, ensure_ascii=False)

    reqs2_full = parse_jd(job2, llm_fn=gemini_with_extra)
    rows2_full, _ = analyze(reqs2_full, [], mode="rules", dedup=True, verbose=False)
    bd2_full = score_breakdown(rows2_full)
    assert len(rows2_full) == 7 and bd2_full["total"] == 9, (rows2_full, bd2_full)
    grp_kws = {r["keyword"] for r in rows2_full if r.get("group") == "同行任选#1"}
    assert grp_kws == {"Kimi", "Codex", "Claude Code", "Grok Bot", "Muse"}, grp_kws


def test_intro_section_skip_guard_and_source_tags():
    from parse import get_skipped_duty_lines, get_skipped_intro_lines
    from pipeline import analyze
    from score import score_breakdown

    # 1. Kimi Plugin 完整岗位（开头介绍段 -> 岗位职责 -> 任职要求）：
    #    介绍段与职责段均 0 条（既不发 Gemini 也不做词表兜底），绝不出现“Kimi Plugin”“工具调用”“必须 Kimi”“必须 Plugin”，
    #    严格 12 条、总权重 23
    kimi_full_jd = """围绕 Kimi 产品线，将第三方 API、数据源和软件能力接入为可用的 Plugin，打造可扩展的工具生态。
岗位职责：
开发、联调并上线 Kimi Plugin，接入第三方 API 与数据源。
使用 Agent 辅助编写插件脚本，完善工具调用与自动化验证流程。
任职要求：
熟悉 Python 或 TypeScript，掌握 API、JSON、Git 等基础开发技能。
能熟练使用 Agent 提升开发效率，同时具备代码审查和独立排查问题的能力。
对产出有主人翁意识：代码可以由 Agent 生成，但质量不能由 Agent 代责。
重视真实测试结果和用户价值，不编造接口行为或验证结论。
有 Plugin、Agent、API 接入或自动化工具项目经验者优先。"""

    skipped_intro = get_skipped_intro_lines(kimi_full_jd)
    skipped_duty = get_skipped_duty_lines(kimi_full_jd)
    assert len(skipped_intro) == 1 and "围绕 Kimi 产品线" in skipped_intro[0], skipped_intro
    assert len(skipped_duty) == 2 and "开发、联调并上线 Kimi Plugin" in skipped_duty[0], skipped_duty
    assert "使用 Agent 辅助编写插件脚本" in skipped_duty[1], skipped_duty

    def mock_kimi_gemini(prompt):
        body = prompt.split("岗位描述：")[-1]
        assert "围绕 Kimi 产品线" not in body, "开头介绍段绝不能发给 Gemini"
        assert "开发、联调并上线 Kimi Plugin" not in body, "全文含要求类标题时职责段绝不能发给 Gemini"
        assert "使用 Agent 辅助编写插件脚本" not in body, "全文含要求类标题时职责段绝不能发给 Gemini"
        # 此时发给 Gemini 的只有任职要求里的 3 行有效技术行（主人翁意识与不编造已由代码过滤）
        return json.dumps({
            "items": [
                {"id": 0, "keywords": ["Python", "TypeScript", "API", "JSON", "Git"]},
                {"id": 1, "keywords": ["Agent"]},
                {"id": 2, "keywords": ["Plugin", "Agent", "API"]},
            ]
        }, ensure_ascii=False)

    reqs_kimi = parse_jd(kimi_full_jd, llm_fn=mock_kimi_gemini)
    rows_kimi, _ = analyze(reqs_kimi, [], mode="rules", dedup=True, verbose=False)
    bd_kimi = score_breakdown(rows_kimi)
    assert len(rows_kimi) == 12, rows_kimi
    assert bd_kimi["total"] == 23, bd_kimi
    assert not any(r["keyword"] in ("Kimi", "Kimi Plugin", "工具调用") for r in rows_kimi), rows_kimi
    assert not any(r["keyword"] == "Plugin" and r["label"] == "必须" for r in rows_kimi), "不得抽出必须 Plugin"
    # 验证 source 来源标记：Gemini 抽的为 gemini，词表补的为 vocab
    src_map = {(r["keyword"], r["label"]): r.get("source") for r in rows_kimi}
    assert src_map[("Python", "必须")] == "gemini"
    assert src_map[("Agent", "必须")] == "gemini"
    assert src_map[("代码审查", "必须")] == "vocab"
    assert src_map[("排查问题", "必须")] == "vocab"
    assert src_map[("自动化工具", "优先")] == "vocab"

    # 2. 没有任何标题的纯要求片段：结果和之前完全一致，不跳过任何行
    plain_reqs_jd = """熟悉 Python 或 TypeScript，掌握 API、JSON、Git 等基础开发技能。
能熟练使用 Agent 提升开发效率，同时具备代码审查和独立排查问题的能力。"""
    assert get_skipped_intro_lines(plain_reqs_jd) == []
    assert get_skipped_duty_lines(plain_reqs_jd) == []
    reqs_plain = parse_jd(
        plain_reqs_jd,
        llm_fn=lambda p: json.dumps({"items": [{"id": 0, "keywords": []}, {"id": 1, "keywords": []}]}, ensure_ascii=False),
    )
    assert [r["keyword"] for r in reqs_plain] == [
        "Python", "TypeScript", "API", "JSON", "Git", "Agent", "代码审查", "排查问题"
    ]
    assert all(r["source"] == "vocab" for r in reqs_plain)

    # 3. 开头是要求、后面只有福利/工作地点标题（无要求类标题）：前面的要求绝不能被跳过
    welfare_only_jd = """熟悉 Python、Docker 和 Git 开发。
具备代码审查和独立排查问题的能力。
福利待遇：
六险一金、免费三餐、弹性打卡。
工作地点：
北京市海淀区"""
    assert get_skipped_intro_lines(welfare_only_jd) == []
    assert get_skipped_duty_lines(welfare_only_jd) == []
    reqs_w = parse_jd(
        welfare_only_jd,
        llm_fn=lambda p: json.dumps({"items": [{"id": i, "keywords": []} for i in range(4)]}, ensure_ascii=False),
    )
    kws_w = [r["keyword"] for r in reqs_w]
    assert "Python" in kws_w and "Docker" in kws_w and "Git" in kws_w and "代码审查" in kws_w and "排查问题" in kws_w, kws_w

    # 4. 只有职责标题、没有要求类标题的岗位：职责段绝不跳过，照常送给 Gemini 拆解
    duty_only_jd = """岗位职责：
使用 Python 与 Docker 开发并维护后端 API 服务。
参与代码评审与故障排查。"""
    assert get_skipped_intro_lines(duty_only_jd) == []
    assert get_skipped_duty_lines(duty_only_jd) == []

    def mock_duty_only_gemini(prompt):
        body = prompt.split("岗位描述：")[-1]
        assert "使用 Python 与 Docker" in body and "参与代码评审与故障排查" in body, body
        return json.dumps({
            "items": [
                {"id": 0, "keywords": ["Python", "Docker", "API"]},
                {"id": 1, "keywords": ["代码评审"]},
            ]
        }, ensure_ascii=False)

    reqs_d = parse_jd(duty_only_jd, llm_fn=mock_duty_only_gemini)
    assert [r["keyword"] for r in reqs_d] == ["Python", "Docker", "API", "代码评审"], reqs_d
    assert all(r["source"] == "gemini" for r in reqs_d)


def test_intro_colon_header_long_colon_line_and_inline_or_precision():
    from parse import get_skipped_intro_lines

    def empty_gemini(prompt):
        lines = prompt.split("岗位描述：")[-1].strip().splitlines()
        return json.dumps({"items": [{"id": i, "keywords": []} for i in range(len(lines))]}, ensure_ascii=False)

    # 1. 开头带“关于我们：/ 团队介绍：”冒号标题 + 公司业务介绍 -> 介绍段必须依然被完整跳过
    jd_about = """关于我们：
我们围绕 Kimi 与 Python 构建新一代 Plugin 平台，致力于打造极致产品。
团队介绍：
成员来自一线 AI 团队，深耕 Agent 与 Docker 基础设施。
任职要求：
熟悉 Python 开发。"""
    skipped = get_skipped_intro_lines(jd_about)
    assert len(skipped) == 2 and "关于我们" not in skipped[0] and "围绕 Kimi" in skipped[0], skipped
    reqs_about = parse_jd(jd_about, llm_fn=empty_gemini)
    assert [r["keyword"] for r in reqs_about] == ["Python"], reqs_about

    # 2. 长正文行末尾带冒号含技能词，不能被误判为标题吞掉
    jd_long_colon = "1. 熟练掌握以下核心后端开发技术如 Python、Docker："
    reqs_long = parse_jd(jd_long_colon, llm_fn=empty_gemini)
    assert [r["keyword"] for r in reqs_long] == ["Python", "Docker"], reqs_long

    # 3. 同分句“或”精准识别：
    #    - “熟悉 Python 与 MySQL 的开发或维护” -> Python 和 MySQL 是与关系，绝不能进任选组
    #    - “能用 Python 开发 Agent 或 Workflow” -> Python 独立，仅 Agent 和 Workflow 进同行任选#1
    jd_or = """熟悉 Python 与 MySQL 的开发或维护
能用 Python 开发 Agent 或 Workflow"""
    reqs_or = parse_jd(jd_or, llm_fn=empty_gemini)
    by_line_kw = {(r["quote"], r["keyword"]): r.get("group") for r in reqs_or}
    assert by_line_kw[("熟悉 Python 与 MySQL 的开发或维护", "Python")] is None, by_line_kw
    assert by_line_kw[("熟悉 Python 与 MySQL 的开发或维护", "MySQL")] is None, by_line_kw
    assert by_line_kw[("能用 Python 开发 Agent 或 Workflow", "Python")] is None, by_line_kw
    assert by_line_kw[("能用 Python 开发 Agent 或 Workflow", "Agent")] == "同行任选#1", by_line_kw
    assert by_line_kw[("能用 Python 开发 Agent 或 Workflow", "Workflow")] == "同行任选#1", by_line_kw


def test_gemini_json_parse_resilience_and_model_env():
    import os
    import gemini as gemini_mod

    # 1. 带 ```json 代码块包裹的响应不得抛异常
    reqs_fenced = parse_jd(
        "1. 熟悉 Python 开发",
        llm_fn=lambda p: '```json\n{"items": [{"id": 0, "keywords": ["Python"]}]}\n```',
    )
    assert [r["keyword"] for r in reqs_fenced] == ["Python"] and reqs_fenced[0]["source"] == "gemini"

    # 2. 顶层 JSON 数组响应不得 AttributeError
    reqs_list = parse_jd(
        "1. 熟悉 Docker 部署",
        llm_fn=lambda p: '[{"id": 0, "keywords": ["Docker"]}]',
    )
    assert [r["keyword"] for r in reqs_list] == ["Docker"] and reqs_list[0]["source"] == "gemini"

    # 3. 乱码/非 JSON 响应不崩溃，安全降级由词表兜底补齐
    reqs_bad = parse_jd("1. 熟悉 Harness 与 Python", llm_fn=lambda p: "抱歉，暂时无法输出JSON")
    assert set(r["keyword"] for r in reqs_bad) == {"Harness", "Python"}

    # 4. GEMINI_MODEL 环境变量可配置模型名
    orig_env = os.environ.get("GEMINI_MODEL")
    try:
        os.environ["GEMINI_MODEL"] = "gemini-2.5-flash"
        assert "models/gemini-2.5-flash:generateContent" in gemini_mod.get_gemini_url()
    finally:
        if orig_env is None:
            os.environ.pop("GEMINI_MODEL", None)
        else:
            os.environ["GEMINI_MODEL"] = orig_env


if __name__ == "__main__":
    test_3a_revised_dedup_rules()
    test_4a_short_headers_numbered_and_any_of()
    test_5a_interest_line_filter_and_mock_parse()
    test_vocab_fallback_duty_skip_and_attitude_guards()
    test_inline_any_of_groups_and_two_real_jobs()
    test_intro_section_skip_guard_and_source_tags()
    test_intro_colon_header_long_colon_line_and_inline_or_precision()
    test_gemini_json_parse_resilience_and_model_env()
    print("check_parse_and_dedup.py 全部断言通过")
