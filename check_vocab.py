from vocab import extract_vocab_keywords, load_vocab, scan_vocab_in_text


def test_vocab_counts_and_case_sensitive_risky_filter():
    v = load_vocab()
    assert v["raw_group_count"] == 587, f"期望 587 组，实际 {v['raw_group_count']}"
    assert v["raw_word_count"] == 1032, f"期望 1032 词，实际 {v['raw_word_count']}"
    assert set(v["removed_risky"]) == {"量化", "标注", "合规", "告警"}, v["removed_risky"]
    assert v["active_word_count"] == 1028, v["active_word_count"]

    active_words = {e["word"] for e in v["active_entries"]}
    # risky 里的精确重合词必须被剔除，不得参与兜底
    for w in ("量化", "标注", "合规", "告警", "AI", "ReAct", "测试", "接口"):
        assert w not in active_words, f"{w} 不应参与词表匹配"
    # risky 里的 ReAct 与 groups 里的 React 仅大小写不同，按原样大小写比对必须保留 React
    assert "React" in active_words, "React 必须保留，不能被 risky 里的 ReAct 误杀"
    assert "React" in extract_vocab_keywords("熟悉 React 前端开发与组件化设计")

    # 被剔除的 4 个宽词不得误匹配，完整词仍应正常命中
    assert extract_vocab_keywords("具备良好的合规意识、擅长做标注与量化分析并关注告警") == []
    assert set(extract_vocab_keywords("熟悉安全合规、数据标注、模型量化与监控告警")) == {
        "安全合规", "数据标注", "模型量化", "监控告警"
    }


def test_match_rule_boundaries_chinese_spaces_and_longest_span():
    # 纯英文词前后不能紧挨英文字母，不分大小写
    assert extract_vocab_keywords("熟悉 GitHub 和 JavaScript 和 MySQL 和 FastAPI") == [
        "GitHub", "JavaScript", "MySQL", "FastAPI"
    ]
    kws_git = extract_vocab_keywords("用过 github 托管代码")
    assert "GitHub" in kws_git and "Git" not in kws_git
    kws_java = extract_vocab_keywords("熟悉 javascript 前端开发")
    assert "JavaScript" in kws_java and "Java" not in kws_java

    # 含中文词两边去空格后包含即算，不分大小写
    assert "代码审查" in extract_vocab_keywords("具备 代码 审查 经验")
    assert "Prompt工程" in extract_vocab_keywords("熟悉 prompt 工程 与上下文优化")

    # 长词优先占位：大模型API 不能再拆出 大模型 和 API；Spring Boot 不能再拆出 Spring
    assert extract_vocab_keywords("熟悉大模型API集成") == ["大模型API"]
    assert extract_vocab_keywords("熟悉 Spring Boot 开发") == ["Spring Boot"]


def test_pure_english_line_skips_english_caution():
    # 纯英文行跳过 english_caution（React/Spring/Excel/Swift/Mock 等普通英文易撞词）
    en_line = "We need a swift engineer who can react fast, excel in spring sprints, and handle mock reviews."
    assert extract_vocab_keywords(en_line) == [], extract_vocab_keywords(en_line)
    # 但不在 english_caution 里的纯英文技术词（如 Python、Docker、Harness）在纯英文行仍应命中
    assert set(extract_vocab_keywords("Experience with Python, Docker, and Harness.")) == {
        "Python", "Docker", "Harness"
    }
    # 含中文的行，english_caution 词正常参与匹配
    assert set(extract_vocab_keywords("熟悉 React、Spring、Excel 与 Mock 工具")) == {
        "React", "Spring", "Excel", "Mock"
    }


def test_user_required_four_lines_without_gemini():
    line1 = "能熟练使用 Agent 提升开发效率，同时具备代码审查和独立排查问题的能力。"
    kws1 = extract_vocab_keywords(line1)
    assert "代码审查" in kws1 and "排查问题" in kws1 and "Agent" in kws1, kws1

    line2 = "有 Plugin、Agent、API 接入或自动化工具项目经验者优先。"
    kws2 = extract_vocab_keywords(line2)
    assert "Plugin" in kws2 and "自动化工具" in kws2 and "Agent" in kws2 and "API" in kws2, kws2

    line3 = "熟悉 Harness 的核心模块，理解它们怎样影响 Agent 的实际表现"
    kws3 = extract_vocab_keywords(line3)
    assert "Harness" in kws3 and "Agent" in kws3, kws3

    line4 = "主观能动性高，不只做执行的事情"
    assert extract_vocab_keywords(line4) == []
    assert scan_vocab_in_text(line4) == []


if __name__ == "__main__":
    test_vocab_counts_and_case_sensitive_risky_filter()
    test_match_rule_boundaries_chinese_spaces_and_longest_span()
    test_pure_english_line_skips_english_caution()
    test_user_required_four_lines_without_gemini()
    print("check_vocab.py 全部断言通过")
