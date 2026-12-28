import json
import os
import shutil
import tempfile

import app as web_app


# 虚构测试卡（完全脱敏，不依赖本地真实 cards_test.json）
FICTIONAL_CARDS = [
    {
        "id": "项目A",
        "title": "图书推荐系统（课程项目）",
        "skills": ["Python（做过）", "Flask（做过）", "SQLite（做过）", "ECharts（只用过一下）", "协同过滤（做过）", "Ollama（只用过一下）", "大模型（只用过一下）"],
        "text": "图书推荐网站：按用户评分用物品协同过滤推荐5本书，新用户给热门榜，并调用本地大模型写一句推荐语。借助AI编程工具完成，本人逐段跟读并集成。",
    },
    {
        "id": "项目B",
        "title": "库存盘点脚本测试",
        "skills": ["Linux（做过）", "测试（做过）", "安全（做过）", "合规（做过）", "Excel（做过）"],
        "text": "在 Linux 测试环境运行库存盘点脚本，逐项核查批次数量与异常提示，并用 Excel 表格记录各轮测试结果。",
    },
    {
        "id": "项目C",
        "title": "屏幕取词工具（开源）",
        "skills": ["Python（做过）", "OCR（做过）", "机器翻译（做过）"],
        "text": "截屏、识别文字、机器翻译、悬浮窗显示；在线翻译出错自动回落离线。借助AI编程工具完成。",
    },
]


def _make_client_with_temp_cards(profile_data=None, missing_profile=False):
    tmp_dir = tempfile.mkdtemp(prefix="job_assistant_app_")
    tmp_cards = os.path.join(tmp_dir, "cards.json")
    tmp_profile = os.path.join(tmp_dir, "profile.json")
    with open(tmp_cards, "w", encoding="utf-8") as f:
        json.dump(FICTIONAL_CARDS, f, ensure_ascii=False, indent=2)
    if not missing_profile:
        prof = profile_data if profile_data is not None else {
            "years_of_experience": 0,
            "english_level": "没过四级",
            "english_fluent": False,
        }
        with open(tmp_profile, "w", encoding="utf-8") as f:
            json.dump(prof, f, ensure_ascii=False)
    web_app.app.config["CARDS_PATH"] = tmp_cards
    web_app.app.config["PROFILE_PATH"] = tmp_profile
    web_app.app.config["TESTING"] = True
    return web_app.app.test_client(), tmp_dir


def test_home_get_and_nav():
    client, tmp_dir = _make_client_with_temp_cards()
    try:
        resp = client.get("/")
        assert resp.status_code == 200
        html = resp.get_data(as_text=True)
        assert "/add" in html
        assert "代码查表" in html
        assert "0 分门槛演示样本" in html
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_zero_score_gate_page_blocks_and_skips_parse():
    client, tmp_dir = _make_client_with_temp_cards()
    called = {"parse": False}
    orig_parse = web_app.parse_jd

    def spy_parse(jd):
        called["parse"] = True
        return orig_parse(jd)

    web_app.parse_jd = spy_parse
    try:
        jd = """1. 3年以上Python开发经验，大厂背景优先
2. 英语cet-4及以上
3. 10年以上架构经验 <script>alert(1)</script>"""
        resp = client.post("/", data={"jd": jd, "mode": "rules"})
        assert resp.status_code == 200
        html = resp.get_data(as_text=True)
        assert "匹配度 0 分" in html
        assert "未通过硬性门槛" in html
        assert "年限不过" in html
        assert "英语不过" in html
        assert "你的档案：0 年经验；岗位要求：3年以上" in html, html
        assert "你的档案：没过四级；岗位要求：四级（CET-4）及以上" in html, html
        assert "final_score 拦截主因" in html
        assert "<script>alert(1)</script>" not in html, "原话必须做 HTML 转义"
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
        assert called["parse"] is False, "门槛不过时绝不能调用 parse_jd"
    finally:
        web_app.parse_jd = orig_parse
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_soft_gate_passes_and_scores_with_final_score():
    client, tmp_dir = _make_client_with_temp_cards()
    orig_parse = web_app.parse_jd

    def fake_parse(jd):
        return [
            {"keyword": "Python", "quote": "熟练使用Python", "label": "必须"},
            {"keyword": "大模型", "quote": "了解大模型原理", "label": "优先"},
        ]

    web_app.parse_jd = fake_parse
    try:
        jd = "1. 3年以上经验，优秀应届可放宽\n2. 熟悉Python，了解大模型"
        resp = client.post("/", data={"jd": jd, "mode": "rules"})
        assert resp.status_code == 200
        html = resp.get_data(as_text=True)
        assert "匹配度 100 分" in html
        assert "优秀应届可放宽" in html  # 输入框保留原文
    finally:
        web_app.parse_jd = orig_parse
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_offline_libang_demo():
    client, tmp_dir = _make_client_with_temp_cards()
    try:
        resp = client.post("/demo/libang", data={"mode": "rules"})
        assert resp.status_code == 200
        html = resp.get_data(as_text=True)
        assert "匹配度 20 分" in html
        assert "任一优先#1" in html
        assert "合并：LLM / 大模型" in html
        assert "了解档" in html
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_add_card_flow_and_validation():
    client, tmp_dir = _make_client_with_temp_cards()
    try:
        # 未选熟练度拒绝保存
        r_bad = client.post("/add", data={
            "card_id": "新卡",
            "title": "演示项目",
            "text": "做了个工具",
            "name": ["Docker"],
            "level": [""],
        })
        assert r_bad.status_code == 200
        assert "还没选熟练度" in r_bad.get_data(as_text=True)

        # 合法提交保存到临时卡文件
        r_ok = client.post("/add", data={
            "card_id": "新卡",
            "title": "演示项目",
            "text": "做了个工具",
            "name": ["Docker", "Git"],
            "level": ["只用过一下", "做过"],
        })
        assert r_ok.status_code == 200
        html_ok = r_ok.get_data(as_text=True)
        assert "已保存：演示项目" in html_ok
        assert "当前已有经历卡（4 张）" in html_ok

        # 重复编号拒绝保存
        r_dup = client.post("/add", data={
            "card_id": "新卡",
            "title": "重复卡",
            "text": "测试",
            "name": ["Git"],
            "level": ["做过"],
        })
        assert "编号已经有了" in r_dup.get_data(as_text=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_web_shows_skipped_intro_lines_and_source_badges():
    client, tmp_dir = _make_client_with_temp_cards()
    orig_parse = web_app.parse_jd

    def fake_parse(jd):
        return [
            {"keyword": "Python", "quote": "熟悉Python", "label": "必须", "source": "gemini"},
            {"keyword": "代码审查", "quote": "具备代码审查能力", "label": "必须", "source": "vocab"},
        ]

    web_app.parse_jd = fake_parse
    try:
        jd = """围绕 Kimi 产品线，接入第三方 API 与 Plugin <script>x</script>
岗位职责：
开发、联调并上线 Kimi Plugin。
使用 Agent 辅助编写插件脚本 <b>duty</b>。
任职要求：
熟悉Python
具备代码审查能力"""
        resp = client.post("/", data={"jd": jd, "mode": "rules"})
        assert resp.status_code == 200
        html = resp.get_data(as_text=True)
        assert "以下 1 行被当作介绍段跳过" in html, html
        assert "围绕 Kimi 产品线" in html
        assert "&lt;script&gt;x&lt;/script&gt;" in html and "<script>x</script>" not in html
        assert "以下 2 行被当作职责段跳过" in html, html
        assert "开发、联调并上线 Kimi Plugin。" in html
        assert "&lt;b&gt;duty&lt;/b&gt;" in html and "<b>duty</b>" not in html
        assert "来源：Gemini" in html and "来源：词表兜底" in html
    finally:
        web_app.parse_jd = orig_parse
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_web_missing_profile_notice_and_custom_profile_comparison():
    orig_parse = web_app.parse_jd

    def fake_parse(jd):
        return [{"keyword": "Python", "quote": "熟悉Python", "label": "必须", "source": "gemini"}]

    web_app.parse_jd = fake_parse
    # 1. 未找到 profile.json 时，网页 0 分门槛页与正常结果页都必须显式给出默认档案提示
    client_missing, tmp_dir1 = _make_client_with_temp_cards(missing_profile=True)
    try:
        r_fail = client_missing.post("/", data={"jd": "1. 3年以上Python开发经验", "mode": "rules"})
        html_fail = r_fail.get_data(as_text=True)
        assert "匹配度 0 分" in html_fail
        assert "未找到 <code>profile.json</code>" in html_fail and "按默认档案" in html_fail, html_fail
        assert "你的档案：0 年经验；岗位要求：3年以上" in html_fail, html_fail

        r_ok = client_missing.post("/", data={"jd": "1. 熟悉Python开发", "mode": "rules"})
        html_ok = r_ok.get_data(as_text=True)
        assert "匹配度 100 分" in html_ok
        assert "未找到 <code>profile.json</code>" in html_ok and "按默认档案" in html_ok, html_ok
    finally:
        shutil.rmtree(tmp_dir1, ignore_errors=True)

    # 2. 自定义临时档案（3 年经验 + 四级）：3年以上与 CET-4 放行，5年以上拦下并写明比对值
    client_3y, tmp_dir2 = _make_client_with_temp_cards(
        profile_data={"years_of_experience": 3, "english_level": "四级", "english_fluent": False}
    )
    try:
        r_pass = client_3y.post("/", data={"jd": "1. 3年以上Python经验\n2. 英语CET-4及以上", "mode": "rules"})
        html_pass = r_pass.get_data(as_text=True)
        assert "匹配度 100 分" in html_pass
        assert "未找到 <code>profile.json</code>" not in html_pass

        r_block = client_3y.post("/", data={"jd": "1. 5年以上架构经验\n2. 英语CET-6", "mode": "rules"})
        html_block = r_block.get_data(as_text=True)
        assert "匹配度 0 分" in html_block
        assert "你的档案：3 年经验；岗位要求：5年以上" in html_block, html_block
        assert "你的档案：四级；岗位要求：六级（CET-6）及以上" in html_block, html_block
    finally:
        web_app.parse_jd = orig_parse
        shutil.rmtree(tmp_dir2, ignore_errors=True)


def test_web_example_mode_card_label_profile_and_agent_write_isolation():
    import hashlib
    import re

    def sha256_of(path):
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()

    cards_hash_before = sha256_of("cards.json") if os.path.exists("cards.json") else None
    example_hash_before = sha256_of("cards.example.json")

    client, tmp_dir = _make_client_with_temp_cards()
    orig_parse = web_app.parse_jd
    orig_llm = web_app.app.config.get("AGENT_LLM_FN")

    def fake_parse(jd):
        return [
            {"keyword": "Java", "quote": "熟练掌握Java后端开发", "label": "必须", "source": "gemini"},
            {"keyword": "Docker", "quote": "熟悉Docker部署", "label": "必须", "source": "gemini"},
        ]

    web_app.parse_jd = fake_parse
    scripted = [
        json.dumps({"action": "ask_user", "keyword": "Docker", "thought": "问Docker"}, ensure_ascii=False),
        json.dumps({"verdict": "confirmed", "reason": "订单系统用Docker部署过"}, ensure_ascii=False),
    ]
    web_app.app.config["AGENT_LLM_FN"] = lambda p, m: scripted.pop(0)

    try:
        # 1. 示例模式跑 2 年 + CET-4（放行，因 profile.example.json 为 2 年/四级），并标明“示例卡：cards.example.json”
        r_ok = client.post(
            "/",
            data={"jd": "1. 2年以上Java后端开发\n2. 英语CET-4及以上\n3. 熟悉Docker部署", "mode": "rules", "dataset": "example"},
        )
        html_ok = r_ok.get_data(as_text=True)
        assert "匹配度 50 分" in html_ok, html_ok
        assert "示例卡：cards.example.json" in html_ok, html_ok

        # 2. 示例模式启动 Agent 并确认写卡 -> 仅写到临时副本，分数升到 100，cards.json 与 cards.example.json 哈希均不动
        m_aid = re.search(r'name="analysis_id" value="([^"]+)"', html_ok)
        assert m_aid, html_ok
        r_start = client.post("/agent/start", data={"analysis_id": m_aid.group(1), "max_questions": "1"})
        html_start = r_start.get_data(as_text=True)
        assert "示例卡临时副本" in html_start, html_start
        m_sid = re.search(r'name="session_id" value="([^"]+)"', html_start)
        assert m_sid, html_start
        sid = m_sid.group(1)

        client.post("/agent/answer", data={"session_id": sid, "answer": "在订单系统项目里写过Dockerfile并部署服务"})
        r_conf = client.post("/agent/confirm", data={
            "session_id": sid,
            "decision": "approve",
            "multi_mode": "1",
            "item_count": "1",
            "card_count": "3",
            "kw_name_0": "Docker",
            "pick_0_0": "1",
            "cid_0_0": "订单系统",
            "lvl_0_0": "做过",
        })
        html_conf = r_conf.get_data(as_text=True)
        assert "匹配度 100 分" in html_conf, html_conf
        assert "示例卡临时副本" in html_conf, html_conf
        assert (sha256_of("cards.json") if os.path.exists("cards.json") else None) == cards_hash_before
        assert sha256_of("cards.example.json") == example_hash_before

        # 3. 示例模式遇 3 年以上 -> 门槛拦下，显示“示例卡：cards.example.json”与“你的档案：2 年经验；岗位要求：3年以上”
        r_fail = client.post("/", data={"jd": "1. 3年以上Java开发经验", "mode": "rules", "dataset": "example"})
        html_fail = r_fail.get_data(as_text=True)
        assert "匹配度 0 分" in html_fail
        assert "示例卡：cards.example.json" in html_fail, html_fail
        assert "你的档案：2 年经验；岗位要求：3年以上" in html_fail, html_fail

        # 4. 默认真卡模式：结果页写明真卡文件名
        r_real = client.post("/", data={"jd": "1. 熟悉Python开发", "mode": "rules"})
        assert "真卡：cards.json" in r_real.get_data(as_text=True)
    finally:
        web_app.parse_jd = orig_parse
        web_app.app.config["AGENT_LLM_FN"] = orig_llm
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_example_mode_add_page_isolated_from_real_and_example_files():
    import hashlib

    def sha256_of(path):
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()

    cards_hash_before = sha256_of("cards.json") if os.path.exists("cards.json") else None
    example_hash_before = sha256_of("cards.example.json")

    client, tmp_dir = _make_client_with_temp_cards()
    orig_ds = web_app.app.config.get("DEFAULT_DATASET", "real")
    web_app.app.config["DEFAULT_DATASET"] = "example"
    try:
        # 示例模式下 GET /add 必须展示虚构示例卡，绝不能曝光业务测试卡
        r_get = client.get("/add")
        html_get = r_get.get_data(as_text=True)
        assert "订单系统" in html_get and "对账脚本" in html_get and "客服机器人" in html_get, html_get
        assert "图书推荐" not in html_get and "库存盘点" not in html_get, "示例模式下 /add 绝不能曝光非示例卡"

        # 示例模式下 POST /add 禁止直接写入 cards.json 或 cards.example.json
        r_post = client.post("/add", data={
            "card_id": "测试新增",
            "title": "演示",
            "text": "演示正文",
            "name": ["Docker"],
            "level": ["做过"],
        })
        html_post = r_post.get_data(as_text=True)
        assert "示例模式" in html_post and "禁止" in html_post, html_post
        assert (sha256_of("cards.json") if os.path.exists("cards.json") else None) == cards_hash_before
        assert sha256_of("cards.example.json") == example_hash_before
    finally:
        web_app.app.config["DEFAULT_DATASET"] = orig_ds
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_web_agent_recovers_after_mid_session_ollama_timeout():
    import re

    client, tmp_dir = _make_client_with_temp_cards()
    orig_parse = web_app.parse_jd
    orig_llm = web_app.app.config.get("AGENT_LLM_FN")

    web_app.parse_jd = lambda jd: [
        {"keyword": "Docker", "quote": "熟悉Docker部署", "label": "必须", "source": "gemini"},
        {"keyword": "Git", "quote": "熟练使用Git", "label": "必须", "source": "gemini"},
    ]

    calls = {"n": 0}

    def flaky_llm(prompt, model):
        calls["n"] += 1
        if calls["n"] == 1:
            return json.dumps({"action": "ask_user", "keyword": "Docker", "thought": "q1"}, ensure_ascii=False)
        if calls["n"] == 2:
            # 模拟 Q1 答“没做过”后切到 Q2 时本机 Ollama 超时
            raise TimeoutError("Ollama request timed out")
        return json.dumps({"action": "ask_user", "keyword": "Git", "thought": "q2"}, ensure_ascii=False)

    web_app.app.config["AGENT_LLM_FN"] = flaky_llm
    try:
        r0 = client.post("/", data={"jd": "1. 熟悉Docker部署\n2. 熟练使用Git", "mode": "rules"})
        m_aid = re.search(r'name="analysis_id" value="([^"]+)"', r0.get_data(as_text=True))
        r1 = client.post("/agent/start", data={"analysis_id": m_aid.group(1), "max_questions": "5"})
        m_sid = re.search(r'name="session_id" value="([^"]+)"', r1.get_data(as_text=True))
        sid = m_sid.group(1)

        # Q1 答“没做过”触发第 2 次模型调用超时 -> 页面必须保留 Agent 面板并给出“重试继续核查”按钮，绝不能卡死丢失会话
        r_err = client.post("/agent/answer", data={"session_id": sid, "answer": "没做过"})
        html_err = r_err.get_data(as_text=True)
        assert "Ollama request timed out" in html_err, html_err
        assert "重试继续核查" in html_err and "/agent/retry" in html_err, html_err

        # 点击重试继续核查 -> 顺利恢复进入第 2 题 Git
        r_retry = client.post("/agent/retry", data={"session_id": sid})
        assert r_retry.status_code == 200
        html_retry = r_retry.get_data(as_text=True)
        assert "Git" in html_retry and "提交真实回答" in html_retry, html_retry
    finally:
        web_app.parse_jd = orig_parse
        web_app.app.config["AGENT_LLM_FN"] = orig_llm
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_no_dead_is_merged_branch_and_multi_mode_missing_level_redraw():
    import re

    with open("app.py", encoding="utf-8") as f:
        src = f.read()
    assert 'request.form.get("is_merged") == "1"' not in src, "app.py 中不应残留不可达的 is_merged==1 死分支"

    client, tmp_dir = _make_client_with_temp_cards()
    orig_parse = web_app.parse_jd
    orig_llm = web_app.app.config.get("AGENT_LLM_FN")
    web_app.parse_jd = lambda jd: [{"keyword": "Docker", "quote": "熟悉Docker", "label": "必须", "source": "gemini"}]
    scripted = [
        json.dumps({"action": "ask_user", "keyword": "Docker", "thought": "q1"}, ensure_ascii=False),
        json.dumps({"verdict": "confirmed", "reason": "项目里用过Docker"}, ensure_ascii=False),
    ]
    web_app.app.config["AGENT_LLM_FN"] = lambda p, m: scripted.pop(0)
    try:
        r0 = client.post("/", data={"jd": "1. 熟悉Docker", "mode": "rules"})
        m_aid = re.search(r'name="analysis_id" value="([^"]+)"', r0.get_data(as_text=True))
        r1 = client.post("/agent/start", data={"analysis_id": m_aid.group(1), "max_questions": "1"})
        m_sid = re.search(r'name="session_id" value="([^"]+)"', r1.get_data(as_text=True))
        sid = m_sid.group(1)

        client.post("/agent/answer", data={"session_id": sid, "answer": "在项目里写了Dockerfile并启动容器"})
        # 勾选卡片但漏选熟练度 -> 必须拦截并保留待确认表单
        r_missing_lvl = client.post("/agent/confirm", data={
            "session_id": sid,
            "decision": "approve",
            "multi_mode": "1",
            "item_count": "1",
            "card_count": "3",
            "kw_name_0": "Docker",
            "pick_0_0": "1",
            "cid_0_0": "项目A",
            "lvl_0_0": "",
        })
        html_missing = r_missing_lvl.get_data(as_text=True)
        assert "必须明确选择熟练度" in html_missing and 'action="/agent/confirm"' in html_missing, html_missing

        # 补选熟练度后正常写入并重算
        r_ok = client.post("/agent/confirm", data={
            "session_id": sid,
            "decision": "approve",
            "multi_mode": "1",
            "item_count": "1",
            "card_count": "3",
            "kw_name_0": "Docker",
            "pick_0_0": "1",
            "cid_0_0": "项目A",
            "lvl_0_0": "做过",
        })
        assert "匹配度 100 分" in r_ok.get_data(as_text=True)
    finally:
        web_app.parse_jd = orig_parse
        web_app.app.config["AGENT_LLM_FN"] = orig_llm
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    test_home_get_and_nav()
    test_zero_score_gate_page_blocks_and_skips_parse()
    test_soft_gate_passes_and_scores_with_final_score()
    test_offline_libang_demo()
    test_add_card_flow_and_validation()
    test_web_shows_skipped_intro_lines_and_source_badges()
    test_web_missing_profile_notice_and_custom_profile_comparison()
    test_web_example_mode_card_label_profile_and_agent_write_isolation()
    test_example_mode_add_page_isolated_from_real_and_example_files()
    test_web_agent_recovers_after_mid_session_ollama_timeout()
    test_no_dead_is_merged_branch_and_multi_mode_missing_level_redraw()
    print("check_app.py 全部断言通过")
