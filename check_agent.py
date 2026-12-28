import json
import os
import re
import shutil
import tempfile

import agent as agent_mod
import app as web_app
import ask as ask_mod
from pipeline import analyze
from retrieve import load_cards

# 虚构测试卡（完全脱敏，不依赖本地真实 cards_test.json）
MOCK_TEST_CARDS = [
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


def write_mock_cards(path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(MOCK_TEST_CARDS, f, ensure_ascii=False, indent=2)


def test_local_url_lock_and_configurable_model():
    try:
        ask_mod._ensure_local_url("https://api.example.com/v1/generate")
        assert False, "不应允许访问外部地址"
    except ValueError:
        pass
    ask_mod._ensure_local_url("http://localhost:11434/api/generate")
    ask_mod._ensure_local_url("http://127.0.0.1:11434/api/generate")
    assert ask_mod.get_agent_model("qwen2.5:1.5b") == "qwen2.5:1.5b"


def test_prescan_and_clue_first_sorting_on_libang():
    tmp_dir = tempfile.mkdtemp(prefix="job_assistant_sort_")
    tmp_cards = os.path.join(tmp_dir, "cards.json")
    write_mock_cards(tmp_cards)
    try:
        cards = load_cards(tmp_cards)
        with open("libang_reqs.json", encoding="utf-8-sig") as f:
            reqs = json.load(f)
        rows, _ = analyze(reqs, cards, mode="rules", verbose=False)

        # 1. AI应用 去掉 "AI" 后不应误命中 项目C 的 "AI编程工具"
        clues_ai = agent_mod.inspect_cards("AI应用", cards)
        assert len(clues_ai) == 1 and clues_ai[0]["card_id"] == "项目A" and clues_ai[0]["matched_terms"] == ["大模型"], clues_ai

        # 2. 技术文档 去掉 "核查" 后不应误命中 项目B
        assert agent_mod.inspect_cards("技术文档", cards) == []

        # 3. 全量预翻卡 + 有线索优先排序
        clues_map = agent_mod.prescan_lost_clues(rows, cards)
        ranked = agent_mod.top_lost_items(rows, top_k=None, clues_by_keyword=clues_map)
        assert len(ranked) == 18, f"期望 18 条失分项，实际 {len(ranked)}"

        with_clues = [r for r in ranked if r["has_clue"]]
        without_clues = [r for r in ranked if not r["has_clue"]]
        assert len(with_clues) == 5, [r["keyword"] for r in with_clues]
        assert len(without_clues) == 13

        assert [r["keyword"] for r in ranked[:5]] == [
            "AI应用", "接口调用", "大模型API", "代码仓库", "大语言模型"
        ], [r["keyword"] for r in ranked[:6]]
        api_rank = [r["keyword"] for r in ranked].index("大模型API") + 1
        assert api_rank <= 3, f"大模型API 应进入前 3，实际第 {api_rank}"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_suggest_card_id_pure_code_no_model_trust():
    tmp_dir = tempfile.mkdtemp(prefix="job_assistant_suggest_")
    tmp_cards = os.path.join(tmp_dir, "cards.json")
    write_mock_cards(tmp_cards)
    try:
        cards = load_cards(tmp_cards)
        with open("libang_reqs.json", encoding="utf-8-sig") as f:
            reqs = json.load(f)
        rows, _ = analyze(reqs, cards, mode="rules", verbose=False)
        clues = agent_mod.prescan_lost_clues(rows, cards)

        # 1. 回答字面出现卡片编号 -> 唯一命中
        assert agent_mod.suggest_card_id("在项目A里用Git管理提交记录", "Git", cards, clues) == "项目A"
        # 2. 回答字面出现单卡独有标题词 -> 唯一命中
        assert agent_mod.suggest_card_id("在图书推荐系统里写了接口调用", "接口调用", cards, clues) == "项目A"
        # 3. 回答同时提到两张卡 -> 不唯一，必须留空
        assert agent_mod.suggest_card_id("项目A和项目C都用了Git提交", "Git", cards, clues) == ""
        # 4. 回答只出现通用词“工具” -> 不能撞车，留空
        assert agent_mod.suggest_card_id("平时写了个小工具用Git做版本管理", "Git", cards, clues) == ""
        # 5. 回答没提卡名，但翻卡线索唯一命中 1 张卡 -> 采用唯一线索卡
        assert agent_mod.suggest_card_id("放到了GitHub上公开源码和README", "代码仓库", cards, clues) == "项目C"
        # 6. 回答没提卡名，翻卡线索命中 2 张卡（接口调用 -> 项目A+项目C） -> 留空
        assert agent_mod.suggest_card_id("调过第三方HTTP接口并做了失败重试", "接口调用", cards, clues) == ""
        # 7. 回答没提卡名且无线索 -> 留空，绝不默认写第一张卡
        assert agent_mod.suggest_card_id("写代码时常用Git建分支提PR", "Git", cards, clues) == ""
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_full_agent_loop_manual_card_and_level_validation():
    tmp_dir = tempfile.mkdtemp(prefix="job_assistant_agent_")
    tmp_cards = os.path.join(tmp_dir, "cards.json")
    backup_dir = os.path.join(tmp_dir, "backups")
    write_mock_cards(tmp_cards)

    with open("libang_reqs.json", encoding="utf-8-sig") as f:
        reqs = json.load(f)

    scripted = [
        json.dumps({"action": "ask_user", "keyword": "代码仓库", "question": "项目C标题标了开源，你有公开的 GitHub 代码仓库吗？", "thought": "预翻卡发现标题有开源线索"}, ensure_ascii=False),
        # 即使模型乱返回一个错误的 card_id="项目B" 和 level="做过"，代码也必须完全忽略模型猜测
        json.dumps({"has_experience": True, "has_concrete_detail": True, "card_id": "项目B", "skill_name": "代码仓库", "level": "做过", "reason": "用户明确表示项目托管在GitHub并自己维护"}, ensure_ascii=False),
        json.dumps({"action": "ask_user", "keyword": "Git", "question": "岗位要求熟悉 Git，你是没做过还是漏写了？", "thought": "Git是3分必须项"}, ensure_ascii=False),
        json.dumps({"action": "finish", "summary": "已补齐真实的代码仓库经历并重新算分，Git 确认未做过不予编造。", "thought": "关键疑点已核实完毕"}, ensure_ascii=False),
    ]

    try:
        session = agent_mod.RecoveryAgentSession(
            reqs,
            cards_path=tmp_cards,
            model="custom-local-model:7b",
            max_questions=2,
            llm_fn=lambda prompt, model: scripted.pop(0),
            backup_dir=backup_dir,
        )
        assert session.initial_score == 20
        assert any(t["action"] == "prescan_cards" for t in session.trace)

        st1 = session.step_until_pause()
        assert st1["status"] == "waiting_answer" and st1["current_question"]["keyword"] == "代码仓库"

        st2 = session.submit_answer("是的，把项目代码托管到 GitHub 上公开维护并写了使用说明")
        assert st2["status"] == "waiting_confirm", st2
        # 建议卡必须来自唯一线索“项目C”，绝不采信模型胡乱给的“项目B”
        assert st2["pending_update"]["card_id"] == "项目C"
        # 熟练度绝不预选
        assert st2["pending_update"]["level"] == ""
        assert not os.path.exists(backup_dir)

        # 不传 level 必须拒绝写入，并保留 waiting_confirm 状态不丢失
        try:
            session.confirm_update(approve=True, card_id="项目C", level="")
            assert False, "未选熟练度不应允许确认"
        except ValueError:
            assert session.status == "waiting_confirm" and session.pending_update is not None

        # 显式传入卡片与熟练度后才自动备份写卡重算
        st3 = session.confirm_update(approve=True, card_id="项目C", level="做过")
        assert os.path.isdir(backup_dir) and len(os.listdir(backup_dir)) == 1
        backup_file = os.path.join(backup_dir, os.listdir(backup_dir)[0])
        assert load_cards(backup_file) == MOCK_TEST_CARDS
        assert st3["current_score"] == 24
        assert st3["status"] == "waiting_answer" and st3["current_question"]["keyword"] == "Git"

        st4 = session.submit_answer("没做过")
        assert st4["status"] == "finished" and st4["current_score"] == 24
        assert len(os.listdir(backup_dir)) == 1
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_vague_answer_free_followup_and_quota():
    for vague in ("做过", "会", "有", "用过", "是的，我做过", "用过一下，漏写了"):
        assert agent_mod._is_vague_positive_answer(vague) is True, vague
    for concrete in ("在项目A图书推荐系统里调用本地Ollama接口", "项目C放在GitHub开源维护"):
        assert agent_mod._is_vague_positive_answer(concrete) is False, concrete

    tmp_dir = tempfile.mkdtemp(prefix="job_assistant_vague_")
    tmp_cards = os.path.join(tmp_dir, "cards.json")
    backup_dir = os.path.join(tmp_dir, "backups")
    write_mock_cards(tmp_cards)

    with open("libang_reqs.json", encoding="utf-8-sig") as f:
        reqs = json.load(f)

    scripted = [
        json.dumps({"action": "ask_user", "keyword": "大模型API", "question": "你在项目A里调用本地大模型是通过 API 吗？", "thought": "核实大模型API"}, ensure_ascii=False),
        json.dumps({"has_experience": True, "has_concrete_detail": True, "skill_name": "大模型API", "reason": "项目A里用HTTP请求调用本地Ollama大模型生成推荐语"}, ensure_ascii=False),
        json.dumps({"action": "ask_user", "keyword": "Git", "question": "岗位要求 Git，你是没做过还是漏写了？", "thought": "核实Git"}, ensure_ascii=False),
        json.dumps({"has_experience": True, "has_concrete_detail": False, "skill_name": "Git", "reason": "没说具体项目和做法"}, ensure_ascii=False),
    ]

    try:
        session = agent_mod.RecoveryAgentSession(
            reqs,
            cards_path=tmp_cards,
            max_questions=2,
            llm_fn=lambda prompt, model: scripted.pop(0),
            backup_dir=backup_dir,
        )
        st1 = session.step_until_pause()
        assert st1["status"] == "waiting_answer" and st1["question_count"] == 1

        st_f1 = session.submit_answer("做过")
        assert st_f1["status"] == "waiting_answer" and st_f1["pending_update"] is None
        assert st_f1["question_count"] == 1
        assert st_f1["current_question"]["is_followup"] is True

        st_ok = session.submit_answer("在项目A里通过本地 HTTP 接口调用 Ollama 大模型给用户生成推荐语")
        assert st_ok["status"] == "waiting_confirm" and st_ok["pending_update"]["card_id"] == "项目A"
        assert st_ok["pending_update"]["level"] == ""

        if st_ok["pending_update"].get("is_merged"):
            st2 = session.confirm_update(
                approve=True,
                selections=[{"keyword": "大模型API", "card_id": "项目A", "level": "只用过一下"}],
            )
        else:
            st2 = session.confirm_update(approve=True, card_id="项目A", level="只用过一下")
        assert st2["status"] == "waiting_answer" and st2["current_question"]["keyword"] == "Git"
        assert st2["question_count"] == 2

        st_f2 = session.submit_answer("平时大概接触过一点")
        assert st_f2["status"] == "waiting_answer" and st_f2["current_question"]["is_followup"] is True
        assert st_f2["question_count"] == 2 and st_f2["pending_update"] is None

        st_end = session.submit_answer("就是会")
        assert st_end["status"] == "finished" and st_end["pending_update"] is None
        assert "Git" not in json.dumps(load_cards(tmp_cards), ensure_ascii=False)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_cli_manual_card_level_and_thought_output():
    tmp_dir = tempfile.mkdtemp(prefix="job_assistant_cli_")
    tmp_cards = os.path.join(tmp_dir, "cards.json")
    backup_dir = os.path.join(tmp_dir, "backups")
    write_mock_cards(tmp_cards)

    with open("libang_reqs.json", encoding="utf-8-sig") as f:
        reqs = json.load(f)

    scripted_llm = [
        json.dumps({"action": "ask_user", "keyword": "Git", "question": "岗位要求 Git，你在项目里用过吗？", "thought": "这是CLI思考测试1"}, ensure_ascii=False),
        json.dumps({"has_experience": True, "has_concrete_detail": True, "skill_name": "Git", "reason": "平时写脚本用Git管理提交和分支"}, ensure_ascii=False),
    ]
    # 模拟用户输入：
    # 1. 回答具体做法但不提卡名 -> card_id 留空
    # 2. 选卡时先直接敲回车 ""（必须被拒绝） -> 再输 "3" 选项目C
    # 3. 选档时先直接敲回车 ""（必须被拒绝） -> 再输 "2" 选只用过一下
    # 4. 最终确认输入 "y"
    scripted_inputs = iter([
        "平时写小脚本用Git做代码提交和分支管理",
        "",
        "3",
        "",
        "2",
        "y",
    ])
    printed = []
    seen_input_prompts = []

    def spy_input(prompt):
        seen_input_prompts.append(prompt)
        return next(scripted_inputs)

    try:
        session = agent_mod.RecoveryAgentSession(
            reqs,
            cards_path=tmp_cards,
            max_questions=1,
            llm_fn=lambda prompt, model: scripted_llm.pop(0),
            backup_dir=backup_dir,
        )
        final_state = agent_mod.run_cli(
            session=session,
            input_fn=spy_input,
            print_fn=printed.append,
        )
        assert seen_input_prompts and all(p == "> " for p in seen_input_prompts), f"输入提示必须统一为 '> '：{seen_input_prompts}"
        out_text = "\n".join(printed)
        assert "思考(thought)：这是CLI思考测试1" in out_text, out_text
        assert "思考(thought)：追问次数已用完" in out_text, out_text
        assert "选卡不允许直接回车采用建议" in out_text, out_text
        assert "熟练度必须明确输入 1 或 2" in out_text, out_text
        assert final_state["status"] == "finished"
        assert final_state["current_score"] == 23

        updated_cards = load_cards(tmp_cards)
        trans = next(c for c in updated_cards if c["id"] == "项目C")
        assert "Git（只用过一下）" in trans["skills"], trans["skills"]
        # 第一张卡“项目A”绝不能被默认写入 Git
        bishe = next(c for c in updated_cards if c["id"] == "项目A")
        assert not any("Git" in s for s in bishe["skills"]), bishe["skills"]
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_web_agent_routes_no_preselect_and_validation():
    tmp_dir = tempfile.mkdtemp(prefix="job_assistant_web_agent_")
    tmp_cards = os.path.join(tmp_dir, "cards.json")
    backup_dir = os.path.join(tmp_dir, "backups")
    write_mock_cards(tmp_cards)

    scripted = [
        json.dumps({"action": "ask_user", "keyword": "Git", "question": "你用过 Git 吗？", "thought": "核实 Git"}, ensure_ascii=False),
        json.dumps({"has_experience": True, "has_concrete_detail": True, "skill_name": "Git", "reason": "平时写脚本用Git提代码"}, ensure_ascii=False),
        json.dumps({"action": "finish", "summary": "已更新 Git 记录。", "thought": "结束"}, ensure_ascii=False),
    ]

    web_app.app.config["CARDS_PATH"] = tmp_cards
    web_app.app.config["AGENT_BACKUP_DIR"] = backup_dir
    web_app.app.config["AGENT_LLM_FN"] = lambda prompt, model: scripted.pop(0)
    web_app.app.config["TESTING"] = True
    client = web_app.app.test_client()

    try:
        r1 = client.post("/demo/libang", data={"mode": "rules"})
        assert r1.status_code == 200
        m_aid = re.search(r'name="analysis_id" value="([^"]+)"', r1.get_data(as_text=True))
        assert m_aid

        r2 = client.post("/agent/start", data={"analysis_id": m_aid.group(1), "agent_model": "qwen2.5-coder:7b", "max_questions": "1"})
        assert r2.status_code == 200
        html2 = r2.get_data(as_text=True)
        assert "预翻卡扫描" in html2 and "岗位要求「Git」" in html2
        m_sid = re.search(r'name="session_id" value="([^"]+)"', html2)
        assert m_sid

        # 回答不提卡名 -> 确认表单里卡片不预选、熟练度不预选
        r3 = client.post("/agent/answer", data={"session_id": m_sid.group(1), "answer": "平时写代码时用 Git 提交版本"})
        assert r3.status_code == 200
        html3 = r3.get_data(as_text=True)
        assert "请确认经历卡变更" in html3
        m_box = re.search(r'<div class="confirm-box">.*?</div>\s*</div>', html3, re.S)
        assert m_box, html3
        confirm_html = m_box.group(0)
        assert "selected" not in confirm_html, f"确认框内卡片与熟练度均不应预选：{confirm_html}"

        # 忘选熟练度点确认 -> 被拦截并保留确认表单，不写卡
        r_missing = client.post("/agent/confirm", data={
            "session_id": m_sid.group(1),
            "decision": "approve",
            "card_id": "项目A",
            "skill_name": "Git",
            "level": "",
        })
        assert r_missing.status_code == 200
        html_missing = r_missing.get_data(as_text=True)
        assert "请明确选择熟练度档位" in html_missing
        assert "请确认经历卡变更" in html_missing
        assert not os.path.exists(backup_dir)

        # 补选卡与熟练度提交 -> 备份写卡并重算 20 -> 23
        r4 = client.post("/agent/confirm", data={
            "session_id": m_sid.group(1),
            "decision": "approve",
            "card_id": "项目A",
            "skill_name": "Git",
            "level": "只用过一下",
        })
        assert r4.status_code == 200
        html4 = r4.get_data(as_text=True)
        assert "核查已结束" in html4 and "匹配度 23 分" in html4
        assert len(os.listdir(backup_dir)) == 1
    finally:
        web_app.app.config["AGENT_LLM_FN"] = None
        web_app.app.config["AGENT_BACKUP_DIR"] = None
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_max_questions_default_5_and_configurable():
    tmp_dir = tempfile.mkdtemp(prefix="job_assistant_maxq_")
    tmp_cards = os.path.join(tmp_dir, "cards.json")
    backup_dir = os.path.join(tmp_dir, "backups")
    write_mock_cards(tmp_cards)
    with open("libang_reqs.json", encoding="utf-8-sig") as f:
        reqs = json.load(f)

    # 验证默认 max_questions == 5，同线索句项合并成 1 题，代码仓库在第 2 题即可问到
    targets = ["AI应用", "代码仓库", "Agent", "工具调用", "沙盒执行"]
    scripted = [
        json.dumps({"action": "ask_user", "keyword": kw, "thought": f"问 {kw}"}, ensure_ascii=False)
        for kw in targets
    ]
    try:
        session = agent_mod.RecoveryAgentSession(
            reqs,
            cards_path=tmp_cards,
            llm_fn=lambda prompt, model: scripted.pop(0),
            backup_dir=backup_dir,
        )
        assert session.max_questions == 5, f"默认 max_questions 应为 5，实际 {session.max_questions}"
        assert session.max_steps >= 15

        asked_order = []
        st = session.step_until_pause()
        while st["status"] == "waiting_answer":
            asked_order.append(st["current_question"]["keyword"])
            st = session.submit_answer("没做过")
        assert asked_order == targets, asked_order
        assert "代码仓库" in asked_order and st["status"] == "finished"

        # 验证网页表单默认值 5 与自定义 max_questions=6 生效
        web_scripted = [
            json.dumps({"action": "ask_user", "keyword": "AI应用", "question": "核实AI应用", "thought": "t"}, ensure_ascii=False)
        ]
        web_app.app.config["CARDS_PATH"] = tmp_cards
        web_app.app.config["AGENT_BACKUP_DIR"] = backup_dir
        web_app.app.config["AGENT_LLM_FN"] = lambda prompt, model: web_scripted.pop(0)
        web_app.app.config["TESTING"] = True
        client = web_app.app.test_client()

        r1 = client.post("/demo/libang", data={"mode": "rules"})
        html1 = r1.get_data(as_text=True)
        assert 'name="max_questions" value="5"' in html1
        m_aid = re.search(r'name="analysis_id" value="([^"]+)"', html1)
        assert m_aid

        r2 = client.post("/agent/start", data={
            "analysis_id": m_aid.group(1),
            "agent_model": "qwen2.5-coder:7b",
            "max_questions": "6",
        })
        assert r2.status_code == 200
        assert "已追问：1 / 6 轮" in r2.get_data(as_text=True)
    finally:
        web_app.app.config["AGENT_LLM_FN"] = None
        web_app.app.config["AGENT_BACKUP_DIR"] = None
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_skip_vs_negative_quota_and_trace():
    tmp_dir = tempfile.mkdtemp(prefix="job_assistant_skip_")
    tmp_cards = os.path.join(tmp_dir, "cards.json")
    backup_dir = os.path.join(tmp_dir, "backups")
    write_mock_cards(tmp_cards)
    with open("libang_reqs.json", encoding="utf-8-sig") as f:
        reqs = json.load(f)

    # max_questions=2：验证跳过 1 次（退还次数）+ 有效回答 1 次（清零连续跳过）+ 再跳过 1 次不会提前结束，
    # 并且模型即便试图重复问已跳过项也会被拦下；随后再验证连续跳过 2 次立即 finish
    scripted = [
        json.dumps({"action": "ask_user", "keyword": "AI应用", "thought": "t1"}, ensure_ascii=False),
        json.dumps({"action": "ask_user", "keyword": "代码仓库", "thought": "t2"}, ensure_ascii=False),
        # 故意测试：模型即便想重复问已跳过的 AI应用，代码也必须拦下改问下一个未问项 Agent
        json.dumps({"action": "ask_user", "keyword": "AI应用", "thought": "dup"}, ensure_ascii=False),
        json.dumps({"action": "ask_user", "keyword": "Git", "thought": "t4"}, ensure_ascii=False),
    ]
    try:
        session = agent_mod.RecoveryAgentSession(
            reqs,
            cards_path=tmp_cards,
            max_questions=2,
            llm_fn=lambda prompt, model: scripted.pop(0),
            backup_dir=backup_dir,
        )
        st1 = session.step_until_pause()
        assert st1["current_question"]["keyword"] == "AI应用" and st1["question_count"] == 1

        # 1. 直接回车 -> 算跳过，退还次数后再问下一条 代码仓库（question_count 仍为 1），trace 与“确认没有”分开
        st2 = session.submit_answer("")
        assert st2["current_question"]["keyword"] == "代码仓库" and st2["question_count"] == 1
        skip_entries = [t for t in st2["trace"] if t["action"] == "skip_question"]
        assert len(skip_entries) == 1 and "跳过" in skip_entries[0]["detail"]
        assert "确认没有" not in skip_entries[0]["detail"]
        assert "AI应用" in st2["skipped_keywords"]

        # 2. 输入“没做过” -> 算确认没有，占用 1 次追问并清零连续跳过；模型试图重复问 AI应用 时被拦下，顺延到 Agent
        st3 = session.submit_answer("没做过")
        assert st3["current_question"]["keyword"] == "Agent", st3["current_question"]
        assert st3["question_count"] == 2
        neg_entries = [t for t in st3["trace"] if t["action"] == "parse_answer"]
        assert len(neg_entries) == 1 and "确认没有" in neg_entries[0]["detail"]

        # 3. 再显式输入“跳过” -> 因上次非跳过已清零，不会提前结束，且退还第 2 次名额，继续问 Git
        st4 = session.submit_answer("跳过")
        assert st4["status"] == "waiting_answer" and st4["current_question"]["keyword"] == "Git"
        assert st4["question_count"] == 2

        # 4. 再次输入“没做过” -> 占满 2 轮有效追问，正常 finish
        st5 = session.submit_answer("没做过")
        assert st5["status"] == "finished" and st5["question_count"] == 2

        # 5. 连续跳过 2 次 -> 直接 finish，trace 写明“连续跳过，结束核查”
        consec_scripted = [
            json.dumps({"action": "ask_user", "keyword": "AI应用", "thought": "t1"}, ensure_ascii=False),
            json.dumps({"action": "ask_user", "keyword": "代码仓库", "thought": "t2"}, ensure_ascii=False),
        ]
        s_consec = agent_mod.RecoveryAgentSession(
            reqs,
            cards_path=tmp_cards,
            max_questions=5,
            llm_fn=lambda prompt, model: consec_scripted.pop(0),
            backup_dir=backup_dir,
        )
        s_consec.step_until_pause()
        s_consec.submit_answer("")  # 第 1 次跳过
        st_stop = s_consec.submit_answer("跳过")  # 第 2 次连续跳过
        assert st_stop["status"] == "finished", st_stop
        assert st_stop["question_count"] == 0
        finish_traces = [t for t in st_stop["trace"] if t["action"] == "finish"]
        assert len(finish_traces) == 1 and "连续跳过，结束核查" in finish_traces[0]["detail"]
        assert "连续跳过，结束核查" in finish_traces[0]["thought"]

        # 5. 网页端验证“暂时跳过（不占次数）”按钮
        web_scripted = [
            json.dumps({"action": "ask_user", "keyword": "AI应用", "question": "问AI应用", "thought": "t"}, ensure_ascii=False),
            json.dumps({"action": "ask_user", "keyword": "接口调用", "question": "问接口调用", "thought": "t"}, ensure_ascii=False),
        ]
        web_app.app.config["CARDS_PATH"] = tmp_cards
        web_app.app.config["AGENT_BACKUP_DIR"] = backup_dir
        web_app.app.config["AGENT_LLM_FN"] = lambda prompt, model: web_scripted.pop(0)
        web_app.app.config["TESTING"] = True
        client = web_app.app.test_client()

        r1 = client.post("/demo/libang", data={"mode": "rules"})
        m_aid = re.search(r'name="analysis_id" value="([^"]+)"', r1.get_data(as_text=True))
        r2 = client.post("/agent/start", data={"analysis_id": m_aid.group(1), "max_questions": "2"})
        html2 = r2.get_data(as_text=True)
        assert "暂时跳过（不占次数）" in html2 and "确认没做过" in html2
        m_sid = re.search(r'name="session_id" value="([^"]+)"', html2)

        r3 = client.post("/agent/answer", data={"session_id": m_sid.group(1), "skip_mode": "skip"})
        html3 = r3.get_data(as_text=True)
        assert "跳过此项" in html3 and "已追问：1 / 2 轮" in html3
        assert "确认没有" not in html3
    finally:
        web_app.app.config["AGENT_LLM_FN"] = None
        web_app.app.config["AGENT_BACKUP_DIR"] = None
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_clue_question_quotes_card_sentence_and_blocks_jd_parrot():
    tmp_dir = tempfile.mkdtemp(prefix="job_assistant_clueq_")
    tmp_cards = os.path.join(tmp_dir, "cards.json")
    backup_dir = os.path.join(tmp_dir, "backups")
    write_mock_cards(tmp_cards)
    with open("libang_reqs.json", encoding="utf-8-sig") as f:
        reqs = json.load(f)

    try:
        cards = load_cards(tmp_cards)
        # 1. 验证精准切句 matched_sentence（不带后面无关的“借助AI编程工具完成”）
        clues_api = agent_mod.inspect_cards("大模型API", cards)
        assert len(clues_api) == 1
        assert "调用本地大模型写一句推荐语" in clues_api[0]["matched_sentence"]
        assert "借助AI编程工具完成" not in clues_api[0]["matched_sentence"]

        clues_if = agent_mod.inspect_cards("接口调用", cards)
        trans_clue = next(c for c in clues_if if c["card_id"] == "项目C")
        assert trans_clue["matched_sentence"] == "在线翻译出错自动回落离线", trans_clue

        clues_repo = agent_mod.inspect_cards("代码仓库", cards)
        assert clues_repo[0]["matched_sentence"] == "屏幕取词工具（开源）"

        # 2. 端到端测试：
        #    (a) 模型标 AI应用 但私自写了个问 大模型API / 全过程 的 question -> 代码忽略模型问句，按 keyword=AI应用 填入并引用项目A原文
        #    (b) 模型给了无效 keyword 触发兜底成未问项（且附带问 沙盒执行 的串台问句）-> 标签与问句必须严格一致，且后面问 沙盒执行 时绝不重复
        #    (c) 无线索项 Git -> 走无线索模板，技能名由代码填入 Git
        bishe_sent = clues_api[0]["matched_sentence"]
        scripted = [
            json.dumps({
                "action": "ask_user",
                "keyword": "AI应用",
                "question": "围绕大模型API，你是否做过从原型开发到部署迭代全过程？",
                "thought": "测试禁止标AI应用却问大模型API",
            }, ensure_ascii=False),
            json.dumps({
                "action": "ask_user",
                "keyword": "无效技能名",
                "question": "岗位要求沙盒执行，你在项目A里做过吗？",
                "thought": "测试兜底改keyword时绝不能遗留旧question造成沙盒执行重复",
            }, ensure_ascii=False),
            json.dumps({
                "action": "ask_user",
                "keyword": "沙盒执行",
                "question": "随便写个问Agent的错问句",
                "thought": "正式问沙盒执行",
            }, ensure_ascii=False),
            json.dumps({
                "action": "ask_user",
                "keyword": "沙盒执行",
                "thought": "试图重复问沙盒执行，必须被拦下",
            }, ensure_ascii=False),
            json.dumps({
                "action": "ask_user",
                "keyword": "Git",
                "thought": "问无线索项Git",
            }, ensure_ascii=False),
        ]
        session = agent_mod.RecoveryAgentSession(
            reqs,
            cards_path=tmp_cards,
            max_questions=5,
            llm_fn=lambda prompt, model: scripted.pop(0),
            backup_dir=backup_dir,
        )
        # (a) 标 AI应用（合并题），问句必须带「AI应用」且引用项目A原文，不含“全过程”
        st1 = session.step_until_pause()
        q1 = st1["current_question"]["question"]
        assert st1["current_question"]["keyword"] == "AI应用"
        assert "「AI应用」" in q1 and bishe_sent in q1 and "具体是怎么做的" in q1, q1
        assert "全过程" not in q1, q1

        # (b) 无效 keyword 兜底成下一个未问项 代码仓库，问句必须围绕「代码仓库」，绝不能遗留“沙盒执行”
        st2 = session.submit_answer("没做过")
        assert st2["current_question"]["keyword"] == "代码仓库"
        assert "「代码仓库」" in st2["current_question"]["question"]
        assert "沙盒执行" not in st2["current_question"]["question"]

        # (c) 正式问 沙盒执行：问句必须围绕「沙盒执行」，绝不能变成 Agent
        st3 = session.submit_answer("没做过")
        assert st3["current_question"]["keyword"] == "沙盒执行"
        assert "「沙盒执行」" in st3["current_question"]["question"]
        assert "Agent" not in st3["current_question"]["question"]

        # (d) 模型再次试图选 沙盒执行 -> 必须被拦截顺延到其他未问项，沙盒执行绝不被问两次
        st4 = session.submit_answer("没做过")
        assert st4["current_question"]["keyword"] != "沙盒执行"
        assert "沙盒执行" not in st4["current_question"]["question"]

        # (e) 无线索项 Git -> 走无线索模板且严格带「Git」
        st5 = session.submit_answer("没做过")
        assert st5["current_question"]["keyword"] == "Git"
        assert "「Git」" in st5["current_question"]["question"]
        assert "没做过" in st5["current_question"]["question"] and "漏写" in st5["current_question"]["question"]
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_no_clue_grounding_validation_blocks_forced_card_quotes():
    tmp_dir = tempfile.mkdtemp(prefix="job_assistant_ground_")
    tmp_cards = os.path.join(tmp_dir, "cards.json")
    write_mock_cards(tmp_cards)
    try:
        cards = load_cards(tmp_cards)
        bishe_sent = agent_mod.inspect_cards("大模型API", cards)[0]["matched_sentence"]

        # 1. 无线索项 Git 硬套项目B标题 -> 校验不通过，必须强制回到无线索模板
        bad_git_q = "你在「项目B」标题里写了「库存盘点脚本测试」，围绕「Git」怎么做的？"
        assert agent_mod.is_question_grounded(bad_git_q, "Git", [], cards) is False
        fixed_git = agent_mod.enforce_question_grounding(bad_git_q, "Git", [], cards)
        assert fixed_git == agent_mod._build_no_clue_question("Git")
        assert "库存盘点脚本测试" not in fixed_git

        # 2. 无线索项 沙盒执行 硬套项目A推荐语 -> 校验不通过，强制回到无线索模板
        bad_sandbox_q = f"你在「项目A」正文里写了「{bishe_sent}」，围绕「沙盒执行」具体怎么做的？"
        assert agent_mod.is_question_grounded(bad_sandbox_q, "沙盒执行", [], cards) is False
        fixed_sandbox = agent_mod.enforce_question_grounding(bad_sandbox_q, "沙盒执行", [], cards)
        assert fixed_sandbox == agent_mod._build_no_clue_question("沙盒执行")
        assert "推荐" not in fixed_sandbox and "大模型" not in fixed_sandbox

        # 3. 有线索项 AI应用 错误引用未命中卡（项目B）的标题 -> 校验不通过，强制重置为引用项目A命中原文
        clues_ai = agent_mod.inspect_cards("AI应用", cards)
        bad_ai_q = f"你在「项目A」写了「{bishe_sent}」，也在「库存盘点脚本测试」里做了「AI应用」，具体怎么做的？"
        assert agent_mod.is_question_grounded(bad_ai_q, "AI应用", clues_ai, cards) is False
        fixed_ai = agent_mod.enforce_question_grounding(bad_ai_q, "AI应用", clues_ai, cards)
        assert agent_mod.is_question_grounded(fixed_ai, "AI应用", clues_ai, cards) is True
        assert bishe_sent in fixed_ai and "库存盘点脚本测试" not in fixed_ai
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_real_concrete_answers_not_vague_and_three_trace_wordings():
    # 典型口语具体回答示例：绝不得判成笼统！
    real_ans_1 = "用算法算完后连本地模型出推荐语"
    real_ans_2 = "写脚本读本地卡片数据然后自动匹配岗位"
    for ans in (real_ans_1, real_ans_2):
        assert agent_mod._is_vague_positive_answer(ans) is False, ans
        assert agent_mod._has_concrete_action(ans) is True, ans

    tmp_dir = tempfile.mkdtemp(prefix="job_assistant_real_ans_")
    tmp_cards = os.path.join(tmp_dir, "cards.json")
    backup_dir = os.path.join(tmp_dir, "backups")
    write_mock_cards(tmp_cards)
    with open("libang_reqs.json", encoding="utf-8-sig") as f:
        reqs = json.load(f)

    # 端到端验证：
    # 1) 真实回答 1（即使模型误回 verdict="vague"）也绝不判笼统，直接进确认（且 trace 绝无“只有笼统肯定词”）
    # 2) 真实回答 2（即使模型误回 verdict="vague"）也绝不判笼统，且卡片留空不默认第一张卡
    # 3) 三套文案严格分开：笼统 / 具体但不相关 / 确认没有
    scripted = [
        json.dumps({"action": "ask_user", "keyword": "大模型API", "thought": "问大模型API"}, ensure_ascii=False),
        # 故意模拟 7b 误把真实回答 1 判成 vague -> 代码层必须放行，不判笼统！
        json.dumps({"verdict": "vague", "skill_name": "大模型API", "reason": "运用算法然后链接本地模型出评语"}, ensure_ascii=False),
        json.dumps({"action": "ask_user", "keyword": "工作流编排", "thought": "问工作流编排"}, ensure_ascii=False),
        # 故意模拟 7b 误把真实回答 2 判成 vague -> 代码层必须放行，不判笼统！
        json.dumps({"verdict": "vague", "skill_name": "工作流编排", "reason": "用代码读卡然后自动匹配岗位"}, ensure_ascii=False),
        json.dumps({"action": "ask_user", "keyword": "沙盒执行", "thought": "问沙盒执行"}, ensure_ascii=False),
        # 具体但不相关分支
        json.dumps({"verdict": "irrelevant", "skill_name": "沙盒执行", "reason": "只是调用本地大模型出评语，未涉及隔离沙盒执行"}, ensure_ascii=False),
        json.dumps({"action": "ask_user", "keyword": "Git", "thought": "问Git"}, ensure_ascii=False),
        # 确认没有分支（通过自然语言回答）
        json.dumps({"verdict": "negative", "skill_name": "Git", "reason": "用户说以前没用过版本管理工具"}, ensure_ascii=False),
        json.dumps({"action": "finish", "summary": "测试完成", "thought": "done"}, ensure_ascii=False),
    ]
    try:
        s = agent_mod.RecoveryAgentSession(
            reqs,
            cards_path=tmp_cards,
            max_questions=4,
            llm_fn=lambda prompt, model: scripted.pop(0),
            backup_dir=backup_dir,
        )
        # 1. 真实回答 1：不得判笼统，直接进入待确认
        s.step_until_pause()
        st1 = s.submit_answer(real_ans_1)
        assert st1["status"] == "waiting_confirm", f"真实回答1不应判笼统：{st1}"
        assert st1["pending_update"]["card_id"] == "项目A"
        assert all("只有笼统肯定词" not in t.get("thought", "") for t in st1["trace"])

        # 放弃写卡，进入第 2 题 工作流编排
        st2_q = s.confirm_update(approve=False)
        assert st2_q["current_question"]["keyword"] == "工作流编排"

        # 2. 真实回答 2：不得判笼统，直接进入待确认，且新项目未命中已有卡时 card_id 留空
        st2 = s.submit_answer(real_ans_2)
        assert st2["status"] == "waiting_confirm", f"真实回答2不应判笼统：{st2}"
        assert st2["pending_update"]["card_id"] == ""
        assert all("只有笼统肯定词" not in t.get("thought", "") for t in st2["trace"])

        # 放弃写卡，进入第 3 题 沙盒执行
        st3_q = s.confirm_update(approve=False)
        assert st3_q["current_question"]["keyword"] == "沙盒执行"

        # 3a. 先测试“笼统”文案（输入“做过”）
        st_vague = s.submit_answer("做过")
        assert st_vague["status"] == "waiting_answer" and st_vague["current_question"]["is_followup"] is True
        vague_t = st_vague["trace"][-1]
        assert "偏笼统" in vague_t["detail"] and "只有笼统肯定词" not in vague_t["thought"]

        # 3b. 补充具体做法但与沙盒执行不相关 -> 走“具体但不相关”独立文案
        st_irr = s.submit_answer(real_ans_1)
        irr_t = [t for t in st_irr["trace"] if t["action"] == "parse_answer" and t["keyword"] == "沙盒执行"][-1]
        assert "属于具体经历" in irr_t["detail"] and "不直接相关" in irr_t["detail"], irr_t
        assert "未具备真实经历" not in irr_t["thought"] and "确认没有" not in irr_t["detail"]

        # 3c. 进入 Git，走“确认没有”独立文案
        assert st_irr["current_question"]["keyword"] == "Git"
        st_neg = s.submit_answer("以前没用过版本管理工具")
        neg_t = [t for t in st_neg["trace"] if t["action"] == "parse_answer" and t["keyword"] == "Git"][-1]
        assert "确认没有" in neg_t["detail"] and "不直接相关" not in neg_t["detail"], neg_t
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_skill_name_locked_to_keyword_and_upgrade_warning():
    tmp_dir = tempfile.mkdtemp(prefix="job_assistant_lockkw_")
    tmp_cards = os.path.join(tmp_dir, "cards.json")
    backup_dir = os.path.join(tmp_dir, "backups")
    write_mock_cards(tmp_cards)
    with open("libang_reqs.json", encoding="utf-8-sig") as f:
        reqs = json.load(f)

    try:
        # 1. 问 代码仓库（单线索题），即使模型乱返回 skill_name="大模型"，代码也必须锁定为 "代码仓库"
        scripted = [
            json.dumps({"action": "ask_user", "keyword": "代码仓库", "thought": "问代码仓库"}, ensure_ascii=False),
            json.dumps({"verdict": "confirmed", "skill_name": "大模型", "reason": "项目C开源在GitHub"}, ensure_ascii=False),
        ]
        s = agent_mod.RecoveryAgentSession(
            reqs,
            cards_path=tmp_cards,
            max_questions=1,
            llm_fn=lambda prompt, model: scripted.pop(0),
            backup_dir=backup_dir,
        )
        s.step_until_pause()
        st = s.submit_answer("项目C已开源放到GitHub仓库并维护了README")
        assert st["status"] == "waiting_confirm"
        assert st["pending_update"]["skill_name"] == "代码仓库", st["pending_update"]
        s.confirm_update(approve=True, card_id="项目C", skill_name="大模型", level="做过")
        trans = next(c for c in load_cards(tmp_cards) if c["id"] == "项目C")
        bishe = next(c for c in load_cards(tmp_cards) if c["id"] == "项目A")
        assert "代码仓库（做过）" in trans["skills"]
        assert "大模型（只用过一下）" in bishe["skills"], "原有大模型档位不应被篡改"

        # 2. 修改卡内已有技能档位时，醒目提示“将把 X 从 只用过一下 升为 做过”
        cards = load_cards(tmp_cards)
        up = agent_mod.describe_card_skill_change(cards, "项目A", "大模型", "做过")
        assert up["exists"] is True and up["is_upgrade"] is True
        assert "将把「项目A」中的 大模型 从「只用过一下」升为「做过」" in up["warning"], up

        # 3. CLI 升级已有技能时必须把醒目提示打印出来
        reqs_llm = [{"keyword": "大模型", "quote": "具备大模型开发经验", "label": "必须"}]
        cli_scripted = [
            json.dumps({"action": "ask_user", "keyword": "大模型", "thought": "问大模型"}, ensure_ascii=False),
            json.dumps({"verdict": "confirmed", "reason": "项目A里深入集成了大模型"}, ensure_ascii=False),
            json.dumps({"action": "finish", "summary": "ok", "thought": "ok"}, ensure_ascii=False),
        ]
        cli_inputs = iter(["在项目A里完整集成了本地大模型服务并做了异常处理", "1", "1", "y"])
        printed = []
        s_cli = agent_mod.RecoveryAgentSession(
            reqs_llm,
            cards_path=tmp_cards,
            llm_fn=lambda prompt, model: cli_scripted.pop(0),
            backup_dir=backup_dir,
        )
        agent_mod.run_cli(session=s_cli, input_fn=lambda p: next(cli_inputs), print_fn=printed.append)
        out = "\n".join(printed)
        assert "将把「项目A」中的 大模型 从「只用过一下」升为「做过」" in out, out
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_duplicate_evidence_warning_only_and_real_answers():
    # 验证同题号不触发，跨题复述同一件事必须触发重复依据提示
    ev = [{
        "turn_id": 1,
        "keyword": "接口调用",
        "card_id": "项目A",
        "answer_text": "用api连本地开源模型",
        "clue_keys": [],
    }]
    # 同题号不触发
    assert agent_mod.find_duplicate_evidence("做过 在项目A里调用了api链接本地开源模型", [], ev, current_turn_id=1) == []
    # 跨题触发
    dups = agent_mod.find_duplicate_evidence("做过 在项目A里调用了api链接本地开源模型", [], ev, current_turn_id=2)
    assert dups == ["接口调用"], dups

    tmp_dir = tempfile.mkdtemp(prefix="job_assistant_dup_")
    tmp_cards = os.path.join(tmp_dir, "cards.json")
    backup_dir = os.path.join(tmp_dir, "backups")
    write_mock_cards(tmp_cards)
    with open("libang_reqs.json", encoding="utf-8-sig") as f:
        reqs = json.load(f)

    scripted = [
        json.dumps({"action": "ask_user", "keyword": "工具调用", "thought": "问工具调用"}, ensure_ascii=False),
        json.dumps({"verdict": "confirmed", "reason": "用api连本地开源模型"}, ensure_ascii=False),
        json.dumps({"action": "ask_user", "keyword": "Git", "thought": "问Git"}, ensure_ascii=False),
        json.dumps({"verdict": "confirmed", "reason": "在项目A里调用了api链接本地开源模型"}, ensure_ascii=False),
    ]
    try:
        s = agent_mod.RecoveryAgentSession(
            reqs,
            cards_path=tmp_cards,
            max_questions=2,
            llm_fn=lambda prompt, model: scripted.pop(0),
            backup_dir=backup_dir,
        )
        # 第 1 题写入 工具调用
        s.step_until_pause()
        st1 = s.submit_answer("用api连本地开源模型")
        assert st1["pending_update"]["duplicate_keywords"] == []
        s.confirm_update(approve=True, card_id="项目A", level="做过")

        # 第 2 题答真实第二句 -> 触发重复依据提示并记录 trace，但不拦截（仍可由用户决定写入）
        st2 = s.submit_answer("做过 在项目A里调用了api链接本地开源模型")
        assert st2["status"] == "waiting_confirm"
        assert st2["pending_update"]["duplicate_keywords"] == ["工具调用"], st2["pending_update"]
        assert "这条依据已用于「工具调用」" in st2["pending_update"]["duplicate_warning"]
        assert any(t["action"] == "duplicate_notice" for t in st2["trace"])

        # 只提示不拦截：用户决定仍要写入时可以顺利写入
        st3 = s.confirm_update(approve=True, card_id="项目A", level="只用过一下")
        bishe = next(c for c in load_cards(tmp_cards) if c["id"] == "项目A")
        assert "Git（只用过一下）" in bishe["skills"]
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_relevance_prompt_has_jd_quote_and_confirm_displays_quote():
    # 校验提示词中通用反例不超过 2 条，且不含立邦专有词
    assert "立邦" not in agent_mod.EXTRACT_PROMPT
    assert "1. " in agent_mod.EXTRACT_PROMPT and "2. " in agent_mod.EXTRACT_PROMPT
    assert "3. " not in agent_mod.EXTRACT_PROMPT.split("常见概念辨析")[1].split("规则：")[0]

    tmp_dir = tempfile.mkdtemp(prefix="job_assistant_rel_")
    tmp_cards = os.path.join(tmp_dir, "cards.json")
    backup_dir = os.path.join(tmp_dir, "backups")
    write_mock_cards(tmp_cards)
    with open("libang_reqs.json", encoding="utf-8-sig") as f:
        reqs = json.load(f)

    seen_prompts = []
    scripted = [
        json.dumps({"action": "ask_user", "keyword": "工具调用", "thought": "问工具调用"}, ensure_ascii=False),
        # 模拟调接口回答对“工具调用”判为不相关
        json.dumps({"verdict": "irrelevant", "reason": "只是调用外部模型API，不是模型自主工具调用"}, ensure_ascii=False),
        json.dumps({"action": "ask_user", "keyword": "大模型API", "thought": "问大模型API"}, ensure_ascii=False),
        # 正常具体回答不得被误判为不相关，应稳走 confirmed
        json.dumps({"verdict": "confirmed", "reason": "项目A里通过HTTP接口调用本地大模型API生成推荐语"}, ensure_ascii=False),
        json.dumps({"action": "finish", "summary": "done", "thought": "done"}, ensure_ascii=False),
    ]

    def spy_llm(prompt, model):
        seen_prompts.append(prompt)
        return scripted.pop(0)

    try:
        s = agent_mod.RecoveryAgentSession(
            reqs,
            cards_path=tmp_cards,
            llm_fn=spy_llm,
            backup_dir=backup_dir,
        )
        # 1. 工具调用（无线索）-> EXTRACT_PROMPT 必须带岗位要求原句，且不相关时记录不相关文案
        s.step_until_pause()
        st1 = s.submit_answer("在项目A里用HTTP请求调了本地模型接口")
        extract_prompt_1 = seen_prompts[1]
        assert "岗位要求原句：" in extract_prompt_1 and "工具调用" in extract_prompt_1
        irr_t = [t for t in st1["trace"] if t["action"] == "parse_answer" and t["keyword"] == "工具调用"][-1]
        assert "不直接相关" in irr_t["detail"]

        # 2. 正常具体回答对上 大模型API（合并题） -> 不被误判为不相关，进入待确认并携带岗位原句
        st2 = s.submit_answer("在项目A里用HTTP请求调用本地Ollama大模型API生成图书推荐语")
        assert st2["status"] == "waiting_confirm", st2
        api_item = next(it for it in st2["pending_update"]["items"] if it["keyword"] == "大模型API")
        assert "能够基于大模型API" in api_item["req_quote"]

        # 3. 验证 CLI 确认前展示岗位要求原句
        printed = []
        cli_inputs = iter(["y", "1", "2", "y", "n", "n", "n"])
        approve, cid, lvl, sels = agent_mod._cli_prompt_confirm(
            st2, input_fn=lambda p: next(cli_inputs), print_fn=printed.append
        )
        assert approve is True and sels == [{"keyword": "大模型API", "card_id": "项目A", "level": "只用过一下"}]
        assert any("岗位要求原句" in line and "能够基于大模型API" in line for line in printed), printed
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_code_finish_summary_and_block_premature_finish_when_clues_remain():
    tmp_dir = tempfile.mkdtemp(prefix="job_assistant_fin_")
    tmp_cards = os.path.join(tmp_dir, "cards.json")
    backup_dir = os.path.join(tmp_dir, "backups")
    write_mock_cards(tmp_cards)
    with open("libang_reqs.json", encoding="utf-8-sig") as f:
        reqs = json.load(f)

    # 决策提示词不再含 finish 选项
    assert '"action": "finish"' not in agent_mod.DECIDE_PROMPT

    # max_questions=3 时，哪怕带线索项全问完了，模型返回 finish 也必须被代码驳回改选下一个无线索未问项！
    scripted = [
        json.dumps({"action": "finish", "summary": "数据结构、Git、技术文档缺乏经历", "thought": "想偷懒结束1"}, ensure_ascii=False),
        json.dumps({"action": "finish", "summary": "数据结构、Git、技术文档缺乏经历", "thought": "想偷懒结束2"}, ensure_ascii=False),
        json.dumps({"verdict": "confirmed", "reason": "项目C开源在GitHub"}, ensure_ascii=False),
        # 带线索项全问完了，但 question_count=1 < max_questions=3，模型再返回 finish 仍必须被驳回，继续问无线索项 Agent！
        json.dumps({"action": "finish", "summary": "数据结构缺乏经历", "thought": "想提前结束"}, ensure_ascii=False),
        json.dumps({"action": "finish", "summary": "Git缺乏经历", "thought": "再想提前结束"}, ensure_ascii=False),
    ]
    try:
        s = agent_mod.RecoveryAgentSession(
            reqs,
            cards_path=tmp_cards,
            max_questions=3,
            llm_fn=lambda prompt, model: scripted.pop(0),
            backup_dir=backup_dir,
        )
        # 第 1 题（合并 4 项）：驳回 finish，问 AI应用（只计 1 题！）
        st1 = s.step_until_pause()
        assert st1["status"] == "waiting_answer" and st1["current_question"]["keyword"] == "AI应用"
        assert st1["question_count"] == 1 and s.asked_turn_count == 1
        assert "不允许模型自主 finish" in st1["current_question"]["thought"]

        # 跳过第 1 题（退还 1 次额度）-> 第 2 题问 代码仓库（有效追问仍为 1）
        st2 = s.submit_answer("")
        assert st2["status"] == "waiting_answer" and st2["current_question"]["keyword"] == "代码仓库"
        assert st2["question_count"] == 1 and s.asked_turn_count == 2

        # 写入 代码仓库 -> 带线索项已全问完，但有效次数仅 1/3，模型返回 finish 仍被驳回，继续问无线索项 Agent！
        st_c = s.submit_answer("项目C是我自己放到 GitHub 公开维护并写了文档的")
        assert st_c["status"] == "waiting_confirm"
        st3 = s.confirm_update(approve=True, card_id="项目C", level="做过")
        assert st3["status"] == "waiting_answer" and st3["current_question"]["keyword"] == "Agent"
        assert st3["question_count"] == 2 and s.asked_turn_count == 3

        # Agent 答没做过 -> 继续问第 3 个有效题（工具调用）
        st4 = s.submit_answer("没做过")
        assert st4["status"] == "waiting_answer" and st4["current_question"]["keyword"] == "工具调用"
        assert st4["question_count"] == 3 and s.asked_turn_count == 4

        # 答没做过 -> 有效次数用完（3/3），由代码判定结束，且结束语分开写“追问几题”与“涉及几个岗位要求”
        st_end = s.submit_answer("没做过")
        assert st_end["status"] == "finished"
        summary = st_end["final_summary"]
        assert "本次共追问 4 题（其中有效 3 题，涉及 7 个岗位要求）" in summary, summary
        assert "写入 1 条（代码仓库→项目C（做过））" in summary, summary
        assert "跳过 4 条" in summary and "AI应用" in summary, summary
        assert "确认没有 2 条（Agent、工具调用）" in summary, summary
        assert "尚未问到的失分项" in summary and "数据结构" in summary and "Git" in summary, summary
        assert "缺乏经历" not in summary, "绝不能采信模型编造的结束语"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_merged_clue_question_single_count_and_no_intra_dup_warning():
    tmp_dir = tempfile.mkdtemp(prefix="job_assistant_merged_")
    tmp_cards = os.path.join(tmp_dir, "cards.json")
    backup_dir = os.path.join(tmp_dir, "backups")
    write_mock_cards(tmp_cards)
    with open("libang_reqs.json", encoding="utf-8-sig") as f:
        reqs = json.load(f)

    scripted = [
        json.dumps({"action": "ask_user", "keyword": "AI应用", "thought": "先问项目A共享线索合并题"}, ensure_ascii=False),
        json.dumps({"verdict": "confirmed", "reason": "项目A用协同过滤算法并调用本地大模型写推荐语"}, ensure_ascii=False),
        json.dumps({"action": "ask_user", "keyword": "代码仓库", "thought": "再问独立的项目C开源线索"}, ensure_ascii=False),
        json.dumps({"action": "ask_user", "keyword": "Git", "thought": "问Git"}, ensure_ascii=False),
        json.dumps({"verdict": "confirmed", "reason": "用同一句回答测试跨题重复提示"}, ensure_ascii=False),
    ]
    try:
        s = agent_mod.RecoveryAgentSession(
            reqs,
            cards_path=tmp_cards,
            max_questions=3,
            llm_fn=lambda prompt, model: scripted.pop(0),
            backup_dir=backup_dir,
        )
        # 1. 共享项目A同一线索句的 AI应用 / 接口调用 / 大模型API / 大语言模型 合并为 1 题，只占 1 次追问
        st1 = s.step_until_pause()
        q1 = st1["current_question"]
        assert q1["is_merged"] is True
        assert set(q1["keywords"]) == {"AI应用", "接口调用", "大模型API", "大语言模型"}, q1["keywords"]
        assert st1["question_count"] == 1

        # 2. 回答后进入合并确认，用户逐个勾选其中 2 项（AI应用 做过 + 大模型API 只用过一下），不勾选另外 2 项
        st_confirm = s.submit_answer("在项目A里用api连本地开源模型出推荐语")
        assert st_confirm["status"] == "waiting_confirm" and st_confirm["pending_update"]["is_merged"] is True
        assert st_confirm["pending_update"]["duplicate_keywords"] == []

        st2 = s.confirm_update(
            approve=True,
            selections=[
                {"keyword": "AI应用", "card_id": "项目A", "level": "做过"},
                {"keyword": "大模型API", "card_id": "项目A", "level": "只用过一下"},
            ],
        )
        # 同一合并题内勾 2 项绝不触发重复依据提示
        assert not any(t["action"] == "duplicate_notice" for t in st2["trace"])
        bishe = next(c for c in load_cards(tmp_cards) if c["id"] == "项目A")
        assert "AI应用（做过）" in bishe["skills"] and "大模型API（只用过一下）" in bishe["skills"]
        assert "接口调用" not in json.dumps(bishe["skills"], ensure_ascii=False)
        assert st2["current_score"] > st2["initial_score"]

        # 3. 下一题问的是独立的 代码仓库（合并题的 4 个词均已标记已问，绝不再重复问）
        assert st2["current_question"]["keyword"] == "代码仓库"
        assert st2["current_question"]["is_merged"] is False
        assert st2["question_count"] == 2

        # 4. 跳过代码仓库进入 Git（跨题），故意复用同一依据回答 -> 此时应触发跨题重复依据提示
        st3_q = s.submit_answer("")
        assert st3_q["current_question"]["keyword"] == "Git"
        st3_c = s.submit_answer("在项目A里用api连本地开源模型出推荐语")
        assert set(st3_c["pending_update"]["duplicate_keywords"]) == {"AI应用", "大模型API"}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_multi_card_selection_separate_levels_backups_and_no_enter():
    # 1. 解析多卡编号 + 禁止空回车
    assert agent_mod.parse_card_selection_input("1,3", 3) == ("ok", [1, 3])
    assert agent_mod.parse_card_selection_input("1 3", 3) == ("ok", [1, 3])
    assert agent_mod.parse_card_selection_input("1、3、1", 3) == ("ok", [1, 3])
    assert agent_mod.parse_card_selection_input("", 3) == ("empty", [])
    assert agent_mod.parse_card_selection_input("0", 3) == ("cancel", [])
    assert agent_mod.parse_card_selection_input("1,9", 3) == ("invalid", [])

    tmp_dir = tempfile.mkdtemp(prefix="job_assistant_multicard_")
    tmp_cards = os.path.join(tmp_dir, "cards.json")
    backup_dir = os.path.join(tmp_dir, "backups")
    write_mock_cards(tmp_cards)
    with open("libang_reqs.json", encoding="utf-8-sig") as f:
        reqs = json.load(f)

    try:
        # 2. 问句引用了 2 张卡（接口调用命中 项目A + 项目C），两张都列为建议
        cards = load_cards(tmp_cards)
        clues_if = agent_mod.inspect_cards("接口调用", cards)
        sugs = agent_mod.suggest_card_ids("都调了外部接口", "接口调用", cards, question_clues=clues_if)
        assert sugs == ["项目A", "项目C"], sugs

        # 3. CLI 多卡测试：即便已有唯一建议卡（项目C），选卡直接敲回车仍必须被拒绝！
        #    然后输入 "1 3" 同时选项目A和项目C，分别选档、分别确认、分别生成 2 份备份！
        scripted_cli = [
            json.dumps({"action": "ask_user", "keyword": "代码仓库", "thought": "问代码仓库"}, ensure_ascii=False),
            json.dumps({"verdict": "confirmed", "reason": "项目A和项目C都放到GitHub了"}, ensure_ascii=False),
        ]
        cli_inputs = iter([
            "项目A和项目C都放到GitHub维护了",
            "",       # 有建议卡也不能直接回车 -> 必须拒绝！
            "1 3",    # 选第 1 张（项目A）和第 3 张（项目C）
            "2",      # 项目A选 只用过一下
            "y",      # 确认项目A
            "1",      # 项目C选 做过
            "y",      # 确认项目C
        ])
        printed = []
        s_cli = agent_mod.RecoveryAgentSession(
            reqs,
            cards_path=tmp_cards,
            max_questions=1,
            llm_fn=lambda prompt, model: scripted_cli.pop(0),
            backup_dir=backup_dir,
        )
        final_st = agent_mod.run_cli(
            session=s_cli,
            input_fn=lambda p: next(cli_inputs),
            print_fn=printed.append,
        )
        out = "\n".join(printed)
        assert "选卡不允许直接回车采用建议" in out, out
        assert "建议经历卡：项目C、项目A" in out or "建议经历卡：项目A、项目C" in out, out
        assert final_st["status"] == "finished"
        # 每张卡分别备份 -> 应生成 2 份独立备份文件
        assert len(os.listdir(backup_dir)) == 2, os.listdir(backup_dir)
        updated = load_cards(tmp_cards)
        bishe = next(c for c in updated if c["id"] == "项目A")
        trans = next(c for c in updated if c["id"] == "项目C")
        assert "代码仓库（只用过一下）" in bishe["skills"]
        assert "代码仓库（做过）" in trans["skills"]
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_rollback_one_step_unwritten_written_cli_and_web():
    tmp_dir = tempfile.mkdtemp(prefix="job_assistant_rb_")
    tmp_cards = os.path.join(tmp_dir, "cards.json")
    backup_dir = os.path.join(tmp_dir, "backups")
    write_mock_cards(tmp_cards)
    with open("libang_reqs.json", encoding="utf-8-sig") as f:
        reqs = json.load(f)

    try:
        # 1. 上一题是跳过 -> 回退撤销已问记录并恢复连跳计数与追问次数；只退一步
        scripted1 = [
            json.dumps({"action": "ask_user", "keyword": "代码仓库", "thought": "q1"}, ensure_ascii=False),
            json.dumps({"action": "ask_user", "keyword": "Git", "thought": "q2"}, ensure_ascii=False),
        ]
        s1 = agent_mod.RecoveryAgentSession(
            reqs,
            cards_path=tmp_cards,
            max_questions=5,
            llm_fn=lambda prompt, model: scripted1.pop(0),
            backup_dir=backup_dir,
        )
        s1.step_until_pause()
        st_after_skip = s1.submit_answer("")  # 跳过 代码仓库 -> 问 Git
        assert st_after_skip["current_question"]["keyword"] == "Git"
        assert s1.consecutive_skips == 1 and "代码仓库" in s1.skipped_keywords

        rb1 = s1.rollback_previous()
        assert rb1["rolled_back"] is True and rb1["needs_confirm"] is False
        assert s1.current_question["keyword"] == "代码仓库"
        assert s1.consecutive_skips == 0
        assert s1.question_count == 1
        assert "代码仓库" not in s1.skipped_keywords
        assert "Git" not in s1.asked_keywords
        # 只退一步：再回退必须被拒绝
        rb_again = s1.rollback_previous()
        assert rb_again["rolled_back"] is False and "只能回退一步" in rb_again["message"]

        # 2. 上一题已写卡（多卡写 2 份备份）-> 先问是否撤销，确认后从最早备份还原、重算分、撤销已写依据，且不删任何备份
        scripted2 = [
            json.dumps({"action": "ask_user", "keyword": "代码仓库", "thought": "q1"}, ensure_ascii=False),
            json.dumps({"verdict": "confirmed", "reason": "项目A和项目C都开源了"}, ensure_ascii=False),
            json.dumps({"action": "ask_user", "keyword": "Git", "thought": "q2"}, ensure_ascii=False),
        ]
        s2 = agent_mod.RecoveryAgentSession(
            reqs,
            cards_path=tmp_cards,
            max_questions=5,
            llm_fn=lambda prompt, model: scripted2.pop(0),
            backup_dir=backup_dir,
        )
        s2.step_until_pause()
        s2.submit_answer("项目A和项目C都放到GitHub开源了")
        st_written = s2.confirm_update(
            approve=True,
            selections=[
                {"keyword": "代码仓库", "card_id": "项目A", "level": "只用过一下"},
                {"keyword": "代码仓库", "card_id": "项目C", "level": "做过"},
            ],
        )
        assert st_written["current_score"] == 24
        backups_before = sorted(os.listdir(backup_dir))
        assert len(backups_before) == 2

        # 首次回退必须先提示确认，不改动卡文件
        rb_ask = s2.rollback_previous(confirm_undo_write=False)
        assert rb_ask["needs_confirm"] is True and rb_ask["rolled_back"] is False
        assert s2.current_score == 24

        # 确认撤销后：从最早备份还原、分数退回 20、撤销该题 written_evidences、备份文件一个都不删！
        rb_ok = s2.rollback_previous(confirm_undo_write=True)
        assert rb_ok["rolled_back"] is True
        assert s2.current_score == 20
        assert s2.current_question["keyword"] == "代码仓库"
        assert s2.written_evidences == [], "回退必须同步撤销该题产生的已写依据"
        assert load_cards(tmp_cards) == MOCK_TEST_CARDS
        assert sorted(os.listdir(backup_dir)) == backups_before, "绝不能删除任何备份文件"

        # 3. CLI 在回答、选卡、选档三处输入“返回”均能回退
        cli_scripted = [
            json.dumps({"action": "ask_user", "keyword": "代码仓库", "thought": "q1"}, ensure_ascii=False),
            json.dumps({"verdict": "confirmed", "reason": "开源在GitHub"}, ensure_ascii=False),
            json.dumps({"action": "ask_user", "keyword": "Git", "thought": "q2"}, ensure_ascii=False),
            json.dumps({"verdict": "confirmed", "reason": "写代码用Git提交"}, ensure_ascii=False),
        ]
        cli_inputs = iter([
            "项目C开源在GitHub并写了文档",
            "3",      # 选项目C
            "返回",   # 选档处输入“返回” -> 回到本题重新回答 代码仓库
            "项目C开源在GitHub并写了文档",
            "返回",   # 选卡处输入“返回” -> 再次回到本题重新回答 代码仓库（此时无已完成上题，退回本题）
            "没做过", # 代码仓库答没做过 -> 进入第 2 题 Git
            "返回",   # 回答处输入“返回” -> 回到上一题 代码仓库
            "没做过", # 再次答没做过 -> 进入 Git
            "没做过", # Git 答没做过 -> 达到 max_questions=2 结束
        ])
        # 注意前 2 次“返回”不消耗新的 ask_user，但第 2 次答 代码仓库 会调一次 extract
        cli_scripted = [
            json.dumps({"action": "ask_user", "keyword": "代码仓库", "thought": "q1"}, ensure_ascii=False),
            json.dumps({"verdict": "confirmed", "reason": "开源在GitHub"}, ensure_ascii=False),
            json.dumps({"verdict": "confirmed", "reason": "开源在GitHub"}, ensure_ascii=False),
            json.dumps({"action": "ask_user", "keyword": "Git", "thought": "q2"}, ensure_ascii=False),
            json.dumps({"action": "ask_user", "keyword": "Git", "thought": "q2-again"}, ensure_ascii=False),
        ]
        printed = []
        s_cli = agent_mod.RecoveryAgentSession(
            reqs,
            cards_path=tmp_cards,
            max_questions=2,
            llm_fn=lambda prompt, model: cli_scripted.pop(0),
            backup_dir=backup_dir,
        )
        fin = agent_mod.run_cli(session=s_cli, input_fn=lambda p: next(cli_inputs), print_fn=printed.append)
        assert fin["status"] == "finished"
        assert sum(1 for t in fin["trace"] if t["action"] == "rollback") == 3

        # 4. 网页端“上一题”按钮与写卡后确认撤销回退
        web_scripted = [
            json.dumps({"action": "ask_user", "keyword": "代码仓库", "thought": "q1"}, ensure_ascii=False),
            json.dumps({"verdict": "confirmed", "reason": "开源在GitHub"}, ensure_ascii=False),
            json.dumps({"action": "ask_user", "keyword": "Git", "thought": "q2"}, ensure_ascii=False),
        ]
        web_app.app.config["CARDS_PATH"] = tmp_cards
        web_app.app.config["AGENT_BACKUP_DIR"] = backup_dir
        web_app.app.config["AGENT_LLM_FN"] = lambda prompt, model: web_scripted.pop(0)
        web_app.app.config["TESTING"] = True
        client = web_app.app.test_client()

        r1 = client.post("/demo/libang", data={"mode": "rules"})
        m_aid = re.search(r'name="analysis_id" value="([^"]+)"', r1.get_data(as_text=True))
        r2 = client.post("/agent/start", data={"analysis_id": m_aid.group(1), "max_questions": "2"})
        m_sid = re.search(r'name="session_id" value="([^"]+)"', r2.get_data(as_text=True))
        sid = m_sid.group(1)

        # 回答并写入 代码仓库 -> 跳到 Git 且展示“上一题”按钮
        client.post("/agent/answer", data={"session_id": sid, "answer": "项目C开源在GitHub并维护了代码仓库"})
        r_conf = client.post("/agent/confirm", data={
            "session_id": sid,
            "decision": "approve",
            "multi_mode": "1",
            "item_count": "1",
            "card_count": "3",
            "kw_name_0": "代码仓库",
            "pick_0_2": "1",
            "cid_0_2": "项目C",
            "lvl_0_2": "做过",
        })
        html_conf = r_conf.get_data(as_text=True)
        assert "上一题（回退一步重答）" in html_conf and "匹配度 24 分" in html_conf

        # 点击上一题 -> 先弹撤销写卡确认
        r_rb1 = client.post("/agent/rollback", data={"session_id": sid})
        html_rb1 = r_rb1.get_data(as_text=True)
        assert "确认撤销写卡并从备份还原" in html_rb1

        # 确认撤销 -> 还原到 20 分并回到 代码仓库 追问
        r_rb2 = client.post("/agent/rollback", data={"session_id": sid, "confirm_undo": "1"})
        html_rb2 = r_rb2.get_data(as_text=True)
        assert "匹配度 20 分" in html_rb2 and "代码仓库" in html_rb2
    finally:
        web_app.app.config["AGENT_LLM_FN"] = None
        web_app.app.config["AGENT_BACKUP_DIR"] = None
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_merged_suggested_cards_isolated_per_keyword():
    tmp_dir = tempfile.mkdtemp(prefix="job_assistant_kw_sug_")
    tmp_cards = os.path.join(tmp_dir, "cards.json")
    backup_dir = os.path.join(tmp_dir, "backups")
    write_mock_cards(tmp_cards)
    with open("libang_reqs.json", encoding="utf-8-sig") as f:
        reqs = json.load(f)

    scripted = [
        json.dumps({"action": "ask_user", "keyword": "AI应用", "thought": "先问合并题"}, ensure_ascii=False),
        json.dumps({"verdict": "confirmed", "reason": "项目A调了本地大模型，项目C调了翻译接口"}, ensure_ascii=False),
    ]
    try:
        s = agent_mod.RecoveryAgentSession(
            reqs,
            cards_path=tmp_cards,
            max_questions=5,
            llm_fn=lambda prompt, model: scripted.pop(0),
            backup_dir=backup_dir,
        )
        st1 = s.step_until_pause()
        assert st1["current_question"]["is_merged"] is True

        # 即使回答里同时提到“项目A”和“项目C”，每个 keyword 也只能建议它自己预扫命中的卡
        st_c = s.submit_answer("项目A里调本地大模型出推荐语，项目C里调外部翻译API")
        assert st_c["status"] == "waiting_confirm"
        by_kw = {it["keyword"]: it for it in st_c["pending_update"]["items"]}

        assert by_kw["AI应用"]["suggested_card_ids"] == ["项目A"], by_kw["AI应用"]
        assert by_kw["大模型API"]["suggested_card_ids"] == ["项目A"], by_kw["大模型API"]
        assert by_kw["大语言模型"]["suggested_card_ids"] == ["项目A"], by_kw["大语言模型"]
        assert by_kw["接口调用"]["suggested_card_ids"] == ["项目A", "项目C"], by_kw["接口调用"]
        for kw_only_bishe in ("AI应用", "大模型API", "大语言模型"):
            assert "项目C" not in by_kw[kw_only_bishe]["suggested_card_ids"]
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_cli_enter_cancel_prints_explicit_abandon_notice():
    tmp_dir = tempfile.mkdtemp(prefix="job_assistant_abandon_")
    tmp_cards = os.path.join(tmp_dir, "cards.json")
    backup_dir = os.path.join(tmp_dir, "backups")
    write_mock_cards(tmp_cards)
    with open("libang_reqs.json", encoding="utf-8-sig") as f:
        reqs = json.load(f)

    scripted = [
        json.dumps({"action": "ask_user", "keyword": "AI应用", "thought": "问合并题"}, ensure_ascii=False),
        json.dumps({"verdict": "confirmed", "reason": "项目A调了本地模型"}, ensure_ascii=False),
    ]
    # 合并题共 4 项（AI应用、接口调用、大模型API、大语言模型）：
    # 第 1 项（AI应用）选 y -> 选 1（项目A）-> 选 1（做过）-> 最终确认直接回车（按 N 放弃）
    # 第 2 项（接口调用）选 y -> 选 1（项目A）-> 选档输 0（跳过该卡）
    # 第 3 项（大模型API）选 y -> 选卡输 0（放弃选卡）
    # 第 4 项（大语言模型）直接回车（按 N 放弃该项）
    cli_inputs = iter([
        "在项目A里通过 API 调用本地大模型生成推荐语",
        "y", "1", "1", "",   # 最终 (y/N) 直接回车
        "y", "1", "0",       # 选档输 0 放弃
        "y", "0",            # 选卡输 0 放弃
        "",                  # 合并题逐项勾选直接回车
    ])
    printed = []
    try:
        s = agent_mod.RecoveryAgentSession(
            reqs,
            cards_path=tmp_cards,
            max_questions=1,
            llm_fn=lambda prompt, model: scripted.pop(0),
            backup_dir=backup_dir,
        )
        fin = agent_mod.run_cli(
            session=s,
            input_fn=lambda p: next(cli_inputs),
            print_fn=printed.append,
        )
        out = "\n".join(printed)
        assert fin["status"] == "finished"
        assert "已放弃：AI应用 → 项目A（做过）" in out, out
        assert "已放弃：接口调用 → 项目A" in out, out
        assert "已放弃：大模型API → 未选卡" in out, out
        assert "已放弃：大语言模型 → 未写入" in out, out
        assert load_cards(tmp_cards) == MOCK_TEST_CARDS
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_merged_reason_preserves_full_user_answer():
    tmp_dir = tempfile.mkdtemp(prefix="job_assistant_full_ans_")
    tmp_cards = os.path.join(tmp_dir, "cards.json")
    backup_dir = os.path.join(tmp_dir, "backups")
    write_mock_cards(tmp_cards)
    with open("libang_reqs.json", encoding="utf-8-sig") as f:
        reqs = json.load(f)

    full_answer = "项目A里用协同过滤算法算推荐结果，然后调本地 Ollama 开源模型出推荐语；项目C里用 HTTP 接口调用了外部翻译 API 实现划词翻译。"
    # 故意让本地模型把 reason 截断成第一句，验证合并题绝不截断，显示与保存的都是完整回答
    scripted = [
        json.dumps({"action": "ask_user", "keyword": "AI应用", "thought": "问合并题"}, ensure_ascii=False),
        json.dumps({"verdict": "confirmed", "reason": "项目A里用协同过滤算法算推荐结果"}, ensure_ascii=False),
    ]
    cli_inputs = iter([
        full_answer,
        "y", "1", "1", "y",  # AI应用 -> 项目A（做过）
        "",                  # 接口调用 放弃
        "",                  # 大模型API 放弃
        "",                  # 大语言模型 放弃
    ])
    printed = []
    try:
        s = agent_mod.RecoveryAgentSession(
            reqs,
            cards_path=tmp_cards,
            max_questions=1,
            llm_fn=lambda prompt, model: scripted.pop(0),
            backup_dir=backup_dir,
        )
        fin = agent_mod.run_cli(
            session=s,
            input_fn=lambda p: next(cli_inputs),
            print_fn=printed.append,
        )
        out = "\n".join(printed)
        assert fin["status"] == "finished"
        assert f"依据：{full_answer}" in out, out
        parse_traces = [t for t in fin["trace"] if t["action"] == "parse_answer"]
        assert parse_traces and full_answer in parse_traces[0]["detail"], parse_traces
        assert len(s.written_evidences) == 1
        assert s.written_evidences[0]["answer_text"] == full_answer
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_code_generated_finish_thought_all_four_reasons():
    tmp_dir = tempfile.mkdtemp(prefix="job_assistant_fin_thought_")
    tmp_cards = os.path.join(tmp_dir, "cards.json")
    backup_dir = os.path.join(tmp_dir, "backups")
    write_mock_cards(tmp_cards)
    mini_reqs = [
        {"keyword": "Git", "label": "必须", "quote": "熟练使用Git", "depth": "实战档"},
        {"keyword": "Docker", "label": "优先", "quote": "熟悉Docker", "depth": "实战档"},
    ]

    try:
        # 1. 追问次数用完 -> thought == "追问次数已用完"
        s1 = agent_mod.RecoveryAgentSession(
            mini_reqs,
            cards_path=tmp_cards,
            max_questions=1,
            llm_fn=lambda p, m: json.dumps({"action": "finish", "thought": "模型胡编的结束理由"}, ensure_ascii=False),
            backup_dir=backup_dir,
        )
        s1.step_until_pause()
        st1 = s1.submit_answer("没做过")
        assert st1["status"] == "finished"
        fin1 = [t for t in st1["trace"] if t["action"] == "finish"][-1]
        assert fin1["thought"] == "追问次数已用完", fin1

        # 2. 失分项已全部问完 -> thought == "失分项已全部问完"
        s2 = agent_mod.RecoveryAgentSession(
            mini_reqs,
            cards_path=tmp_cards,
            max_questions=5,
            llm_fn=lambda p, m: json.dumps({"action": "finish", "thought": "模型胡编的结束理由"}, ensure_ascii=False),
            backup_dir=backup_dir,
        )
        s2.step_until_pause()
        s2.submit_answer("没做过")
        st2 = s2.submit_answer("没做过")
        assert st2["status"] == "finished"
        fin2 = [t for t in st2["trace"] if t["action"] == "finish"][-1]
        assert fin2["thought"] == "失分项已全部问完", fin2

        # 3. 连续跳过 2 次 -> thought == "连续跳过，结束核查"
        s3 = agent_mod.RecoveryAgentSession(
            mini_reqs + [{"keyword": "Linux", "label": "优先", "quote": "熟悉Linux", "depth": "实战档"}],
            cards_path=tmp_cards,
            max_questions=5,
            llm_fn=lambda p, m: json.dumps({"action": "ask_user", "keyword": "Git", "thought": "问Git"}, ensure_ascii=False),
            backup_dir=backup_dir,
        )
        s3.step_until_pause()
        s3.submit_answer("")
        st3 = s3.submit_answer("")
        assert st3["status"] == "finished"
        fin3 = [t for t in st3["trace"] if t["action"] == "finish"][-1]
        assert fin3["thought"] == "连续跳过，结束核查", fin3

        # 4. 达到步数上限 -> thought == "已达到最大核查步数上限"
        s4 = agent_mod.RecoveryAgentSession(
            mini_reqs,
            cards_path=tmp_cards,
            max_questions=5,
            max_steps=1,
            llm_fn=lambda p, m: json.dumps({"action": "ask_user", "keyword": "Git", "thought": "问Git"}, ensure_ascii=False),
            backup_dir=backup_dir,
        )
        s4.step_until_pause()
        st4 = s4.submit_answer("没做过")
        assert st4["status"] == "finished"
        fin4 = [t for t in st4["trace"] if t["action"] == "finish"][-1]
        assert fin4["thought"] == "已达到最大核查步数上限", fin4
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_unasked_summary_labels_duplicate_skill_depths():
    tmp_dir = tempfile.mkdtemp(prefix="job_assistant_unasked_depth_")
    tmp_cards = os.path.join(tmp_dir, "cards.json")
    backup_dir = os.path.join(tmp_dir, "backups")
    write_mock_cards(tmp_cards)
    with open("libang_reqs.json", encoding="utf-8-sig") as f:
        reqs = json.load(f)

    try:
        s = agent_mod.RecoveryAgentSession(
            reqs,
            cards_path=tmp_cards,
            max_questions=1,
            llm_fn=lambda p, m: json.dumps({"action": "ask_user", "keyword": "代码仓库", "thought": "问代码仓库"}, ensure_ascii=False),
            backup_dir=backup_dir,
        )
        s.step_until_pause()
        st_end = s.submit_answer("没做过")
        assert st_end["status"] == "finished"
        summary = st_end["final_summary"]
        # 立邦样本中“工具调用”同时存在实战档与了解档，必须标明档位区分；单次出现的 Git 不加后缀
        assert "工具调用·实战档" in summary and "工具调用·了解档" in summary, summary
        assert "Git·" not in summary and "Git" in summary, summary
        assert "数据结构·" not in summary and "数据结构" in summary, summary
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_example_mode_agent_writes_only_to_temp_copy():
    import hashlib

    def sha256_of(path):
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()

    cards_hash_before = sha256_of("cards.json") if os.path.exists("cards.json") else None
    example_hash_before = sha256_of("cards.example.json")

    # 1. 直接尝试写入模板文件 cards.example.json 必须被代码拦截
    try:
        agent_mod.backup_and_save_card_update("cards.example.json", "订单系统", "Docker", "做过")
        assert False, "禁止直接改写 cards.example.json"
    except PermissionError:
        pass

    # 2. CLI 开启 example=True 时，自动复制到临时副本写卡，分数上升且绝不改动 cards.json 或 cards.example.json
    tmp_dir = tempfile.mkdtemp(prefix="job_assistant_cli_example_")
    reqs_file = os.path.join(tmp_dir, "reqs.json")
    with open(reqs_file, "w", encoding="utf-8") as f:
        json.dump(
            [
                {"keyword": "Java", "quote": "熟练掌握 Java 后端开发", "label": "必须"},
                {"keyword": "Docker", "quote": "熟悉 Docker 容器化部署", "label": "必须"},
            ],
            f,
            ensure_ascii=False,
        )
    scripted = [
        json.dumps({"action": "ask_user", "keyword": "Docker", "thought": "问Docker"}, ensure_ascii=False),
        json.dumps({"verdict": "confirmed", "reason": "在订单系统项目里用 Docker 打包部署过"}, ensure_ascii=False),
    ]
    cli_inputs = iter([
        "在订单系统里写过 Dockerfile 并用 Docker 部署服务",
        "1",  # 选第 1 张卡：订单系统
        "1",  # 选 做过
        "y",  # 确认写入临时副本
    ])
    printed = []
    try:
        fin = agent_mod.run_cli(
            reqs_path=reqs_file,
            example=True,
            max_questions=1,
            llm_fn=lambda p, m: scripted.pop(0),
            input_fn=lambda p: next(cli_inputs),
            print_fn=printed.append,
            temp_dir=tmp_dir,
        )
        out = "\n".join(printed)
        assert "[示例模式]" in out, out
        assert fin["initial_score"] == 50 and fin["current_score"] == 100, fin
        tmp_copy = os.path.join(tmp_dir, "cards.example.tmp.json")
        assert os.path.exists(tmp_copy)
        order_card = next(c for c in load_cards(tmp_copy) if c["id"] == "订单系统")
        assert "Docker（做过）" in order_card["skills"]
        assert (sha256_of("cards.json") if os.path.exists("cards.json") else None) == cards_hash_before, "绝不能改动 cards.json"
        assert sha256_of("cards.example.json") == example_hash_before, "绝不能改动 cards.example.json"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_synonym_upgrade_warning_dedup_and_noop_no_dirty_evidence():
    # 1. 同义词升级检测：卡里已有“大模型（只用过一下）”，拟写“大语言模型（做过）”必须触发升档提醒并原地替换，不留重复项
    cards = [
        {"id": "项目A", "title": "示例项目", "skills": ["大模型（只用过一下）", "Debug（只用过一下）", "Git（做过）"], "text": "示例"}
    ]
    desc_llm = agent_mod.describe_card_skill_change(cards, "项目A", "大语言模型", "做过")
    assert desc_llm["exists"] is True and desc_llm["is_upgrade"] is True, desc_llm
    assert "从「只用过一下」升为「做过」" in desc_llm["warning"], desc_llm

    updated1, ch1 = agent_mod.apply_skill_update_to_cards(cards, "项目A", "大语言模型", "做过")
    assert ch1["changed"] is True and ch1["action_type"] == "upgrade", ch1
    assert "大语言模型（做过）" in updated1[0]["skills"]
    assert "大模型（只用过一下）" not in updated1[0]["skills"], "原地升级后不应残留旧同义词"

    desc_dbg = agent_mod.describe_card_skill_change(cards, "项目A", "排查问题", "做过")
    assert desc_dbg["exists"] is True and "Debug" in desc_dbg["warning"], desc_dbg
    updated2, ch2 = agent_mod.apply_skill_update_to_cards(cards, "项目A", "排查问题", "做过")
    assert ch2["changed"] is True and "排查问题（做过）" in updated2[0]["skills"] and "Debug（只用过一下）" not in updated2[0]["skills"]

    # 2. noop 未落盘变更（卡里已有 Git（做过），确认写入 Git（只用过一下）或 Git（做过））不得写入 written_evidences
    tmp_dir = tempfile.mkdtemp(prefix="job_assistant_noop_")
    tmp_cards = os.path.join(tmp_dir, "cards.json")
    backup_dir = os.path.join(tmp_dir, "backups")
    with open(tmp_cards, "w", encoding="utf-8") as f:
        json.dump(cards, f, ensure_ascii=False)
    reqs = [{"keyword": "大语言模型", "quote": "具备大语言模型实战开发经验", "label": "必须"}]
    scripted = [
        json.dumps({"action": "ask_user", "keyword": "大语言模型", "thought": "问大语言模型"}, ensure_ascii=False),
        json.dumps({"verdict": "confirmed", "reason": "项目A用过本地大模型"}, ensure_ascii=False),
    ]
    try:
        s = agent_mod.RecoveryAgentSession(
            reqs,
            cards_path=tmp_cards,
            max_questions=1,
            llm_fn=lambda p, m: scripted.pop(0),
            backup_dir=backup_dir,
        )
        s.step_until_pause()
        st_c = s.submit_answer("项目A里调了本地大模型接口")
        assert st_c["status"] == "waiting_confirm"
        # 卡里已有 大模型（只用过一下），再选“只用过一下”属于 noop（同档无变化）
        st_end = s.confirm_update(
            approve=True,
            selections=[{"keyword": "大语言模型", "card_id": "项目A", "level": "只用过一下"}],
        )
        assert st_end["status"] == "finished"
        assert s.written_evidences == [], f"noop 不得记录 written_evidences：{s.written_evidences}"
        assert "写入 0 条" in st_end["final_summary"], st_end["final_summary"]
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_rollback_priority_reanswer_current_vs_undo_previous():
    tmp_dir = tempfile.mkdtemp(prefix="job_assistant_rb_prio_")
    tmp_cards = os.path.join(tmp_dir, "cards.json")
    backup_dir = os.path.join(tmp_dir, "backups")
    with open(tmp_cards, "w", encoding="utf-8") as f:
        json.dump(
            [{"id": "项目A", "title": "示例后端", "skills": ["Java（做过）"], "text": "后端服务"}],
            f,
            ensure_ascii=False,
        )
    reqs = [
        {"keyword": "Docker", "quote": "熟悉Docker部署", "label": "必须"},
        {"keyword": "Git", "quote": "熟练使用Git", "label": "必须"},
    ]
    scripted = [
        json.dumps({"action": "ask_user", "keyword": "Docker", "thought": "q1"}, ensure_ascii=False),
        json.dumps({"verdict": "confirmed", "reason": "项目A用Docker部署"}, ensure_ascii=False),
        json.dumps({"action": "ask_user", "keyword": "Git", "thought": "q2"}, ensure_ascii=False),
        json.dumps({"verdict": "confirmed", "reason": "项目A用Git管理代码"}, ensure_ascii=False),
    ]
    try:
        s = agent_mod.RecoveryAgentSession(
            reqs,
            cards_path=tmp_cards,
            max_questions=5,
            llm_fn=lambda p, m: scripted.pop(0),
            backup_dir=backup_dir,
        )
        # Q1(Docker) 写卡成功后进入 Q2(Git)
        s.step_until_pause()
        s.submit_answer("在项目A里写了Dockerfile并上线部署")
        st_q2 = s.confirm_update(approve=True, card_id="项目A", level="做过")
        assert st_q2["current_question"]["keyword"] == "Git" and st_q2["current_score"] == 50

        # 情况 1a：Q2 进入免费补充追问态（is_followup=True）时点“返回” -> 必须退回重答当前题 Q2，绝不撤销 Q1！
        st_fu = s.submit_answer("用过")
        assert st_fu["status"] == "waiting_answer" and st_fu["current_question"]["is_followup"] is True
        rb_fu = s.rollback_previous()
        assert rb_fu["rolled_back"] is True and rb_fu["needs_confirm"] is False, rb_fu
        assert s.current_question["keyword"] == "Git" and s.current_question["is_followup"] is False
        assert s.current_score == 50, "重答当前题不得撤销 Q1 的写卡"

        # 情况 1b：Q2 进入确认页（waiting_confirm）时点“返回” -> 必须退回重答当前题 Q2，绝不撤销 Q1！
        st_q2_conf = s.submit_answer("在项目A里用Git做分支管理与合并提交")
        assert st_q2_conf["status"] == "waiting_confirm"
        rb_conf = s.rollback_previous()
        assert rb_conf["rolled_back"] is True and rb_conf["needs_confirm"] is False, rb_conf
        assert s.status == "waiting_answer" and s.current_question["keyword"] == "Git"
        assert s.current_score == 50 and "Docker（做过）" in load_cards(tmp_cards)[0]["skills"]

        # 情况 2：回到新题刚展示（waiting_answer 且非补问）的 Q2 时点“返回” -> 此时才提示撤销上一题 Q1！
        rb_prev = s.rollback_previous(confirm_undo_write=False)
        assert rb_prev["needs_confirm"] is True and rb_prev["rolled_back"] is False, rb_prev
        assert "Docker" in rb_prev["written_summary"]
        rb_prev_ok = s.rollback_previous(confirm_undo_write=True)
        assert rb_prev_ok["rolled_back"] is True
        assert s.current_question["keyword"] == "Docker" and s.current_score == 0
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    test_local_url_lock_and_configurable_model()
    test_prescan_and_clue_first_sorting_on_libang()
    test_suggest_card_id_pure_code_no_model_trust()
    test_max_questions_default_5_and_configurable()
    test_skip_vs_negative_quota_and_trace()
    test_clue_question_quotes_card_sentence_and_blocks_jd_parrot()
    test_no_clue_grounding_validation_blocks_forced_card_quotes()
    test_real_concrete_answers_not_vague_and_three_trace_wordings()
    test_skill_name_locked_to_keyword_and_upgrade_warning()
    test_duplicate_evidence_warning_only_and_real_answers()
    test_relevance_prompt_has_jd_quote_and_confirm_displays_quote()
    test_code_finish_summary_and_block_premature_finish_when_clues_remain()
    test_merged_clue_question_single_count_and_no_intra_dup_warning()
    test_merged_suggested_cards_isolated_per_keyword()
    test_cli_enter_cancel_prints_explicit_abandon_notice()
    test_merged_reason_preserves_full_user_answer()
    test_code_generated_finish_thought_all_four_reasons()
    test_unasked_summary_labels_duplicate_skill_depths()
    test_example_mode_agent_writes_only_to_temp_copy()
    test_synonym_upgrade_warning_dedup_and_noop_no_dirty_evidence()
    test_rollback_priority_reanswer_current_vs_undo_previous()
    test_multi_card_selection_separate_levels_backups_and_no_enter()
    test_rollback_one_step_unwritten_written_cli_and_web()
    test_full_agent_loop_manual_card_and_level_validation()
    test_vague_answer_free_followup_and_quota()
    test_cli_manual_card_level_and_thought_output()
    test_web_agent_routes_no_preselect_and_validation()
    print("check_agent.py 全部断言通过")
