import json
import os
import uuid
from html import escape

from flask import Flask, request

from addcard import build_card
from agent import RecoveryAgentSession, prepare_example_cards_copy
from ask import get_agent_model
from gates import check_gates, format_profile_summary, load_profile_with_meta
from parse import get_skipped_duty_lines, get_skipped_intro_lines, parse_jd
from pipeline import analyze
from retrieve import load_cards
from score import final_score, score_breakdown

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)
app.config["CARDS_PATH"] = os.path.join(BASE_DIR, "cards.json")
app.config["LIBANG_PATH"] = os.path.join(BASE_DIR, "libang_reqs.json")
app.config["PROFILE_PATH"] = os.path.join(BASE_DIR, "profile.json")
app.config["EXAMPLE_CARDS_PATH"] = os.path.join(BASE_DIR, "cards.example.json")
app.config["EXAMPLE_PROFILE_PATH"] = os.path.join(BASE_DIR, "profile.example.json")
app.config["DEFAULT_DATASET"] = "real"  # "real"（默认真卡/真档案）或 "example"（虚构示例卡/示例档案）
app.config["AGENT_LLM_FN"] = None  # 测试时可注入离线 mock，生产环境为 None（走本机 Ollama）
app.config["AGENT_BACKUP_DIR"] = None

# 本地单用户内存态：保存最近分析结果与进行中的 Agent 会话（数据全程留在本地内存）
LAST_ANALYSES = {}
AGENT_SESSIONS = {}

DEMO_GATE_JD = """岗位名称：高级 AI 应用开发工程师（0分门槛演示样本）
任职要求：
1. 3年以上Python后端或AI应用开发经验，有大厂背景优先。
2. 英语通过CET-4及以上，能熟练阅读英文技术文档。
3. 熟悉大模型API、RAG与Agent编排。"""

STYLE = """
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif;
         max-width: 960px; margin: 24px auto; padding: 0 16px; color: #1f2937; line-height: 1.6; }
  nav { display: flex; gap: 16px; align-items: center; padding-bottom: 12px; margin-bottom: 20px;
        border-bottom: 1px solid #e5e7eb; }
  nav a { text-decoration: none; color: #2563eb; font-weight: 600; }
  nav a.active { color: #111827; border-bottom: 2px solid #2563eb; padding-bottom: 4px; }
  textarea { width: 100%; box-sizing: border-box; font-family: inherit; padding: 10px;
             border: 1px solid #d1d5db; border-radius: 6px; }
  input, select { padding: 6px 8px; border: 1px solid #d1d5db; border-radius: 4px; }
  button { padding: 8px 16px; border: none; border-radius: 6px; background: #2563eb; color: #fff;
           cursor: pointer; font-size: 14px; }
  button.secondary { background: #4b5563; }
  button.warn { background: #dc2626; }
  button.success { background: #059669; }
  button.light { background: #f3f4f6; color: #1f2937; border: 1px solid #d1d5db; }
  .toolbar { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-top: 10px; }
  .card { border: 1px solid #e5e7eb; border-radius: 8px; padding: 16px; margin-top: 18px; background: #fff; }
  .agent-card { border: 2px solid #2563eb; background: #f8fafc; }
  .confirm-box { border: 2px solid #059669; background: #ecfdf5; border-radius: 8px; padding: 14px; margin-top: 12px; }
  .gate-fail { border: 2px solid #dc2626; background: #fef2f2; }
  .gate-fail h2 { color: #b91c1c; margin-top: 0; }
  .error-box { border: 1px solid #f59e0b; background: #fffbeb; padding: 12px 16px; border-radius: 8px; margin-top: 16px; }
  .ok-box { border: 1px solid #10b981; background: #ecfdf5; padding: 12px 16px; border-radius: 8px; margin-top: 16px; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; margin-right: 6px; }
  .b-hit { background: #dcfce7; color: #166534; }
  .b-half { background: #fef3c7; color: #92400e; }
  .b-miss { background: #f3f4f6; color: #4b5563; }
  .b-must { background: #fee2e2; color: #991b1b; }
  .b-pref { background: #dbeafe; color: #1e40af; }
  .b-plus { background: #ede9fe; color: #5b21b6; }
  .b-tag { background: #f3f4f6; color: #374151; border: 1px solid #e5e7eb; }
  .b-unlabeled { background: #ffedd5; color: #9a3412; }
  .row-item { border-bottom: 1px solid #f3f4f6; padding: 12px 0; }
  .row-item:last-child { border-bottom: none; }
  .meta { color: #6b7280; font-size: 13px; margin-top: 4px; }
  .skill-row { display: flex; gap: 8px; margin-bottom: 8px; align-items: center; }
  .trace-list { margin: 8px 0; padding-left: 20px; font-size: 14px; }
</style>
"""


def _nav(active):
    home_cls = ' class="active"' if active == "home" else ""
    add_cls = ' class="active"' if active == "add" else ""
    return (
        "<nav>"
        f'<a href="/"{home_cls}>岗位匹配分析</a>'
        f'<a href="/add"{add_cls}>经历卡管理（/add）</a>'
        "</nav>"
    )


def _page_shell(title, active, body_html):
    return (
        f"<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>"
        f"<title>{escape(title)}</title>{STYLE}</head><body>"
        f"{_nav(active)}{body_html}</body></html>"
    )


def _resolve_dataset(raw_dataset=None):
    ds = str(raw_dataset or app.config.get("DEFAULT_DATASET", "real")).strip().lower()
    if ds not in ("real", "example"):
        ds = "real"
    if ds == "example":
        cpath = app.config["EXAMPLE_CARDS_PATH"]
        ppath = app.config["EXAMPLE_PROFILE_PATH"]
        return {
            "dataset": "example",
            "is_example": True,
            "cards_path": cpath,
            "profile_path": ppath,
            "cards_label": f"示例卡：{os.path.basename(cpath)}（虚构示例，配套 {os.path.basename(ppath)}；Agent 写卡仅落临时副本）",
        }
    cpath = app.config["CARDS_PATH"]
    ppath = app.config["PROFILE_PATH"]
    return {
        "dataset": "real",
        "is_example": False,
        "cards_path": cpath,
        "profile_path": ppath,
        "cards_label": f"真卡：{os.path.basename(cpath)}",
    }


def _render_home_form(jd="", mode="rules", dataset=None):
    ds = _resolve_dataset(dataset)["dataset"]
    rules_sel = "selected" if mode == "rules" else ""
    llm_sel = "selected" if mode == "llm" else ""
    real_sel = "selected" if ds == "real" else ""
    example_sel = "selected" if ds == "example" else ""
    demo_gate_js = json.dumps(DEMO_GATE_JD, ensure_ascii=False)
    return f"""
<h1>求职助手</h1>
<form method="post" action="/">
  <textarea id="jd-input" name="jd" rows="10" placeholder="把岗位描述贴在这里（公开 JD 可走云端拆解，经历卡仅留本地）">{escape(jd)}</textarea>
  <div class="toolbar">
    <label>数据来源：
      <select id="dataset-select" name="dataset" onchange='document.getElementById("libang-dataset").value = this.value;'>
        <option value="real" {real_sel}>我的真实卡与档案（cards.json / profile.json，默认）</option>
        <option value="example" {example_sel}>虚构示例卡与档案（cards.example.json / profile.example.json）</option>
      </select>
    </label>
    <label>判断模式：
      <select name="mode" onchange='document.getElementById("libang-mode").value = this.value;'>
        <option value="rules" {rules_sel}>代码查表（默认，稳定可解释）</option>
        <option value="llm" {llm_sel}>本地模型判断（旧版 Ollama 对比）</option>
      </select>
    </label>
    <button type="submit">开始分析</button>
    <button type="button" class="light" onclick='document.getElementById("jd-input").value = {demo_gate_js};'>填入 0 分门槛演示样本</button>
  </div>
</form>
<form method="post" action="/demo/libang" style="margin-top: 10px;">
  <input id="libang-mode" type="hidden" name="mode" value="{escape(mode)}">
  <input id="libang-dataset" type="hidden" name="dataset" value="{escape(ds)}">
  <button type="submit" class="secondary">离线演示：立邦固定样本（跳过 Gemini，直接查表打分）</button>
</form>
"""


def _render_profile_default_notice(profile):
    return (
        '<div class="error-box">'
        f"提示：未找到 <code>profile.json</code>，本次门槛检查已按默认档案（{escape(format_profile_summary(profile))}）执行。"
        "可参考项目根目录的 <code>profile.example.json</code> 创建你自己的 <code>profile.json</code>。"
        "</div>"
    )


def _render_gate_fail_box(
    failed, score_val, primary_quote, profile=None, used_default_profile=False, cards_label=""
):
    items_html = []
    for gate in failed:
        comp_html = (
            f"<div class='meta'><strong>{escape(gate['comparison'])}</strong></div>"
            if gate.get("comparison") else ""
        )
        items_html.append(
            f'<li><span class="badge b-must">{escape(gate["name"])}不过</span>'
            f'原话：{escape(gate["quote"])}{comp_html}</li>'
        )
    cards_line = f"<p><strong>当前用卡：</strong>{escape(cards_label)}</p>" if cards_label else ""
    profile_line = (
        f"<strong>当前比对档案：</strong>{escape(format_profile_summary(profile))}"
        + ("（未找到 profile.json，已按默认档案检查）" if used_default_profile else "")
        if profile is not None else ""
    )
    notice_html = _render_profile_default_notice(profile) if (used_default_profile and profile is not None) else ""
    return (
        f"{notice_html}"
        '<div class="card gate-fail">'
        f"<h2>匹配度 {score_val} 分（未通过硬性门槛，流程已提前终止）</h2>"
        f"{cards_line}"
        f"<p>{profile_line}。命中明确硬性门槛后直接判 0 分，不再调用云端拆解或进入后续打分。</p>"
        f"<p><strong>final_score 拦截主因：</strong>{escape(primary_quote or '')}</p>"
        f"<ul>{''.join(items_html)}</ul>"
        "</div>"
    )


def _render_agent_launch_box(analysis_id, default_model, default_max_questions=5, is_example=False):
    write_note = (
        "当前为虚构示例模式：Agent 确认写卡只会写入示例卡的独立临时副本，绝不改动 cards.json 或 cards.example.json。"
        if is_example
        else "写回 cards.json 前会自动备份并经你确认。"
    )
    return (
        '<div class="card agent-card">'
        "<h3>本地核查 Agent（打分后防漏写核实）</h3>"
        "<p class='meta'>仅调用本机 Ollama（经历卡绝不出本地）：纯代码先对全部失分项预翻卡找线索并置顶排序，再由本地模型决定追问对象。"
        f"只挖出你真实有的经历，绝不替你编；{escape(write_note)}</p>"
        '<form method="post" action="/agent/start" class="toolbar">'
        f'<input type="hidden" name="analysis_id" value="{escape(analysis_id)}">'
        f'<label>本地模型：<input name="agent_model" value="{escape(default_model)}" size="22"></label>'
        f'<label>最多追问轮数：<input type="number" name="max_questions" value="{int(default_max_questions)}" min="1" max="20" style="width: 64px;"></label>'
        '<button type="submit" class="success">启动本地 Agent 核查失分项</button>'
        "</form>"
        "</div>"
    )


def _render_agent_panel(session_id, state, error_msg="", rollback_prompt=None):
    action_labels = {
        "prescan_cards": "预翻卡扫描",
        "ask_user": "向你追问",
        "followup_ask": "补充追问",
        "skip_question": "跳过此项",
        "duplicate_notice": "重复依据提示",
        "parse_answer": "核实回答",
        "confirm_update": "备份写卡并重算",
        "skip_update": "放弃修改",
        "rollback": "回退上一题",
        "finish": "核查结束",
    }
    trace_items = []
    for item in state["trace"]:
        act_name = action_labels.get(item["action"], item["action"])
        kw_part = f"【{escape(item['keyword'])}】" if item.get("keyword") else ""
        thought_part = f'<div class="meta">决策依据：{escape(item["thought"])}</div>' if item.get("thought") else ""
        trace_items.append(
            f"<li><strong>第 {item['step']} 步 · {escape(act_name)}</strong> {kw_part}："
            f"{escape(item.get('detail', ''))}{thought_part}</li>"
        )

    interaction_html = ""
    if state["status"] == "waiting_answer" and state["current_question"]:
        q = state["current_question"]
        clue_html = ""
        if q.get("clues"):
            c_lines = [
                f"<li>「{escape(c['card_id'])}」{escape(c['field'])}：{escape(c.get('matched_sentence') or c['snippet'])}</li>"
                for c in q["clues"]
            ]
            clue_html = f'<div class="meta"><strong>翻卡发现的潜在线索：</strong><ul>{"".join(c_lines)}</ul></div>'
        followup_badge = (
            '<span class="badge b-unlabeled">补充追问（不占追问次数）</span>'
            if q.get("is_followup") else ""
        )
        kw_title = "、".join(q.get("keywords") or [q["keyword"]])
        interaction_html = (
            '<div class="confirm-box" style="border-color:#2563eb; background:#eff6ff;">'
            f'<p>{followup_badge}<strong>Agent 追问（{escape(kw_title)}）：</strong>{escape(q["question"])}</p>'
            f"{clue_html}"
            '<form method="post" action="/agent/answer">'
            f'<input type="hidden" name="session_id" value="{escape(session_id)}">'
            '<textarea name="answer" rows="3" placeholder="请如实回答（例如：做项目时确实用过 Git 提代码，算做过；如果没做过直接写“没做过”）"></textarea>'
            '<div class="toolbar">'
            '<button type="submit">提交真实回答</button>'
            '<button type="submit" name="skip_mode" value="skip" class="light">暂时跳过（不占次数）</button>'
            '<button type="submit" name="skip_mode" value="none" class="light">确认没做过</button>'
            "</div>"
            "</form>"
            "</div>"
        )
    elif state["status"] == "waiting_confirm" and state["pending_update"]:
        p = state["pending_update"]
        err_banner = f'<div class="error-box">{escape(error_msg)}</div>' if error_msg else ""
        dup_banner = (
            f'<div class="error-box"><strong>{escape(p["duplicate_warning"])}</strong></div>'
            if p.get("duplicate_warning") else ""
        )
        if p.get("is_merged"):
            items_html = []
            for idx, item in enumerate(p.get("items", [])):
                sug_set = set(item.get("suggested_card_ids") or [])
                card_rows_html = []
                for c_idx, c in enumerate(state["cards"]):
                    sug_badge = '<span class="badge b-pref">建议</span>' if c["id"] in sug_set else ""
                    card_rows_html.append(
                        '<div class="toolbar">'
                        f'<label><input type="checkbox" name="pick_{idx}_{c_idx}" value="1"> '
                        f'{escape(c["id"])}（{escape(c["title"])}）{sug_badge}</label>'
                        f'<input type="hidden" name="cid_{idx}_{c_idx}" value="{escape(c["id"])}">'
                        f'<label>熟练度：<select name="lvl_{idx}_{c_idx}">'
                        '<option value="">-- 请选择 --</option>'
                        '<option value="做过">做过</option>'
                        '<option value="只用过一下">只用过一下</option>'
                        "</select></label>"
                        "</div>"
                    )
                ex_html = ""
                if item.get("existing_warnings"):
                    ex_lines = "".join(f"<div>{escape(v['warning'])}</div>" for v in item["existing_warnings"].values())
                    ex_html = f'<div class="meta" style="color:#9a3412;">{ex_lines}</div>'
                items_html.append(
                    '<div class="row-item">'
                    f'<strong>{escape(item["keyword"])}</strong>'
                    f'<div class="meta">岗位要求原句：{escape(item.get("req_quote", ""))}</div>'
                    f'{ex_html}'
                    f'<input type="hidden" name="kw_name_{idx}" value="{escape(item["keyword"])}">'
                    f'{"".join(card_rows_html)}'
                    "</div>"
                )
            merged_reason_suffix = (
                f"（{escape(p['reason'])}）"
                if p.get("reason") and p["reason"] != p.get("user_answer")
                else ""
            )
            interaction_html = (
                '<div class="confirm-box">'
                "<h4>同线索合并题确认（可为每个成立的技能勾选一张或多张经历卡并分别选熟练度）</h4>"
                f"{err_banner}{dup_banner}"
                f"<p class='meta'>依据你的回答：{escape(p['user_answer'])}{merged_reason_suffix}</p>"
                '<form method="post" action="/agent/confirm">'
                f'<input type="hidden" name="session_id" value="{escape(session_id)}">'
                f'<input type="hidden" name="multi_mode" value="1">'
                f'<input type="hidden" name="item_count" value="{len(p.get("items", []))}">'
                f'<input type="hidden" name="card_count" value="{len(state["cards"])}">'
                f"{''.join(items_html)}"
                '<div class="toolbar">'
                '<button type="submit" name="decision" value="approve" class="success">确认分别备份写入已选卡片并重算</button>'
                '<button type="submit" name="decision" value="cancel" class="light">全部放弃</button>'
                "</div>"
                "</form>"
                "</div>"
            )
        else:
            sug_set = set(p.get("suggested_card_ids") or [])
            upgrade_warnings = p.get("existing_warnings") or {}
            upgrade_banner = ""
            if upgrade_warnings:
                u_lines = "".join(f"<li>{escape(info['warning'])}</li>" for info in upgrade_warnings.values())
                upgrade_banner = f'<div class="error-box"><strong>已有技能档位变更提醒：</strong><ul>{u_lines}</ul></div>'
            quote_banner = (
                f'<p class="meta"><strong>岗位要求原句（请对照确认是否一回事）：</strong>{escape(p["req_quote"])}</p>'
                if p.get("req_quote") else ""
            )
            card_rows_html = []
            for c_idx, c in enumerate(state["cards"]):
                sug_badge = '<span class="badge b-pref">建议</span>' if c["id"] in sug_set else ""
                card_rows_html.append(
                    '<div class="toolbar">'
                    f'<label><input type="checkbox" name="pick_0_{c_idx}" value="1"> '
                    f'{escape(c["id"])}（{escape(c["title"])}）{sug_badge}</label>'
                    f'<input type="hidden" name="cid_0_{c_idx}" value="{escape(c["id"])}">'
                    f'<label>熟练度（必选，不预选）：<select name="lvl_0_{c_idx}">'
                    '<option value="">-- 请选择熟练度 --</option>'
                    '<option value="做过">做过</option>'
                    '<option value="只用过一下">只用过一下</option>'
                    "</select></label>"
                    "</div>"
                )
            interaction_html = (
                '<div class="confirm-box">'
                "<h4>请确认经历卡变更（支持勾选多张卡，每张卡分别选档、分别备份并重算分数）</h4>"
                f"{err_banner}"
                f"{dup_banner}"
                f"{upgrade_banner}"
                f"{quote_banner}"
                f"<p><strong>拟变更：</strong>{escape(p['preview_message'])}</p>"
                f"<p class='meta'>依据你的回答：{escape(p['user_answer'])}（{escape(p['reason'])}）</p>"
                '<form method="post" action="/agent/confirm">'
                f'<input type="hidden" name="session_id" value="{escape(session_id)}">'
                f'<input type="hidden" name="multi_mode" value="1">'
                f'<input type="hidden" name="item_count" value="1">'
                f'<input type="hidden" name="card_count" value="{len(state["cards"])}">'
                f'<input type="hidden" name="kw_name_0" value="{escape(p["skill_name"])}">'
                f'<p>写入技能名（锁定本题）：<strong>{escape(p["skill_name"])}</strong></p>'
                f"{''.join(card_rows_html)}"
                '<div class="toolbar">'
                '<button type="submit" name="decision" value="approve" class="success">确认分别备份写入并重新算分</button>'
                '<button type="submit" name="decision" value="cancel" class="light">放弃本次修改</button>'
                "</div>"
                "</form>"
                "</div>"
            )
    elif state["status"] == "running":
        err_banner = f'<div class="error-box">{escape(error_msg)}</div>' if error_msg else ""
        interaction_html = (
            '<div class="confirm-box">'
            f"{err_banner}"
            "<p><strong>本机模型推理中断，当前会话已安全保留，未丢失已完成的记录。</strong></p>"
            '<form method="post" action="/agent/retry" class="toolbar">'
            f'<input type="hidden" name="session_id" value="{escape(session_id)}">'
            '<button type="submit" class="success">重试继续核查</button>'
            "</form>"
            "</div>"
        )
    elif state["status"] == "finished":
        interaction_html = (
            '<div class="ok-box">'
            f"<strong>核查已结束：</strong>{escape(state['final_summary'])}"
            f"<div class='meta'>分数变化：{state['initial_score']} 分 → <strong>{state['current_score']} 分</strong></div>"
            "</div>"
        )

    rollback_html = ""
    if rollback_prompt and rollback_prompt.get("needs_confirm"):
        rollback_html = (
            '<div class="error-box">'
            f"<p><strong>{escape(rollback_prompt['message'])}</strong></p>"
            '<form method="post" action="/agent/rollback" class="toolbar">'
            f'<input type="hidden" name="session_id" value="{escape(session_id)}">'
            '<button type="submit" name="confirm_undo" value="1" class="warn">确认撤销写卡并从备份还原</button>'
            '<button type="submit" name="confirm_undo" value="0" class="light">取消回退</button>'
            "</form>"
            "</div>"
        )
    elif state.get("can_rollback"):
        rollback_html = (
            '<form method="post" action="/agent/rollback" style="margin-top: 10px;">'
            f'<input type="hidden" name="session_id" value="{escape(session_id)}">'
            '<button type="submit" class="light">上一题（回退一步重答）</button>'
            "</form>"
        )

    top_err_html = (
        f'<div class="error-box">{escape(error_msg)}</div>'
        if error_msg and state["status"] not in ("waiting_confirm", "running")
        else ""
    )
    return (
        '<div class="card agent-card">'
        f"<h3>本地核查 Agent 运行面板（模型：{escape(state['model'])}）</h3>"
        f"<div class='meta'>初始分数：{state['initial_score']} 分 ｜ 当前分数：<strong>{state['current_score']} 分</strong> ｜ "
        f"已追问：{state['question_count']} / {state['max_questions']} 轮</div>"
        f"{top_err_html}"
        f"<ul class='trace-list'>{''.join(trace_items)}</ul>"
        f"{rollback_html}"
        f"{interaction_html}"
        "</div>"
    )


def _render_analysis_result(
    rows,
    score_val,
    mode,
    source_title="岗位匹配结果",
    skipped_intro=None,
    skipped_duty=None,
    cards_label="",
):
    bd = score_breakdown(rows)
    mode_text = "代码查表（默认）" if mode == "rules" else "本地模型判断（旧版对比）"
    source_labels = {
        "gemini": "来源：Gemini",
        "vocab": "来源：词表兜底",
        "gemini+vocab": "来源：Gemini+词表兜底",
        "vocab+gemini": "来源：词表兜底+Gemini",
    }

    group_summary_html = ""
    if bd["groups"]:
        g_parts = []
        for g_name, info in bd["groups"].items():
            g_parts.append(
                f"<li><strong>{escape(g_name)}</strong>：包含 {info['count']} 条，"
                f"整组按 1 份权重计（{info['got']:g}/{info['weight']}），当前取组内最高结果「{escape(info['best_result'])}」</li>"
            )
        group_summary_html = (
            '<div class="meta"><strong>任选组计分说明：</strong>'
            f"<ul>{''.join(g_parts)}</ul></div>"
        )

    rows_html = []
    for row in rows:
        res_cls = {"对上": "b-hit", "沾边": "b-half", "没有": "b-miss"}.get(row["result"], "b-miss")
        lbl_cls = {"必须": "b-must", "优先": "b-pref", "加分": "b-plus"}.get(row["label"], "b-tag")
        proof = "、".join(escape(c) for c in row.get("evidence", [])) or "无匹配经历卡"

        extra_tags = []
        if row.get("depth"):
            extra_tags.append(f'<span class="badge b-tag">{escape(row["depth"])}</span>')
        if row.get("group"):
            extra_tags.append(f'<span class="badge b-tag">{escape(row["group"])}</span>')
        if row.get("unlabeled"):
            extra_tags.append('<span class="badge b-unlabeled">未标档（按只用过一下算）</span>')
        if row.get("merged_keywords"):
            mk = " / ".join(escape(k) for k in row["merged_keywords"])
            extra_tags.append(f'<span class="badge b-tag">合并：{mk}</span>')
        if row.get("source"):
            src_text = source_labels.get(row["source"], f"来源：{row['source']}")
            extra_tags.append(f'<span class="badge b-tag">{escape(src_text)}</span>')

        quotes = row.get("quotes") or ([row.get("quote", "")] if row.get("quote") else [])
        quotes_html = "<br>".join(f"原话：{escape(q)}" for q in quotes if q)

        rows_html.append(
            '<div class="row-item">'
            f'<span class="badge {lbl_cls}">{escape(row["label"])}</span>'
            f'<strong>{escape(row["keyword"])}</strong> '
            f'<span class="badge {res_cls}">{escape(row["result"])}</span>'
            f"{''.join(extra_tags)}"
            f'<div class="meta">证据卡：{proof}</div>'
            f'<div class="meta">{quotes_html}</div>'
            f'<div class="meta">理由：{escape(row.get("reason", ""))}</div>'
            "</div>"
        )

    skipped_blocks = []
    if skipped_intro:
        intro_lis = "".join(f"<li>{escape(line)}</li>" for line in skipped_intro)
        skipped_blocks.append(
            '<div class="meta" style="margin-top: 14px; padding-top: 10px; border-top: 1px solid #e5e7eb;">'
            f"<strong>以下 {len(skipped_intro)} 行被当作介绍段跳过（不发 Gemini、不做词表兜底，便于排查误杀）：</strong>"
            f"<ul>{intro_lis}</ul>"
            "</div>"
        )
    if skipped_duty:
        duty_lis = "".join(f"<li>{escape(line)}</li>" for line in skipped_duty)
        skipped_blocks.append(
            '<div class="meta" style="margin-top: 10px; padding-top: 10px; border-top: 1px solid #e5e7eb;">'
            f"<strong>以下 {len(skipped_duty)} 行被当作职责段跳过（不发 Gemini、不做词表兜底，便于排查误杀）：</strong>"
            f"<ul>{duty_lis}</ul>"
            "</div>"
        )
    skipped_sections_html = "".join(skipped_blocks)

    cards_meta = f"<div class='meta'><strong>当前用卡：</strong>{escape(cards_label)}</div>" if cards_label else ""

    return (
        '<div class="card">'
        f"<h2>{escape(source_title)}：匹配度 {score_val} 分</h2>"
        f"{cards_meta}"
        f'<div class="meta">判断模式：{escape(mode_text)} ｜ 有效条目：{len(rows)} 条 ｜ '
        f"有效权重得分：{bd['got']:g} / {bd['total']:g}</div>"
        f"{group_summary_html}"
        f"<div>{''.join(rows_html)}</div>"
        f"{skipped_sections_html}"
        "</div>"
    )


def _store_analysis(
    reqs,
    mode,
    jd,
    source_title,
    skipped_intro=None,
    skipped_duty=None,
    dataset_info=None,
):
    ds_info = dataset_info or _resolve_dataset("real")
    aid = uuid.uuid4().hex[:12]
    LAST_ANALYSES[aid] = {
        "reqs": reqs,
        "mode": mode,
        "jd": jd,
        "source_title": source_title,
        "skipped_intro": list(skipped_intro or []),
        "skipped_duty": list(skipped_duty or []),
        "dataset": ds_info["dataset"],
        "is_example": ds_info["is_example"],
        "cards_path": ds_info["cards_path"],
        "cards_label": ds_info["cards_label"],
    }
    return aid


@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "GET":
        return _page_shell("求职助手", "home", _render_home_form())

    jd = request.form.get("jd", "")
    mode = request.form.get("mode", "rules")
    if mode not in ("rules", "llm"):
        mode = "rules"
    ds_info = _resolve_dataset(request.form.get("dataset"))

    if not jd.strip():
        body = _render_home_form(jd, mode, ds_info["dataset"]) + '<div class="error-box">请先粘贴岗位描述再分析。</div>'
        return _page_shell("求职助手", "home", body)

    try:
        profile, used_default_profile = load_profile_with_meta(ds_info["profile_path"])
    except Exception as e:
        body = _render_home_form(jd, mode, ds_info["dataset"]) + f'<div class="error-box">读取个人档案失败：{escape(str(e))}</div>'
        return _page_shell("求职助手 - 档案错误", "home", body)

    failed = check_gates(jd, profile=profile)
    if failed:
        score_val, primary_quote = final_score(failed, [])
        body = _render_home_form(jd, mode, ds_info["dataset"]) + _render_gate_fail_box(
            failed,
            score_val,
            primary_quote,
            profile=profile,
            used_default_profile=used_default_profile,
            cards_label=ds_info["cards_label"],
        )
        return _page_shell("求职助手 - 未过门槛", "home", body)

    try:
        skipped_intro = get_skipped_intro_lines(jd)
        skipped_duty = get_skipped_duty_lines(jd)
        reqs = parse_jd(jd)
        cards = load_cards(ds_info["cards_path"])
        rows, _ = analyze(reqs, cards, mode=mode, verbose=False)
        score_val, _ = final_score(failed, rows)
    except KeyError as e:
        body = _render_home_form(jd, mode, ds_info["dataset"]) + (
            f'<div class="error-box">缺少环境变量 {escape(str(e))}，无法调用云端岗位拆解。'
            "你可以先设置环境变量 GEMINI_API_KEY，或直接点击下方「立邦固定样本」离线演示。</div>"
        )
        return _page_shell("求职助手 - 配置提示", "home", body)
    except Exception as e:
        body = _render_home_form(jd, mode, ds_info["dataset"]) + (
            f'<div class="error-box">分析失败：{escape(str(e))}</div>'
        )
        return _page_shell("求职助手 - 错误", "home", body)

    aid = _store_analysis(
        reqs,
        mode,
        jd,
        "岗位匹配结果",
        skipped_intro=skipped_intro,
        skipped_duty=skipped_duty,
        dataset_info=ds_info,
    )
    default_notice = _render_profile_default_notice(profile) if used_default_profile else ""
    body = (
        _render_home_form(jd, mode, ds_info["dataset"])
        + default_notice
        + _render_agent_launch_box(aid, get_agent_model(), is_example=ds_info["is_example"])
        + _render_analysis_result(
            rows,
            score_val,
            mode,
            skipped_intro=skipped_intro,
            skipped_duty=skipped_duty,
            cards_label=ds_info["cards_label"],
        )
    )
    return _page_shell("求职助手 - 分析结果", "home", body)


@app.route("/demo/libang", methods=["POST"])
def demo_libang():
    mode = request.form.get("mode", "rules")
    if mode not in ("rules", "llm"):
        mode = "rules"
    ds_info = _resolve_dataset(request.form.get("dataset"))
    try:
        with open(app.config["LIBANG_PATH"], encoding="utf-8-sig") as f:
            reqs = json.load(f)
        cards = load_cards(ds_info["cards_path"])
        rows, _ = analyze(reqs, cards, mode=mode, verbose=False)
        score_val, _ = final_score([], rows)
    except Exception as e:
        body = _render_home_form("", mode, ds_info["dataset"]) + f'<div class="error-box">演示运行失败：{escape(str(e))}</div>'
        return _page_shell("求职助手 - 错误", "home", body)

    aid = _store_analysis(reqs, mode, "", "立邦固定样本（离线演示）", dataset_info=ds_info)
    body = (
        _render_home_form("", mode, ds_info["dataset"])
        + _render_agent_launch_box(aid, get_agent_model(), is_example=ds_info["is_example"])
        + _render_analysis_result(
            rows,
            score_val,
            mode,
            source_title="立邦固定样本（离线演示）",
            cards_label=ds_info["cards_label"],
        )
    )
    return _page_shell("求职助手 - 立邦演示", "home", body)


@app.route("/agent/start", methods=["POST"])
def agent_start():
    aid = request.form.get("analysis_id", "")
    entry = LAST_ANALYSES.get(aid)
    if not entry:
        body = _render_home_form() + '<div class="error-box">分析上下文已失效，请重新分析或点击立邦离线演示。</div>'
        return _page_shell("求职助手 - 提示", "home", body)

    chosen_model = request.form.get("agent_model", "").strip() or None
    raw_max_q = request.form.get("max_questions", "5").strip()
    try:
        max_questions = max(1, min(20, int(raw_max_q)))
    except ValueError:
        max_questions = 5

    is_example = bool(entry.get("is_example"))
    cards_label = entry.get("cards_label", "")
    try:
        if is_example:
            # 示例模式：强制复制到独立临时副本再启动 Agent，绝不碰 cards.json 或 cards.example.json
            effective_cards_path, effective_backup_dir = prepare_example_cards_copy(entry["cards_path"])
            cards_label = (
                f"示例卡临时副本（源自 {os.path.basename(entry['cards_path'])}；"
                "原示例卡与 cards.json 均未被改动）"
            )
        else:
            effective_cards_path = entry.get("cards_path") or app.config["CARDS_PATH"]
            effective_backup_dir = app.config.get("AGENT_BACKUP_DIR")

        session = RecoveryAgentSession(
            entry["reqs"],
            cards_path=effective_cards_path,
            mode=entry["mode"],
            model=chosen_model,
            max_questions=max_questions,
            llm_fn=app.config.get("AGENT_LLM_FN"),
            backup_dir=effective_backup_dir,
        )
        state = session.step_until_pause()
    except Exception as e:
        body = _render_home_form(entry["jd"], entry["mode"], entry.get("dataset")) + (
            f'<div class="error-box">启动本地核查 Agent 失败：{escape(str(e))}（请确认本机 Ollama 服务已启动）</div>'
        )
        return _page_shell("求职助手 - Agent 错误", "home", body)

    sid = uuid.uuid4().hex[:12]
    AGENT_SESSIONS[sid] = {
        "session": session,
        "jd": entry["jd"],
        "dataset": entry.get("dataset", "real"),
        "is_example": is_example,
        "cards_label": cards_label,
        "source_title": entry["source_title"],
        "skipped_intro": entry.get("skipped_intro") or [],
        "skipped_duty": entry.get("skipped_duty") or [],
    }
    body = (
        _render_home_form(entry["jd"], entry["mode"], entry.get("dataset"))
        + _render_agent_panel(sid, state)
        + _render_analysis_result(
            state["rows"],
            state["current_score"],
            entry["mode"],
            source_title=entry["source_title"],
            skipped_intro=entry.get("skipped_intro"),
            skipped_duty=entry.get("skipped_duty"),
            cards_label=cards_label,
        )
    )
    return _page_shell("求职助手 - Agent 核查中", "home", body)


@app.route("/agent/answer", methods=["POST"])
def agent_answer():
    sid = request.form.get("session_id", "")
    record = AGENT_SESSIONS.get(sid)
    if not record:
        body = _render_home_form() + '<div class="error-box">Agent 会话已失效，请重新分析后启动核查。</div>'
        return _page_shell("求职助手 - 提示", "home", body)

    session = record["session"]
    skip_mode = request.form.get("skip_mode", "")
    if skip_mode == "skip":
        answer = ""
    elif skip_mode == "none" or request.form.get("skip") == "1":
        answer = "没做过"
    else:
        answer = request.form.get("answer", "")
    try:
        state = session.submit_answer(answer)
    except Exception as e:
        state = session.get_state()
        body = (
            _render_home_form(record["jd"], session.mode, record.get("dataset"))
            + _render_agent_panel(sid, state, error_msg=f"处理回答失败：{e}")
            + _render_analysis_result(state["rows"], state["current_score"], session.mode, source_title=record["source_title"], skipped_intro=record.get("skipped_intro"), skipped_duty=record.get("skipped_duty"), cards_label=record.get("cards_label", ""))
        )
        return _page_shell("求职助手 - Agent 恢复", "home", body)

    body = (
        _render_home_form(record["jd"], session.mode, record.get("dataset"))
        + _render_agent_panel(sid, state)
        + _render_analysis_result(state["rows"], state["current_score"], session.mode, source_title=record["source_title"], skipped_intro=record.get("skipped_intro"), skipped_duty=record.get("skipped_duty"), cards_label=record.get("cards_label", ""))
    )
    return _page_shell("求职助手 - Agent 核查", "home", body)


@app.route("/agent/confirm", methods=["POST"])
def agent_confirm():
    sid = request.form.get("session_id", "")
    record = AGENT_SESSIONS.get(sid)
    if not record:
        body = _render_home_form() + '<div class="error-box">Agent 会话已失效，请重新分析后启动核查。</div>'
        return _page_shell("求职助手 - 提示", "home", body)

    session = record["session"]
    approve = request.form.get("decision") == "approve"
    try:
        if request.form.get("multi_mode") == "1":
            item_count = int(request.form.get("item_count", "0") or 0)
            card_count = int(request.form.get("card_count", "0") or 0)
            selections = []
            for i in range(item_count):
                kw_name = request.form.get(f"kw_name_{i}", "")
                for j in range(card_count):
                    if request.form.get(f"pick_{i}_{j}") == "1":
                        selections.append({
                            "keyword": kw_name,
                            "card_id": request.form.get(f"cid_{i}_{j}", ""),
                            "level": request.form.get(f"lvl_{i}_{j}", ""),
                        })
            if approve and not selections:
                raise ValueError("请至少勾选一张经历卡并选择熟练度（或点击放弃）。")
            state = session.confirm_update(approve=approve, selections=selections)
        else:
            state = session.confirm_update(
                approve=approve,
                card_id=request.form.get("card_id", ""),
                skill_name=request.form.get("skill_name"),
                level=request.form.get("level", ""),
            )
    except ValueError as e:
        # 校验未通过（如未选卡或未选熟练度）：保留当前待确认表单并提示，不丢状态
        state = session.get_state()
        body = (
            _render_home_form(record["jd"], session.mode, record.get("dataset"))
            + _render_agent_panel(sid, state, error_msg=str(e))
            + _render_analysis_result(state["rows"], state["current_score"], session.mode, source_title=record["source_title"], skipped_intro=record.get("skipped_intro"), skipped_duty=record.get("skipped_duty"), cards_label=record.get("cards_label", ""))
        )
        return _page_shell("求职助手 - 请补全确认项", "home", body)
    except Exception as e:
        state = session.get_state()
        body = (
            _render_home_form(record["jd"], session.mode, record.get("dataset"))
            + _render_agent_panel(sid, state, error_msg=f"更新经历卡或推进下一题失败：{e}")
            + _render_analysis_result(state["rows"], state["current_score"], session.mode, source_title=record["source_title"], skipped_intro=record.get("skipped_intro"), skipped_duty=record.get("skipped_duty"), cards_label=record.get("cards_label", ""))
        )
        return _page_shell("求职助手 - Agent 恢复", "home", body)

    body = (
        _render_home_form(record["jd"], session.mode, record.get("dataset"))
        + _render_agent_panel(sid, state)
        + _render_analysis_result(state["rows"], state["current_score"], session.mode, source_title=record["source_title"], skipped_intro=record.get("skipped_intro"), skipped_duty=record.get("skipped_duty"), cards_label=record.get("cards_label", ""))
    )
    return _page_shell("求职助手 - Agent 核查", "home", body)


@app.route("/agent/rollback", methods=["POST"])
def agent_rollback():
    sid = request.form.get("session_id", "")
    record = AGENT_SESSIONS.get(sid)
    if not record:
        body = _render_home_form() + '<div class="error-box">Agent 会话已失效，请重新分析后启动核查。</div>'
        return _page_shell("求职助手 - 提示", "home", body)

    session = record["session"]
    confirm_undo_raw = request.form.get("confirm_undo", "")
    if confirm_undo_raw == "0":
        state = session.get_state()
        body = (
            _render_home_form(record["jd"], session.mode, record.get("dataset"))
            + _render_agent_panel(sid, state)
            + _render_analysis_result(state["rows"], state["current_score"], session.mode, source_title=record["source_title"], skipped_intro=record.get("skipped_intro"), skipped_duty=record.get("skipped_duty"), cards_label=record.get("cards_label", ""))
        )
        return _page_shell("求职助手 - Agent 核查", "home", body)

    try:
        res = session.rollback_previous(confirm_undo_write=(confirm_undo_raw == "1"))
    except Exception as e:
        body = _render_home_form(record["jd"], session.mode, record.get("dataset")) + f'<div class="error-box">回退失败：{escape(str(e))}</div>'
        return _page_shell("求职助手 - Agent 错误", "home", body)

    state = res["state"]
    err_msg = "" if (res["rolled_back"] or res["needs_confirm"]) else res["message"]
    rb_prompt = res if res["needs_confirm"] else None
    body = (
        _render_home_form(record["jd"], session.mode, record.get("dataset"))
        + _render_agent_panel(sid, state, error_msg=err_msg, rollback_prompt=rb_prompt)
        + _render_analysis_result(state["rows"], state["current_score"], session.mode, source_title=record["source_title"], skipped_intro=record.get("skipped_intro"), skipped_duty=record.get("skipped_duty"), cards_label=record.get("cards_label", ""))
    )
    return _page_shell("求职助手 - 回退上一题", "home", body)


@app.route("/agent/retry", methods=["POST"])
def agent_retry():
    sid = request.form.get("session_id", "")
    record = AGENT_SESSIONS.get(sid)
    if not record:
        body = _render_home_form() + '<div class="error-box">Agent 会话已失效，请重新分析后启动核查。</div>'
        return _page_shell("求职助手 - 提示", "home", body)

    session = record["session"]
    err_msg = ""
    try:
        state = session.step_until_pause()
    except Exception as e:
        state = session.get_state()
        err_msg = f"重试调用本机模型仍失败：{e}"

    body = (
        _render_home_form(record["jd"], session.mode, record.get("dataset"))
        + _render_agent_panel(sid, state, error_msg=err_msg)
        + _render_analysis_result(state["rows"], state["current_score"], session.mode, source_title=record["source_title"], skipped_intro=record.get("skipped_intro"), skipped_duty=record.get("skipped_duty"), cards_label=record.get("cards_label", ""))
    )
    return _page_shell("求职助手 - Agent 核查", "home", body)


SKILL_ROW_HTML = (
    '<div class="skill-row">'
    '<input name="name" placeholder="技能名（如 Python）"> '
    '<select name="level">'
    '<option value="">请选择熟练度</option>'
    '<option value="做过">做过</option>'
    '<option value="只用过一下">只用过一下</option>'
    "</select>"
    "</div>"
)


def _render_add_page(cards, status_html="", is_example=False, cards_label=""):
    cards_html = []
    for c in cards:
        skills_str = "、".join(escape(s) for s in c.get("skills", []))
        cards_html.append(
            '<div class="row-item">'
            f'<strong>{escape(c["id"])}</strong> — {escape(c.get("title", ""))}'
            f'<div class="meta">技能栏：{skills_str}</div>'
            f'<div class="meta">描述：{escape(c.get("text", ""))}</div>'
            "</div>"
        )

    skill_row_js = json.dumps(SKILL_ROW_HTML, ensure_ascii=False)
    example_banner = (
        '<div class="error-box">'
        "当前处于虚构示例模式（只读展示 <code>cards.example.json</code>），已禁止在 /add 页面写入任何文件，"
        "既不会曝光或改写你的真实 <code>cards.json</code>，也不会改动 <code>cards.example.json</code>。"
        "</div>"
        if is_example else ""
    )
    cards_meta = f"<p class='meta'><strong>当前展示卡文件：</strong>{escape(cards_label)}</p>" if cards_label else ""
    body = f"""
<h1>添加经历卡</h1>
{example_banner}
{status_html}
<form method="post" action="/add" class="card">
  <p>编号：<input name="card_id" placeholder="比如 订单系统"></p>
  <p>标题：<input name="title" size="48" placeholder="比如 电商订单后台（示例）"></p>
  <p>经历描述：<br><textarea name="text" rows="4" placeholder="简述你实际做过的内容"></textarea></p>
  <p>技能（会的才填，每个都必须选熟练度，不会的不用写）：</p>
  <div id="skills-box">{SKILL_ROW_HTML * 8}</div>
  <div class="toolbar">
    <button type="button" class="light" onclick='document.getElementById("skills-box").insertAdjacentHTML("beforeend", {skill_row_js});'>+ 再加一行技能</button>
    <button type="submit">保存经历卡</button>
  </div>
</form>
<div class="card">
  <h2>当前已有经历卡（{len(cards)} 张）</h2>
  {cards_meta}
  {''.join(cards_html) or '<p class="meta">暂无经历卡</p>'}
</div>
"""
    return _page_shell("添加经历卡 - 求职助手", "add", body)


@app.route("/add", methods=["GET", "POST"])
def add():
    ds_info = _resolve_dataset(request.args.get("dataset") or request.form.get("dataset"))
    cards_path = ds_info["cards_path"]
    cards = load_cards(cards_path)
    if request.method == "GET":
        return _render_add_page(cards, is_example=ds_info["is_example"], cards_label=ds_info["cards_label"])

    if ds_info["is_example"]:
        return _render_add_page(
            cards,
            '<div class="error-box">示例模式下禁止通过 /add 写入经历卡（不会改写 cards.json 或 cards.example.json）。</div>',
            is_example=True,
            cards_label=ds_info["cards_label"],
        )

    form = request.form
    card, error = build_card(
        form.get("card_id", ""),
        form.get("title", ""),
        form.get("text", ""),
        form.getlist("name"),
        form.getlist("level"),
    )
    if not error and any(c["id"] == card["id"] for c in cards):
        error = "编号已经有了，换一个"
    if error:
        return _render_add_page(cards, f'<div class="error-box">没保存：{escape(error)}</div>', cards_label=ds_info["cards_label"])

    cards.append(card)
    with open(cards_path, "w", encoding="utf-8") as f:
        json.dump(cards, f, ensure_ascii=False, indent=2)
    return _render_add_page(cards, f'<div class="ok-box">已保存：{escape(card["title"])}</div>', cards_label=ds_info["cards_label"])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="求职助手网页服务")
    parser.add_argument(
        "--example",
        action="store_true",
        help="启动时默认选中虚构示例卡（cards.example.json）与示例档案（profile.example.json）",
    )
    parser.add_argument("--port", type=int, default=5000, help="监听端口（默认 5000）")
    args = parser.parse_args()
    if args.example:
        app.config["DEFAULT_DATASET"] = "example"
        print("已以虚构示例模式启动（默认使用 cards.example.json 与 profile.example.json，不改动 cards.json）。", flush=True)
    app.run(debug=True, port=args.port)
