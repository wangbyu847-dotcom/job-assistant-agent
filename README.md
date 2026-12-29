# 求职助手（Job Assistant）

贴入一段岗位描述（JD），对照本地经历卡给出**可解释的匹配度评分**：先筛硬性门槛，再拆出带权重和深浅要求的技术项，按经历卡技能栏档位确定性查表打分（对上 / 沾边 / 没有），最后可选启动本地核查 Agent 追问高失分项、补全漏写的真实经历并重新算分。

详细设计思路、逐文件拆解与常见技术追问见 [讲解.md](讲解.md)。

---

## 核心流程与规则

```text
JD 原文 → 门槛拦截 (gates.py) → 云端拆词 + 词表兜底 (parse.py / vocab.py)
       → 技能栏查表 (retrieve.py / judge.py) → 去重与任选组计分 (pipeline.py / score.py)
       → 本地 Agent 追问漏写经历 → 人工确认备份写卡 → 重算分 (agent.py)
```

- **隐私边界**：只有公开 JD 发给云端 Gemini 拆词；真实经历卡（`cards.json`）与个人档案（`profile.json`）均在 `.gitignore` 中排除，绝不出本地；本地 Ollama 请求在代码层锁死回环地址（`localhost / 127.0.0.1 / ::1`）；`GEMINI_API_KEY` 仅从环境变量读取。
- **确定性打分**：权重为 `必须 3 / 优先 2 / 加分 1`，`对上 100% / 沾边 50% / 没有 0%`；技能栏只分两档（`做过` / `只用过一下`，未标档按`只用过一下`计并标出）。岗位仅要求“了解/理解”时两档都算对上；实战要求下`做过 = 对上`、`只用过一下 = 沾边`。多行或同行“A 或 B / 包括但不限于”归为任选组，只计 1 份权重并取组内最高分。
- **本地核查 Agent**：纯代码先对全部失分项翻卡找线索并置顶排序；本地 7b 模型只决定“下一个问谁”并辅助回答分类，**问句模板、技能名锁定、跨题重复依据提示、结束条件与结束语均由代码生成**；支持同线索合并追问、多卡选档、返回重答/撤销，写入前自动备份至 `backups/`。

---

## 快速开始（Windows PowerShell）

环境要求：Python 3.10+（开发验证环境 3.14），第三方依赖仅 `Flask==3.1.3`；本地 Agent 需安装并运行 [Ollama](https://ollama.com/)（默认 `qwen2.5-coder:7b`）；解析新 JD 需设置 `GEMINI_API_KEY`。

```powershell
# 1. 创建虚拟环境并安装依赖
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. 直接用内置虚构示例卡与示例档案启动网页（不需 API Key，不改原示例文件）
.\.venv\Scripts\python.exe app.py --example
```

启动后访问 `http://127.0.0.1:5000/`（首页分析、0 分门槛演示、立邦离线演示、Agent 核查面板）和 `http://127.0.0.1:5000/add`（经历卡管理）。

### 使用自己的数据与环境变量

```powershell
# 复制虚构模板并填入自己的真实经历与门槛条件（均已 gitignore）
Copy-Item cards.example.json cards.json
Copy-Item profile.example.json profile.json

# 可选环境变量：仅解析新 JD 时需要 GEMINI_API_KEY
$env:GEMINI_API_KEY = "你的_GEMINI_API_KEY"
$env:OLLAMA_MODEL = "qwen2.5-coder:7b"   # 可选，覆盖本地模型
$env:AGENT_MODEL  = "qwen2.5-coder:7b"   # 可选，覆盖 Agent 模型

# 默认模式启动网页（读取 cards.json 与 profile.json，首页也可下拉切回示例数据）
.\.venv\Scripts\python.exe app.py
```

---

## 命令行常用入口

示例模式下 Agent 写卡只落到临时副本，不会改动 `cards.json` 或 `cards.example.json`：

```powershell
# 离线跑固定岗位样本匹配（示例模式）
.\.venv\Scripts\python.exe pipeline.py --example --reqs libang_reqs.json

# 启动命令行本地核查 Agent（可配 --model 与 --max-questions，默认 5 轮）
.\.venv\Scripts\python.exe agent.py --example --reqs libang_reqs.json

# 单独测门槛检查
.\.venv\Scripts\python.exe gates.py --example
```

---

## 运行自动断言测试

共 9 套单测，全部基于 `cards.example.json` 或临时目录运行，不依赖 `cards.json` / `profile.json`，也不消耗 Gemini 配额（其中 `check_libang.py` 默认用示例卡跑出 `21 条、9.5/45.0、21 分`，也支持 `--cards <路径>` 或 `--llm` 对比）：

```powershell
.\.venv\Scripts\python.exe check_gates.py
.\.venv\Scripts\python.exe check_score.py
.\.venv\Scripts\python.exe check_addcard.py
.\.venv\Scripts\python.exe check_vocab.py
.\.venv\Scripts\python.exe check_rules.py
.\.venv\Scripts\python.exe check_parse_and_dedup.py
.\.venv\Scripts\python.exe check_libang.py
.\.venv\Scripts\python.exe check_app.py
.\.venv\Scripts\python.exe check_agent.py
```

---

## 技能词表说明与已知边界

- **来源与局限**：[skills_vocab-v2-2026-12-28.json](skills_vocab-v2-2026-12-28.json) 含 **587 组 / 1032 个词**，用于 Gemini 拆词后的逐行补漏；**约三成词是按常识补充的，未在招聘原文里逐个核过**。
- **管什么**：按英文词边界（`Git` 不撞 `GitHub`、`Java` 不撞 `JavaScript`）与中文去空格包含匹配补漏；打分同义词仅采用原有 4 组 + 6 组严格等价白名单（详见 `讲解.md`），避免宽泛主题归类导致判松。
- **不管什么**：按原样大小写剔除 `risky` 词（保留 `React`），纯英文行跳过 `english_caution`；全文存在要求类标题时，开头介绍段与职责段既不发 Gemini 也不做词表兜底（网页底部会列出被跳过原文）；纯兴趣、态度、纯学历行不计分。

---

## 目录结构

- **核心流程**：`gates.py`（门槛）、`gemini.py` / `vocab.py` / `parse.py`（拆词与兜底）、`retrieve.py` / `judge.py`（技能栏查表）、`pipeline.py` / `score.py`（去重与算分）
- **交互与核查**：`ask.py`（本地 Ollama 封装）、`agent.py`（本地核查 Agent）、`addcard.py`（填卡校验）、`app.py`（Flask 网页）
- **数据与文档**：`cards.example.json`、`profile.example.json`、`libang_reqs.json`、`skills_vocab-v2-2026-12-28.json`、`requirements.txt`、`讲解.md`
- **回归测试**：`check_*.py`（9 套自动断言脚本）
