# 求职助手（Job Assistant）

贴入一段岗位描述（JD），对照本地个人经历卡给出**可解释的匹配度评分**：先筛硬性门槛，再把岗位要求拆解成带权重与深浅档位的技术项，按经历卡技能栏档位确定性查表判定（对上 / 沾边 / 没有），最后可选启动**本地核查 Agent**——先由纯代码对全部失分项预先翻卡找线索并置顶排序，**模型只决定问谁（及辅助回答分类）；问句、技能名、重复检测、何时结束、结束语（含 `finish` 思考）均由代码生成**；经你补充具体做法、亲手选卡选档并确认自动备份后，更新经历卡并重新算分。

---

## 核心原则与隐私边界

- **个人档案与隐私边界**：
  - **经历卡与个人档案绝不出本地**：只有公开的岗位描述在拆解阶段发给 Gemini；真实经历卡（`cards.json` / `cards_test.json` / `cards_labeled.json`）与个人门槛档案 `profile.json` 全部只留本地且已写入 `.gitignore` 排除入库，仓库中仅附虚构示例 `cards.example.json` 与 `profile.example.json`。
  - 首次运行可复制 `profile.example.json` 为 `profile.json` 并填写真实工作年限、英语四六级成绩（`没过四级 / 四级 / 六级`）与 `english_fluent`（是否可作英语工作语言）；未创建时将回退为保守默认值并在终端与网页显式提示。
- **密钥只从环境变量读取**：`GEMINI_API_KEY` 仅从环境变量读取，不写入任何代码或配置文件。
- **确定性计分规则**：
  - 权重：`必须 = 3`、`优先 = 2`、`加分 = 1`；`对上 = 100%`、`沾边 = 50%`、`没有 = 0%`。
  - 任选组：支持多行“有以下任一经历者优先”以及分句级同行“A 或 B”和“包括但不限于 A、B、C”，同组只计 **1 份权重**，得分取组内最高结果。
  - 技能词表兜底：Gemini 拆解后由代码用 [skills_vocab-v2-2026-12-28.json](skills_vocab-v2-2026-12-28.json) 逐行补漏，避免漏掉“代码审查”“排查问题”“自动化工具”“Harness”“Plugin”等硬要求。
  - 熟练度仅两档：`做过`、`只用过一下`（未标档技能按`只用过一下`算，并在结果中显式标出“未标档”）。
  - 岗位只要求**了解/理解**时，两档都算`对上`；其他实战要求下，`做过 = 对上`、`只用过一下 = 沾边`、`技能栏没有 = 没有`。

---

## 环境准备与安装

- **操作系统**：Windows（PowerShell）
- **Python 版本**：Python 3.10+（开发验证环境为 Python 3.14），项目第三方依赖仅 `Flask==3.1.3`（见 `requirements.txt`）
- **本地模型（可选）**：Ollama 运行于 `http://localhost:11434`，默认模型 `qwen2.5-coder:7b`（仅在启动打分后本地核查 Agent 或 `--llm` 对比模式时需要）
- **云端拆解（可选）**：仅在网页/脚本解析新 JD 时需要设置环境变量 `GEMINI_API_KEY`；离线演示立邦样本与全套 9 个自动断言单测均不需要配置 Key

### 安装步骤（PowerShell）

```powershell
cd <你的项目根目录>

# 1. 创建虚拟环境并安装依赖（仅 Flask）
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. （可选）按示例创建自己的本地档案与经历卡（均已写入 .gitignore，不入库）
Copy-Item profile.example.json profile.json
Copy-Item cards.example.json cards.json
```

### 环境变量说明（PowerShell 示例）

```powershell
# 1. 云端拆解岗位用（仅在解析新 JD 时需要）
$env:GEMINI_API_KEY = "你的_GEMINI_API_KEY"

# 2. 可选：切换本地模型，方便对比不同本地模型的效果（默认均为 qwen2.5-coder:7b）
$env:OLLAMA_MODEL = "qwen2.5-coder:7b"
$env:AGENT_MODEL = "qwen2.5-coder:7b"
```

---

## 启动网页端

```powershell
cd <你的项目根目录>
.\.venv\Scripts\python.exe app.py
```

启动后在浏览器访问：

- **首页分析页**：`http://127.0.0.1:5000/`
  - 粘贴任意 JD 点击 **开始分析**（支持切换「代码查表（默认）」与「本地模型判断（旧版对比）」）
  - 点击 **填入 0 分门槛演示样本** 再分析，可立即演示硬性门槛拦停（0 分，不调云端拆解）
  - 点击 **离线演示：立邦固定样本**，无需联网与 API Key 即可跑完查表、同深度去重、任选组计分
  - 得分页面支持点击 **启动本地 Agent 核查失分项**（页面可临时修改本地模型名与最多追问轮数，默认 `5` 轮）：
    - 纯代码先对全部失分项预翻卡扫描标题/正文线索，有线索的条目自动排到清单最前面；
    - 有线索项的追问由代码模板按 `keyword` 强制引用经历卡命中的那句原文问“具体是怎么做的”；无线索项一律走无线索模板（经代码校验禁止引用任何卡原文）；
    - 可点「暂时跳过（不占次数）」（不判定为没做过，本轮不再重问；连续跳过 2 次直接结束核查）或「确认没做过」；
    - 如果回答只有“做过/会/有/用过”等笼统词、没说项目和具体做法，会免费补充追问一次（不占 `max_questions`）；
    - 共享同一经历卡线索句的多条失分项自动合并为 1 题（只占 1 次追问，回答后逐个勾选成立并分别选档；每个 `keyword` 只建议自己预扫命中的经历卡，且“依据”显示并保存你的完整回答）；
    - 写入技能名锁定为本题 `keyword`，修改已有技能档位时单独醒目提醒；确认前固定展示岗位要求原句，跨题复用同一依据时自动提示（只提示不拦截）；
    - 支持一次选多张经历卡（CLI 可输入 `1,3` 或 `1 3`），选卡与选档均禁止直接回车默认，任意确认处直接回车或输 `0` 放弃均显式打印 `已放弃：X → Y`，每张卡分别选档、分别确认、分别自动备份至 `backups/`；
    - 结束完全由代码判定（追问次数用完、失分项全部问完、连续跳过 2 次、达到步数上限），不允许模型自主 `finish`；`finish` 的思考说明与结束语均由代码统计生成（分开统计“追问几题”与“涉及几个要求”，重名未问项标明档位如 `工具调用·了解档` / `工具调用·实战档`）；
    - 支持「返回」（CLI 回答/选卡/选档输入 `返回`，网页点「上一题」）：在**确认页（选卡/选档）或补充追问态**触发时，优先退回**重答当前题**（不动上一题已保存结果）；在**新题刚展示**时触发，才回退一步撤销**上一题**（若上一题已写卡会先确认，再从备份还原并撤销该题已写依据，绝不删除任何备份文件）
- **经历卡管理页**：`http://127.0.0.1:5000/add`
  - 填写新经历卡（强制每个技能必须选熟练度档位，支持点击 `+ 再加一行技能` 动态扩展），下方同步展示当前已有卡片

---

## 使用虚构示例卡与示例档案试跑（不动 `cards.json`）

项目内置了一套配套的虚构人物（2 年 Java 后端、英语四级）示例数据：`cards.example.json`（含 `订单系统`、`对账脚本`、`客服机器人` 3 张卡）和 `profile.example.json`。默认所有入口仍读取你的真实 `cards.json` 和 `profile.json`；需要演示或体验时可按以下方式切换：

- **网页端切换（任选一种）**：
  1. 正常启动 `.\.venv\Scripts\python.exe app.py`，在首页「数据来源」下拉框里切换到 **虚构示例卡与档案（cards.example.json / profile.example.json）**；
  2. 或启动时直接加参数让首页默认选中示例模式：
     ```powershell
     .\.venv\Scripts\python.exe app.py --example
     ```
  - 网页结果页与 0 分门槛页都会明确标出当前使用的是 `真卡：cards.json` 还是 `示例卡：cards.example.json`；
  - 示例模式下启动本地 Agent 并确认写卡时，程序会自动把 `cards.example.json` 复制到独立临时副本上写入，**绝不碰 `cards.json`，也绝不改写 `cards.example.json` 本身**。
- **命令行切换**：
  ```powershell
  # 1. 本地核查 Agent（自动复制 cards.example.json 到临时副本，绝不改原文件）
  .\.venv\Scripts\python.exe agent.py --example

  # 2. 门槛检查（读 profile.example.json）
  .\.venv\Scripts\python.exe gates.py --example

  # 3. 命令行岗位匹配（读 cards.example.json 与 profile.example.json；传 --reqs 可离线跑）
  .\.venv\Scripts\python.exe pipeline.py --example --reqs libang_reqs.json
  ```

---

## 命令行运行核查 Agent

不打开网页也可以直接在终端跑打分后的本地核查 Agent（终端会逐条打印每步的 `思考(thought)`，并在确认阶段让你手动选择写入哪张卡、输入 `1=做过` 或 `2=只用过一下`）：

```powershell
# 默认读取 libang_reqs.json 和 cards.json
.\.venv\Scripts\python.exe agent.py

# 使用虚构示例卡试跑（写入只落到临时副本，不改动 cards.json 和 cards.example.json）
.\.venv\Scripts\python.exe agent.py --reqs libang_reqs.json --example

# 指定本地 Ollama 模型或最多追问轮数（默认 5 轮；回答时直接回车为跳过且不占次数）
.\.venv\Scripts\python.exe agent.py --example --model qwen2.5:1.5b --max-questions 6
```

每次确认写入前，程序都会自动在对应卡文件同级的 `backups/` 目录下保存时间戳备份（例如 `backups/cards_20261228_095537_415191.json`），该目录已在 `.gitignore` 中排除。

---

## 技能词表说明（`skills_vocab-v2-2026-12-28.json`）

- **词表来源与客观局限**：词表共 **587 组、1032 个词**，由真实岗位高频技术词与工程能力词整理而来；**其中约三成的词是按常识补充的，没有在招聘原文里逐个核过**，后续仍需随真实岗位使用情况继续增删校准。
- **它管什么**：
  - 在 `parse.py` 调用 Gemini 拆完岗位后，由代码逐行再扫一遍，把模型漏抽的词表项补成技术要求（原话取该行，必须/优先/加分与深度档仍走现有代码规则）；
  - 匹配规则严格按文件 `match_rule`：纯英文/数字/符号前后不能紧挨英文字母（`Git` 不撞 `GitHub`、`Java` 不撞 `JavaScript`），含中文词两边去空格后不区分大小写包含即算，按词长从长到短占位防拆碎；
  - 纯英文行自动跳过 `english_caution` 里的普通英文易撞词；
  - 打分与跨行去重采用 **4-A+** 策略：不把词表里的宽泛主题归类组直接当打分同义词，只在 `retrieve.py` 保留原有 4 组 + 6 组严格等价白名单（完整名单见 `讲解.md`）。
- **它不管什么**：
  - `risky` 里的词一律不参与匹配（按原样大小写比对剔除，自动剔掉与 `groups` 重合的 `标注 / 量化 / 告警 / 合规`，同时保留仅大小写不同的 `React`）；
  - **开头产品/团队介绍段与岗位职责段**：仅当全文存在“要求类”标题（如 `任职要求 / 任职资格 / 岗位要求 / 我们希望你` 等，完整 15 项名单见 `讲解.md`）时，第一个标题之前的介绍段以及职责类标题（`岗位职责 / 工作职责 / 工作内容 / 你会做什么 / 主要职责 / 职责描述 / Responsibilities`）下面的行均**既跳过 Gemini 也跳过词表兜底**，并在终端与网页结果页底部分别列出「以下 N 行被当作介绍段跳过」「以下 M 行被当作职责段跳过」及原文；若全文无要求类标题，介绍段与职责段均不跳过、按原样处理；
  - **纯兴趣、态度、纯学历/专业行**即使带技术词也不计分；每条拆解结果均带 `source`（`gemini` / `vocab`）来源标记并在网页展示；
  - 不改变既定的门槛、3/2/1 权重、熟练度两档、规则查表与经历卡不出本地原则。

---

## 运行全部自动断言测试

所有测试脚本均内置 `assert` 自动断言，全部基于虚构示例卡（`cards.example.json`）或独立临时目录运行（其中 `check_libang.py` 默认用示例卡跑出 `21 条、9.5/45.0、21 分`，也支持 `--cards <路径>` 指定本地卡），**不依赖本地 `cards.json` / `profile.json`，不会污染个人文件**，也不消耗 Gemini 配额：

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

如需用旧版 Ollama 模型判断对比立邦样本（需本机 Ollama 运行）：

```powershell
.\.venv\Scripts\python.exe check_libang.py --llm
```

---

## 项目文件一览

| 文件 | 作用 |
|---|---|
| `gates.py` | 基于 `profile.json` 的年限与英语硬性门槛比对（支持数值/中文年限、四六级等级、`english_fluent` 开关、缺失回退默认提示与档案对照文案） |
| `profile.example.json` | 个人门槛档案虚构示例（真实 `profile.json` 在 `.gitignore` 中排除，不进 Git） |
| `gemini.py` | 云端 Gemini API 轻量封装（仅 `parse.py` 调用，Key 从 `GEMINI_API_KEY` 读取） |
| `vocab.py` | 技能词表加载与扫描模块（读取 `skills_vocab-v2-2026-12-28.json`，原样大小写剔除 `risky`，按 `match_rule` 长词优先占位匹配，纯英文行跳过 `english_caution`） |
| `parse.py` | 岗位描述结构解析（短标题/编号继承、多行及分句级同行任选组、纯兴趣/态度/学历防误伤、全文含要求类标题时跳过介绍段与职责段、Gemini 拆解 + 词表逐行兜底与 `source` 标记） |
| `retrieve.py` | 经历卡加载、技能档位解析、原有 4 组 + 4-A+ 白名单 6 组精确同义词展开、英文词边界防护与技能栏检索 |
| `judge.py` | 了解档/实战档分句识别、确定性代码查表判断（含未标档处理与模板理由）及旧版模型判断开关 |
| `pipeline.py` | 同标准名+同深度+同作用域去重，以及串联检索、判断、打分的主流程 |
| `score.py` | 3/2/1 权重计分、4A 任选组 OR 聚合、得分明细与 `final_score` 门槛归零 |
| `ask.py` | 本地 Ollama 调用封装（代码层锁死本机回环地址，支持 `OLLAMA_MODEL` / `AGENT_MODEL` 配置） |
| `agent.py` | 打分后本地核查 Agent（纯代码全量预翻卡排序；模型只决定问谁，问句/技能名/重复检测/何时结束/结束语全由代码生成；支持合并题、多卡选档、单步回退与自动备份重算） |
| `addcard.py` | 填卡字段校验与两档熟练度格式化 |
| `app.py` | Flask 网页服务（首页分析、0 分门槛演示、立邦离线演示、Agent 交互面板、`/add` 经历卡管理） |
| `requirements.txt` | Python 第三方依赖清单（仅实际使用的 `Flask==3.1.3`） |
| `cards.example.json` | 虚构 3 卡只读示例（真实 `cards.json` / `cards_test.json` / `cards_labeled.json` 均在 `.gitignore` 中排除，示例模式写卡只写临时副本） |
| `libang_reqs.json` | 人工核对的立邦岗位固定回归样本（含 `任一优先#1` 分组标记） |
| `skills_vocab-v2-2026-12-28.json` | 技能兜底词表（587 组、1032 词、44 个 `risky`、47 个 `english_caution`，约三成词按常识补充） |
| `check_*.py` | 9 个带自动断言的测试脚本（门槛、计分、填卡、词表、规则查表、解析去重、立邦回归、网页路由、Agent 闭环） |
