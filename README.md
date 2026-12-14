# 最小可用 Agent

一个用 Python 标准库实现的命令行 Agent。模型可以直接回答，也可以连续调用计算、样例搜索和待办工具。会话、待办和工具执行记录保存在 SQLite 中，重新启动后可以继续已有会话。

**2026-12-14 验收** · 37 项离线测试和 8 项 `deepseek-flash` 真实模型测试均通过。额外场景中发现两处未解决的问题，涉及口语追问和同名待办。详见[测试与验收记录](#测试与验收记录)。

[架构设计答卷](docs/architecture.md) · [AI Prompt 与问题解决记录](docs/ai-prompts.md) · [真实模型调用记录](#真实模型调用记录)

## 快速开始

在项目根目录运行。需要 Python 3.10+ 和 SQLite 3.35+（Python 的 `sqlite3` 模块），无需安装第三方包。模型服务需要支持非流式 Chat Completions 和函数工具调用。

~~~powershell
$env:LLM_BASE_URL = '<服务商的 API 根地址，例如以 /v1 结尾的地址>'
$env:LLM_MODEL = '<支持函数工具调用的模型名称>'
~~~

如果服务需要鉴权，在同一个 PowerShell 窗口输入密钥。程序从 `LLM_API_KEY` 读取该值，并作为 Bearer 凭据发送给配置的接口。本地免鉴权服务可省略这一步。

~~~powershell
$env:LLM_API_KEY = [pscredential]::new('llm', (Read-Host 'LLM API key' -AsSecureString)).GetNetworkCredential().Password
~~~

启动 CLI。程序会在配置的 API 根地址后追加 `/chat/completions`，所以 `LLM_BASE_URL` 填到服务商要求的版本路径即可。

启动目录应是包含 `README.md` 和 `mini_agent` 文件夹的项目根目录。如果 PowerShell 提示符以 `\test\mini_agent>` 结尾，先运行 `Set-Location ..`。

~~~powershell
python -X utf8 -B -m mini_agent --db ./agent.db --trace
~~~

**每次启动默认新建独立会话**，提示符中的数字是会话 ID。比如 `[3] 你>` 表示当前会话为 3。在同一个数据库中恢复该会话时运行下面的命令。

~~~powershell
python -X utf8 -B -m mini_agent --db ./agent.db --session 3 --trace
~~~

已有数据库打开时自动补建摘要表和索引。首次继续旧会话时会分批处理较早的历史，原始消息、会话 ID 和待办保持不变。可用 `:sessions` 找到旧 ID，再用 `:switch 3` 切换。会话 ID 不存在时，显式启动会报错退出。

| 选项 | 默认值 | 含义 |
| --- | --- | --- |
| `--db` | `agent.db` | SQLite 路径。使用 `:memory:` 可临时运行，退出后数据消失 |
| `--session` | 新建 | 指定已有会话 ID |
| `--trace` | 关闭 | 显示记忆召回、每次模型请求、工具执行与回合汇总 |
| `--max-steps` | 8 | 每轮模型请求总数，包含重试 |
| `--max-tools-per-step` | 5 | 单批工具请求上限 |
| `--max-tool-calls` | 15 | 整轮工具请求上限，包含执行失败的工具 |
| `--max-retries` | 2 | 整轮共享的重试次数，设为 0 可关闭 |
| `--recent-turns` | 6 | 召回的完整历史回合数，设为 0 时只使用摘要和当前回合 |
| `--context-budget` | 12000 | 序列化 messages 和 tools 的字符预算 |

## 验证多轮和会话隔离

以下步骤在 CLI 的输入提示符中执行。用 `:new <名称>` 创建并进入会话，`:sessions` 查看会话 ID，`:switch <ID>` 切换，`:quit` 退出。

| 输入 | 观察点 |
| --- | --- |
| `:new A`，然后输入“搜一下厦门周末活动，把第一项记进待办” | trace 先显示 `search`，再显示 `todo`。固定样例的第一项是“海湾周末市集” |
| 在 A 输入“刚才搜的是哪个城市？” | 检查模型能根据本会话历史回答“厦门” |
| 在 A 输入“把刚加的那条标为完成” | 检查 `todo` 更新的是上一轮创建的待办 |
| `:new B`，然后输入“列出我的待办” | 新会话 B 的列表为空 |
| 使用 `:sessions` 查出 A 的 ID，用 `:switch <ID>` 切回 A，再输入“列出我的待办” | A 中的同一条待办仍为已完成 |

退出后使用同一个数据库文件重新启动，切回 A 可以继续验证重启恢复。想单独验证计算工具时，可以输入“请用计算工具算 23 乘 17”，结果应为 `391`。

## 内置工具

| 工具 | 源码中的行为 |
| --- | --- |
| `calculator` | 接收 `operation`、`a` 和 `b`，支持加、减、乘、除。除数为零时返回工具错误 |
| `search` | 接收 `query`，从内置活动样例中匹配标题或关键词。可试“厦门周末活动”“厦门展览”和“广州活动”，结果带有 `source: mock` |
| `todo` | `add` 接收标题，`complete` 接收待办 ID，`list` 按 ID 分页，每页最多 10 条。所有操作都由 Runtime 指定会话，待办 ID 在各自会话内编号 |

也可以用两个终端分别启动，两个终端都需有模型配置并指向同一数据库。两个新会话可以各自拥有待办 #1。只有显式恢复或切换到相同 ID 才会共享历史和待办。

## 系统设计

~~~mermaid
flowchart TD
    CLI[CLI 选择会话] --> R[Runtime 创建回合]
    R --> M[MemoryManager 召回摘要与近期回合]
    M --> C[ContextBuilder 按字符预算组装消息]
    C --> L[Chat Completions 模型适配器]
    L -->|工具调用| G[检查批次额度和调用 ID]
    G --> T[注册表校验参数并执行工具]
    T --> DB[(SQLite 写入结果与 Trace)]
    DB -->|按调用 ID 回传| C
    L -->|临时错误且仍有额度| L
    L -->|回答或停止| F[记录回合状态]
    F --> S[增量更新历史摘要]
    S --> A[CLI 输出结果]
~~~

### Runtime 和工具调用

Runtime 自行实现循环。注册表将工具名称、描述和参数 Schema 放入 `tools`，请求设置 `tool_choice="auto"`。模型可以直接回答，也可以返回一批函数调用。适配器解析文本、工具调用和可选的公开 `reasoning_summary`，摘要单独入库。相互依赖的调用应分批执行，先得到搜索结果，再决定待办标题。

- 整批执行前检查单批上限、总额度和本轮重复调用 ID。超限或 ID 冲突时不执行该批。最后一次可用模型请求若仍要求工具，直接停止。
- 每个工具单独校验参数，按顺序执行。失败以结构化错误回传，允许模型修正。待办写入和对应的成功记录在同一个 SQLite 事务中提交。之后的失败不撤销之前已提交的操作。
- 同一回合中，去掉首尾空白后标题相同的新增请求默认只写入一次。重复写入收到 `duplicate_todo` 及已保存的 ID。需要多份时，可明确输入“请添加两条相同的待办，标题为买咖啡”。数量识别采用有限的中文句式，每轮独立计数。查询可以重复，连续三批工具名、参数和结果均相同时终止。
- 临时网络异常、超时及 HTTP 429、502、503、504 可重试。只重发失败的模型请求，保留已经获得的工具结果。默认退避 0.25 秒、0.5 秒，单次等待上限 2 秒。服务要求等待更久或返回无法解析的等待时间时直接停止。401 和 403 提示检查鉴权。
- 中断时保存回合状态。后续召回将已提交的待办操作整理成简短说明，避免发送缺少返回结果的工具调用。工具已成功而模型失败时，CLI 会列出已保存的操作。

### Memory 的召回时机与放置方式

| 层次 | 读取或更新时机 | 发送给模型的位置 |
| --- | --- | --- |
| 长期摘要 | 每轮开始读取，结束后增量更新 | 系统消息末尾标明仅作背景的 JSON 数据 |
| 近期对话 | 每轮开始按会话查询最近的已结束回合 | 系统消息后，按时间从早到晚排列 |
| 当前回合 | 每次模型请求前更新 | 消息末尾的用户输入、助手工具调用和对应工具结果 |

`session_memory` 按会话保存摘要和最后压缩的回合 ID，每批最多处理 32 个回合。摘要和进度一起写入，更新时检查旧进度，遇到仍在运行的回合不越过它。摘要写入失败会提示用户，保留原始对话并在后续回合重试。首次回填后，默认每轮只需召回最近 6 轮，并压缩新移出窗口的回合。

摘要最多 2400 个序列化字符，按规则保留项目名称、代号、姓名、部分偏好、成功操作及话题首尾片段。超限时先淘汰旧话题。待办的当前状态通过 `todo` 查询。每次请求先保留系统提示、工具 Schema 和当前回合，再放入能完整容纳的最近对话，剩余空间用于事实、偏好、近期摘要、操作和话题。

若当前回合自身超出预算，先尝试缩短过长的工具列表，保留首项、遗漏数量和可用的翻页游标，数据库中的原始工具结果不变。必要消息仍然过长时明确停止。

### 真实模型调用记录

用户输入“我叫小桐，项目代号是银杏。帮我查一下厦门周末活动，把第一项的原始标题记进待办。”模型先调用 `search`，收到样例结果后再调用 `todo.add`。数据库中新增了 1 条“海湾周末市集”，最终回答注明了样例来源。

以下为本次 CLI 实测日志，仅省略了工具调用 ID。耗时为单次观测值。

~~~text
[memory] session=2 turn=2 recent_turns=0 summary_chars=0
[model] step=1 context=1428/12000 duration=661ms outcome=tools
[trace] session=2 turn=2 step=1 tool=search status=ok arguments={"query":"***"} duration=0ms
[model] step=2 context=1883/12000 duration=594ms outcome=tools
[trace] session=2 turn=2 step=2 tool=todo status=ok arguments={"action":"add","title":"***"} duration=1ms
[model] step=3 context=2261/12000 duration=766ms outcome=answer
[turn] completed=True model_calls=3 retries=0 tool_calls=2 duration=2044ms
~~~

`recent_turns` 和 `summary_chars` 表示召回量，`context` 表示实际送入请求的消息及工具字符数。工具日志隐藏标题、搜索词和计算数值，失败时隐藏参数。SQLite 保存对话和工具原始内容，分享项目时请排除数据库和密钥文件。

## 测试与验收记录

2026-12-14 在 Python 3.12.6、SQLite 3.45.3 下分批执行，**已有自动化用例共 45 项，全部通过**。真实模型使用 `deepseek-flash`，通过 Chat Completions 接口调用工具。搜索使用内置样例，所有验收数据均写入独立临时或内存数据库。

| 测试组 | 结果 | 验证内容 |
| --- | --- | --- |
| 离线测试 | 37/37 通过 | CLI 启动与重启、指定会话恢复、旧库升级、500 轮历史回填、工具限额、重复写入、中断恢复、事务回滚、HTTP 重试 |
| [真实模型测试](tests/test_live_llm.py) | 8/8 通过 | 直接问候、计算、搜索后新增待办、纯对话追问、工具追问、会话隔离、除零处理、压缩后召回 |

首次在受限网络环境中调用模型时请求超时。切换到可联网环境后，问候用例复测通过，其余 7 项也全部通过。验收同时核对工具调用顺序、数据库状态和回答中的关键事实。

### 双窗口与重启实测

两个 CLI 进程同时连接同一份临时 SQLite 数据库，均未指定 `--session`。两个窗口各自创建了编号为 1 的待办。退出后分别用原会话 ID 重启，只在窗口 A 要求“把之前加的那条待办标记完成”。

| 窗口 | 自动分配的会话 ID | 待办 #1 | 重启前 | 重启并追问后 |
| --- | --- | --- | --- | --- |
| A（小桐） | 2 | 海湾周末市集 | 未完成 | 已完成 |
| B（小松） | 1 | 写周报 | 未完成 | 未完成 |

本次设置 `--recent-turns 1`。窗口 A 在首轮搜索后又问了一道算术题，使首轮移出近期对话。重启后日志显示 `recent_turns=1 summary_chars=232`，模型仍答对了姓名“小桐”、项目代号“银杏”和城市“厦门”，并完成了正确的待办。窗口 B 仅查到自己的“写周报”。SQLite 完整性检查返回 `ok`。

### 限额与错误恢复实测

- 使用 `--max-steps 1` 请求新增待办。模型请求了工具，Runtime 在执行前停止。日志记录 `model_calls=1 tool_calls=0`，数据库无新增待办。
- 请求完成不存在的待办 #999999。模型收到工具错误后调用 `todo.list` 核实状态，告知用户操作未成功。下一轮正常调用计算工具，返回 `100 ÷ 5 = 20`。

### 额外复现的两个问题

以下场景在 45 项自动化用例之外，验收时均未解决。

| 复现步骤 | 实际结果 | 原因与临时用法 |
| --- | --- | --- |
| 设置 `--recent-turns 2`，先说“项目代号是银杏”，再问“项目代号是啥”（不带问号），插入 10 轮无关对话后再问最初的代号 | 当时回答正确，压缩后摘要变成 `项目代号=啥`，模型未能恢复“银杏” | [记忆提取规则](mini_agent/memory.py) 将“啥”当成了新的事实。可改问“项目代号是什么？” |
| 在两个新会话中分别输入“请添加两条相同的待办，标题是喝水”和“麻烦帮我创建两条相同的待办，标题是喝水” | 前者写入 2 条，后者只写入 1 条。模型两次都请求了两条待办 | [数量识别规则](mini_agent/runtime.py) 未匹配“麻烦帮我”开头的句式，[去重逻辑](mini_agent/tools.py) 拦截了第二条。可使用前一种句式，或查询后在下一轮补加 |

### 复跑离线测试

在项目根目录执行。默认使用脚本模型、本机模拟 HTTP 服务和独立的临时数据库，无需密钥。

~~~powershell
python -X utf8 -B -m unittest discover -s tests -v
~~~

默认会发现 45 项用例，其中 8 项真实模型测试显示跳过，预期结果为 `OK (skipped=8)`。如果本机回环连接受限，HTTP 集成测试也可能跳过。

### 复跑真实模型测试

在已经配置模型的 PowerShell 窗口中运行。测试会向配置的服务发送合成对话，可能产生模型调用费用。每项测试使用独立内存数据库。

~~~powershell
$env:RUN_LIVE_TESTS = '1'
try {
    python -X utf8 -B -m unittest discover -s tests -p test_live_llm.py -v
} finally {
    Remove-Item Env:RUN_LIVE_TESTS -ErrorAction SilentlyContinue
}
~~~

本命令只运行 8 项真实模型用例。请确认输出中没有跳过项，缺少接口或模型名称时用例会跳过。如需一次运行全部 45 项，在上面的命令中去掉 `-p test_live_llm.py`。

## 设计取舍和限制

- 使用 Python 标准库、SQLite 事务和原生函数调用，方便本地运行和检查每一步。系统面向单用户多会话，Session ID 用于区分对话，不提供多用户权限控制。
- 字符预算便于跨模型使用，无法精确预测模型 Token 数。规则摘要有损，不能保证记住全部事实，也不能理解所有否定句、偏好或多份待办的措辞。
- 支持正常退出、模型错误和 Ctrl+C 中断。强制杀死进程可能留下 running 回合，后续增量压缩会在该位置等待。多个窗口显式共享同一 ID 时建议依次发言。
- 搜索使用固定样例，只适合演示。密钥从环境变量读取，不写入示例或代码。

## 源码入口

| 文件 | 负责 |
| --- | --- |
| [mini_agent/__main__.py](mini_agent/__main__.py) | 配置、CLI 和会话切换 |
| [mini_agent/runtime.py](mini_agent/runtime.py) | 模型与工具循环、异常收尾和调用记录 |
| [mini_agent/model.py](mini_agent/model.py) | Chat Completions 请求与响应解析 |
| [mini_agent/tools.py](mini_agent/tools.py) | 工具注册、参数校验和三个内置工具 |
| [mini_agent/memory.py](mini_agent/memory.py) | 增量摘要、操作提取和记忆召回 |
| [mini_agent/context.py](mini_agent/context.py) | 历史召回后的消息组装与压缩 |
| [mini_agent/storage.py](mini_agent/storage.py) | SQLite 表、会话数据和工具事务 |

开发中的提示和处理记录见 [AI Prompt 与问题解决记录](docs/ai-prompts.md)。
