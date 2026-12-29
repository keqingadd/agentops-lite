# AgentOps-lite

[![CI](https://github.com/keqingadd/agentops-lite/actions/workflows/ci.yml/badge.svg)](https://github.com/keqingadd/agentops-lite/actions/workflows/ci.yml)
![tests](https://img.shields.io/badge/pytest-35%20passed-brightgreen)
![python](https://img.shields.io/badge/python-3.12-blue)
![tools](https://img.shields.io/badge/tools-4-informational)

一个**手写的多工具 Agent 运行时 + 全链路 trace + 可复现评测台**。不套 LangChain/AutoGen，
plan → act → observe 循环、工具契约校验、失败回灌、步数/预算/超时护栏都在本仓库里，
可以用 200 行读完整条决策链路，也可以被 40 条任务集量化。

四个工具接的都是**真实服务**，不是 mock：

| 工具 | 背后是什么 | 典型问题 |
|---|---|---|
| `policy_search` | 校园政策 RAG 服务（FastAPI，60 个切片） | 国家助学金平均资助标准是多少 |
| `metrics_query` | 电力负荷数据服务（SQLite + 鉴权 + 限流） | 2020 年最大负荷是多少、哪一天 |
| `defect_check` | MVTec 缺陷检测（PatchCore-lite + INT8 ONNX） | 这张瓶口图有没有缺陷 |
| `web_fetch` | 网页抓取（禁私网/本地地址） | 这个页面讲了什么 |

## 1. 为什么要自己写

| 方案 | 上手成本 | 可观测 | 可评测 | 适合 |
|---|---|---|---|---|
| LangChain AgentExecutor | 低 | 黑盒（回调要自己接） | 要另搭 | 快速出 demo |
| AutoGen / CrewAI | 低 | 多智能体，链路更长 | 要另搭 | 多角色协作 |
| **本项目（自研 ~1.5k 行）** | 中 | 每步 span 落 json，可回放 | 内置 40 条任务集 + 两个 planner 对比 | 面试能讲清每一步为什么这么设计 |

自研的代价是要自己处理工具契约、重试、预算、错误回灌；收益是每个决策点都能拿出代码和 trace。

## 2. 架构

```text
                    ┌──────────────────────────────┐
   POST /agent/chat │  agentops/api.py (FastAPI)   │
   ────────────────▶│  会话记忆 / trace 落盘 / 健康检查 │
                    └──────────────┬───────────────┘
                                   ▼
                    ┌──────────────────────────────┐
                    │  agent/loop.py               │
                    │  plan → act → observe        │
                    │  护栏：步数 6 / 工具 8 / 60k tok │
                    │        / 120s / 重复调用提示   │
                    └──────┬───────────────┬───────┘
                           ▼               ▼
              ┌─────────────────┐  ┌─────────────────┐
              │ llm.py (OpenAI  │  │ tools/registry  │
              │ 兼容 / 重试/错误 │  │ JSON Schema 校验 │
              └─────────────────┘  └───┬───┬───┬───┬─┘
                                       ▼   ▼   ▼   ▼
                              policy metrics vision web
                                RAG   数据服务 MVTec 抓网页
```

一次请求的 trace 是树：`run` 下面是若干 `llm` 与 `tool` span，每个 span 都有耗时、参数、错误码。

## 3. 一条命令跑起来

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                               # 填 LLM_API_KEY、AGENTOPS_API_TOKEN；工具地址按需改

# 1) HTTP 服务（不填 key 也能起，只是不能跑 LLM planner）
uvicorn agentops.api:app --host 127.0.0.1 --port 8000
curl -s -H "Authorization: Bearer $AGENTOPS_API_TOKEN" localhost:8000/tools | python -m json.tool

# 2) 评测（规则规划器不调 LLM；工具后端没起时会如实得到 TOOL_UNAVAILABLE）
python -m agentops.eval --planner rule

# 3) 界面：对话 / 评测对比 / trace 回放
streamlit run app/streamlit_app.py
```

跑 LLM planner 的评测需要两个依赖服务在跑（见第 6 节），否则工具会返回 `TOOL_UNAVAILABLE`，
评测结果会诚实地掉下来——不会假装成功。

除 `/health` 外的接口都要求 `Authorization: Bearer <AGENTOPS_API_TOKEN>`；未配置该变量时进程启动生成一次性随机令牌。
会话轮次存 SQLite（`AGENTOPS_STATE_DB`，默认 `data/sessions.sqlite`），重启或多进程共享同一文件都能读回。

## 4. 工具契约

工具声明是 pydantic 模型，`model_json_schema()` 直接喂给模型；校验失败把字段级错误**回灌**给模型自修。

| 工具 | 关键参数 | 错误码 | 是否只读 |
|---|---|---|---|
| policy_search | question 1~500、top_k 1~10 | TOOL_UNAVAILABLE / INDEX_NOT_READY / TOOL_HTTP_ERROR | 是 |
| metrics_query | action=summary\|daily\|peaks、start/end=YYYY-MM-DD、limit 1~100 | TOOL_AUTH / TOOL_UNAVAILABLE / TOOL_HTTP_ERROR | 是 |
| defect_check | image_path（必须落在白名单目录内）、category | PATH_FORBIDDEN / FILE_NOT_FOUND / TOOL_UNAVAILABLE | 是 |
| web_fetch | url（http/https，禁 localhost/私网）、max_chars 200~4000 | FORBIDDEN_URL / TOOL_UNAVAILABLE / TOOL_HTTP_ERROR | 是 |

统一的错误信封：`{"code": "...", "message": "...", "details": {...}}`，运行时会把它作为 tool 消息回灌，
并统计同一工具同一错误码的次数，连续两次就注入「不要再重试」的 system 提示。

## 5. 运行时护栏

| 护栏 | 实现 | 为什么需要 |
|---|---|---|
| 步数上限 | `max_steps=6` | 防止模型无限调工具 |
| 工具调用上限 | `max_tool_calls=8` | 单步可以并行调多个工具，按调用数计 |
| token 预算 | `max_tokens=60000` | 上下文成本可控 |
| 墙钟超时 | `deadline_s=120` | 对外接口不能被一个请求拖死 |
| 重复调用提示 | 同工具同参数第二次出现时注入 system 提示 | 实测有模型会原样重试同一问法，白烧 20k token |
| 失败两次换思路 | 同工具同错误码 ≥2 次注入提示 | 服务挂了时不要死磕 |
| 强制收尾 | 触顶后用 `tools=None` 让模型基于已有结果作答 | 宁可给半份答案，也不要 500 |

## 6. 依赖服务（评测里三个工具的真实后端）

```bash
# 政策 RAG（端口 8010）
cd "C:/Users/Ke'Q'ing/Desktop/项目_06_RAG知识库问答/代码" && uvicorn api.main:app --host 127.0.0.1 --port 8010

# 数据服务（端口 8011，需要 X-API-Key）
cd ../data-service && PORT=8011 API_KEYS=dev-key ETL_ENABLED=0 python -m app.main

# 缺陷检测：不需要服务，装好 onnxruntime，把 .env 的 VISION_* 指向 mvtec-defect-detection
```

`.env` 里对应 `POLICY_URL` / `METRICS_URL` / `METRICS_API_KEY` / `VISION_REPO` / `VISION_MODELS` / `VISION_DATA_ROOT`。
服务没起时，工具返回结构化错误，Agent 会明确说「拿不到」，而不是编一个数字。

## 7. 可观测：一步一个 span

```json
{
  "goal": "2020年的最大负荷是多少？顺便告诉我国家助学金平均资助标准。",
  "spans": [
    {"kind": "run", "name": "agent.run", "status": "ok"},
    {"kind": "llm", "name": "chat#1", "attrs": {"tokens": 2100, "tool_calls": ["metrics_query", "policy_search"]}},
    {"kind": "tool", "name": "metrics_query", "attrs": {"args": {"action": "peaks", "start": "2020-01-01", "end": "2020-12-31"}, "latency_ms": 21.4}},
    {"kind": "tool", "name": "policy_search", "attrs": {"args": {"question": "国家助学金平均资助标准"}, "latency_ms": 18.9}},
    {"kind": "llm", "name": "chat#2", "attrs": {"tokens": 2502}}
  ]
}
```

`GET /traces/{id}` 取回，`app/streamlit_app.py` 的「Trace 回放」页可以按 span 看耗时。
完整样例见 [docs/trace样例.json](docs/trace样例.json)。

## 8. 评测：规则基线 vs LLM planner

同一套 40 条任务（policy 10 / metrics 10 / vision 8 / web 2 / multi 6 / reason 4），
判定是**机械的**：工具集合完全一致 + 关键数字/关键词出现在回答里，不请 LLM 当裁判。

| planner | 成功率 | 平均步数 | 平均 token | p50 | p95 |
|---|---|---|---|---|---|
| rule（关键词+日期抽取） | 34/40 = **85.0%** | 0.95 | 0 | 35 ms | 371 ms |
| llm（mimo-v2.6-flash） | 40/40 = **100%** | 2.02 | 3182 | 9.56 s | 17.39 s |

规则 planner 便宜 300 倍，但栽在四类「reason」题上（比较两年、算季度、推星期几）和口语化提问；
LLM planner 全过，代价是每题约 3.2k token、端到端 9.6 秒。

**这个 100% 不代表泛化能力**：任务集是围绕四个工具的真实返回设计的，判定只看关键词与工具集合，
不看推理链是否严谨。它的价值是给出一个可复现的对照基线，以及失败模式的证据。
详见 [docs/评测报告.md](docs/评测报告.md)。

## 9. 容器与 CI

```bash
docker compose up -d --build     # 镜像 agentops-lite:local，容器 8000
curl -s localhost:8000/health
```

GitHub Actions 三个 job：`lint`（ruff）、`tests`（pytest + 覆盖率门槛 60% + HTML 报告产物）、`container`（build → 不带令牌断言 /tools 返回 401 → 带令牌断言 /health 与 /tools）。
容器里只断言 `policy_search` / `metrics_query` / `web_fetch`：`defect_check` 需要本地 MVTec 仓库与 ONNX 模型，
没配 `VISION_*` 时注册表不挂这个工具（而不是挂一个永远失败的工具）。

## 10. 目录

```text
agentops/
  api.py            FastAPI：/health /tools /agent/chat /traces/{id} + Bearer 鉴权
  sessions.py       会话持久化（SQLite，按 session_id 存轮次）
  llm.py            OpenAI 兼容客户端（重试、错误分类、剥代码围栏）
  trace.py          span 树 + 落盘
  agent/loop.py     主循环与护栏
  agent/rule.py     规则基线（ablation 用）
  agent/memory.py   会话记忆（8 轮）
  tools/            base（契约/注册表）、policy、metrics、vision、web
  eval/             任务集加载、机械判定、报告渲染、CLI（支持 --resume 续跑）
app/streamlit_app.py  对话 / 评测对比 / trace 回放
data/eval/tasks.jsonl 40 条任务
docs/               设计说明、评测报告、trace 样例、简历稿
tests/              35 条：工具契约、循环出口、规则规划、判定、API（含鉴权与重启续聊）
```

## 11. 简历三行 + 追问卡

见 [docs/简历三行版.md](docs/简历三行版.md)。

## 12. 已知局限

- 评测任务集是我按工具能力手工造的，LLM 100% 说明「这套题它会做」，不说明开放域泛化。
- 判定关键词匹配，回答里数字对但引用错来源也能过；引用一致性没有自动检查。
- 会话存单文件 SQLite，单机重启可续聊；多副本同时写同一文件靠文件锁，高并发要换 Postgres/Redis。
- 鉴权是单一静态 Bearer 令牌，没有用户体系、限流和审计；/traces/{id} 知道 trace_id 即可读。
- 没有接 Prometheus/告警，只有 /health 与 trace json。
- 规则 planner 只是基线，不追求效果；它的 85% 里有很多题是关键词恰好命中。
- trace 落本地 json，没有接 OpenTelemetry；量大时要换采样与后端。
- 只跑过小米 MiMo（OpenAI 兼容协议）一个模型，换模型需要重跑评测。

## 13. 复现本文所有数字

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q                       # 35 passed
python -m agentops.eval --planner rule          # 34/40
python -m agentops.eval --planner llm           # 40/40（需 .env 的 key 与三个服务）
```
