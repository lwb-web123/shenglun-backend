# 考公申论智能备考系统 — 后端

Python 3.13 + Flask + SQLite(SQLAlchemy) + flask-cors，为大模型批改提供 RESTful API，
未配置大模型 Key 时自动降级为规则引擎评分，保证功能始终可用。

## 目录结构

```
shenglun-backend/
├── run.py                  # 启动入口
├── test_api.py             # 接口自测脚本（无需真实启服务）
├── requirements.txt
├── .env.example            # 环境变量模板，复制为 .env 后填写
├── instance/
│   └── shenglun.db         # SQLite 数据库，首次启动自动生成
├── app/
│   ├── __init__.py         # 应用工厂：建表、CORS、蓝图注册
│   ├── config.py           # 配置（密钥、DB、大模型参数）
│   ├── models.py           # User / AnswerRecord 数据模型
│   ├── questions.py        # 预设题库（6 题，覆盖五大题型）
│   ├── grader.py           # 评分：大模型批改 + 规则引擎降级
│   ├── auth.py             # 密码哈希 + Token 签发校验
│   └── routes.py           # 5 个 API 接口
└── frontend/
    └── app.js              # 前端对接脚本（fetch）
```

## 快速启动

```powershell
cd shenglun-backend

# 1. 建虚拟环境并装依赖
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 2.（可选）配置大模型。不配也能跑，会走规则引擎降级评分
copy .env.example .env
# 编辑 .env，填入 DEEPSEEK_API_KEY=sk-xxxx

# 3. 启动
python run.py
```

> **加速提示**：直连 PyPI 官方源在国内经常卡在 `Downloading` 几分钟不动，
> 务必加 `-i https://pypi.tuna.tsinghua.edu.cn/simple`（清华源，实测秒装）。
> 想一劳永逸可设全局：
> `pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple`
>
> 若 `Activate.ps1` 报「禁止运行脚本」，先执行一次
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`，
> 或直接用 `.\.venv\Scripts\python.exe run.py` 跳过激活。

看到 `Running on http://127.0.0.1:5000` 即启动成功。首次启动会自动建表，无需手动迁移。

验证：浏览器打开 http://127.0.0.1:5000/api/health

两个测试脚本：
- `python test_api.py` — 接口自测（走 Flask test_client，**不需要**先启动服务）
- `python test_e2e.py` — 端到端验证（真实 HTTP 请求，**需要**先 `python run.py` 启动服务；含 CORS 预检、鉴权拦截、评分区分度对照、数据隔离共 36 项断言）

## API 一览

| 方法 | 路径 | 鉴权 | 说明 |
|---|---|---|---|
| GET | `/api/health` | 否 | 探活，返回 `llm_enabled` 标识当前用哪条评分链路 |
| POST | `/api/register` | 否 | 注册，返回 token |
| POST | `/api/login` | 否 | 登录，返回 token |
| GET | `/api/daily-task` | 否 | 随机推送一道练习题（登录态下自动排除最近做过的题） |
| POST | `/api/submit-answer` | 是 | 提交答案 → 批改 → 落库 → 返回分数与点评 |
| GET | `/api/history` | 是 | 历史记录 + 均分 + 分题型统计 |

鉴权方式：请求头 `Authorization: Bearer <token>`（也兼容请求体里的 `token` 字段，方便演示）。

### 请求 / 响应示例

**POST /api/register**
```json
{ "username": "zhangsan", "password": "test123456" }
```
```json
{ "ok": true, "token": "eyJ1aWQiOjF9.xxxx", "user": { "id": 1, "username": "zhangsan", "created_at": "2026-10-26 23:10:00" } }
```

**GET /api/daily-task**
```json
{
  "ok": true,
  "question": {
    "id": "Q001",
    "type": "归纳概括",
    "title": "概括S市推进老旧小区改造的主要做法",
    "material": "给定资料：S市在推进老旧小区改造中……",
    "prompt": "根据给定资料，概括S市在推进老旧小区改造中的主要做法。\n要求：全面、准确、条理清晰，不超过200字。（15分）",
    "max_score": 15,
    "word_limit": 200
  }
}
```

**POST /api/submit-answer**
```json
{ "question_id": "Q001", "answer": "一、先征询居民意见……" }
```
```json
{
  "ok": true,
  "score": 12.4,
  "max_score": 15,
  "grade": "二档",
  "comment": "【规则引擎评分 · 二档】要点基本齐全……\n改进建议：\n- ……",
  "engine": "rule",
  "detail": { "hit": ["征询居民意见", "专项资金"], "missed": ["停车位"], "coverage": 0.889 },
  "record": { "id": 1, "question_id": "Q001", "...": "…" }
}
```

**GET /api/history?limit=10&question_type=归纳概括**
```json
{
  "ok": true,
  "total": 5,
  "avg_score": 11.8,
  "type_stats": [
    { "question_type": "归纳概括", "count": 3, "avg_score": 12.1, "max_score": 15, "avg_ratio": 0.807 }
  ],
  "records": [ { "id": 5, "score": 12.4, "grade": "二档", "engine": "rule", "submitted_at": "2026-10-26 23:12:40" } ]
}
```

## 评分逻辑说明（答辩重点）

`app/grader.py` 的 `grade_answer()` 是统一入口，先试大模型，失败或未配置则降级。

**链路一：大模型批改（engine = "llm"）**
- DeepSeek 走 OpenAI 兼容协议 `POST /chat/completions`
- System Prompt 固定「五档定档制 + 逐点计分」角色，要求只输出 JSON
- 把题干、材料、满分、字数限制、采分点一并传入，减少模型漂移；应用文题额外传入格式要素清单
- `temperature=0.2` + `response_format={"type":"json_object"}` 保证稳定可解析
- 返回内容做容错解析（模型偶尔会裹 ```json 代码块），并夹取到 `[0, max_score]`

**链路二：规则引擎降级（engine = "rule"）**

普通题（归纳概括 / 综合分析 / 提出对策 / 申发论述）：

| 维度 | 权重 | 计算方式 |
|---|---|---|
| 采分点覆盖率 | 60% | 命中数/总采分点，支持拆词片段的同义容错匹配 |
| 结构条理性 | 20% | 检测「一、」「1.」「首先/其次」等分条标记数量 |
| 字数达标度 | 20% | 超限扣分；低于要求 40% 扣分 |

应用文题（贯彻执行，题目带 `format_checks`）额外引入格式维度，对应「⑤ 格式不当」失分模式：

| 维度 | 权重 | 计算方式 |
|---|---|---|
| 采分点覆盖率 | 50% | 同上 |
| 格式要素 | 25% | 正则检查标题/称呼/正文分条/结尾呼吁/落款单位/落款日期 |
| 结构条理性 | 10% | 同上 |
| 字数达标度 | 15% | 字数是「上限」约束且格式另占篇幅，下限放宽到 25% |

加权得分率映射五档：≥85% 一档、70-85% 二档、55-70% 三档、35-55% 四档、<35% 五档。

降级触发条件：未配置 `DEEPSEEK_API_KEY`、网络异常、超时、鉴权失败、返回内容无法解析为 JSON。

**已验证的评分区分度**（`test_e2e.py` 对照断言）：同一题下，覆盖采分点的高质量答案得一档（Q004 得分率 98%），离题答案得五档（0.9 分）；应用文题缺格式时得分从 19.5 跌至 0.9。

> ⚠️ 设计注意：应用文的采分点**不要**写成「标题」「落款」这类抽象要素名——用户答案里不会出现这些字面词，规则引擎必然零命中。内容采分点写可提取的具体要点，格式要素放进 `format_checks` 用正则判定。

## 前端对接

`frontend/app.js` 已写好完整 fetch 逻辑，替换原页面的预设对话：

1. 打开 `申论备考管家.html`，删除 `/* SECTION: demo-chat */` 整段（`var demos = {...}` 到 `playDemo('daily');`）。
2. 在 `</body>` 前加：
   ```html
   <script src="app.js"></script>
   ```
   （把 `app.js` 放到 HTML 同目录，或改成实际路径）
3. 浏览器打开 HTML 即可，脚本会自动探活、自动登录演示账号、动态注入作答输入框。

按钮映射：「今天练什么」→ 取题；「弱项分析」/「我的作答记录」→ 历史统计；
「申论热点」「冲刺计划」暂为占位提示，后端补上对应接口后在 `actionMap` 里换成真实请求即可。

## 扩充建议

- **加题**：往 `app/questions.py` 的 `QUESTIONS` 追加同结构字典即可，无需改其他代码。
- **上生产**：把 Token 换成 flask-login 服务端 Session 或 JWT；`.env` 中的 `SECRET_KEY` 必须改掉；`app.run()` 换成 gunicorn/waitress。
- **补接口**：热点话题、冲刺计划按 `/api/daily-task` 的写法在 `routes.py` 里加，前端 `actionMap` 同步替换。
