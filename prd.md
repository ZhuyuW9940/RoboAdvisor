# PRD: RoboAdvisor Gradio Frontend

## 0. 文档说明

本文档是 RoboAdvisor Multi-Agent System 前端交互层的产品需求文档。
目标读者是负责实现 Gradio UI 的开发者（含 AI 编程助手）。
文档不涉及后端 Agent 逻辑的改动，仅定义"前端需要什么、长什么样、数据怎么流"。

---

## 1. 产品概述

### 1.1 一句话描述

一个基于 Gradio 的 Web 应用，让用户通过对话式交互完成投资画像采集，随后自动生成含三套投资方案对比的专业财富管理报告。请注意虽然该文档是中文，但生成的前端交互页面必须全部是英文形式。

### 1.2 核心用户场景

一位对投资有基本认知但缺乏专业配置能力的个人投资者，打开网页后：

1. 与 AI 顾问进行 5-8 轮自然对话，描述自己的财务目标和风险偏好
2. 系统自动将对话结论传递给后台投研团队（Agent 2-4）
3. 约 60-90 秒后，用户收到一份专业的投资方案报告，包含三套方案对比、图表、压力测试和个性化建议
4. 用户可在报告页面切换查看不同模块的细节

### 1.3 技术栈约束

| 层级 | 技术 |
|------|------|
| 前端框架 | Gradio（Python，单文件 `app.py`） |
| 后端 Agent 框架 | CrewAI + LiteLLM（已实现） |
| LLM | Gemini 2.5 Flash（通过 `GOOGLE_API_KEY`） |
| 数据校验 | Pydantic v2 |
| 图表 | Matplotlib |

---

## 2. 信息架构与页面结构

应用采用 **两阶段、双 Tab** 布局，对应系统的两个核心阶段。

```
App
├── Tab 1: 💬 Investment Consultation（Phase 1 — 对话采集）
│   ├── Chatbot 组件（主区域）
│   ├── Slot 进度指示器（侧边栏或 Chatbot 上方）
│   └── "Generate My Plan" 按钮（5 slot 全部完成后激活）
│
└── Tab 2: 📊 Your Investment Plan（Phase 2 — 报告展示）
    ├── Sub-section A: Profile Summary（客户画像确认）
    ├── Sub-section B: Portfolio Comparison（三方案对比表 + 图表）
    ├── Sub-section C: Recommended Holdings（推荐方案持仓明细）
    ├── Sub-section D: Projections & Stress Test（模拟与压力测试）
    └── Sub-section E: Advisor Recommendation（个性化建议叙述）
```

> **Sub-section 的实现方式**: 优先用 `gr.Tab`（子 Tab）实现，备选 `gr.Accordion`。
> 不要用单个 Markdown 组件一次性渲染所有内容——可读性差且无法分模块交互。

---

## 3. 页面详细设计

### 3.1 Tab 1: Investment Consultation

#### 3.1.1 组件清单

| 组件 | Gradio 类型 | 说明 |
|------|-------------|------|
| Chatbot | `gr.Chatbot` | 多轮对话区域，`type="messages"` |
| 用户输入框 | `gr.Textbox` | placeholder: "Type your message here..." |
| 发送按钮 | `gr.Button` | "Send"，绑定 Enter 键 |
| Slot 进度条 | `gr.HTML` 或 5 × `gr.Checkbox`（只读） | 显示 5 个 slot 的采集状态 |
| Generate 按钮 | `gr.Button` | "Generate My Plan"，初始 `interactive=False`（灰色），5 slot 全部 ✅ 后激活 |

#### 3.1.2 交互流程

```
用户打开页面
  → Chatbot 自动显示 Agent 1 的 Opening Message
  → 用户输入消息 → 点击 Send / 按 Enter
  → 调用 respond() 函数
  → 返回: (agent_reply, updated_chat_history, slot_status_dict)
  → 更新 Chatbot + Slot 进度条
  → 如果 5 slot 全部收集完毕:
      → Chatbot 显示 "Great! Your profile is complete. Click 'Generate My Plan' to continue."
      → "Generate My Plan" 按钮变为 interactive=True（高亮可点击）
  → 用户点击 "Generate My Plan"
      → 触发 run_pipeline() 函数
      → 界面显示 loading 状态（见 3.1.4）
      → Pipeline 完成后自动切换到 Tab 2
```

#### 3.1.3 Slot 进度指示器设计

以 HTML 渲染 5 个状态项，每项格式：

```
✅ Time Horizon: 20 years          （已收集 — 绿色）
⬜ Risk Tolerance                   （未收集 — 灰色）
```

数据来源：`_parse_slots()` 函数返回的 `dict[str, str | None]`。

#### 3.1.4 Loading / Pipeline 执行状态

用户点击 "Generate My Plan" 后，需要等待 60-90 秒。此期间：

- "Generate My Plan" 按钮变为 `interactive=False`，文字改为 "Generating..."
- Chatbot 区域（或 Tab 2 区域）用 `gr.Info()` 或内嵌 HTML 显示进度提示，分三步：
  1. "🔍 Designing portfolio strategies..."（Agent 2 阶段）
  2. "📊 Running quantitative simulations..."（Agent 3 阶段）
  3. "✍️ Writing your personalized report..."（Agent 4 阶段）
- 如果无法做到实时三步切换（CrewAI `kickoff()` 是阻塞调用），则显示一个统一的 loading 动画 + 文字 "Our investment team is analyzing your profile. This usually takes about 1 minute."

> **实现建议**: 用 `threading.Thread` 在后台跑 `backoffice_crew.kickoff()`，主线程通过 `gr.Progress()` 或轮询更新 UI。如果复杂度过高，可先实现简单的同步 blocking + loading text，后续迭代优化。

---

### 3.2 Tab 2: Your Investment Plan

此 Tab 在 Pipeline 未完成前为空白或显示占位文字 "Complete your consultation first"。
Pipeline 完成后，所有 Sub-section 同时填充数据。

#### 3.2.1 Sub-section A: Profile Summary

**目的**: 让用户确认系统理解的信息是否正确。

| 组件 | Gradio 类型 | 数据来源 |
|------|-------------|----------|
| 画像卡片 | `gr.HTML` 或 `gr.Dataframe` | `ClientProfile` 对象 |

展示内容（卡片式排版）：

```
🎯 Goal:          Retirement
💰 Initial:       $50,000
📈 Monthly:       $800 / month
⏳ Horizon:       20 years
🏦 Target:        $1,500,000
⚖️ Risk Profile:  Moderate — would hold but monitor during a 20% drop
💧 Liquidity:     No significant withdrawal needed in next 3 years
```

上方 4 项来自 `ClientProfile`（结构化数值），下方 3 项来自 `client_profile_summary`（Agent 1 原文）。

#### 3.2.2 Sub-section B: Portfolio Comparison

**目的**: 三套方案一目了然的对比，是报告的核心决策页。

| 组件 | Gradio 类型 | 数据来源 |
|------|-------------|----------|
| 对比表格 | `gr.Dataframe` | Agent 3 tool 输出，经解析 |
| 柱状图 | `gr.Plot` (Plotly) | 同上 |

**表格结构**（3 行 × 5 列）：

| Metric | 🛡️ Conservative | ⭐ Recommended | 🚀 Aggressive |
|--------|-----------------|----------------|---------------|
| Expected Annual Return | X.X% | X.X% | X.X% |
| Annual Volatility | X.X% | X.X% | X.X% |
| Sharpe Ratio | X.XX | X.XX | X.XX |
| Goal Achievement Prob. | XX% | XX% | XX% |

**图表**: 一张 Grouped Bar Chart，X 轴为 Metric，三种颜色分别代表三套方案。
颜色建议：Conservative=#4A90D9（蓝）, Recommended=#2ECC71（绿）, Aggressive=#E74C3C（红）。

#### 3.2.3 Sub-section C: Recommended Holdings

**目的**: 展示推荐方案的具体持仓。

| 组件 | Gradio 类型 | 数据来源 |
|------|-------------|----------|
| 饼图 | `gr.Plot` (Plotly) | Agent 3 tool 输出中推荐方案的 weights |
| 持仓表格 | `gr.Dataframe` | 同上 |

**持仓表格结构**：

| Ticker | Weight |
|--------|--------|
| AAPL | 20.0% |
| MSFT | 15.3% |
| ... | ... |

> **数据来源说明**: `quant_engine.optimize_portfolio()` 返回 `weights` 为 `pd.Series`，index 为 TICKER（如 "AAPL"），value 为 float 权重。数据中 **没有** Asset Name 和 Asset Class 字段。如需展示资产名称或分类，需额外维护一张 ticker → name/class 的映射表（优先级低，V1 仅展示 Ticker + Weight 即可）。

**饼图**: Plotly `px.pie`，展示权重 > 1% 的 Top 10 持仓（与 `quant_tools.py` 中 `r["weights"][r["weights"] > 0.01].head(10)` 的筛选逻辑一致），其余合并为 "Others"。

#### 3.2.4 Sub-section D: Projections & Stress Test

**目的**: 量化未来表现和不同情境下的目标达成概率变化。

| 组件 | Gradio 类型 | 数据来源 |
|------|-------------|----------|
| 终端财富分布 | `gr.Plot` (Plotly) | `terminal_wealth_percentiles`（P5/P50/P95） |
| 情景分析表格 | `gr.Dataframe` | `scenario_probabilities` |

**终端财富分布图**: 三组 Grouped Bar，每组三根柱子（Conservative / Recommended / Aggressive），分别展示 P5（悲观）、P50（中位）、P95（乐观）三个分位数的终端财富值。加一条水平虚线标记 `goal_amount`。

> **关于时间序列**: `mc_goal_prob_bootstrap()` 的 Monte Carlo 模拟 **不保存逐年财富路径**，仅保存终端财富分布（`terminal_wealth`: 5000 个 float 的 numpy array）。因此 **无法绘制逐年财富增长曲线**。如果未来需要此图表，需修改 `quant_engine.py` 在 bootstrap 循环中记录每年的 W 值——这属于后端改动，不在本 PRD 范围内。

**情景分析表格**（4 行 × 4 列）：

| Scenario | 🛡️ Conservative | ⭐ Recommended | 🚀 Aggressive |
|----------|-----------------|----------------|---------------|
| Market Drop 20% | XX.X% | XX.X% | XX.X% |
| Delay Retirement 5 Years | XX.X% | XX.X% | XX.X% |
| Monthly Contribution −$200 | XX.X% | XX.X% | XX.X% |
| Monthly Contribution +$200 | XX.X% | XX.X% | XX.X% |

> **重要**: 表格中的数值是 **目标达成概率**（probability of reaching goal），不是收益率或回撤幅度。每个单元格展示的是"在该情景下，该方案达成目标金额的概率"。数据来自 `scenario_probabilities` 字典，包含 4 个 key：`market_drop_20pct`、`delay_5_years`、`monthly_minus_200`、`monthly_plus_200`。
>
> 这些情景 **不是** 历史事件重现（如 2008 金融危机），而是参数化的 what-if 模拟：市场下跌 20% 是通过对初始财富施加 −20% shock 实现的，延迟退休是增加 5 年投资期限，贡献变化是调整月供金额。

#### 3.2.5 Sub-section E: Advisor Recommendation

**目的**: 给出最终的个性化建议叙述。

| 组件 | Gradio 类型 | 数据来源 |
|------|-------------|----------|
| 推荐叙述 | `gr.Markdown` | Agent 4 报告中的个性化建议段落 |

这一部分直接渲染 Agent 4 输出的 Markdown 文本中"Personalised Recommendation"和"Trade-off Narrative"段落。

---

## 4. 数据契约与接口规范

### 4.1 需要重构的接口

当前 `RoboAdvisorChat.run_chat_loop()` 是一个阻塞式 `while True` + `input()` 循环，无法直接用于 Gradio。需要重构为以下函数签名：

```python
class RoboAdvisorChat:
    def respond(
        self,
        user_message: str,
        chat_history: list[dict]  # Gradio messages 格式
    ) -> tuple[str, list[dict], dict[str, str | None], bool]:
        """
        处理单轮对话。

        Returns:
            agent_reply:  str               — Agent 1 的回复文本（仅 question 部分，不含 SLOTS_STATUS）
            chat_history: list[dict]        — 更新后的 Gradio 对话历史
            slot_status:  dict[str, str|None] — 5 个 slot 的当前状态
            is_complete:  bool              — 是否所有 slot 都已收集完毕
        """
```

> **关键**: 内部 `self.messages`（LLM 完整上下文）与 Gradio 的 `chat_history`（展示用）是两个独立列表。`self.messages` 包含 system prompt 和 SLOTS_STATUS 等内部信息，`chat_history` 只包含用户可见的 question/answer。

### 4.2 现有接口（无需修改，直接调用）

| 函数/类 | 位置 | 输入 | 输出 | 说明 |
|---------|------|------|------|------|
| `parse_client_profile(summary_text)` | `main.py` | `str` | `ClientProfile` | Phase 1 → Phase 2 的桥梁 |
| `ClientProfile` | `main.py` | — | Pydantic Model | `.initial_wealth`, `.monthly_contribution`, `.horizon_years`, `.goal_amount` |
| `QuantConstraints` | `main.py` | — | Pydantic Model | 8 个字段，Agent 2 输出 |
| `backoffice_crew.kickoff()` | 在 `main.py` 中组装 | — | CrewAI `CrewOutput` | 最终报告文本，需 `.raw` 或 `str()` 获取文本 |
| `_parse_slots(response)` | `client_profiler.py` | `str` | `dict[str, str\|None]` | 解析 SLOTS_STATUS 块 |
| `_extract_question(response)` | `client_profiler.py` | `str` | `str` | 从 LLM 原始响应中提取 question |

### 4.3 Tool 输出架构分析（关键）

理解数据如何在系统中流动，是前端正确展示的前提。以下是当前架构的数据流：

```
quant_engine.compute_frontier_portfolios()
  → 返回 list[dict]，每个 dict 包含:
      label, risk_aversion, cap,
      weights (pd.Series),
      stats (dict: ret, vol, sharpe),
      goal_probability (float),
      terminal_wealth_percentiles (dict: p5, p50, p95),
      scenario_probabilities (dict: 4 个 key)
         ↓
quant_tools.run_optimization()   ← CrewAI @tool 装饰器
  → 将上述结构化数据格式化为 纯文本字符串 返回
  → 结构化数据在此步丢失
         ↓
Agent 3 (CrewAI Task)  → 拿到的是文本
         ↓
Agent 4 (CrewAI Task)  → 基于文本写 Markdown 报告
         ↓
backoffice_crew.kickoff() → 返回 Agent 4 的 Markdown 文本
```

**核心问题**: `run_optimization` tool 内部调用 `compute_frontier_portfolios()` 拿到了完整的结构化数据，但 `@tool` 装饰器要求返回 `str`，因此结构化数据被格式化为文本后丢失。前端拿到的 `kickoff()` 结果是两层 LLM 改写后的文本，数字可能被四舍五入或篡改。

**V1 方案（当前 Demo 阶段）**: 从 Agent 4 的 Markdown 报告文本中正则提取数值填充表格和图表。不精确但能跑通。

**V2 方案（后续优化，解决 Data Accuracy）**: 绕过 CrewAI 的 tool 层，在 `app.py` 中直接调用 `quant_engine.compute_frontier_portfolios()` 获取结构化数据用于前端展示。Agent 4 的文本仅用于叙述性段落。此方案需要两步修改：

1. 在 `run_backoffice_pipeline()` 中，除了跑 Crew pipeline，额外直接调用 `compute_frontier_portfolios()` 获取结构化结果
2. Adapter 层从结构化结果中提取数值，不再依赖 Markdown 解析

> **给开发者的建议**: V1 先用 Markdown 正则解析跑通页面。V2 的改动范围完全在 adapter 层内，不影响任何前端 UI 组件代码。

### 4.4 `compute_frontier_portfolios()` 返回值完整结构

当 V2 方案实施时，前端将直接使用以下结构化数据。此处完整记录供参考：

```python
# compute_frontier_portfolios() 返回: list[dict]，长度为 3
# 每个 dict 的结构如下：

{
    "label":           str,          # "Conservative" / "Recommended Portfolio" / "Aggressive"
    "risk_aversion":   float,        # lambda 参数，如 7.0
    "cap":             float,        # 权重上限，如 0.15

    "weights":         pd.Series,    # index=TICKER, values=float weights
                                     # 已按权重降序排列
                                     # 例: {"AAPL": 0.20, "MSFT": 0.153, ..., "XOM": 0.001}

    "stats": {
        "ret":         float,        # 年化预期收益率，如 0.0672 (=6.72%)
        "vol":         float,        # 年化波动率，如 0.1485 (=14.85%)
        "sharpe":      float,        # 夏普比率，如 0.32
    },

    "goal_probability":              float,  # 目标达成概率，如 0.623 (=62.3%)

    "terminal_wealth_percentiles": {
        "p5":          float,        # 第 5 百分位终端财富，如 285000.0
        "p50":         float,        # 中位数终端财富，如 890000.0
        "p95":         float,        # 第 95 百分位终端财富，如 2450000.0
    },

    "scenario_probabilities": {
        "market_drop_20pct":  float,  # 初始财富 -20% shock 后的目标达成概率
        "delay_5_years":      float,  # 延长 5 年投资期限后的目标达成概率
        "monthly_minus_200":  float,  # 月供减少 $200 后的目标达成概率
        "monthly_plus_200":   float,  # 月供增加 $200 后的目标达成概率
    },
}
```

### 4.5 V1 Markdown 文本解析策略

在 V1 阶段，需要从两个层级的文本中提取数据：

**层级 1: Agent 3 tool 输出的格式化文本**（`run_optimization` 返回的字符串）

此文本格式相对固定（由 `quant_tools.py` 中的 f-string 模板生成），结构如下：

```
── {label} (λ={risk_aversion}, cap={cap}) ──
  Top Holdings:
  AAPL: 20.0% | MSFT: 15.3% | ...
  Performance (annualized):
    Expected Return : 6.72%
    Volatility      : 14.85%
    Sharpe Ratio    : 0.32
  Goal Simulation ($1,500,000 over 25 yrs):
    Base probability: 62.3%
    Terminal wealth — P5: $285,000 | P50: $890,000 | P95: $2,450,000
  Stress Scenarios:
    Market drop 20% : 58.1%
    Delay 5 years   : 78.4%
    Monthly -$200   : 45.2%
    Monthly +$200   : 71.8%
```

这段文本的格式是代码硬编码的，比 Agent 4 的 Markdown 稳定得多。**建议正则解析优先从此文本提取**，而非 Agent 4 的改写版本。

**层级 2: Agent 4 报告的 Markdown 文本**

仅用于提取叙述性段落（Trade-off Narrative、Personalised Recommendation），按 `##` 标题分段：

```python
def parse_report_sections(report_markdown: str) -> dict[str, str]:
    """
    将 Agent 4 的 Markdown 报告按 ## 标题分段。
    返回: {"comparison": "...", "holdings": "...", "stress": "...",
           "tradeoff": "...", "recommendation": "..."}
    如果某个 section 未找到，对应 value 为空字符串。
    """
```

> **Fallback**: 如果解析失败（Agent 4 没有按预期格式输出），将整个报告作为 Markdown 渲染在一个总的 `gr.Markdown` 组件中，确保用户至少能看到完整内容。

### 4.6 Pipeline 返回值设计

修改 `run_backoffice_pipeline()` 的返回值，同时携带 Agent 3 的 tool 原始文本和 Agent 4 的报告文本：

```python
def run_backoffice_pipeline(
    client_profile_summary: str,
    client_profile: ClientProfile
) -> dict:
    """
    Returns:
        {
            "report_markdown": str,    # Agent 4 的完整 Markdown 报告
            "tool_output_text": str,   # Agent 3 的 tool 原始输出文本（格式稳定，用于正则提取）
            "client_profile": dict,    # ClientProfile.model_dump()
        }
    """
```

> **V2 扩展**: 后续解决 Data Accuracy 时，在此 dict 中新增 `"quant_data": list[dict]`（直接调用 `compute_frontier_portfolios()` 的返回值）。Adapter 优先读取 `quant_data`，如不存在则 fallback 到 `tool_output_text` 正则解析。

---

## 5. 状态管理

以下是所有需要在 Gradio 中通过 `gr.State` 管理的变量：

| 变量名 | 类型 | 生命周期 | 说明 |
|--------|------|----------|------|
| `chat_instance` | `RoboAdvisorChat` | 整个 session | Agent 1 的实例，持有 `self.messages` 内部状态 |
| `chat_history` | `list[dict]` | Phase 1 | Gradio Chatbot 的显示历史 |
| `slot_status` | `dict[str, str\|None]` | Phase 1 | 5 个 slot 的实时状态 |
| `client_profile_summary` | `str` | Phase 1 结束后 | Agent 1 的文本摘要，传递给 Phase 2 |
| `client_profile` | `ClientProfile` | Phase 2 | 结构化客户数据 |
| `pipeline_result` | `dict` | Phase 2 完成后 | 包含 `report_markdown`、`tool_output_text`、`client_profile`（见 Section 4.6） |

---

## 6. 错误处理

| 场景 | 处理方式 |
|------|----------|
| Agent 1 LLM 调用失败 | Chatbot 显示 "Sorry, I'm having trouble connecting. Please try again." 用户可重新发送消息 |
| Slot 解析失败（`_parse_slots` 返回全 None） | 静默处理，等同于 slot 未收集，继续对话 |
| `parse_client_profile` fallback 到默认值 | 在 Profile Summary 中标注 "⚠️ Some values were estimated based on defaults"  |
| Pipeline（Agent 2-4）执行失败 | Tab 2 显示 "An error occurred during analysis. Please try again." + "Retry" 按钮 |
| Pipeline 超时（>3 分钟） | 同上，提示超时 |
| Agent 4 报告格式不符预期（Markdown 解析失败） | Fallback: 将完整报告渲染在单个 `gr.Markdown` 中 |

---

## 7. 视觉与体验规范

### 7.1 整体风格

- **基调**: 专业、可信、简洁。对标 Betterment / Wealthfront 的视觉风格。
- **Gradio 主题**: 使用 `gr.themes.Soft()` 或 `gr.themes.Base()`，Primary color 设为金融蓝（`#1A5276` 或 `#2C3E50`）
- **字体**: 默认即可，不做自定义

### 7.2 关键体验要求

- Chatbot 的 Opening Message 必须在页面加载时自动出现，无需用户触发
- Slot 进度条的更新必须在每轮对话后实时反映，给用户"进度感"
- "Generate My Plan" 按钮在未激活时为灰色且不可点击，激活后有视觉强调（颜色变化）
- Tab 2 的各 Sub-section 即使数据为空也要有占位提示，而不是空白
- 图表需有标题和轴标签，不能是裸图

### 7.3 响应式

Gradio 默认支持移动端响应式。不需要额外处理，但测试时请确认：
- Chatbot 在窄屏下仍可正常使用
- 表格在窄屏下可横向滚动

---

## 8. 文件结构建议

```
project/
├── app.py                    # Gradio 应用主文件（单文件）
├── src/
│   ├── agents/
│   │   ├── client_profiler.py   # 已有 — 需重构 respond() 方法
│   │   ├── portfolio_builder.py # 已有 — 无需修改
│   │   ├── simulator.py         # 已有 — 无需修改
│   │   └── communicator.py      # 已有 — 无需修改
│   ├── tools/
│   │   ├── quant_tools.py       # 已有 — V1 无需修改；V2 需返回结构化数据
│   │   └── quant_engine.py      # 已有 — 核心计算引擎，V2 前端直接调用
│   └── utils/
│       ├── adapter.py           # 新建 — 数据适配层（Pipeline 输出 → 前端固定结构）
│       ├── report_parser.py     # 新建 — 解析 Agent 4 Markdown + Agent 3 tool 文本
│       └── chart_builder.py     # 新建 — Plotly 图表生成函数
├── main.py                      # 已有 — Pipeline 组装逻辑需提取为可调用函数
├── data/
│   └── sp100_daily.csv          # 已有 — S&P 100 日收益率数据
└── requirements.txt             # 新增 gradio, plotly
```

### 8.1 需要修改的现有文件

| 文件 | 修改内容 | 优先级 |
|------|----------|--------|
| `client_profiler.py` | 新增 `respond()` 方法（单轮对话接口），保留原 `run_chat_loop()` 不删除 | P0 |
| `main.py` | 将 Phase 2 的 Crew 组装和 kickoff 逻辑提取为独立函数 `run_backoffice_pipeline(client_profile_summary: str, client_profile: ClientProfile) -> dict`（返回值结构见 Section 4.6） | P0 |

### 8.2 需要新建的文件

| 文件 | 职责 | 优先级 |
|------|------|--------|
| `app.py` | Gradio UI 定义、事件绑定、状态管理 | P0 |
| `src/utils/adapter.py` | `adapt_pipeline_output()` — Pipeline 输出到前端固定数据结构的翻译层。V1 内部用正则解析 tool 文本，V2 切换为读取结构化数据。前端组件只依赖此函数的返回值。 | P0 |
| `src/utils/report_parser.py` | `parse_tool_output_text()` 解析 Agent 3 tool 格式化文本，`parse_report_sections()` 分段 Agent 4 Markdown | P1 |
| `src/utils/chart_builder.py` | `build_comparison_chart()`, `build_allocation_pie()`, `build_terminal_wealth_chart()`, `build_scenario_chart()` | P1 |

---

## 9. 开发分阶段计划

### Phase A: Chat 页面（先跑通对话）

**目标**: Tab 1 可用，用户能与 Agent 1 完成对话，Slot 进度条实时更新。

1. 重构 `RoboAdvisorChat`，新增 `respond()` 方法
2. 搭建 `app.py` 骨架，实现 Tab 1 的所有组件和事件绑定
3. 用真实 LLM 测试完整对话流程（5 轮对话 → Profile Complete）

**验收标准**: 能从头到尾完成一次对话，Slot 进度正确更新，"Generate My Plan" 按钮在对话完成后变为可点击。

### Phase B: Pipeline 集成 + 报告展示（先用纯文本）

**目标**: 点击 "Generate My Plan" 后能跑通 Pipeline，Tab 2 展示完整报告。

1. 提取 `main.py` 中 Phase 2 逻辑为独立函数
2. 实现 Loading 状态提示
3. Tab 2 用单个 `gr.Markdown` 渲染完整报告（不分 section）
4. 实现 Profile Summary 卡片

**验收标准**: 端到端流程可跑通——对话 → 生成 → 展示报告。

### Phase C: 报告分模块 + 图表

**目标**: Tab 2 拆分为 5 个 Sub-section，关键模块配图表。

1. 实现 `report_parser.py`，将报告拆分到各 Sub-section
2. 实现 `chart_builder.py`，生成 Plotly 图表
3. 将图表嵌入对应的 Sub-section
4. 实现 Fallback 逻辑（解析失败时展示完整 Markdown）

**验收标准**: 报告分模块展示，至少 Portfolio Comparison 图表和 Holdings 饼图可正常渲染。

### Phase D: 体验打磨（可选迭代）

- 优化 Loading 动画和进度反馈
- 添加 "Download Report as PDF" 功能
- 添加 "What-if" 交互滑块（调整 horizon/contribution 重新模拟）
- 异常情况的 Retry 机制
- 移动端体验优化

---

## 10. 附录

### 10.1 Slot 定义参考

| Slot Key | 含义 | 示例值 |
|----------|------|--------|
| `time_horizon` | 投资期限 | "20 years" |
| `primary_goal` | 主要目标 | "Retirement" |
| `capital_and_contributions` | 初始资金和定投 | "$50,000 initial, $800/month" |
| `risk_tolerance` | 风险承受力 | "Moderate — would hold but monitor" |
| `liquidity_needs` | 流动性需求 | "No significant withdrawals needed" |

### 10.2 `ClientProfile` Pydantic Model

```python
class ClientProfile(BaseModel):
    initial_wealth:       float  # USD, ≥ 0,    default 50000
    monthly_contribution: float  # USD, ≥ 0,    default 800
    horizon_years:        int    # years, 1-50, default 25
    goal_amount:          float  # USD, ≥ 0,    default 1500000
```

### 10.3 `QuantConstraints` Pydantic Model

```python
class QuantConstraints(BaseModel):
    risk_aversion:                  float   # Recommended portfolio
    equity_max_weight:              float
    conservative_risk_aversion:     float   # Conservative portfolio
    conservative_equity_max_weight: float
    conservative_label:             str
    aggressive_risk_aversion:       float   # Aggressive portfolio
    aggressive_equity_max_weight:   float
    aggressive_label:               str
```

### 10.4 Agent 3 Tool 输出文本模板（`run_optimization` 返回值）

此文本由 `quant_tools.py` 中的 f-string 硬编码生成，格式稳定，是 V1 正则解析的首选数据源：

```
=== Efficient Frontier — Three Portfolio Options ===
Client Parameters: $50,000 initial | $800/month | 25-year horizon | $1,500,000 goal

── {label} (λ={risk_aversion}, cap={cap}%) ──
  Top Holdings:
  {TICKER}: {weight}% | {TICKER}: {weight}% | ...
  Performance (annualized):
    Expected Return : {ret}%
    Volatility      : {vol}%
    Sharpe Ratio    : {sharpe}
  Goal Simulation (${goal} over {years} yrs):
    Base probability: {prob}%
    Terminal wealth — P5: ${p5} | P50: ${p50} | P95: ${p95}
  Stress Scenarios:
    Market drop 20% : {prob}%
    Delay 5 years   : {prob}%
    Monthly -$200   : {prob}%
    Monthly +$200   : {prob}%

(以上块重复 3 次：Conservative / Recommended / Aggressive)
```

### 10.5 Agent 4 报告期望 Markdown 结构

```markdown
## Portfolio Comparison
| ... | Conservative | Recommended | Aggressive |
...

## Recommended Portfolio Holdings
| Ticker | Weight | ... |
...

## Trade-off Analysis
...narrative...

## Stress Scenarios
| Scenario | Conservative | Recommended | Aggressive |
...

## Personalised Recommendation
...2-3 sentences...
```

> 此结构由 Agent 4 的 Task description 约定，但 LLM 输出不保证严格遵守。
> 前端 **必须** 实现 Fallback 渲染。

### 10.6 数据准确性（Data Accuracy）架构说明

本系统中数字的可信度按来源分为三个层级：

| 层级 | 来源 | 可信度 | 说明 |
|------|------|--------|------|
| L1 | `quant_engine.py` 计算结果 | ✅ 确定性 | 给定相同输入，产出相同数字。均值方差优化 + Bootstrap Monte Carlo，代码可审计。 |
| L2 | `quant_tools.py` 格式化文本 | ✅ 确定性 | L1 结果的 f-string 格式化，无 LLM 参与，数字与 L1 完全一致。 |
| L3 | Agent 4 报告文本 | ⚠️ 可能有偏差 | LLM 基于 L2 文本改写，可能四舍五入、重新措辞、甚至产生幻觉数字。 |

**V1（Demo 阶段）**: 表格/图表数据从 L2 文本正则提取，叙述性段落从 L3 文本展示。
**V2（生产阶段）**: 表格/图表数据直接从 L1 结构化数据获取，彻底消除 LLM 幻觉风险。叙述性段落仍使用 L3。

此分层设计确保：即使在 V1 阶段，前端展示的数字也来自代码生成的格式化文本（L2），而非 LLM 自由发挥的改写（L3），已经比直接展示 Agent 4 报告可靠得多。