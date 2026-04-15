# RoboAdvisor — AI-Powered Wealth Management System

An automated investment advisory system that combines conversational AI with quantitative portfolio optimization. The system guides a client through a profiling interview, then runs a multi-agent pipeline to produce a personalized investment report.

---

## How It Works

```
User ──► Agent 1 (Client Profiler)
              │  client profile text
              ▼
         Agent 2 (CIO)
              │  risk_aversion + equity_max_weight
              ▼
         Agent 3 (Quant Analyst) ──► Portfolio Optimizer Tool
              │                           (quant_engine.py)
              │  weights + stats + goal probabilities
              ▼
         Agent 4 (Wealth Advisor)
              │
              ▼
         Final Investment Report
```

| Agent | Role | Output |
|---|---|---|
| Agent 1 | Client Profiler | Structured client profile (5 key parameters) |
| Agent 2 | Chief Investment Officer | `risk_aversion` λ and `equity_max_weight` |
| Agent 3 | Quantitative Analyst | Portfolio weights, Sharpe ratio, Monte Carlo goal probability |
| Agent 4 | Wealth Advisor | Personalized investment report in Markdown |

---

## Project Structure

```
RoboAdvisor_Project/
├── main.py                        # Entry point
├── requirements.txt
├── .env                           # API key (not included, see setup)
├── .env.example                   # Template for environment variables
├── data/
│   └── sample10.csv               # Historical returns data (S&P 100, 10 stocks)
├── notebooks/
│   └── test.ipynb                 # Quant engine testing notebook
└── src/
    ├── agents/
    │   ├── client_profiler.py     # Agent 1
    │   ├── portfolio_builder.py   # Agent 2
    │   ├── simulator.py           # Agent 3
    │   └── communicator.py        # Agent 4
    └── tools/
        ├── quant_engine.py        # Pure quantitative computation (numpy/pandas)
        └── quant_tools.py         # CrewAI @tool wrapper for Agent 3
```

---

## Setup

**1. Clone and create a virtual environment**
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Configure your API key**
```bash
cp .env.example .env
```
Open `.env` and fill in your Google Gemini API key:
```
GOOGLE_API_KEY=your_key_here
```

**4. Run**
```bash
python main.py
```

---

## Usage

Agent 1 will start a conversation and ask for 5 pieces of information:

| Parameter | Example answer |
|---|---|
| Primary financial goal | `I want to save for retirement` |
| Time horizon | `I plan to retire in 20 years` |
| Capital and contributions | `$50,000 initial, $800/month contributions` |
| Risk tolerance | `I would stay calm and hold during a market drop` |
| Liquidity needs | `No, I won't need this money in the next few years` |

Once all 5 are collected, the back-office pipeline runs automatically and produces the final report.

---

## Tech Stack

- **[CrewAI](https://github.com/crewAIInc/crewAI)** — multi-agent orchestration
- **Google Gemini** (via CrewAI LLM / LiteLLM) — language model
- **NumPy / Pandas** — quantitative portfolio optimization
- **Pydantic** — structured data contract between agents

---

## Quantitative Methods

- **Mean-variance optimization** with long-only constraints and per-asset weight cap
- **Bootstrap Monte Carlo simulation** (5,000 paths) for goal probability estimation
- **Scenario analysis**: market drop −20%, contribution ±$200/month, retirement delay +5 years
