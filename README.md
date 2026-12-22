# Orchestrated multi-agent system with LangGraph and MCP

An orchestrator agent breaks a question into steps and routes each one to a specialist: a **search agent** that reads Wikipedia, or a **reasoning agent** that does calculations and unit conversions. Tools are served over the Model Context Protocol (MCP), and a Chainlit chat UI shows each step as it happens.

Built in 2025 as a team project at TU Berlin with Fraunhofer FOKUS.

## Example

> "What is the population of Germany's capital, and what is 15% of that number?"

The orchestrator sends the first part to the search agent, passes the result to the reasoning agent, and combines both into one answer.

## How it works

```
User question
     |
Orchestrator  ----->  Search agent     (Wikipedia tools over MCP)
     |        ----->  Reasoning agent  (calculation tools over MCP)
     |
Combined answer
```

- **Orchestration:** LangGraph, with Gemini 2.0 Flash as the model
- **Tools:** an MCP server, so agents load their tools at runtime
- **Memory:** token-limited conversation context, plus a small JSON profile of user facts kept across sessions
- **Rate limits:** short delays between steps to stay within API quotas

## Evaluation

The system was scored with LLM-as-a-judge (`gpt-4.1-mini`, using the `judges` library) on 10 questions:

| Metric | Result |
|---|---|
| Factually correct (PollMultihopCorrectness) | 7 of 10 |
| Mean response quality (MTBench, out of 10) | 7.1 |

This is a small test set, so read the numbers as a smoke test rather than a benchmark. Per-question reasoning is in [`evaluation_results.json`](evaluation_results.json).

## Run it

Needs Python 3.10 to 3.12 and a Gemini API key.

```bash
git clone https://github.com/alexgaballa/amt-pj-ss25-agentic-ai.git
cd amt-pj-ss25-agentic-ai
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env          # then add your GOOGLE_API_KEY
chainlit run chainlit_mcp_main.py
```

To re-run the evaluation (also needs an OpenAI API key):

```bash
pip install judges
python evaluate_system.py
```

## Project layout

| Path | Contents |
|---|---|
| `agents/` | Orchestrator, search and reasoning agents |
| `mcp_server_setup/` | MCP tool server, client and tool loader |
| `tools/` | The same tools as plain LangChain tools |
| `chainlit_mcp_main.py` | Web chat interface |
| `evaluate_system.py` | Judge-based evaluation |

## License

MIT
