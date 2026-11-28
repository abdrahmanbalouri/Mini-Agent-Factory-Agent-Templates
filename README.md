# mini-ai-agent

A very small AI agent that answers questions and uses tools.
Uses local Ollama (no paid API). 2 Python files: `agent.py`, `main.py`.

## Setup
```bash
source .venv/bin/activate
python main.py
```
(Ollama must be running: `ollama serve`)

## Concepts
1. Agent skeleton: `agent()` in `agent.py`
2. ReAct: `react()`
3. Planner-Executor: `make_plan()` + `execute_plan()`
4. Multi-Agent: `researcher()` + `writer()`
5. Tools: `get_weather()`, `calculate_sum()` in `tools.py`
6. Function calling: `ask_with_tools()`
7. Pydantic: `WeatherInput`, `SumInput`
8. Prompt versioning: `PROMPTS["v1"]`, `PROMPTS["v2"]`
9. LangGraph: `build_graph()` (2 nodes)
10. Semantic Kernel: `WeatherPlugin` in `main.py`
11. Azure AI Agent Service: explained in `main.py`
