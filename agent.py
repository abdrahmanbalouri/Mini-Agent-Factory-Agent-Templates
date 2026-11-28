from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain_ollama import ChatOllama
from langchain_core.tools import StructuredTool
from langchain_core.messages import ToolMessage
from pydantic import BaseModel, Field

# Pydantic: validation dyal input
class WeatherInput(BaseModel):
    city: str = Field(..., min_length=1)

class SumInput(BaseModel):
    a: int
    b: int

# Tool: weather mock
def get_weather(city):
    data = WeatherInput(city=city)
    result = "Weather in " + data.city + ": sunny, 22 C"
    return result

# Tool: sum
def calculate_sum(a, b):
    data = SumInput(a=a, b=b)
    result = data.a + data.b
    return result

# Registry dyal tools
TOOLS = {"get_weather": get_weather, "calculate_sum": calculate_sum}

# Run tool by name
def run_tool(name, args):
    if name == "get_weather":
        city = args["city"]
        return get_weather(city)
    if name == "calculate_sum":
        a = args["a"]
        b = args["b"]
        return calculate_sum(a, b)
    return "Unknown tool"

# LLM local
llm = ChatOllama(model="llama3.2", temperature=0)

# Tools for function calling
weather_tool = StructuredTool.from_function(get_weather, name="get_weather", description="weather", args_schema=WeatherInput)
sum_tool = StructuredTool.from_function(calculate_sum, name="calculate_sum", description="sum", args_schema=SumInput)
lc_tools = [weather_tool, sum_tool]
llm_tools = llm.bind_tools(lc_tools)

# Prompt versioning
PROMPTS = {
    "v1": {"r": "Researcher. Short.", "w": "Writer. Clear."},
    "v2": {"r": "Careful researcher. Use tools.", "w": "Friendly writer. Short."},
}

# Agent skeleton
def agent(role, question, version="v1"):
    system_prompt = PROMPTS[version][role]
    messages = [("system", system_prompt), ("user", question)]
    reply = llm.invoke(messages)
    answer = reply.content
    return answer

# Function calling
def ask_with_tools(question):
    reply = llm_tools.invoke(question)
    if not reply.tool_calls:
        return reply.content
    messages = [("user", question), reply]
    for tc in reply.tool_calls:
        name = tc["name"]
        args = tc["args"]
        obs = run_tool(name, args)
        msg = ToolMessage(content=str(obs), tool_call_id=tc["id"])
        messages.append(msg)
    final = llm.invoke(messages)
    return final.content

# ReAct
def react(question):
    system_msg = ("system", "ReAct: think, use tools, answer.")
    user_msg = ("user", question)
    messages = [system_msg, user_msg]
    step = 0
    while step < 3:
        reply = llm_tools.invoke(messages)
        if not reply.tool_calls:
            return reply.content
        messages.append(reply)
        for tc in reply.tool_calls:
            name = tc["name"]
            args = tc["args"]
            obs = run_tool(name, args)
            msg = ToolMessage(content=str(obs), tool_call_id=tc["id"])
            messages.append(msg)
        step = step + 1
    final = llm.invoke(messages)
    return final.content

# Planner
def make_plan(question):
    system_msg = ("system", "Break into 2-3 steps.")
    user_msg = ("user", question)
    messages = [system_msg, user_msg]
    reply = llm.invoke(messages)
    plan = reply.content
    return plan

# Executor
def execute_plan(plan):
    system_msg = ("system", "Execute plan. Use tools.")
    user_msg = ("user", plan)
    messages = [system_msg, user_msg]
    reply = llm_tools.invoke(messages)
    if not reply.tool_calls:
        return reply.content
    results = []
    for tc in reply.tool_calls:
        name = tc["name"]
        args = tc["args"]
        obs = run_tool(name, args)
        results.append(str(obs))
    output = "\n".join(results)
    return output

# Multi-agent: researcher
def researcher(question, version="v1"):
    system_prompt = PROMPTS[version]["r"]
    messages = [("system", system_prompt), ("user", question)]
    reply = llm_tools.invoke(messages)
    if not reply.tool_calls:
        return reply.content
    results = []
    for tc in reply.tool_calls:
        name = tc["name"]
        args = tc["args"]
        obs = run_tool(name, args)
        line = name + ": " + str(obs)
        results.append(line)
    output = "\n".join(results)
    return output

# Multi-agent: writer
def writer(notes, version="v1"):
    system_prompt = PROMPTS[version]["w"]
    user_msg = ("user", "Notes:\n" + notes)
    messages = [("system", system_prompt), user_msg]
    reply = llm.invoke(messages)
    answer = reply.content
    return answer

# Multi-agent: combine
def multi_agent(question, version="v1"):
    notes = researcher(question, version)
    answer = writer(notes, version)
    return answer

# LangGraph state
class State(TypedDict):
    question: str
    notes: str
    answer: str

# Node: research
def node_research(state):
    question = state["question"]
    notes = researcher(question)
    new_state = {"notes": notes}
    return new_state

# Node: write
def node_write(state):
    notes = state["notes"]
    answer = writer(notes)
    new_state = {"answer": answer}
    return new_state

# Build graph
def build_graph():
    graph = StateGraph(State)
    graph.add_node("research", node_research)
    graph.add_node("write", node_write)
    graph.set_entry_point("research")
    graph.add_edge("research", "write")
    graph.add_edge("write", END)
    app = graph.compile()
    return app