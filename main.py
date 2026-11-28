import asyncio
import semantic_kernel as sk
from semantic_kernel.functions import kernel_function
from agent import (ask_with_tools, react, make_plan, execute_plan,
                   multi_agent, build_graph)

# Semantic Kernel plugin
class WeatherPlugin:
    @kernel_function(name="get_weather", description="Get weather for a city")
    def get_weather(self, city):
        text = "Weather in " + city + ": sunny, 22 C"
        return text

# SK run (async)
async def sk_run():
    kernel = sk.Kernel()
    plugin = WeatherPlugin()
    kernel.add_plugin(plugin, plugin_name="weather")
    func = kernel.get_function("weather", "get_weather")
    result = await kernel.invoke(func, city="Paris")
    return result

# SK demo
def sk_demo():
    result = asyncio.run(sk_run())
    return result

# Azure explanation
def azure_explanation():
    print("Azure AI Agent Service: cloud service to build and run agents.")
    print("Architecture: Agent -> Thread -> Run -> Messages.")
    print("Tools: code interpreter, file search, your functions.")
    print("Here we do the same loop locally with Ollama.")
    print("Azure hosts and scales it.")

# Main
if __name__ == "__main__":
    print("== 1. Function calling ==")
    print(ask_with_tools("Weather in Paris?"))
    print("\n== 2. ReAct ==")
    print(react("What is 5 + 7?"))
    print("\n== 3. Planner-Executor ==")
    plan = make_plan("Weather in Tokyo and 2 + 3.")
    print("PLAN:")
    print(plan)
    print("EXECUTE:")
    print(execute_plan(plan))
    print("\n== 4. Multi-Agent (v2) ==")
    print(multi_agent("Weather Paris and 4 + 6", "v2"))
    print("\n== 5. LangGraph ==")
    app = build_graph()
    state = {"question": "Weather in Paris", "notes": "", "answer": ""}
    result = app.invoke(state)
    print(result["answer"])
    print("\n== 6. Semantic Kernel ==")
    print(sk_demo())
    print("\n== 7. Azure AI Agent Service ==")
    azure_explanation()