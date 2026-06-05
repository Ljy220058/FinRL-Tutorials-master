from openai import OpenAI
import json


client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "获取指定城市的天气信息",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名称，如'深圳'"}
                },
                "required": ["city"],
            },
        },
    }
]


def execute_tool(name: str, args: dict) -> str:
    if name == "get_weather":
        weather_data = {
            "深圳": {"temp": "25°C", "condition": "晴", "humidity": "65%"},
            "北京": {"temp": "15°C", "condition": "多云", "humidity": "40%"},
        }
        city = args.get("city", "深圳")
        return json.dumps(
            weather_data.get(city, {"error": "未找到该城市"}), ensure_ascii=False
        )
    return json.dumps({"error": "未知工具"}, ensure_ascii=False)


def main() -> None:
    user_question = "深圳今天天气怎么样？"

    response = client.chat.completions.create(
        model="qwen2.5:7b",
        messages=[{"role": "user", "content": user_question}],
        tools=tools,
        tool_choice="auto",
    )

    message = response.choices[0].message
    tool_calls = getattr(message, "tool_calls", None) or []

    if not tool_calls:
        print(message.content)
        return

    for tool_call in tool_calls:
        func_name = tool_call.function.name
        func_args = json.loads(tool_call.function.arguments or "{}")
        print(f"模型请求调用工具: {func_name}({func_args})")

        result = execute_tool(func_name, func_args)
        print(f"工具返回结果: {result}")

        follow_up = client.chat.completions.create(
            model="qwen2.5:7b",
            messages=[
                {"role": "user", "content": user_question},
                message,
                {"role": "tool", "content": result, "tool_call_id": tool_call.id},
            ],
        )
        print(f"最终回答: {follow_up.choices[0].message.content}")


if __name__ == "__main__":
    main()
