from __future__ import annotations

import json
import math
import operator
from dataclasses import dataclass
from typing import Any, Callable

from .model import Message, ToolCall
from .storage import Store

MAX_SQLITE_INTEGER = 2**63 - 1


class ToolError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    schema: Message
    handler: Callable[[int, Message], Message]


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Duplicate tool: {tool.name}")
        self._tools[tool.name] = tool

    def definitions(self) -> list[Message]:
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.schema,
                },
            }
            for tool in self._tools.values()
        ]

    def execute(self, session_id: int, call: ToolCall, *,
                added: dict[str, list[int]] | None = None,
                copy_request: tuple[str, int] | None = None) -> Message:
        tool = self._tools.get(call.name)
        if tool is None:
            raise ToolError("unknown_tool", "工具未注册。请使用提供的工具。")
        try:
            arguments = json.loads(call.arguments)
        except (ValueError, RecursionError):
            raise ToolError("invalid_arguments", "参数需要是有效的 JSON 对象。") from None
        validate_arguments(arguments, tool.schema)
        if added is not None and call.name == "todo" and arguments["action"] == "add":
            title = arguments.get("title", "").strip()
            ids = added.get(title, [])
            limit = copy_request[1] if copy_request and copy_request[0] == title else 1
            if len(ids) >= limit:
                raise ToolError("duplicate_todo", f"本轮已新增该待办 #{ids[-1]}，未重复保存。")
        return tool.handler(session_id, arguments)


def validate_arguments(arguments: Any, schema: Message) -> None:
    # The registry supports the flat object schemas used by the built-in tools.
    if not isinstance(arguments, dict):
        raise ToolError("invalid_arguments", "参数需要是 JSON 对象。")
    properties = schema["properties"]
    if schema.get("additionalProperties") is False and arguments.keys() - properties.keys():
        raise ToolError("invalid_arguments", "参数包含 Schema 未声明的字段。")
    missing = set(schema["required"]) - arguments.keys()
    if missing:
        raise ToolError("invalid_arguments", f"缺少必填参数 {', '.join(sorted(missing))}。")

    for name, value in arguments.items():
        spec = properties.get(name)
        if spec is None:
            continue
        kind = spec["type"]
        if kind == "string":
            valid = (
                isinstance(value, str)
                and spec.get("minLength", 0) <= len(value) <= spec.get("maxLength", math.inf)
            )
        else:
            allowed_types = (int,) if kind == "integer" else (int, float)
            valid = (
                type(value) in allowed_types
                and spec.get("minimum", -math.inf) <= value <= spec.get("maximum", math.inf)
            )
        if not valid or ("enum" in spec and value not in spec["enum"]):
            raise ToolError("invalid_arguments", f"参数 {name} 不符合 Schema。")


OPERATIONS = {
    "add": operator.add,
    "subtract": operator.sub,
    "multiply": operator.mul,
    "divide": operator.truediv,
}


def calculate(_session_id: int, arguments: Message) -> Message:
    operation, left, right = arguments["operation"], arguments["a"], arguments["b"]
    if operation == "divide" and right == 0:
        raise ToolError("division_by_zero", "除数不能为零。")
    value = OPERATIONS[operation](left, right)
    if not math.isfinite(value):
        raise ToolError("number_out_of_range", "计算结果超出数值范围。")
    return {"value": value}


SEARCH_FIXTURES = (
    (("厦门", "活动"), "海湾周末市集", "样例活动。包含手作摊位和户外演出。"),
    (("厦门", "活动"), "植物园周末导览", "样例活动。沿园区步道观赏植物。"),
    (("厦门", "展览"), "海港摄影展", "样例活动。展示海港城市的摄影作品。"),
    (("广州", "活动"), "岭南周末市集", "样例活动。包含本地手作和小型展演。"),
)


def search(_session_id: int, arguments: Message) -> Message:
    query = arguments["query"].strip()
    if not query:
        raise ToolError("invalid_arguments", "搜索关键词不能为空。")
    results = [
        {"title": title, "description": description}
        for keywords, title, description in SEARCH_FIXTURES
        if title in query or all(word in query for word in keywords)
    ]
    return {"source": "mock", "query": query, "results": results}


def make_registry(store: Store) -> ToolRegistry:
    def todo(session_id: int, arguments: Message) -> Message:
        action = arguments["action"]
        if action == "list":
            items = store.list_todos(session_id, arguments.get("after_id", 0))
            result: Message = {"action": action, "items": items[:10]}
            if len(items) > 10:
                result["next_after_id"] = items[9]["id"]
            return result
        if action == "add":
            title = arguments.get("title", "").strip()
            if not title:
                raise ToolError("invalid_arguments", "新增待办需要非空标题。")
            return {"action": action, "item": store.add_todo(session_id, title)}
        if "id" not in arguments:
            raise ToolError("invalid_arguments", "完成待办需要待办 ID。")
        item = store.complete_todo(session_id, arguments["id"])
        if item is None:
            raise ToolError("todo_not_found", "当前会话中找不到此待办。")
        return {"action": action, "item": item}

    def object_schema(properties: Message, required: list[str]) -> Message:
        return {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        }

    registry = ToolRegistry()
    number = {"type": "number", "minimum": -1e100, "maximum": 1e100}
    registry.register(Tool(
        "calculator",
        "计算两个数值的加减乘除。",
        object_schema(
            {
                "operation": {"type": "string", "enum": list(OPERATIONS)},
                "a": number,
                "b": number,
            },
            ["operation", "a", "b"],
        ),
        calculate,
    ))
    registry.register(Tool(
        "search",
        "在样例数据中搜索活动。保留城市与主题关键词，例如厦门周末活动。结果为 mock。",
        object_schema({"query": {"type": "string", "minLength": 1, "maxLength": 200}}, ["query"]),
        search,
    ))
    registry.register(Tool(
        "todo",
        "管理当前会话的待办。add 需要 title，complete 需要 id，list 可用 after_id 翻页。",
        object_schema(
            {
                "action": {"type": "string", "enum": ["add", "list", "complete"]},
                "title": {"type": "string", "minLength": 1, "maxLength": 120},
                "id": {"type": "integer", "minimum": 1, "maximum": MAX_SQLITE_INTEGER},
                "after_id": {"type": "integer", "minimum": 0, "maximum": MAX_SQLITE_INTEGER},
            },
            ["action"],
        ),
        todo,
    ))
    return registry
