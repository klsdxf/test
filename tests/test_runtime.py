import json
import tempfile
import unittest
from collections import deque
from copy import deepcopy
from pathlib import Path

from mini_agent.context import SYSTEM_PROMPT
from mini_agent.model import ModelError, ModelResponse, ToolCall, encode_json
from mini_agent.runtime import Runtime
from mini_agent.storage import Store
from mini_agent.tools import Tool, make_registry


def call(call_id, name, **arguments):
    return ToolCall(call_id, name, encode_json(arguments))


class ScriptedModel:
    def __init__(self, *responses):
        self.responses = deque(responses)
        self.requests = []

    def complete(self, messages, tools):
        self.requests.append((deepcopy(messages), deepcopy(tools)))
        if not self.responses:
            raise AssertionError("Unexpected model call.")
        response = self.responses.popleft()
        if isinstance(response, Exception):
            raise response
        return response


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.path = Path(workspace.name) / "agent.db"
        self.store = Store(self.path)
        self.addCleanup(self.store.close)
        self.a = self.store.create_session("A")
        self.b = self.store.create_session("B")

    def runtime(self, *responses, **options):
        model = ScriptedModel(*responses)
        return Runtime(model, self.store, make_registry(self.store), **options), model

    def test_direct_reply_and_reasoning_summary(self):
        runtime, model = self.runtime(ModelResponse("你好", reasoning_summary="直接回复问候"))
        result = runtime.run_turn(self.a, "你好")
        self.assertTrue(result.completed)
        self.assertEqual(result.traces, ())
        self.assertEqual(result.answer, "你好")
        messages, definitions = model.requests[0]
        self.assertEqual([message["role"] for message in messages], ["system", "user"])
        self.assertEqual({tool["function"]["name"] for tool in definitions}, {
            "calculator", "search", "todo",
        })
        turn = self.store.db.execute("SELECT status FROM turns").fetchone()
        self.assertEqual(turn["status"], "completed")
        saved = self.store.db.execute(
            "SELECT reasoning_summary FROM messages WHERE reasoning_summary IS NOT NULL"
        ).fetchone()
        self.assertEqual(saved["reasoning_summary"], "直接回复问候")

    def test_multi_step_follow_ups_isolation_and_reopen(self):
        runtime, model = self.runtime(
            ModelResponse(calls=(call("s", "search", query="厦门周末活动"),)),
            ModelResponse(calls=(call("a", "todo", action="add", title="海湾周末市集"),)),
            ModelResponse("已新增待办 #1"),
            ModelResponse("刚才搜的是厦门"),
            ModelResponse(calls=(call("c", "todo", action="complete", id=1),)),
            ModelResponse("已完成 #1"),
            ModelResponse(calls=(call("l", "todo", action="list"),)),
            ModelResponse("当前会话没有待办"),
        )
        first = runtime.run_turn(self.a, "搜一下厦门周末活动，把第一项记进待办")
        self.assertEqual([item.call.name for item in first.traces], ["search", "todo"])
        search_result = model.requests[1][0][-1]
        self.assertEqual(search_result["tool_call_id"], "s")
        self.assertEqual(json.loads(search_result["content"])["data"]["results"][0]["title"],
                         "海湾周末市集")
        self.assertEqual(model.requests[2][0][-1]["tool_call_id"], "a")
        self.assertEqual(runtime.run_turn(self.a, "刚才搜的是哪个城市").answer, "刚才搜的是厦门")
        self.assertTrue(any(
            "厦门周末活动" in (message["content"] or "") for message in model.requests[3][0]
        ))
        done = runtime.run_turn(self.a, "把刚加的那条标为完成")
        self.assertEqual(done.traces[0].result["data"]["item"]["id"], 1)
        self.assertTrue(done.traces[0].result["data"]["item"]["completed"])

        isolated = runtime.run_turn(self.b, "列出我的待办")
        self.assertEqual(isolated.traces[0].result["data"]["items"], [])
        self.assertEqual([message["role"] for message in model.requests[6][0]], ["system", "user"])

        self.store.close()
        self.store = Store(self.path)
        self.addCleanup(self.store.close)
        runtime, model = self.runtime(
            ModelResponse(calls=(call("l2", "todo", action="list"),)), ModelResponse("有一条已完成")
        )
        resumed = runtime.run_turn(self.a, "再列一次待办")
        self.assertTrue(any(
            "刚才搜的是厦门" in (message["content"] or "") for message in model.requests[0][0]
        ))
        self.assertEqual(resumed.traces[0].result["data"]["items"], [
            {"id": 1, "title": "海湾周末市集", "completed": True}
        ])

    def test_batch_returns_results_in_call_order(self):
        runtime, model = self.runtime(
            ModelResponse(calls=(
                call("first", "calculator", operation="multiply", a=23, b=17),
                call("second", "calculator", operation="subtract", a=6, b=2),
            )),
            ModelResponse("结果是 391 和 4"),
        )
        result = runtime.run_turn(self.a, "算两道题")
        self.assertTrue(result.completed)
        returned = model.requests[1][0][-2:]
        self.assertEqual([item["tool_call_id"] for item in returned], ["first", "second"])
        self.assertEqual([json.loads(item["content"])["data"]["value"] for item in returned],
                         [391, 4])

    def test_errors_are_returned_and_failed_writes_roll_back(self):
        runtime, model = self.runtime(
            ModelResponse(calls=(
                call("u", "absent"),
                ToolCall("m", "todo", "{"),
                call("p", "todo", action="add", title="隐藏", session_id=self.a),
                call("n", "todo", action="complete", id=1),
                call("z", "calculator", operation="divide", a=5, b=0),
                call("e", "broken"),
            )),
            ModelResponse("已收到错误"),
            max_tools_per_step=6,  # This test exercises all six error cases in one batch.
        )

        def write_then_fail(session_id, _arguments):
            self.store.add_todo(session_id, "不应保留")
            raise RuntimeError("internal error")

        runtime.tools.register(Tool(
            "broken", "Test rollback.", {"properties": {}, "required": []}, write_then_fail
        ))
        result = runtime.run_turn(self.b, "执行一些会失败的请求")
        self.assertTrue(result.completed)
        self.assertEqual([
            json.loads(item["content"])["error"]["code"] for item in model.requests[1][0][-6:]
        ], [
            "unknown_tool", "invalid_arguments", "invalid_arguments", "todo_not_found",
            "division_by_zero", "execution_error",
        ])
        self.assertEqual(self.store.list_todos(self.b, 0), [])
        traces = self.store.db.execute(
            "SELECT step, call_id, status, duration_ms, error FROM tool_trace ORDER BY message_id"
        ).fetchall()
        self.assertEqual(len(traces), 6)
        self.assertTrue(all(row["status"] == "error" and row["duration_ms"] >= 0 for row in traces))

    def test_todo_ids_are_scoped_to_session(self):
        runtime, _ = self.runtime(
            ModelResponse(calls=(call("add", "todo", action="add", title="只属于 A"),)),
            ModelResponse("已保存"),
            ModelResponse(calls=(call("done", "todo", action="complete", id=1),)),
            ModelResponse("当前会话找不到待办"),
        )
        runtime.run_turn(self.a, "记一条待办")
        result = runtime.run_turn(self.b, "完成待办 #1")
        self.assertEqual(result.traces[0].result["error"]["code"], "todo_not_found")
        self.assertFalse(self.store.list_todos(self.a, 0)[0]["completed"])

    def test_step_limit_stops_before_last_tool(self):
        runtime, model = self.runtime(
            ModelResponse(calls=(call("one", "todo", action="add", title="保留"),)),
            ModelResponse(calls=(call("two", "todo", action="add", title="跳过"),)),
            max_steps=2,
        )
        result = runtime.run_turn(self.a, "继续调用工具")
        self.assertFalse(result.completed)
        self.assertIn("上限", result.answer)
        self.assertEqual(len(model.requests), 2)
        self.assertEqual([item["title"] for item in self.store.list_todos(self.a, 0)], ["保留"])

    def test_model_error_reports_committed_write_and_does_not_repeat(self):
        runtime, model = self.runtime(
            ModelResponse(calls=(call("a", "todo", action="add", title="买咖啡"),)),
            ModelError("模型请求超时。"),
            ModelResponse("我记得。"),
        )
        result = runtime.run_turn(self.a, "提醒我买咖啡")
        self.assertFalse(result.completed)
        self.assertIn("超时", result.answer)
        self.assertIn("新增待办 #1「买咖啡」", result.answer)
        self.assertEqual(len(self.store.list_todos(self.a, 0)), 1)
        runtime.run_turn(self.a, "接着聊")
        past_tool = model.requests[2][0][-3]
        self.assertEqual(past_tool["tool_call_id"], "a")

    def test_compresses_history_and_keeps_current_tool_pair(self):
        runtime, _ = self.runtime(
            ModelResponse(calls=(call("a", "todo", action="add", title="读书"),)),
            ModelResponse("已添加" + "甲" * 1_000),
            ModelResponse("乙" * 1_600),
            context_budget=12_000,
        )
        runtime.run_turn(self.a, "提醒我读书")
        runtime.run_turn(self.a, "丙" * 1_600)

        current_text = "把刚加的那条标为完成"
        definitions = make_registry(self.store).definitions()
        base_size = len(encode_json({
            "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": current_text}],
            "tools": definitions,
        }))
        budget = base_size + 1_100
        runtime, model = self.runtime(
            ModelResponse(calls=(call("c", "todo", action="complete", id=1),)),
            ModelResponse("已完成"),
            context_budget=budget,
        )
        result = runtime.run_turn(self.a, current_text)
        self.assertTrue(result.completed, result.answer)
        self.assertIn("新增待办 #1 读书", model.requests[0][0][0]["content"])
        self.assertNotIn("丙" * 1_600, encode_json(model.requests[0][0]))
        messages, tools = model.requests[1]
        self.assertLessEqual(len(encode_json({"messages": messages, "tools": tools})), budget)
        self.assertEqual(messages[-2]["tool_calls"][0]["id"], messages[-1]["tool_call_id"])
        self.assertGreater(len(self.store.history(self.a, before_turn=4)[1][0]["content"]), 1_000)

    def test_oversized_current_input_stops_before_model_call(self):
        runtime, model = self.runtime(context_budget=2_000)
        result = runtime.run_turn(self.a, "长" * 5_000)
        self.assertFalse(result.completed)
        self.assertIn("上下文预算", result.answer)
        self.assertEqual(model.requests, [])


if __name__ == "__main__":
    unittest.main()
