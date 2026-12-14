import json
import unittest
from io import BytesIO
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from mini_agent.model import ChatCompletionsModel, ModelResponse, encode_json
from mini_agent.runtime import Runtime
from mini_agent.storage import Store
from mini_agent.tools import make_registry
from test_http_cli import completion
from test_runtime import ScriptedModel, call


def add(i, title="咖啡"):
    return call(str(i), "todo", action="add", title=title)


class LimitTests(unittest.TestCase):
    def setUp(self):
        self.store = Store(":memory:")
        self.addCleanup(self.store.close)
        self.sid = self.store.create_session("A")

    def run_script(self, *responses, text="新增待办", **limits):
        model = ScriptedModel(*responses)
        runtime = Runtime(model, self.store, make_registry(self.store), **limits)
        return runtime.run_turn(self.sid, text)

    def items(self):
        return self.store.list_todos(self.sid, 0)

    def test_oversized_batch_rejected_before_first_write(self):
        result = self.run_script(ModelResponse(calls=tuple(add(i, str(i)) for i in range(40))))
        self.assertFalse(result.completed)
        self.assertIn("单批", result.answer)
        self.assertEqual(self.items(), [])
        self.assertEqual(result.traces, ())

    def test_total_limit_rejects_entire_next_batch(self):
        result = self.run_script(ModelResponse(calls=(add(1),)),
                                 ModelResponse(calls=(add(2, "水"), add(3, "茶"))), max_tool_calls=2)
        self.assertIn("总数", result.answer)
        self.assertIn("咖啡", result.answer)
        self.assertEqual(len(self.items()), 1)

    def test_duplicate_add_blocked_across_steps_and_reset_across_turns(self):
        result = self.run_script(ModelResponse(calls=(add(1),)), ModelResponse(calls=(add(2, " 咖啡 "),)),
                                 ModelResponse("已保存"))
        self.assertEqual(result.traces[-1].result["error"]["code"], "duplicate_todo")
        self.assertIn("#1", result.traces[-1].error)
        self.assertEqual(len(self.items()), 1)
        self.run_script(ModelResponse(calls=(add(1),)), ModelResponse("已保存"))
        self.assertEqual(len(self.items()), 2)

    def test_requested_copies_are_bounded(self):
        result = self.run_script(ModelResponse(calls=(add(1), add(2), add(3))), ModelResponse("完成"),
                                 text="请添加两条相同的待办，标题为咖啡")
        self.assertEqual(len(self.items()), 2)
        self.assertEqual(result.traces[-1].result["error"]["code"], "duplicate_todo")

    def test_duplicate_call_id_stops_second_batch(self):
        result = self.run_script(ModelResponse(calls=(add("x"),)),
                                 ModelResponse(calls=(add("y", "茶"), add("x", "水"))))
        self.assertFalse(result.completed)
        self.assertIn("ID 重复", result.answer)
        self.assertEqual(len(self.items()), 1)

    def test_repeated_reads_allowed(self):
        result = self.run_script(ModelResponse(calls=tuple(call(str(i), "todo", action="list")
                                                          for i in range(2))), ModelResponse("空"))
        self.assertEqual([t.error for t in result.traces], [None, None])

    def test_no_progress_after_three_identical_batches(self):
        result = self.run_script(*[
            ModelResponse(calls=(call(str(i), "todo", action="list"),)) for i in range(3)
        ])
        self.assertFalse(result.completed)
        self.assertIn("连续三批", result.answer)

    def test_mentioning_duplicates_does_not_authorize_repeat_writes(self):
        self.run_script(ModelResponse(calls=(add(1), add(2))), ModelResponse("完成"),
                        text="记咖啡，不要添加两条相同的待办")
        self.assertEqual(len(self.items()), 1)

    def http(self, *replies, **limits):
        model = ChatCompletionsModel("http://127.0.0.1/v1", "fake", "")
        model.opener = Mock()
        model.opener.open.side_effect = [
            HTTPError(model.url, value, "private", {}, BytesIO()) if isinstance(value, int)
            else BytesIO(encode_json(value).encode()) if isinstance(value, dict)
            else value for value in replies
        ]
        self.opener = model.opener
        with patch("mini_agent.runtime.sleep") as self.wait:
            return Runtime(model, self.store, make_registry(self.store), **limits).run_turn(self.sid, "测试")

    def test_503_then_success(self):
        result = self.http(503, completion("ok"))
        self.assertTrue(result.completed)
        self.assertEqual(result.stats.retries, 1)
        self.assertEqual([a.outcome for a in result.stats.attempts], ["retry", "answer"])

    def test_auth_errors_not_retried(self):
        for status in (401, 403):
            result = self.http(status)
            self.assertIn("鉴权", result.answer)
            self.assertNotIn("private", result.answer)
            self.wait.assert_not_called()

    def test_retries_resend_tool_result_without_replaying_write(self):
        result = self.http(completion(tool_calls=(add("x"),)), TimeoutError(), 502, completion("ok"))
        self.assertTrue(result.completed)
        self.assertEqual(len(result.traces), 1)
        self.assertEqual(len(self.items()), 1)
        requests = [c.args[0].data for c in self.opener.open.call_args_list]
        self.assertEqual(len(set(requests[1:])), 1)
        self.assertEqual(json.loads(requests[-1])["messages"][-1]["tool_call_id"], "x")

    def test_retry_budget_and_model_cap(self):
        result = self.http(429, 503, 504)
        self.assertFalse(result.completed)
        self.assertEqual(result.stats.retries, 2)
        result = self.http(502, completion(tool_calls=(add("x"),)), max_steps=2)
        self.assertIn("上限", result.answer)
        self.assertEqual(self.items(), [])
        self.assertEqual(len(result.stats.attempts), 2)

    def test_long_retry_after_fails_without_sleep(self):
        result = self.http(HTTPError("http://127.0.0.1", 429, "", {"Retry-After": "10"}, BytesIO()))
        self.assertFalse(result.completed)
        self.wait.assert_not_called()
