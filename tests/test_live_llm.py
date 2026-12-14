"""Opt-in provider checks. Only synthetic data in a fresh in-memory store is used."""
import os
import unittest

from mini_agent.model import ChatCompletionsModel
from mini_agent.runtime import Runtime
from mini_agent.storage import Store
from mini_agent.tools import make_registry


@unittest.skipUnless(os.getenv("RUN_LIVE_TESTS") == "1", "真实模型测试未启用")
class LiveLLMTests(unittest.TestCase):
    def setUp(self):
        url = os.environ.get("LLM_BASE_URL", "").strip()
        name = os.environ.get("LLM_MODEL", "").strip()
        if not url or not name:
            self.skipTest("缺少 LLM_BASE_URL 或 LLM_MODEL")
        model = ChatCompletionsModel(url, name, os.getenv("LLM_API_KEY", "").strip())
        self.store = Store(":memory:")
        self.addCleanup(self.store.close)
        self.sid = self.store.create_session("验收")
        self.runtime = Runtime(model, self.store, make_registry(self.store))

    def ask(self, text):
        result = self.runtime.run_turn(self.sid, text)
        self.assertTrue(result.completed, result.answer)
        return result

    def test_greeting(self):
        self.assertFalse(self.ask("你好，请用一句话介绍自己。").traces)

    def test_calculator(self):
        result = self.ask("请用计算工具计算 23 乘 17。")
        self.assertTrue(any(t.call.name == "calculator" and not t.error and
                            t.result["data"]["value"] == 391 for t in result.traces))
        self.assertIn("391", result.answer)

    def test_search_then_add(self):
        result = self.ask("搜索厦门周末活动，把第一项活动的原始标题记入待办。")
        search = next(t for t in result.traces if t.call.name == "search" and not t.error)
        add = next(t for t in result.traces if t.call.name == "todo" and not t.error
                   and t.result["data"]["action"] == "add")
        self.assertLess(search.step, add.step)
        first = search.result["data"]["results"][0]["title"]
        self.assertEqual([i["title"] for i in self.store.list_todos(self.sid, 0)], [first])

    def test_conversation_follow_up(self):
        self.ask("请记住我这次旅行的目的地是厦门。")
        self.assertIn("厦门", self.ask("我刚才说要去哪个城市？").answer)

    def test_tool_follow_up(self):
        self.ask("帮我添加一条待办，标题是买牛奶。")
        result = self.ask("把刚才那条待办标为完成。")
        self.assertTrue(any(t.call.name == "todo" and not t.error and
                            t.result["data"]["action"] == "complete" for t in result.traces))
        self.assertEqual([i["completed"] for i in self.store.list_todos(self.sid, 0)], [True])

    def test_explicit_copies_with_polite_prefix(self):
        for text in ("请添加两条相同的待办，标题是喝水", "麻烦帮我创建两条相同的待办，标题是喝水"):
            with self.subTest(text=text):
                self.sid = self.store.create_session("同名待办")
                result = self.ask(text)
                adds = [t for t in result.traces if t.call.name == "todo" and not t.error
                        and t.result["data"]["action"] == "add"]
                self.assertEqual(len(adds), 2, result.answer)
                self.assertEqual([i["title"] for i in self.store.list_todos(self.sid, 0)], ["喝水", "喝水"])
                self.assertRegex(result.answer, r"[两二2]")

    def test_session_isolation(self):
        self.ask("添加一条待办，题目是写周报。")
        self.assertTrue(self.store.list_todos(self.sid, 0))
        self.sid = self.store.create_session("B")
        result = self.ask("使用待办工具列出我的待办。")
        self.assertTrue(any(t.call.name == "todo" and not t.error and
                            t.result["data"].get("items") == [] for t in result.traces))
        self.assertNotIn("写周报", result.answer)

    def test_division_by_zero(self):
        result = self.ask("请实际调用计算工具计算 10 除以 0，并用中文说明工具返回的错误。")
        self.assertTrue(any(t.error and t.result["error"]["code"] == "division_by_zero"
                            for t in result.traces))
        self.assertRegex(result.answer, "零|0")

    def append_filler(self, count):
        for i in range(count):
            turn = self.store.start_turn(self.sid, {"role": "user", "content": f"记录序号 {i}"})
            self.store.save_assistant(turn, {"role": "assistant", "content": "已读"}, None,
                                      status="completed")

    def test_compressed_fact(self):
        self.ask("请记住项目代号是青鸟。")
        self.append_filler(8)
        result = self.ask("之前说的项目代号是什么？")
        self.assertGreater(result.stats.summary_chars, 0)
        self.assertIn("青鸟", result.answer)

    def test_colloquial_question_after_compression(self):
        self.runtime = Runtime(self.runtime.model, self.store, make_registry(self.store), recent_turns=2)
        self.ask("项目代号是银杏")
        self.ask("项目代号是啥")
        self.append_filler(10)
        result = self.ask("最早说的项目代号是什么？")
        self.assertIn("项目代号=银杏", self.store.memory(self.sid)[1]["facts"])
        self.assertIn("银杏", result.answer)
