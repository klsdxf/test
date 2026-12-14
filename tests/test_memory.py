import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mini_agent.memory import MAX_SUMMARY, MemoryManager
from mini_agent.model import ModelResponse, encode_json
from mini_agent.runtime import Runtime
from mini_agent.storage import Store
from mini_agent.tools import make_registry
from test_runtime import ScriptedModel, call


class MemoryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "history.db"
        self.store = Store(self.path)
        self.addCleanup(self.store.close)
        self.sid = self.store.create_session("A")
        self.memory = MemoryManager(self.store, 2)

    def append(self, text):
        turn = self.store.start_turn(self.sid, {"role": "user", "content": text})
        self.finish(turn)
        return turn

    def finish(self, turn):
        self.store.save_assistant(turn, {"role": "assistant", "content": "已读"}, None,
                                  status="completed")

    def compressed_facts(self, *inputs):
        self.sid = self.store.create_session("独立样本")
        for text in inputs:
            self.append(text)
        self.append("第一轮闲聊")
        last = self.append("第二轮闲聊")
        self.memory.compact(self.sid, last + 1)
        return self.store.memory(self.sid)[1].get("facts", [])

    def test_colloquial_questions_leave_fact_unchanged(self):
        for question in ("项目代号是啥", "项目代号是啥？", "项目代号是什么", "项目代号是哪个",
                         "项目代号是白鹭吗", "请问项目代号是白鹭", "你记得项目代号是白鹭",
                         "如果项目代号是白鹭", "项目代号是不是白鹭", "项目代号是不确定的",
                         "项目代号是白鹭 ?", "假设项目代号为白鹭", "别把项目代号改为白鹭"):
            with self.subTest(question=question):
                self.assertEqual(self.compressed_facts("项目代号是银杏", question), ["项目代号=银杏"])

    def test_mixed_statement_and_question(self):
        facts = self.compressed_facts("项目代号是银杏", "我叫小桐，项目代号是啥")
        self.assertCountEqual(facts, ["我的名字=小桐", "项目代号=银杏"])

    def test_fact_corrections_replace_only_matching_key(self):
        for text, value in (("项目代号是白鹭", "白鹭"), ("项目代号改为白鹭", "白鹭"),
                            ("项目代号是哪吒", "哪吒"), ("项目代号是青鸟。项目代号改为蓝鲸", "蓝鲸")):
            with self.subTest(text=text):
                facts = self.compressed_facts("项目代号是银杏，我叫小桐", text)
                self.assertCountEqual(facts, ["我的名字=小桐", "项目代号=" + value])

    def test_question_alone_creates_no_fact(self):
        self.assertEqual(self.compressed_facts("项目代号是啥"), [])

    def test_follow_up_after_eviction_and_restart(self):
        other = self.store.create_session("B")
        model = ScriptedModel(*[ModelResponse("已读") for _ in range(13)])
        runtime = Runtime(model, self.store, make_registry(self.store), recent_turns=2)
        for text in ["项目代号是银杏", "项目代号是啥"] + [f"闲聊{i}" for i in range(10)]:
            self.assertTrue(runtime.run_turn(self.sid, text).completed)
        self.store.close()
        store = Store(self.path)
        self.addCleanup(store.close)
        runtime = Runtime(model, store, make_registry(store), recent_turns=2)
        result = runtime.run_turn(self.sid, "回忆一下最初的代号")
        self.assertTrue(result.completed)
        self.assertEqual(len(model.requests), 13)
        self.assertFalse(result.traces)
        system = model.requests[-1][0][0]["content"]
        self.assertIn("项目代号=银杏", system)
        self.assertNotIn("项目代号=啥", system)
        before = store.memory(self.sid)
        self.assertEqual(before[1]["facts"], ["项目代号=银杏"])
        runtime.memory.compact(self.sid, result.stats.turn_id + 1)
        self.assertEqual(store.memory(self.sid), before)
        self.assertEqual(store.memory(other), (0, {}))

    def test_500_turns_bounded_read_after_backfill(self):
        # Seed a legacy history in one transaction, then migrate in bounded batches.
        with self.store.db:
            for i in range(500):
                turn = self.store.db.execute(
                    "INSERT INTO turns(session_id,status) VALUES(?, 'completed')", (self.sid,)
                ).lastrowid
                self.store._insert_message(turn, {"role": "user", "content": f"{i} " + "甲"*500})
                self.store._insert_message(turn, {"role": "assistant", "content": "ok"})
        model = ScriptedModel(ModelResponse("1"), ModelResponse("2"))
        runtime = Runtime(model, self.store, make_registry(self.store))
        runtime.run_turn(self.sid, "第一次读取")
        checkpoint, summary = self.store.memory(self.sid)
        self.assertEqual(checkpoint, 495)
        self.assertLessEqual(len(encode_json(summary)), MAX_SUMMARY)
        sizes = []
        original = self.store.load_turns

        def measure(*args, **kwargs):
            rows = original(*args, **kwargs)
            sizes.append(len(rows))
            return rows

        with patch.object(self.store, "load_turns", measure), \
             patch.object(self.store, "history", side_effect=AssertionError("full scan")):
            result = runtime.run_turn(self.sid, "再次读取")
        self.assertEqual(result.stats.recent_turns, 6)
        self.assertEqual(sizes, [6, 1])
        self.assertEqual(self.store.memory(self.sid)[0], 496)

    def test_reopen_preserves_summary_and_original_history(self):
        self.append("项目名称为飞行计划")
        self.append("第二轮")
        self.append("第三轮")
        self.memory.compact(self.sid, 4)
        self.store.close()
        store = Store(self.path)
        self.addCleanup(store.close)
        recent, summary = MemoryManager(store, 2).recall(self.sid, 4)
        self.assertEqual(len(recent), 2)
        self.assertIn("项目名称=飞行计划", summary["facts"])
        self.assertEqual(len(store.history(self.sid, 4)), 3)

    def test_legacy_database_upgrade_and_resume(self):
        self.append("项目名称是星辰")
        self.append("继续")
        # Recreate the pre-upgrade layout only in this test's temporary database.
        with self.store.db:
            self.store.add_todo(self.sid, "读书")
            self.store.db.execute("DROP TABLE session_memory")
            self.store.db.execute("DROP INDEX running_by_session")
        self.store.close()
        store = Store(self.path)
        self.addCleanup(store.close)
        model = ScriptedModel(ModelResponse("已恢复"))
        runtime = Runtime(model, store, make_registry(store), recent_turns=1)
        result = runtime.run_turn(self.sid, "刚才的项目叫什么？")
        self.assertTrue(result.completed)
        self.assertIn("项目名称=星辰", model.requests[0][0][0]["content"])
        self.assertEqual(store.list_todos(self.sid, 0)[0]["title"], "读书")
        self.assertEqual(store.memory(self.sid)[0], 2)
        self.assertEqual(store.db.execute("PRAGMA integrity_check").fetchone()[0], "ok")

    def test_facts_in_long_text_survive_topic_eviction_and_questions(self):
        self.append("甲"*500 + "项目代号为青鸟。")
        self.append("项目代号是什么？")
        for i in range(12):
            self.append(str(i))
        self.memory.compact(self.sid, 15)
        summary = self.store.memory(self.sid)[1]
        self.assertEqual(summary["facts"], ["项目代号=青鸟"])
        self.append("项目代号是白鹭")
        self.append("继续")
        self.append("继续")
        self.memory.compact(self.sid, 18)
        self.assertEqual(self.store.memory(self.sid)[1]["facts"], ["项目代号=白鹭"])

    def test_repeat_compaction_is_idempotent(self):
        for i in range(5):
            self.append(str(i))
        self.memory.compact(self.sid, 6)
        before = self.store.memory(self.sid)
        self.memory.compact(self.sid, 6)
        self.assertEqual(before, self.store.memory(self.sid))
        self.assertFalse(self.store.save_memory(self.sid, 0, 1, {}))
        self.assertEqual(before, self.store.memory(self.sid))

    def test_failed_summary_commit_preserves_checkpoint_and_retries(self):
        for i in range(3):
            self.append(str(i))
        self.memory.compact(self.sid, 4)
        before = self.store.memory(self.sid)
        self.append("4")
        self.store.db.execute("""CREATE TRIGGER reject_update AFTER UPDATE ON session_memory
                               BEGIN SELECT RAISE(ABORT,'simulated failure'); END""")
        self.assertFalse(self.memory.try_compact(self.sid, 5))
        self.assertEqual(before, self.store.memory(self.sid))
        self.assertEqual(len(self.store.history(self.sid, 5)), 4)
        self.store.db.execute("DROP TRIGGER reject_update")
        self.memory.compact(self.sid, 5)
        self.assertEqual(self.store.memory(self.sid)[0], 2)

    def test_running_turn_blocks_checkpoint(self):
        pending = self.store.start_turn(self.sid, {"role": "user", "content": "项目代号为早春"})
        for i in range(4):
            self.append(str(i))
        self.memory.compact(self.sid, 6)
        self.assertEqual(self.store.memory(self.sid)[0], 0)
        self.finish(pending)
        self.memory.compact(self.sid, 6)
        self.assertEqual(self.store.memory(self.sid)[0], 3)
        self.assertIn("早春", str(self.store.memory(self.sid)))

    def test_interrupted_batch_replays_committed_action_only(self):
        response = ModelResponse(calls=(call("a", "todo", action="add", title="牛奶"),
                                        call("b", "todo", action="add", title="咖啡")))
        model = ScriptedModel(response, ModelResponse("收到"))
        runtime = Runtime(model, self.store, make_registry(self.store))
        execute = runtime.tools.execute

        def interrupt(sid, request, **kwargs):
            if request.id == "b":
                raise KeyboardInterrupt
            return execute(sid, request, **kwargs)

        with patch.object(runtime.tools, "execute", interrupt):
            result = runtime.run_turn(self.sid, "买东西")
        self.assertFalse(result.completed)
        runtime.run_turn(self.sid, "刚刚加了什么")
        messages = model.requests[-1][0]
        self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant", "user"])
        self.assertIn("新增待办 #1 牛奶", messages[2]["content"])
        self.assertNotIn("咖啡", str(messages))
        MemoryManager(self.store, 0).compact(self.sid, 3)
        self.assertIn("新增待办 #1 牛奶", self.store.memory(self.sid)[1]["actions"])

    def test_over_budget_list_trimmed_only_for_model(self):
        with self.store.db:
            for i in range(10):
                self.store.add_todo(self.sid, str(i)+"书"*100)
        model = ScriptedModel(ModelResponse(calls=(call("list", "todo", action="list"),)),
                              ModelResponse("第一页"))
        result = Runtime(model, self.store, make_registry(self.store),
                         context_budget=2600).run_turn(self.sid, "待办")
        self.assertTrue(result.completed, result.answer)
        msg = model.requests[-1][0][-1]
        self.assertEqual(msg["tool_call_id"], "list")
        data = json.loads(msg["content"])["data"]
        self.assertEqual((data["omitted_count"], data["next_after_id"]), (9, 1))
        self.assertEqual(len(result.traces[0].result["data"]["items"]), 10)
        self.assertLessEqual(result.stats.attempts[-1].context_chars, 2600)
