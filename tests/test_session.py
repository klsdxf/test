import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from mini_agent.storage import Store
from mini_agent.tools import make_registry
from mini_agent.runtime import Runtime
from mini_agent.model import ModelResponse
from test_runtime import ScriptedModel, call


class SessionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "windows.db"
        self.cmd = [sys.executable, "-X", "utf8", "-B", "-m", "mini_agent", "--db", str(self.path)]
        self.env = dict(os.environ, LLM_BASE_URL="http://127.0.0.1", LLM_MODEL="offline", LLM_API_KEY="")

    def test_two_open_windows_get_distinct_sessions(self):
        with subprocess.Popen(self.cmd, env=self.env, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf8") as first:
            try:
                second = subprocess.run(self.cmd, env=self.env, input=":sessions\n:quit\n",
                                        capture_output=True, encoding="utf8", timeout=15, check=True)
                out, errors = first.communicate(":sessions\n:quit\n", timeout=15)
            finally:
                if first.poll() is None:
                    first.kill()
            self.assertEqual(first.returncode, 0, errors)
            self.assertEqual({out.splitlines()[1][:3], second.stdout.splitlines()[1][:3]},
                             {"[1]", "[2]"})
        with closing(Store(self.path)) as store:
            self.assertEqual(len(store.sessions()), 2)

    def test_explicit_restore_never_creates_extra_session(self):
        with closing(Store(self.path)) as store:
            store.create_session("工作")
            store.create_session("学习")
        result = subprocess.run([*self.cmd, "--session", "2"], input=":sessions\n:quit\n",
                                env=self.env, capture_output=True, encoding="utf8", timeout=15, check=True)
        self.assertIn("* #2 学习", result.stdout)
        self.assertNotIn("#3", result.stdout)

    def test_interleaved_memory_isolation(self):
        with closing(Store(self.path)) as store:
            a, b = store.create_session("A"), store.create_session("B")
            model = ScriptedModel(*[ModelResponse("收到") for _ in range(4)])
            runtime = Runtime(model, store, make_registry(store), recent_turns=0)
            runtime.run_turn(a, "项目代号是青鸟")
            runtime.run_turn(b, "项目代号是云朵")
            runtime.run_turn(a, "项目代号是什么？")
            runtime.run_turn(b, "项目代号是什么？")
            for index, present, absent in ((2, "青鸟", "云朵"), (3, "云朵", "青鸟")):
                system = model.requests[index][0][0]["content"]
                self.assertIn(present, system)
                self.assertNotIn(absent, system)

    def test_both_have_todo_one(self):
        with closing(Store(self.path)) as store:
            a, b = store.create_session("A"), store.create_session("B")
            with store.db:
                store.add_todo(a, "咖啡")
                store.add_todo(b, "周报")
            model = ScriptedModel(ModelResponse(calls=(call("c", "todo", action="complete", id=1),)),
                                  ModelResponse("完成"))
            Runtime(model, store, make_registry(store)).run_turn(a, "完成第一条")
            self.assertTrue(store.list_todos(a, 0)[0]["completed"])
            self.assertEqual(store.list_todos(b, 0), [{"id": 1, "title": "周报", "completed": False}])
