import json
import os
import socket
import subprocess
import sys
import tempfile
import unittest
from collections import deque
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from pathlib import Path
from threading import Thread
from unittest.mock import Mock
from urllib.error import HTTPError
from uuid import uuid4

from mini_agent.model import ChatCompletionsModel, ModelError, ToolCall, encode_json


def completion(text=None, tool_calls=(), **fields):
    return {
        "choices": [{
            "finish_reason": "tool_calls" if tool_calls else "stop",
            "message": {
                "role": "assistant",
                "content": text,
                "tool_calls": [item.as_payload() for item in tool_calls],
                **fields,
            },
        }],
    }


def tool_call(call_id, name, **arguments):
    return ToolCall(call_id, name, encode_json(arguments))


class HttpCliTests(unittest.TestCase):
    def setUp(self):
        self.responses = deque()
        self.requests = []
        responses, requests = self.responses, self.requests

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.path, self.headers.get("Authorization"), body))
                status, payload = responses.popleft() if responses else (500, {})
                encoded = encode_json(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        worker = Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        worker.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(worker.join)
        self.addCleanup(self.server.shutdown)
        try:
            with socket.create_connection(self.server.server_address, timeout=2):
                pass
        except PermissionError:
            self.skipTest("The execution sandbox does not permit loopback TCP connections.")
        self.base_url = f"http://127.0.0.1:{self.server.server_port}/v1"

    def test_cli_through_http_and_restart(self):
        self.responses.extend((200, item) for item in (
            completion(tool_calls=(tool_call("search", "search", query="厦门周末活动"),)),
            completion(tool_calls=(tool_call("add", "todo", action="add", title="海湾周末市集"),)),
            completion("待办已保存"),
            completion("厦门"),
            completion(tool_calls=(tool_call("done", "todo", action="complete", id=1),)),
            completion("待办已完成"),
            completion(tool_calls=(tool_call("list-b", "todo", action="list"),)),
            completion("B 中没有待办"),
            completion(tool_calls=(tool_call("list-a", "todo", action="list"),)),
            completion("A 中有一条已完成待办"),
        ))
        token = uuid4().hex
        env = {
            **os.environ,
            "NO_PROXY": "127.0.0.1",
            "LLM_BASE_URL": self.base_url,
            "LLM_MODEL": "scripted-model",
            "LLM_API_KEY": token,
        }
        with tempfile.TemporaryDirectory() as directory:
            database = str(Path(directory) / "agent.db")
            command = [sys.executable, "-X", "utf8", "-B", "-m", "mini_agent", "--db", database,
                       "--trace"]
            first = subprocess.run(
                command, input=(
                    ":new A\n搜一下厦门周末活动，把第一项记进待办\n"
                    "刚才搜的是哪个城市\n把刚加的那条标为完成\n"
                    ":new B\n列出我的待办\n:sessions\n:quit\n"
                ),
                env=env, encoding="utf-8", capture_output=True, timeout=30,
            )
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertIn("#2 A", first.stdout)
            self.assertIn("#3 B", first.stdout)
            self.assertIn("Agent> 厦门", first.stdout)
            self.assertIn("Agent> 待办已完成", first.stdout)
            self.assertIn("Agent> B 中没有待办", first.stdout)
            self.assertLess(first.stdout.index("tool=search"), first.stdout.index("tool=todo"))
            self.assertIn("model_calls=3 retries=0 tool_calls=2", first.stdout)
            self.assertIn('arguments={"action":"add","title":"***"}', first.stdout)
            self.assertNotIn("海湾周末市集", first.stdout)
            self.assertNotIn("厦门周末活动", first.stdout)
            resumed = subprocess.run(
                [*command, "--session", "3"],
                input=":switch 2\n列出我的待办\n:quit\n", env=env,
                encoding="utf-8", capture_output=True, timeout=30,
            )
            self.assertEqual(resumed.returncode, 0, resumed.stderr)
            self.assertIn("Agent> A 中有一条已完成待办", resumed.stdout)
            self.assertNotIn(token, first.stdout + first.stderr + resumed.stdout + resumed.stderr)

        self.assertFalse(self.responses)
        self.assertEqual(len(self.requests), 10)
        route, authorization, request = self.requests[0]
        self.assertEqual(route, "/v1/chat/completions")
        self.assertEqual(authorization, f"Bearer {token}")
        self.assertEqual(request["model"], "scripted-model")
        self.assertEqual(request["tool_choice"], "auto")
        self.assertEqual(self.requests[1][2]["messages"][-1]["tool_call_id"], "search")
        self.assertEqual(
            [message["role"] for message in self.requests[6][2]["messages"]], ["system", "user"]
        )
        b_list = json.loads(self.requests[7][2]["messages"][-1]["content"])
        a_list = json.loads(self.requests[9][2]["messages"][-1]["content"])
        self.assertEqual(b_list["data"]["items"], [])
        self.assertEqual(a_list["data"]["items"], [
            {"id": 1, "title": "海湾周末市集", "completed": True}
        ])


class HttpAdapterTests(unittest.TestCase):
    def test_adapter_parses_public_summary_and_reports_protocol_errors(self):
        duplicate = tool_call("dup", "calculator", operation="add", a=2, b=3)
        base_url = "http://localhost:8000/v1"
        model = ChatCompletionsModel(base_url, "scripted-model", "")
        model.opener = Mock()
        model.opener.open.side_effect = [
            BytesIO(encode_json(payload).encode("utf-8"))
            for payload in (
                completion("回答", reasoning_summary="决策摘要", reasoning_content="内部字段"),
                completion(tool_calls=(duplicate, duplicate)),
                {"choices": []},
            )
        ] + [HTTPError(model.url, 503, "服务端详细错误", None, BytesIO())]
        messages = [{"role": "user", "content": "你好"}]
        response = model.complete(messages, [])
        self.assertEqual(response.reasoning_summary, "决策摘要")
        self.assertEqual(response.as_message(), {"role": "assistant", "content": "回答"})
        request = model.opener.open.call_args.args[0]
        self.assertEqual(request.full_url, base_url + "/chat/completions")
        self.assertIsNone(request.get_header("Authorization"))
        self.assertEqual(json.loads(request.data)["messages"], messages)
        with self.assertRaisesRegex(ModelError, "无法解析"):
            model.complete(messages, [])
        with self.assertRaisesRegex(ModelError, "无法解析"):
            model.complete(messages, [])
        with self.assertRaisesRegex(ModelError, r"^模型接口返回 HTTP 503。$"):
            model.complete(messages, [])


if __name__ == "__main__":
    unittest.main()
