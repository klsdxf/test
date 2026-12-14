"""Bounded, per-session recall and incremental summaries."""
from __future__ import annotations

import json
import re
import sqlite3

from .model import Message, encode_json
from .storage import Store

MAX_SUMMARY = 2400
LIMITS = {"topics": 6, "actions": 10, "preferences": 4, "facts": 6}
STATEMENT = re.compile(
    r"(?:(项目代号|项目名称|我的名字)\s*(?:是|为|叫|[:：])|(我叫|我喜欢|我偏好|我希望))"
    r"\s*([^，。！？?!；;\n]{1,80})"
)


def excerpt(text: str, size: int = 160) -> str:
    if len(text) <= size:
        return text
    half = size // 2
    return text[:half] + "…" + text[-(size - half - 1):]


def actions(turn: list[Message]) -> list[str]:
    result = []
    names = {}
    for message in turn:
        if message["role"] == "assistant":
            names = {c["id"]: c["function"]["name"] for c in message.get("tool_calls", [])}
        if message["role"] != "tool":
            continue
        output = json.loads(message["content"])
        if not output["ok"]:
            continue
        data = output["data"]
        name = names.get(message["tool_call_id"])
        if name == "search":
            result.append("搜索 " + excerpt(data["query"], 120))
        elif name == "todo" and data["action"] in ("add", "complete"):
            item = data["item"]
            verb = "新增" if data["action"] == "add" else "完成"
            result.append(f"{verb}待办 #{item['id']} {item['title']}")
    return result


def recall_turn(status: str, turn: list[Message]) -> list[Message]:
    if status != "interrupted":
        return turn
    # Never replay an incomplete assistant/tool batch.
    saved = [line for line in actions(turn) if not line.startswith("搜索 ")]
    note = "本轮已中断。" + ("已保存：" + "、".join(saved) if saved else "")
    return [turn[0], {"role": "assistant", "content": note}]


def describe(turn: list[Message]) -> str:
    parts = ["用户 " + excerpt(turn[0]["content"]), *actions(turn)[-3:]]
    if turn[-1]["role"] == "assistant" and turn[-1]["content"]:
        parts.append("回答 " + excerpt(turn[-1]["content"]))
    return " | ".join(parts)


def merge(summary: dict, status: str, turn: list[Message]) -> None:
    def add(kind: str, value: str) -> None:
        values = summary.setdefault(kind, [])
        if value in values:
            values.remove(value)
        values.append(value)
        del values[:-LIMITS[kind]]

    text = turn[0]["content"]
    for match in STATEMENT.finditer(text):
        key, value = match[1] or match[2], match[3].strip()
        if not value or value.startswith(("什么", "哪", "多少", "谁")) or text[match.end():].startswith(("？", "?")):
            continue
        kind = "preferences" if key in ("我喜欢", "我偏好", "我希望") else "facts"
        if kind == "facts":
            key = "我的名字" if key == "我叫" else key
            summary[kind] = [v for v in summary.get(kind, []) if not v.startswith(key + "=")]
        add(kind, key + "=" + value.strip())
    for action in actions(turn):
        add("actions", action)
    topic = excerpt(text)
    if status == "interrupted":
        topic += "（中断）"
    elif turn[-1]["role"] == "assistant":
        topic += " → " + excerpt(turn[-1]["content"] or "", 100)
    add("topics", topic)
    while len(encode_json(summary)) > MAX_SUMMARY:
        for kind in LIMITS:
            if summary.get(kind):
                summary[kind].pop(0)
                break


class MemoryManager:
    def __init__(self, store: Store, recent_turns: int):
        self.store = store
        self.recent_turns = recent_turns

    def compact(self, session_id: int, before: int) -> None:
        end = self.store.compact_through(session_id, before, self.recent_turns)
        if not end:
            return
        checkpoint, summary = self.store.memory(session_id)
        while checkpoint < end:
            batch = self.store.load_turns(session_id, checkpoint, end, 32)
            if not batch:
                break
            for turn_id, status, turn in batch:
                merge(summary, status, turn)
            if not self.store.save_memory(session_id, checkpoint, turn_id, summary):
                break
            checkpoint = turn_id

    def try_compact(self, session_id: int, before: int) -> bool:
        try:
            self.compact(session_id, before)
        except (sqlite3.Error, ValueError, KeyError, TypeError):
            # Compaction is recoverable. The original turns remain intact for a retry.
            return False
        return True

    def recall(self, session_id: int, before: int) -> tuple[list[list[Message]], dict]:
        checkpoint, summary = self.store.memory(session_id)
        if checkpoint >= before:
            # A concurrent turn may have advanced memory beyond this snapshot.
            summary = {}
        rows = self.store.load_turns(session_id, 0, before - 1, self.recent_turns, newest=True)
        return [recall_turn(status, turn) for _, status, turn in rows], summary
