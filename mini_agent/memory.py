"""Bounded, per-session recall and incremental summaries."""
from __future__ import annotations

import json
import re
import sqlite3

from .model import Message, encode_json
from .storage import Store

MAX_SUMMARY = 2400
LIMITS = {"topics": 6, "actions": 10, "preferences": 4, "facts": 6}
CLAUSE = re.compile(r"([^，,。！？?!；;\n]+)([？?]?)")
FACT = re.compile(r"(?:(项目代号|项目名称|我的名字)\s*(?:是|为|叫|改为|改成|[:：])|我叫)")
PREFERENCE = re.compile(r"(我喜欢|我偏好|我希望)\s*([^，,。！？?!；;\n]{1,80})")
UNCERTAIN_PREFIX = re.compile(
    r"请问|想问|你还?记得|还记得|你知道|是否|是不是|如果|假如|假设|要是|比如|例如|不要|不是|别把|别将"
)
QUESTION_VALUE = re.compile(
    r"^(?:啥|什么|哪个|哪一|哪些|哪里|哪儿|哪位|哪种|哪$|多少|谁|怎么|不是|不确定|可能|也许)|[吗么呢]$"
)


def extract_fact_updates(text: str) -> list[tuple[str, str]]:
    """Accept assertions in order, keeping questions local to their clause."""
    updates = []
    for part in CLAUSE.finditer(text):
        clause, question_mark = part.groups()
        match = FACT.search(clause)
        if not match or question_mark or UNCERTAIN_PREFIX.search(clause[:match.start()]):
            continue
        value = clause[match.end():].strip()
        if not 1 <= len(value) <= 80 or QUESTION_VALUE.search(value):
            continue
        updates.append((match[1] or "我的名字", value))
    return updates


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
    for key, value in extract_fact_updates(text):
        summary["facts"] = [v for v in summary.get("facts", []) if not v.startswith(key + "=")]
        add("facts", key + "=" + value)
    for match in PREFERENCE.finditer(text):
        value = match[2].strip()
        if (value and not value.startswith(("什么", "哪", "多少", "谁", "啥"))
                and not text.startswith(("？", "?"), match.end())):
            add("preferences", match[1] + "=" + value)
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
