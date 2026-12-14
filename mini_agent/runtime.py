from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from time import perf_counter, sleep

from .context import ContextBuilder, ContextLimit
from .memory import MemoryManager
from .model import Message, Model, ModelError, ModelResponse, ToolCall, TransientModelError, encode_json
from .storage import Store
from .tools import ToolError, ToolRegistry


@dataclass(frozen=True)
class ToolTrace:
    session_id: int
    turn_id: int
    step: int
    call: ToolCall
    duration_ms: int
    result: Message

    @property
    def error(self) -> str | None:
        return None if self.result["ok"] else self.result["error"]["message"]

    def as_message(self) -> Message:
        return {"role": "tool", "tool_call_id": self.call.id, "content": encode_json(self.result)}


@dataclass(frozen=True)
class RuntimeLimits:
    max_steps: int = 8
    max_tools_per_step: int = 5
    max_tool_calls: int = 15
    max_retries: int = 2
    context_budget: int = 12_000
    recent_turns: int = 6

    def __post_init__(self):
        if min(self.max_steps, self.max_tools_per_step, self.max_tool_calls, self.context_budget) < 1:
            raise ValueError("Invalid runtime limits.")
        if min(self.max_retries, self.recent_turns) < 0:
            raise ValueError("Invalid runtime limits.")


@dataclass
class Attempt:
    step: int
    context_chars: int
    duration_ms: int = 0
    outcome: str = "interrupted"


@dataclass
class TurnStats:
    session_id: int
    turn_id: int
    recent_turns: int = 0
    summary_chars: int = 0
    retries: int = 0
    duration_ms: int = 0
    memory_ok: bool = True
    attempts: list[Attempt] = field(default_factory=list)


@dataclass(frozen=True)
class TurnResult:
    answer: str
    traces: tuple[ToolTrace, ...]
    completed: bool
    stats: TurnStats


COPY_REQUEST = re.compile(
    r"(?:(?:请|麻烦)\s*)?(?:(?:帮我|给我)\s*)?(?:添加|新增|创建|记下|记)\s*"
    r"(?P<count>\d{1,3}|[二两三四五六七八九十])\s*条\s*(?:完全)?(?:相同|一样|重复)的?待办"
    r"\s*(?:[,，]\s*)?标题\s*[是为](?P<title>[^，,。！？?!；;\r\n]+)[。！!]?"
)


def requested_copies(text: str) -> tuple[str, int] | None:
    """Only a single explicit instruction can relax the limit for one title."""
    match = COPY_REQUEST.fullmatch(text.strip())
    if not match:
        return None
    title = match["title"].strip()
    raw = match["count"].replace("两", "二")
    count = int(raw) if raw.isdigit() else "零一二三四五六七八九十".index(raw)
    if count < 2 or not title or title.endswith(("吗", "呢", "么", "是什么意思")):
        return None
    if re.search(r"(?:改为|改成|改到|只要|还是)\s*[\d一二两三四五六七八九十]+\s*条", title):
        return None
    return title, count


def batch_signature(traces: list[ToolTrace]) -> list[tuple]:
    """Compare the inputs and results of adjacent batches, ignoring model-generated IDs."""
    signature = []
    for trace in traces:
        try:
            arguments = json.dumps(json.loads(trace.call.arguments), sort_keys=True)
        except (ValueError, RecursionError):
            arguments = trace.call.arguments
        signature.append((trace.call.name, arguments, trace.result))
    return signature


class Runtime:
    def __init__(
        self, model: Model, store: Store, tools: ToolRegistry, *,
        max_steps: int = 8, context_budget: int = 12_000, recent_turns: int = 6,
        max_tools_per_step: int = 5, max_tool_calls: int = 15, max_retries: int = 2,
    ):
        self.limits = RuntimeLimits(
            max_steps=max_steps, max_tools_per_step=max_tools_per_step,
            max_tool_calls=max_tool_calls, max_retries=max_retries,
            context_budget=context_budget, recent_turns=recent_turns,
        )
        self.model = model
        self.store = store
        self.tools = tools
        self.context = ContextBuilder(context_budget, recent_turns)
        self.memory = MemoryManager(store, recent_turns)

    def _complete(self, messages: list[Message], definitions: list[Message],
                  stats: TurnStats) -> ModelResponse:
        size = len(encode_json({"messages": messages, "tools": definitions}))
        while True:
            attempt = Attempt(len(stats.attempts) + 1, size)
            stats.attempts.append(attempt)
            start = perf_counter()
            try:
                response = self.model.complete(messages, definitions)
                attempt.outcome = "tools" if response.calls else "answer"
                return response
            except TransientModelError as error:
                attempt.outcome = "error"
                if stats.retries >= self.limits.max_retries or attempt.step >= self.limits.max_steps:
                    raise
                delay = error.retry_after
                if delay is None:
                    delay = min(2, 0.25 * 2 ** min(stats.retries, 3))
                if delay > 2:
                    raise
                attempt.outcome = "retry"
            except ModelError:
                attempt.outcome = "error"
                raise
            finally:
                attempt.duration_ms = round((perf_counter() - start) * 1000)
            sleep(delay)
            stats.retries += 1

    def run_turn(self, session_id: int, text: str) -> TurnResult:
        start = perf_counter()
        current: list[Message] = [{"role": "user", "content": text}]
        turn_id = self.store.start_turn(session_id, current[0])
        stats = TurnStats(session_id, turn_id)
        traces: list[ToolTrace] = []
        seen_ids: set[str] = set()
        added: dict[str, list[int]] = {}
        copy_request = requested_copies(text)
        previous_batch = []
        repeats = 0
        completed = False

        try:
            # Also backfill databases created before session_memory was introduced.
            stats.memory_ok = self.memory.try_compact(session_id, turn_id)
            history, summary = self.memory.recall(session_id, turn_id)
            stats.recent_turns = len(history)
            stats.summary_chars = len(encode_json(summary)) if summary else 0
            definitions = self.tools.definitions()
            while True:
                messages = self.context.build(history, current, definitions, summary)
                response = self._complete(messages, definitions, stats)
                step = len(stats.attempts)
                assistant = response.as_message()

                if not response.calls:
                    if not response.text or not response.text.strip():
                        raise ModelError("模型没有返回有效回答。")
                    self.store.save_assistant(
                        turn_id, assistant, response.reasoning_summary, status="completed"
                    )
                    answer = response.text
                    completed = True
                    break

                if step >= self.limits.max_steps:
                    raise ModelError(f"已达到本轮模型调用上限（{self.limits.max_steps} 次）。")
                if len(response.calls) > self.limits.max_tools_per_step:
                    raise ModelError("单批工具调用数量超过限制，整批未执行。")
                if len(traces) + len(response.calls) > self.limits.max_tool_calls:
                    raise ModelError("本轮工具调用总数超过限制，本批未执行。")
                ids = {call.id for call in response.calls}
                if len(ids) != len(response.calls) or seen_ids.intersection(ids):
                    raise ModelError("工具调用 ID 重复，本批未执行。")
                seen_ids.update(ids)
                self.store.save_assistant(turn_id, assistant, response.reasoning_summary)
                current.append(assistant)
                for call in response.calls:
                    trace = self._execute_tool(session_id, turn_id, step, call, added, copy_request)
                    traces.append(trace)
                    if call.name == "todo" and not trace.error:
                        data = trace.result["data"]
                        if data["action"] == "add":
                            item = data["item"]
                            added.setdefault(item["title"], []).append(item["id"])
                    current.append(trace.as_message())
                batch = batch_signature(traces[-len(response.calls):])
                repeats = repeats + 1 if batch == previous_batch else 1
                previous_batch = batch
                if repeats >= 3:
                    raise ModelError("连续三批工具调用的参数与结果均相同，本轮已停止。")
        except (ModelError, ContextLimit) as error:
            answer = self._stopped_message(str(error), traces)
            self.store.save_assistant(
                turn_id, {"role": "assistant", "content": answer}, None, status="failed"
            )
        except KeyboardInterrupt:
            self.store.interrupt_turn(turn_id)
            answer = self._stopped_message("本轮已中断。", traces)

        stats.memory_ok = self.memory.try_compact(session_id, turn_id + 1) and stats.memory_ok
        stats.duration_ms = round((perf_counter() - start) * 1000)
        return TurnResult(answer, tuple(traces), completed, stats)

    def _execute_tool(
        self, session_id: int, turn_id: int, step: int, call: ToolCall,
        added: dict[str, list[int]], copy_request: tuple[str, int] | None,
    ) -> ToolTrace:
        started = perf_counter()

        def record(result: Message) -> ToolTrace:
            elapsed = round((perf_counter() - started) * 1_000)
            trace = ToolTrace(session_id, turn_id, step, call, elapsed, result)
            self.store.record_tool(turn_id, step, call.name, trace.as_message(), elapsed, trace.error)
            return trace

        try:
            with self.store.db:
                try:
                    data = self.tools.execute(session_id, call, added=added, copy_request=copy_request)
                except ToolError:
                    raise
                except Exception:
                    raise ToolError("execution_error", "工具执行失败。") from None
                return record({"ok": True, "data": data})
        except ToolError as error:
            with self.store.db:
                return record({"ok": False, "error": {"code": error.code, "message": str(error)}})

    @staticmethod
    def _stopped_message(reason: str, traces: list[ToolTrace]) -> str:
        completed_actions = []
        for trace in traces:
            if trace.call.name != "todo" or trace.error:
                continue
            data = trace.result["data"]
            if data["action"] in {"add", "complete"}:
                item = data["item"]
                action = "新增" if data["action"] == "add" else "完成"
                completed_actions.append(f"{action}待办 #{item['id']}「{item['title']}」")
        if completed_actions:
            return reason + "\n已保存的操作包括" + "、".join(completed_actions) + "。"
        return reason
