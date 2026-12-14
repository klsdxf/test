from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from contextlib import closing
from datetime import datetime

from .model import ChatCompletionsModel, encode_json
from .runtime import Runtime, ToolTrace, TurnResult
from .storage import Store
from .tools import MAX_SQLITE_INTEGER, make_registry

COMMANDS = ":new <名称>   :sessions   :switch <ID>   :quit"


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("请输入正整数。")
    return number


def nonnegative_int(value: str) -> int:
    number = int(value)
    if not 0 <= number <= MAX_SQLITE_INTEGER:
        raise argparse.ArgumentTypeError("请输入有效的非负整数。")
    return number


def session_number(value: str) -> int:
    number = positive_int(value)
    if number > MAX_SQLITE_INTEGER:
        raise argparse.ArgumentTypeError("会话 ID 超出范围。")
    return number


def trace_arguments(trace: ToolTrace) -> str:
    """Only show known operation names and numeric todo references."""
    if trace.error:
        return "[hidden]"
    args = json.loads(trace.call.arguments)
    safe = {}
    for key in ("action", "operation", "id", "after_id", "query", "title", "a", "b"):
        if key in args:
            safe[key] = args[key] if key in ("action", "operation", "id", "after_id") else "***"
    return encode_json(safe)[:120]


def print_trace(trace: ToolTrace) -> None:
    status = "error" if trace.error else "ok"
    detail = f" {trace.error}" if trace.error else ""
    print(
        f"[trace] session={trace.session_id} turn={trace.turn_id} step={trace.step} "
        f"call={encode_json(trace.call.id)[1:-1][:80]} tool={encode_json(trace.call.name)[1:-1][:64]} "
        f"status={status} arguments={trace_arguments(trace)} duration={trace.duration_ms}ms{detail}"
    )


def print_turn(result: TurnResult, budget: int) -> None:
    stats = result.stats
    print(f"[memory] session={stats.session_id} turn={stats.turn_id} "
          f"recent_turns={stats.recent_turns} summary_chars={stats.summary_chars}")
    for attempt in stats.attempts:
        print(f"[model] step={attempt.step} context={attempt.context_chars}/{budget} "
              f"duration={attempt.duration_ms}ms outcome={attempt.outcome}")
        for trace in result.traces:
            if trace.step == attempt.step:
                print_trace(trace)
    print(f"[turn] completed={result.completed} model_calls={len(stats.attempts)} "
          f"retries={stats.retries} tool_calls={len(result.traces)} duration={stats.duration_ms}ms")


def interact(store: Store, runtime: Runtime, active_id: int, show_trace: bool) -> None:
    print(COMMANDS)
    while True:
        try:
            text = input(f"[{active_id}] 你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not text:
            continue

        command, _, argument = text.partition(" ")
        argument = argument.strip()
        if command == ":quit":
            return
        if command == ":new":
            if not argument or len(argument) > 80:
                print("用法 :new <名称>，名称最长 80 个字符。")
                continue
            active_id = store.create_session(argument)
            print(f"已进入会话 #{active_id} {argument}")
        elif command == ":sessions":
            for session in store.sessions():
                active = "*" if session["id"] == active_id else " "
                print(f"{active} #{session['id']} {session['name']}")
        elif command == ":switch":
            try:
                new_id = session_number(argument)
            except (ValueError, argparse.ArgumentTypeError):
                print("用法 :switch <会话 ID>")
                continue
            session = store.session(new_id)
            if session is None:
                print(f"找不到会话 #{new_id}。")
                continue
            active_id = new_id
            print(f"已进入会话 #{active_id} {session['name']}")
        elif command.startswith(":"):
            print(COMMANDS)
        else:
            result = runtime.run_turn(active_id, text)
            if not result.stats.memory_ok:
                print("历史摘要更新失败，原始对话仍保留，下轮将重试。", file=sys.stderr)
            if show_trace:
                print_turn(result, runtime.limits.context_budget)
            print(f"Agent> {result.answer}")


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m mini_agent", description="运行最小可用 Agent。")
    parser.add_argument("--db", default="agent.db", help="SQLite 数据库文件。")
    parser.add_argument("--session", type=session_number, help="启动时打开已有会话 ID。")
    parser.add_argument("--trace", action="store_true", help="每轮结束后显示工具执行记录。")
    parser.add_argument("--max-steps", type=positive_int, default=8, help="每轮模型调用上限。")
    parser.add_argument("--max-tools-per-step", type=positive_int, default=5, help="单批工具调用上限。")
    parser.add_argument("--max-tool-calls", type=positive_int, default=15, help="每轮工具总数上限。")
    parser.add_argument("--max-retries", type=nonnegative_int, default=2, help="每轮模型重试次数上限。")
    parser.add_argument("--recent-turns", type=nonnegative_int, default=6, help="保留的近期完整回合数。")
    parser.add_argument(
        "--context-budget", type=positive_int, default=12_000, help="上下文字符预算。"
    )
    args = parser.parse_args()

    base_url = os.environ.get("LLM_BASE_URL", "").strip()
    model_name = os.environ.get("LLM_MODEL", "").strip()
    if not base_url or not model_name:
        parser.error("请设置 LLM_BASE_URL 和 LLM_MODEL。鉴权密钥使用 LLM_API_KEY。")
    try:
        model = ChatCompletionsModel(base_url, model_name, os.environ.get("LLM_API_KEY", "").strip())
    except ValueError:
        parser.error("请检查 LLM_BASE_URL，填写服务商的 HTTP(S) API 根地址。")

    try:
        with closing(Store(args.db)) as store:
            if args.session is not None:
                if store.session(args.session) is None:
                    print(f"找不到会话 #{args.session}。", file=sys.stderr)
                    return 1
                active_id = args.session
            else:
                active_id = store.create_session(datetime.now().strftime("会话 %Y-%m-%d %H:%M:%S"))
            runtime = Runtime(
                model, store, make_registry(store),
                max_steps=args.max_steps, context_budget=args.context_budget,
                max_tools_per_step=args.max_tools_per_step, max_tool_calls=args.max_tool_calls,
                max_retries=args.max_retries, recent_turns=args.recent_turns,
            )
            interact(store, runtime, active_id, args.trace)
    except sqlite3.Error as error:
        print(f"数据库操作失败。{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
