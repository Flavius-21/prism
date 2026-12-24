"""滑动窗口验证 - 按轮裁剪不会把工具调用拦腰截断

纯离线，不调用模型，秒级出结果。

为什么单独立一个测试：裁剪最容易踩的坑是「按条数切」。一次工具调用是一组
消息（AI 带 tool_calls → Tool 结果 → AI 回复），从中间切下去会留下一个
找不到对应 tool_call 的 ToolMessage，模型会直接报错拒绝请求 —— 而且这种
错误只在特定轮次边界上才出现，跑几次对话未必撞得上。所以要在这里穷举验证。
"""

import _console  # noqa: F401  (Windows 控制台 UTF-8)
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.messages import (  # noqa: E402
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from src.agent.context import trim_history  # noqa: E402

_results = []


def check(name, cond, detail=""):
    _results.append(cond)
    mark = "✓" if cond else "✗"
    print(f"  {mark} {name}")
    if not cond and detail:
        print(f"      {detail}")


def make_turn(n, tool_count=1):
    """造一轮完整对话：用户提问 → N 次工具调用 → 最终回复"""
    calls = [
        {"name": "get_current_time", "args": {}, "id": f"call_{n}_{k}"}
        for k in range(tool_count)
    ]
    msgs = [
        HumanMessage(content=f"第 {n} 轮问题"),
        AIMessage(content="", tool_calls=calls),
    ]
    msgs += [
        ToolMessage(content=f"结果 {c['id']}", tool_call_id=c["id"]) for c in calls
    ]
    msgs.append(AIMessage(content=f"第 {n} 轮回复"))
    return msgs


def build_history(turns, tool_count=1):
    out = []
    for n in range(1, turns + 1):
        out.extend(make_turn(n, tool_count))
    return out


def find_orphans(messages):
    """找出找不到对应 tool_call 的 ToolMessage"""
    seen = set()
    orphans = []
    for m in messages:
        for tc in getattr(m, "tool_calls", None) or []:
            seen.add(tc["id"])
        if isinstance(m, ToolMessage) and m.tool_call_id not in seen:
            orphans.append(m)
    return orphans


def section(title):
    print(f"\n{'─' * 56}\n{title}\n{'─' * 56}")


def main():
    print("滑动窗口验证")
    print("=" * 56)

    # ─── 边界情况 ───
    section("1. 边界情况")

    check("空历史返回空", trim_history([], max_turns=3) == [])

    short = build_history(2)
    check("轮数不足时原样返回", len(trim_history(short, max_turns=5)) == len(short),
          f"得到 {len(trim_history(short, max_turns=5))} 条，期望 {len(short)} 条")

    exact = build_history(3)
    check("轮数刚好等于窗口时原样返回",
          len(trim_history(exact, max_turns=3)) == len(exact),
          f"得到 {len(trim_history(exact, max_turns=3))} 条，期望 {len(exact)} 条")

    # ─── 裁剪数量 ───
    section("2. 裁剪后剩多少")

    for total, window in ((25, 20), (10, 3), (100, 7)):
        msgs = build_history(total)
        got = trim_history(msgs, max_turns=window)
        turns = sum(1 for m in got if isinstance(m, HumanMessage))
        check(f"{total} 轮裁到 {window} 轮 —— 剩 {turns} 轮", turns == window)

    # ─── 关键不变量 ───
    section("3. 关键不变量（工具调用不被截断）")

    for total, window in ((25, 20), (10, 3), (100, 7), (51, 50)):
        got = trim_history(build_history(total), max_turns=window)

        orphans = find_orphans(got)
        check(f"{total}→{window}: 没有孤立的 ToolMessage", not orphans,
              f"发现 {len(orphans)} 条孤立 ToolMessage: "
              f"{[o.tool_call_id for o in orphans]}")

        first_ok = bool(got) and isinstance(got[0], HumanMessage)
        check(f"{total}→{window}: 第一条是用户消息", first_ok,
              f"实际是 {type(got[0]).__name__ if got else '空列表'}")

    # ─── 一轮里多次工具调用 ───
    section("4. 一轮里多次工具调用")

    for tool_count in (1, 2, 3, 5):
        got = trim_history(build_history(30, tool_count=tool_count), max_turns=4)
        orphans = find_orphans(got)
        check(f"每轮 {tool_count} 次工具调用 —— 无孤立 ToolMessage", not orphans,
              f"发现 {len(orphans)} 条")

    # ─── 不修改入参 ───
    section("5. 不修改传入的列表")

    msgs = build_history(30)
    before = len(msgs)
    trim_history(msgs, max_turns=5)
    check("原列表长度不变", len(msgs) == before,
          f"调用前 {before} 条，调用后 {len(msgs)} 条")

    # ─── 首条是系统提示词 ───
    section("6. 首条是系统提示词时")

    with_sys = [SystemMessage(content="你是助手")] + build_history(30)
    got = trim_history(with_sys, max_turns=5)
    check("不把系统提示词留在残片里（否则会和本轮注入的重复）",
          not any(isinstance(m, SystemMessage) for m in got),
          "裁剪后的片段里仍带 SystemMessage")
    check("系统提示词场景下同样无孤立 ToolMessage", not find_orphans(got))

    # ─── 汇总 ───
    passed = sum(_results)
    total_n = len(_results)
    print("\n" + "=" * 56)
    if passed == total_n:
        print(f"✅ 全部通过：{passed}/{total_n}")
        return 0
    print(f"❌ 失败 {total_n - passed} 项：通过 {passed}/{total_n}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
