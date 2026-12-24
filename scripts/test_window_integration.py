"""滑动窗口与 Agent 的联合验证

test_context_window.py 证明了裁剪本身不切断工具调用，但那只是拿假消息
做的纯逻辑验证，证明不了「裁剪后的历史真的喂给 LangGraph 不会炸」——
比如裁剪会不会让 state 里的消息对不上号、下一轮 invoke 会不会报错。

这个脚本补上这一环：走 main.py 里那条一模一样的路径（append → trim →
invoke → 用返回值覆盖 history），窗口故意开成 2 轮，跑 5 轮逼它反复裁剪。
"""

import _console  # noqa: F401  (Windows 控制台 UTF-8)
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _sandbox  # noqa: E402

_sandbox.use_temp_memory("test_window")  # 不污染真实记忆库

from langchain_core.messages import HumanMessage, ToolMessage  # noqa: E402

import main as app  # noqa: E402
from src.agent.context import trim_history  # noqa: E402
from src.agent.graph import create_agent_graph  # noqa: E402
from src.agent.llm_factory import create_llm, load_config  # noqa: E402
from src.tools.registry import registry  # noqa: E402

WINDOW = 2  # 故意开得很小，5 轮里会触发多次裁剪

QUESTIONS = [
    "现在几点？",
    "帮我记一下：周五要交报告。",
    "查一下最近的记录。",
    "今天是几号？",
    "现在在场的有人吗？",
]


def find_orphans(messages):
    seen, orphans = set(), []
    for m in messages:
        for tc in getattr(m, "tool_calls", None) or []:
            seen.add(tc["id"])
        if isinstance(m, ToolMessage) and m.tool_call_id not in seen:
            orphans.append(m.tool_call_id)
    return orphans


def main():
    cfg = load_config()
    app.setup_tools()
    tools = registry.to_langchain_tools()
    agent = create_agent_graph(llm=create_llm(cfg, "ollama"), tools=tools)

    print(f"\n窗口大小: {WINDOW} 轮 | 提问 {len(QUESTIONS)} 轮")
    print("=" * 60)

    history = []
    failures = []

    for i, q in enumerate(QUESTIONS, 1):
        # ── 与 main.py 完全一致的处理路径 ──
        history.append(HumanMessage(content=q))
        history = trim_history(history, max_turns=WINDOW)

        try:
            result = agent.invoke({"messages": list(history), "tool_results": []})
        except Exception as e:
            failures.append(f"第 {i} 轮 invoke 抛异常: {type(e).__name__}: {e}")
            print(f"\n  ✗ 第 {i} 轮 invoke 失败: {type(e).__name__}: {e}")
            break

        history = result["messages"]

        turns = sum(1 for m in history if isinstance(m, HumanMessage))
        called = [
            tc["name"] for m in history for tc in (getattr(m, "tool_calls", None) or [])
        ]
        reply = str(result["messages"][-1].content)

        print(f"\n  第 {i} 轮 ✓  历史 {len(history)} 条 / {turns} 轮"
              f"  工具: {called or '（未调用）'}")
        print(f"      问: {q}")
        print(f"      答: {reply[:110].strip()}")

        if turns > WINDOW:
            failures.append(f"第 {i} 轮结束后历史有 {turns} 轮，超过窗口 {WINDOW}")
        orphans = find_orphans(history)
        if orphans:
            failures.append(f"第 {i} 轮出现孤立 ToolMessage: {orphans}")

    print("\n" + "=" * 60)
    if failures:
        print(f"❌ {len(failures)} 项失败：")
        for f in failures:
            print(f"   · {f}")
        return 1

    print(f"✅ 全部通过：{len(QUESTIONS)} 轮对话中反复裁剪，"
          f"未出现 invoke 异常 / 超窗口 / 孤立 ToolMessage")
    return 0


if __name__ == "__main__":
    sys.exit(main())
