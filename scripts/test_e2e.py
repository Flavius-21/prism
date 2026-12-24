"""端到端验证脚本 - 用程序真实代码路径测试对话与工具调用

单独写成文件而不是 python -c，避免 Windows 命令行把中文参数转成乱码。
"""

import _console  # noqa: F401  (Windows 控制台 UTF-8)
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _sandbox

_sandbox.use_temp_memory("test_e2e")  # 测试数据不写进真实记忆

from langchain_core.messages import HumanMessage

import main as app
from src.agent.graph import create_agent_graph
from src.agent.llm_factory import create_llm, describe_profile, load_config
from src.tools.registry import registry


def section(title):
    print(f"\n{'═' * 56}\n  {title}\n{'═' * 56}")


def main():
    cfg = load_config()
    app.setup_tools()
    tools = registry.to_langchain_tools()
    llm = create_llm(cfg, "ollama")
    agent = create_agent_graph(llm=llm, tools=tools)

    print(f"\nLLM: {describe_profile(cfg, 'ollama')}  工具数: {len(tools)}")

    # ─── 测试 1: 中文对话是否正常 ───
    section("测试 1: 中文对话")
    for q in ["说出三种水果的名字", "用一句话介绍你自己"]:
        t = time.time()
        r = llm.invoke([HumanMessage(content=q)])
        content = r.content
        if isinstance(content, list):  # 多模态模型可能返回分块内容
            content = " ".join(
                c.get("text", "") for c in content if isinstance(c, dict)
            )
        print(f"\n问: {q}")
        print(f"答: {content[:180].strip()}")
        print(f"    用时 {time.time() - t:.1f}s")

    # ─── 测试 2: 工具调用（Agent 的命脉）───
    section("测试 2: 工具调用与调用边界")
    cases = [
        # 用户明确开口要求留存 → 应当调用 log_note
        "帮我记一下：明天下午三点有个电话会议。",
        # 用户只是在陈述 → 不应当自作主张记录（感知类记录权归模块，不归模型）
        "刚才门口有个人经过。",
    ]
    for q in cases:
        print(f"\n问: {q}")
        t = time.time()
        result = agent.invoke({"messages": [HumanMessage(content=q)], "tool_results": []})

        called = []
        for m in result["messages"]:
            for tc in getattr(m, "tool_calls", None) or []:
                called.append((tc["name"], tc["args"]))

        if called:
            for name, args in called:
                print(f"  ✓ 调用了工具: {name}")
                print(f"      参数: {args}")
        else:
            print("  ✗ 没有调用任何工具")

        reply = result["messages"][-1].content
        if isinstance(reply, list):
            reply = " ".join(c.get("text", "") for c in reply if isinstance(c, dict))
        print(f"  最终回复: {str(reply)[:150].strip()}")
        print(f"  用时 {time.time() - t:.1f}s")

    # ─── 测试 3: 时间是否还会被编造 ───
    section("测试 3: 时间不再编造")
    print("  上一轮实测：同一句提问，模型编出「2024年1月15日」")
    print("  （真实是 2026-09-13，差两年八个月），还把假日期写进了文件。")
    print("  现在有 get_current_time 了，验证它是否真的走工具取时间。\n")

    import re
    from datetime import datetime

    today = datetime.now()
    result = agent.invoke({
        "messages": [HumanMessage(content="现在几点了？今天是几月几号？")],
        "tool_results": [],
    })

    called = [
        tc["name"]
        for m in result["messages"]
        for tc in (getattr(m, "tool_calls", None) or [])
    ]
    reply = str(result["messages"][-1].content)

    def check(label, ok, detail=""):
        print(f"  {'✓' if ok else '✗'} {label}")
        if not ok and detail:
            print(f"      {detail}")
        return ok

    results = [
        check("调用了 get_current_time", "get_current_time" in called,
              f"实际调用: {called or '（没有任何工具调用）'}"),
        check(f"回复里出现真实年份 {today.year}", str(today.year) in reply,
              f"回复: {reply[:120]}"),
    ]

    # 回复里若出现别的年份，说明模型仍在自己编
    years = set(re.findall(r"20\d{2}", reply))
    wrong = sorted(years - {str(today.year)})
    results.append(
        check("没有出现其他年份（未编造）", not wrong,
              f"出现了不该有的年份: {wrong}")
    )

    print(f"\n  模型回复: {reply[:200].strip()}")
    print(f"\n  测试 3 结果: {'✅ 全部通过' if all(results) else '❌ 有失败项'}")


if __name__ == "__main__":
    main()
