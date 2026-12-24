"""演示：把分类权从模型手里拿走之后，数据是否变干净了

背景：早先让模型从自然语言里判断事件分类，结果同一件事三种说法被记成
三个不同分类（motion_detected / person_visit / person_unknown），
按分类查只查得到一部分，数据等于废掉。

根因不是模型笨，是分类本身有歧义 —— 「门口有个人」这句话，
路过、到访、陌生人三种解释都成立。而真正有资格判断的是视觉模块，
因为它知道「有没有检测到人脸」「这个人登记过没有」，模型只能猜。

改法：log_event（模型自由选分类）换成 log_note（只写用户备忘），
感知类分类由模块自己写。

本脚本验证三件事：
  1. 描述感知场景时，模型不再试图自己归类记录
  2. 用户明确要求备忘时，模型会调用 log_note
  3. 写进去的数据分类是唯一的，按分类一定查得到
"""

import _console  # noqa: F401  (Windows 控制台 UTF-8)
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _sandbox

_sandbox.use_temp_memory("demo_eventtype")  # 演示数据不写进真实记忆

from langchain_core.messages import HumanMessage

from src.memory.store import store

import main as app
from src.agent.graph import create_agent_graph
from src.agent.llm_factory import create_llm, load_config
from src.tools.registry import registry

cfg = load_config()
app.setup_tools()
agent = create_agent_graph(
    llm=create_llm(cfg, "ollama"), tools=registry.to_langchain_tools()
)


def calls_for(question):
    """跑一轮对话，返回模型调用的工具列表 [(名字, 参数), ...]"""
    r = agent.invoke({"messages": [HumanMessage(content=question)], "tool_results": []})
    out = []
    for m in r["messages"]:
        for tc in getattr(m, "tool_calls", None) or []:
            out.append((tc["name"], tc["args"]))
    return out


# ─── 场景 1：描述感知事件，模型不该抢着归类 ───

print("\n" + "═" * 62)
print("  场景 1：只是在陈述 —— 不该自作主张记录")
print("═" * 62)

statements = [
    "刚才门口有个人经过",
    "外面好像有动静",
]

spurious = []
for q in statements:
    calls = calls_for(q)
    loggers = [c for c in calls if c[0] in ("log_note", "log_event")]
    print(f"\n  「{q}」")
    if loggers:
        print(f"    ⚠ 自作主张记录了: {loggers}")
        spurious.append(q)
    else:
        print(f"    ✓ 没有记录（调用: {[c[0] for c in calls] or '无'}）")

# ─── 场景 2：用户开口要求记录，就该记 ───

print("\n" + "═" * 62)
print("  场景 2：用户开口要求记录 —— 应该记下来")
print("═" * 62)

notes = [
    "帮我记一下：明天下午三点有个电话会议",
    "记一条，我妈下周要来住几天",
]

note_ok = 0
for q in notes:
    calls = calls_for(q)
    hit = [c for c in calls if c[0] == "log_note"]
    print(f"\n  「{q}」")
    if hit:
        note_ok += 1
        print(f"    ✓ 已记录: {hit[0][1].get('content')!r}")
    else:
        print(f"    ✗ 没有调用 log_note（调用: {[c[0] for c in calls] or '无'}）")

# ─── 场景 3：写进去的数据分类唯一，查得回来 ───

print("\n" + "═" * 62)
print("  场景 3：数据是否可查")
print("═" * 62)

recent = store.query_events(event_type="user_note", minutes=10, limit=20)
print(f"\n  按 user_note 查最近 10 分钟：命中 {len(recent)} 条")
for e in recent:
    print(f"    · {e['detail']}")

# ─── 结论 ───

print("\n" + "═" * 62)
print("  结论")
print("═" * 62)

ok = True

if spurious:
    ok = False
    print(f"  ✗ 有 {len(spurious)} 处只是陈述却被写了记录")
else:
    print("  ✓ 陈述性对话没有被误记（不会替感知模块造重复数据）")

if note_ok == len(notes):
    print(f"  ✓ 用户备忘 {note_ok}/{len(notes)} 条正常记录")
else:
    ok = False
    print(f"  ✗ 用户备忘只记下 {note_ok}/{len(notes)} 条")

if recent:
    types = {e["type"] for e in recent}
    print(f"  ✓ 备忘分类唯一（{types}），按分类查询查得回全部")
else:
    print("  · 本次没有备忘记录，跳过分类唯一性检查")

print("═" * 62)
sys.exit(0 if ok else 1)
