"""估算一次 LLM 调用的固定开销（系统提示 + 工具定义）"""

import _console  # noqa: F401  (Windows 控制台 UTF-8)
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _sandbox

_sandbox.use_temp_memory("count_tokens")  # 测试数据不写进真实记忆

import main as app
from src.tools.registry import registry

app.setup_tools()
tools = registry.to_langchain_tools()

# 还原实际发给模型的工具定义 JSON
tool_json = [
    {
        "type": "function",
        "function": {
            "name": t.name,
            "description": t.description,
            "parameters": t.args_schema.model_json_schema(),
        },
    }
    for t in tools
]
blob = json.dumps(tool_json, ensure_ascii=False)

# graph.py 里的系统提示词
system_prompt = """你是 Personal Machine，一个运行在用户电脑上的智能助手。

你可以通过工具感知环境（摄像头、麦克风）并执行操作（通知、记录）。

工作原则：
1. 用户给你指令时，分析需要调用哪些工具
2. 调用工具获取信息，汇总结果后回复用户
3. 对于涉及隐私的操作（如拍照、录音），先确认用户意图
4. 简洁回复，不要冗余解释
"""


def rough_tokens(text):
    """粗略估算：中文字符约 1 token，英文约 4 字符 1 token"""
    cjk = sum(1 for c in text if "一" <= c <= "鿿")
    other = len(text) - cjk
    return int(cjk * 1.0 + other / 4)


print("═" * 56)
print("  每次 LLM 调用的固定开销")
print("═" * 56)
print(f"  工具定义 JSON : {len(blob):>6} 字符  ≈ {rough_tokens(blob):>5} tokens")
print(f"  系统提示词    : {len(system_prompt):>6} 字符  ≈ {rough_tokens(system_prompt):>5} tokens")
print(f"  工具数量      : {len(tools)} 个")
print()
total = rough_tokens(blob) + rough_tokens(system_prompt)
print(f"  固定部分合计  : ≈ {total} tokens（每次调用都要发）")
print()
print("  注: 当前工具参数字段说明为空，补齐说明后这个数字会明显变大。")
print("═" * 56)
