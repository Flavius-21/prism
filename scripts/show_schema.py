"""打印实际发给 LLM 的工具定义，看看模型到底能看到什么"""

import _console  # noqa: F401  (Windows 控制台 UTF-8)
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _sandbox

_sandbox.use_temp_memory("show_schema")  # 测试数据不写进真实记忆

import main as app
from src.tools.registry import registry

app.setup_tools()
tools = registry.to_langchain_tools()

print("\n" + "═" * 60)
print("  LLM 实际收到的工具定义")
print("═" * 60)

for t in tools:
    spec = t.args_schema.model_json_schema()
    print(f"\n【{t.name}】")
    print(f"  说明: {t.description}")
    print("  参数:")
    props = spec.get("properties", {})
    if not props:
        print("    (无)")
    for pname, pspec in props.items():
        desc = pspec.get("description", "")
        desc_show = f'  说明="{desc}"' if desc else '  说明=""   ← 空的'
        print(f"    - {pname} (类型: {pspec.get('type', '?')}){desc_show}")
