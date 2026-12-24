"""测试：当对话超出 num_ctx 时会发生什么

方法：在超长内容的最开头埋一个暗号，末尾问模型还记不记得。
- 答得出 → 内容完整保留
- 答不出 → 开头被静默丢弃（这就是要验证的）
"""

import _console  # noqa: F401  (Windows 控制台 UTF-8)
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.messages import HumanMessage

from src.agent.llm_factory import create_llm, load_config

SECRET = "紫色犀牛"

cfg = load_config()
num_ctx = cfg["llm"]["profiles"]["ollama"]["num_ctx"]
print(f"当前配置的 num_ctx = {num_ctx}\n")

llm = create_llm(cfg, "ollama")

# 造一段超长内容：暗号在开头，然后是大量填充
filler = "这是一段用来填充上下文的无关内容，目的是把窗口占满。" * 3500
prompt = (
    f"请记住这个暗号：{SECRET}。\n\n"
    f"接下来是一大段无关材料，你只需要读完：\n{filler}\n\n"
    f"问题：我最开始让你记住的暗号是什么？只回答暗号本身。"
)

print(f"发送内容长度: {len(prompt)} 字符（约 {len(prompt)} tokens 量级）")
print(f"这远超 num_ctx={num_ctx}，如果模型能答出暗号说明没截断\n")

t = time.time()
r = llm.invoke([HumanMessage(content=prompt)])
reply = r.content
if isinstance(reply, list):
    reply = " ".join(c.get("text", "") for c in reply if isinstance(c, dict))

print(f"耗时 {time.time() - t:.1f}s")
print(f"模型回答: {reply[:200]}")
print()
if SECRET in reply:
    print(f"✓ 答出了暗号「{SECRET}」→ 开头内容被保留了")
else:
    print(f"✗ 没答出暗号「{SECRET}」→ 开头内容已被静默丢弃")
    print("  注意：没有报错、没有警告，模型自己也不知道丢了东西。")
