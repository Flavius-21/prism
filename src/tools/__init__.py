"""工具包 - 给 LLM 的门面

这里原本是空的，加载逻辑写在 main.py 里。移到此处是因为**现在有两个入口**
（CLI 和网页边栏），两边都需要同一份工具集 —— 复制一份迟早会漂移，
而漂移的表现是「网页里能用的工具 CLI 里没有」这种难查的不一致。
"""

import importlib

#: 工具模块清单。显式列出，不做自动发现 —— 工具数停在个位数，
#: 自动发现只会把「为什么这个工具没注册上」变成需要调试的问题
TOOL_MODULES = [
    ("src.tools.system_tools", "系统（时间等本机事实）"),
    ("src.tools.memory_tools", "记忆（事件 / 人物 / 规则）"),
    ("src.tools.sensor_tools", "传感器（摄像头 / 麦克风）"),
    ("src.tools.vision_tools", "视觉（人脸 / 物体检测）"),
    ("src.tools.hearing_tools", "听觉（语音识别 / 声纹）"),
    ("src.tools.action_tools", "行动（通知 / 文件）"),
]


def load_all(verbose=True):
    """加载全部工具模块，触发注册

    逐个独立加载：某个模块因依赖未安装而失败时，只影响它自己注册的工具，
    不影响其他工具和 Agent 的启动。这条性质很重要 —— 它保证了
    「没装视觉栈」不会让整个 Agent 起不来。

    Returns:
        (已注册工具名列表, [(模块标签, 异常), ...])
    """
    from src.tools.registry import registry

    failed = []
    for module_path, label in TOOL_MODULES:
        try:
            importlib.import_module(module_path)
        except Exception as e:
            failed.append((label, e))

    if verbose and failed:
        for label, e in failed:
            print(f"  ⚠️  {label} 加载失败（不影响其他工具）: "
                  f"{type(e).__name__}: {e}")

    return list(registry.all().keys()), failed


__all__ = ["load_all", "TOOL_MODULES"]
