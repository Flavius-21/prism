"""把诊断脚本的记忆库指向临时文件

诊断脚本会真的跑一遍 Agent，模型可能顺手调用 log_note / notify 之类的工具，
于是测试数据就写进了 data/events.db —— 那是 Agent 的真实记忆，不该被测试污染。

用法：在 `sys.path.insert(...)` 之后、导入任何 src 模块之前调用一次：

    import _sandbox
    _sandbox.use_temp_memory()

必须在导入 src.memory.store 之前调用，否则全局 store 已经建好了。
"""

import tempfile
from pathlib import Path


def use_temp_memory(label="script"):
    """把全局 store 重定向到临时文件，并返回该路径"""
    from src.memory.store import store

    tmp = Path(tempfile.mkdtemp(prefix=f"pm-{label}-")) / "events.db"
    store.db_path = tmp
    store._init_schema()
    return tmp


def use_temp_state(label="script"):
    """把模块开关状态文件重定向到临时文件，并返回该路径

    和 use_temp_memory 同理：模块开关会持久化到 data/modules.json，
    那是用户的实际选择（比如「视觉模块要开着」），测试跑一遍就把它
    覆盖掉，用户下次启动会发现自己的设置变了，而且不知道为什么。

    还要清掉 manager 里的内存缓存 —— 它有个 _loaded_state 标志，
    不清的话改路径不会生效（数据已经从旧文件读进来了）。
    """
    from src import paths

    tmp = Path(tempfile.mkdtemp(prefix=f"pm-state-{label}-")) / "modules.json"
    paths.MODULES_STATE = tmp

    from src.modules.manager import manager

    manager._enabled.clear()
    manager._loaded_state = False
    return tmp
