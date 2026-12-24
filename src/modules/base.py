"""模块基类

## 模块 ≠ 工具，这是本项目最重要的一个区分

`src/tools/` 里的是**给 LLM 看的门面**：一个函数、一段说明、几个参数，
调完就返回。它无状态、瞬时、可以随便反复调。

`src/modules/`（这里）里的是**真正干活的常驻体**：它持有线程、摄像头句柄、
模型、端口。它有生命周期，必须能开能关，关了要真的把资源交还系统。

一句话：**工具薄，模块厚。** 工具负责"让模型能问"，模块负责"回答这个问题"。

## 三条必须守住的规则（来自方案第 9 节风险 5）

1. **工具集在进程内恒定。** 模块关掉时，它的工具**不从注册表摘除**，
   而是返回一句可读中文（"视觉模块未启用，请用 /modules on vision 打开"）。
   理由是工具在 `create_agent_graph` 时绑死，中途变更要么重建图、
   要么让模型看到一个漂移的工具列表 —— 对小模型是纯负担。

2. **stop() 必须让资源可被外部获取。** 判据不是"状态字段变成了 stopped"
   （那是自欺），而是三条硬证据：线程数回落 / 外部进程能重新打开摄像头 /
   socket 能重新 bind。daemon 线程看着像停了，设备还占着 —— 这是最容易做假的地方。

3. **状态文件只存 enabled，永不存 running。** 进程崩溃后 `running=true`
   就是一句谎话，下次启动会照着它去信一个根本没在跑的东西。
   `enabled` 是用户意图（持久），`running` 是运行时现实（每次都重新建立）。
"""

from __future__ import annotations


class Module:
    """所有模块的基类

    子类至少要提供 `name`，通常还要重写 `check()` / `start()` / `stop()` /
    `running` / `status()`。
    """

    #: 模块标识，用于 /modules <name> 和状态文件
    name: str = ""

    #: 一句话说明，显示在 /modules 列表里
    description: str = ""

    #: 依赖的其他模块名。启动时会先确保依赖已启动
    depends_on: tuple = ()

    #: 首次运行时的默认开关状态（config 和状态文件都没有时用这个）。
    #: 按方案：核心模块自动启，其余可开关
    default_enabled: bool = False

    #: 这个模块对应的 LLM 工具名。模块关闭时这些工具会返回可读的拒绝语，
    #: 而不是从注册表消失（见文件头规则 1）
    tools: tuple = ()

    # ─────────────── 依赖检查 ───────────────

    @staticmethod
    def check():
        """检查本模块能否运行。返回 (ok, 说明)

        **这里绝不能 import 重库。** 注册阶段就要能回答"这个模块能不能用"，
        但真去 import cv2/insightface 会让启动慢好几秒，还会把模型框架
        拖进根本不用它的进程里。用 importlib.util.find_spec 做存在性检查，
        真正的 import 只发生在 start() 里。

        返回的说明要写清**为什么不能跑、以及怎么办**，不能只说"失败"。
        """
        return True, "就绪"

    # ─────────────── 生命周期 ───────────────

    def start(self, **kwargs):
        """启动。返回 (ok, 说明)

        重复调用应当是安全的：已经在跑就返回 (True, "已在运行")。
        """
        raise NotImplementedError(f"{self.name} 没有实现 start()")

    def stop(self, **kwargs):
        """停止并**真正释放资源**。返回 (ok, 说明)

        见文件头规则 2：判据是外部能拿到资源，不是状态字段。
        重复调用应当幂等。
        """
        raise NotImplementedError(f"{self.name} 没有实现 stop()")

    @property
    def running(self):
        """当前是否真的在运行。

        子类必须给出**真实的**答案 —— 不能是"用户希望它在跑"。
        """
        return False

    # ─────────────── 状态 ───────────────

    def status(self):
        """给 /modules 和网页看的详细状态。返回 dict"""
        return {"running": self.running}

    def describe(self):
        """一行摘要，用于 /modules 列表"""
        mark = "●" if self.running else "○"
        state = "运行中" if self.running else "已停止"
        return f"{mark} {self.name:<10} {state:<6} {self.description}"

    def __repr__(self):
        return f"<Module {self.name} running={self.running}>"
