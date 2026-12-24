"""常驻模块 - 与 src/tools/ 平行

区分：
  src/tools/    给 LLM 的门面。薄，只做参数转译和结果格式化。
  src/modules/  真正干活的常驻体。持有线程、设备、模型，有 start()/stop()。

工具薄、模块厚。工具若自己加载模型，就会出现「每次调用重新加载」
以及「和常驻循环抢摄像头」这类问题。

## 显式注册，不做插件自动发现

模块数停在个位数。自动发现只会把「为什么这个模块没加载」变成一个
需要调试的问题，而收益是省下几行 import。
"""

#: 核心模块：**每次启动都无条件开**，不受 data/modules.json 里的开关影响。
#:
#: 判据是「没有它就没有交互界面」。当前只有 web（POI 网页界面，也是
#: 应用窗口唯一能打开的东西）。用户的原话是「启动时要有对话窗口及语音模块，
#: 其它模块都给开关」—— 那句话指的是**完整的语音交互**（听到、理解、**并用
#: 语音回答**）。
#:
#: ★ 那条"升级条件"（TTS + `dispatch_to_agent` 落地就把 hearing 加进来）
#:   **已经兑现了**（2026-09-14 接通回答那一轮），而**结论是仍然不加**。
#:   理由换了一条，不是"它还不够格"，而是**麦克风是隐私设备**：
#:   `CORE_MODULES` 的语义是"用户关不掉"，而一个随时在听的麦克风
#:   该不该关得掉，答案只能是"该"。`default_enabled=True` 已经满足
#:   "每次启动默认开着"，用户真想要 `/modules off hearing` 也仍然关得掉 ——
#:   两件事分开才对。
#:   ⇒ 判据本身没变，只是**别再把 hearing 排进这个元组**：那条升级条件
#:     已经用掉了，下一个人照着它去找 bug 会白跑一趟。
#:
#: 为什么不能把 web 也当普通开关：用户某次随手 `/modules off web`，
#: 下次双击启动器就会得到一个**没有任何界面**的 agent，而且不报错。
#: 开关是给「可选能力」用的，不是给入口用的。
CORE_MODULES = ("web",)

#: 「交互窗口」模块 —— 只有启动器（--ui）会开它。
#:
#: 和 CORE_MODULES 的区别：核心模块是**没有就没有界面**的后端服务；
#: 这个是最外面那层壳。它甚至可以没有 —— 关掉窗口后照样能在浏览器里
#: 打开同一个地址。单独一个常量是为了别在 main.py 里散落魔法字符串。
UI_MODULE = "app_window"


def register_builtin():
    """注册内置模块。幂等，重复调用不会重复注册。

    这里**绝不 import cv2/insightface/onnxruntime**。上面 import 的每个
    模块文件本身也不在顶层 import 它们（各自的 check() 用 find_spec 做
    存在性检查，真 import 只发生在 start() 里）。这样才保住
    「装了哪些依赖只影响对应模块」这条性质 —— 没装视觉栈时，
    整个 Agent 照样能起来，只是 vision 模块显示为不可用。
    """
    from src.modules.manager import manager

    if len(manager) > 0:
        return manager

    from src.modules.vision import vision
    manager.register(vision)

    # ★ `hearing` 的 `default_enabled = True`（用户拍板"核心能力默认开"），
    #   但**故意不进 `CORE_MODULES`** —— 判据是「没有它就没有交互界面」，
    #   而 hearing 到现在也仍然不产生**一个新的界面**：它接进了 Ask 那一路，
    #   用的是已经存在的侧栏。更要紧的是**麦克风是隐私设备**：核心模块的
    #   语义是"用户关不掉"，而一个随时在听的麦克风该不该关得掉，答案只能是该。
    #   （原来这里写着一条升级条件"下一轮 TTS + dispatch_to_agent 落地就加进来"——
    #    2026-09-14 那轮两件都落地了，结论是**仍然不加**，理由就是上面这条。
    #    详见 `CORE_MODULES` 上那段。）
    from src.modules.hearing import hearing
    manager.register(hearing)

    from src.modules.web_ui import web_ui
    manager.register(web_ui)

    # 注册顺序 = /modules 的显示顺序。窗口放在最后：它是最外面那层壳，
    # 而且 depends_on=("web",)，启动时 manager 会自己先拉 web
    from src.modules.app_window import app_window
    manager.register(app_window)

    return manager


__all__ = ["CORE_MODULES", "UI_MODULE", "register_builtin"]
