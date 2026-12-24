"""关掉终端窗口 = 干净退出 —— 与 Windows 接线的那一小块

## 为什么单独一个模块

这段东西**没有任何 agent 依赖**（只用 ctypes），而有两个程序要用它：
agent 的 `launch.py`/`main.py` 那条路，和独立录入程序 `enroll.py` 那条路。

放在 `main.py` 里就得让 `enroll.py` 去 `import main` —— 而 `main.py`
第 18 行起就 import 了 `src.conversation` 和 `src.tools`，也就是把整个
agent 拉进录入程序的进程里。那正是 `src/web/enroll_app.py` 文件头
花了很长一段说明要避免的事（两套模型、两个摄像头句柄，而摄像头在
Windows 上是独占的）。

⇒ 抽出来。`main.py` 仍然 **re-export** 这几个名字，所以
`agent_main.make_close_handler` 这类现成的调用点与断言一行都不用改
（同 `src/audio/voiceprint.py` 从 `src.vectors` 再导出的做法）。

## 不装会怎样

关控制台 = 进程被系统直接结束：`atexit` 不跑。端口和设备句柄由系统回收
（这部分本来就没问题），但**窗口会变成孤儿留在屏幕上** —— 看起来像
「关了终端程序还在跑」。孤儿窗口要等下次启动的 `kill_leftovers` 才被收掉。

## 时间预算

系统给处理函数的默认时限约 5 秒，返回后进程就被结束。所以清理必须
**同步做完**（不能丢给别的线程等它慢慢收）。
"""

import ctypes
from ctypes import wintypes

#: 控制台事件码（wincon.h 里的 CTRL_CLOSE_EVENT）。点 ✕、右键关闭、
#: 注销、关机都算这一个。Ctrl-C 是 CTRL_C_EVENT，不走这里
CTRL_CLOSE_EVENT = 2

#: 必须保住回调的引用：WINFUNCTYPE 包装出来的对象一旦被回收，系统下次送来
#: 控制台事件就会跳进已释放的内存（表现为关窗口时崩一下，而不是干净退出）
HANDLERS = []


def make_close_handler(on_close):
    """构造控制台事件的处理逻辑

    和 Windows 接线分开，这段逻辑才能被测试直接调 —— 真的 CTRL_CLOSE_EVENT
    只能在人工点 ✕ 时产生，没法自动化。

    返回 False 表示「不处理」：Ctrl-C 要交回 Python，那是 KeyboardInterrupt，
    REPL 自己会走正常退出路径。
    """
    def _handler(event):
        if event != CTRL_CLOSE_EVENT:
            return False
        try:
            on_close()
        except Exception:
            # 清理里出错也得返回 True —— 返回 False 会让系统再走一遍默认处理
            # （直接杀），那连已经做成的部分都白做了
            import traceback

            traceback.print_exc()
        return True

    return _handler


def install_console_close_handler(on_close):
    """关掉终端窗口时也干净退出，返回注册成功的处理函数（失败返回 None）

    ★ 先看 `make_close_handler` 上面那段，这里是**接线**那半。
      注册不上（管道启动、没有控制台）就返回 None，调用方据此知道
      "这条路没人管"，而不是以为装上了。
    """
    try:
        routine = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)
        kernel32 = ctypes.windll.kernel32
    except Exception:                                               # noqa: BLE001
        return None

    handler = routine(make_close_handler(on_close))
    HANDLERS.append(handler)                # 见 HANDLERS 的说明
    if not kernel32.SetConsoleCtrlHandler(handler, True):
        HANDLERS.remove(handler)
        return None
    return handler
