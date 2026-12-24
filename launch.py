"""Personal Machine Agent 启动器 —— 双击这个文件（或它的桌面快捷方式）

它会一次拉起两个窗口：
  · POI 应用窗口（Edge --app，无地址栏）—— 主交互界面
  · 这个终端（REPL + 日志）
两者共用**同一个 Agent 和同一段对话上下文**（src/conversation.py），
所以在边栏问的事终端知道，反之亦然。

关掉应用窗口 = 整个 agent 退出；终端里 /quit 也一样。

## 它比直接双击 main.py 多做的四件事

1. **钉住工作目录。** 快捷方式启动时的「当前目录」不一定是项目目录，
   相对路径会散架 —— 这个坑本项目已经踩过一次（见 src/paths.py 文件头）。

2. **单实例。** 第二次双击时 8765 端口已被占用。与其让用户盯着一个
   「端口被占用」去猜，不如直接说「已经在跑了，要用就打开这个地址」。
   为什么不重复启动：不同进程 = 不同的大脑、不同的对话上下文，
   还会来抢摄像头。

3. **崩了不消失。** python.exe 的控制台窗口会随进程退出立刻关闭，
   启动失败的报错一闪而过。这里把回溯写进 data/logs/ 并停住等回车。

4. **报错说人话。** 比如用系统 Python 启动导致缺依赖时，
   直接指出该用 venv 里那个解释器。

用法：
    python launch.py                  带应用窗口启动
    python launch.py --no-ui          只要终端 REPL（排查问题时用）
    python launch.py --llm deepseek   其余参数原样透传给 main.py
"""

import os
import sys
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# 工作目录必须在 import 任何 src 模块之前钉死：src/paths.py 里那些绝对路径
# 是按 __file__ 算的，不受影响，但快照、模型缓存这类第三方库的落点看 CWD
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

# Windows 控制台默认 GBK，中文和 ✓ ✗ 会抛 UnicodeEncodeError 打断启动
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            pass


def build_args(argv):
    """把启动器的参数翻译成 main.py 的参数

    --no-ui 是启动器自己的开关，不是 main.py 的参数，必须摘掉 ——
    不摘的话 main.py 的 argparse 会直接报错退出。
    默认补 --ui：双击启动器要的就是那个窗口。
    """
    args = [a for a in argv if a != "--no-ui"]
    if "--no-ui" not in argv:
        args.append("--ui")
    return args


def already_running() -> bool:
    """已经有 agent 在跑吗？

    判据是 8765 能不能 bind —— 和 web_ui 里「真的释放了端口吗」用的是
    同一个判据。不去查进程名：那东西在 Windows 上又慢又不准，
    而且「有个叫 python.exe 的进程」根本不等于「agent 在跑」。
    """
    from src.modules.web_ui import BIND_HOST, DEFAULT_PORT, port_in_use

    if not port_in_use(BIND_HOST, DEFAULT_PORT):
        return False

    print(f"""
⚠️  已经有一个 Agent 在运行（{BIND_HOST}:{DEFAULT_PORT} 已被占用）。

    这里不重复启动：另起一个进程就是另一个大脑、另一份对话上下文，
    还会来抢摄像头 —— 表现是「它怎么忘了刚才说的话」。

    要用正在跑的那个：  打开 http://{BIND_HOST}:{DEFAULT_PORT}
    要重开一个：        先在它的终端里 /quit，或关掉它的应用窗口
""")
    return True


def write_crash_log(text: str):
    """把回溯落盘。双击启动时控制台会随进程消失，落盘是唯一的线索"""
    from src import paths

    paths.LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = paths.LOG_DIR / f"launch-error-{datetime.now():%Y%m%d-%H%M%S}.log"
    path.write_text(text, encoding="utf-8")
    return path


def pause(message="按回车关闭窗口…") -> None:
    """停住等真人看一眼。非交互（管道 / 重定向）时绝不调用 input，
    否则会把脚本卡死在一个没人能按的回车上。"""
    if not sys.stdin or not sys.stdin.isatty():
        return
    try:
        input(f"\n{message}")
    except (EOFError, KeyboardInterrupt):
        pass


def main() -> int:
    if already_running():
        pause()
        return 1

    from main import main as agent_main

    try:
        return agent_main(build_args(sys.argv[1:]))
    except KeyboardInterrupt:
        # main.py 的输入循环自己处理 Ctrl-C，能漏到这里的是启动阶段被打断
        print("\n👋 已中断")
        return 130
    except Exception as e:
        text = traceback.format_exc()
        print(text)

        if isinstance(e, ModuleNotFoundError):
            print(f"\n💡 缺依赖 {e.name!r}。如果你是用系统 Python 启动的，"
                  f"换项目的虚拟环境试试：\n   {ROOT / 'venv' / 'Scripts' / 'python.exe'} launch.py")

        try:
            path = write_crash_log(text)
            print(f"\n❌ 启动失败，完整回溯已写入: {path}")
        except Exception as log_error:
            print(f"\n❌ 启动失败（日志也写不成: {type(log_error).__name__}: {log_error}）")

        pause()
        return 1


if __name__ == "__main__":
    sys.exit(main())
