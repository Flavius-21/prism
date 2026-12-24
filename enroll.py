"""人物档案录入程序 —— 双击这个文件（或它的桌面快捷方式）

它会拉起一个**独立的小窗口**（Edge --app，无地址栏），在里面录入
照片（人脸）+ 音频（声纹）+ 个人信息，写进**同一个** `data/events.db`。

## 它和 agent 是两回事

**不启动 agent，也不碰 agent 的界面。** 自己的 FastAPI（端口 8766）、
自己的 Edge profile（`data/profile-editor`）、自己的模型槽。
所以「录个人」不必以启动整个 agent 为代价，也不要求人站在摄像头前。

★ 两边可以**同时开着**：profile 目录名互不为子串（`enroll_window.py`
  文件头那段就是为这件事写的），`data/events.db` 用 `busy_timeout` 让写
  排队而不是报错。

## 它比直接 `python -m src.web.enroll_app` 多做的四件事

1. **钉住工作目录。** 快捷方式启动时的「当前目录」不一定是项目目录，
   相对路径会散架 —— 这个坑本项目已经踩过一次（见 `src/paths.py` 文件头）。

2. **单实例。** 第二次双击时 8766 已被占用。与其让用户猜「端口被占用」
   是什么，不如直接说「已经在跑了」。（两个录入程序同时开不会坏数据，
   但会各持一份模型、各占一份内存，而它没有任何用处。）

3. **崩了不消失。** python.exe 的控制台窗口随进程退出立刻关闭，
   启动失败的报错一闪而过。这里把回溯写进 `data/logs/` 并停住等回车。

4. **关哪个窗口都干净退出。** 关录入窗口 = 退出；关终端窗口也退出
   （否则会留下一个连不上服务器的孤儿 Edge 窗口 —— `src/console.py`）。

用法：
    python enroll.py                    带窗口启动
    python enroll.py --no-ui            只起服务，自己在浏览器里开（排查用）
    python enroll.py --port 8790        换个端口（端口被别的程序占着时）
"""

import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# 工作目录必须在 import 任何 src 模块之前钉死：src/paths.py 里那些绝对路径
# 是按 __file__ 算的，不受影响，但模型缓存这类第三方库的落点看 CWD
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

# Windows 控制台默认 GBK，中文和 ✓ ✗ 会抛 UnicodeEncodeError 打断启动
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            # ★ `line_buffering=True`：输出被重定向到文件时（用户报障时那份
            #   `> 日志.txt`，或用别的程序拉起它），stdout 默认是**块缓冲** ——
            #   启动那几行会卡在缓冲区里，程序一崩，日志是**空的**。
            #   实测过：`enroll.py --no-ui > /tmp/x.log` 之后 log 里一个字都没有。
            #   控制台下本来就是行缓冲，所以这一句在正常使用时没有副作用。
            _stream.reconfigure(encoding="utf-8", errors="replace",
                                line_buffering=True)
        except (ValueError, OSError):
            pass

#: 当前窗口。**模块级**，因为控制台事件处理函数拿不到局部变量
_window = {"w": None}


def build_args(argv):
    """把 `--no-ui` 摘出来，剩下的原样传给 `parse_port`。

    摘干净是必须的：`--no-ui` 是启动器自己的开关，留在里面 `parse_port`
    会拿它当"认不出的参数"报错退出（同 `launch.py` 的 `build_args`）。
    """
    rest, ui = [], True
    for a in argv:
        if a == "--no-ui":
            ui = False
        else:
            rest.append(a)
    return rest, ui


def parse_port(args):
    """从参数里取端口。没给就用 `enroll_app.DEFAULT_PORT`。

    不用 argparse：这里只有一个选项，而 argparse 出错时会自己 sys.exit 并
    打一段 usage —— 双击启动时那行字会随控制台一起消失，用户什么也看不到。
    """
    from src.web.enroll_app import DEFAULT_PORT

    if not args:
        return DEFAULT_PORT
    if len(args) == 2 and args[0] == "--port":
        try:
            return int(args[1])
        except ValueError:
            raise SystemExit(f"端口要给一个数字，收到的是 {args[1]!r}") from None
    raise SystemExit(f"认不出的参数：{' '.join(args)}（只有 --no-ui / --port N）")


def already_running(port) -> bool:
    """已经有一个录入程序在跑吗？

    判据是这个端口能不能 bind —— 和 `enroll_app.serve()` 里用的是同一个判据。
    不去查进程名：那东西在 Windows 上又慢又不准，而且「有个叫 python.exe 的
    进程」根本不等于「录入程序在跑」。
    """
    from src.modules.web_ui import BIND_HOST, port_in_use

    if not port_in_use(BIND_HOST, port):
        return False

    print(f"""
⚠️  已经有一个录入程序在运行（{BIND_HOST}:{port} 已被占用）。

    要用正在跑的那个：  看任务栏里那个「人物档案录入」窗口
    要重开一个：        先关掉它（或它那个终端），再双击本文件
""")
    return True


def write_crash_log(text: str):
    """把回溯落盘。双击启动时控制台会随进程消失，落盘是唯一的线索"""
    from src import paths

    paths.LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = paths.LOG_DIR / f"enroll-error-{datetime.now():%Y%m%d-%H%M%S}.log"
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


def stop_everything() -> None:
    """先关窗、再停服。顺序反过来的话，窗口会有一瞬间连不上服务器"""
    from src.web import enroll_app

    window = _window["w"]
    if window is not None:
        try:
            window.close()          # `_closing=True`，所以不会反过来触发回调
        except Exception:                                           # noqa: BLE001
            traceback.print_exc()

    try:
        ok, msg = enroll_app.shutdown()
        if not ok:
            print(f"⚠️  {msg}")
    except Exception:                                               # noqa: BLE001
        traceback.print_exc()


def open_window(url) -> bool:
    """开录入窗口。开不起来**不算失败** —— 服务还在，浏览器里照样能用。

    这条是刻意的：Edge 被策略挡住、profile 目录名被改坏，都会让窗口起不来，
    而这两种情况下录入功能本身都好着。报错要说清"怎么办"，不能让用户对着
    一个没反应的双击发呆。
    """
    from src.modules.enroll_window import EnrollWindow

    def _on_user_close():
        print("\n\n🪟 录入窗口已关闭，正在停止服务并退出…", flush=True)
        stop_everything()
        sys.stdout.flush()
        # 和 main.py 那条路同一条理由：主线程还卡在 while 循环里，
        # 不 _exit 就没人结束进程
        os._exit(0)

    window = EnrollWindow(on_user_close=_on_user_close)
    ok, msg = window.open(url)
    print(("✅ " if ok else "⚠️  ") + msg)
    if ok:
        _window["w"] = window
    return ok


def install_console_close_handler() -> None:
    """关掉终端窗口 = 也要退出，否则留下一个连不上服务器的孤儿 Edge 窗口"""
    from src.console import install_console_close_handler as install

    def _cleanup():
        print("\n\n🖥️ 终端窗口已关闭，正在停止服务并退出…", flush=True)
        stop_everything()
        sys.stdout.flush()

    install(_cleanup)


def main() -> int:
    args, ui = build_args(sys.argv[1:])
    try:
        port = parse_port(args)
    except SystemExit as e:
        print(e)
        pause()
        return 2

    if already_running(port):
        pause()
        return 1

    from src.modules.web_ui import BIND_HOST
    from src.web import enroll_app

    ok, msg = enroll_app.serve(port)
    if not ok:
        print(f"❌ {msg}")
        pause()
        return 1

    url = f"http://{BIND_HOST}:{port}"
    print(f"✅ 录入服务已启动 {url}")

    if ui:
        open_window(url)
    else:
        print("（--no-ui：没开窗口，自己在浏览器里打开上面那个地址）")

    install_console_close_handler()

    print("\n模型会在窗口打开后后台加载，界面上看得到进度。"
          "\n关掉录入窗口 = 退出；也可以在这里按 Ctrl-C。\n")
    try:
        # 窗口的生死由它自己的看护线程盯着（`EnrollWindow._watch`），
        # 主线程在这里只是别让进程结束。0.5 秒一次够用 —— 这一轮什么也不做，
        # 不像 agent 那边还要轮询 REPL
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n👋 已中断，正在收尾…")
        stop_everything()
        return 130


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as e:                                          # noqa: BLE001
        text = traceback.format_exc()
        print(text)

        if isinstance(e, ModuleNotFoundError):
            print(f"\n💡 缺依赖 {e.name!r}。如果你是用系统 Python 启动的，"
                  f"换项目的虚拟环境试试：\n   "
                  f"{ROOT / 'venv' / 'Scripts' / 'python.exe'} enroll.py")

        try:
            path = write_crash_log(text)
            print(f"\n❌ 启动失败，完整回溯已写入: {path}")
        except Exception as log_error:                              # noqa: BLE001
            print(f"\n❌ 启动失败（日志也写不成: "
                  f"{type(log_error).__name__}: {log_error}）")

        pause()
        sys.exit(1)
