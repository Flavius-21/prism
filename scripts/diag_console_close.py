"""关掉终端窗口的实测 —— 这一段只能对着真的控制台验

`make_close_handler` 的**逻辑**在 `scripts/test_launcher.py` 里有断言（哪个
事件触发清理、出错时返回什么）。但「Windows 会不会真的调用它」，以及
「调用了之后来不来得及停干净」是系统行为，单元测试碰不到 —— 真的
CTRL_CLOSE_EVENT 只能由关闭控制台窗口产生。

这里的做法是真的开一个**独立控制台**跑 launch.py，然后关掉那个控制台窗口
（往 ConsoleWindowClass 的窗口 PostMessage WM_CLOSE，和用户点 ✕ 等价），
再看两件事：

  1. agent 收到了没有 —— 8765 端口有没有被释放
  2. 应用窗口有没有跟着走 —— 残留 Edge 进程数是否为 0
     （这条正是「关闭后整个 agent 关闭」在终端这条路上的验收）

## 为什么必须开独立控制台

当前这个进程的控制台是宿主（终端 / Git Bash）的，关它等于关掉宿主。
所以用 `CREATE_NEW_CONSOLE` 给被测进程开**自己的**控制台，再关掉那个窗口。

窗口是靠**启动前后的差集**认出来的（`console_windows()` 两次枚举），
不靠标题：标题要经过 bash → Python → cmd → conhost 好几道转手，中文和
引号都会在这里出问题，而差集没有这些环节。

用法：
    python scripts/diag_console_close.py            完整跑一遍（含应用窗口）
    python scripts/diag_console_close.py --no-ui    不开应用窗口，只验端口

## 为什么要看日志，而不是只看端口

「端口被释放」这个信号**有歧义**：进程被硬杀也会释放端口。所以判据里加了
两条不会骗人的：残留 Edge 进程数（硬杀会留下孤儿窗口）、以及被测进程自己
打在日志里的那句 `🖥️ 终端窗口已关闭…` —— 它只可能由控制台事件处理函数
写出来。日志落在 `data/logs/console-close.log`。

实测结论（2026-09-13）：**通**。端口 0.5s 释放、残留 Edge 0 个、日志里有
那句话 —— 关掉 Windows Terminal 窗口（这台机器上新控制台的宿主）确实会
给进程送 CTRL_CLOSE_EVENT，处理函数来得及把模块停干净。
"""

import _console  # noqa: F401  (Windows 控制台 UTF-8)
import argparse
import ctypes
import socket
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.modules.app_window import list_edge_processes  # noqa: E402

HOST, PORT = "127.0.0.1", 8765
_WM_CLOSE = 0x0010
_CREATE_NEW_CONSOLE = 0x00000010
_FIND_WINDOW_TIMEOUT = 30.0     # 控制台窗口出现
_BOOT_TIMEOUT = 150.0           # agent 起来并把端口监听起来（要加载工具和 LLM）
_CLOSE_TIMEOUT = 20.0           # 关窗到「停干净」的允许时间

#: 被测进程的输出落到这里。要的不是它的界面，是那句只有控制台事件处理
#: 函数写得出来的话（见文件头：端口释放这个信号有歧义）
LOG_FILE = ROOT / "data" / "logs" / "console-close.log"
_CLOSE_MARKER = "终端窗口已关闭"

#: 两种控制台宿主都要认。**实测**这台机器（Win11）上新开的控制台是
#: Windows Terminal 的窗口（CASCADIA_HOSTING_WINDOW_CLASS），
#: 一个 ConsoleWindowClass 都没有 —— 只认老的那种类名会永远找不到窗口
_CONSOLE_CLASSES = ("ConsoleWindowClass", "CASCADIA_HOSTING_WINDOW_CLASS")

_EnumWindowsProc = ctypes.WINFUNCTYPE(
    wintypes.BOOL, wintypes.HWND, wintypes.LPARAM
)


def port_listening(host=HOST, port=PORT, timeout=0.5):
    """有人在监听这个端口吗"""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def port_free(host=HOST, port=PORT):
    """能自己 bind 吗 —— 判据和启动器的单实例检查用的是同一个"""
    s = socket.socket()
    try:
        s.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def window_browsers():
    """当前活着的应用窗口主进程 pid"""
    return [pid for pid, _ppid, app in list_edge_processes() if app]


def console_windows():
    """当前所有控制台窗口的 hwnd 集合

    比标题更可靠的认法：启动前后各枚举一次，**新增的那个**就是我们的。
    标题要靠 `start "标题"` 传，而引号会被 Python 再转义一层
    （实测 cmd 收到的是 `"\"标题\""`，报「系统找不到文件」）。
    """
    user32 = ctypes.windll.user32
    found = []

    def _visit(hwnd, _lparam):
        buf = ctypes.create_unicode_buffer(64)
        if user32.GetClassNameW(hwnd, buf, 64) and buf.value in _CONSOLE_CLASSES:
            found.append(hwnd)
        return True

    user32.EnumWindows(_EnumWindowsProc(_visit), 0)
    return set(found)


def find_new_console_window(before, deadline=_FIND_WINDOW_TIMEOUT):
    """等新出现的控制台窗口，返回 hwnd（等不到返回 0）"""
    end = time.monotonic() + deadline
    while time.monotonic() < end:
        new = console_windows() - before
        if new:
            return new.pop()
        time.sleep(0.5)
    return 0


def wait_until(predicate, deadline):
    """在 deadline 内等 predicate 成立，返回是否等到"""
    end = time.monotonic() + deadline
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.5)
    return predicate()


def cleanup(pids):
    """收尾：把还活着的进程和残留窗口收掉，别给下一次留东西"""
    for pid in pids:
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                       capture_output=True, text=True)
    for pid in window_browsers():
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                       capture_output=True, text=True)


def main():
    parser = argparse.ArgumentParser(description="关掉终端窗口的实测")
    parser.add_argument("--no-ui", action="store_true", help="不开应用窗口")
    parser.add_argument("--keep", action="store_true", help="跑完不清理")
    args = parser.parse_args()

    print("关掉终端窗口的实测")
    print("=" * 60)

    if not port_free():
        print(f"\n❌ {HOST}:{PORT} 已经被占用 —— 先关掉正在跑的那个 agent")
        print("   （这个脚本要在「端口空闲」这个前提下才有意义：")
        print("     它靠端口从被占到被释放来判断 agent 有没有干净退出）")
        return 1

    print(f"\n0) 端口空闲 ✓  残留应用窗口 {len(window_browsers())} 个")
    cleanup([])

    # ── 1) 在独立控制台里启动 ──
    before = console_windows()
    argv = [sys.executable, str(ROOT / "launch.py")]
    if args.no_ui:
        argv.append("--no-ui")
    print(f"\n1) 在独立控制台里启动：{' '.join(argv[1:])}")
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    log_fh = open(LOG_FILE, "w", encoding="utf-8", errors="replace")
    print(f"   （它的输出收进 {LOG_FILE.relative_to(ROOT)}）")
    # stdin 给一条**我们攥着不放的**管道，不能继承本进程的 stdin ——
    # 继承来的那条在本进程里是 EOF（不是终端），子进程的 `input()` 会立刻
    # 抛 EOFError，agent 自己就退了 —— 于是这个脚本会「看到」一次假的干净退出
    # （实测踩过：日志里 `你: ` 后面紧跟 `👋 再见`，而关窗那一步根本没发生）
    child = subprocess.Popen(argv, cwd=str(ROOT),
                             creationflags=_CREATE_NEW_CONSOLE,
                             stdout=log_fh, stderr=subprocess.STDOUT,
                             stdin=subprocess.PIPE)

    hwnd = find_new_console_window(before)
    if not hwnd:
        print(f"   ❌ {_FIND_WINDOW_TIMEOUT:.0f} 秒内没等到新的控制台窗口")
        cleanup([child.pid])
        return 1
    print(f"   控制台窗口 hwnd = {hwnd}（被测进程 pid {child.pid}）")

    # ── 2) 等 agent 真的起来 ──
    print(f"\n2) 等 agent 起来并监听 {PORT}…（最多 {_BOOT_TIMEOUT:.0f} 秒）")
    t0 = time.monotonic()
    if not wait_until(port_listening, _BOOT_TIMEOUT):
        print("   ❌ 端口一直没监听起来，agent 启动失败（看那个控制台窗口里的报错）")
        cleanup([child.pid])
        return 1
    print(f"   agent 已就绪，用时 {time.monotonic() - t0:.1f}s")

    if args.no_ui:
        print("   （--no-ui：没有应用窗口，下面只验端口）")
    else:
        print("   等应用窗口进程出现…")
        if not wait_until(lambda: bool(window_browsers()), 30):
            print("   ❌ 应用窗口没起来")
            cleanup([child.pid])
            return 1
        print(f"   应用窗口 pid = {window_browsers()}")

    # ── 3) 关掉那个控制台窗口 —— 等价于用户点 ✕ ──
    print(f"\n3) 关掉控制台窗口（PostMessage WM_CLOSE = 用户点 ✕）…")
    user32 = ctypes.windll.user32
    posted = user32.PostMessageW(hwnd, _WM_CLOSE, 0, 0)
    print(f"   PostMessage 返回 {posted}")

    # ── 4) 看结果 ──
    print(f"\n4) 等它停干净…（最多 {_CLOSE_TIMEOUT:.0f} 秒）")
    t1 = time.monotonic()
    freed = wait_until(port_free, _CLOSE_TIMEOUT)
    elapsed = time.monotonic() - t1

    # 进程有没有自己结束。控制台事件处理函数返回后系统会结束它，
    # 所以这里应该很快等到
    try:
        child.wait(timeout=5)
        exited = True
    except subprocess.TimeoutExpired:
        exited = False

    log_fh.flush()
    text = LOG_FILE.read_text(encoding="utf-8", errors="replace")
    said = _CLOSE_MARKER in text

    left = len(window_browsers()) if not args.no_ui else 0

    print("\n" + "=" * 60)
    print(f"被测进程日志: {LOG_FILE.relative_to(ROOT)}（末尾 12 行）")
    for line in text.splitlines()[-12:]:
        print(f"   │ {line}")

    print("\n" + "=" * 60)
    if said:
        print("✅ 日志里有「终端窗口已关闭…」 —— 处理函数真的被系统调用了")
    else:
        print("❌ 日志里没有那句话 —— 要么处理函数没被调用，要么它没来得及写")

    if freed:
        print(f"✅ 端口在 {elapsed:.1f}s 内被释放")
    else:
        print(f"❌ {_CLOSE_TIMEOUT:.0f} 秒后端口仍被占用")

    if exited:
        print("✅ 进程自己结束了（不是被硬杀）")
    else:
        print("❌ 进程还活着")

    if not args.no_ui:
        if left == 0:
            print("✅ 应用窗口跟着走了（残留 Edge 进程 0 个）")
        else:
            print(f"❌ 应用窗口被留成了孤儿（残留 Edge 进程 {left} 个）")
            print("   ⇒ 用户关了终端，屏幕上还留着一个「关了也没用」的界面")

    ok = said and freed and exited and left == 0
    print("\n" + ("结论：终端这条路是通的。" if ok
                  else "结论：终端这条路还不通，见上面 ❌。"))

    log_fh.close()
    if not args.keep:
        print("\n清理…")
        cleanup([child.pid])
        print(f"   端口空闲 {port_free()}，残留窗口 {len(window_browsers())} 个")

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
