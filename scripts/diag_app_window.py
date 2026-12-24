"""应用窗口的进程模型诊断 —— 回答「怎么知道窗口还开着」这一个问题

## 为什么需要这个脚本

`app_window` 用「真正持有窗口的那个进程退出了没有」判断窗口是否关闭
（关窗 = 退出整个 agent）。这里把这件事对着**真的 Edge** 验一遍，
不掺 Agent 的任何逻辑，也不依赖人工点 ✕：

  1. 清掉上一次的残留
  2. 用**和模块完全相同的参数** spawn 一个窗口
  3. 看 spawn 出来的 pid 和真正带 --app= 的浏览器主进程，是不是同一个
  4. 在一个线程里按模块的做法等那个主进程退出
  5. 主动结束它，确认等待**真的返回了** —— 这一步就是「关窗被感知到」
     的等价验证（人工点 ✕ 无法自动化，但进程退出的效果完全相同）

实测结论（2026-09-13）：**不是同一个**。`msedge.exe` 在这里是个转交用的
壳，2 秒内自己退出（码 0），而窗口由另一个进程持有。这就是 `Popen.wait()`
不能当判据的原因，详见 src/modules/app_window.py 文件头。

用法：
    python scripts/diag_app_window.py            完整跑一遍（含等待验证）
    python scripts/diag_app_window.py --kill     只清理，不启动
"""

import _console  # noqa: F401  (Windows 控制台 UTF-8)
import argparse
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.modules.app_window import (  # noqa: E402
    PROFILE_DIR,
    build_args,
    find_edge,
    find_window_browser,
    kill_leftovers,
    list_edge_processes,
    process_alive,
    wait_process_exit,
)


def main():
    parser = argparse.ArgumentParser(description="应用窗口进程模型诊断")
    parser.add_argument("--kill", action="store_true", help="只清理，不启动")
    parser.add_argument("--keep", action="store_true", help="跑完不清理窗口")
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    args = parser.parse_args()

    print("应用窗口进程模型诊断")
    print("=" * 56)

    print("\n清理上一次的残留…")
    killed = kill_leftovers()
    print(f"  收掉 {killed} 个遗留窗口进程")
    if args.kill:
        return 0

    edge = find_edge()
    if edge is None:
        print("❌ 找不到 Edge")
        return 1

    print(f"\nEdge    : {edge}")
    print(f"profile : {PROFILE_DIR}")
    print(f"命令    : {' '.join(build_args(edge, args.url, PROFILE_DIR))}\n")

    stub = subprocess.Popen(build_args(edge, args.url, PROFILE_DIR))
    print(f"1) spawn 出来的壳进程 pid = {stub.pid}")

    pid = find_window_browser(PROFILE_DIR, args.url)
    if pid is None:
        print("   ❌ 25 秒内没反查到浏览器主进程")
        return 1
    print(f"2) 反查到真正的浏览器主进程 pid = {pid}")

    rows = list_edge_processes(PROFILE_DIR)
    print(f"   同 profile 的 Edge 进程共 {len(rows)} 个，"
          f"其中带 --app= 的 {[p for p, _, a in rows if a]}")

    same = (pid == stub.pid)
    print(f"\n3) 两者是同一个进程吗: {'是' if same else '**不是**'}")
    if not same:
        print(f"   壳进程 {stub.pid} 的 poll() = {stub.poll()}"
              f"（None = 还活着）")
        print("   ⇒ msedge.exe 是转交用的壳：它把请求交给真正的浏览器进程后")
        print("     自己退出。所以 Popen.wait() **不能**用来判断窗口关没关。")

    # 4) 按模块的做法等它退出
    print(f"\n4) 在一个线程里 wait_process_exit({pid}) …")
    done = threading.Event()
    started = time.monotonic()

    def _wait():
        ok = wait_process_exit(pid)
        print(f"   → 等待返回 {ok}，用时 {time.monotonic() - started:.1f}s")
        done.set()

    threading.Thread(target=_wait, daemon=True).start()
    time.sleep(1.5)
    print(f"   等待中：进程还活着吗 = {process_alive(pid)}（应为 True）")

    # 5) 主动结束它 —— 等价于用户点了 ✕
    print(f"\n5) 结束窗口进程（等价于用户点 ✕）…")
    subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                   capture_output=True, text=True)

    fired = done.wait(10)
    elapsed = time.monotonic() - started

    print("\n" + "=" * 56)
    if fired and elapsed < 10:
        print(f"✅ 关窗能被立刻感知：等待在 {elapsed:.1f}s 返回。")
        print("   ⇒ 「关掉窗口 = 退出整个 agent」这条链是通的。")
    else:
        print(f"❌ 关窗**没有**被感知到：等待 {elapsed:.1f}s 仍未返回。")
        print("   ⇒ 关掉窗口后 agent 不会退出。")

    if not args.keep:
        print("\n清理…")
        left = kill_leftovers()
        print(f"  收掉 {left} 个残留")
    else:
        print("\n（--keep：窗口留着；再跑一次 --kill 清理）")

    return 0 if fired else 1


if __name__ == "__main__":
    sys.exit(main())

