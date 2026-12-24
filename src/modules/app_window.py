"""应用窗口模块 —— 把 POI 界面装进一个独立的桌面窗口

## 为什么用 Edge 的 --app 模式，而不是 pywebview / Electron

零新依赖：Windows 11 自带 Edge。pywebview / Electron 都要往 C 盘塞几百 MB，
而 C 盘只剩约 12GB。这个窗口的全部需求只是「一个没有地址栏的壳」。

## ★ 实测：我们 spawn 出来的进程，不是那个窗口

这是本模块最容易做错的地方，而且是**实测**出来的，不是推理出来的。
复现：`python scripts/diag_app_window.py`。实测数据：

    spawn 出 pid 31584  →  2 秒内它自己退出，返回码 0
    但同一 profile 下仍有 9 个 Edge 进程，其中带 --app= 的那个（pid 14152）
    是浏览器主进程，另外 8 个是它的子进程

也就是说 `msedge.exe` 在这里是个**转交用的壳**：它把请求交给真正的浏览器
进程，然后自己退出。于是「spawn 出来的进程退出了」和「窗口关了」是两件
不同的事。直接拿 `Popen.wait()` 当判据的后果是：

    **启动 agent 就等于关掉 agent** —— 窗口还开着，agent 已经退了
    （实测日志：`🪟 应用窗口已关闭（退出码 0）` 而窗口仍在屏幕上）

所以本模块的做法是三步，缺一不可：

  1. spawn 之后，按 profile 反查**真正的浏览器主进程** pid
     （find_window_browser）
  2. 用**内核等待**（WaitForSingleObject）盯着那个 pid，不轮询、不起子进程
  3. 「窗口关了」的判据 = 那个 pid 退出

专属 `--user-data-dir` 在这里有了第二个用途：它是反查的**唯一凭据** ——
命令行里带这个目录名的 Edge 才是我们的。没有它就没有反查的依据。
（顺带，这个 profile 落在 D 盘，不占 C 盘。）

## 用户关窗 ≠ 我们关窗

用户的明确要求是「关掉窗口 = 整个 agent 关闭」。所以这里把两件事分开：

  · 用户关窗口      → 触发 `on_user_close` 回调（main.py 挂上干净退出）
  · 我们自己 stop() → 只关窗，**不**触发回调

不分开的话，`/modules off app_window` 会把整个 agent 一起带走。

## 这个模块没有对应的 LLM 工具

窗口是给人的，不是给模型调的。所以 `tools` 是空的 —— 模型看不见它，
也不该看见。
"""

import ctypes
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

from src.modules.base import Module
from src.paths import DATA_DIR

#: Edge 的常见安装位置。都在 C 盘，但那是**程序**该待的地方
#: （我们导流的是模型、缓存、数据，不是别人的安装目录）
EDGE_CANDIDATES = (
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
)

#: 专属浏览器 profile。放 D 盘，且与用户日常浏览器完全隔离 ——
#: 隔离不只是为了不占 C 盘，也是反查进程的唯一凭据（见文件头）
PROFILE_DIR = DATA_DIR / "browser-profile"

#: 窗口初始尺寸。足够放下「影像 + 400px 边栏」的版面
WINDOW_SIZE = (1280, 820)

#: 反查浏览器进程的超时。实测它 2 秒内就出现，25 秒是给
#: 「Edge 冷启动慢 + 机器正忙」留的余量
RESOLVE_DEADLINE = 25.0


# ══════════════════════════════════════════════════════════
# 进程查询（Windows / PowerShell CIM）
# ══════════════════════════════════════════════════════════

#: tasklist 拿不到命令行，而命令行是唯一能把「我们的 Edge」和「用户自己
#: 开着的 Edge」分开的东西，所以走 CIM。
#:
#: 用 replace 而不是 format：PowerShell 满屏 `{ }`，配 format 就得把每个
#: 花括号写成 `{{`，写错一次是运行时才炸
_PS_LIST = (
    "Get-CimInstance Win32_Process -Filter \"Name='msedge.exe'\" | "
    "Where-Object { $_.CommandLine -like '*__TOKEN__*' } | "
    "ForEach-Object { '{0}|{1}|{2}' -f $_.ProcessId, $_.ParentProcessId, "
    "(($_.CommandLine -split ' ' | Where-Object { $_ -like '--app=*' }) -join '') }"
)


def list_edge_processes(profile_dir=PROFILE_DIR, timeout=30):
    """列出命令行里带这个 profile 的 Edge 进程 → [(pid, ppid, app_flag)]

    查不动就返回空列表，绝不抛异常 —— 「查不到」和「没有」在调用方那里
    处理方式相同（见 find_window_browser）。

    token 用目录名（browser-profile）而不是整条路径：命令行里的引号和转义
    在不同调用方式下会变，而这个目录名已经足够独特。
    """
    token = Path(profile_dir).name
    try:
        out = subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command",
             _PS_LIST.replace("__TOKEN__", token)],
            capture_output=True, text=True, errors="replace", timeout=timeout,
        ).stdout
    except Exception:
        return []

    rows = []
    for line in out.splitlines():
        parts = line.strip().split("|")
        if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
            rows.append((int(parts[0]), int(parts[1]), parts[2]))
    return rows


def find_window_browser(profile_dir=PROFILE_DIR, url=None,
                        deadline=RESOLVE_DEADLINE, interval=0.5):
    """等到真正的浏览器主进程出现，返回它的 pid；等不到返回 None

    判据两条，缺一不可：
      · 命令行里带我们的 profile 目录 —— 把用户自己的 Edge 排除掉
      · 带 `--app=` —— 只有主进程有；渲染进程 / GPU 进程都没有

    等不到只有两种可能：Edge 根本没起来，或 PowerShell 被策略挡住查不了
    进程。两种都返回 None，由 start() 决定怎么办。
    """
    end = time.monotonic() + deadline
    while True:
        for pid, _ppid, app in list_edge_processes(profile_dir):
            if not app:
                continue
            if url is None or app == f"--app={url}":
                return pid
        if time.monotonic() >= end:
            return None
        time.sleep(interval)


# ══════════════════════════════════════════════════════════
# 进程存活 / 等待 / 关闭（ctypes，不轮询、不起子进程）
# ══════════════════════════════════════════════════════════

_SYNCHRONIZE = 0x00100000
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_INFINITE = 0xFFFFFFFF
_WAIT_OBJECT_0 = 0
_STILL_ACTIVE = 259


def process_alive(pid):
    """pid 还活着吗

    用 GetExitCodeProcess，**不用 os.kill** —— 后者在 Windows 上的语义是
    「检查并终止」，拿它探测存活会真的把进程杀掉。
    """
    if not pid:
        return False
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return False
    try:
        code = ctypes.c_ulong()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return False
        return code.value == _STILL_ACTIVE
    finally:
        kernel32.CloseHandle(handle)


def wait_process_exit(pid, timeout=None):
    """阻塞等到 pid 退出。内核等待，不轮询

    返回 True = 等到了；False = 拿不到句柄。两者含义不同，不能都返回 True：
    拿不到句柄通常意味着进程已经没了（等价于「已关闭」），但也可能是权限问题
    （那就是「还活着」）。调用方要能区分，所以这里如实返回。
    """
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(_SYNCHRONIZE, False, pid)
    if not handle:
        return False
    try:
        ms = _INFINITE if timeout is None else int(timeout * 1000)
        return kernel32.WaitForSingleObject(handle, ms) == _WAIT_OBJECT_0
    finally:
        kernel32.CloseHandle(handle)


def close_window(pid, timeout=8.0):
    """请 Edge 自己关掉窗口，超时再强杀。返回 (ok, 说明)

    先发温和的 taskkill（**不带 /F**）—— 它给对方发 WM_CLOSE，等同于用户
    点了 ✕。直接 /F 是 TerminateProcess：下次启动 Edge 会因为「上次异常
    退出」弹恢复提示条，而那条提示正好盖住界面顶部。

    /T 只在强杀那一步带：主进程一死，渲染 / GPU 子进程会跟着走。
    """
    def _taskkill(*args):
        try:
            return subprocess.run(["taskkill", *args],
                                  capture_output=True, text=True, timeout=30)
        except Exception:
            return None

    _taskkill("/PID", str(pid))

    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if not process_alive(pid):
            return True, "应用窗口已关闭"
        time.sleep(0.2)

    _taskkill("/PID", str(pid), "/T", "/F")
    for _ in range(10):
        if not process_alive(pid):
            return True, "应用窗口已强制关闭"
        time.sleep(0.2)
    return False, f"进程 {pid} 在超时后仍未被关闭"


def kill_leftovers(profile_dir=PROFILE_DIR):
    """收掉上一次遗留的窗口进程，返回收掉的个数

    上次 agent 被强杀（关控制台窗口）时会留下窗口进程。不清理的话，
    find_window_browser 会查到那个**旧**进程头上 —— 新窗口关不关都不影响
    它，「关窗 = 退出」就变成了看运气。这和摄像头句柄残留是同一类问题。
    """
    killed = 0
    for pid, _ppid, app in list_edge_processes(profile_dir):
        if not app:
            continue          # 只收主进程，子进程会跟着走
        try:
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                           capture_output=True, text=True, timeout=30)
            killed += 1
        except Exception:
            pass
    if killed:
        time.sleep(1.0)       # 等端口 / profile 锁松开
    return killed


# ══════════════════════════════════════════════════════════
# 启动 Edge
# ══════════════════════════════════════════════════════════

def find_edge():
    """返回 Edge 可执行文件路径，找不到返回 None"""
    for path in EDGE_CANDIDATES:
        if os.path.isfile(path):
            return path
    return shutil.which("msedge")


def build_args(edge, url, profile_dir, size=WINDOW_SIZE):
    """拼出 Edge 的命令行。单独一个函数是为了能被测试直接验

    测试要验的恰恰是「参数里没有 0.0.0.0、profile 不在 C 盘」这类事实 ——
    它们藏在一个 subprocess 调用里就没法验了。
    """
    return [
        edge,
        f"--app={url}",
        f"--user-data-dir={profile_dir}",
        f"--window-size={size[0]},{size[1]}",
        "--no-first-run",
        "--no-default-browser-check",
        # Edge 的后台模式 / 启动增强会让浏览器进程在窗口关掉后继续活着，
        # 那正是「关窗 = 退出」失效的样子
        "--disable-background-mode",
        "--disable-features=msEdgeStartupBoost",
    ]


def spawn_edge(url, profile_dir=PROFILE_DIR):
    """把 Edge 拉起来，返回那个「壳」进程的 Popen

    **注意它只是个壳**，2 秒内就会自己退出（见文件头）。真正的窗口进程
    要另外反查（find_window_browser）。这里返回 Popen 只是为了拿
    「启动失败」的即时反馈：壳若以非 0 码退出，就是参数不对 / Edge 起不来。
    """
    edge = find_edge()
    if edge is None:
        raise FileNotFoundError("找不到 msedge.exe")

    profile_dir.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen(build_args(edge, url, profile_dir))


def wait_until_gone(backend, pid, should_stop):
    """等 pid 消失。优先内核等待；拿不到句柄就退化成慢轮询。

    轮询间隔 3 秒：每次只有一个 OpenProcess + GetExitCodeProcess 的系统
    调用，不起子进程 —— 拿 PowerShell 每 2 秒查一遍进程表（每小时 1800
    个进程）是不能接受的。

    Args:
        backend: 有 `wait(pid)` / `alive(pid)` 的那一份（见 `_EdgeBackend`）
        should_stop: `() -> bool`，为真时立刻返回（我们自己在关窗）

    ★ 抽成模块级是因为**两个窗口类都要用它**（agent 的 `AppWindowModule`
      和录入程序的 `EnrollWindow`）。这段逻辑里"拿不到内核句柄怎么办"
      那一支在正常情况下根本跑不到，各写一份的话，漂移的那一份不会有
      任何人发现 —— 直到某天关窗卡住。
    """
    if backend.wait(pid):
        return
    while not should_stop() and backend.alive(pid):
        time.sleep(3)


class _EdgeBackend:
    """把「怎么跟 Edge 打交道」收成一处，好在测试里整体换掉

    测试要验的是**本模块的决策**（关窗要不要退出、幂等、启动顺序），
    不是 Windows API 调不调得动 —— 后者由 scripts/diag_app_window.py
    对着真的 Edge 实测。
    """

    spawn = staticmethod(spawn_edge)
    resolve = staticmethod(find_window_browser)
    wait = staticmethod(wait_process_exit)
    alive = staticmethod(process_alive)
    close = staticmethod(close_window)
    kill_leftovers = staticmethod(kill_leftovers)


class AppWindowModule(Module):
    """POI 界面的独立窗口。依赖 web（要有个地址可打开）"""

    name = "app_window"
    description = "POI 界面独立窗口（Edge --app，关窗即退出 agent）"
    default_enabled = False
    #: 没有 web 就没有地址可开 —— 靠 manager 的依赖机制先把它拉起来
    depends_on = ("web",)
    #: 不面向 LLM，见文件头
    tools = ()

    def __init__(self, backend=_EdgeBackend, profile_dir=PROFILE_DIR):
        self._be = backend
        self._profile_dir = profile_dir
        self._stub = None          # spawn 出来的那个「壳」
        self._pid = None           # 真正的浏览器主进程
        self._watcher = None
        self._url = None
        self._last_error = None
        #: 我们自己在关窗时为 True，用来区分「用户关的」和「我们关的」
        self._closing = False
        self._closed_by_user = False
        #: 用户关窗时调用。**只在用户关窗时**调用，不由 stop() 触发
        self.on_user_close = None

    # ─────────────── 依赖检查 ───────────────

    @staticmethod
    def check():
        """只查 Edge 在不在，不启动任何东西"""
        if find_edge() is None:
            return False, (
                "找不到 Microsoft Edge。装一个 Edge，或直接在浏览器里打开 "
                "http://127.0.0.1:8765 —— 界面照样能用，只是没有独立窗口"
            )
        return True, "就绪"

    # ─────────────── 启停 ───────────────

    def start(self, url=None, **kwargs):
        if self.running:
            return True, f"应用窗口已在运行 {self._url}"

        ok, msg = self.check()
        if not ok:
            self._last_error = msg
            return False, msg

        address = url or self._web_url()
        if address is None:
            self._last_error = "网页界面没在运行，应用窗口没有地址可打开"
            return False, (
                "网页界面没在运行 —— 先 /modules on web。"
                "（应用窗口只是一个壳，画面和提问都来自网页界面）"
            )
        self._url = address

        # 先收掉上次的残留，否则下面反查会查到旧进程头上（见 kill_leftovers）
        try:
            self._be.kill_leftovers(self._profile_dir)
        except Exception:
            pass

        try:
            self._stub = self._be.spawn(address, self._profile_dir)
        except Exception as e:
            self._last_error = f"启动应用窗口失败: {type(e).__name__}: {e}"
            return False, self._last_error

        pid = self._be.resolve(self._profile_dir, address)
        if pid is None:
            # 反查不到 = 我们认不出那个窗口，也就无法知道它什么时候被关掉。
            # 这种状态比「没有窗口」更糟：关窗不会退出 agent，而且没有提示。
            # 所以按启动失败处理，并把可能已经开起来的窗口收掉 —— 宁可说
            # 「没起来」，也不要留下一个承诺不了的东西。
            self._stub = None
            self._be.kill_leftovers(self._profile_dir)
            self._last_error = (
                "窗口进程没能确认（Edge 起来了，但认不出哪个进程持有它）。"
                "多半是 PowerShell 查进程被系统策略挡住了。"
                "可以改成在浏览器里打开 http://127.0.0.1:8765"
            )
            return False, self._last_error

        self._pid = pid
        self._closing = False
        self._closed_by_user = False
        self._last_error = None

        self._watcher = threading.Thread(
            target=self._watch, args=(pid,), name="app-window-watch", daemon=True
        )
        self._watcher.start()

        return True, (f"应用窗口已打开 {address}"
                      f"（pid {pid}，关掉它 = 退出整个 agent）")

    def stop(self, timeout=8.0):
        """关掉窗口。**不触发** on_user_close（见文件头）"""
        if self._pid is None:
            return True, "应用窗口未在运行"

        # 先立旗子再动手：看护线程醒来时看到的必须是「我们知道自己在关」
        self._closing = True

        ok, msg = self._be.close(self._pid, timeout=timeout)

        # 那个「壳」正常早就退了；万一还在（Edge 起不来的情况），一并收掉
        if self._stub is not None:
            try:
                if self._stub.poll() is None:
                    self._stub.terminate()
            except Exception:
                pass

        if self._watcher is not None and self._watcher.is_alive():
            self._watcher.join(timeout=2.0)

        self._pid = None
        self._stub = None
        self._watcher = None
        return ok, msg

    def _watch(self, pid):
        """盯着真正的浏览器进程。它一退出，就是「用户关掉了窗口」"""
        self._wait_until_gone(pid)

        if self._closing:
            return              # 我们自己关的，不触发回调

        self._closed_by_user = True
        callback = self.on_user_close
        if callback is None:
            return
        try:
            callback()
        except Exception:
            # 回调里是「停模块 + 退出进程」，它自己出错的话至少别把
            # 看护线程也带走，留下一句无解释的报错
            import traceback

            traceback.print_exc()

    def _wait_until_gone(self, pid):
        """等 pid 消失。**实现搬到了模块级**，见 `wait_until_gone`"""
        wait_until_gone(self._be, pid, lambda: self._closing)

    @property
    def running(self):
        """窗口真的还开着吗 —— 问进程，不问标志位

        问的是**真正的浏览器进程**，不是 spawn 出来的那个壳（它 2 秒就没了，
        拿它当判据会永远得到 False）
        """
        return self._pid is not None and self._be.alive(self._pid)

    @property
    def exit_code(self):
        """壳进程的退出码。窗口的生死看 running，不看这个

        留着它是因为「壳非 0 退出」是 Edge 起不来的唯一即时信号。
        """
        return self._stub.returncode if self._stub is not None else None

    @staticmethod
    def _web_url():
        """网页界面的地址。web 没在跑就返回 None"""
        from src.modules.manager import manager

        web = manager.get("web")
        if web is None or not web.running:
            return None
        return web.status().get("url")

    # ─────────────── 状态 ───────────────

    def status(self):
        return {
            "running": self.running,
            "url": self._url,
            "pid": self._pid,
            "closed_by_user": self._closed_by_user,
            "error": self._last_error,
        }


app_window = AppWindowModule()
