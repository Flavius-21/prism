"""录入程序的独立窗口（Edge `--app`）—— **不是** `AppWindowModule` 的子类

## 为什么是第二个窗口类，而不是复用 `AppWindowModule`

`AppWindowModule` 是**一个模块**：它继承 `Module`、依赖 `web` 模块、
`check()` 里写死了 8765 那个地址、`start()` 要一个 `manager` 能拿到
`web.status()["url"]`。而录入程序里**没有模块管理器** —— 它只有一个
FastAPI 和一个窗口。硬套那个类就得在独立进程里造一个假的 manager，
那比这里多写的三十行糟糕得多。

**共用的部分是真正无状态的那几样**：`build_args` / `spawn_edge` /
`find_window_browser` / `wait_process_exit` / `close_window` /
`kill_leftovers`，还有那个把 Windows API 收成一处的 `_EdgeBackend`。
一行都没有重写 —— 这个文件里从头到尾没有一处 `subprocess` 或 `ctypes`。

## ★ profile 目录名必须与 `browser-profile` 互不为子串

`app_window.list_edge_processes()` 认进程的凭据是
**`Path(profile_dir).name`**（目录名），而 PowerShell 那边用的是
`-like '*token*'` —— **子串匹配**。

于是两个互为子串的目录名会互相认领对方的窗口：agent 启动时那次
`kill_leftovers()` 会把**录入程序的窗口一起杀掉**，而用户看到的是
"双击了录入程序，窗口闪一下就没了"，两边都没有任何报错。

⇒ 目录名用 `profile-editor`（既不含 `browser-profile`，也不被它包含），
  并且 `check_profile_dir()` 把这件事变成一条**前置检查** ——
  改错名字的后果是"程序静默失效"，值得在启动时挡住。
"""

import threading

from src.modules.app_window import (
    _EdgeBackend,
    find_edge,
    wait_until_gone,
)
from src.paths import DATA_DIR

#: 录入程序的专属 profile。**与 agent 的 `browser-profile` 必须互不为子串**
#: （见文件头）。
PROFILE_DIR = DATA_DIR / "profile-editor"

#: agent 那边的目录名。写在这里是为了让 `check_profile_dir()` 能自己验 ——
#: 靠"人去比对两个文件里的常量"是不行的，改一个忘一个不会有任何提示
AGENT_PROFILE_NAME = "browser-profile"

#: 窗口尺寸。三栏并排，比 agent 那个窄一点（它要放实时影像）
WINDOW_SIZE = (1180, 820)


def check_profile_dir(profile_dir=PROFILE_DIR):
    """返回 `(ok, 说明)` —— 目录名与 agent 的不能互为子串。"""
    name = profile_dir.name if hasattr(profile_dir, "name") else str(profile_dir)
    if not name:
        return False, f"profile 目录名是空的：{profile_dir}"
    if name == AGENT_PROFILE_NAME:
        return False, (f"profile 目录名不能就叫 {AGENT_PROFILE_NAME} —— "
                       f"那是 agent 的，两边的窗口会互相认领、互相杀掉")
    if AGENT_PROFILE_NAME in name or name in AGENT_PROFILE_NAME:
        return False, (
            f"profile 目录名「{name}」与 agent 的「{AGENT_PROFILE_NAME}」"
            f"互为子串。认窗口用的是目录名的**子串匹配**，所以一边的 "
            f"kill_leftovers() 会把另一边的窗口杀掉 —— 表现是"
            f"「双击了但窗口闪一下就没了」，两边都不报错。换个名字"
        )
    return True, "就绪"


class EnrollWindow:
    """一个独立的 Edge `--app` 窗口。

    和 `AppWindowModule` 的差别只有三处，都是有意的：
    `open()` 收一个明确的 url（这里没有 web 模块可问）、
    没有 `Module` 的钩子、用户关窗走构造时给的回调。
    """

    def __init__(self, backend=_EdgeBackend, profile_dir=PROFILE_DIR,
                 on_user_close=None):
        self._be = backend
        self._profile_dir = profile_dir
        self._stub = None           # spawn 出来的「壳」（2 秒内自己退，见 app_window 文件头）
        self._pid = None            # **真正的**窗口进程
        self._watcher = None
        self._url = None
        self._last_error = None
        #: 我们自己关窗时为 True，用来区分「用户关的」和「我们关的」。
        #: 分不开的话，程序退出时调 `close()` 会反过来触发"用户关窗"
        #: 那条路 —— 也就是退出过程中再退出一次
        self._closing = False
        self._closed_by_user = False
        self.on_user_close = on_user_close

    def open(self, url, size=WINDOW_SIZE):
        """开窗。返回 `(ok, 消息)`。"""
        if self.running:
            return True, f"窗口已经开着 {self._url}"

        ok, why = check_profile_dir(self._profile_dir)
        if not ok:
            self._last_error = why
            return False, why

        if find_edge() is None:
            self._last_error = "找不到 Microsoft Edge"
            return False, (
                f"找不到 Microsoft Edge。装一个 Edge，或直接在浏览器里打开 "
                f"{url} —— 录入功能照样能用，只是没有独立窗口"
            )

        self._url = url

        # 先收掉上次的残留，否则下面反查会查到旧进程头上（同 AppWindowModule）
        try:
            self._be.kill_leftovers(self._profile_dir)
        except Exception:                                           # noqa: BLE001
            pass

        try:
            self._stub = self._be.spawn(url, self._profile_dir)
        except Exception as e:                                      # noqa: BLE001
            self._last_error = f"启动窗口失败：{type(e).__name__}: {e}"
            return False, self._last_error

        pid = self._be.resolve(self._profile_dir, url)
        if pid is None:
            # 反查不到 = 认不出那个窗口，也就不知道它什么时候被关掉。
            # 按启动失败处理并把可能已经开起来的窗口收掉 —— 宁可说
            # 「没起来」，也不要留下一个承诺不了的东西（同 AppWindowModule）
            self._stub = None
            self._be.kill_leftovers(self._profile_dir)
            self._last_error = (
                "窗口进程没能确认（Edge 起来了，但认不出哪个进程持有它）。"
                "多半是 PowerShell 查进程被系统策略挡住了。"
                f"可以改成在浏览器里打开 {url}"
            )
            return False, self._last_error

        self._pid = pid
        self._closing = False
        self._closed_by_user = False
        self._last_error = None

        self._watcher = threading.Thread(
            target=self._watch, args=(pid,), name="enroll-window-watch",
            daemon=True)
        self._watcher.start()
        return True, f"窗口已打开 {url}（pid {pid}，关掉它 = 退出录入程序）"

    def close(self, timeout=8.0):
        """关窗。**不触发** on_user_close。"""
        if self._pid is None:
            return True, "窗口未在运行"

        self._closing = True
        ok, msg = self._be.close(self._pid, timeout=timeout)

        if self._stub is not None:
            try:
                if self._stub.poll() is None:
                    self._stub.terminate()
            except Exception:                                       # noqa: BLE001
                pass

        if self._watcher is not None and self._watcher.is_alive():
            self._watcher.join(timeout=2.0)

        self._pid = None
        self._stub = None
        self._watcher = None
        return ok, msg

    def _watch(self, pid):
        """盯着真正的窗口进程。它一退出，就是「用户关掉了窗口」。"""
        wait_until_gone(self._be, pid, lambda: self._closing)

        if self._closing:
            return                      # 我们自己关的，不触发回调
        self._closed_by_user = True
        if self.on_user_close is None:
            return
        try:
            self.on_user_close()
        except Exception:                                           # noqa: BLE001
            # 回调是「停服务 + 退出进程」。它自己出错的话至少别把看护
            # 线程也带走，留下一句无解释的报错
            import traceback

            traceback.print_exc()

    @property
    def running(self):
        """窗口真的还开着吗 —— **问进程，不问标志位**

        问的是真正的窗口进程，不是 spawn 出来的那个壳（它 2 秒就没了，
        拿它当判据会永远得到 False）
        """
        return self._pid is not None and self._be.alive(self._pid)

    @property
    def exit_code(self):
        """壳进程的退出码。「壳非 0 退出」是 Edge 起不来的唯一即时信号。"""
        return self._stub.returncode if self._stub is not None else None

    def status(self):
        return {"running": self.running, "url": self._url, "pid": self._pid,
                "profile_dir": str(self._profile_dir),
                "closed_by_user": self._closed_by_user,
                "error": self._last_error}
