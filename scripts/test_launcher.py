"""启动器与应用窗口验证

## 验的是哪五件事

1. **核心模块无条件启动** —— 用户某次随手 `/modules off web`，下次双击启动器
   必须照样有界面。这一条错了不会报错，只会「看起来没反应」。
2. **窗口命令本身** —— 绑的是 loopback 不是 0.0.0.0、profile 不在 C 盘、
   用的是 `--app`。这些藏在一个 subprocess 调用里就没法验了，
   所以 build_args 被单独拆出来。
3. **★ 跟踪的是浏览器主进程，不是那个壳** —— 实测 `msedge.exe` 是个转交用的
   壳，2 秒内自己退出，窗口由另一个进程持有。拿壳当判据的后果是「启动 agent
   = 关掉 agent」。这是本模块最贵的一个坑，所以专门有断言钉住它。
4. **两条关窗路径必须分开** —— 用户关窗要退出整个 agent，
   我们调 stop() 不能（否则 `/modules off app_window` 会把整个 agent 带走）。
5. **单实例判据** —— 靠 8765 能否 bind，不靠进程名。

## 真的调 Windows API，但不真的开浏览器

进程存活 / 等待这两件事（GetExitCodeProcess / WaitForSingleObject）在这里
**真的调**，用真的进程验 —— 假不了，也不该假。窗口本身则用注入的假 backend，
因为「关掉窗口」这件事在无人值守时无法真实触发。
真实 Edge 的进程模型由 `scripts/diag_app_window.py` 单独实测。
"""

import _console  # noqa: F401  (Windows 控制台 UTF-8)
import contextlib
import io
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _sandbox  # noqa: E402

_sandbox.use_temp_memory("test_launcher")
_sandbox.use_temp_state("test_launcher")   # 不污染真实的模块开关

import launch  # noqa: E402
import main as agent_main  # noqa: E402
import src.modules.manager as manager_module  # noqa: E402
from src.modules import CORE_MODULES, UI_MODULE, register_builtin  # noqa: E402
from src.modules.app_window import (  # noqa: E402
    PROFILE_DIR,
    AppWindowModule,
    build_args,
    find_edge,
    process_alive,
    wait_process_exit,
)
from src.modules.base import Module  # noqa: E402
from src.modules.manager import ModuleManager, manager  # noqa: E402
from src.paths import DATA_DIR  # noqa: E402

_results = []


def check(name, cond, detail=""):
    _results.append(bool(cond))
    print(f"  {'✓' if cond else '✗'} {name}")
    if not cond and detail:
        print(f"      {detail}")
    return bool(cond)


def section(title):
    print(f"\n{'─' * 56}\n{title}\n{'─' * 56}")


# ══════════════════════════════════════════════════════════
# 测试替身
# ══════════════════════════════════════════════════════════

class FakeModule(Module):
    """假模块：不碰任何资源，只记「被启动过几次」"""

    def __init__(self, name, default_enabled=False, depends_on=()):
        self.name = name
        self.description = f"测试用假模块 {name}"
        self.default_enabled = default_enabled
        self.depends_on = tuple(depends_on)
        self.tools = ()
        self.starts = 0
        self._running = False

    @property
    def running(self):
        return self._running

    def check(self):
        return True, "就绪"

    def start(self, **kwargs):
        self.starts += 1
        self._running = True
        return True, f"{self.name} 已启动"

    def stop(self, **kwargs):
        self._running = False
        return True, f"{self.name} 已停止"

    def status(self):
        # 真 web 模块的 status 里必须有 url —— bootstrap_modules 会读它
        return {"running": self._running, "url": "http://127.0.0.1:8765"}


class FakeProc:
    """假的「壳」进程"""

    def __init__(self, pid=4242):
        self.pid = pid
        self.returncode = None

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = 0


class FakeBackend:
    """假的 Edge 后端。所有跟 Edge 打交道的事都在这里被替换掉

    窗口的「死活」由一个 Event 表示 —— 对应真实实现里「内核等待那个 pid
    退出」。`resolve` 返回的 pid 刻意和壳进程不同，以便钉住那个坑。
    """

    def __init__(self, browser_pid=7777, resolve_ok=True):
        self.browser_pid = browser_pid
        self.resolve_ok = resolve_ok
        self.stub = FakeProc()
        self.is_alive = False
        self.closed = False
        self.log = []                 # 事件顺序，用来验「先清残留再 spawn」
        self.calls = []               # spawn 的参数，用来验「打开的是哪个地址」
        self._gone = threading.Event()

    # ── 模块会调用的接口 ──

    def spawn(self, url, profile_dir):
        self.log.append("spawn")
        self.calls.append({"url": url, "profile_dir": profile_dir})
        self.is_alive = True
        return self.stub

    def resolve(self, profile_dir, url):
        self.log.append("resolve")
        return self.browser_pid if self.resolve_ok else None

    def wait(self, pid, timeout=None):
        self._gone.wait(timeout)
        return True

    def alive(self, pid):
        return self.is_alive

    def close(self, pid, timeout=8.0):
        self.log.append("close")
        self.closed = True
        self.is_alive = False
        self._gone.set()
        return True, "应用窗口已关闭"

    def kill_leftovers(self, profile_dir=PROFILE_DIR):
        self.log.append("kill_leftovers")
        return 0

    # ── 测试用的动作 ──

    def user_closes_window(self):
        """模拟用户点了 ✕"""
        self.is_alive = False
        self._gone.set()


# ══════════════════════════════════════════════════════════
# 1. 核心模块
# ══════════════════════════════════════════════════════════

def test_core_declared():
    section("核心模块清单")

    check("CORE_MODULES 非空", bool(CORE_MODULES),
          "没有核心模块就没有「必开的交互入口」了")
    check("web 是核心模块", "web" in CORE_MODULES, f"当前: {CORE_MODULES}")
    check("核心模块不含窗口", UI_MODULE not in CORE_MODULES,
          "窗口是最外面那层壳，关掉它还能用浏览器看同一个地址，不该按核心算")

    register_builtin()
    missing = [n for n in CORE_MODULES + (UI_MODULE,) if n not in manager]
    check("核心模块与窗口都在注册表里", not missing,
          f"拼错或忘了注册: {missing}（这种错会让核心模块静默失效）")


def test_core_forced_on():
    section("核心模块无条件启动（开关关着也启动）")

    fake = ModuleManager()
    core = FakeModule("web")
    optional = FakeModule("vision")
    window = FakeModule(UI_MODULE, depends_on=("web",))
    fake.register(core)
    fake.register(optional)
    fake.register(window)

    # 把全局 manager 换成假的。bootstrap_modules 是**调用时**才
    # `from src.modules.manager import manager`，所以能换得掉
    real = manager_module.manager
    manager_module.manager = fake
    try:
        check("开关文件里 web 是关的", not fake.is_enabled("web"),
              "这一条不成立的话下面的验证就白做了")
        check("开关文件里 vision 是关的", not fake.is_enabled("vision"))

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            agent_main.bootstrap_modules(ui=True)
        report = out.getvalue()

        check("开关关着，web 还是被启动了", core.running,
              "这一条错了的表现：双击启动器得到一个没有任何界面的 agent，且不报错")
        check("非核心模块尊重开关（vision 没被启动）", not optional.running,
              "核心模块的强制启动不能顺带把普通开关也废掉")
        check("--ui 会打开交互窗口", window.running)
        check("启动前的报告不把「依赖还没起来」当成模块不可用",
              "依赖的模块未运行" not in report,
              "报告是在启动之前打的，用 manager.check() 会让有依赖的模块显示 ✗，"
              "和同一屏里 ✓ 的核心模块自相矛盾")
        check("报告里 web 标为核心", "[核心]" in report, report)
        check("报告里窗口标为本次要开", "[窗口]" in report, report)
    finally:
        manager_module.manager = real


def test_window_reported_once():
    section("窗口已由开关启动时，不重复报一次")

    fake = ModuleManager()
    core = FakeModule("web")
    window = FakeModule(UI_MODULE, depends_on=("web",))
    fake.register(core)
    fake.register(window)
    # 上次启动器把它记成了 enabled —— 这次它会先被开关那轮启动
    # persist=False：别把这份状态写进共享的临时状态文件，影响后面的测试
    fake.set_enabled(UI_MODULE, True, persist=False)

    real = manager_module.manager
    manager_module.manager = fake
    try:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            agent_main.bootstrap_modules(ui=True)
        report = out.getvalue()

        check("窗口仍然在运行", window.running)
        check("窗口在「已启动」里出现过", "app_window" in report, report)
        check("没有第二条「已在运行」的重复报告", "已在运行" not in report, report)
    finally:
        manager_module.manager = real


# ══════════════════════════════════════════════════════════
# 2. 进程存活 / 等待（真的调 Windows API）
# ══════════════════════════════════════════════════════════

def test_process_helpers():
    section("进程存活与等待（真的调 Windows API）")

    check("自己活着", process_alive(os.getpid()))
    check("不存在的 pid 判为不活", not process_alive(999999),
          "OpenProcess 失败时要如实返回 False，不能抛")

    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(3)"]
    )
    check("刚起的子进程活着", process_alive(child.pid))

    started = time.monotonic()
    ok = wait_process_exit(child.pid, timeout=20)
    elapsed = time.monotonic() - started

    check("子进程退出时等待返回", ok)
    check("等待是真的在等，不是立刻返回", 2.0 < elapsed < 15.0,
          f"用时 {elapsed:.1f}s —— 若接近 0，说明等待没接上真正的进程")
    check("退出之后判为不活", not process_alive(child.pid))


# ══════════════════════════════════════════════════════════
# 3. 窗口命令与生命周期
# ══════════════════════════════════════════════════════════

def test_check_message():
    section("依赖检查")

    ok, msg = AppWindowModule.check()
    edge = find_edge()
    print(f"  Edge: {edge or '未找到'}")

    check("check 返回布尔 + 说明", isinstance(ok, bool) and bool(msg))
    check("找得到 Edge 时判为可用", ok == (edge is not None),
          f"ok={ok} 但 find_edge()={edge}")
    if not ok:
        check("缺 Edge 时给出可执行的替代方案", "http" in msg,
              f"只说「失败」用户没法处理: {msg}")


def test_window_requires_web():
    section("没有网页界面就不开窗口")

    from src.modules.web_ui import web_ui

    if web_ui.running:
        web_ui.stop()

    be = FakeBackend()
    win = AppWindowModule(backend=be)
    ok, msg = win.start()

    check("拒绝启动", not ok)
    check("说明里指出要先开 web", "web" in msg, msg)
    check("没有真的去拉浏览器", "spawn" not in be.log,
          "先检查再 spawn 的顺序错了 —— 会弹出一个打不开的空窗口")


def test_window_command():
    section("窗口命令与进程跟踪")

    from src.modules.web_ui import web_ui

    ok, msg = web_ui.start()
    check("网页界面能起来", ok, msg)

    be = FakeBackend()
    win = AppWindowModule(backend=be)
    ok, msg = win.start()

    check("窗口启动成功", ok, msg)
    check("先清残留再 spawn", be.log[:2] == ["kill_leftovers", "spawn"], str(be.log))
    check("打开的就是网页界面的地址",
          len(be.calls) == 1 and be.calls[0]["url"] == "http://127.0.0.1:8765",
          str(be.calls))
    check("★ 跟踪的是浏览器主进程，不是那个壳",
          win.status()["pid"] == be.browser_pid != be.stub.pid,
          f"status pid={win.status()['pid']}，壳 pid={be.stub.pid}；"
          f"拿壳当判据会变成「启动 agent = 关掉 agent」")
    check("running 反映窗口进程还活着", win.running)

    # 命令本身 —— 不依赖 Edge 是否安装
    args = build_args(find_edge() or "msedge.exe", "http://127.0.0.1:8765", PROFILE_DIR)
    joined = " ".join(args)

    check("用了 --app（无地址栏的壳）", "--app=http://127.0.0.1:8765" in joined, joined)
    check("绑的是 loopback，不是 0.0.0.0", "0.0.0.0" not in joined,
          "这是用户房间的摄像头画面")
    check("给了专属 --user-data-dir", "--user-data-dir=" in joined,
          "它同时是反查浏览器进程的唯一凭据")
    check("profile 不在 C 盘", not str(PROFILE_DIR).upper().startswith("C:"),
          str(PROFILE_DIR))
    check("profile 在项目的 data 目录下", DATA_DIR in PROFILE_DIR.parents,
          str(PROFILE_DIR))
    check("按灭了 Edge 的后台常驻", "--disable-background-mode" in joined,
          "后台模式会让浏览器进程在窗口关掉后继续活着，关窗就退不掉了")

    ok2, msg2 = win.start()
    check("重复启动是幂等的", ok2 and be.log.count("spawn") == 1,
          f"{msg2}（spawn {be.log.count('spawn')} 次）")

    win.stop()
    check("stop 真的关掉了窗口", be.closed)
    check("stop 之后 running 为假", not win.running)
    check("stop 是幂等的", win.stop()[0])

    web_ui.stop()


def test_resolve_failure():
    section("反查不到窗口进程时（宁可说没起来）")

    from src.modules.web_ui import web_ui

    web_ui.start()

    be = FakeBackend(resolve_ok=False)
    win = AppWindowModule(backend=be)
    ok, msg = win.start()

    check("按启动失败处理", not ok, msg)
    check("running 为假 —— 不谎报一个自己感知不到的窗口", not win.running)
    check("说明里给出替代方案", "8765" in msg or "浏览器" in msg, msg)
    check("把可能已经开起来的窗口收掉了", be.log.count("kill_leftovers") >= 2,
          "留一个「关了也不会退出 agent」的窗口，比没有窗口更糟")

    web_ui.stop()


def test_close_paths():
    section("用户关窗 vs 我们关窗")

    from src.modules.web_ui import web_ui

    web_ui.start()

    # ── 用户关窗：必须触发退出回调 ──
    fired = threading.Event()
    be = FakeBackend()
    win = AppWindowModule(backend=be)
    win.on_user_close = fired.set
    win.start()
    be.user_closes_window()                # 用户点了 ✕
    check("用户关窗触发了退出回调", fired.wait(2.0),
          "这是「关闭界面 = 关闭整个 agent」的全部实现")

    # ── 我们自己关窗：绝不能触发回调 ──
    fired2 = threading.Event()
    be2 = FakeBackend()
    win2 = AppWindowModule(backend=be2)
    win2.on_user_close = fired2.set
    win2.start()
    win2.stop()
    check("我们自己关窗不触发退出回调", not fired2.wait(0.5),
          "不分开的话 /modules off app_window 会把整个 agent 一起带走")

    # ── main.py 有没有把它挂上 ──
    register_builtin()
    window = manager.get(UI_MODULE)
    window.on_user_close = None
    agent_main.install_window_close_hook()
    check("main.py 把关窗回调挂上了", callable(window.on_user_close),
          "挂不上就是「关了窗口 agent 还在后台跑」")
    window.on_user_close = None            # 别让后面的测试碰到它

    # main() 是**无条件**调它的（不只在 --ui 下），所以要能安全空转：
    # 否则「/modules on app_window 开的窗口关了不退出」会让那句
    # 「关掉它 = 退出整个 agent」变成假承诺
    real = manager_module.manager
    manager_module.manager = ModuleManager()      # 一个模块都没注册
    try:
        agent_main.install_window_close_hook()
        safe = True
    except Exception as e:
        safe = False
        print(f"      {type(e).__name__}: {e}")
    finally:
        manager_module.manager = real
    check("一个模块都没注册时挂回调也不报错", safe,
          "main() 无条件调用它，不能因为没窗口就炸")

    web_ui.stop()


def test_console_close():
    section("关掉终端窗口也要干净退出")

    # 真 CTRL_CLOSE_EVENT 只能人工点 ✕ 产生，没法自动化；但处理逻辑
    # 和 Windows 接线是分开的两件东西，逻辑可以直接调
    calls = []
    handler = agent_main.make_close_handler(lambda: calls.append("clean"))
    check("点终端 ✕（CTRL_CLOSE_EVENT）会触发清理",
          handler(2) is True and calls == ["clean"])

    # Ctrl-C 必须留给 Python。返回 True 会拦下它 —— 用户想打断一次回答，
    # 结果整个 agent 被关掉
    check("Ctrl-C 不触发清理（留给 KeyboardInterrupt）",
          handler(0) is False and calls == ["clean"],
          "拦下来就成了「打断一次回答 = 关掉整个 agent」")

    boom = agent_main.make_close_handler(
        lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    with contextlib.redirect_stderr(io.StringIO()):
        ok = boom(2)
    check("清理里出错也返回 True", ok is True,
          "返回 False 会让系统再走一遍默认处理（硬杀），做成的部分白做")

    # 接线本身。这个进程有没有控制台取决于怎么起的，所以验的是
    # 「装上就留引用，装不上就不留」—— 留不住引用的话，回调被回收之后
    # 系统下次送事件会跳进已释放的内存
    before = len(agent_main._console_handlers)
    h = agent_main.install_console_close_handler(lambda: None)
    grew = len(agent_main._console_handlers) - before
    check("装上了就留下回调引用", grew == (1 if h else 0),
          f"装了={h is not None}，引用增加={grew}")

    # 收尾函数本身：真的去停模块了吗
    stopped = []
    real = agent_main.stop_everything
    agent_main.stop_everything = lambda: (stopped.append(True), {})[1]
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            agent_main._console_close_cleanup()
    finally:
        agent_main.stop_everything = real
    check("关终端时真的去停了模块", stopped == [True],
          "不停模块的话，端口和摄像头要等下次启动才发现还占着")
    check("并且说清楚了为什么退出", "终端窗口已关闭" in buf.getvalue(),
          buf.getvalue())


# ══════════════════════════════════════════════════════════
# 4. 启动器
# ══════════════════════════════════════════════════════════

def test_launch_args():
    section("启动器参数翻译")

    check("默认补 --ui", launch.build_args([]) == ["--ui"], str(launch.build_args([])))
    check("--no-ui 被摘掉且不补 --ui",
          launch.build_args(["--no-ui"]) == [],
          "不摘的话 main.py 的 argparse 会直接报错退出")
    check("其余参数原样透传",
          launch.build_args(["--llm", "deepseek"]) == ["--llm", "deepseek", "--ui"],
          str(launch.build_args(["--llm", "deepseek"])))


def test_main_parser():
    section("main.py 的参数")

    parser = agent_main.build_parser()
    check("认识 --ui", parser.parse_args(["--ui"]).ui is True)
    check("默认不开窗口", parser.parse_args([]).ui is False)
    check("--llm 仍然可用", parser.parse_args(["--llm", "deepseek"]).llm == "deepseek")

    # argv 真的被用上了吗（launch.py 靠这条传参）
    try:
        with contextlib.redirect_stderr(io.StringIO()):   # argparse 的报错别刷屏
            agent_main.main(["--no-such-flag"])
        rejected = False
    except SystemExit as e:
        rejected = (e.code == 2)
    check("main() 真的接受 argv 列表", rejected,
          "main() 若只读 sys.argv，launch.py 的 --ui 就传不进去")


def test_single_instance():
    section("单实例判据（8765 能否 bind）")

    from src.modules.web_ui import web_ui

    web_ui.start()

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        busy = launch.already_running()
    check("端口被占时判为已在运行", busy)
    check("告诉了用户去哪个地址", "127.0.0.1:8765" in buf.getvalue(), buf.getvalue())

    web_ui.stop()

    buf2 = io.StringIO()
    with contextlib.redirect_stdout(buf2):
        busy2 = launch.already_running()
    check("端口释放后判为未运行", not busy2)
    check("没在跑时不啰嗦", buf2.getvalue() == "", buf2.getvalue())


def main():
    print("启动器与应用窗口验证")
    print("=" * 56)

    test_core_declared()
    test_core_forced_on()
    test_window_reported_once()
    test_process_helpers()
    test_check_message()
    test_window_requires_web()
    test_window_command()
    test_resolve_failure()
    test_close_paths()
    test_console_close()
    test_launch_args()
    test_main_parser()
    test_single_instance()

    passed = sum(_results)
    total = len(_results)
    print("\n" + "=" * 56)
    if passed == total:
        print(f"✅ 全部通过：{passed}/{total}")
        return 0
    print(f"❌ 失败 {total - passed} 项：通过 {passed}/{total}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
