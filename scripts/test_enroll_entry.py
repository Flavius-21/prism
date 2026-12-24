"""独立录入程序的入口（`enroll.py`）

## 这个脚本测什么

测**入口自己的那四件事**：参数怎么翻、单实例怎么判、崩溃往哪写、
关窗和关终端各走哪条收尾路。另外还有一条**静态**的、但很要紧的：
`enroll.py` 不能把 agent 拉进进程里。

## 它不测什么

**不真开 Edge 窗口**（那要一个人坐在机器前点 ✕）。`EnrollWindow` 的行为由
`test_enroll_web.py` 那半边和真机人工验收管。这里对窗口只验一件事：
**开不起来时不许抛异常** —— 那种情况下服务还好着，浏览器里照样能用，
所以"窗口起不来"必须是一条说得清的提示，不是一个回溯。

★ 也不真去占 8766：单实例那条用一个临时端口，不碰真端口 ——
  否则这个测试会把用户正在用的录入程序判成"已经在跑"。
"""

import ast
import io
import socket
import sys
import threading
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _console  # noqa: F401  Windows 控制台 UTF-8

import _sandbox  # noqa: E402

_sandbox.use_temp_memory("test_enroll_entry")

import enroll as entry  # noqa: E402
from src.modules import enroll_window  # noqa: E402
from src.modules.web_ui import BIND_HOST  # noqa: E402

_results = []


def check(name, cond, detail=""):
    _results.append(bool(cond))
    print(f"  {'✓' if cond else '✗'} {name}")
    if not cond and detail:
        print(f"      {detail}")
    return bool(cond)


def section(title):
    print(f"\n{'─' * 58}\n{title}\n{'─' * 58}")


def _free_port():
    """要一个**当前没人用**的端口。用完就还，不留着"""
    s = socket.socket()
    s.bind((BIND_HOST, 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _hold(port):
    """真的占住一个端口。返回 (socket, 放开的函数)"""
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((BIND_HOST, port))
    s.listen(1)
    return s, s.close


# ══════════════════════════════════════════════════════════
# 参数
# ══════════════════════════════════════════════════════════

def test_args():
    section("参数：只有 --no-ui 和 --port N")

    rest, ui = entry.build_args([])
    check("什么都不给 → 开窗，没有多余参数", (rest, ui) == ([], True),
          f"{rest} {ui}")

    rest, ui = entry.build_args(["--no-ui"])
    check("--no-ui → 不开窗", (rest, ui) == ([], False), f"{rest} {ui}")

    # ★ `--no-ui` 必须**摘掉**：留着它 parse_port 会当"认不出的参数"报错，
    #   而用户明明是照着用法说明敲的
    rest, ui = entry.build_args(["--no-ui", "--port", "8790"])
    check("--no-ui 被摘掉，剩下的交给 --port",
          (rest, ui) == (["--port", "8790"], False), f"{rest} {ui}")

    check("不给端口 → 用 DEFAULT_PORT",
          entry.parse_port([]) == 8766, str(entry.parse_port([])))
    check("--port 8790 → 8790", entry.parse_port(["--port", "8790"]) == 8790)

    for bad, why in ((["--port", "八千"], "端口不是数字"),
                     (["--port"], "给了 --port 没给值"),
                     (["--ui"], "把 agent 的参数照搬过来"),
                     (["--port", "1", "extra"], "多给了一个")):
        try:
            got = entry.parse_port(bad)
            check(f"{why} → 拒绝（不是当成默认值悄悄跑）", False, f"返回了 {got}")
        except SystemExit as e:
            check(f"{why} → 拒绝，且说的是人话", bool(str(e)), str(e))
        except Exception as e:                                      # noqa: BLE001
            check(f"{why} → 拒绝（不是抛别的异常）", False,
                  f"{type(e).__name__}: {e}")


# ══════════════════════════════════════════════════════════
# 单实例
# ══════════════════════════════════════════════════════════

def test_single_instance():
    section("单实例：端口就是判据")

    port = _free_port()
    check("没人在跑 → 不拦", entry.already_running(port) is False)

    sock, release = _hold(port)
    try:
        buf = io.StringIO()
        with redirect_stdout(buf):
            got = entry.already_running(port)
        check("端口被占 → 拦住", got is True)
        text = buf.getvalue()
        check("拦住时说的是「已经有一个在运行」", "已经有一个" in text, text)
        check("并告诉用户**怎么办**（不是只说「被占用」）",
              "任务栏" in text and "关掉它" in text, text)
        check("没有说 8765（那是 agent 的，说错了用户会去关错东西）",
              "8765" not in text, text)
    finally:
        release()

    check("放掉端口之后又不拦了", entry.already_running(port) is False)


# ══════════════════════════════════════════════════════════
# 崩溃落盘
# ══════════════════════════════════════════════════════════

def test_crash_log():
    section("崩了不消失：回溯落到 data/logs/")

    from src import paths

    path = entry.write_crash_log("Traceback (most recent call last):\n  假的\n")
    try:
        check("落盘成功且返回路径", path.exists(), str(path))
        check("写在 data/logs/ 下", path.parent == paths.LOG_DIR, str(path.parent))
        check("文件名带 enroll-error-（和 agent 的 launch-error- 分得开）",
              path.name.startswith("enroll-error-"), path.name)
        check("内容就是那份回溯", "假的" in path.read_text(encoding="utf-8"))
    finally:
        path.unlink(missing_ok=True)

    # 时间戳精确到秒：同一秒内崩两次会撞名。撞了就覆盖 —— 但那至少是
    # 「同一次崩溃」，而不是把上一份悄悄弄丢
    a = entry.write_crash_log("一")
    b = entry.write_crash_log("二")
    try:
        check("连着写两份不抛异常（撞名时覆盖，不是报错）",
              a.exists() and b.exists(), f"{a.name} / {b.name}")
    finally:
        a.unlink(missing_ok=True)
        b.unlink(missing_ok=True)


# ══════════════════════════════════════════════════════════
# 收尾：关窗 / 关终端
# ══════════════════════════════════════════════════════════

class _FakeWindow:
    """记下自己被关了没有，以及**相对停服**的先后。**不碰 Edge**

    `order` 是外面那个共享的列表：只有两边都往**同一个**列表里记，
    "先关窗再停服"这句话才是可验的。各记各的等于没记。
    """

    def __init__(self, order):
        self.order = order
        self.closed = 0

    def close(self):
        self.closed += 1
        self.order.append("window")
        return True, "（桩）关了"


def test_stop_everything():
    section("收尾：先关窗，再停服")

    from src.web import enroll_app

    order, real_shutdown = [], enroll_app.shutdown
    try:
        enroll_app.shutdown = lambda *a, **k: (order.append("server"), (True, ""))[1]
        real = entry._window["w"]
        fake = _FakeWindow(order)
        entry._window["w"] = fake
        try:
            entry.stop_everything()
        finally:
            entry._window["w"] = real
        check("关窗被调到了", fake.closed == 1, str(fake.closed))
        check("停服被调到了", "server" in order, str(order))
        # ★ 顺序要**真的**记账才验得出来。反过来的话，窗口会有一瞬间
        #   连不上服务器 —— 那一下正好是用户在盯着"它是不是卡住了"的一下
        check("先关窗、再停服（不是倒过来）",
              order == ["window", "server"], str(order))
    finally:
        enroll_app.shutdown = real_shutdown

    # 没有窗口（--no-ui，或窗口没起来）时不能炸
    real = entry._window["w"]
    entry._window["w"] = None
    try:
        enroll_app.shutdown = lambda *a, **k: (True, "")
        try:
            entry.stop_everything()
            check("没有窗口时收尾不抛异常（`--no-ui` 那条路）", True)
        except Exception as e:                                      # noqa: BLE001
            check("没有窗口时收尾不抛异常（`--no-ui` 那条路）", False,
                  f"{type(e).__name__}: {e}")
    finally:
        enroll_app.shutdown = real_shutdown
        entry._window["w"] = real

    # 停服失败要**说出来**（端口没还回去是要用户动手的事）
    real = entry._window["w"]
    entry._window["w"] = None
    try:
        enroll_app.shutdown = lambda *a, **k: (False, "端口 8766 仍被占用")
        buf = io.StringIO()
        with redirect_stdout(buf):
            entry.stop_everything()
        check("停服失败时不吞掉那句话",
              "仍被占用" in buf.getvalue(), buf.getvalue())
    finally:
        enroll_app.shutdown = real_shutdown
        entry._window["w"] = real


def test_window_failure_is_not_fatal():
    section("窗口起不来 ≠ 程序坏：服务还在，浏览器里照样能用")

    # `open_window` 里是 `from src.modules.enroll_window import EnrollWindow`，
    # 所以桩要打在**那个模块的属性**上（`EnrollWindow.open` 里查的是
    # `find_edge()`，那是模块级函数，被 `EnrollWindow` 直接引用）
    from src.modules import enroll_window as ew

    real_find = ew.find_edge
    ew.find_edge = lambda: None
    try:
        buf = io.StringIO()
        with redirect_stdout(buf):
            ok = entry.open_window("http://127.0.0.1:8766")
        check("找不到 Edge → 返回 False（不是抛异常）", ok is False)
        text = buf.getvalue()
        check("说的是「装一个 Edge」或「直接在浏览器里打开」",
              "Edge" in text and "浏览器" in text, text)
        check("并把地址给出来了（用户能照着手动开）",
              "http://127.0.0.1:8766" in text, text)
        check("失败时没有把窗口记进 _window（否则收尾会去关一个不存在的东西）",
              entry._window["w"] is None, str(entry._window["w"]))
    finally:
        ew.find_edge = real_find


def test_console_close_handler():
    section("关终端窗口 = 也要退出")

    from src import console

    # 逻辑那半（CTRL_CLOSE_EVENT 触发、Ctrl-C 让路、清理出错也返回 True）
    # 由 `test_launcher.py` 的 `test_console_close` 管着，不在这里重抄一遍 ——
    # 那份逻辑只有一份实现（src/console.py），所以断言也只该有一份。
    #
    # 这里管的是**接线**：这个进程有没有控制台取决于怎么起的，
    # 所以验的是「装上就留引用」（留不住 → 回调被回收 → 关窗时跳进已释放内存）
    before = len(console.HANDLERS)
    h = console.install_console_close_handler(lambda: None)
    check("装上了就留下回调引用", len(console.HANDLERS) - before == (1 if h else 0),
          f"装了={h is not None}")

    # ★ `enroll.py` 那个 `_cleanup` 是闭包，没法直接调。所以验的是它装的是
    #   **同一份**接线：自己抄一遍 ctypes 的话，某天只改一边，录入程序就会
    #   重新开始留孤儿窗口（而 agent 那边是好的，最容易被当成"偶发"）
    src = Path(entry.__file__).read_text(encoding="utf-8")
    check("`enroll.py` 用的是 src.console 那份接线（不是自己抄一遍 ctypes）",
          "from src.console import" in src and "SetConsoleCtrlHandler" not in src,
          "自己接线 = 两份会漂移")
    check("并且真的把它装上了（不是 import 了没用）",
          "install_console_close_handler()" in src)


# ══════════════════════════════════════════════════════════
# ★ 静态：入口不能把 agent 拉进进程
# ══════════════════════════════════════════════════════════

#: 这些模块一 import 就在本进程里建单例（模型 / 摄像头 / 对话）。
#: 名字写**全**：后缀匹配会把没状态的流水线包（`src.vision`）也算进来
_AGENT_ONLY = (
    "src.conversation",
    "src.modules.hearing",
    "src.modules.vision",
    "src.modules.manager",
    "src.modules.microphone",
    "main",
)


def _imported_names(path):
    """源码里 import 了哪些顶层模块名（AST，不是子串匹配）"""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.append(node.module)
    return names


def test_no_agent_in_process():
    section("★ 入口不能把 agent 拉进这个进程")

    found = [n for n in _imported_names(entry.__file__) if n in _AGENT_ONLY]
    check("`enroll.py` 没有 import 任何 agent 单例", not found, str(found))

    # ★ 尺子不是空的：同一套扫法要从**别的**文件里量出东西来，
    #   否则"没找到"只说明扫描器是坏的
    probe = _imported_names(Path("launch.py").resolve())
    check("扫描器不是空的（同一个扫法从 launch.py 里量得出 main）",
          "main" in probe, str(probe))

    # 转念一想，这条其实是**行为**断言：真 import 一遍，看进程里多了什么。
    # 静态那条挡得住"写出来的 import"，挡不住"某种间接引入"
    import subprocess

    code = (
        "import sys;"
        f"sys.path.insert(0, {str(Path(entry.__file__).parent)!r});"
        "import enroll;"
        "bad=[m for m in ('src.conversation','src.modules.hearing',"
        "'src.modules.vision','src.modules.manager','src.modules.microphone')"
        " if m in sys.modules];"
        "print('LEAK', bad)"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
    line = [l for l in (r.stdout or "").splitlines() if l.startswith("LEAK")]
    check("真的 import 一遍也没有（静态那条挡不住间接引入）",
          line and line[0] == "LEAK []", (line or [r.stdout, r.stderr])[0][:200])


# ══════════════════════════════════════════════════════════
# ★ 和 agent 同时开着
# ══════════════════════════════════════════════════════════

def _claim_rule():
    """从**真代码**里把「靠什么认领一个 Edge 窗口」这条规则抠出来。

    `app_window._PS_LIST` 里那句 `-like '*__TOKEN__*'` 就是规则本身 ——
    PowerShell 的 `-like` 配 `*x*` 等于**子串包含**。这里把通配符那一段
    抠出来，而不是在测试里另写一句"目录名互相子串就算同一个"：
    后者只是我对那段代码的理解，改坏了它不会跟着红。

    返回 `(通配模板, 匹配函数)`。模板里 `__TOKEN__` 是待填的目录名。
    """
    import re as _re

    from src.modules.app_window import _PS_LIST

    m = _re.search(r"-like\s+'([^']*__TOKEN__[^']*)'", _PS_LIST)
    if not m:
        return None, None

    pattern = m.group(1)

    def matches(token, command_line):
        """PowerShell `-like` 的子串那一档：模板两边是 `*` 就成了包含判断"""
        if not (pattern.startswith("*") and pattern.endswith("*")):
            return False            # 变成精确匹配了 —— 那下面的结论全部作废
        needle = pattern.strip("*").replace("__TOKEN__", token)
        return needle in command_line

    return pattern, matches


def test_coexist_with_agent():
    section("★ 和 agent 同时开着不互杀")

    name = enroll_window.PROFILE_DIR.name
    agent = enroll_window.AGENT_PROFILE_NAME
    check("录入程序的 profile 目录名是 profile-editor",
          name == "profile-editor", name)
    check("两个目录名互不为子串",
          agent not in name and name not in agent, f"{name} vs {agent}")
    ok, why = enroll_window.check_profile_dir()
    check("自查通过", ok, why)

    # ★ 上面那条只是"我读了两个常量"。真正要证的是：**按代码里那条规则**，
    #   agent 启动时的 kill_leftovers() 认不出录入程序的窗口。
    pattern, matches = _claim_rule()
    check("从 _PS_LIST 里抠出了认领规则（是子串匹配，不是精确匹配）",
          pattern is not None, str(pattern))

    if matches is not None:
        # 一边进程的命令行长这样（含自己的 profile 目录）
        agent_cmdline = (f'"C:\\...\\msedge.exe" --app=http://127.0.0.1:8765 '
                         f'--user-data-dir=D:\\...\\data\\{agent}')
        here = f'D:\\...\\data\\{name}'
        check("★ agent 的 kill_leftovers 认不出录入程序的窗口",
              not matches(agent, here), f"token={agent!r}")
        # 探针：同一条规则对**自己的**窗口必须认得出来 —— 否则上面那条
        # "认不出"只说明这个匹配函数恒 False
        check("（探针）同一条规则认得出 agent 自己的窗口",
              matches(agent, agent_cmdline), agent_cmdline)
        check("（探针）它也确实会认错互为子串的名字 —— 这就是那个坑的机理",
              matches(agent, "D:\\...\\data\\profile-editor-browser-profile"),
              "认错才是要防的事；认不错就说明这条验证是空的")

    # 反而：录入程序认不出 agent 的窗口（不然它开窗时会杀掉 agent）
    check("反过来，录入程序也认不出 agent 的窗口",
          not matches(name, agent_cmdline))

    # 两个库：agent 侧和录入程序侧指向同一个 events.db
    from src.memory.store import store as agent_store
    from src.web.enroll_app import store as enroll_store

    check("两边写的是同一个库（录进去的人 agent 立刻看得到）",
          Path(agent_store.db_path) == Path(enroll_store.db_path),
          f"{agent_store.db_path} / {enroll_store.db_path}")


# ══════════════════════════════════════════════════════════
# 真的起一遍（子进程）
# ══════════════════════════════════════════════════════════

def test_real_boot():
    """真起一个子进程跑 `enroll.py --no-ui`，然后 HTTP 敲一下。

    ## 为什么值得起一个真进程

    上面那些断言验的全是**函数**。而"双击能不能用"落在一条只有这一步
    才走得到的路上：`main()` 的参数翻译 → `serve()` → 端口真的监听 →
    页面真的取得回来。这条路上的每一环都可以是对的，而拼起来是坏的。

    ★ 顺带钉住一件看不见的事：**输出必须是行缓冲的。**
      子进程的 stdout 是个管道（不是控制台），默认块缓冲 —— 启动那几行
      会卡在缓冲区里，程序一崩日志就是空的。实测过一次（`--no-ui`
      重定向到文件，文件里一个字都没有）。读得到那一行 = 缓冲方式是对的。

    ★ 用**自己挑的空闲端口**，不碰 8766：这个测试不该去打扰用户正在用的
      那个录入程序，也不该因为它开着而变红。
    """
    section("真起一遍：--no-ui 起子进程 + HTTP 敲一下")

    import subprocess
    import time as _time
    import urllib.request

    from src.modules.web_ui import port_in_use

    port = _free_port()
    proc = subprocess.Popen(
        [sys.executable, str(Path(entry.__file__)), "--no-ui", "--port", str(port)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
        cwd=str(Path(entry.__file__).parent))

    lines = []

    def _reader():
        for line in proc.stdout:
            lines.append(line.rstrip("\n"))

    t = threading.Thread(target=_reader, daemon=True)
    t.start()

    try:
        deadline = _time.time() + 20
        while _time.time() < deadline:
            if any("录入服务已启动" in l for l in lines):
                break
            if proc.poll() is not None:
                break
            _time.sleep(0.2)

        check("启动那句话**读得到**（= 输出是行缓冲的，不是卡在缓冲区里）",
              any("录入服务已启动" in l for l in lines),
              f"退出码={proc.poll()}，读到={lines[:4]}")
        check("端口真的在监听", port_in_use(BIND_HOST, port), f":{port}")
        check("启动横幅里给了地址（用户能照着开）",
              any(f"127.0.0.1:{port}" in l for l in lines), str(lines[:3]))

        # 真敲一下页面和状态接口 —— 这才是"双击能用"的那一下
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as r:
            body = r.read().decode("utf-8", "replace")
        check("GET / → 200 且是一整页 HTML（不是空壳）",
              "<!DOCTYPE html" in body and len(body) > 2000, str(len(body)))
        check("页面里写着程序自己的名字", "人物档案录入" in body)

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=5) as r:
            state = r.read().decode("utf-8")
        check("/api/state 报得出三个模型槽（页面靠它显示「加载中」）",
              all(k in state for k in ("face", "voice", "asr")), state[:120])
        check("★ 起完之后三个模型都还是**冷的** —— 这一路不该顺手加载模型",
              '"state":"cold"' in state.replace(" ", ""), state[:200])

        # 绑的还是 127.0.0.1：这是用户房间的摄像头画面与录音，
        # 绝不放宽（`enroll_app` 文件头那段）
        check("只绑 127.0.0.1",
              any("127.0.0.1" in l for l in lines)
              and not any("0.0.0.0" in l for l in lines), str(lines))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)

    deadline = _time.time() + 10
    while _time.time() < deadline and port_in_use(BIND_HOST, port):
        _time.sleep(0.2)
    check("进程结束后端口还回去了（不是留个占着端口的孤儿）",
          not port_in_use(BIND_HOST, port), f":{port} 还被占着")


CHECKLIST = """
============================================================
人工验收清单（独立录入程序）—— 自动化的部分只说明"代码里写了什么"
============================================================
 1. 双击桌面「人物档案录入」→ 出一个小窗口（无地址栏、无标签页），
    标题是「人物档案录入」
 2. 窗口一打开，三个模型槽显示「加载中」→ 十几秒内变成「就绪」
    （首次会久一些；失败的那一栏旁边要有「重试」按钮）
 3. 个人信息：填名字 + 角色 + 生日 → 保存 → 关掉窗口再打开，还在
 4. 生日存的是生日，界面上算出来的年龄**不会**被存进去
    （改了生日，年龄跟着变）
 5. 照片：拖一张手机拍的正面照进去 → 图上画出人脸框 → 点其中一个 → 入库
 6. ★ 拖一张**两个人的合照**进去 → 必须画出**两个**框让你选，
    不能自己挑一个（自动挑错了是静默录错人）
 7. 照片传完之后，`data/` 下**不该**多出任何图片文件
    （只有 events.db 变了；程序里没有任何一行写素材）
 8. 音频：传一段自己说话的录音 → 列出各段文字和净语音秒数 → 点一段 → 入库
 9. ★ 传一段**两个人说话**的录音 → 各段文字列出来，你认得出哪段是自己
    （这一步验的就是"不自动挑段"这个决定）
10. ★ 只传一段就入库 → 界面上显示「声纹：1 遍 · 低置信度」，
    不许显示成和三遍一样
11. 传三段（三次上传）→ 显示「3 遍」，没有低置信度
12. 故意传两段不同人念的 → 拒绝入库，并说清"重录一次 / 换安静的地方"
13. 现场采集：点「拍脸」→ 摄像头灯亮 → 采完灯灭；
    点「录声纹」→ 录完麦克风释放
14. 什么都不做时，摄像头灯不该亮着、麦克风不该被占
15. ★ 打开 agent（`launch.py`）→ 两边**同时开着**都能用：
    agent 的实时影像正常，录入程序也能保存
16. ★ 关掉 agent 的应用窗口 → 录入程序的窗口**必须还在**
    （profile 目录名互不为子串，见 enroll_window.py）
17. 关掉录入窗口 → 终端里出现「录入窗口已关闭」，且 8766 端口释放
18. 关掉录入程序的终端窗口 → 录入窗口跟着消失（不留孤儿）
19. 重复双击 → 提示「已经有一个在运行」，不重复启动
20. ★ 录完之后打开 agent，让本人站到摄像头前 / 喊唤醒词 ——
    **两边都认得出来**。这一条才是"文件录入到底准不准"的唯一答案
============================================================
"""


def main():
    print("=" * 60)
    print("独立录入程序入口 enroll.py")
    print("=" * 60)
    test_args()
    test_single_instance()
    test_crash_log()
    test_stop_everything()
    test_window_failure_is_not_fatal()
    test_console_close_handler()
    test_no_agent_in_process()
    test_coexist_with_agent()
    test_real_boot()
    print(CHECKLIST)

    passed = sum(_results)
    total = len(_results)
    if passed == total:
        print(f"✅ 全部通过：{passed}/{total}")
        return 0
    failed = [i + 1 for i, ok in enumerate(_results) if not ok]
    print(f"❌ {passed}/{total}，失败的是第 {failed} 条")
    return 1


if __name__ == "__main__":
    sys.exit(main())
