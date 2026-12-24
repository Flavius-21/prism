"""麦克风单例验证

分两段：
  **不需要硬件**（1–5）—— CHUNK 关卡、静态检查、租约模型、队列压力、
                           录音文件名不撞
  **需要硬件**（6–8）  —— 512 点/帧、帧率、双租约共存、真释放、
                           stop 顺序、mic_record 的租约路径

没有麦克风时第 6–8 节会跳过并**明确打印原因**，不会伪装成通过。

★ 本文件里最值钱的一条是 `test_only_one_pyaudio`：它把「全项目只有
  microphone.py 里出现 `pyaudio.PyAudio()` 这个**调用**」变成静态断言。
  理由是这已经是同一个伤口第二次出现了 —— `sensor_tools.mic_record` 原来
  每次调用自己 `PyAudio()`，和常驻服务抢同一个进程里的同一个设备句柄，
  表现为间歇性「读到全零」，时序一变就复现不了。靠自觉守不住，得靠断言。

  它用 **AST 而不是正则**。第一版是正则，结果把本文件自己的文档字符串也报了
  —— 那段字正是在解释这条规矩。用 AST 则注释与文档字符串天然出局，
  不需要维护例外名单。

反向验证过有牙齿（改坏 → 变红 → 改回来，全部实测过）：
  ① 去掉 `stop()` 里的 `_invalidate_leases()`  → 红 5 条
     （实测撞到过这个 bug：stop 后 lease_count 仍是 2，再 lease 会拿到死租约）
  ② 把 `_set_state(LIVE)` 从 `start()` 挪回 `_read_loop` 第一行 → 红 2 条
     （竞态，只在「不等线程调度就查状态」时显形）
  ③ 在 `src/tools/` 下新建一个文件自己开 PyAudio → 红 1 条
  ④ 把 `start()` 里的 CHUNK 关卡拆掉 → 红 4 条
  ⑤ 只在文档字符串/注释里提到 `pyaudio.PyAudio()` → **仍然全绿**（AST 不误报）
"""

import _console  # noqa: F401  (Windows 控制台 UTF-8)
import contextlib
import os
import re
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _sandbox  # noqa: E402

_sandbox.use_temp_memory("test_microphone")   # 状态迁移会写事件，别污染真库

from src.modules import microphone as mic_mod  # noqa: E402
from src.modules.microphone import (  # noqa: E402
    CHUNK,
    LIVE,
    SAMPLE_RATE,
    STOPPED,
    MicrophoneService,
    microphone,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

#: 静态扫描时要跳过的目录。venv 下有上万个 .py（torch 一家就占几千），
#: 全读一遍要几十秒，而它里面不可能有本项目的代码。
_SCAN_SKIP = {"venv", ".venv", ".git", "__pycache__", "node_modules", ".claude"}


def _iter_project_py():
    """遍历项目自己的 .py 文件（**在 os.walk 层剪枝**，不是事后过滤）"""
    for dirpath, dirnames, filenames in os.walk(PROJECT_ROOT):
        dirnames[:] = [d for d in dirnames if d not in _SCAN_SKIP]
        for fn in filenames:
            if fn.endswith(".py"):
                yield Path(dirpath) / fn


_results = []


def check(name, cond, detail=""):
    _results.append(bool(cond))
    print(f"  {'✓' if cond else '✗'} {name}")
    if not cond and detail:
        print(f"      {detail}")
    return bool(cond)


def section(title):
    print(f"\n{'─' * 56}\n{title}\n{'─' * 56}")


def skip(name, why):
    print(f"  ⊘ {name} —— 跳过：{why}")


def mic_threads():
    return [t.name for t in threading.enumerate() if "microphone" in t.name]


def has_mic():
    """探测本机有没有能开 16k 单声道的输入设备"""
    try:
        devices = MicrophoneService.list_devices()
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"
    usable = [d for d in devices if d["supports_16k_mono"] and not d["looks_like_loopback"]]
    if not usable:
        return False, f"{len(devices)} 个输入设备里没有支持 16k 单声道的"
    return True, ""


# ─────────────── 1. 纯逻辑 ───────────────

def test_chunk_constant():
    # ★ 标题里刻意**不写**"silero 只认 512" —— 那是 2026-09-13 之前写错了的说法。
    # silero 在 16k 下要的是 **576**（64 上下文 + 512 新音频），
    # 那 64 个由 src/audio/vad.py 补。这里 512 是**设备帧长**，
    # 两层各守各的断言。完整实测见 src/audio/vad.py 的文件头。
    section("1. CHUNK 帧长关卡（512 = 32ms 的新采样点）")

    check("CHUNK == 512", CHUNK == 512, f"实际 {CHUNK}")
    check("SAMPLE_RATE == 16000", SAMPLE_RATE == 16000, f"实际 {SAMPLE_RATE}")
    check("每帧时长 ≈ 32ms", abs(CHUNK * 1000 / SAMPLE_RATE - 32.0) < 0.1,
          f"实际 {CHUNK * 1000 / SAMPLE_RATE:.1f}ms")

    # 把关卡本身测出来：CHUNK 被改成别的值时，start() 必须**拒绝启动**。
    # 这一步不能省 —— 因为喂错长度给 silero 是**静默**失败的
    # （实测：256 不报错，只是概率变成垃圾），库不会替我们拦住。
    original = mic_mod.CHUNK
    try:
        mic_mod.CHUNK = 256
        svc = MicrophoneService()
        ok, msg = svc.start()
        check("CHUNK 被改成 256 时拒绝启动", not ok, f"居然返回 {ok}: {msg}")
        check("拒绝理由说清了「为什么」",
              "512" in msg and "silero" in msg, f"实际: {msg}")
    finally:
        mic_mod.CHUNK = original


def _iter_pyaudio_ctor_calls():
    """找出真正**调用**了 `X.PyAudio(...)` 的地方，返回 ["相对路径:行号"]。

    ★ 用 AST 而不是正则。第一版这里是 `re.compile(r"pyaudio\\.PyAudio\\s*\\(")`，
    结果它把**本文件自己的文档字符串**也报了 —— 那段字正是在解释这条规矩。
    这不只是误报烦人：本项目的教训就是「字符串匹配的测试对『代码跑起来会怎样』
    结构性失明」，而静态检查是它的重灾区（`test_web.py` 那 126 条断言全绿、
    页面却一帧一帧地少一个框，就是这么来的）。
    AST 只认真正的调用表达式，注释和文档字符串天然出局 —— 不需要维护例外名单。
    """
    import ast

    hits = []
    for path in _iter_project_py():
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue       # 语法就不对的文件不是这条断言该管的事
        rel = path.relative_to(PROJECT_ROOT).as_posix()
        for node in ast.walk(tree):
            # 形状必须是 `<某个东西>.PyAudio(...)`。光写个名字 `PyAudio` 不算 ——
            # 我们要堵的是「自己开一个实例」，不是提到这个名字。
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr == "PyAudio":
                hits.append(f"{rel}:{node.lineno}")
    return hits


def test_only_one_pyaudio():
    section("2. 静态检查：全项目只有一处开 PyAudio")

    hits = _iter_pyaudio_ctor_calls()

    offenders = [h for h in hits if not h.startswith("src/modules/microphone.py")]
    check("只有 microphone.py 里出现 pyaudio.PyAudio()",
          not offenders,
          f"这些地方也在直接开设备，会和常驻服务抢句柄：{offenders}")
    check("microphone.py 里确实有那一处（否则这条断言是空过的）",
          any(h.startswith("src/modules/microphone.py") for h in hits),
          "一处都没有 → 正则没匹配上，这条断言其实什么都没验")

    # 顶层 import pyaudio 会让「没装音频依赖」拖垮整个模块的加载
    src = (PROJECT_ROOT / "src/modules/microphone.py").read_text(encoding="utf-8")
    top_lines = []
    for line in src.splitlines():
        stripped = line.strip()
        if stripped.startswith(("def ", "class ")) and not stripped.startswith("#"):
            break
        top_lines.append(line)
    top = "\n".join(top_lines)
    check("microphone.py 顶层没有 import pyaudio",
          not re.search(r"^\s*import\s+pyaudio", top, re.M),
          "顶层 import 会让「没装 pyaudio」变成「模块加载失败」")


def test_lease_model():
    section("3. 租约模型（不需要真设备）")

    # 这一段全部用假设备：把 _open_device 打桩掉，验的是租约/状态逻辑本身。
    # 逻辑不该依赖真硬件才能测。
    svc = MicrophoneService()

    class _FakeStream:
        def read(self, n, exception_on_overflow=False):
            time.sleep(0.002)
            return b"\x00\x00" * n

        def stop_stream(self):
            pass

        def close(self):
            pass

    class _FakePa:
        def terminate(self):
            pass

    def fake_open(index=None):
        return (_FakeStream(), "fake-mic"), 0

    svc._open_device = fake_open
    svc._pa = _FakePa()

    a = svc.lease("hearing")
    check("lease 后立刻查状态就是 live（回归：状态不能等读取线程去置）",
          svc.state == LIVE, f"实际 {svc.state}")

    check("同一个 owner 重复 lease 返回同一个对象", svc.lease("hearing") is a,
          "不同对象会导致 stop 只关掉一份，设备再也释放不掉")

    b = svc.lease("ambient")
    check("两个 owner 各拿一份租约", svc.lease_count == 2 and b is not a)
    check("租约持有者名字记对了", a.owner == "hearing" and b.owner == "ambient")

    # ---- 关一个不该影响另一个（环境音共存的关键）----
    a.close()
    check("关掉 hearing 后服务仍在跑", svc.state == LIVE, f"实际 {svc.state}")
    check("关掉 hearing 后 ambient 还在", svc.lease_count == 1)
    pcm = b.read_chunk(timeout=1.0)
    check("ambient 仍能读到帧", pcm is not None and len(pcm) == CHUNK)

    # ---- 被关掉的租约必须吵，不能沉默 ----
    raised = None
    try:
        a.read_chunk(timeout=0.1)
    except RuntimeError as e:
        raised = e
    check("已关闭的租约 read_chunk 抛 RuntimeError（沉默的 None 会让消费者空转）",
          raised is not None,
          "返回了 None —— 消费者的 while 循环会永远转下去且看不出问题")
    check("异常信息里点明了 owner 是谁",
          raised is not None and "hearing" in str(raised), f"实际: {raised}")

    # ---- 关掉最后一个才停设备 ----
    b.close()
    check("关掉最后一个租约后设备释放", svc.state == STOPPED, f"实际 {svc.state}")
    check("stop 后 lease_count 归零", svc.lease_count == 0,
          f"实际 {svc.lease_count} —— 不为 0 时下一个 lease() 会发一个死租约出去")

    # ---- 直接 stop() 也要作废租约（实测撞到过的 bug）----
    c = svc.lease("x")
    d = svc.lease("y")
    svc.stop()
    check("直接 stop() 之后 lease_count 归零", svc.lease_count == 0,
          f"实际 {svc.lease_count}")
    check("直接 stop() 之后旧租约被标记为已关闭", c.closed and d.closed)

    # ---- stop 幂等 ----
    ok1, _ = svc.stop()
    ok2, msg2 = svc.stop()
    check("stop 幂等", ok1 and ok2, f"第二次: {msg2}")

    # ---- lease 会自动把服务拉起来（借用路径与常驻路径是同一条）----
    e = svc.lease("solo")
    check("设备停着时 lease 会自动启动", svc.state == LIVE)
    e.close()
    check("再关掉又回到 stopped", svc.state == STOPPED)


def test_queue_overflow():
    section("4. 队列满时丢最旧、绝不阻塞读线程")

    svc = MicrophoneService()
    lease = mic_mod.MicrophoneLease("slow", svc, maxsize=3)

    # 塞 5 帧进一个容量 3 的队列
    frames = [bytes([i]) for i in range(5)]
    t0 = time.perf_counter()
    for f in frames:
        lease._offer(f)
    elapsed = time.perf_counter() - t0

    check("塞满队列不阻塞（5 帧进容量 3 的队列）", elapsed < 0.05,
          f"耗时 {elapsed * 1000:.1f}ms —— 读线程被消费者拖住了")
    check("队列长度不超过容量", lease._q.qsize() == 3, f"实际 {lease._q.qsize()}")
    check("丢帧被计数", lease._dropped == 2, f"实际 {lease._dropped}")

    # 留下的必须是**最新**的三帧 —— 丢最旧，不是丢最新
    kept = lease.drain()
    check("丢的是最旧的、留的是最新的", kept == frames[-3:],
          f"留下 {kept}，期望 {frames[-3:]}")


# ─────────────── 2. 仍然不需要硬件 ───────────────

def test_audio_path_uniqueness():
    section("5. 录音文件名不撞（不需要麦克风）")

    # 单独抽出来是为了**确定性地**测：原来靠"连录两次看路径相同否"，
    # 两次调用一旦跨过整秒边界，即使 bug 还在也会通过 —— 一条偶尔才响的
    # 警报比没有更糟。这里直接给死一个时间戳，撞不撞完全可控。
    from src.tools.sensor_tools import _unique_audio_path

    stamp = "19700101_000000"      # 远古时间戳，不会和真实录音撞
    made = []
    try:
        p1 = _unique_audio_path(stamp)
        check("没有同名文件时用时间戳原名", p1.name == f"{stamp}.wav", p1.name)

        p1.write_bytes(b"")        # 假装第一段已经录好了
        made.append(p1)

        p2 = _unique_audio_path(stamp)
        check("同名文件已存在时换一个名字，不覆盖",
              p2 != p1, f"两段录到了同一个文件 {p2}")
        check("新名字仍然认得出是哪一秒录的", p2.name.startswith(stamp), p2.name)

        p2.write_bytes(b"")
        made.append(p2)
        p3 = _unique_audio_path(stamp)
        check("连撞两次还能继续让开", p3 not in (p1, p2), str(p3))
    finally:
        for p in made:
            with contextlib.suppress(OSError):
                p.unlink()


# ─────────────── 2. 需要真设备 ───────────────

def test_real_device():
    section("6. 真设备：帧率、时长、双租约")

    svc = MicrophoneService()
    ok, msg = svc.start()
    if not ok:
        skip("真设备测试", msg)
        return
    print(f"      {msg}")

    try:
        a = svc.lease("hearing")
        b = svc.lease("ambient")

        frames_a, frames_b = [], []
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 2.0:
            x = a.read_chunk(timeout=0.5)
            if x is not None:
                frames_a.append(x)
            y = b.read_chunk(timeout=0.0)
            if y is not None:
                frames_b.append(y)
        elapsed = time.perf_counter() - t0

        check("每帧恰好 512 点", all(len(f) == CHUNK for f in frames_a),
              f"出现了这些长度: {sorted({len(f) for f in frames_a})}")
        check("PCM 是 int16", frames_a and frames_a[0].dtype == "int16",
              f"实际 {frames_a[0].dtype if frames_a else '无帧'}")
        check("帧是只读视图（各租约共享同一份 bytes，不复制）",
              frames_a and not frames_a[0].flags.writeable)

        # 帧率与时长 —— 这是「有没有丢样本」的直接判据
        rate = len(frames_a) / elapsed if elapsed else 0
        check(f"实测帧率接近 31.25（实测 {rate:.1f}）", 28.0 <= rate <= 34.0,
              f"{rate:.1f} 帧/秒")
        captured = len(frames_a) * CHUNK / SAMPLE_RATE
        drift = abs(captured - elapsed) / elapsed if elapsed else 1
        check(f"采到的音频时长与墙钟一致（差 {drift * 100:.1f}%）", drift < 0.10,
              f"采到 {captured:.2f}s / 墙钟 {elapsed:.2f}s —— 差异说明有丢样")

        # 双租约必须拿到一样多的帧（预演与未来环境音共存）
        check("两个租约拿到的帧数一致",
              abs(len(frames_a) - len(frames_b)) <= 1,
              f"A={len(frames_a)} B={len(frames_b)}")

        stats = svc.status()["leases"]
        check("正常读取时 dropped == 0",
              all(s["dropped"] == 0 for s in stats),
              f"实际 {[(s['owner'], s['dropped']) for s in stats]}")

        check("status() 里的 chunk_ms 是 32", svc.status()["chunk_ms"] == 32.0)

        a.close()
        b.close()
    finally:
        svc.stop()

    check("stop 后没有残留线程", not mic_threads(), f"残留 {mic_threads()}")
    check("stop 后 state == stopped", svc.state == STOPPED)

    # 真释放的判据之一：同一个进程内能立刻重新打开
    ok2, msg2 = svc.start()
    check("stop 后能立刻重新打开（设备真的还回来了）", ok2, msg2)
    svc.stop()


def test_fast_stop():
    section("7. stop() 顺序：先解阻塞再 join（与 camera 相反）")

    svc = MicrophoneService()
    ok, msg = svc.start()
    if not ok:
        skip("快速停止测试", msg)
        return
    print(f"      {msg}")

    svc.lease("reader")
    time.sleep(0.2)

    # 线程正阻塞在 stream.read() 上时 stop()。
    # 如果忘了 stop_stream() 这一步，join 会一直等到驱动再给一帧、
    # 或者直接超时 —— 两种都不该发生在这里。
    t0 = time.perf_counter()
    ok, msg = svc.stop(timeout=3.0)
    elapsed = time.perf_counter() - t0

    check("阻塞在 read() 上时 stop() 能在 1 秒内完成", elapsed < 1.0,
          f"耗时 {elapsed:.2f}s —— 说明 stop_stream() 那步没起作用")
    check("stop 报告成功（线程真的退了）", ok, msg)
    check("stop 后没有残留线程", not mic_threads(), f"残留 {mic_threads()}")


def test_mic_record_tool():
    section("8. mic_record 走租约（不再自己开 PyAudio）")

    # 这一段名义上是工具层的，放在这里是因为它**需要真麦克风**，
    # 而这个文件已经是「需要硬件的音频断言」的归集处 —— 为两条断言再开一个
    # 要自跳过的脚本不值得。核心那条（"全项目只有一处 PyAudio"）已经在第 2 节。
    try:
        from src.tools.sensor_tools import mic_record
    except Exception as e:
        skip("mic_record", f"导入失败 {type(e).__name__}: {e}")
        return

    # 真录音会往 data/audio/ 落文件。录完自己擦掉 ——
    # 否则每跑一次测试就多几个 wav，跑几十次之后没人知道哪些是垃圾
    # （而 data/audio 是**运行时目录**，里面该只有用户自己的东西）。
    made = []
    try:
        r = mic_record(duration=1.0)
        if r.get("status") != "ok":
            skip("mic_record", r.get("error", "未知错误"))
            return
        made.append(r["path"])

        import wave
        with wave.open(r["path"]) as w:
            check("wav 是 16000Hz 单声道 16bit",
                  w.getframerate() == 16000 and w.getnchannels() == 1
                  and w.getsampwidth() == 2,
                  f"{w.getframerate()}Hz {w.getnchannels()}ch {w.getsampwidth() * 8}bit")
            secs = w.getnframes() / w.getframerate()
        check(f"录到的时长接近请求的 1.0 秒（实测 {secs:.2f}s）", 0.8 <= secs <= 1.2)

        # 之前的实现把 wav 头按请求的采样率写，而设备实际给的是另一个率 ——
        # 得到一个"听起来正常、时间轴全错"的文件。现在直接拒绝，不静默照做。
        bad = mic_record(duration=0.5, sample_rate=44100)
        check("传 44100 时明确拒绝（不静默写一个时间轴错的 wav）",
              "error" in bad and "16000" in str(bad.get("error")),
              f"实际: {bad}")
        check("被拒绝的那次没有留下空文件", "path" not in bad, f"实际: {bad}")

        # 用完必须自己把设备还回来 —— 否则工具调用一次就永久占着麦克风
        check("录完设备自己释放了（state=stopped, lease=0）",
              microphone.state == STOPPED and microphone.lease_count == 0,
              f"state={microphone.state} lease_count={microphone.lease_count}")
        check("录完没有残留线程", not mic_threads(), f"残留 {mic_threads()}")
    finally:
        for p in made:
            with contextlib.suppress(OSError):
                Path(p).unlink()
        left = [p.name for p in made if Path(p).exists()]
        check("测试录下的文件已经清掉（data/audio 不该攒垃圾）",
              not left, f"还在: {left}")


def main():
    print("麦克风单例验证")
    print("=" * 56)

    ok_mic, why = has_mic()
    print(f"\n麦克风探测: {'可用' if ok_mic else '不可用 — ' + why}")
    if ok_mic:
        devices = [d for d in MicrophoneService.list_devices()
                   if d["supports_16k_mono"] and not d["looks_like_loopback"]]
        default = next((d for d in devices if d["is_default"]), None)
        print(f"  可用输入 {len(devices)} 个"
              + (f"，默认: {default['name']}" if default else ""))

    # 纯逻辑总是跑
    test_chunk_constant()
    test_only_one_pyaudio()
    test_lease_model()
    test_queue_overflow()
    test_audio_path_uniqueness()

    # 需要硬件
    if ok_mic:
        test_real_device()
        test_fast_stop()
        test_mic_record_tool()
    else:
        section("6–8. 真设备测试")
        skip("真设备", why)
        skip("快速停止", why)
        skip("mic_record", why)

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
