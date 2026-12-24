"""扬声器（`src/audio/speaker.py`）—— 让 agent 出声回答的那条路

## 为什么单为它写一个测试

用户这一轮报的第二件事是「**我问它问题它也不会回答我，文字和语音回答都没有**」。
文字那半在 `test_hearing_module.py` 里（`_dispatch_loop` → `_answer`），
语音那半就全在这一个文件里。而它的失效形态**全是静默的**：

- 合成成功但播放失败 → 终端里那条「🤖 Agent: …」照样打着，只是没有声音，
  用户会说"它没回答"，而日志里看不出任何异常
- 合成产物没删 → C 盘慢慢被 WAV 塞满（这个项目对 C 盘的约束是硬的）
- `speak()` 阻塞 → 它跑在 `hearing-dispatch` 上，占住那条线的后果是
  **下一句唤醒被丢掉**（正是用户抱怨的那个症状的更糟版本）
- 回声窗口没设好 → 它听见自己的回答又回答一次，自激死循环

## 合成与播放都打桩

**不打在 `speaker` 自己的逻辑上** —— 打桩的位置是
`speaker_mod.synthesize`（真去起 PowerShell 念一句）和
`speaker_mod.winsound`（真去占扬声器）。这样被测的是排队、状态机、
回声窗口、清理这几件事，而它们才是会出错的地方。
真出声那一步在 `scripts/diag_speaker.py` 里冒烟 —— **那一步只能靠耳朵**。

    venv/Scripts/python.exe scripts/test_speaker.py
"""

import ast
import io
import re
import sys
import threading
import time
import types
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

sys.path.insert(0, str(ROOT))
import _console  # noqa: F401  Windows 控制台 UTF-8

from src.audio import speaker as sp          # noqa: E402
from src.paths import TMP_DIR                # noqa: E402

_results = []


def check(name, cond, detail=""):
    _results.append(bool(cond))
    print(f"  {'✓' if cond else '✗'} {name}")
    if not cond and detail:
        print(f"      {detail}")
    return bool(cond)


def section(title):
    print(f"\n{'─' * 58}\n{title}\n{'─' * 58}")


def note(text):
    print(f"  · {text}")


# ─────────────── 打桩用的假货 ───────────────

class FakeWinsound:
    """`winsound` 的替身。**记录每一次调用** —— 「播了没有」这件事
    除了它没有别的证据（真播放只能靠耳朵）。

    `observer` 是给「调用的**那一刻**别的状态是什么样」用的：
    「回声窗口在开播之前就设好」这条判据，只有在这一瞬间才量得到。
    """

    SND_FILENAME = 1
    SND_ASYNC = 2
    SND_PURGE = 4
    SND_FILENAME_ASYNC = 3

    def __init__(self):
        self.calls = []
        self.observer = None
        self.observed = []

    def PlaySound(self, path, flags):
        self.calls.append((path, flags))
        self.observed.append(self.observer() if self.observer else None)


def make_wav(seconds=0.05, rate=16000):
    """在 `TMP_DIR` 里造一个**真**的 WAV。桩合成出来的东西必须是个真文件 ——
    「播完要删掉」这条断言得有东西可删，返回一个不存在的路径就什么都没验到。"""
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    path = TMP_DIR / f"pma_test_speak_{time.time_ns()}.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(rate * seconds))
    return path


class _Patch:
    """临时换掉模块级的名字，退出时**一定**还原。

    ★ 用 try/finally 而不是"跑完再改回来"：中间任何一条断言抛异常，
      不还原就会把后面的 section 全带偏，而那时报出来的红是假的。
    """

    def __init__(self, mod, **kw):
        self.mod = mod
        self.kw = kw
        self.saved = {}

    def __enter__(self):
        for k, v in self.kw.items():
            self.saved[k] = getattr(self.mod, k)
            setattr(self.mod, k, v)
        return self

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            setattr(self.mod, k, v)
        return False


def wait_for(fn, timeout=5.0, step=0.01):
    """等一个条件成立。返回它到底成没成立 —— **不吞掉超时**：
    超时时那条断言必须红，不能靠"大概已经好了"。"""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if fn():
            return True
        time.sleep(step)
    return fn()


# ─────────────── 1. 给耳朵听的那份投影 ───────────────

def test_speech_text():
    section("1. 把给眼睛看的回复变成给耳朵听的话")

    check("空输入不炸", sp.speech_text("") == ("", False))
    check("None 不炸（last_reply 的 reply 可能是 None）",
          sp.speech_text(None) == ("", False))

    t, cut = sp.speech_text("**今天**天气不错")
    check("成对的强调符号去掉", t == "今天天气不错", repr(t))
    check("   └ 而且没被当成截断", cut is False)

    t, _ = sp.speech_text("# 标题\n- 第一条\n- 第二条")
    check("行首的 # / - 去掉（念出来是「井号」「减号」，纯噪音）",
          t == "标题 第一条 第二条", repr(t))

    t, _ = sp.speech_text("1. 先看这个\n2. 再看那个")
    check("列表序号保留数字、去掉点号",
          t == "1 先看这个 2 再看那个", repr(t))

    # ★ 2026-09-14 改判据（用户第二轮验收：「不知道什么该念什么不该念」）：
    #   原来这条写的是 `"print" in t` —— 也就是**块里的代码照念**。
    #   那对听的人毫无意义，而且读得极慢（`print(1)` 会念成
    #   「print 左括号 一 右括号」）。现在围栏和**块里的内容**一起丢。
    #   旧理由原样留在这里，因为它说明白了这个判据当初为什么长那样。
    t, _ = sp.speech_text("看这里：\n```\nprint(1)\n```\n就这些")
    check("代码块：围栏丢掉，**块里的内容也丢掉**（念一行代码毫无意义）",
          "```" not in t and "print" not in t and "就这些" in t, repr(t))
    # ★ 探针：上面那条必须真的是因为"识别出了代码块"。没有它的话，
    #   一个"对任何输入都返回空串"的实现也能让那条全绿。
    check("（探针）同一条输入里，代码块**外面**的字确实活下来了",
          "看这里" in t, repr(t))

    # ── 下面这一组是这一轮新加的：用户说「不知道什么该念什么不该念」 ──

    t, _ = sp.speech_text("| 名字 | 年龄 |\n|---|---|\n| 甲 | 30 |\n正常的一句")
    check("表格整块丢掉（竖线和表头分隔行念出来是「竖线 减号 减号」）",
          "|" not in t and "名字" not in t and "正常的一句" in t, repr(t))
    check("（探针）表格外面的那句活下来了（否则上面那条可能只是「全空」）",
          t.strip() == "正常的一句", repr(t))

    t, _ = sp.speech_text("\U0001F50A 已经打开了 ✅ 好了 ⚠️ 注意 \U0001F916")
    check("表情符号丢掉（念出来是「扬声器」「对勾」这类噪音）",
          t == "已经打开了 好了 注意", repr(t))
    check("   └ 全是表情时返回空串，不返回一串空格",
          sp.speech_text("\U0001F50A\U0001F50A")[0] == "")

    t, _ = sp.speech_text("10. 第十条\n11. 第十一条")
    check("多位列表序号也认（旧实现只认一位，`10.` 会被念成「十点」）",
          t == "10 第十条 11 第十一条", repr(t))
    check("   └ 但小数不是列表（`3.5` 去掉点号会变成「3 5」）",
          sp.speech_text("3.5 倍那么长")[0] == "3.5 倍那么长",
          repr(sp.speech_text("3.5 倍那么长")[0]))

    # ── ★★ 段落边界：用户说的「僵硬」有一半在这里 ──

    t, _ = sp.speech_text("第一段。\n第二行还是同一段。\n\n第二段。")
    check("★ 空行是段落边界，**只有**空行是（连续的非空行仍是一个空格）",
          t == "第一段。 第二行还是同一段。\n\n第二段。", repr(t))

    t, _ = sp.speech_text("甲。\n\n\n\n乙。")
    check("连着几个空行只算一个边界（不产生空段落）",
          t == "甲。\n\n乙。", repr(t))

    # ★★ 这条是整节里最要紧的一条：`speech_text()` **被调两遍**
    #    （hearing 那边拿它填记录、speaker 这边拿它念）。今天它幂等是因为
    #    一切都压平成空格了；一旦引入段落边界，第二遍就会把边界吃掉 ——
    #    **除非边界在第二遍时仍能被认出来**。这一条钉的就是那个"除非"。
    mine = "第一段。\n\n- 第二段\n- 还是第二段\n\n> 第三段"
    once, _ = sp.speech_text(mine)
    twice, _ = sp.speech_text(once)
    check("★★ 幂等：跑第二遍不会把段落边界吃掉（它被调两遍）",
          once == twice, f"一遍={once!r}\n      二遍={twice!r}")
    check("   └ 而它确实**分出了**三段（否则上面那条在「全压平」时也成立）",
          once.count("\n\n") == 2, repr(once))

    t, _ = sp.speech_text("见[文档](http://example.com/a) 和 https://b.com/c")
    check("链接只留文字，裸链接整段丢",
          t == "见文档 和", repr(t))

    t, _ = sp.speech_text("  多个    空格\n换行  ")
    check("空白压成一个空格（否则 TTS 会一顿一顿）", t == "多个 空格 换行", repr(t))

    long_text = "字" * (sp.SPEAK_MAX_CHARS + 50)
    t, cut = sp.speech_text(long_text)
    check("太长要截断", cut is True)
    check("   └ 截断的痕迹是省略号，不是无声地腰斩",
          t.endswith("…") and len(t) <= sp.SPEAK_MAX_CHARS + 1, repr(t[-8:]))
    # ★ 探针：上面那条"截断"必须真的是因为**长度**触发的，
    #   不是因为这个函数对任何输入都返回 True（那就是一条恒真断言）
    check("（探针）短文本不会被标成截断",
          sp.speech_text("短")[1] is False)

    # ★ 这条钉的是**实际行为**，不管注释怎么写：
    #   单独一个 `*` 也会被删（`_EMPHASIS` 里有一条 ("*", "")）。
    #   写下来是因为"乘号会不会被吃掉"是下一个人一定会问的问题 ——
    #   答案在这里，而不是靠读那段注释猜。
    t, _ = sp.speech_text("3 * 4 = 12")
    check("单独一个 * 也会被删（乘号念出来同样是噪音）", "*" not in t, repr(t))


# ─────────────── 2. speak() 必须立刻返回 ───────────────

def test_speak_returns_immediately():
    section("2. speak() 立刻返回 —— 它跑在 hearing-dispatch 上")

    svc = sp.SpeakerService()
    fake = FakeWinsound()
    fake.observer = lambda: svc.speaking_until
    synth_started = threading.Event()

    def slow_synth(text, **kw):
        path = make_wav(0.05)
        synth_started.set()
        time.sleep(0.6)          # 真合成一句要 1-3 秒，这里缩到 0.6
        return path, 0.05, "桩"

    with _Patch(sp, winsound=fake, synthesize=slow_synth):
        t0 = time.monotonic()
        queued = svc.speak("你好，我是一台机器")
        dt = time.monotonic() - t0

        check("speak() 排队成功", queued is True)
        check(f"speak() 在 {dt * 1000:.0f}ms 内返回（合成要 600ms 却不等它）",
              dt < 0.2, f"实际 {dt * 1000:.0f}ms —— 它阻塞了合成")
        check("   └ 它确实**开始**合成了（不是压根没干活）",
              synth_started.wait(2.0))

        # 合成的那 0.6 秒里，`busy` 必须为真 ——
        # ★ 这个状态是**补上去的**：光看队列长度的话，worker 把活取走之后
        #   队列就空了，从外面看它"什么都没干"，而声音其实还没出来
        check("合成期间 busy 为真（否则外面以为它没在说话）",
              svc.busy is True)
        check("   └ 而且状态说得出名字（synth，不是笼统的 busy）",
              svc.status()["state"] == "synth", svc.status()["state"])

        check("最终念出来了", wait_for(lambda: svc.status()["stats"]["spoken"] == 1),
              str(svc.status()["stats"]))
        # ★ 判据是**调用的那一瞬间**的状态，不是"过一会儿再看"：
        #   代码里那句「回声窗口在**开播之前**就设好」只有在这一刻量得到。
        #   晚一拍再看它当然也是对的 —— 那条断言就恒真了
        check("★ 扬声器被叫到的那一刻，回声窗口**已经**设好了",
              fake.observed and (fake.observed[0] or 0.0) > 0.0,
              f"PlaySound 时 speaking_until={fake.observed}")
        check("   └ 播放调用真的发出去了",
              any(pair[1] & FakeWinsound.SND_ASYNC for pair in fake.calls),
              str(fake.calls))
        check("   └ 用的是 SND_ASYNC（同步播会把这条线程占满）",
              all(pair[1] == FakeWinsound.SND_FILENAME
                  | FakeWinsound.SND_ASYNC for pair in fake.calls),
              str(fake.calls))
        check("干完之后状态回到 idle（卡在 synth 会让 busy 永远为真）",
              wait_for(lambda: svc.status()["state"] == "idle"),
              svc.status()["state"])

    svc.stop()


# ─────────────── 3. 产物落 D 盘、用完即删 ───────────────

def test_temp_files():
    section("3. 合成产物落 TMP_DIR，播完立刻删")

    check("TMP_DIR 不在 C 盘（这条约束是硬的：C 盘只剩约 12GB）",
          not re.match(r"^[Cc]:", str(TMP_DIR)), str(TMP_DIR))

    svc = sp.SpeakerService()
    fake = FakeWinsound()
    made = []

    def synth(text, **kw):
        p = make_wav(0.05)
        made.append(p)
        return p, 0.05, "桩"

    with _Patch(sp, winsound=fake, synthesize=synth):
        svc.speak("第一句")
        ok = wait_for(lambda: svc.status()["stats"]["spoken"] == 1)
        check("念完了", ok, str(svc.status()["stats"]))
        check("合成的产物确实在 TMP_DIR 下（写 C 盘会被 check_audio_env 判红）",
              made and made[0].parent == TMP_DIR, str(made))
        check("★ 播完之后文件被删掉了（不然 C 盘会被 WAV 慢慢塞满）",
              wait_for(lambda: not made[0].exists(), timeout=2.0),
              f"{made[0]} 还在")

    # 合成失败：**不许**计成念过，而且要留痕
    svc2 = sp.SpeakerService()
    fake2 = FakeWinsound()

    def boom(text, **kw):
        return None, 0.0, "桩：SAPI 合成失败"

    with _Patch(sp, winsound=fake2, synthesize=boom):
        svc2.speak("这句念不出来")
        check("合成失败时不计 spoken",
              wait_for(lambda: svc2.status()["stats"]["failed"] >= 1)
              and svc2.status()["stats"]["spoken"] == 0,
              str(svc2.status()["stats"]))
        check("   └ 失败原因留在 last_error 里（不静默）",
              "SAPI" in svc2.status()["last_error"], svc2.status()["last_error"])
        check("   └ 而且没有去碰扬声器", fake2.calls == [], str(fake2.calls))

    svc.stop()
    svc2.stop()


# ─────────────── 4. 队列满 = 丢，绝不阻塞 ───────────────

def test_queue_full_drops():
    section("4. 上一句还在念时，这一句被丢掉并计数（不排队、不阻塞）")

    svc = sp.SpeakerService()
    fake = FakeWinsound()
    gate = threading.Event()

    def blocked_synth(text, **kw):
        p = make_wav(0.05)
        gate.wait(3.0)
        return p, 0.05, "桩"

    with _Patch(sp, winsound=fake, synthesize=blocked_synth):
        check("第一句排进去了", svc.speak("第一句") is True)
        check("worker 已经把它取走（队列空但 busy）",
              wait_for(lambda: svc.busy is True))
        t0 = time.monotonic()
        second = svc.speak("第二句")
        dt = time.monotonic() - t0
        check("第二句被丢掉了（返回 False）", second is False)
        check(f"   └ 而且丢掉的过程没阻塞（{dt * 1000:.0f}ms）", dt < 0.2,
              "阻塞的表现是「它愣住几秒才回答下一句」")
        check("★ 丢掉这件事**计数**了（用户说「它没理我」时要有地方可查）",
              svc.status()["stats"]["dropped"] == 1,
              str(svc.status()["stats"]))
        gate.set()
        check("放开之后第一句正常念完", wait_for(
            lambda: svc.status()["stats"]["spoken"] == 1))
        check("   └ 而第二句**没有**在它后面偷偷补念（那会让对话错位）",
              svc.status()["stats"]["spoken"] == 1)

    svc.stop()


# ─────────────── 5. 回声窗口 ───────────────

def test_echo_window():
    section("5. speaking_until：回声防护的那道闸门")

    svc = sp.SpeakerService()
    fake = FakeWinsound()

    def synth(text, **kw):
        return make_wav(0.05), 0.05, "桩"

    # ★ 尾巴给 1.2 秒而不是贴着断言用的 0.4 —— 这一节量的是**时间**，
    #   而尾巴太短时，`wait_for(busy is False)` 在机器忙的时候可能自己
    #   就吃掉 0.4 秒，于是"窗口还没过期"那条会**假红**（实测：单独跑绿、
    #   和另外 28 个脚本连着跑时红过一次）。
    #   余量必须大于"上一个 wait 可能花的时间"，不是大于断言的精度。
    with _Patch(sp, winsound=fake, synthesize=synth, ECHO_TAIL_SECONDS=1.2):
        check("没说过话时它是 0.0（不是「一个过去的时刻」，也不是 None）",
              svc.speaking_until == 0.0, repr(svc.speaking_until))
        check("   └ 而且 busy 是假", svc.busy is False)

        svc.speak("你好，我是这台机器的助手")
        check("念完了", wait_for(lambda: svc.status()["stats"]["spoken"] == 1))
        # ★ 先等**播完**（busy 落回假），再看窗口还在不在 ——
        #   刚 spoken+1 的那一刻声音才刚开始放，那时 busy 本来就该是真。
        #   这一条量的正是"两件事分得开"：busy 已经假了，窗口还没过期
        check("播完之后 busy 落回假", wait_for(lambda: svc.busy is False))
        check("★ 而回声窗口**还没**过期（拖尾/混响/pre_roll 都还在后面）",
              svc.speaking_until > time.monotonic(),
              f"speaking_left={svc.status()['speaking_left']}")
        check("   └ 这两件事分得开：它闭嘴了，但声音还在空气里",
              svc.busy is False and svc.speaking_until > time.monotonic(),
              "把两者混起来会让「它在说话吗」多一段假阳性")

        # 窗口窗长 = 音频时长 + 尾巴。0.05s 的音频配 1.2s 尾巴 ⇒ 上限 1.3。
        # ★ 上界跟着补丁值算出来，不写死 —— 写死的话改一下补丁值这里就成了
        #   一条在量"我上次抄的数字对不对"的断言。
        left = svc.speaking_until - time.monotonic()
        check(f"窗口还剩 {left:.2f}s —— 比音频本身（0.05s）长",
              0.0 < left <= 0.05 + 1.2 + 0.05, f"left={left:.3f}")

        check("窗口过期之后就自己没了（不需要谁去清它）",
              wait_for(lambda: svc.speaking_until <= time.monotonic(), timeout=4.0),
              f"left={svc.status()['speaking_left']}")

    svc.stop()


# ─────────────── 6. stop() 能打断 ───────────────

def test_stop_interrupts():
    section("6. stop() 打断当前这一句")

    svc = sp.SpeakerService()
    fake = FakeWinsound()

    def synth(text, **kw):
        return make_wav(0.05), 5.0, "桩：假装念五秒"

    with _Patch(sp, winsound=fake, synthesize=synth, ECHO_TAIL_SECONDS=1.5):
        svc.speak("一句很长的话")
        check("它开始念了",
              wait_for(lambda: svc.status()["stats"]["spoken"] == 1))
        check("念的时候回声窗口开着（这段时间听见的声音不算数）",
              svc.speaking_until > time.monotonic())

        svc.stop()
        check("★ 叫停了扬声器（SND_PURGE）",
              (None, FakeWinsound.SND_PURGE) in fake.calls, str(fake.calls))
        check("   └ 计数了 stopped（打断是**用户看得见**的动作）",
              svc.status()["stats"]["stopped"] == 1, str(svc.status()["stats"]))
        check("★ 而且回声窗口立刻关掉 —— 用户叫停之后它就该重新听",
              svc.speaking_until <= time.monotonic(),
              f"left={svc.status()['speaking_left']}",
              )
        check("队列也清空了", svc.status()["queue"] == 0)

    svc.stop()


# ─────────────── 7. 没有 winsound 的机器 ───────────────

def test_no_winsound():
    section("7. 这台机器没有 winsound 时要说得出话，不是静默失败")

    svc = sp.SpeakerService()
    with _Patch(sp, winsound=None):
        check("speak() 明确返回 False", svc.speak("你好") is False)
        check("   └ 不计成念过", svc.status()["stats"]["spoken"] == 0)
        check("   └ failed 计数 +1", svc.status()["stats"]["failed"] == 1,
              str(svc.status()["stats"]))
        check("   └ 而且 available 是假（网页/CLI 能照着这个说清楚）",
              svc.status()["available"] is False)
        check("   └ last_error 说得出口",
              "winsound" in svc.status()["last_error"],
              svc.status()["last_error"])


# ─────────────── 8. 静态：结构性的几条 ───────────────

def _ast(src):
    return ast.parse(src)


def _module_level_imports(tree):
    """模块级（不在函数/类体里的）import 的名字。

    ★ **不能只看 `tree.body`**：`import winsound` 是包在 `try:` 里的，
      于是它不在这层 —— 第一版就是这么写的，而"扫描器扫不到东西"
      让「顶层没有重库」那条断言**恒真**。这个坑本项目已经栽过好几次，
      所以这里配了一条探针（下面那条「量得到 import」）。
      同理，`import onnxruntime` 只要包一层 try 就漏过去了 ——
      而"包一层 try 再 import"恰恰是这类可选依赖最常见的写法。
    """

    class V(ast.NodeVisitor):
        def __init__(self):
            self.mods = set()
            self.depth = 0

        def visit_FunctionDef(self, node):
            self.depth += 1
            self.generic_visit(node)
            self.depth -= 1

        visit_AsyncFunctionDef = visit_FunctionDef
        visit_ClassDef = visit_FunctionDef

        def visit_Import(self, node):
            if self.depth == 0:
                self.mods.update(a.name.split(".")[0] for a in node.names)

        def visit_ImportFrom(self, node):
            if self.depth == 0 and node.module:
                self.mods.add(node.module.split(".")[0])

    v = V()
    v.visit(tree)
    return v.mods


def _uses_module(tree, name):
    """源码里**真的用到**这个模块了吗（import 或 `name.xxx`）。

    ★ 判定必须走 AST，不能是 `"pyaudio" not in src` —— 那条字符串判据
      会匹配到注释里那行「为什么播放走 winsound 而不是 pyaudio」，
      于是**测的是我自己写的那句话**（这个项目栽过同一个形状：
      第一版子串匹配匹配到了注释里那句话）。注释提到一个库名是正常的，
      真 import 它才是不正常的。
    """
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(a.name.split(".")[0] == name for a in node.names):
                return True
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] == name:
                return True
        elif isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id == name:
                return True
    return False


def test_static():
    section("8. 静态检查（结构性的，改错了不会报错的那种）")

    src = (ROOT / "src" / "audio" / "speaker.py").read_text(encoding="utf-8")
    tree = _ast(src)

    # ① 顶层 import 只能是标准库 —— `hearing.py` 要 import 它，
    #    而 hearing 的 import 不该把推理栈（onnxruntime / torch）拖进来
    top_mods = _module_level_imports(tree)
    heavy = {"onnxruntime", "torch", "numpy", "pyaudio", "faster_whisper",
             "cv2", "insightface"}
    hit = top_mods & heavy
    check("★ 顶层不 import 任何推理栈 / 音频设备库", not hit,
          f"顶层 import 了 {sorted(hit)} —— hearing 的 import 会跟着变重")
    # ★ 探针：上面那条必须真的是在**量东西**。一个扫不出任何 import 的
    #   扫描器会让「没有重库」这条恒真（本项目栽过好几次的形状）。
    #   第一版这里就红了 —— winsound 包在 try 里，只扫 tree.body 扫不到
    check("（探针）这个扫描器量得到 import（不是空的）",
          {"queue", "threading", "winsound"} <= top_mods,
          f"实际扫到 {sorted(top_mods)}")

    # ② 全 src/ 里只有这一处碰输出设备
    others = []
    for p in (ROOT / "src").rglob("*.py"):
        if p.name == "speaker.py":
            continue
        t = p.read_text(encoding="utf-8")
        if "winsound" in t or "PlaySound" in t:
            others.append(str(p.relative_to(ROOT)))
    check("★ 全 src/ 里只有 speaker.py 碰输出设备", not others, str(others))
    check("（探针）而 speaker.py 自己确实在里面（否则上面那条是空的）",
          "winsound.PlaySound" in src)
    check("播放走 winsound 而不是 pyaudio（保住 test_microphone 那条白名单断言）",
          not _uses_module(tree, "pyaudio"))
    # ★ 探针：上面那条如果是"扫不到任何东西"造成的绿，就什么都证明不了。
    #   拿一个**它确实会抓到的**名字量一下同一把尺子
    check("（探针）同一把尺子在 winsound 上量得出东西（尺子不是空的）",
          _uses_module(tree, "winsound"))

    # ③ 不写 C 盘
    check("源码里没有硬编码的 C 盘路径",
          not re.search(r"[Cc]:[\\/]", src),
          "产物一律走 paths.TMP_DIR（D 盘）")

    # ④ 进程内只有一个实例
    check("★ 模块级只 new 了一次 SpeakerService（两个实例会同时抢扬声器）",
          src.count("SpeakerService()") == 1,
          f"实际 {src.count('SpeakerService()')} 次")
    from src.audio.speaker import speaker as singleton
    check("   └ 而导出的那个就是这个单例",
          isinstance(singleton, sp.SpeakerService))

    # ⑤ 职责表里登记了它（`src/audio/__init__.py` 那个表就是干这个的）
    init_src = (ROOT / "src" / "audio" / "__init__.py").read_text(encoding="utf-8")
    check("src/audio/__init__.py 的职责表里登记了 speaker.py",
          "`speaker.py`" in init_src)
    check("   └ 并且说清了它是**输出侧**（读表的人不该以为它在采集）",
          "输出" in init_src)

    # ⑥ 合成器只有一份 —— 测试夹具与它共用同一份格式定义
    check("合成走同一份 _speak.ps1（不另写一份格式定义）",
          sp.synth_script().name == "_speak.ps1"
          and sp.synth_script().is_file(),
          str(sp.synth_script()))


# ─────────────── 9. 段落：两个后端都要真的停一下 ───────────────

class FakeChunk:
    """Piper `AudioChunk` 的替身。

    只抄 `_synth_piper()` 真读的那几个字段 —— 多抄一个都是将来的漂移。
    """

    def __init__(self, frames, hz=22050):
        self.audio_int16_bytes = b"\x11\x00" * frames
        self.sample_rate = hz
        self.sample_width = 2
        self.sample_channels = 1


class FakePiper:
    """假引擎。**记录每次拿到手的文本** —— 「段落是不是分开送进去的」
    只有它知道（Piper 的 Python API 不吃 SSML，分段是我们自己的事）。"""

    def __init__(self, frames=2205, fail=False):
        self.texts = []
        self.frames = frames
        self.fail = fail

    def synthesize(self, text, syn_config=None):
        self.texts.append(text)
        if self.fail:
            raise RuntimeError("桩：Piper 炸了")
        return [FakeChunk(self.frames)]


class FakeSubprocess:
    """假 `subprocess`。把 `-Out` 指的那个路径**真写出来** ——
    「逐段合成、再拼起来、中间文件删掉」这三件事都要有真文件才量得到。"""

    def __init__(self, hz=16000, frames=1600, fail_texts=()):
        self.calls = []
        self.hz = hz
        self.frames = frames
        self.fail_texts = set(fail_texts)

    def run(self, cmd, **kw):
        self.calls.append(list(cmd))
        text = cmd[cmd.index("-Text") + 1]
        if text in self.fail_texts:
            return types.SimpleNamespace(returncode=1, stderr="桩：SAPI 失败")
        out = Path(cmd[cmd.index("-Out") + 1])
        with wave.open(str(out), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(self.hz)
            w.writeframes(b"\x22\x00" * self.frames)
        return types.SimpleNamespace(returncode=0, stderr="")


def _tmpname(tag):
    return f"pma_test_{tag}_{time.time_ns()}.wav"


def test_paragraphs():
    section("9. ★ 段落之间真的停一下（Piper 和 SAPI 两条路都要）")

    # ① 拼接本身 —— 纯函数，先把"格式从哪来、静音多宽"量清楚
    out = TMP_DIR / _tmpname("concat")
    a = b"\x01\x00" * 16000      # 1.0 秒 @16k
    b = b"\x02\x00" * 8000       # 0.5 秒
    sp._concat_wav(out, [a, b], 16000, 2, 1, 500)
    with wave.open(str(out)) as w:
        fmt = (w.getframerate(), w.getnchannels(), w.getsampwidth())
        raw = w.readframes(w.getnframes())
    sp._unlink(out)

    check("拼接用的格式**从参数来**，不是写死的 44 字节 / 32000 字节每秒",
          fmt == (16000, 1, 2), str(fmt))
    check("总长 = 两段 + 0.5 秒静音（多出来的部分就是那 0.5 秒）",
          len(raw) == len(a) + 16000 + len(b), f"{len(raw)} 字节")
    check("★ 段间那一片**全是 0**（这就是用户说的「呼吸」）",
          set(raw[len(a):len(a) + 16000]) == {0}, "段间不是静音")
    # ★ 探针：没有这一条的话，一个"只写出静音"的实现也能让上面那条全绿。
    check("（探针）第二段真的在静音**之后**",
          raw[len(a) + 16000:] == b, "第二段没接上，或者位置不对")

    out2 = TMP_DIR / _tmpname("concat0")
    sp._concat_wav(out2, [a, b], 16000, 2, 1, 0)
    with wave.open(str(out2)) as w:
        raw0 = w.readframes(w.getnframes())
    sp._unlink(out2)
    check("break_ms=0 时不插静音（配置里调成 0 就该是零）",
          raw0 == a + b, f"{len(raw0)} 字节")

    # ② Piper 那条路：段落必须**分开送进去**
    eng = FakePiper()
    name = _tmpname("piper")
    with _Patch(sp, _piper_voice=lambda: eng):
        path, seconds, why = sp._synth_piper("甲。\n\n乙。\n\n丙。",
                                             break_ms=500, name=name)
    check("Piper 那边真的合成出了文件", path is not None, why)
    check("★★ 三段是**分开**送给 Piper 的（它不吃 SSML，分段是我们的事）",
          eng.texts == ["甲。", "乙。", "丙。"], str(eng.texts))
    # 每段 2205 帧 @22050Hz，两处静音各 0.5 秒
    want = (2205 * 3 + int(22050 * 0.5) * 2) / 22050
    check(f"成品时长 ≈ {want:.2f}s（含两处 0.5 秒停顿）",
          abs(seconds - want) < 0.01, f"实际 {seconds:.3f}s")
    if path:
        sp._unlink(path)

    # ③ SAPI 那条路：逐段各起一个进程，然后拼起来
    fake = FakeSubprocess()
    name3 = _tmpname("sapi3")
    with _Patch(sp, subprocess=fake):
        path3, sec3, why3 = sp._synth_sapi("甲。\n\n乙。\n\n丙。", break_ms=500,
                                           name=name3)
    check("SAPI 回落也合成出了文件", path3 is not None, why3)
    check("★ 也是逐段合成的（三段 = 三次调用）", len(fake.calls) == 3,
          f"{len(fake.calls)} 次：{[[c[c.index('-Text') + 1] for c in fake.calls]]}")
    check("   └ 每段送的就是那一段本身",
          [c[c.index("-Text") + 1] for c in fake.calls] == ["甲。", "乙。", "丙。"],
          str([c[c.index("-Text") + 1] for c in fake.calls]))
    want3 = (1600 * 3 + int(16000 * 0.5) * 2) / 16000
    check(f"成品里也有那两处停顿（≈{want3:.2f}s）",
          abs(sec3 - want3) < 0.01, f"实际 {sec3:.3f}s")
    left = sorted(p.name for p in TMP_DIR.glob(name3.replace(".wav", "_p*.wav")))
    check("★ 逐段合成用的中间文件**全部删掉了**（TMP_DIR 不是垃圾桶）",
          left == [], str(left))
    if path3:
        sp._unlink(path3)

    # ④ ★ 夹具那条路（单段、不带 break_ms）**什么都不变**
    #    这一条守住的是"换引擎不会顺带改掉那 7 个夹具脚本的数字"。
    fixture = FakeSubprocess(frames=1600)
    name4 = _tmpname("fixture")
    with _Patch(sp, subprocess=fixture):
        path4, sec4, _ = sp._synth_sapi("一句普通话。", name=name4)
    check("★ 夹具那种单段文本只起**一个** PowerShell（老样子）",
          len(fixture.calls) == 1, f"{len(fixture.calls)} 次")
    check("   └ 而且命令行里没有 -Ssml 之类的新参数",
          "-Ssml" not in fixture.calls[0], str(fixture.calls[0]))
    one = FakeSubprocess(frames=1600)
    with _Patch(sp, subprocess=one):
        sp._synth_sapi("只有一段。", break_ms=500, name=_tmpname("one"))
    check("   └ 单段即使配了 break_ms，也不会白起两个进程",
          len(one.calls) == 1, f"{len(one.calls)} 次")
    if path4:
        sp._unlink(path4)


# ─────────────── 10. 配置表：那把「静默失效」的锁 ───────────────

def test_config_lock():
    section("10. ★ SPEAKER_DEFAULTS 的三件套锁（漏列一个键 = 配置项静默失效）")

    from src.audio.speaker import SPEAKER_DEFAULTS

    src = (ROOT / "src" / "audio" / "speaker.py").read_text(encoding="utf-8")
    tree = _ast(src)

    # `_cfg` 是函数名，但代码里会先 `c = _cfg()` 再 `c["voice"]` ——
    # 所以匹配不能只看 `_cfg[...]`，那样会把 c["voice"] 当成"没人读"。
    cfg_names = {"_cfg"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            v = node.value
            hit = ((isinstance(v, ast.Attribute) and v.attr == "_cfg")
                   or (isinstance(v, ast.Call) and isinstance(v.func, ast.Name)
                       and v.func.id == "_cfg"))
            if hit:
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        cfg_names.add(tgt.id)

    def is_cfg(node):
        return ((isinstance(node, ast.Attribute) and node.attr == "_cfg")
                or (isinstance(node, ast.Name)
                    and node.id in cfg_names | {"SPEAKER_DEFAULTS"}))

    read_keys = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and is_cfg(node.value) \
                and isinstance(node.slice, ast.Constant):
            read_keys.add(node.slice.value)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr == "get" and is_cfg(node.func.value) \
                and node.args and isinstance(node.args[0], ast.Constant):
            read_keys.add(node.args[0].value)

    missing = sorted(k for k in read_keys if k not in SPEAKER_DEFAULTS)
    check(f"★ 源码里读的每个配置键都在 SPEAKER_DEFAULTS 里（读了 "
          f"{len(read_keys)} 个）", not missing,
          f"漏了 {missing} —— `_cfg()` 会把它们**静默丢掉**，"
          f"配置项从此形同不存在")
    # ★ 探针：扫描器必须是**空的**才危险（本项目栽过三次的形状）。
    #   这里量的是"它确实抓到了东西"，因为 read_keys 为空时上面那条恒真。
    check("（探针）扫描器抓到了键（抓不到时上面那条恒真）",
          len(read_keys) >= 3, f"只抓到 {sorted(read_keys)}")

    dead = sorted(k for k in SPEAKER_DEFAULTS if k not in read_keys)
    check("SPEAKER_DEFAULTS 里没有「没人读」的键（那种键是个陷阱）",
          not dead, f"没人读：{dead}")

    import yaml

    yaml_keys = set(((yaml.safe_load(
        (ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
        or {}).get("speaker") or {}).keys())
    absent = sorted(k for k in SPEAKER_DEFAULTS if k not in yaml_keys)
    check("SPEAKER_DEFAULTS 的每个键在 default.yaml 里都有（用户改得到）",
          not absent, f"YAML 里没有：{absent}")

    # ★ 它**不许**混进 HEARING_DEFAULTS —— 那个表由 test_hearing_module.py
    #   的 AST 锁看着，而它只解析 src/modules/hearing.py。混进去的话，
    #   为了让那条锁变绿就得让输出侧的配置穿过输入侧模块，方向是错的。
    from src.modules.hearing import HEARING_DEFAULTS
    overlap = sorted(set(SPEAKER_DEFAULTS) & set(HEARING_DEFAULTS))
    check("★ 这张表没混进 HEARING_DEFAULTS（输出侧不穿过输入侧）",
          not overlap, f"重叠：{overlap}")


# ─────────────── 11. 分层：Piper 没了也要能说话 ───────────────

def test_layers():
    section("11. ★ 分层回落：说不出话比音色难听严重得多")

    src = (ROOT / "src" / "audio" / "speaker.py").read_text(encoding="utf-8")

    # ① 模型在不在 —— 这是判据本身，不是实现细节
    model = sp.piper_model()
    check("模型落点是 paths.MODELS_DIR 下的 piper/（D 盘，不是 C 盘）",
          sp.piper_dir().name == "piper"
          and not re.match(r"^[Cc]:", str(sp.piper_dir())),
          str(sp.piper_dir()))
    check("   └ 配置文件按 `<模型名>.onnx.json` 找（不是换后缀）",
          sp.piper_ready() == (model.is_file()
                               and Path(str(model) + ".json").is_file()),
          f"ready={sp.piper_ready()} model={model}")

    # ② Piper 在 → 走 Piper，**不碰 SAPI**
    calls = {"piper": 0, "sapi": 0}
    got = {}

    def fake_piper(text, **kw):
        calls["piper"] += 1
        got["break"] = kw.get("break_ms")
        return Path("x.wav"), 1.0, "桩"

    def fake_sapi(text, **kw):
        calls["sapi"] += 1
        return Path("y.wav"), 1.0, "桩"

    with _Patch(sp, piper_ready=lambda: True, _synth_piper=fake_piper,
                _synth_sapi=fake_sapi):
        p, s, why = sp.synthesize("一段话。\n\n又一段话。")
    check("Piper 可用时走 Piper", calls["piper"] == 1 and calls["sapi"] == 0,
          str(calls))
    check("   └ 而且段落停顿是**从配置读**的，不是写死在调用点",
          got.get("break") == sp._cfg()["paragraph_break_ms"], str(got))

    # ③ Piper 在但**炸了** → 回落，而且**留痕**
    calls2 = {"piper": 0, "sapi": 0}

    def boom(text, **kw):
        calls2["piper"] += 1
        return None, 0.0, "桩：模型文件坏了"

    def ok_sapi(text, **kw):
        calls2["sapi"] += 1
        return Path("z.wav"), 1.0, "桩"

    buf = io.StringIO()
    old_out = sys.stdout
    sys.stdout = buf
    try:
        with _Patch(sp, piper_ready=lambda: True, _synth_piper=boom,
                    _synth_sapi=ok_sapi):
            p2, _, _ = sp.synthesize("你好")
    finally:
        sys.stdout = old_out
    check("Piper 炸了会回落到 SAPI（不是直接哑掉）",
          calls2["piper"] == 1 and calls2["sapi"] == 1, str(calls2))
    check("★ 回落这件事**留在明面上**（静默回落的表现是「音色自己变回去了」）",
          "Piper" in buf.getvalue(), repr(buf.getvalue()))

    # ④ Piper 不在（模型被改名/被杀软删掉）→ **直接**走 SAPI，一次都不试
    calls3 = {"piper": 0, "sapi": 0}

    def never(text, **kw):
        calls3["piper"] += 1
        return None, 0.0, "不该被调到"

    def only_sapi(text, **kw):
        calls3["sapi"] += 1
        return Path("w.wav"), 1.0, "桩"

    with _Patch(sp, piper_ready=lambda: False, _synth_piper=never,
                _synth_sapi=only_sapi):
        p3, _, _ = sp.synthesize("你好")
    check("模型不在时**直接**走 SAPI，不去试 Piper",
          calls3["piper"] == 0 and calls3["sapi"] == 1, str(calls3))
    check("★ 也就是说：把模型删了它还能说话，只是音色变回去",
          p3 is not None)

    # ⑤ 结构：`download_dir` 必须**显式**传
    #    Piper 的默认值是 `Path.cwd()` —— 不传的话模型资源会落到
    #    "用户从哪个目录双击"上（本项目为同一种漂移写过警告）。
    check("★ Piper 的两处 load 都显式传了 download_dir（默认值是 cwd）",
          src.count("download_dir=piper_dir()") == 2,
          f"出现 {src.count('download_dir=piper_dir()')} 次")

    # ★ 判据必须是 AST 而不是 `"Path.cwd()" not in src` —— 我自己的
    #   docstring 里**就写着** `Path.cwd()`（在解释这个坑），
    #   子串判据会被那句话满足，于是这条在"真的调了 cwd"时照样绿。
    #   这正是本项目那条老教训的形状：测到自己写的那句话上了。
    def _cwd_calls(code):
        return [n for n in ast.walk(_ast(code))
                if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr == "cwd"]

    check("   └ 而且代码里没有一处真的调用 cwd（只在注释里提它）",
          not _cwd_calls(src), f"{len(_cwd_calls(src))} 处真的调了")
    check("（探针）这把尺子量得出 cwd（不是瞎的）",
          len(_cwd_calls("import pathlib\npathlib.Path.cwd()\n")) == 1,
          "扫描器抓不到 cwd，上面那条恒真")

    # ⑥ 夹具**故意**留在 SAPI —— 理由要写得出，不能是忘了改
    check("★ synth_pcm 走的是 _synth_sapi（夹具要用「两个发音人」）",
          "path, _seconds, why = _synth_sapi(" in src,
          "synth_pcm 不再直连 _synth_sapi 了？")
    check("   └ 而那个理由写在它的 docstring 里（不然下一个人会当它是遗漏）",
          "两个发音人" in src or "David" in src)


def main():
    print("扬声器（输出侧）验证")
    print("=" * 58)

    test_speech_text()
    test_speak_returns_immediately()
    test_temp_files()
    test_queue_full_drops()
    test_echo_window()
    test_stop_interrupts()
    test_no_winsound()
    test_static()
    test_paragraphs()
    test_config_lock()
    test_layers()

    passed = sum(_results)
    total = len(_results)
    print(f"\n{'=' * 58}")
    if passed == total:
        print(f"✅ 全部通过：{passed}/{total}")
    else:
        print(f"❌ {total - passed}/{total} 条没通过")
        for i, ok in enumerate(_results):
            if not ok:
                print(f"   第 {i + 1} 条")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
