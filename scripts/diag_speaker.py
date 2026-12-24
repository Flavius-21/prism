"""扬声器冒烟 —— agent 到底能不能出声，以及用的是哪条路

## 为什么这个脚本必须先跑

`src/audio/speaker.py` 里合成了两条链条：合成（Piper 或 PowerShell 子进程）
和 `winsound` 播放。**它们能不能出声，任何静态测试都回答不了** ——
`test_speaker.py` 打桩打掉的就是这两条，它验的是"逻辑对不对"，
不是"这台机器上到底响不响"。

而这一轮之前，本机实测过的事实只有：`System.Speech` 程序集能加载、
三个发音人可枚举。**没有一行代码真的把声音送到过扬声器**
（全仓的 TTS 字样都是"合成 WAV 当测试夹具"，输入侧）。

★ 另有一条被否掉的路值得记在这里：`System.Speech` 的
`SetOutputToDefaultAudioDevice()` 是"直接出声、不落文件"的写法，看起来更省事。
不用它的理由有两条，第二条是硬的：
  1. 那条 API 从没验过（探方法存在性时 PowerShell 报过 `AmbiguousMatchException`）
  2. 它要求 PowerShell 进程**全程活着**念完，而且**拿不到时长** ——
     而 `speaker.speaking_until`（回声防护窗口）正是靠时长算的。
落 WAV + `winsound` 这条路两样都有，还用不着碰没验过的 API。

## ★ 2026-09-14：它现在有**两个**合成器，而这不是"多一种选择"

用户验收说「声音真的很僵硬」，于是生产侧换成了 **Piper**（本地神经网络 TTS）。
SAPI 留着当回落 —— 「说不出话比音色难听严重得多」。

⇒ 这个脚本第 2 节因此**必须分开报**。上一版只枚举 System.Speech 的发音人，
换到 Piper 之后它会在**用 Piper 说话**的同时报告「中文只有一个 Huihui」——
一个指向不成立的东西的读数，正是本项目最讨厌的那种。

## 它验七件事

1. `_speak.ps1` 在不在（**SAPI 那条路只有这一份**，夹具也用它）
2. 现在会用哪个合成器 + Piper 模型在不在（**两个后端分开报**）
3. 合成落到 `TMP_DIR`（D 盘）而且**读真 WAV 头**算时长与格式
4. **真的播一遍** —— 走 `speaker.speak()`，也就是生产用的那条路
5. 播完之后临时 WAV 被删掉了（不留垃圾）
6. 回声窗口 `speaking_until` 在播完后还在（拖尾/混响/pre_roll 的保护）
7. 念出来的文字是怎么清洗的

## 用法

    venv/Scripts/python.exe scripts/diag_speaker.py
    venv/Scripts/python.exe scripts/diag_speaker.py --text "你好，我是这台机器的助手"
    venv/Scripts/python.exe scripts/diag_speaker.py --no-play    # 只合成不出声
    venv/Scripts/python.exe scripts/diag_speaker.py --audition  # ★ 一次听清三件事

★ `--audition` 是给**耳朵**用的：念一段带列表、段落、代码块、表格、表情符号的
样例，让你一次听清「音色 / 该念什么不该念什么 / 段落之间有没有呼吸」。
前三件事任何断言都测不了 —— 它们描述的是听感。

★ 最后会**问你一句听没听到**。这一步不能自动化 —— 脚本能确认的只有
「播放 API 接受了这个文件」，确认不了「空气里真有声音」（音量、静音、
输出设备选错都在这条线之外）。
"""

import argparse
import subprocess
import sys
import time
import wave
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import _console  # noqa: E402,F401  —— 切 UTF-8 控制台，否则 ✓ 会在 GBK 下抛异常

DEFAULT_TEXT = "你好，我是这台机器的助手。"

#: 试听用的样例。**故意把七种东西塞在同一段话里**，因为要听清的是三件事：
#:   ① 音色（是不是神经网络的那种）
#:   ② 什么被念了、什么没被念 —— 代码块 / 表格 / 表情符号**一个字都不该出来**
#:   ③ 段落之间有没有停顿（这一条是「僵硬」的另一半）
#:
#: ★ 它在 `speech_text()` 之后会变成 **4 段**，段落之间各停一下。
AUDITION = (
    "## 今天的安排\n"
    "\n"
    "早上**八点**起床，然后出门走走。\n"
    "顺便去趟超市买点东西。\n"
    "\n"
    "- 第一件事，看天气\n"
    "- 第二件事，见[文档](https://example.com/x)\n"
    "\n"
    "```\n"
    "print(1)\n"
    "```\n"
    "\n"
    "| 名字 | 年龄 |\n"
    "|---|---|\n"
    "| 甲 | 30 |\n"
    "\n"
    "\U0001F50A 注意，上面那些符号都**不该**出声。\n"
)


def section(title):
    print(f"\n── {title} ──")


def _describe_engine(sp):
    """现在会用哪个合成器。**两个后端分开报** —— 混在一起报就是那个
    「用 Piper 说话却报告只有 Huihui」的读数。"""
    model = sp.piper_model()
    ready = sp.piper_ready()
    if ready:
        size = model.stat().st_size / 1024 / 1024
        print(f"  ★ 生产路径：**Piper**（本地神经网络，全离线）")
        print(f"      模型：{model}")
        print(f"      存在，{size:.1f}MB")
    else:
        print(f"  ⚠️  生产路径：**SAPI**（Piper 模型不在，回落到 Windows 自带音色）")
        print(f"      期望的模型：{model}")
        print(f"      ⇒ 音色会明显僵一些。要让 Piper 生效，把模型放回去即可"
              f"（不用改配置）。")
    return ready


def _list_piper(sp):
    """Piper 那条路能报什么。**报不满是正常的** —— 它只有模型文件，
    没有"已安装音色列表"这种东西。"""
    print("  Piper 这边没有「已安装音色」这种概念 —— 一个模型就是一个声音。")
    print(f"      配置里的 voice = {sp._cfg()['voice'] or '（空 = 内置默认）'}")
    if sp.piper_ready():
        import json

        try:
            cfg = json.loads(Path(str(sp.piper_model()) + ".json").read_text(
                encoding="utf-8"))
            lang = cfg.get("language") or {}
            audio = cfg.get("audio") or {}
            print(f"      模型自述：{lang.get('name_native') or '?'}"
                  f"（{cfg.get('dataset') or '?'}），"
                  f"{audio.get('sample_rate') or '?'}Hz "
                  f"{audio.get('quality') or '?'}")
            if cfg.get("phoneme_type") == "pinyin":
                print("      ⚠️ 这个模型走 pinyin 音素化，运行时需要额外的"
                      "g2pW 资源（本机为 huayan 准备的是 espeak 那条路）")
        except Exception as e:
            print(f"      （模型配置读不出：{type(e).__name__}: {e}）")


def _list_voices():
    """枚举 **SAPI** 发音人。失败返回 (None, 原因)。

    ★ 这是**回落那条路**能用的声音。Piper 在的时候它一个字都用不上 ——
      所以第 2 节把它标成「回落用」，别让它冒充成"当前音色"。
    """
    ps = (
        "Add-Type -AssemblyName System.Speech;"
        "(New-Object System.Speech.Synthesis.SpeechSynthesizer)"
        ".GetInstalledVoices() | ForEach-Object {"
        "$_.VoiceInfo.Name + '|' + $_.VoiceInfo.Culture + '|' + $_.Enabled }"
    )
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                           capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=60)
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"
    if r.returncode != 0:
        return None, (r.stderr or "").strip()[:120]
    out = []
    for line in (r.stdout or "").splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) == 3 and parts[0]:
            out.append({"name": parts[0], "culture": parts[1],
                        "enabled": parts[2].lower() == "true"})
    return out, ""


def _report_speech(sp, text, spoken, truncated):
    """第 7 节：原文 → 被念出来的字。返回这一节过没过。

    ★ 写成函数是因为它有**两个调用点**：`--no-play` 在第 3 节之后就返回了，
      而在那个模式下恰恰最想看这一节（不吵人）。
      照抄两份会漂移成"有声音那次报了、没声音那次没报"。
    """
    section("7. 上面那段话**被念出来的是哪些字**")
    print("  原文（给眼睛看的）：")
    for line in text.splitlines():
        print(f"      | {line}")
    print()
    print(f"  原文 {len(text)} 字 → 要念 {len(spoken)} 字（截断：{truncated}）")
    para = spoken.count("\n\n") + 1 if spoken else 0
    print(f"  分成了 {para} 段" + (f"，每两段之间停 "
          f"{sp._cfg()['paragraph_break_ms']}ms" if para > 1 else ""))
    print("  念出来：")
    for i, block in enumerate(spoken.split("\n\n"), 1):
        print(f"      [{i}] {block}")
    if not spoken:
        print("  ⚠️  清洗之后一个字都不剩 —— 这句话不会被念（也不会报错）")
        return True
    # 第 3 节合成的是 `spoken`，而播放会**再走一遍** speech_text ——
    # 两遍必须得到同一个东西，否则"听到的"和"第 3 节量到的"不是一回事。
    same = sp.speech_text(spoken)[0] == spoken
    print(f"  {'✓' if same else '✗'} 再清洗一遍不变（播放时会再走一遍）")
    return same


def main():
    ap = argparse.ArgumentParser(description="扬声器冒烟")
    ap.add_argument("--text", default=DEFAULT_TEXT, help="要念的话")
    ap.add_argument("--voice", default=None,
                    help="Piper 模型文件名；空 = 内置默认。"
                         "★ 它**只影响 Piper** —— 回落 SAPI 时用的是 "
                         "_speak.ps1 自己的默认音色")
    ap.add_argument("--rate", type=int, default=0, help="-10..10，0 是常速")
    ap.add_argument("--no-play", action="store_true", help="只合成，不出声")
    ap.add_argument("--audition", action="store_true",
                    help="★ 试听：念一段带列表/段落/代码块/表格/表情的样例，"
                         "一次听清「音色 / 什么被念了 / 段落停顿」")
    args = ap.parse_args()

    if args.audition:
        # 试听必须走完整条生产路径（清洗 → 合成 → 播放），不能各测各的：
        # 用户要听的是"它实际会怎么念"，不是"清洗器输出什么"。
        args.text = AUDITION

    from src.audio import speaker as sp
    from src.paths import TMP_DIR

    ok = True

    # ── 1. 合成器 ──
    section("1. SAPI 那条路的合成器（全项目只有这一份）")
    script = sp.synth_script()
    print(f"  _speak.ps1：{script}")
    if script.is_file():
        raw = script.read_bytes()
        bom = raw.startswith(b"\xef\xbb\xbf")
        print(f"  存在，{len(raw)} 字节，UTF-8 BOM：{'有' if bom else '**没有**'}")
        if not bom:
            # 含中文的 .ps1 没有 BOM → PowerShell 5.1 会报**假行号**的语法错，
            # 而错误信息指向的行号根本不是问题所在。这条踩过。
            print("  ✗ 含中文的 .ps1 必须带 UTF-8 BOM，否则 PowerShell 5.1 报假行号语法错")
            ok = False
    else:
        print("  ✗ 找不到合成器，回落到 SAPI 时就没声了（Piper 那一侧不受影响）")
        ok = False

    # ── 2. 现在会用哪个合成器 ──
    section("2. 现在会用哪个合成器")
    piper_on = _describe_engine(sp)
    print()
    _list_piper(sp)
    print()
    print("  回落用（只有 Piper 不在或者炸了才轮到它们）：")
    voices, why = _list_voices()
    if voices is None:
        print(f"      ⚠️  枚举失败：{why}（不一定是问题，SAPI 会自己回落）")
    else:
        for v in voices:
            mark = "★" if v["culture"].startswith("zh") else " "
            print(f"    {mark} {v['name']}  [{v['culture']}]  "
                  f"{'可用' if v['enabled'] else '已禁用'}")
        zh = [v for v in voices if v["culture"].startswith("zh")]
        if not zh:
            print("      ⚠️  没有中文发音人 —— 回落到这条路时中文会被念得不成样子")

    # ── 3. 合成 ──
    section("3. 合成（落点是 D 盘的 TMP_DIR）")
    print(f"  TMP_DIR = {TMP_DIR}")
    # ★★ 合成的是**清洗之后**的那份，不是原文 —— 这一条上一版是错的，
    #    而它错得很有代表性：§3 拿 `args.text`（原始 markdown）去合成，
    #    §4 却走 `speaker.speak()`（内部会先 `speech_text()`）。
    #    于是"合成出来的"和"实际播出来的"**不是同一句话**，
    #    第 3 节的字节数/时长对第 4 节完全没有解释力。
    #    换成 --audition 之后这个错会直接暴露：用户会听到
    #    「print 左括号 一 右括号」被念出来，而第 7 节明明说它被丢掉了。
    spoken, truncated = sp.speech_text(args.text)
    t0 = time.perf_counter()
    path, seconds, note = sp.synthesize(spoken, voice=args.voice, rate=args.rate)
    cost = time.perf_counter() - t0
    if path is None:
        print(f"  ✗ 合成失败：{note}")
        return 1
    size = path.stat().st_size
    print(f"\n  产出：{path.name}  {size} 字节  {seconds:.2f}s  合成耗时 {cost:.2f}s"
          f"  （{note}）")
    # ★ 格式与时长**从真 WAV 头里读**，不再拿 `44 + 秒数 × 32000` 去凑。
    #   那种假设这一轮被两件事同时打破了：
    #     · 采样率不再恒为 16k（Piper 是 22050）
    #     · WAV 头**不是恒为 44 字节**（探测时实测 WinRT 写出来是 46）
    #   算出来的"应有字节数"一旦不对，报的红是假的 —— 而假红会让人不再信它。
    with wave.open(str(path)) as w:
        hz, ch, sampw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        frames = w.getnframes()
    print(f"      格式（读头部）：{hz}Hz  {ch}声道  {sampw * 8}bit  "
          f"{frames} 帧 = {frames / hz:.2f}s")
    data = frames * sampw * ch
    if size >= data and size - data < 256:
        print(f"  ✓ 头部对得上（数据段 {data} 字节，文件 {size} 字节，"
              f"头 {size - data} 字节）")
    else:
        print(f"  ✗ 文件大小和数据段对不上（数据段 {data}，文件 {size}）")
        ok = False
    if abs(frames / hz - seconds) < 0.02:
        print("  ✓ 报出来的时长和文件里的一致（它是读头算的，不是估的）")
    else:
        print(f"  ✗ 时长对不上：报了 {seconds:.2f}s，文件里是 {frames / hz:.2f}s "
              f"—— 回声窗口建在这个数上，算错会挡不住它自己的声音")
        ok = False
    if not str(TMP_DIR).upper().startswith("C:"):
        print("  ✓ 不在 C 盘")
    else:
        print("  ✗ 落在 C 盘了")
        ok = False

    if args.no_play:
        path.unlink(missing_ok=True)
        # 第 4–6 节全在放音那条线上，这一模式下一条都跑不了 ——
        # 所以把第 7 节提上来，否则 `--audition --no-play` 会是一个
        # 「只报了格式和时长」的半截输出。
        if not _report_speech(sp, args.text, spoken, truncated):
            ok = False
        print("\n  （--no-play：不出声，已删掉合成产物）")
        return 0 if ok else 1

    # ── 4. 真的播一遍（走生产那条路） ──
    section("4. 播放（走 speaker.speak()，也就是生产那条路）")
    path.unlink(missing_ok=True)          # 上面那份不算数，让它自己再合成一次
    # ★ 先清掉**上一次跑残留的**。不清的话第 5 节那条检查会误报：
    #   实测撞到过 —— 上一轮脚本在打印时崩了（GBK 编不出 ✓），
    #   崩在 `unlink` 之前，于是那个文件留着，下一次跑就把它算成
    #   "这次播放没删干净"。**归因错了的检查比没有检查更坏**：
    #   它会让人去修一个根本没坏的东西。
    stale = list(TMP_DIR.glob("pma_speak_*.wav"))
    for p in stale:
        p.unlink(missing_ok=True)
    if stale:
        print(f"  （先清掉了上一轮残留的 {len(stale)} 个 wav）")
    if not sp.speaker.speak(args.text):
        print("  ✗ speak() 直接拒绝了这次播放")
        return 1
    st = sp.speaker.status()
    print(f"  已入队：queue={st['queue']}  available={st['available']}")
    if not st["available"]:
        print("  ✗ 这台机器上没有 winsound —— 播不出来")
        return 1

    # 等它念完。★ 等的是 `state`，不是 `queue` —— 这一条是被真事打出来的：
    #   合成一句要 1.3 秒，而 worker 在合成**之前**就把活儿从队列里取走了。
    #   只看 `queue == 0 and speaking_left <= 0` 会**在声音出来之前**就判定
    #   "念完了"（实测读到 spoken=0、文件还在、回声窗口 0.00，三条全是假的）。
    #   "正在合成"必须是一个说得出名字的状态，见 speaker.SpeakerService._state。
    deadline = time.time() + 60
    while time.time() < deadline:
        st = sp.speaker.status()
        if st["state"] == "idle" and st["queue"] == 0:
            break
        time.sleep(0.2)
    st = sp.speaker.status()
    print(f"  念完了：spoken={st['stats']['spoken']}  failed={st['stats']['failed']}"
          f"  state={st['state']}  last_error={st['last_error'] or '（无）'}")
    if st["stats"]["failed"]:
        print("  ✗ 播放过程中出过错，见上面那行 last_error")
        ok = False
    if not st["stats"]["spoken"]:
        print("  ✗ 一句都没念出去（speak() 收下了但 worker 没走到播放）")
        ok = False

    # ── 5. 临时文件清干净了吗 ──
    section("5. 播完之后临时文件还在不在")
    left = sorted(TMP_DIR.glob("pma_speak_*.wav"))
    if left:
        print(f"  ✗ 还剩 {len(left)} 个：{[p.name for p in left]}")
        ok = False
    else:
        print("  ✓ 一个不剩")

    # ── 6. 回声窗口 ──
    section("6. 回声窗口（回答里出现唤醒词时靠它防自激）")
    left_s = st["speaking_left"]
    print(f"  speaking_until 还差 {left_s:.2f}s 到期")
    if left_s > 0:
        print("  ✓ 播完之后窗口仍在 —— 拖尾/混响/麦克风 pre_roll 都在这段时间里")
    else:
        print("  ⚠️  窗口已经关掉了。若刚播完不久，说明尾音那段没被保护住")
        ok = False

    # ── 7. 念出来的文字是怎么清洗的 ──
    if not _report_speech(sp, args.text, spoken, truncated):
        ok = False

    # ── 收尾：机器确认不了的那一半 ──
    section("收尾")
    print("  上面这些只能证明「播放 API 接受了这个文件」。")
    print("  音量、静音、输出设备选错，全都在这条线之外 —— 所以问你一句：")
    try:
        ans = input("  刚才听到它念那句话了吗？(y/N) ").strip().lower()
    except EOFError:
        ans = ""
    if ans.startswith("y"):
        print("\n✅ 扬声器通了。")
        return 0 if ok else 1
    print("\n❌ 没听到。按这个顺序查：")
    print("     1. 系统音量 / 默认输出设备（winsound 只能播到默认端点，选不了）")
    print("     2. 上面第 3 节有没有 '合成失败' —— 那说明是合成不是播放")
    print("     3. `--no-play` 先确认合成产物在、时长对")
    return 1


if __name__ == "__main__":
    sys.exit(main())
