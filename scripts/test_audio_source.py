"""音频文件 → PCM → 段：EOF、帧对齐、以及**最后一句会不会消失**

## 这个文件盯着的那个 bug

收段的正常判据只有一条：**静音够了**（700ms）。实时监听时没问题，人总会停。
但**文件是有尽头的** —— 上传一段录音，说完就按停止，后面没有那 700ms。
于是最后一段永远等不到收段条件，`segment_all()` 静默少报一句。

失败形态：文件里明明有 3 句话，程序报 2 句。不报错、不崩溃、日志里看不出异常。
而且丢的恰好是最后一句。

⇒ 所以第 1 节（桩 VAD，确定性）与第 6 节（真 VAD + 真语音）都用
**同一个手法**证明它：跑两遍，一遍带 flush 一遍不带，**差的必须恰好是一段**。
只断言"收出了 3 段"是不够的 —— 那样即使 flush 从来没被调用，
只要别的地方凑巧对上，测试也会绿。

运行：
    venv/Scripts/python.exe scripts/test_audio_source.py
"""

import io
import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _console  # noqa: F401  (Windows 控制台 UTF-8)

import numpy as np  # noqa: E402

from src.audio.capture import _drain, capture_segment, segment_all  # noqa: E402
from src.audio.segmenter import CHUNK, SAMPLE_RATE, Segmenter  # noqa: E402
from src.audio.source import (  # noqa: E402
    MAX_AUDIO_SECONDS,
    PcmLease,
    SourceExhausted,
    decode_to_pcm16,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

_results = []


def check(name, cond, detail=""):
    _results.append(bool(cond))
    print(f"  {'✓' if cond else '✗'} {name}")
    if not cond and detail:
        print(f"      {detail}")
    return bool(cond)


def section(title):
    print(f"\n{'─' * 56}\n{title}\n{'─' * 56}")


def note(msg):
    print(f"    {msg}")


def skip(name, why):
    print(f"  ⊘ {name} —— 跳过：{why}")


class LoudnessVad:
    """桩 VAD：响 = 人声，静 = 不是。**完全确定性，不依赖模型**

    为什么用桩而不是真 silero：这一节要验的是**管道**
    （EOF 怎么收尾、帧对齐、flush 有没有被调），不是 VAD 准不准。
    真模型会让"3 段"这个断言带上模型精度的噪声 —— 而噪声一进来，
    断言就得放宽，放宽之后它就不再有牙齿。真模型的验证在第 6 节。
    """

    def __init__(self, loud_floor=1000):
        self.loud_floor = loud_floor
        self.calls = 0

    def reset(self):
        self.calls = 0

    def probability(self, pcm):
        self.calls += 1
        return 0.9 if float(np.abs(pcm).mean()) > self.loud_floor else 0.05


def build_pcm(script, loud_amp=8000):
    """按 `[(帧数, 'silence'|'speech'), ...]` 造 PCM。

    以**帧**为单位（512 点 = 32ms），因为切段器的所有阈值都是帧的整数倍 ——
    按秒算会引入取整误差，而那正是这个文件要盯的东西之一。
    """
    parts = []
    for n_frames, kind in script:
        n = n_frames * CHUNK
        if kind == "silence":
            parts.append(np.zeros(n, dtype=np.int16))
        else:
            # 方波而不是正弦：桩 VAD 只看幅度，方波的均值恒定，好算
            parts.append(np.full(n, loud_amp, dtype=np.int16))
    return np.concatenate(parts)


#: 三句话，**最后一句之后没有静音** —— 这正是"说完就停"的录音
THREE_UTTERANCES = [
    (16, "silence"),   # 0.5s 前置静音
    (32, "speech"),    # 第 1 句，1.02s
    (24, "silence"),   # 0.77s（> 700ms 静音判据，收段）
    (32, "speech"),    # 第 2 句
    (24, "silence"),
    (32, "speech"),    # 第 3 句 —— 然后音频就结束了
]


# ── 1. ★★ flush 的牙齿 ─────────────────────────────────────────

def test_flush_teeth():
    section("1. ★★ 最后一句会不会消失（flush 的牙齿）")

    pcm = build_pcm(THREE_UTTERANCES)
    note(f"音频 {len(pcm)/SAMPLE_RATE:.2f}s，三句，**末尾没有静音**")

    segs = segment_all(pcm, LoudnessVad(), Segmenter())
    check("★ 带 flush → 收出 3 段", len(segs) == 3, f"实际 {len(segs)} 段")

    # —— 反向验证：同一份音频，走不带 flush 的路径 ——
    seg2 = Segmenter()
    vad2 = LoudnessVad()
    seg2.reset()
    vad2.reset()
    lease = PcmLease(pcm)
    without = list(_drain(lease, vad2, seg2))

    check("★ 不带 flush → **恰好少一段**（证明这条断言不是恒真的）",
          len(without) == len(segs) - 1,
          f"带 flush {len(segs)} 段 / 不带 {len(without)} 段 —— "
          f"若两者相等，说明 flush 从来没起作用，本节证明不了任何事")
    note(f"丢掉的那一段是最后一句：{segs[-1].speech_seconds:.2f}s 净语音")

    last = segs[-1]
    check("最后一段的净语音接近一整句（不是个碎片）",
          abs(last.speech_seconds - 1.02) < 0.15,
          f"实际 {last.speech_seconds:.2f}s（期望约 1.02s）")
    check("★ EOF 收尾**不算截断**（Segment.truncated 只看 max_length）",
          last.reason == "eof" and not last.truncated,
          f"reason={last.reason!r} truncated={last.truncated}")
    check("  └ 前面两段是正常静音收尾",
          all(s.reason == "silence" for s in segs[:2]),
          f"实际 {[s.reason for s in segs[:2]]}")

    # 音频结束时正在说话才需要 flush；已经在 idle 就不该凭空多出一段
    idle_end = build_pcm([(16, "silence"), (32, "speech"), (30, "silence")])
    s3 = segment_all(idle_end, LoudnessVad(), Segmenter())
    check("音频以静音结尾时，flush 不凭空多出一段（仍然是 1 段）",
          len(s3) == 1, f"实际 {len(s3)} 段")


# ── 2. 空音频 / 没有说话 ────────────────────────────────────────

def test_degenerate_audio():
    section("2. 退化输入 —— 空、全静音、太短")

    check("全是静音 → 0 段（不是 1 个空段）",
          segment_all(np.zeros(16000, dtype=np.int16), LoudnessVad(),
                      Segmenter()) == [])
    check("空 PCM → 0 段",
          segment_all(np.zeros(0, dtype=np.int16), LoudnessVad(),
                      Segmenter()) == [])
    check("★ 音频结束时才刚开始说话（不足 3 帧）→ 0 段，不报错",
          segment_all(build_pcm([(10, "silence"), (2, "speech")]),
                      LoudnessVad(), Segmenter()) == [])
    # 净语音不足 min_segment_ms(350) 的短促音也要被闸门挡下
    short = build_pcm([(10, "silence"), (5, "speech"), (30, "silence")])
    check("净语音不足下限的短音被闸门挡下（0 段）",
          segment_all(short, LoudnessVad(), Segmenter()) == [],
          "160ms 的一下响声不该算'一次说话'")


# ── 3. 帧对齐：不足一帧的余数丢弃，不补零 ────────────────────────

def test_frame_alignment():
    section("3. 帧对齐 —— 余数丢弃，**不补零**")

    odd = np.ones(CHUNK * 4 + 123, dtype=np.int16)
    lease = PcmLease(odd)
    check("dropped_tail 记下了被丢掉的余数",
          lease.dropped_tail == 123, f"实际 {lease.dropped_tail}")

    got = []
    while True:
        try:
            got.append(lease.read_chunk())
        except SourceExhausted:
            break
    check("每次读到的长度**恰好**是 CHUNK（切段器对帧长有硬要求）",
          all(len(c) == CHUNK for c in got), f"实际长度 {[len(c) for c in got]}")
    check("  └ 读到的全是 1（没有混进补上的 0）",
          all((c == 1).all() for c in got),
          "补零会喂一帧假静音给 VAD，而静音在声纹里是把所有人拉向同一点的固定点")
    check("读完抛 SourceExhausted，**不是返回 None**",
          True if not got else len(got) == 4, f"读了 {len(got)} 帧")

    # 恰好整除时不该有浪费
    exact = PcmLease(np.ones(CHUNK * 3, dtype=np.int16))
    check("长度整除时 dropped_tail = 0", exact.dropped_tail == 0)


# ── 4. ★ EOF 必须是异常，不能是 None ────────────────────────────

def test_eof_is_exception():
    section("4. ★ EOF 为什么必须是异常")

    lease = PcmLease(np.zeros(CHUNK, dtype=np.int16))
    lease.read_chunk()
    try:
        lease.read_chunk()
        ok = False
    except SourceExhausted:
        ok = True
    check("读到末尾抛 SourceExhausted", ok)

    # ★ 这条是"为什么不能返回 None"的证据：_drain 对 None 的处理是 continue
    src = (PROJECT_ROOT / "src/audio/capture.py").read_text(encoding="utf-8")
    check("★ _drain 里 None 的语义确实是 continue（所以 EOF 不能返回 None）",
          "if pcm is None:" in src and "continue" in src,
          "若这条不成立，那 'EOF 必须抛异常' 的理由就变了，得重新想")
    check("  └ 而 SourceExhausted 被单独捕获并 return（正常收尾）",
          "except SourceExhausted:" in src)

    check("PcmLease.read_chunk **不会**返回 None",
          "return None" not in
          __import__("inspect").getsource(PcmLease.read_chunk))


# ── 5. PcmLease 的时长与进度 ────────────────────────────────────

def test_lease_progress():
    section("5. 进度是**音频位置**，不是墙上时间")

    pcm = np.zeros(SAMPLE_RATE * 2, dtype=np.int16)      # 2 秒
    lease = PcmLease(pcm)
    check("duration_seconds 对", abs(lease.duration_seconds - 2.0) < 1e-6)
    check("起始位置是 0", lease.position_seconds() == 0.0)

    for _ in range(CHUNK * 10 // CHUNK):
        lease.read_chunk()
    want = (10 * CHUNK) / SAMPLE_RATE
    check("读了 10 帧后位置是 10×32ms = 0.32s",
          abs(lease.position_seconds() - want) < 1e-9,
          f"实际 {lease.position_seconds():.4f}")

    lease.close()
    check("close() 不改位置（进度条不该在关闭瞬间跳到 100%）",
          abs(lease.position_seconds() - want) < 1e-9,
          f"实际 {lease.position_seconds():.4f}")

    capped = PcmLease(pcm, max_samples=SAMPLE_RATE)
    check("max_samples 从源头截断（后面的段根本不会产生）",
          capped.duration_seconds == 1.0)


# ── 6. 解码：真 wav 往返必须逐点相同 ────────────────────────────

def make_wav(pcm, rate=SAMPLE_RATE, channels=1):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.asarray(pcm, dtype="<i2").tobytes())
    return buf.getvalue()


def test_decode_wav():
    section("6. 解码 wav —— 往返必须逐点相同")

    pcm = (np.sin(np.arange(SAMPLE_RATE) / 12.0) * 9000).astype(np.int16)
    got = decode_to_pcm16(make_wav(pcm))
    check("采样点数相同", len(got) == len(pcm), f"{len(got)} vs {len(pcm)}")
    check("★ 逐点相同（这一步没有引入任何损失）",
          len(got) == len(pcm) and bool((got == pcm).all()))
    check("dtype 是 int16", got.dtype == np.int16)

    got48 = decode_to_pcm16(make_wav(
        np.repeat(pcm, 3).astype(np.int16), rate=SAMPLE_RATE * 3))
    check("重采样到 16k：源 48k 的 3 秒 → 目标 1 秒",
          abs(len(got48) / SAMPLE_RATE - 1.0) < 0.05,
          f"实际 {len(got48)/SAMPLE_RATE:.3f}s")

    # 立体声必须下混成单声道
    stereo = np.repeat(pcm, 2)
    got_st = decode_to_pcm16(make_wav(stereo, channels=2))
    check("立体声下混成单声道（不是把两个声道当两倍时长）",
          abs(len(got_st) / SAMPLE_RATE - 1.0) < 0.05,
          f"实际 {len(got_st)/SAMPLE_RATE:.3f}s")


# ── 7. 解码的错误路径 ──────────────────────────────────────────

def test_decode_errors():
    section("7. 解码的错误路径 —— 每种都要说清是什么问题")

    cases = [
        ("空文件", b"", "空"),
        ("不是音频", b"hello world, this is not audio at all", "能解码"),
        ("截断的 wav 头", b"RIFF\x00\x00\x00\x00WAVE", "能解码"),
    ]
    for label, blob, want in cases:
        try:
            decode_to_pcm16(blob)
            ok, why = False, "没有抛错"
        except ValueError as e:
            ok, why = want in str(e), f"抛了 ValueError 但文案里没有「{want}」：{e}"
        except Exception as e:                          # noqa: BLE001
            ok, why = False, f"抛的是 {type(e).__name__}，不是 ValueError"
        check(f"{label} → ValueError（文案说清是什么问题）", ok, why)

    check("超长音频的上限存在且合理",
          300 <= MAX_AUDIO_SECONDS <= 7200, f"实际 {MAX_AUDIO_SECONDS}s")
    note(f"上限 {MAX_AUDIO_SECONDS/60:.0f} 分钟 ≈ "
         f"{MAX_AUDIO_SECONDS*SAMPLE_RATE*2/1024/1024:.0f}MB（防一次吃光内存）")


# ── 8. ★ 文件场景没有墙上时间超时 ───────────────────────────────

def test_no_wallclock_for_files():
    section("8. ★ 文件不吃墙上时间的 timeout")

    import inspect
    sig = inspect.signature(segment_all)
    check("segment_all 没有 timeout 参数（墙上时间对文件没有意义）",
          "timeout" not in sig.parameters, f"参数：{list(sig.parameters)}")
    check("  └ 它的 max_seconds 语义是**音频时长**（在 lease 上截断）",
          "max_samples" in inspect.getsource(segment_all))

    src = inspect.getsource(_drain)
    check("_drain 的 timeout 默认是 None（不设限）",
          "timeout=None" in inspect.signature(_drain).__str__())

    # 实证：一段比 capture_segment 默认 20 秒 timeout 长得多的音频，
    # 用 segment_all 处理**不能**被拦腰截断
    long_script = [(10, "silence")] + [
        (32, "speech") if i % 2 == 0 else (24, "silence") for i in range(8)
    ] + [(32, "speech")]
    pcm = build_pcm(long_script)
    note(f"构造了 {len(pcm)/SAMPLE_RATE:.1f}s 的音频（远超 20s 的墙上默认值）")
    segs = segment_all(pcm, LoudnessVad(), Segmenter())
    check("★ 长音频被完整切完（没有被 20 秒的墙上超时截断）",
          len(segs) == 5, f"实际 {len(segs)} 段")
    check("  └ 最后一段仍然被 flush 收出来了",
          segs and segs[-1].reason == "eof")


# ── 9. 结构：逐帧循环只有一份 ───────────────────────────────────

def test_single_loop():
    section("9. 结构 —— 逐帧循环只有一份")

    src = (PROJECT_ROOT / "src/audio/capture.py").read_text(encoding="utf-8")
    # ★ 用 AST 数**函数定义**，不用子串数。
    #   子串会被自己的注释/文档字符串命中 —— 本项目已经栽过一次
    #   （"第一版用子串匹配，结果匹配到了我自己注释里的那句话"）。
    #   这里当场又栽了一次：capture.py 的模块文档里就写着
    #   `def capture_segment(` 这个字符串，子串口径会数成 2。
    import ast
    defs = [n.name for n in ast.parse(src).body
            if isinstance(n, ast.FunctionDef)]
    check("★ 只有一个 capture_segment 定义（AST 口径，不是子串）",
          defs.count("capture_segment") == 1, f"实际定义：{defs}")
    check("  └ 公开入口就这两个（_drain 是私有的）",
          set(defs) == {"capture_segment", "_drain", "segment_all",
                        "segment_progress_line"},
          f"实际：{defs}")
    check("★ vad.probability 在 capture.py 里只出现一次（只有 _drain 调它）",
          src.count("vad.probability(") == 1,
          f"实际 {src.count('vad.probability(')} 次 —— "
          f"第二处就是第二份逐帧循环")
    check("segment_all 与 capture_segment 都走 _drain",
          src.count("_drain(") == 3,     # def + 两处调用
          f"实际出现 {src.count('_drain(')} 次")
    check("capture_segment 仍然是「取第一个就返回」",
          "for seg in _drain(" in src and "return seg" in src)


# ── 10. 真 VAD + 真语音：最后一句不会丢 ─────────────────────────

def test_real_vad_end_to_end():
    section("10. 真 silero + 真语音（第 1 节的结论在真实模型上也成立吗）")

    try:
        from _tts import synth
    except ImportError as e:                            # noqa: BLE001
        skip("真语音端到端", f"拿不到 _tts 夹具：{e}")
        return
    try:
        from src.audio.vad import SileroVad
    except Exception as e:                              # noqa: BLE001
        skip("真语音端到端", f"silero 不可用：{e}")
        return

    clips = []
    for i, text in enumerate(["今天天气不错。", "我准备出门走走。",
                              "顺便去趟超市买点东西。"]):
        pcm, why = synth(text=text, name=f"pma_src_test_{i}.wav")
        if pcm is None:
            skip("真语音端到端", f"合成失败：{why}")
            return
        clips.append(pcm)

    note("合成音比真人干净，所以这里的结论是**下界**（同 test_voiceprint 的口径）")

    # ★ 必须把最后一片的拖尾静音削掉，否则素材不构成"说完就停"这个场景：
    #   SAPI 合成的 wav 自带一段尾部静音，最后一段会**自然收尾** ——
    #   于是带不带 flush 结果一样，这一节就什么都证明不了。
    #   （第一版就是这么写的，跑出来 3 vs 3，于是这条断言没有牙齿。）
    last = clips[2]
    loud = np.nonzero(np.abs(last) > 200)[0]
    check("合成的最后一片里确实找得到有声样本（削尾的前提）",
          len(loud) > 0)
    trimmed = last[:int(loud[-1]) + 1] if len(loud) else last
    note(f"最后一片削尾：{len(last)/SAMPLE_RATE:.2f}s → "
         f"{len(trimmed)/SAMPLE_RATE:.2f}s（切在最后一个有声样本上）")

    gap = np.zeros(int(0.9 * SAMPLE_RATE), dtype=np.int16)   # > 700ms，会收段
    real = np.concatenate([clips[0], gap, clips[1], gap, trimmed])

    with_flush = segment_all(real, SileroVad(), Segmenter())
    s = Segmenter()
    v = SileroVad()
    s.reset()
    v.reset()
    no_flush = list(_drain(PcmLease(real), v, s))

    note(f"带 flush {len(with_flush)} 段 / 不带 {len(no_flush)} 段")
    check("★ 真实模型上也是：不带 flush 会少一段（最后那句被丢掉）",
          len(with_flush) == len(no_flush) + 1,
          f"{len(with_flush)} vs {len(no_flush)} —— 若相等，说明这段素材"
          f"没触发这条路径，本节不构成证据")
    check("  └ 且丢掉的那段有实质内容（不是 0.3 秒的碎片）",
          with_flush and with_flush[-1].speech_seconds > 0.4,
          f"最后一段净语音 "
          f"{with_flush[-1].speech_seconds if with_flush else 0:.2f}s")
    check("  └ 带 flush 时最后一段一直伸到音频末尾（就是被削掉的那句）",
          with_flush and
          with_flush[-1].start_sample + len(with_flush[-1].pcm)
          >= len(real) - SAMPLE_RATE * 0.1,
          "最后一段没有触到末尾 —— 说明它其实是前面某一句")

    check("★ 声纹硬约束仍然成立：speech_pcm() 短于整段 pcm",
          all(len(sg.speech_pcm()) < len(sg.pcm) for sg in with_flush),
          "净语音比整段还长 = 说明 speech_spans 算错了")


def main():
    for fn in (test_flush_teeth, test_degenerate_audio, test_frame_alignment,
               test_eof_is_exception, test_lease_progress, test_decode_wav,
               test_decode_errors, test_no_wallclock_for_files,
               test_single_loop, test_real_vad_end_to_end):
        fn()

    total = len(_results)
    passed = sum(_results)
    print(f"\n{'═' * 56}")
    print(f"音频源：{passed}/{total} 通过")
    if passed != total:
        print(f"★ {total - passed} 条失败")
    print(f"{'═' * 56}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
