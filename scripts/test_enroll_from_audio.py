"""从音频文件录声纹 —— 「人不在场也能录」这条路

不做的事先说清楚：这里**不验声纹准不准**（那是 `diag_voiceprint.py` 的事，
而且只有真人录音能回答）。这里验的是**记账**：

    一遍（take）到底是什么？单遍怎么标？坏文件会不会被静默吞掉？

## ★★ 决策 1 是这一节的全部理由

用户拍板：**一遍 = 一个音频文件**，不是文件里的一个段。

反过来的写法（按合格段数分遍）看起来更"充分"—— 一个文件里有 3 段就记 3 遍 ——
但它把同一段录音自动切成三份当三遍，于是**一致性闸门变成自证**：
拿自己证明自己对，三遍"完全一致"，高置信度入库。
而那是当初列给用户、并注明「不推荐」的那个选项。

所以第 3 节用**真 silero + 真语音**把这件事钉死：一个文件里念 3 句，
`n_segments == 3` 但 `takes` 长度为 1。**少了任何一条，这段素材就不构成证据**
（段数要是 1，那"没有按段分遍"这件事根本没被试过）。

## 交互式那条路（第 8、9 节）：预览 → 用户点选 → 入库

`preview_audio` 把上传的音频切成一段一行摆出来（**带转写文字**，让人认得出
是谁在说话），用户点哪几段就录哪几段。三条不显然的规矩在这里被钉住：

1. **只有选得动的段送 Whisper**（第 8 节用"桩 ASR 记下收到几段"来验）——
   不是省时间，是防幻觉：0.3 秒的素材上 Whisper 会凭空编话，
   而那句话会原样显示在用户眼前。
2. **一遍 = 一个文件，点选这条路上也成立**（第 9 节）。同一场录音里点 3 段
   仍然是 **1 遍 → 低置信度**，不是 3 遍高置信度 —— 同一场录音的几段天生
   就一致，拿它当"互相印证"是自证。
3. **嵌入不出进程**：`preview_for_ui()` 给浏览器的那一份没有 `vector`，
   而且**不就地改**缓存（就地改的后果是"用户点了，程序说这一段没算出声纹"）。

## 反向验证过的破坏（`scripts/_breakrun.py` 逐条跑过）

| 破坏 | 红在哪 |
|---|---|
| 预览把每一段都送 Whisper | 第 8 节"只送了 1 段"（5 条） |
| 按**段**分遍（同一场录音 3 段 = 3 遍） | 第 9 节 take 数 / 低置信度（8 条） |
| `preview_for_ui` 就地 `pop` 掉 vector | 第 8d 节"原来的结果没被改动" |
| 预览行的键改回 `embedding` | 第 8 节"选得动的段带嵌入向量" |
| 截断了不报（报成"一共就这么多段"） | 第 8b 节"断话说出来了" |

★ 最后那条（键名岔开）**不是想出来的**，是第 9e 节"真预览 → 真入库"逼出来的：
它当时报的是「你点的 1 段全都用不了」，而每一行明明都带着嵌入 ——
两个名字一个 `embedding` 一个 `vector`，中间谁也不报错。

★ 还有一条**元教训**：上面第 3、4 条破坏第一次跑时是**抛 KeyError** 而不是
报 ✗ —— 因为断言和它的 detail 里都直接写了 `row["vector"]`。
异常让这一节后面的断言一行都不跑，红的位置指不到真正的原因。
现在断言取嵌入一律用 `.get()`。

## 别的东西都由 Phase 2 管了

解码对不对、EOF 收尾、flush 有没有被调 —— `test_audio_source.py` 48 项。
这里只从"手上有了 PCM"往下走，不重铺那条链。
"""

import ast
import contextlib
import io
import sys
import wave
from pathlib import Path

import numpy as np

import _console  # noqa: F401  (Windows 控制台 UTF-8)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.audio.segmenter import CHUNK, SAMPLE_RATE, Segment, Segmenter  # noqa: E402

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


# ── 夹具 ────────────────────────────────────────────────────

class LoudnessVad:
    """桩 VAD：响 = 人声，静 = 不是。确定性，不依赖模型。

    用桩而不是真 silero 的理由和 `test_audio_source.py` 里那条一样：
    要验的是**记账**（几遍、几段、谁被拒了），不是 VAD 准不准。
    真模型会让"3 段"这个断言带上模型精度的噪声，噪声一进来断言就得放宽，
    放宽之后它就不再有牙齿。真模型在第 3 节。
    """

    def __init__(self, loud_floor=1000):
        self.loud_floor = loud_floor

    def reset(self):
        pass

    def probability(self, pcm):
        return 0.9 if float(np.abs(pcm).mean()) > self.loud_floor else 0.05


def build_pcm(script, loud_amp=8000):
    """按 `[(帧数, 'silence'|'speech'), ...]` 造 PCM（帧 = 512 点 = 32ms）"""
    parts = []
    for n_frames, kind in script:
        n = n_frames * CHUNK
        if kind == "silence":
            parts.append(np.zeros(n, dtype=np.int16))
        else:
            parts.append(np.full(n, loud_amp, dtype=np.int16))
    return np.concatenate(parts)


def make_wav_bytes(pcm, rate=SAMPLE_RATE):
    """把 PCM 装成一个**真的 wav 文件字节**（走真实解码路径，不做近路）"""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.astype("<i2").tobytes())
    return buf.getvalue()


def unit(angle):
    v = np.zeros(3, dtype=np.float32)
    v[0], v[1] = np.cos(angle), np.sin(angle)
    return v


class FakeEmbedder:
    """脚本化吐向量 + 照真 embedder 的样子做净语音闸门。

    不照做净语音闸门的话，"这一段太短"那条路径在这里根本走不到，
    而那正是 `_gate` 抽出来之后最需要被覆盖的分支之一。
    """

    def __init__(self, angles):
        self.model_name = "fake-voiceprint.onnx"
        self._v = [unit(a) for a in angles]
        self._i = 0

    def embed_segment(self, segment, min_seconds=None):
        need = 0.6 if min_seconds is None else float(min_seconds)
        secs = segment.speech_seconds
        if secs < need:
            return {"ok": False, "reason": "too_short", "vector": None,
                    "speech_seconds": secs, "min_seconds": need}
        v = self._v[self._i % len(self._v)]
        self._i += 1
        return {"ok": True, "reason": "", "vector": v,
                "speech_seconds": secs, "min_seconds": need}


class StubVadRecorder:
    """`TakeRecorder`，只把 VAD 换成桩（其余原样继承）

    ★ 用具名子类而不是"改一个参数"：这里要证明的是
      `enroll_from_audio` **碰不到麦克风**，所以只允许换掉 VAD 这一个
      算法件，设备那一侧完全不插手（`lease` 传进去的就是 None）。
    """

    def __init__(self, lease, embedder=None, vad=None, segmenter=None):
        self._inner = _RealRecorder(lease, embedder=embedder,
                                    vad=LoudnessVad(),
                                    segmenter=segmenter or Segmenter())

    def __getattr__(self, name):
        return getattr(self._inner, name)


import src.audio.enroll as enroll_mod  # noqa: E402
from src.audio.enroll import TakeRecorder as _RealRecorder  # noqa: E402

#: 三句「说话 + 静音」—— 中间 24 帧（0.77s）静音 > 700ms 判据，会收段；
#: **最后一句之后没有静音**，正是"说完就停"的录音。
#:
#: ★ 三句**故意不等长**（24 / 48 / 24 帧）：等长的话"选了最长的那一段"
#:   和"选了第一段/最后一段"分不出来，那条断言就恒真。
#:   实测等长时 `picked` 会落在最后一段上（EOF 收尾的那段多算一块
#:   512 点，于是它天然长一点点）—— 一条看起来通过、其实什么都没测的断言。
ONE_FILE_THREE_SEGS = [
    (16, "silence"),
    (24, "speech"),        # 第 1 句，0.77s
    (24, "silence"),       # 0.77s > 700ms，收段
    (48, "speech"),        # 第 2 句 —— **明显最长**，应当被选中
    (24, "silence"),
    (24, "speech"),        # 第 3 句，然后音频就结束了
]

#: 单句 —— 一个文件正好一段
ONE_FILE_ONE_SEG = [
    (16, "silence"),
    (48, "speech"),
    (8, "silence"),        # 0.26s，**不够收段**，靠 flush 收尾
]


def _run(files, angles, *, recorder=None, **kwargs):
    """跑一遍 `enroll_from_audio`，抓住写库调用与日志。

    `recorder` 不传就是真的 `TakeRecorder`（第 3 节要真 silero）。
    """
    from src.memory.store import store as real_store

    written = []
    original = real_store.set_voice_embedding
    real_store.set_voice_embedding = lambda *a, **k: written.append((a, k))
    saved_rec = enroll_mod.TakeRecorder
    if recorder is not None:
        enroll_mod.TakeRecorder = recorder
    logs = []
    try:
        r = enroll_mod.enroll_from_audio(
            files, "测试对象", embedder=FakeEmbedder(angles),
            log=logs.append, **kwargs)
    finally:
        enroll_mod.TakeRecorder = saved_rec
        real_store.set_voice_embedding = original
    return r, written, logs


# ── 1. 一个文件 → 一遍 → 低置信度 ───────────────────────────

def test_single_file_is_low_confidence():
    section("1. 一个文件 → 一遍 → 低置信度（但**要入库**）")
    note("用户拍板：单遍允许，标记低置信度，不得假装等同于录 3 次")

    pcm = build_pcm(ONE_FILE_ONE_SEG)
    files = [("一句话.wav", make_wav_bytes(pcm))]

    r, written, logs = _run(files, [0.1], recorder=StubVadRecorder,
                            min_seconds=0.5, min_ratio=0.0)

    check("单遍**入得了库**（不是拒绝）", r["ok"] is True, r["reason"])
    check("  └ 但带上了 low_confidence 标记", r["low_confidence"] is True)
    check("  └ consistency 是 None（没有第二遍可比，如实报）",
          r["consistency"] is None, f"{r['consistency']}")
    check("  └ takes 只有一项", len(r["takes"]) == 1, f"{r['takes']}")

    check("★ 写库时带了 takes=1（不是靠 consistency is None 反推）",
          written and written[0][1].get("takes") == 1,
          f"实际 kwargs：{written[0][1] if written else None}")
    check("  └ 写库时 consistency 报 None，不编一个数",
          written and written[0][1].get("consistency") is None,
          f"实际 {written[0][1].get('consistency') if written else None}")
    check("  └ 模型名照记（换模型后要靠它认出「这是旧的」）",
          written and written[0][1].get("model") == "fake-voiceprint.onnx",
          f"{written[0][1].get('model') if written else None}")
    check("日志里说了这一遍是哪来的（用户得看得见程序挑了什么）",
          any("一句话.wav" in l for l in logs), f"{logs}")


# ── 2. 三个文件 → 三遍 → 走一致性闸门 ───────────────────────

def test_three_files_go_through_the_gate():
    section("2. 三个文件 → 三遍 → 一致性闸门照常")
    note("夹角 +0.3 / 0 / −0.2，故意不对称 —— 对称的话平均向量会正好落在"
         "中间那一遍上，于是「存的是平均」和「存的是第 2 遍」分不出来")

    pcm = build_pcm(ONE_FILE_ONE_SEG)
    files = [(f"第{i+1}句.wav", make_wav_bytes(pcm)) for i in range(3)]

    r, written, logs = _run(files, [0.3, 0.0, -0.2], recorder=StubVadRecorder,
                            min_seconds=0.5, min_ratio=0.0)

    check("三个文件 → 三遍 → 入库", r["ok"] is True and len(r["takes"]) == 3,
          f"ok={r['ok']} takes={len(r['takes'])}：{r['reason']}")
    check("  └ 不是低置信度", r["low_confidence"] is False)
    check("  └ 一致性 = 两两余弦的**最小值**",
          abs(r["consistency"] - float(np.cos(0.5))) < 0.01,
          f"实际 {r['consistency']}")
    check("★ 写库时 takes=3", written and written[0][1].get("takes") == 3,
          f"{written[0][1].get('takes') if written else None}")

    # ★ 这条是"一遍 = 一个文件"在**计数口径**上的另一半：
    #   三个文件是 3 遍，不管每个文件内部切出了几段
    check("  └ 每个 take 都记着它来自哪个文件",
          [t.get("file") for t in r["takes"]] == ["第1句.wav", "第2句.wav", "第3句.wav"],
          f"{[t.get('file') for t in r['takes']]}")
    check("  └ 每个 take 还记着自己那个文件切出了几段（用户要看得见）",
          all("n_segments" in t and "picked" in t for t in r["takes"]),
          f"{r['takes']}")


# ── 3. ★★ 决策 1 的钉子：一个文件内含 3 段，take 数仍是 1 ───

def test_one_file_many_segments_is_still_one_take():
    section("3. ★★ 一个文件里念了 3 句 —— take 数**仍然是 1**")
    note("这句是用户拍板的：一遍 = 一个音频文件。按段数分遍 = 一致性闸门自证")

    pcm = build_pcm(ONE_FILE_THREE_SEGS)
    files = [("三句话.wav", make_wav_bytes(pcm))]

    r, written, logs = _run(files, [0.1], recorder=StubVadRecorder,
                            min_seconds=0.5, min_ratio=0.0)

    note(f"这个文件切出了 {r['takes'][0]['n_segments'] if r['takes'] else '?'} 段，"
         f"take 数 {len(r['takes'])}")

    # ★ 先证明素材真的有 3 段 —— 段数要是 1，下面那条断言什么都没证明
    check("素材前提：这个文件确实切出了 3 段（否则本节不构成证据）",
          r["takes"] and r["takes"][0]["n_segments"] == 3,
          f"实际 {r['takes'][0]['n_segments'] if r['takes'] else None} 段")
    # ★★ 这条断言必须读**真正入库的那个数**（`written[...]["takes"]`，
    #    它来自 `len(vecs)`），不能只读 `r["takes"]`。
    #
    #    第一版读的是 `len(r["takes"])`（也就是逐条记录 `rows`），
    #    而 `rows` 只是**给人看的副本** —— 把 vecs 按段数翻三倍
    #    （模拟"按段分遍"）时 rows 纹丝不动，于是这条断言照样通过，
    #    真正变红的只有下面那两条。**测展示副本的断言会为错的理由通过。**
    #    这是反向验证（把 vecs 按段数扩展）抓出来的，不是想出来的。
    check("★★ 记进库的 take 数是 1，不是 3（决策 1）",
          written and written[0][1].get("takes") == 1,
          f"实际 {written[0][1].get('takes') if written else None} —— "
          f"按段分遍会让一致性闸门变成自证（拿自己证明自己对）")
    check("  └ 逐条记录与向量**一一对应**（rows 不许比 vecs 多也不许少）",
          written and len(r["takes"]) == written[0][1].get("takes"),
          f"rows {len(r['takes'])} 条 / 入库 takes="
          f"{written[0][1].get('takes') if written else None}")
    check("  └ 因此是低置信度（一段录音切三份不叫「录了三遍」）",
          r["low_confidence"] is True)

    # 用的是"净语音最长的那一段"。素材故意做成 24/48/24 帧，
    # 所以这里能真的验出"它挑的是最长的那一段"而不是"挑第一段/最后一段"
    check("  └ picked 指向的确实是净语音最长的那一段（第 2 段）",
          r["takes"] and r["takes"][0]["picked"] == 1,
          f"picked={r['takes'][0]['picked'] if r['takes'] else None}"
          f"（素材 0.77s / 1.54s / 0.77s，最长的是第 2 段）")

    check("日志把「共几段、用了第几段」报出来了 —— 只报「共 N 段」的话，"
          "用户没法判断程序挑对了人没有",
          any("段" in l and "用了第" in l for l in logs), f"{logs}")


# ── 3b. 同一件事，真 silero + 真语音 ────────────────────────

def test_real_vad_three_utterances():
    section("3b. 真 silero + 真语音：一个文件里念三句（第 3 节的结论在真模型上）")

    try:
        from _tts import synth
    except ImportError as e:                            # noqa: BLE001
        skip("真语音单文件三句", f"拿不到 _tts 夹具：{e}")
        return

    clips = []
    for i, text in enumerate(["今天天气不错。", "我准备出门走走。",
                              "顺便去趟超市买点东西。"]):
        pcm, why = synth(text=text, name=f"pma_enroll_audio_{i}.wav")
        if pcm is None:
            skip("真语音单文件三句", f"合成失败：{why}")
            return
        clips.append(pcm)

    # 削掉最后一片的拖尾静音：不削的话最后一段会**自然收尾**，
    # 于是这个素材不构成"说完就停"，和 Phase 2 里踩过的完全一样
    last = clips[2]
    loud = np.nonzero(np.abs(last) > 200)[0]
    if len(loud):
        clips[2] = last[:int(loud[-1]) + 1]

    gap = np.zeros(int(0.9 * SAMPLE_RATE), dtype=np.int16)
    real = np.concatenate([clips[0], gap, clips[1], gap, clips[2]])
    files = [("真人三句话.wav", make_wav_bytes(real))]

    # **不换 VAD**（`recorder=None`）—— 这一节要的就是真 silero
    r, written, logs = _run(files, [0.1], min_seconds=0.5, min_ratio=0.0)

    n = r["takes"][0]["n_segments"] if r["takes"] else 0
    note(f"真模型下切出 {n} 段，take 数 {len(r['takes'])}")
    check("素材前提：真模型也确实切出了 3 段（否则本节不构成证据）", n == 3,
          f"实际 {n} 段 —— 1 段的话本节什么都没证明")
    check("★★ 真模型上记进库的 take 数也是 1（不是 3）",
          written and written[0][1].get("takes") == 1,
          f"实际 {written[0][1].get('takes') if written else None}")
    check("  └ 逐条记录与向量一一对应（真模型这一路同一份记账）",
          written and len(r["takes"]) == written[0][1].get("takes"),
          f"rows {len(r['takes'])} 条 / 入库 takes="
          f"{written[0][1].get('takes') if written else None}")
    check("  └ 也是低置信度（一个文件不因内含多句而变成三遍）",
          r["low_confidence"] is True)


# ── 4. 坏文件 ──────────────────────────────────────────────

def test_bad_files_are_reported_not_swallowed():
    section("4. 坏文件：报出来，**但不拖垮其余文件**")

    good_a = make_wav_bytes(build_pcm(ONE_FILE_ONE_SEG))
    good_b = make_wav_bytes(build_pcm(ONE_FILE_ONE_SEG))

    files = [
        ("坏文件.mp3", b"\x00\x01\x02not audio at all"),
        ("好文件1.wav", good_a),
        ("空文件.wav", b""),
        ("好文件2.wav", good_b),
    ]
    r, written, logs = _run(files, [0.3, -0.1], recorder=StubVadRecorder,
                            min_seconds=0.5, min_ratio=0.0)

    check("两个好文件照常成两遍（坏文件不拖垮整批）",
          r["ok"] is True and len(r["takes"]) == 2,
          f"ok={r['ok']} takes={len(r['takes'])}：{r['reason']}")
    check("★ 两个坏文件都**报了出来**，不是静默跳过",
          {x["file"] for x in r["rejected"]} == {"坏文件.mp3", "空文件.wav"},
          f"实际 {r['rejected']}")
    check("  └ 每个都给了一句给人看的原因（不是错误码）",
          all(len(x["reason"]) > 6 for x in r["rejected"]),
          f"{[x['reason'] for x in r['rejected']]}")
    check("  └ 坏文件在日志里也各占一行（用户要看得见是哪几个没成）",
          any("坏文件.mp3" in l for l in logs)
          and any("空文件.wav" in l for l in logs), f"{logs}")
    check("  └ 且它们**没有**变成 take（没混进均值）", len(r["takes"]) == 2)

    # 全是坏文件 → 一遍都采不到，且报的是"文件"那一侧的话
    r2, w2, _ = _run([("坏.mp3", b"nope")], [0.1], recorder=StubVadRecorder)
    check("全是坏文件 → 失败，不写库", r2["ok"] is False and not w2)
    # ★ 结论那句话里必须点名文件。`rejected` 里有文件名是另一回事 ——
    #   用户读的是**结论**那一句，只说"没采到"等于让他自己一个个文件试。
    check("  └ 结论里点名了用不了的文件（只报「没采到」等于让用户自己猜）",
          "坏.mp3" in r2["reason"], f"reason={r2['reason']}")
    check("  └ 结论里给了下一步该看什么，不是一句干结论",
          len(r2["reason"]) > 40, f"reason={r2['reason']}")

    # ★ 「解不开」和「里面没人声」必须是**两句不同的话** ——
    #   两者对用户来说是两件完全不同的事（换个文件 vs 换段录音），
    #   给同一句就等于把原因抹掉了。
    silent = build_pcm([(64, "silence")])
    r3, _, _ = _run([("静音.wav", make_wav_bytes(silent))], [0.1],
                    recorder=StubVadRecorder, min_seconds=0.5, min_ratio=0.0)
    check("★ 「解不开」与「里面没人声」报的是两句不同的话",
          r2["rejected"][0]["reason"] != r3["rejected"][0]["reason"]
          and "解码" in r2["rejected"][0]["reason"]
          and "人声" in r3["rejected"][0]["reason"],
          f"解不开：{r2['rejected'][0]['reason']}｜"
          f"没人声：{r3['rejected'][0]['reason']}")


def test_no_speech_is_rejected():
    section("4b. 文件能解码但里面没人说话")

    silence = build_pcm([(64, "silence")])
    r, written, logs = _run([("纯静音.wav", make_wav_bytes(silence))], [0.1],
                            recorder=StubVadRecorder,
                            min_seconds=0.5, min_ratio=0.0)
    check("纯静音 → 拒绝且不写库", r["ok"] is False and not written, r["reason"])
    check("  └ 报的是「没切出人声」，不是解码错误",
          "人声" in r["rejected"][0]["reason"], f"{r['rejected']}")

    # 有声音但**不够长**（净语音 < min_seconds）→ 走的是另一条闸门。
    # ★ 16 帧 = 0.51s：**必须长过切段器自己的 350ms 净语音下限**，
    #   否则那一段会被 Segmenter 直接丢掉，根本到不了 `_gate`，
    #   于是这条断言测的是"没切出人声"而不是"净语音不够"
    #   （第一版用 10 帧 = 0.32s，就是这么跑到错的那条分支上的）。
    short = build_pcm([(16, "silence"), (16, "speech"), (64, "silence")])
    r2, w2, _ = _run([("哼了一声.wav", make_wav_bytes(short))], [0.1],
                     recorder=StubVadRecorder, min_seconds=1.5, min_ratio=0.0)
    check("够响但太短 → 拒绝（走的是净语音下限那条闸门）",
          r2["ok"] is False and not w2, r2["reason"])
    check("  └ 原因里报了实际净语音秒数与要求值（不是笼统的「没听到人声」）",
          "净语音只有" in r2["rejected"][0]["reason"]
          and "1.5" in r2["rejected"][0]["reason"],
          f"{r2['rejected'][0]['reason']}")


# ── 5. 一致性闸门仍然拒绝"混进来的别人" ─────────────────────

def test_inconsistent_group_is_still_refused():
    section("5. 三遍里混进一个别人 → 一致性闸门照旧拒绝")

    pcm = build_pcm(ONE_FILE_ONE_SEG)
    files = [("甲.wav", make_wav_bytes(pcm)),
             ("乙.wav", make_wav_bytes(pcm)),
             ("其实是另一个人.wav", make_wav_bytes(pcm))]

    # ★ 角度是**算出来的，不是挑的**：要让"取最小值"这条规矩真的有牙齿，
    #   必须选一个"取平均就会放行"的角度 —— 否则两种算法都拒绝，
    #   这条断言证明不了最小值比平均好。
    #
    #   三个向量夹角 0 / 0 / θ 时：三对余弦是 cos(0)=1、cos(θ)、cos(θ)，
    #   于是 min = cos θ，mean = (1 + 2cos θ)/3。
    #   要求 min < 0.60 <= mean  →  0.40 <= cos θ < 0.60  →  θ ∈ (0.927, 1.159)。
    #   取 θ = 1.0：cos = 0.5403（拦住），mean = 0.6936（会放行）。
    #   （第一版挑了 θ=1.6：两个数都低于阈值，于是"平均值会放行"是假的，
    #     断言恒不成立 —— 而它看起来只是在测一个结论。）
    theta = 1.0
    avg = float(np.mean([np.cos(0.0), np.cos(theta), np.cos(theta)]))

    r, written, logs = _run(files, [0.1, 0.1, 0.1 + theta],
                            recorder=StubVadRecorder,
                            min_seconds=0.5, min_ratio=0.0)
    check("★ 不一致 → **没有入库**", r["ok"] is False and not written,
          f"ok={r['ok']}，写入 {len(written)} 次")
    check("  └ 报出了一致性实际值与要求值",
          r["consistency"] is not None and f"{r['consistency']:.2f}" in r["reason"],
          f"consistency={r['consistency']} reason={r['reason']}")
    check("★★ 因为取的是**最小值**：这一组里最小值 "
          f"{float(np.cos(theta)):.2f} 拦住了，而取平均是 {avg:.2f}（会放行）",
          r["consistency"] < 0.6 <= avg,
          f"最小 {r['consistency']:.2f} / 平均 {avg:.2f} —— "
          f"两个数要是都低于 0.6，这条断言就没在区分两种算法")


# ── 6. allow_single=False（麦克风那条路的规矩） ──────────────

def test_mic_path_still_refuses_single():
    section("6. `allow_single=False` —— 麦克风那条路不允许单遍")
    note("人就在跟前，重录一遍几乎不费事；而单遍声纹是"
         "「以后每次唤醒都安静地把人拒掉」那种东西")

    pcm = build_pcm(ONE_FILE_ONE_SEG)
    files = [("只有一遍.wav", make_wav_bytes(pcm))]
    r, written, _ = _run(files, [0.1], recorder=StubVadRecorder,
                         allow_single=False, min_seconds=0.5, min_ratio=0.0)

    check("单遍被拒", r["ok"] is False and not written, r["reason"])
    check("  └ 原因是「至少要 2 遍」，与麦克风那条路同一句话",
          "至少要 2 遍" in r["reason"], f"{r['reason']}")
    check("  └ low_confidence 是 False（「被拒」和「低置信度」是两件事）",
          r["low_confidence"] is False)


# ── 8. 预览：一段一行，只转写**选得动**的段 ──────────────────

class FakeAsr:
    """桩转写。**记下每一段被送进来的长度** —— 这是第 8 节的核心证据。

    「转写只发生在选得动的那几段上」这条规矩，跑起来的样子就是
    "短段根本没进过这里"。不记的话只能断言"文字是空的"，
    而那和"送了但没吐出字"长得一模一样。
    """

    def __init__(self, texts=("今天天气不错", "我准备出门走走")):
        self.texts = list(texts)
        self.seen = []

    def default_prompt(self):
        return "以下是普通话的句子。"

    def transcribe(self, pcm, *, prompt=None):
        self.seen.append({"samples": len(pcm), "prompt": prompt})
        i = len(self.seen) - 1
        text = self.texts[i] if i < len(self.texts) else ""
        return {"ok": bool(text), "text": text,
                "reason": "" if text else "filtered",
                "seconds": 0.1, "rtf": 0.1, "kept": [], "dropped": []}


def _preview(files, angles, *, asr=None, **kwargs):
    """跑一遍 `preview_audio`（VAD 换成桩），返回 `(结果, 日志, asr)`

    ★ `asr` 给回调用方：第 8 节要问它"到底转写了哪几段"。
    """
    a = asr or FakeAsr()
    saved = enroll_mod.TakeRecorder
    enroll_mod.TakeRecorder = StubVadRecorder
    logs = []
    try:
        r = enroll_mod.preview_audio(files, embedder=FakeEmbedder(angles),
                                     asr=a, log=logs.append, **kwargs)
    finally:
        enroll_mod.TakeRecorder = saved
    return r, logs, a


def test_preview_lists_every_segment():
    section("8. 预览：一个文件里每段都列出来，但只有选得动的段送 Whisper")

    files = [("三个人说话的录音.wav",
              make_wav_bytes(build_pcm(ONE_FILE_THREE_SEGS)))]
    res, logs, asr = _preview(files, [0.1, 0.2, 0.3])
    f = res["files"][0]
    rows = f["segments"]

    check("★ 3 段**全都列出来**（自动挑段那条路只看得见 1 段）",
          len(rows) == 3 and f["n_segments"] == 3, f"实际 {len(rows)} 行")
    check("  └ 没有截断标记", f["truncated"] is False)
    check("  └ 三个段号是 0/1/2",
          [r["index"] for r in rows] == [0, 1, 2])

    # ONE_FILE_THREE_SEGS 的三段净语音实测是 0.77 / 1.54 / 0.80 秒 ——
    # 只有中间那段过得了 1.5 秒那道闸门。这个"只有 1 段选得动"不是编的，
    # 是 segneter 真跑出来的（夹具的注释里写了为什么三段故意不等长）
    pickable = [r for r in rows if r["ok"]]
    blocked = [r for r in rows if not r["ok"]]
    check("★ 只有 1 段选得动，另外 2 段列出来但点不动",
          len(pickable) == 1 and len(blocked) == 2,
          f"可选的 {len(pickable)} 段 / 不可选 {len(blocked)} 段")

    check("★ 点不动的那两段**说得出为什么**（不是空白行）",
          all(r["reason"] for r in blocked),
          f"{[r['reason'] for r in blocked]}")

    # ★★ 这一节真正要钉住的那条
    check("★★ 送进 Whisper 的**只有选得动的那一段**（不是 3 段）",
          len(asr.seen) == 1,
          f"实际送了 {len(asr.seen)} 段 —— "
          f"0.3 秒的素材上 Whisper 会凭空编话，而那句话会显示在用户眼前")
    # 段里没有 `duration` 字段（那是给 Whisper 的整段长度，界面不需要），
    # 用 净语音 / 占比 反推 —— 两个数都是四舍五入过的，所以比的是 0.05 秒内，
    # 而三段时长实测差 0.5 秒以上，这个容差足以把它和另外两段分开
    durations = [r["speech_seconds"] / r["speech_ratio"] for r in rows]
    others = [d for r, d in zip(rows, durations) if not r["ok"]]
    got = asr.seen[0]["samples"] / SAMPLE_RATE
    check("  └ 而且送的确实是**那一段**（时长对得上，不是另外两段）",
          abs(got - durations[rows.index(pickable[0])]) < 0.05
          and all(abs(got - o) > 0.3 for o in others),
          f"送了 {got:.3f}s，三段分别是 {[round(d, 3) for d in durations]}")

    check("  └ 提示词是默认那句（不是 None，None 会输出繁体）",
          asr.seen[0]["prompt"] == FakeAsr().default_prompt(),
          f"实际 {asr.seen[0]['prompt']!r}")

    check("选得动的段有文字", pickable[0]["text"] == "今天天气不错")
    check("★ 点不动的段**没有文字**（一个字都没有，不是「没转写出来」）",
          all(r["text"] == "" for r in blocked))

    # ★ 取嵌入一律用 `.get()`：键名被改掉时（真的发生过，见第 9e 节）
    #   这几条要报 **✗**，而不是抛 KeyError —— 抛异常的话这一节后面的
    #   断言一行都不跑，红的位置就指不到真正的原因了。
    check("选得动的段带嵌入向量", pickable[0].get("vector") is not None)
    check("点不动的段没有嵌入（闸门在第一关就拒了）",
          all(r.get("vector") is None for r in blocked))
    check("  └ 嵌入就是那一段算出来的那个（角度 0.1，即第一次成功嵌入）",
          np.allclose(pickable[0].get("vector"), unit(0.1)),
          f"实际 {pickable[0].get('vector')}")

    check("模型名带回来了（入库时要用）",
          res["model"] == "fake-voiceprint.onnx", res["model"])
    check("整体是 ok 的", res["ok"] is True)

    # ★ 行里**不能有音频**。用**精确键集合**断言，不用"没有 pcm 这个键" ——
    #   后者在键名换一个字母（audio / samples / frames）之后照样通过。
    check("★ 每一行的键恰好是这些（多一个键就要问它是不是藏了音频）",
          set(pickable[0]) == {"index", "text", "note", "speech_seconds",
                               "speech_ratio", "quality", "ok", "reason",
                               "vector"},
          f"实际 {sorted(pickable[0])}")


def test_preview_truncates_and_reports():
    section("8b. 段太多时截断，而且**说出来**")

    files = [("一长段.wav", make_wav_bytes(build_pcm(ONE_FILE_THREE_SEGS)))]
    res, logs, asr = _preview(files, [0.1, 0.2], max_segments=2)
    f = res["files"][0]

    check("只列了 2 段", len(f["segments"]) == 2)
    check("★ 但**说了**一共切出几段、被截断了",
          f["n_segments"] == 3 and f["truncated"] is True,
          f"n_segments={f['n_segments']} truncated={f['truncated']}")
    check("  └ 日志里也说出来了", any("只列了前 2 段" in x for x in logs),
          f"{logs}")


def test_preview_bad_files_and_no_speech():
    section("8c. 坏文件 / 没人声：逐文件说原因，不静默跳过")

    files = [
        ("好的.wav", make_wav_bytes(build_pcm(ONE_FILE_ONE_SEG))),
        ("坏的.wav", b"this is definitely not an audio file"),
        ("没人声的.wav", make_wav_bytes(build_pcm([(40, "silence")]))),
    ]
    res, logs, _ = _preview(files, [0.1])

    by = {f["file"]: f for f in res["files"]}
    check("好的那个正常列出",
          by["好的.wav"]["ok"] is True and len(by["好的.wav"]["segments"]) == 1)
    check("★ 坏文件带原因，不是空列表",
          by["坏的.wav"]["ok"] is False and bool(by["坏的.wav"]["reason"]),
          by["坏的.wav"]["reason"])
    check("★ 没人声的文件说的是**没人声**，与「解不开」是两句话",
          by["没人声的.wav"]["ok"] is False
          and by["没人声的.wav"]["reason"] != by["坏的.wav"]["reason"],
          f"{by['没人声的.wav']['reason']} / {by['坏的.wav']['reason']}")
    check("整体仍然 ok（有一个文件能用就算能用）", res["ok"] is True)

    check("★ 三个文件**全废**时整体才是 False",
          _preview([("坏的.wav", b"nope")], [0.1])[0]["ok"] is False)


def test_preview_for_ui_strips_embeddings():
    section("8d. 给浏览器看的那一份：**没有嵌入**，而且不动缓存")

    files = [("a.wav", make_wav_bytes(build_pcm(ONE_FILE_THREE_SEGS)))]
    res, _, _ = _preview(files, [0.1, 0.2, 0.3])
    ui = enroll_mod.preview_for_ui(res)

    rows = ui["files"][0]["segments"]
    check("★ 每一行都没有 `vector`",
          all("vector" not in r for r in rows), f"{sorted(rows[0])}")
    check("  └ 探针：行本身**非空**（空字典里当然也没有 vector）",
          len(rows[0]) >= 5, f"{sorted(rows[0])}")
    check("  └ 该留的都留着（文字 / 秒数 / 能不能选 / 原因）",
          set(rows[0]) == {"index", "text", "note", "speech_seconds",
                           "speech_ratio", "quality", "ok", "reason"},
          f"实际 {sorted(rows[0])}")

    # ★ 这是"就地 del"会踩到的那个坑：两份共用同一批字典对象，
    #   删一份等于删两份 —— 用户点选时拿到 None，而那长得像"他没选对"
    check("★★ 原来的结果**没被改动**（缓存里的嵌入还在，否则点选会拿到 None）",
          res["files"][0]["segments"][1].get("vector") is not None,
          "preview_for_ui 就地改了缓存里那一份")
    check("  └ 连行对象都不是同一个（是新建的）",
          ui["files"][0]["segments"][1] is not res["files"][0]["segments"][1])
    check("文件级字段原样带过来",
          ui["files"][0]["n_segments"] == 3 and ui["files"][0]["truncated"] is False)
    check("模型名也带（界面要显示它是哪个模型算的）",
          ui["model"] == res["model"])


# ── 9. 点选入库：一遍 = **一个文件**（决策 1 也守这条） ──────

def _picked_rows(fname, idxs, angles, **over):
    """造几行"用户在预览里点的段"。默认全部可选、全部合格。"""
    rows = []
    for i, a in zip(idxs, angles):
        row = {"file": fname, "index": i, "vector": unit(a),
               "speech_seconds": 2.0, "speech_ratio": 0.9, "quality": 0.5,
               "ok": True, "reason": "", "text": f"第{i}句"}
        row.update(over)
        rows.append(row)
    return rows


def _picked_run(picked, angles=None, **kwargs):
    """跑一遍 `enroll_from_picked`，抓住写库调用"""
    from src.memory.store import store as real_store

    written = []
    original = real_store.set_voice_embedding
    real_store.set_voice_embedding = lambda *a, **k: written.append((a, k))
    logs = []
    try:
        r = enroll_mod.enroll_from_picked(picked, "测试对象",
                                          model="fake-voiceprint.onnx",
                                          log=logs.append, **kwargs)
    finally:
        real_store.set_voice_embedding = original
    return r, written, logs


def test_picked_one_file_is_one_take():
    section("9. ★★ 一个文件里点 3 段 = **1 遍**（不是 3 遍）")
    note("同一场录音里的 3 段共用一支麦克风、一个距离、一个时刻的嗓子 ——"
         "它们之间的一致性天生就高。拿它当「三遍互相印证」算出来的高置信度"
         "是**自证**，正是用户明确拒绝的那一支")

    picked = _picked_rows("一场录音.wav", [0, 1, 2], [0.1, 0.11, 0.12])
    r, written, _ = _picked_run(picked)

    check("★ 存进去了", r["ok"] is True and len(written) == 1, r.get("reason"))
    check("★★ take 数是 **1**（按文件去重，不按段数）",
          r["takes"] and len(r["takes"]) == 1,
          f"实际 {len(r['takes'] or [])} 遍")
    check("  └ 库里的 `voice_takes` 也是 1", written[0][1]["takes"] == 1,
          f"{written[0][1]}")
    check("★★ `consistency` 是 None（没有第二遍可比就是没有，不编一个数）",
          r["consistency"] is None and written[0][1]["consistency"] is None)
    check("★★ 标成低置信度", r["low_confidence"] is True)
    check("  └ 那一遍记着它是几段合成的（用户要看得见）",
          r["takes"][0]["n_segments"] == 3 and r["takes"][0]["segments"] == [0, 1, 2],
          f"{r['takes'][0]}")
    check("  └ 净语音秒数是**相加**的（这一段素材一共多少语音）",
          r["takes"][0]["speech_seconds"] == 6.0, f"{r['takes'][0]}")
    check("  └ 占比取**最差**的那一段（平均会把其中一段静音多抹掉）",
          r["takes"][0]["speech_ratio"] == 0.9)

    # 合成的向量是那 3 个的均值 —— 单段时它就该等于那一段本身
    one = _picked_run(_picked_rows("一场录音.wav", [0], [0.1]))[1]
    check("★ 单段时不走平均（就是那一段的向量）",
          np.allclose(one[0][0][1], unit(0.1)), f"{one[0][0][1]}")


def test_picked_across_files_goes_through_the_gate():
    section("9b. 跨文件点选 → 每个文件一遍 → 走一致性闸门")

    picked = (_picked_rows("a.wav", [0], [0.0])
              + _picked_rows("b.wav", [0], [0.1])
              + _picked_rows("c.wav", [0], [0.2]))
    r, written, _ = _picked_run(picked)

    check("3 个文件 → 3 遍", r["ok"] is True and len(r["takes"]) == 3,
          f"{len(r['takes'] or [])}")
    check("  └ takes 记成 3", written[0][1]["takes"] == 3)
    check("  └ 有了一致性读数（不再是 None）", r["consistency"] is not None)
    check("  └ 不再是低置信度", r["low_confidence"] is False)
    check("  └ 三遍都很像时它放行", r["consistency"] > 0.9,
          f"{r['consistency']}")

    mixed = (_picked_rows("a.wav", [0], [0.0])
             + _picked_rows("b.wav", [0], [1.5])
             + _picked_rows("c.wav", [0], [0.1]))
    r2, written2, _ = _picked_run(mixed)
    check("★ 混进来一个不像的（0.0 / 1.5 / 0.1）→ **不入库**",
          r2["ok"] is False and not written2, f"{r2.get('reason')}")
    check("  └ 原因里报出了那个数", "像" in (r2.get("reason") or ""),
          f"{r2.get('reason')}")


def test_picked_same_segment_twice_counts_once():
    section("9c. 同一段点两次只算一次")
    note("不是为了让数字好看：两遍一模一样的素材算出来的余弦恒为 1.0，"
         "一并入就把整组的一致性拉高 —— 那正是「自证」的另一种形状")

    picked = _picked_rows("a.wav", [0, 0, 1], [0.1, 0.2, 0.15])
    r, written, _ = _picked_run(picked)

    check("★ 去重：3 次点击 → 2 段", r["takes"][0]["n_segments"] == 2,
          f"{r['takes'][0]}")
    check("  └ 记下来的是哪两段（段号不重复）",
          r["takes"][0]["segments"] == [0, 1], f"{r['takes'][0]}")
    check("  └ 还是一遍（同一个文件）", written[0][1]["takes"] == 1)


def test_picked_nothing_vs_unusable():
    section("9d. 「一段都没选」和「选的都用不了」是**两个不同的原因**")

    r_none, written_none, _ = _picked_run([])
    check("没选：不入库", r_none["ok"] is False and not written_none)
    check("  └ 告诉用户去点一下", "没选" in r_none["reason"], r_none["reason"])
    check("  └ 不提「用不了」（那是另一种情况）", "用不了" not in r_none["reason"])

    bad = _picked_rows("a.wav", [0, 1], [0.1, 0.2], ok=False)
    for row in bad:
        row["vector"] = None
        row["reason"] = "净语音只有 0.80 秒（要 1.5 秒）—— 请把整句念完"
    r_bad, written_bad, _ = _picked_run(bad)
    check("选中的段都用不了：不入库", r_bad["ok"] is False and not written_bad)
    check("★ 说的是「用不了」并报出段数",
          "用不了" in r_bad["reason"] and "2" in r_bad["reason"], r_bad["reason"])
    check("  └ 不提「没选」（用户明明点了）", "没选" not in r_bad["reason"])
    check("  └ 拒绝的每一段都带着原因（不是只报个总数）",
          len(r_bad["rejected"]) == 2
          and all(x["reason"] for x in r_bad["rejected"]),
          f"{r_bad['rejected']}")

    # 一条混的：一段能用、一段不能用 → 能用，但短的那段要被报出来
    mixed = (_picked_rows("a.wav", [0], [0.1])
             + [dict(_picked_rows("a.wav", [1], [0.2])[0],
                     ok=False, vector=None, reason="静音太多")])
    r_mix, written_mix, _ = _picked_run(mixed)
    check("★ 一段能用一段不能用 → 入库（不因为一段坏就全废）",
          r_mix["ok"] is True and len(written_mix) == 1, f"{r_mix.get('reason')}")
    check("  └ 坏的那段仍然被报出来", len(r_mix["rejected"]) == 1)
    check("  └ 而且 take 只算了那一段（没把坏的算进去）",
          r_mix["takes"][0]["n_segments"] == 1, f"{r_mix['takes'][0]}")


def test_picked_uses_real_preview_output():
    section("9e. 端到端：真的预览一遍，把点选结果喂回去")

    files = [("真录音.wav", make_wav_bytes(build_pcm(ONE_FILE_THREE_SEGS)))]
    res, _, _ = _preview(files, [0.1, 0.2, 0.3])
    rows = res["files"][0]["segments"]
    chosen = [r for r in rows if r["ok"]]

    check("预览里挑出 1 段可用的", len(chosen) == 1)
    r, written, _ = _picked_run(chosen)
    check("★ 预览的结果**直接**能喂给入库（键名对得上，不用转换）",
          r["ok"] is True and len(written) == 1, f"{r.get('reason')}")
    check("  └ 单段 → 低置信度", r["low_confidence"] is True)
    check("  └ 模型名从头到尾是同一个",
          written[0][1]["model"] == res["model"] == "fake-voiceprint.onnx")
    check("  └ 文字带进了那一遍的记录里（用户事后能认出录的是哪句）",
          r["takes"][0]["text"] == "今天天气不错", f"{r['takes'][0]}")


# ── 7. 结构性：合成与存库的规矩只有一份 ─────────────────────

def _count_calls(src, name):
    """数出 `src` 里对 `name` 的**调用**次数（AST，不是子串）

    ★ 必须用 AST 不用子串：本项目的注释里**真的会写** `set_voice_embedding`
      这类字样（上面第 1 节的 note 里就有），子串口径会把注释数进去。
      `test_audio_source.py` 和 `test_voiceprint.py` 各栽过一次。
    """
    n = 0
    for node in ast.walk(ast.parse(src)):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if isinstance(f, ast.Name) and f.id == name:
            n += 1
        elif isinstance(f, ast.Attribute) and f.attr == name:
            n += 1
    return n


def test_one_rule_one_place():
    section("7. 合成与存库的规矩**只有一份**（麦克风与文件两条路共用）")

    src = (PROJECT_ROOT / "src" / "audio" / "enroll.py").read_text(encoding="utf-8")

    # ★ 先证明这把尺子能量出东西 —— 不然下面几条"只有 1 处"是恒真的
    probe = "x = a.foo(1)\ny = bar(2)\n# a.foo(3)\nz = 'foo(4)'\n"
    check("尺子有效：AST 计数只数真调用（注释和字符串不算）",
          _count_calls(probe, "foo") == 1 and _count_calls(probe, "bar") == 1,
          f"foo={_count_calls(probe, 'foo')} bar={_count_calls(probe, 'bar')}")
    check("  └ 且不是恒返回 0（注入第二处调用要数得出来）",
          _count_calls(probe + "w = a.foo(5)\n", "foo") == 2)

    check("★ `pairwise_consistency` 在 enroll.py 里只有 1 处调用",
          _count_calls(src, "pairwise_consistency") == 1,
          f"实际 {_count_calls(src, 'pairwise_consistency')} 处 —— "
          f"第二处就是一个新的、会和 `_store_takes` 漂移的存库规则")
    check("★ `set_voice_embedding` 在 enroll.py 里只有 1 处调用",
          _count_calls(src, "set_voice_embedding") == 1,
          f"实际 {_count_calls(src, 'set_voice_embedding')} 处")
    check("★ `voice_takes` 在整个 src/ 里只由一个地方写",
          sum(_count_calls(p.read_text(encoding="utf-8"), "set_voice_embedding")
              for p in (PROJECT_ROOT / "src").rglob("*.py")) == 1,
          "多一处写入就多一个「这个字段到底谁说了算」的问题")

    # 两个入口共用同一个收尾函数：函数体只应有一份
    #
    # ★ 数定义要用 ast.walk，不能用 `tree.body` —— `_gate` 是**类方法**，
    #   它在 ClassDef 里面，模块顶层是看不见它的（`tree.body` 口径数出来是 0，
    #   而 0 会让"只有一个定义"这条断言变成"压根没找着"，两者都通过）。
    def _count_defs(source, name):
        return sum(1 for node in ast.walk(ast.parse(source))
                   if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                   and node.name == name)

    check("尺子有效：数定义要找得到类方法（`tree.body` 口径在这里是 0）",
          _count_defs(src, "_store_takes") == 1
          and _count_defs(src, "_gate") >= 1,
          f"_store_takes={_count_defs(src, '_store_takes')} "
          f"_gate={_count_defs(src, '_gate')}")
    check("收尾逻辑只有一份（`_store_takes`）",
          _count_defs(src, "_store_takes") == 1,
          f"实际 {_count_defs(src, '_store_takes')} 个")
    check("★ 两道闸门只抽了一次（`_gate` 只有一个定义）",
          _count_defs(src, "_gate") == 1,
          f"实际 {_count_defs(src, '_gate')} 个")

    # `_gate` 必须被**每一个**取素材的入口用到 —— 抽了却只在一处用，
    # 那另一处必然自带一份判据。
    #
    # ★ 从"数几处"改成"**报出是谁在调**"：数的那个数字每加一个入口就要改一次
    #   （预览那条路加进来时正是如此），而改数字是闭着眼就能做的动作。
    #   报出名字的话，多出来的那个调用必须**有名有姓** —— 一个新入口要么
    #   出现在这个集合里（说明它确实走了同一个闸门），要么根本不出现
    #   （说明它自带了一份判据，红得有理由）。
    def _callers_of(source, name):
        """谁在调 `name` —— 返回包围这个调用的函数名集合（AST）"""
        tree = ast.parse(source)
        found = set()

        def walk(node, func=None):
            for child in ast.iter_child_nodes(node):
                inner = func
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    inner = child.name
                if isinstance(child, ast.Call):
                    f = child.func
                    got = (f.id if isinstance(f, ast.Name)
                           else f.attr if isinstance(f, ast.Attribute) else None)
                    if got == name and func:
                        found.add(func)
                walk(child, inner)

        walk(tree)
        return found

    check("尺子有效：`_callers_of` 认得类方法里的调用",
          _callers_of("class A:\n    def f(self):\n        self._gate(1)\n",
                      "_gate") == {"f"})
    check("★ 走 `_gate` 的入口恰好是：record / record_pcm / preview_audio",
          _callers_of(src, "_gate") == {"record", "record_pcm", "preview_audio"},
          f"实际 {sorted(_callers_of(src, '_gate'))} —— "
          f"多一个少一个都意味着有一条取素材的路自带判据")


def main():
    for fn in (test_single_file_is_low_confidence,
               test_three_files_go_through_the_gate,
               test_one_file_many_segments_is_still_one_take,
               test_real_vad_three_utterances,
               test_bad_files_are_reported_not_swallowed,
               test_no_speech_is_rejected,
               test_inconsistent_group_is_still_refused,
               test_mic_path_still_refuses_single,
               # 交互式那条路（独立录入程序：预览 → 用户点选 → 入库）
               test_preview_lists_every_segment,
               test_preview_truncates_and_reports,
               test_preview_bad_files_and_no_speech,
               test_preview_for_ui_strips_embeddings,
               test_picked_one_file_is_one_take,
               test_picked_across_files_goes_through_the_gate,
               test_picked_same_segment_twice_counts_once,
               test_picked_nothing_vs_unusable,
               test_picked_uses_real_preview_output,
               test_one_rule_one_place):
        fn()

    total = len(_results)
    passed = sum(_results)
    print(f"\n{'═' * 56}")
    print(f"  从音频录入：{passed}/{total} 通过")
    print(f"{'═' * 56}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
