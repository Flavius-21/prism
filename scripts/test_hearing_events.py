"""听觉切段与 VAD 契约验证

分两段：
  **不需要模型/硬件**（1–5）—— 切段状态机、净语音闸门、时间轴坐标、
                             reset 语义、静态检查（全部喂**合成概率序列**）
  **需要 silero 模型**（6–7）—— silero 的输入契约、真语音下的行为验收

★ 为什么切段测试喂的是**概率序列**而不是音频：要验的东西不在模型里。
  喂真音频只会把逻辑埋进模型精度的噪声里 —— 同一段话说两遍概率都不完全一样，
  于是断言要么写得松到测不出东西，要么随机变红。
  （照 `test_vision_events.py` 的做法：那轮喂的也是合成的人脸检测结果。）

★★ 本文件里最值钱的是第 6 节的 `test_silero_contract`。

  silero 的输入契约**在模型里没有任何记录**：本机那份导出（spox，spx，
  `D:/ai-models/silero/silero_vad.onnx`）零 metadata、没有 doc_string、
  目录里也没有 preprocessor_config.json。2026-09-13 实测出来的真相是：

      喂 575 点 → 0.0006      喂 576 点 → 0.7341      喂 512 点 → 0.0006

  **少一个采样点就静默失效，而中间没有任何警告。** 而 512 恰恰是"看起来最合理"
  的那个数 —— 旧版 `check_audio_env.py` 甚至把它写成了断言
  （`0.0 <= prob512 <= 1.0`，而 0.0006 落在这个区间里，所以**喂垃圾时它全绿**）。

  ⇒ 所以这一节断言的是**行为**，不是范围：静音必须低、真语音必须高。

反向验证过有牙齿（改坏 → 变红 → 改回来，**9 条全部实测过**）：
  ① `_finalize()` 改回用 `self.reset()`（把 `_n` 归零）→ 红 1 条
     （每段的 `start_sample` 都从 0 重新数 —— 段切得对、概率也对，只有时间轴全错）
  ② 净语音闸门改成按**段长**判 → 红 6 条（"咳嗽段"会被放行）
  ③ 去掉 `feed()` 的长度关卡 → 红 4 条
  ④ `vad.py` 顶层 `import onnxruntime` → 红 1 条
  ⑤ 不拼那 64 个上下文、原样喂 512（即那个原始 bug）→ 红 4 条
  ⑥ 段起点不回退 pre_roll（`_recent` 从累积器里漏掉）→ 红 1 条
  ⑦ 闸门整条拆掉 → 红 3 条
  ⑧ 错误帧长不拦 → 红 1 条
  ⑨ 拒收 int16 那条关卡拆掉 → 红 1 条

  ★★ ⑥ 第一次跑的时候是**全绿**的，而它注入的是一个真 bug。
    根因：当时本文件的夹具是 `np.zeros(CHUNK)` —— **全零的音频里，
     任何断言都分不出取了哪几帧。** 那些坐标断言查的是 `start_sample`
     这个**数字**，从不查那个数字指向的**音频**有没有真的进到 `pcm` 里，
     而坐标与音频是两处分别算的。夹具换成"每帧带自己的帧号"、
     补上 `pcm_matches_coords()` 之后，⑥ 才变红。

     ⇒ **夹具的信息量决定了断言的上限。** 断言写得再密，
       夹具里没有可分辨的信息，它就只能验个寂寞。
"""

import _console  # noqa: F401  (Windows 控制台 UTF-8)
import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from src.audio.segmenter import CHUNK, SAMPLE_RATE, Segmenter  # noqa: E402
from src.audio.vad import MODEL_SAMPLES, WINDOW_SAMPLES, SileroVad  # noqa: E402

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


def skip(name, why):
    print(f"  ⊘ {name} —— 跳过：{why}")


def note(msg):
    print(f"    {msg}")


# ── 夹具 ────────────────────────────────────────────────────────

#: 合成帧的帧号上限（避免 int16 溢出）。
_MARKER_MOD = 30000


def marker(frame_index):
    """造一个"带帧号"的合成帧。

    ★★ 为什么不是 `np.zeros(CHUNK)`：**全零的音频里，任何断言都分不出
    到底取了哪几帧。** 我第一版就是全零，于是"段起点不回退 pre_roll"
    这个 bug（把 `_recent` 从累积器里漏掉）注入进去之后，
    **61 条断言全绿** —— 因为那些断言只检查 `start_sample` 这个**数字**，
    从不检查那个数字指向的**音频**有没有真的被收进来。

    把夹具换成"每帧填自己的帧号"之后，`check_pcm_matches_coords()`
    就能把"报告的坐标"和"缓冲里的内容"对上账。
    """
    return np.full(CHUNK, frame_index % _MARKER_MOD, dtype=np.int16)


def make_seg(**over):
    """造一个切段器。默认值与 `SEGMENTER_DEFAULTS` 一致，
    显式写出来是为了**让测试不随配置漂移** —— 别人改了 default.yaml
    不该让这里的断言换含义。"""
    cfg = {
        "vad_threshold": 0.5,
        "start_hits": 3,
        "end_silence_ms": 700,      # → 22 帧
        "pre_roll_ms": 300,         # → 10 块
        "min_segment_ms": 350,
        "max_segment_seconds": 15,
    }
    cfg.update(over)
    return Segmenter(cfg=cfg)


def run(seg, probs, with_pcm=True, base=0):
    """喂一串概率，返回所有切出来的段。

    `base` 是这一批的第一个帧号 —— 同一个切段器被喂多批时要手动接上
    （只有第 4 节的 reset 测试会这样），否则帧号会对不上。
    """
    out = []
    for i, p in enumerate(probs):
        s = seg.push(float(p), marker(base + i) if with_pcm else None)
        if s is not None:
            out.append(s)
    return out


def pcm_matches_coords(seg_obj):
    """`pcm` 里的内容必须和它报告的坐标一致。

    对得上 = 第 k 帧的音是帧号 `start_sample/CHUNK + k` 那一帧。
    ★ 这条是**唯一**能抓住"坐标对但音频取错"的断言 —— 见 `marker()`。
    """
    s = seg_obj
    f0 = s.start_sample // CHUNK
    n = s.n_samples // CHUNK
    if n == 0 or len(s.pcm) != n * CHUNK:
        return False, f"pcm 长度 {len(s.pcm)} 不是 {n} 帧"
    got = s.pcm.reshape(n, CHUNK)[:, 0].astype(np.int64)
    want = np.arange(f0, f0 + n, dtype=np.int64) % _MARKER_MOD
    if not np.array_equal(got, want):
        return False, (f"pcm 里是帧号 {got[:3]}...{got[-3:]}，"
                       f"坐标说应该是 {want[:3]}...{want[-3:]}")
    return True, ""


def speech(n, prob=0.9):
    return [prob] * n


def silence(n, prob=0.02):
    return [prob] * n


# ── 1. 切段状态机 ───────────────────────────────────────────────

def test_segmenter_states():
    section("1. 切段状态机（合成概率序列）")

    # 单帧过阈值不该起段 —— 否则一声咳嗽就是一个段
    seg = make_seg()
    out = run(seg, [0.9] + silence(30))
    check("单帧过阈值不起段", len(out) == 0 and not seg.in_speech,
          f"切出 {len(out)} 段")

    # 连续 2 帧（< start_hits=3）也不该起段
    seg = make_seg()
    out = run(seg, [0.9, 0.9] + silence(30))
    check("连续 2 帧仍不起段（start_hits=3）", len(out) == 0, f"切出 {len(out)} 段")

    # 连续 3 帧 —— 起段。喂足够长的语音让净语音过闸门
    seg = make_seg()
    out = run(seg, speech(15) + silence(30))
    check("连续 3 帧起段，静音后收段", len(out) == 1, f"切出 {len(out)} 段")
    if out:
        s = out[0]
        check("  收段原因是 silence", s.reason == "silence", f"实际 {s.reason}")
        check("  未标记截断", not s.truncated)
        check("  有语音区间", len(s.speech_spans) == 1, f"实际 {len(s.speech_spans)} 个")

    # 起段后阈值掉下来的那几帧要正确闭合区间
    seg = make_seg()
    out = run(seg, speech(10) + silence(5) + speech(10) + silence(30))
    check("两段语音中间夹 5 帧静音 → 仍是**一个**段（停顿不够长）",
          len(out) == 1, f"切出 {len(out)} 段")
    if out:
        check("  该段有 2 个语音区间", len(out[0].speech_spans) == 2,
              f"实际 {len(out[0].speech_spans)} 个")

    # ★ 反向：中间静音够长时必须断开
    #   300ms(10帧) 不断开 vs 900ms(29帧) 断开 —— 这两条一起才有意义
    seg = make_seg()
    out = run(seg, speech(15) + silence(10) + speech(15) + silence(30))
    check("段中 320ms 停顿**不**断开", len(out) == 1, f"切出 {len(out)} 段")

    seg = make_seg()
    out = run(seg, speech(15) + silence(29) + speech(15) + silence(30))
    check("段中 928ms 停顿**会**断开（> end_silence_ms）",
          len(out) == 2, f"切出 {len(out)} 段，期望 2")

    # 撞上限强收
    seg = make_seg(max_segment_seconds=1.0)     # 1 秒 = 32 帧
    out = run(seg, speech(200))
    check("撞 max_segment_seconds 强制收段", len(out) >= 1, f"切出 {len(out)} 段")
    if out:
        check("  标记为 truncated / reason=max_length",
              out[0].truncated and out[0].reason == "max_length",
              f"实际 reason={out[0].reason}")
        check("  段长恰好是上限（32 帧 = 1.024s）",
              out[0].n_samples == 32 * CHUNK, f"实际 {out[0].n_samples} 采样点")
        ok, why = pcm_matches_coords(out[0])
        check("  pcm 内容与坐标一致", ok, why)


# ── 2. 净语音闸门 ───────────────────────────────────────────────

def test_min_speech_gate():
    section("2. 净语音闸门（按净语音判，**不按段长**）")

    # ★★ 这一节存在的理由：`min_segment_ms` 的"显然"读法是按段长算，
    #    而**那样写出来的是死代码** —— VAD 要 96ms 才起段、要 700ms 静音才收段，
    #    所以任何段的段长都 ≥ 796ms，而闸门是 350ms，一次都不会响。
    #
    # 真实场景：300ms 前置 + 50ms 咳嗽 + 700ms 拖尾 = 段长 1050ms、净语音 50ms。

    # 3 帧语音（96ms 净语音）—— 段长会是 (10 前置 + 3 + 22 静音) × 32ms = 1120ms
    probs = silence(15) + speech(3) + silence(30)

    seg = make_seg(min_segment_ms=350)
    out = run(seg, probs)
    check("净语音 96ms < 350ms → 丢弃", len(out) == 0, f"切出 {len(out)} 段")
    check("  计入 n_dropped_short", seg.n_dropped_short == 1,
          f"实际 {seg.n_dropped_short}")

    # 同一个序列，把闸门放到 50ms —— 段就应该出来，
    # 而且**它的段长远超 350ms**。这一条才是"闸门不在段长上"的证据。
    seg = make_seg(min_segment_ms=50)
    out = run(seg, probs)
    check("同一序列把闸门放到 50ms → 段出来了（说明它本来是被净语音挡住的）",
          len(out) == 1, f"切出 {len(out)} 段")
    if out:
        check("  ★ 该段段长 > 350ms（所以按段长判的话它会被放行）",
              out[0].duration > 0.35,
              f"段长只有 {out[0].duration:.3f}s")
        check("  但净语音只有 0.096s", abs(out[0].speech_seconds - 0.096) < 0.005,
              f"实际 {out[0].speech_seconds:.3f}s")

    # 正例：12 帧语音（384ms）应该留下
    seg = make_seg(min_segment_ms=350)
    out = run(seg, silence(15) + speech(12) + silence(30))
    check("净语音 384ms > 350ms → 保留", len(out) == 1, f"切出 {len(out)} 段")

    # 边界：11 帧 = 352ms 刚过；10 帧 = 320ms 不过
    seg = make_seg(min_segment_ms=350)
    out = run(seg, silence(15) + speech(11) + silence(30))
    check("净语音 352ms（刚好过线）→ 保留", len(out) == 1, f"切出 {len(out)} 段")
    seg = make_seg(min_segment_ms=350)
    out = run(seg, silence(15) + speech(10) + silence(30))
    check("净语音 320ms（差一点）→ 丢弃", len(out) == 0, f"切出 {len(out)} 段")


# ── 3. 时间轴与坐标 ─────────────────────────────────────────────

def test_timeline():
    section("3. 时间轴与语音区间坐标")

    # 段起点必须**回退**到第一个语音帧之前 —— 没有它会吃掉第一个字
    seg = make_seg()
    silence_frames = 15
    speech_frames = 15
    out = run(seg, silence(silence_frames) + speech(speech_frames) + silence(30))
    check("切出 1 段", len(out) == 1, f"切出 {len(out)} 段")
    if out:
        s = out[0]
        pre = seg.pre_chunks
        first_speech_abs = silence_frames * CHUNK

        check(f"  段起点回退了 {pre} 块（pre_roll_ms=300 → 10 块 = 320ms）",
              s.start_sample == first_speech_abs - pre * CHUNK,
              f"实际 start_sample={s.start_sample}，期望 {first_speech_abs - pre * CHUNK}")
        check("  段起点早于第一个语音帧（**这就是回退本身**）",
              s.start_sample < first_speech_abs,
              f"start_sample={s.start_sample} 不早于 {first_speech_abs}")
        check("  回退量 ≈ 320ms",
              abs((first_speech_abs - s.start_sample) - 0.32 * SAMPLE_RATE) < CHUNK,
              f"实际 {(first_speech_abs - s.start_sample) / SAMPLE_RATE:.3f}s")
        check("  语音区间是**相对 pcm 起点**的坐标",
              s.speech_spans and s.speech_spans[0][0] == pre * CHUNK,
              f"实际 {s.speech_spans[:1]}")
        check("  绝对坐标对得上（start_sample + 相对起点 == 第一个语音帧）",
              s.start_sample + s.speech_spans[0][0] == first_speech_abs)
        check("  段起点不为负", s.start_sample >= 0, f"实际 {s.start_sample}")

        # ★★ 上面几条查的都是**数字**。这一条查的是那个数字指向的**音频**
        #    有没有真的进到 pcm 里 —— 两者是两回事，实测过：
        #    把 `_recent` 从累积器里漏掉（段起点不回退）时，
        #    上面每一条都还是绿的，因为坐标是另一处算的。
        ok, why = pcm_matches_coords(s)
        check("★ pcm 内容与 start_sample 对得上（含 pre_roll 那 10 帧）", ok, why)

    # ★ 两段的 start_sample 必须递增。
    #   这一条守的是"_finalize 里别把 _n 归零"—— 实测我第一版就写错了：
    #   收段时调了 reset()，于是每段的 start_sample 都从 0 重新数。
    #   段切得对、概率也对，只有"这句是什么时候说的"全错，静默的。
    seg = make_seg()
    out = run(seg, silence(5) + speech(15) + silence(30) + speech(15) + silence(30))
    check("切出 2 段", len(out) == 2, f"切出 {len(out)} 段")
    if len(out) == 2:
        starts = [s.start_sample for s in out]
        check("★ 两段的 start_sample 递增（防 _n 被归零）",
              starts[0] < starts[1], f"实际 {starts}")
        # 两段**不重叠**（可以严丝合缝相接 —— 实测就是这么接的）。
        # 这条不是"顺手多写一句"：段起点要回退 pre_roll，而 pre_roll 是从
        # **上一段收尾之后**的帧里取的（取不满就少取），所以结构上不可能
        # 退到上一段里面去。穷举了 1~39 帧的段间隔，没有一种会重叠。
        check("  两段不重叠（起点 >= 上一段的末尾）",
              starts[1] >= out[0].start_sample + out[0].n_samples,
              f"第一段 [{starts[0]}, {out[0].start_sample + out[0].n_samples})，"
              f"第二段起点 {starts[1]} —— 重叠了")

    # speech_pcm() 的长度必须与 n_speech_samples 一致 —— 声纹只吃这个
    seg = make_seg()
    out = run(seg, silence(10) + speech(15) + silence(4) + speech(15) + silence(30))
    check("切出 1 段（两段语音）", len(out) == 1, f"切出 {len(out)} 段")
    if out:
        s = out[0]
        sp = s.speech_pcm()
        check("★ speech_pcm() 长度 == n_speech_samples",
              len(sp) == s.n_speech_samples,
              f"{len(sp)} vs {s.n_speech_samples}")
        check("  speech_pcm() 短于整段（静音被剔掉了）",
              len(sp) < s.n_samples, f"{len(sp)} vs {s.n_samples}")
        check("  speech_ratio 与两者一致",
              abs(s.speech_ratio - len(sp) / s.n_samples) < 1e-6)


# ── 4. reset 语义 ──────────────────────────────────────────────

def test_reset():
    section("4. reset() —— 设备断流不能跨断点拼接")

    seg = make_seg()
    # 说到一半就断流
    run(seg, speech(15))
    check("断流前处于 speech 态", seg.in_speech)
    seg.reset()
    check("reset() 后回到 idle", not seg.in_speech)
    check("reset() 后计数归零", seg._n == 0)

    # 断流后接着喂：不该把断点两边拼成一段
    # （reset() 把 _n 归零了，所以帧号从 0 重新数）
    out = run(seg, speech(15) + silence(30), base=0)
    check("reset 后新起一段（不跨断点拼接）", len(out) == 1, f"切出 {len(out)} 段")
    if out:
        check("  新段的起点从断流之后算（不是从断流之前）",
              out[0].start_sample <= 2 * CHUNK,
              f"实际 start_sample={out[0].start_sample}（断流前已喂了 15 块）")
        ok, why = pcm_matches_coords(out[0])
        check("  pcm 里装的是断流**之后**的音频（不是断流前的）", ok, why)


# ── 5. 静态检查与接口关卡 ────────────────────────────────────────

def _toplevel_imports(path):
    """只取**顶层**的 import 名字（函数/条件里的不算）"""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            names.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names


def test_static():
    section("5. 静态检查与接口关卡")

    heavy = {"onnxruntime", "faster_whisper", "pyaudio", "torch"}

    seg_imports = _toplevel_imports(PROJECT_ROOT / "src/audio/segmenter.py")
    check("★ segmenter.py 顶层不 import 任何重库（它必须能被合成数据测）",
          not (seg_imports & heavy), f"实际顶层 import: {sorted(seg_imports)}")

    vad_imports = _toplevel_imports(PROJECT_ROOT / "src/audio/vad.py")
    check("★ vad.py 顶层不 import onnxruntime（惰性加载，模块注册才廉价）",
          "onnxruntime" not in vad_imports,
          f"实际顶层 import: {sorted(vad_imports)}")

    init_imports = _toplevel_imports(PROJECT_ROOT / "src/audio/__init__.py")
    check("src/audio/__init__.py 是空的包标记（不 import 子模块）",
          not init_imports, f"实际 {sorted(init_imports)}")

    # 常量必须自洽
    check("MODEL_SAMPLES == 64 + 512 == 576",
          MODEL_SAMPLES == 576, f"实际 {MODEL_SAMPLES}")
    check("WINDOW_SAMPLES == microphone.CHUNK（两层不该各攒各的帧）",
          WINDOW_SAMPLES == CHUNK, f"{WINDOW_SAMPLES} vs {CHUNK}")

    # ── 接口关卡（不需要模型：关卡在 ensure_loaded 之前就生效）──
    vad = SileroVad()

    try:
        vad.feed(np.zeros(WINDOW_SAMPLES, dtype=np.int16))
        check("★ feed() 拒收 int16（int16 尺度喂进去**不报错**，只会静默给错概率）",
              False, "居然接受了")
    except TypeError as e:
        check("★ feed() 拒收 int16（int16 尺度喂进去**不报错**，只会静默给错概率）",
              "int16" in str(e), f"异常信息里没有 int16: {e}")

    # ★ 这里刻意**不含 512** —— 512 在 `feed()` 这一层是**对的**长度
    #   （feed 收 512 个新采样点，那 64 个上下文由它自己补成 576）。
    #   写这条测试时我第一版就把 512 列进了"错长度"，那是把
    #   **模型输入的**要求套到了这一层上。两层的要求不同，都要守：
    #     feed()          → 恰好 512（多了少了都错）
    #     模型（内部）     → 576
    #   576 尤其要拒：它正好挡住"调用方以为自己该补上下文"这个混淆。
    for bad in (256, 575, 576, 1024):
        try:
            vad.feed(np.zeros(bad, dtype=np.float32))
            check(f"★ feed() 拒收 {bad} 点长度", False, "居然接受了")
        except Exception as e:
            # ★ 捕获的是 `Exception` 而不是 `ValueError`，这是**故意的**。
            # 只捕 ValueError 的话，关卡一旦被拆掉，256 会直接撞进 onnxruntime
            # 抛出 InvalidArgument —— 整个脚本当场崩掉，后面三个长度根本轮不到检查
            # （实测过：反向验证时脚本直接跑不完）。
            # 捕获宽一点，就能让"关卡没了"这件事**逐条变红**而不是炸场。
            msg = str(e)
            ours = isinstance(e, ValueError) and str(bad) in msg and "576" in msg
            check(f"★ feed() 拒收 {bad} 点长度",
                   ours,
                  f"抛的是 {type(e).__name__}: {msg[:90]}")

    try:
        vad.feed(np.zeros(WINDOW_SAMPLES, dtype=np.float32))
        check(f"feed() 收下正确的 {WINDOW_SAMPLES} 点（不会误拒）", True)
    except Exception as e:
        check(f"feed() 收下正确的 {WINDOW_SAMPLES} 点（不会误拒）", False, str(e))

    # 切段器也要守帧长
    seg = make_seg()
    try:
        seg.push(0.9, np.zeros(CHUNK - 1, dtype=np.int16))
        check("切段器拒收错误帧长", False, "居然接受了")
    except ValueError:
        check("切段器拒收错误帧长（帧长不一致 = 时间轴静默错位）", True)


# ── 6. silero 契约（需要模型）──────────────────────────────────

def _has_model():
    from src.paths import SILERO_VAD_ONNX
    return SILERO_VAD_ONNX.is_file(), str(SILERO_VAD_ONNX)


def test_silero_contract():
    section("6. silero 输入契约（需要模型）")

    ok, path = _has_model()
    if not ok:
        skip("silero 全部断言", f"缺模型 {path}")
        return

    vad = SileroVad()
    try:
        vad.ensure_loaded()
    except Exception as e:
        check("silero 能建 session", False, f"{type(e).__name__}: {e}")
        return
    check("silero 能建 session", True)
    note(f"state 形状（从模型读的）: {vad._state_shape}")

    # 正确的长度：必须跑通且给出合法概率
    try:
        p = vad.feed(np.zeros(WINDOW_SAMPLES, dtype=np.float32))
        check(f"喂 {MODEL_SAMPLES} 点（64 上下文 + 512 新）跑得通",
              0.0 <= p <= 1.0, f"返回 {p}")
    except Exception as e:
        check(f"喂 {MODEL_SAMPLES} 点跑得通", False, f"{type(e).__name__}: {e}")

    # ★ 尺度：int16 与 [-1,1] 必须给出**不同**的结果。
    #   如果两者一样，说明模型对尺度不敏感 —— 那么"尺度配错"就不是风险，
    #   这条断言也就没有意义了。实测它们差值很大。
    vad.reset()
    p_float = vad.feed(np.full(WINDOW_SAMPLES, 0.05, dtype=np.float32))
    vad.reset()
    p_int16 = vad.feed(np.full(WINDOW_SAMPLES, 0.05, dtype=np.float32) * 32768)
    check("★ 尺度会影响结果（所以 int16/[-1,1] 配错是真的会有后果）",
          abs(p_float - p_int16) > 0.01,
          f"两者都约等于 {p_float:.4f} —— 尺度不敏感？那这条断言要重写")


def _speech_fixture():
    """用 Windows SAPI 合成一段真语音。返回 (pcm_int16, 说明) 或 (None, 原因)

    ★ 为什么必须要真语音：纯正弦**不会**触发 silero（实测过，150/700/1500/2600Hz
      叠加的正弦给出的概率和静音一样低）。silero 是语音检测器，不是能量检测器 ——
      所以"模型到底工作没有"这个问题，只有真语音能回答。
    """
    # ★ 2026-09-14 那两行改过：原来检查的是 `scripts/_tts_fixture.ps1`。
    #   接通语音回答要一个合成器，而那个夹具已经有一个了 —— 两份格式定义
    #   （16k/单声道/16bit）一旦不一致，症状是声纹分数莫名其妙地低，
    #   不会有任何东西报错。所以合成器搬去了**生产侧**
    #   （`src/audio/_speak.ps1`），测试夹具反过来依赖它，方向才对。
    #   这里跟着改成问生产侧要路径 —— 写死旧路径的话，这条检查会在
    #   文件被搬走之后**永远**返回"缺 _tts_fixture.ps1"，
    #   于是整个 silero 验收被静默跳过。
    from src.audio.speaker import synth_script

    script = synth_script()
    if not script.is_file():
        return None, f"缺 {script.name}"

    # 实现搬去了 scripts/_tts.py（此前这份夹具在两个脚本里各写了一遍 ——
    # 第三遍就是第三次漂移的机会）。落点是 D 盘的 TMP_DIR，读完即删。
    from _tts import synth

    pcm, why = synth(name="pma_vad_fixture.wav")
    return pcm, why


def test_silero_behavior():
    section("7. silero 行为验收（真语音必须高、静音必须低）")

    ok, path = _has_model()
    if not ok:
        skip("行为验收", f"缺模型 {path}")
        return

    pcm, why = _speech_fixture()
    if pcm is None:
        skip("行为验收", why)
        note("★ 这一节没跑 —— 而它正是唯一能抓住"
             "「喂错长度导致 VAD 永远不触发」那类**静默失效**的断言。")
        return
    note(f"真语音夹具：{why}  峰值 {int(np.abs(pcm).max())}")

    vad = SileroVad()
    r = vad.self_check(pcm)
    note(f"静音：均值 {r['silence']:.4f} 最大 {r['silence_max']:.4f}")
    note(f"语音：均值 {r['speech']:.4f} 最大 {r['speech_max']:.4f}")

    # ★★ 这两条是整份文件的核心。
    # 喂错长度（512/575）时，**两条都会红**：那时真语音的均值只有 0.0006。
    check("★ 纯静音的概率必须低（<= 0.10）",
          r["silence_max"] <= 0.10,
          f"静音最大概率 {r['silence_max']:.4f} —— 静音被判成人声，"
          f"说明输入长度或尺度配错了（实测错配时会静默给出垃圾值）")
    check("★ 真语音的概率必须高（均值 >= 0.45）",
          r["speech"] >= 0.45,
          f"语音均值只有 {r['speech']:.4f} —— "
          f"这正是「静默失效」的样子：不报错、不崩溃，只是 VAD 永远不触发")
    check("self_check 整体判定 ok", r["ok"])

    # 端到端：真语音 → 概率序列 → 切段器
    vad.reset()
    n = len(pcm) // WINDOW_SAMPLES
    probs = np.array([vad.probability(pcm[i * WINDOW_SAMPLES:(i + 1) * WINDOW_SAMPLES])
                      for i in range(n)])
    seg = make_seg()
    out = []
    for i, p in enumerate(probs):
        s = seg.push(float(p), pcm[i * WINDOW_SAMPLES:(i + 1) * WINDOW_SAMPLES])
        if s:
            out.append(s)

    check("真语音端到端能切出段（而不是 0 段）", len(out) >= 1,
          f"切出 {len(out)} 段 —— 0 段正是「VAD 永远不触发」的表现")
    if out:
        tot = sum(s.speech_seconds for s in out)
        note(f"切出 {len(out)} 段，净语音合计 {tot:.2f}s"
             f"（整段 {len(pcm)/SAMPLE_RATE:.2f}s）")
        check("净语音占比合理（0.4 ~ 1.0）",
              0.4 <= tot / (len(pcm) / SAMPLE_RATE) <= 1.0,
              f"实际 {tot / (len(pcm) / SAMPLE_RATE):.2f}")
        check("每段的 speech_pcm() 都非空",
              all(len(s.speech_pcm()) > 0 for s in out))


def main():
    for fn in (test_segmenter_states, test_min_speech_gate, test_timeline,
               test_reset, test_static, test_silero_contract,
               test_silero_behavior):
        fn()

    total = len(_results)
    passed = sum(_results)
    print(f"\n{'═' * 56}")
    print(f"听觉切段与 VAD：{passed}/{total} 通过")
    if passed != total:
        print(f"★ {total - passed} 条失败")
    print(f"{'═' * 56}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
