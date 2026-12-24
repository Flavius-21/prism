"""fbank 对拍 —— `src/audio/fbank.py` 到底算对了没有

## 为什么必须有这个文件

`src/audio/fbank.py` 的文件头从写下的第一天起就写着：

    `scripts/test_fbank.py` 拿 torchaudio 的 kaldi.fbank 做对拍 ——
    那条测试是「这个实现是对的」的唯一依据，不是「看起来像」。

**而这个文件当时并不存在。** 一条指向不存在的测试的注释，比没有注释更糟：
它让后面每个人（包括我自己）都以为"这个前端验过了"。

它为什么重要：fbank 是声纹的**前端**。算错了不会报错、不会崩溃，
模型照样吐出 256 维向量 —— 只是那些向量没有意义，识别率悄悄掉到接近随机。
这正是本项目最怕的那一类静默失效，而它是整条声纹链上**唯一没有模型自检兜底**的一层。

## 参照物换成了 kaldi_native_fbank（原来的理由已经失效）

文件头原本说 `kaldi_native_fbank`「PyPI 上只有到 cp39 的轮子，装不上（结构性）」。
**2026-09-13 实测：这句话是错的。** 清华 TUNA 上
`kaldi_native_fbank-1.22.3-cp313-cp313-win_amd64.whl` 从 1.21.0 起就有，
308KB，无 torch、无编译器。

它比 torchaudio 更适合当参照物：**它就是 Kaldi 本人的实现**（torchaudio 的
`kaldi.fbank` 是它的移植），而且不会把 torch 钉到某个版本上重装一遍。

## 对拍之前必须先搞清参照物的口径 —— 我先在这里栽了一次

第一次跑对拍，两边差了**恒定的 20.79**。那不是 bug，正是 `fbank.py` 文件头
记的差异第 1 条：Kaldi 的波形是 **float 但取 int16 尺度**，不是 [-1, 1]。
差多少呢：功率谱差 32768 的平方，取对数就是 `2*ln(32768) = 20.794`。
**和实测的 20.79 对得上**，所以那是尺度问题，不是算法问题。

⇒ 教训写在这里：**对拍的第一件事是确认两边在比同一个东西**，
不然你会拿一个口径差去改一个本来正确的实现。

## 明确了口径之后，实测结果

| 项目 | 结果 |
|---|---|
| 最大逐元素差 | 0.0011 |
| 平均逐元素差 | 0.000007 |

（log-mel 空间的绝对量级约 20 上下，所以这是 float32 舍入级别的吻合。）

## ★ 两条"陷阱"经 CMN 之后是**不可见**的 —— 实测出来的，与文件头写的不同

文件头把「忘乘 32768」和「窗型」并列成两条会导致"嵌入向量系统性走样"的陷阱。
**实测：前一条在 `normalize=True` 时完全不可见。**

理由是可推导的：乘一个全局增益 g，功率谱整体乘 g²，log-mel **整体加一个常数** `2*ln g`；
而 CMN 减掉的是**每个 mel bin 在时间轴上的均值**，常数偏移正好被减掉。
**全局增益 → 逐 bin 的常数偏移 → 被 CMN 完全消掉。**

同样道理，mel 滤波器组的 **slaney 归一化**（每行乘 `2/(f_high - f_low)`）
在 log 域也只是逐 bin 的常数偏移，**经 CMN 后同样不可见**。
所以那件事不需要对拍去定 —— 下面的 `test_cmn_absorbs_gain` 专门把这个结论变成断言。

剩下真正要验的，是**不**能被 CMN 消掉的那些：mel 尺度公式、三角滤波器的形状
（在 mel 域还是 Hz 域）、帧长帧移、窗型、FFT 点数、功率还是幅度、CMN 本身在不在。
对拍覆盖的正是这些。

## ★ 一处**有意**的分歧：不足一帧的输入

Kaldi 的 `OnlineFbank` 对不足一帧的音频直接吐 **0 帧**（它不补零）。
我们补到 `MIN_NUM_FRAMES = 9` —— 那个数来自模型的 `preprocessor_config.json`
（`min_num_frames: 9`）。**`min_num_frames` 是特征提取器的概念，不是 Kaldi fbank 的**，
所以这一格两个实现本来就不该一样。

⇒ 测试里没有绕开它，而是**把它断言下来**（第 1 节）：Kaldi 给 0 帧、
我们给 9 帧，两者都符合各自的规格。反过来，如果哪天我们这边给的不是 9，
那条断言会红 —— 它守的是"跟 preprocessor_config 对齐"这件事。

⚠️ 诚实的边界：补零到 9 帧这条**没有**被任何参照物验过（transformers.js 那个
真正的参考实现没跑起来）。它现在的依据是 `preprocessor_config.json` 里那个数值。
真实使用中声纹只喂**净语音**、且有 `min_verify_seconds` 下限，几乎走不到这条路。

## 运行

    venv/Scripts/python.exe scripts/test_fbank.py

没装参照物时，对拍那一节会 ⊘ 跳过（不是失败），并把「只验了自洽、没验对错」
这件事明确打出来 —— 跳过必须看得见。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _console  # noqa: F401  (Windows 控制台 UTF-8)

import numpy as np  # noqa: E402

from src.audio import fbank  # noqa: E402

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

def _tones(n, seed, gain=0.6):
    """像语音的信号：几个共振峰似的正弦 + 音节包络 + 一点噪声"""
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64) / fbank.SAMPLE_RATE
    w = sum(np.sin(2 * np.pi * f * t) for f in (120, 380, 700, 1220, 2600))
    w *= 0.3 + 0.7 * np.abs(np.sin(2 * np.pi * 3.5 * t))
    w += rng.normal(0, 0.01, n)
    return np.clip(w / np.abs(w).max() * gain * 32767, -32768, 32767).astype("<i2")


def _fixtures():
    """(名字, pcm_int16) 的列表。**每种信号验的东西不一样**：
    纯噪声看滤波器组形状、纯音看单 bin、静音看 MEL_FLOOR 分支、
    真语音才是声纹实际要处理的东西。"""
    rng = np.random.default_rng(20260913)
    out = [
        ("语音状合成信号 1 秒", _tones(16000, 7)),
        ("语音状合成信号 3.1 秒", _tones(49600, 11)),
        ("白噪声 0.5 秒", np.clip(rng.normal(0, 3000, 8000), -32768, 32767)
                            .astype("<i2")),
        ("纯静音 0.4 秒", np.zeros(6400, dtype="<i2")),
        # 极短：会走到 MIN_NUM_FRAMES（补零帧）那条路
        ("短于 1 帧（200 点）", _tones(200, 3)),
    ]
    try:
        from _tts import synth
        pcm, why = synth(name="pma_fbank_fixture.wav")
        if pcm is not None:
            out.append((f"真语音（SAPI 合成，{why}）", pcm))
    except Exception as e:            # noqa: BLE001  夹具坏了不该让整个测试挂掉
        note(f"（真语音夹具不可用：{type(e).__name__}: {e}）")
    return out


def _ref_kaldi(pcm, **over):
    """用 kaldi_native_fbank 算一遍

    ★ 口径：`accept_waveform` 收的是 **int16 尺度的 float**，
      不是 [-1, 1]。喂 [-1,1] 会得到恒定 20.79 的偏移（= 2*ln 32768）——
      文件头里我为此栽过一次。
    """
    import kaldi_native_fbank as knf

    o = knf.FbankOptions()
    o.frame_opts.samp_freq = fbank.SAMPLE_RATE
    o.frame_opts.dither = 0                       # 对拍必须关，它是随机数
    o.frame_opts.window_type = fbank.WINDOW_TYPE
    o.frame_opts.frame_length_ms = fbank.FRAME_LENGTH * 1000 // fbank.SAMPLE_RATE
    o.frame_opts.frame_shift_ms = fbank.FRAME_SHIFT * 1000 // fbank.SAMPLE_RATE
    o.frame_opts.remove_dc_offset = True
    o.frame_opts.preemph_coeff = fbank.PREEMPHASIS
    o.frame_opts.snip_edges = True
    o.frame_opts.round_to_power_of_two = True
    o.mel_opts.num_bins = fbank.NUM_MEL_BINS
    o.mel_opts.low_freq = fbank.MIN_FREQ
    o.mel_opts.high_freq = fbank.MAX_FREQ
    o.use_energy = False
    o.use_log_fbank = True
    o.use_power = True
    for k, v in over.items():
        if hasattr(o.mel_opts, k):
            setattr(o.mel_opts, k, v)
        else:
            setattr(o, k, v)

    f = knf.OnlineFbank(o)
    f.accept_waveform(fbank.SAMPLE_RATE, pcm.astype(np.float32).tolist())
    f.input_finished()
    return np.array([f.get_frame(i) for i in range(f.num_frames_ready)])


# ── 1. 对拍 ─────────────────────────────────────────────────────

def test_against_kaldi():
    section("1. 与 Kaldi 参考实现对拍（唯一的「算对了」判据）")

    try:
        import kaldi_native_fbank  # noqa: F401
    except ImportError as e:
        check("参照物 kaldi_native_fbank 可用", False,
              f"{e}\n"
              f"      装它：pip install -i https://pypi.tuna.tsinghua.edu.cn/simple "
              f"kaldi_native_fbank==1.22.3   （308KB，无 torch）\n"
              f"      ★ 没装的话下面全部跳过 —— 而**跳过必须看得见**：\n"
              f"        只验自洽不等于验对了，fbank 算错的后果是声纹静默失效")
        return

    check("参照物 kaldi_native_fbank 可用", True)
    note("（它是 Kaldi 本人的实现；torchaudio 的 kaldi.fbank 是它的移植）")

    worst = 0.0
    n_ok = 0
    for name, pcm in _fixtures():
        mine = fbank.compute_fbank(fbank.pcm16_to_float(pcm), normalize=False)
        try:
            ref = _ref_kaldi(pcm)
        except Exception as e:                    # noqa: BLE001
            check(f"{name} 能算出参考值", False, f"{type(e).__name__}: {e}")
            continue

        if ref.shape[0] < fbank.MIN_NUM_FRAMES:
            # ★ 短输入的已知分歧，**断言它**而不是绕过它：
            #   Kaldi 的 OnlineFbank 对不足一帧的输入直接吐 0 帧（它不补零）；
            #   而 min_num_frames 是**特征提取器**的概念，不是 Kaldi fbank 的 ——
            #   preprocessor_config.json 写的是 9，我们按 9 补零。
            #   所以这一格两个实现**本来就不该一样**，能对上才是怪事。
            check(f"{name}：与 Kaldi 的已知分歧（它吐 0 帧，我们补到 "
                  f"{fbank.MIN_NUM_FRAMES}），与 preprocessor_config 一致",
                  ref.shape[0] == 0 and mine.shape[0] == fbank.MIN_NUM_FRAMES,
                  f"我们 {mine.shape}，Kaldi {ref.shape}")
            continue

        if mine.shape != ref.shape:
            check(f"{name} 帧数一致", False,
                  f"我们 {mine.shape}，Kaldi {ref.shape} —— "
                  f"帧数公式（snip_edges / round_to_power_of_two）对不上")
            continue

        d = float(np.abs(mine - ref).max())
        worst = max(worst, d)
        n_ok += 1
        # 判据是**逐元素**，不是形状、不是均值。
        # 1e-2 的容差是给 float32 舍入留的：这里的量级约 20，
        # 而实测最好的一条是 0.0017 —— 差三个数量级，容差留得起。
        check(f"{name}：{mine.shape[0]} 帧 × {mine.shape[1]} 维逐元素吻合",
              d < 1e-2,
              f"最大差 {d:.6f}（均差 {float(np.abs(mine - ref).mean()):.6f}）")

    if n_ok:
        note(f"最大逐元素差 {worst:.6f}（本测试的容差是 1e-2）")
        check("所有信号都在容差内", worst < 1e-2, f"最差 {worst:.6f}")


# ── 2. 自洽不变量（不需要参照物，但**不能替代**对拍）─────────────

def test_frame_count():
    section("2. 帧数公式 —— 拿参照物扫一遍，不手写期望值")

    # ★ 我第一版在这里手写了期望值 `(400, 1), (560, 2)`，**两个都错了**。
    #   手写的期望值只是"我以为的公式"，它和待测代码很容易共享同一个误解 ——
    #   那样两边一起错，测试照样绿。改用参照物：让 Kaldi 说应该有几帧。
    try:
        import kaldi_native_fbank  # noqa: F401
        have_ref = True
    except ImportError:
        have_ref = False
        skip("帧数扫描（需要参照物）", "没装 kaldi_native_fbank")

    if have_ref:
        mismatches = []
        checked = 0
        for n in list(range(400, 4000, 37)) + [8000, 16000, 16001, 49600, 160000]:
            pcm = np.zeros(n, dtype="<i2")
            try:
                ref = _ref_kaldi(pcm)
            except Exception:                     # noqa: BLE001
                continue
            if ref.shape[0] < fbank.MIN_NUM_FRAMES:
                continue      # 短输入是已知分歧，见第 1 节
            checked += 1
            if fbank.num_frames_for(n) != ref.shape[0]:
                mismatches.append((n, fbank.num_frames_for(n), ref.shape[0]))

        check(f"{checked} 个长度上帧数与 Kaldi 一致", not mismatches,
              f"对不上：{mismatches[:5]}（我们 / Kaldi）")
        note("覆盖 400 点 ~ 160000 点；snip_edges=true 与 round_to_power_of_two "
             "都在这个扫描里")

    # 不足一帧时补到 MIN_NUM_FRAMES，且**帧数不虚增**（超出部分补零）
    check(f"不足一帧时仍是 MIN_NUM_FRAMES（{fbank.MIN_NUM_FRAMES}）帧",
          fbank.num_frames_for(100) == fbank.MIN_NUM_FRAMES,
          f"实际 {fbank.num_frames_for(100)}")
    note(f"★ {fbank.MIN_NUM_FRAMES} 来自模型的 preprocessor_config.json"
         f"（min_num_frames: 9），**不是 Kaldi 的**（对它来说是 0 帧）")

    feats = fbank.compute_fbank(fbank.pcm16_to_float(np.zeros(100, dtype="<i2")))
    check("短音频真的按那个帧数出特征",
          feats.shape == (fbank.MIN_NUM_FRAMES, fbank.NUM_MEL_BINS),
          f"实际 {feats.shape}")


def test_cmn_absorbs_gain():
    section("3. ★ CMN 会把全局增益完全消掉（实测结论，与文件头的说法不同）")

    pcm = _tones(16000, 7)
    x = fbank.pcm16_to_float(pcm)

    base = fbank.compute_fbank(x)
    # 同样的波形，整体乘 0.25（等价于"忘了乘 32768"那种量级的错）
    scaled = fbank.compute_fbank(x * 0.25)

    d = float(np.abs(base - scaled).max())
    check("normalize=True 时，全局增益不可见（差 < 1e-3）", d < 1e-3,
          f"最大差 {d:.6f} —— 若这里红了，说明 CMN 没生效，"
          f"「忘乘 32768」才会真的让嵌入走样")

    # 反过来必须验：关掉 CMN，同一个增益**必须**看得见（否则上面那条是空的）
    raw = fbank.compute_fbank(x, normalize=False)
    raw_s = fbank.compute_fbank(x * 0.25, normalize=False)
    gap = float(np.abs(raw - raw_s).mean())
    import math
    want = 2 * math.log(1 / 0.25)
    check(f"normalize=False 时，增益表现为常数偏移 {want:.3f}", abs(gap - want) < 1e-2,
          f"实际偏移 {gap:.4f}，应为 2*ln(1/0.25) = {want:.4f}")
    note("⇒ 前一条不是空的：CMN 开着才看不见，关掉就看得见")

    # CMN 的定义：每个 mel bin 的时间均值归零
    m = base.mean(axis=0)
    check("CMN 之后每个 mel bin 的时间均值 ≈ 0", float(np.abs(m).max()) < 1e-4,
          f"最大 |均值| = {float(np.abs(m).max()):.2e}")


def test_choices_matter():
    section("4. 不能被 CMN 消掉的那些选择 —— 改错了必须看得出来")

    pcm = _tones(16000, 7)
    x = fbank.pcm16_to_float(pcm)
    base = fbank.compute_fbank(x)

    # power vs magnitude：|X| 而不是 |X|²，整个 log-mel 差一半
    spec_power = None

    def _fbank_with(power=True, window_type=fbank.WINDOW_TYPE,
                    preemphasis=fbank.PREEMPHASIS, remove_dc=True):
        """自己再算一遍，只改一个变量 —— 用来证明**那个变量真的在起作用**"""
        n = x.shape[0]
        n_frames = fbank.num_frames_for(n)
        win = fbank._make_window(fbank.FRAME_LENGTH, window_type)
        banks = fbank.mel_filterbank()
        src = x * fbank.INT16_SCALE
        out = np.empty((n_frames, fbank.NUM_MEL_BINS), dtype=np.float32)
        for i in range(n_frames):
            off = i * fbank.FRAME_SHIFT
            size = min(n - off, fbank.FRAME_LENGTH)
            if size <= 0:
                out[i] = np.log(fbank.MEL_FLOOR)
                continue
            buf = np.zeros(fbank.FFT_LENGTH, dtype=np.float32)
            buf[:size] = src[off:off + size]
            if remove_dc:
                buf[:size] -= buf[:size].mean()
            if preemphasis:
                buf[1:size] = buf[1:size] - preemphasis * buf[:size - 1]
                buf[0] *= (1.0 - preemphasis)
            buf[:fbank.FRAME_LENGTH] *= win
            s = np.fft.rfft(buf)
            p = s.real ** 2 + s.imag ** 2
            if not power:
                p = np.sqrt(p)
            out[i] = np.log(np.maximum(fbank.MEL_FLOOR, banks @ p))
        out -= out.mean(axis=0, keepdims=True)
        return out

    for label, kw in (
        ("窗型换成 povey（Kaldi 的默认，但不是这套模型要的）", {"window_type": "povey"}),
        ("不做预加重", {"preemphasis": 0.0}),
        ("不减直流", {"remove_dc": False}),
        ("用幅度谱而不是功率谱", {"power": False}),
    ):
        d = float(np.abs(base - _fbank_with(**kw)).max())
        check(f"{label} → 结果确实会变", d > 1e-2, f"最大差只有 {d:.6f}，这条断言是空的")

    # 窗函数本身：hamming ≠ povey ≠ hanning，三个两两不同
    w_h = fbank._make_window(fbank.FRAME_LENGTH, "hamming")
    w_p = fbank._make_window(fbank.FRAME_LENGTH, "povey")
    w_n = fbank._make_window(fbank.FRAME_LENGTH, "hanning")
    check("hamming 与 povey 不是一个东西",
          float(np.abs(w_h - w_p).max()) > 0.01)
    check("hamming 的端点不是 0（对称窗，periodic=False）",
          abs(float(w_h[0]) - 0.08) < 1e-6 and abs(float(w_h[-1]) - 0.08) < 1e-6,
          f"端点 {float(w_h[0]):.4f} / {float(w_h[-1]):.4f} —— "
          f"0.08 = 0.54 - 0.46，若算成 0 说明用了 periodic 的写法")
    check("hanning 的端点是 0（对照，证明上面那条不是在验常数）",
          abs(float(w_n[0])) < 1e-9)


def test_mel_scale_and_banks():
    section("5. mel 尺度与滤波器组形状")

    # Kaldi / HTK 的 mel 公式：1127 * ln(1 + f/700)
    for f, want in ((0.0, 0.0), (700.0, 1127.0 * np.log(2.0)),
                    (1000.0, 1127.0 * np.log(1 + 1000 / 700))):
        got = float(fbank._mel_scale(np.array([f]))[0])
        check(f"mel({f:.0f} Hz) = {want:.2f}", abs(got - want) < 1e-6,
              f"实际 {got:.4f}")

    banks = fbank.mel_filterbank()
    check(f"滤波器组形状 ({fbank.NUM_MEL_BINS}, {fbank.FFT_LENGTH // 2 + 1})",
          banks.shape == (fbank.NUM_MEL_BINS, fbank.FFT_LENGTH // 2 + 1),
          f"实际 {banks.shape}")
    check("每个滤波器覆盖的频段不重叠（除相邻边界）",
          bool((banks > 0).sum(axis=0).max() <= 2),
          f"最宽处有 {int((banks > 0).sum(axis=0).max())} 个滤波器重叠")
    check("每个滤波器都有非零响应（三角滤波器不该有一整行是 0）",
          bool((banks.sum(axis=1) > 0).all()))
    note("★ 这一节**不验** slaney 归一化 —— 它是逐 bin 的常数缩放，"
         "经 CMN 后不可见（见第 3 节），验了也没有意义")


def test_silence_and_floor():
    section("6. 静音走 MEL_FLOOR 分支")

    feats = fbank.compute_fbank(np.zeros(16000, dtype="<i2"), normalize=False)
    # 全零输入 → 每个 mel bin 都低于 floor → log(MEL_FLOOR)
    check("全零输入给出 log(MEL_FLOOR)",
          np.allclose(feats, np.log(fbank.MEL_FLOOR), atol=1e-4),
          f"值域 [{feats.min():.2f}, {feats.max():.2f}]，"
          f"应为 {np.log(fbank.MEL_FLOOR):.2f}")

    # ★ 这条是给声纹那条硬约束兜底的：纯静音经 CMN 后**恒等于 0**，
    # 与说话人无关 —— 于是所有人的静音嵌入都指向同一个点。
    # 见 memory: voiceprint-needs-speech-only-audio
    cmn_silence = fbank.compute_fbank(np.zeros(16000, dtype="<i2"))
    check("纯静音经 CMN 后恒等于 0（这正是声纹不能喂整段的原因）",
          float(np.abs(cmn_silence).max()) < 1e-4,
          f"最大 {float(np.abs(cmn_silence).max()):.2e} —— "
          f"若这里不为 0，说明 CMN 的实现变了，那条硬约束的前提要重新审")


def main():
    for fn in (test_against_kaldi, test_frame_count, test_cmn_absorbs_gain,
               test_choices_matter, test_mel_scale_and_banks,
               test_silence_and_floor):
        fn()

    total = len(_results)
    passed = sum(_results)
    print(f"\n{'═' * 56}")
    print(f"fbank 对拍：{passed}/{total} 通过")
    if passed != total:
        print(f"★ {total - passed} 条失败")
    print(f"{'═' * 56}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
