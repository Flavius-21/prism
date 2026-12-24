"""log-mel fbank 前端 —— 纯 numpy，不依赖 torch

## 为什么需要它

声纹模型（`D:/ai-models/voiceprint/wespeaker-resnet34-waveform.onnx`）的输入**不是音频**，是
`feats [B, T, 80]` —— 80 维的 Kaldi 风格 fbank 特征。所以「音频 → 声纹向量」
中间必须有这一层。缺了它或者算错了，模型照样能跑、照样吐出 256 维向量，
只是那些向量**没有意义** —— 这是最坏的一类 bug：不报错、不崩溃、
识别率悄悄掉到随机水平。

## 为什么不用现成的库

| 候选 | 为什么不用 |
|---|---|
| `torchaudio.compliance.kaldi` | 要装 torchaudio，而它把 `torch==2.9.1` 钉死 —— 会拖下几百 MB 的 torch 重装 |
| `kaldi_native_fbank` | ~~PyPI 上只有到 cp39 的轮子，装不上~~ —— **这句是错的，2026-09-13 实测更正**：`1.22.3` 有 `cp313-win_amd64` 轮子（308KB，无 torch）。但它只当**测试的参照物**，不当运行时依赖：自己实现才能让每个常数写清出处 |
| `python_speech_features` | 只有 sdist；而且窗口函数是 Hamming 的另一种归一化，与这里的规格不一致 |
| `librosa` | 又是一大坨依赖，且它的 mel 是 HTK 尺度，不是 Kaldi 的 |

自己写一个还有个好处：**每个常数都能写清出处**，而不是埋在别人的默认值里。

## 规格的来源（不是凭记忆复现的）

参考实现是 `transformers.js` 的 `WeSpeakerFeatureExtractor`
（`src/models/wespeaker/feature_extraction_wespeaker.js`）+ 它的
`utils/audio.js`，配套的是同一个仓库导出的 onnx 模型
（`onnx-community/wespeaker-voxceleb-resnet34-LM`，其
`preprocessor_config.json` 与代码逐项对得上）。

**这一点很关键**：`torchaudio` 的 `kaldi.fbank` 虽然是权威的 Kaldi 实现，
但它**不是这套模型的前端**。两者有三处实质差异，任何一处抄错都是静默降级：

| # | 差异 | 抄错的后果 |
|---|---|---|
| 1 | **波形要先乘 32768**（Kaldi 定义在 int16 尺度上） | log-mel 整体偏移 `2*ln 32768 = 20.79` |
| 2 | **窗口是 hamming**，不是 Kaldi 默认的 povey | 每帧频谱被不同的窗加权 |
| 3 | **最后要减掉每个 mel bin 的时间均值（CMN）** | torchaudio 的 fbank 根本没这一步，漏了少一整道归一化 |

★ 但第 1 条的「后果」经实测要**改小**：那个 20.79 是**逐 bin 的常数偏移**，
而 CMN 减掉的正是"每个 mel bin 在时间轴上的均值" —— **常数偏移会被完全减掉**。
`normalize=True` 时，忘乘 32768 在输出上**看不见**（`test_cmn_absorbs_gain` 把这个
结论变成了断言，正反两面都验）。同理，mel 滤波器组的 slaney 归一化也是逐 bin 缩放，
经 CMN 后同样不可见 —— 所以那件事不需要验。
**真正危险的是第 2、3 条**：它们改的是频谱形状和归一化本身，CMN 消不掉。

## 验证

`scripts/test_fbank.py` 拿 **`kaldi_native_fbank`** 做对拍（它是 Kaldi 本人的实现，
torchaudio 的 `kaldi.fbank` 是它的移植；且它 308KB、不拖 torch）。
实测：**真语音 700 帧 × 80 维，最大逐元素差 0.0017**（log-mel 的量级约 20）——
这就是「这个实现是对的」的唯一依据，不是「看起来像」。

⚠️ 写这个文件头的时候，那段"验证"指的是一份**当时还不存在**的测试脚本。
一条指向不存在的东西的注释比没有注释更糟 —— 它让后面每个人都以为验过了。
现在它存在了。**改动本文件的常数之后必须重跑它。**
"""

import numpy as np

# ── 这套常数来自 onnx-community/wespeaker-voxceleb-resnet34-LM 的
# ── preprocessor_config.json，一个都不要凭感觉改

SAMPLE_RATE = 16000
NUM_MEL_BINS = 80
FRAME_LENGTH = 400        # 25ms @16k
FRAME_SHIFT = 160         # 10ms @16k
FFT_LENGTH = 512          # 400 向上取到 2 的幂（round_to_power_of_two: true）
MIN_FREQ = 20.0
MAX_FREQ = 8000.0         # = sample_rate / 2，不是 Kaldi 默认的 0→Nyquist（这里等价）
PREEMPHASIS = 0.97
WINDOW_TYPE = "hamming"   # 不是 povey！见文件头差异第 2 条

#: log 之前的下限。值取自参考实现的 `mel_floor`，
#: 它就是 float32 的机器精度 —— 用来避免 log(0) = -inf。
MEL_FLOOR = 1.192092955078125e-7

#: 少于此帧数的音频会被**补零到这么多帧**再算。短音频（如 0.2 秒）
#: 本来只有 13 帧，模型对帧数有下限要求。
MIN_NUM_FRAMES = 9

#: Kaldi 的 fbank 定义在 int16 取值范围上。输入是 [-1,1] 的浮点时，
#: 这一步不能省 —— 见文件头差异第 1 条。
INT16_SCALE = 32768.0


def pcm16_to_float(pcm):
    """int16 PCM → [-1, 1] 的 float32

    麦克风读到的就是 int16，而 `compute_fbank` 的约定与 torchaudio /
    transformers.js 一致：**输入是 [-1,1] 的浮点**，乘 32768 在函数内部做。
    这样这个函数的输入约定和它的参考实现完全一样，对拍才有意义。
    """
    return np.asarray(pcm, dtype=np.float32) / INT16_SCALE


def _mel_scale(freq):
    """Hz → mel。Kaldi 用的是 1127*ln(1+f/700)，**不是** HTK 的 2595*log10(...)"""
    return 1127.0 * np.log(1.0 + np.asarray(freq, dtype=np.float64) / 700.0)


def _triangular_filter_bank(fft_freqs, filter_freqs):
    """三角滤波器组。**两条都在 mel 域**（triangularize_in_mel_space: true）

    Kaldi 的做法是在 mel 域上算斜率，而不是在 Hz 域上算 ——
    这两者给出的滤波器形状不同，后者会让高频段的滤波器变窄。

    返回 (num_mel_filters, num_frequency_bins)。
    """
    fft_freqs = np.asarray(fft_freqs, dtype=np.float64)
    filter_freqs = np.asarray(filter_freqs, dtype=np.float64)

    diff = np.diff(filter_freqs)                       # (F-1,)
    slope = filter_freqs[None, :] - fft_freqs[:, None]  # (B, F)

    down = -slope[:, :-2] / diff[:-1]                  # (B, F-2)
    up = slope[:, 2:] / diff[1:]                       # (B, F-2)
    return np.maximum(0.0, np.minimum(down, up)).T     # (F-2, B)


def _make_window(size=FRAME_LENGTH, window_type=WINDOW_TYPE):
    """对称窗（periodic=False）

    numpy 的 `np.hamming(M)` 就是 `0.54 - 0.46*cos(2*pi*n/(M-1))`，
    与参考实现的 `generalized_cosine_window(M, 0.54)` 一致。
    """
    n = np.arange(size, dtype=np.float64)
    if window_type == "hamming":
        return (0.54 - 0.46 * np.cos(2.0 * np.pi * n / (size - 1))).astype(np.float32)
    if window_type == "hanning":
        return (0.5 - 0.5 * np.cos(2.0 * np.pi * n / (size - 1))).astype(np.float32)
    if window_type == "povey":
        hann = 0.5 - 0.5 * np.cos(2.0 * np.pi * n / (size - 1))
        return (hann ** 0.85).astype(np.float32)
    raise ValueError(f"不支持的窗类型: {window_type!r}")


#: 滤波器组只跟常数有关，建一次就够。首次调用时构造。
_BANKS_CACHE = {}


def mel_filterbank(num_mel_bins=NUM_MEL_BINS, num_freq_bins=FFT_LENGTH // 2 + 1,
                   min_freq=MIN_FREQ, max_freq=MAX_FREQ,
                   sample_rate=SAMPLE_RATE):
    """(num_mel_bins, num_freq_bins) 的投影矩阵

    num_freq_bins 是 257（= nfft/2 + 1，含 Nyquist 那一根），
    不是 Kaldi 的 256。参考实现把 Nyquist 也算进滤波器组了。
    """
    key = (num_mel_bins, num_freq_bins, min_freq, max_freq, sample_rate)
    if key in _BANKS_CACHE:
        return _BANKS_CACHE[key]

    mel_min = _mel_scale(min_freq)
    mel_max = _mel_scale(max_freq)
    # +2 是因为三角滤波器需要左右各多一个边界点
    mel_freqs = np.linspace(mel_min, mel_max, num_mel_bins + 2)

    # fft 每根 bin 的宽度。注意分母是 (num_freq_bins-1)*2 = nfft，
    # 也就是 16000/512 = 31.25 Hz —— 等价于 sample_rate/nfft
    fft_bin_width = sample_rate / ((num_freq_bins - 1) * 2)
    fft_freqs = _mel_scale(np.arange(num_freq_bins) * fft_bin_width)

    banks = _triangular_filter_bank(fft_freqs, mel_freqs).astype(np.float32)
    _BANKS_CACHE[key] = banks
    return banks


def num_frames_for(num_samples):
    """这段音频切得出多少帧

    与参考实现一致：帧数**不因 min_num_frames 而虚增**——
    音频太短时仍然是 9 帧，多出来的帧由补零填满（它们算出来是 log(MEL_FLOOR)）。
    """
    if num_samples < FRAME_LENGTH:
        return MIN_NUM_FRAMES
    return max(MIN_NUM_FRAMES, 1 + (num_samples - FRAME_LENGTH) // FRAME_SHIFT)


def compute_fbank(samples, *, remove_dc_offset=True, preemphasis=PREEMPHASIS,
                  normalize=True, window_type=WINDOW_TYPE):
    """音频 → (帧数, 80) 的 log-mel fbank

    参数
    ----
    samples
        float32，取值范围 [-1, 1]（用 `pcm16_to_float` 从 int16 转过来）。
        **不要自己先乘 32768**，函数内部会做。
    normalize
        是否减掉每个 mel bin 在时间轴上的均值（CMN）。
        **声纹用的时候必须为 True** —— 见文件头差异第 3 条。
        留出这个开关是为了让对拍测试能单独验前面几步。

    返回
    ----
    (帧数, 80) 的 float32 数组。帧数见 `num_frames_for`。
    """
    x = np.asarray(samples, dtype=np.float32).reshape(-1) * INT16_SCALE
    n = x.shape[0]
    n_frames = num_frames_for(n)

    window = _make_window(FRAME_LENGTH, window_type)
    banks = mel_filterbank()

    out = np.empty((n_frames, NUM_MEL_BINS), dtype=np.float32)

    for i in range(n_frames):
        offset = i * FRAME_SHIFT
        # 补零的帧可能整帧都在音频之外（size <= 0），那时就是一整帧零
        size = min(n - offset, FRAME_LENGTH)
        if size <= 0:
            out[i] = np.log(MEL_FLOOR)
            continue

        buf = np.zeros(FFT_LENGTH, dtype=np.float32)
        buf[:size] = x[offset:offset + size]

        if remove_dc_offset:
            # 均值只在这帧**真实存在**的样本上算，不是整帧 400 个
            buf[:size] -= buf[:size].mean()

        if preemphasis:
            # 与参考实现同序：从后往前，避免用已被改过的前一个值。
            # numpy 的切片赋值会先算右侧临时量，所以这样写是安全的。
            buf[1:size] = buf[1:size] - preemphasis * buf[:size - 1]
            buf[0] *= (1.0 - preemphasis)

        buf[:FRAME_LENGTH] *= window

        spec = np.fft.rfft(buf)                       # (257,) 复数
        power = spec.real ** 2 + spec.imag ** 2       # 功率谱，不用 abs() 省一次开方

        mel = banks @ power                           # (80,)
        out[i] = np.log(np.maximum(MEL_FLOOR, mel))

    if normalize:
        # ★ CMN：减掉每个 mel bin 在时间轴上的均值。
        # 这是参考实现里 `fbank_centering_span === null` 那个分支干的事，
        # torchaudio 的 fbank 没有对应步骤。
        out -= out.mean(axis=0, keepdims=True)

    return out
