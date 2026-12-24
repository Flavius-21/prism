"""Silero VAD —— 512 个新采样点 → 「这一段是人声的概率」

★★★ 先读这一段，它是这个文件存在的理由。

silero v5 的 ONNX 输入契约**在模型里没有任何记录**。本机这份导出
（`D:/ai-models/silero/silero_vad.onnx`，2,327,524 字节，spox 导出，
ir_version 8 / opset 16）**零 metadata**：`metadata_props` 是空的、
`doc_string` 是空的、目录里也没有 `preprocessor_config.json` 或任何 README。
所以「该喂多长」这件事只能**实测**出来 —— 而实测结果是：**配错了不报错。**

2026-09-13 实测（本机这份模型 + SAPI 合成的真语音夹具，16k）：

  | 喂进去的采样点数 | 输出概率 | 说明 |
  |---|---|---|
  | 575 | 0.0006 | **静默垃圾** —— 少一个点就完全不响应 |
  | **576** | **0.7341** | ✅ 正确 |
  | 577 | 0.7545 | ✅ |
  | 640 | 0.7654 | ✅ |
  | **512** | **0.0006** | **静默垃圾** —— 而它正是"看起来最合理"的那个数 |
  | 1088 | 抛 InvalidArgument | 唯一会响的一次 |

  同一段语音、相差 64 个采样点：一边 0.73、一边 0.0006，**中间没有任何警告**。
  这就是本项目最怕的那类静默失效 —— 不抛异常、不崩溃，只是 VAD 永远不触发、
  整条听觉流水线永远听不见，而日志里什么都看不出来。

《《 这个坑差点被固化进代码 》》
`scripts/check_audio_env.py` 原来有一条断言写的是
`check("silero 接受 512 采样点（16k 的硬要求）", 0.0 <= prob512 <= 1.0)` ——
它把「512 是对的」当成前提，而 0.0006 落在 [0,1] 里，**所以喂垃圾时它照样全绿**。
一条检查"是不是合法概率"的断言，被当成了"是不是对的概率"。已改成有牙齿的版本。

—— 模型内部结构证实了 64 这个数 ——
`sr == 16000` 那条 If 分支（`If_0_then_branch`）里有 `Constant_4 = [128]` 和
`/stft/padd = [0, 64]`；`sr == 8000` 的分支（`If_0_else_branch`）里有 `Constant_4`
但**没有** `/stft/padd`。
⇒ **16k 下必须喂 576 = 64 上下文 + 512 新采样点。**
   那 64 个是**上一块末尾的 64 个采样点**（首次调用填全零），
   官方 `OnnxWrapper` 就是 `x = cat([context, x])` 之后 `context = x[..., -64:]`。

—— 那 microphone 的 CHUNK=512 错了吗？没有 ——
麦克风交出 **512 个真实的、新的**采样点（32ms），这是对的；补那 64 个上下文是
**这一层**的责任。`microphone.py` 管设备，`vad.py` 管模型要的前处理，
两边的 512 含义不同但都对。（实测滚动上下文与每次清零的逐帧最大差只有 0.0615、
平均差 0.0012 —— 影响很小，但既然官方这么做、代价又是零，就照做。）

—— 尺度 ——
喂 **[-1, 1] 的 float32**（int16 / 32768），与 `fbank.py` 的约定一致。
实测：正确尺度下纯静音 3 秒均值 0.0037、真语音 7.3 秒均值 0.7823 ——
分离度很干净，这就是下面 `SILENCE_CEILING` / `SPEECH_FLOOR` 两个数从哪来的。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.audio.fbank import pcm16_to_float
from src.paths import SILERO_VAD_ONNX

#: 上下文长度。来自模型内部 `/stft/padd = [0, 64]`（见文件头）。
CONTEXT_SAMPLES = 64

#: 每次新喂进去的音频采样点数。**必须等于 `microphone.CHUNK`** ——
#: 麦克风一个 chunk 就是 32ms，这一层不该自己再攒帧。
WINDOW_SAMPLES = 512

#: 模型实际接受的输入长度。
MODEL_SAMPLES = CONTEXT_SAMPLES + WINDOW_SAMPLES      # 576

#: state 输入的形状。v5 是 [2, B, 128]（h/c 合一），B=1。
#: ★ 不写死成常量去构造 —— 运行时从模型自己读（见 `_load`），
#:   万一以后换成 v4 的导出，这里不会静默错下去。
_FALLBACK_STATE_SHAPE = (2, 1, 128)

#: 自检用的两个界（2026-09-13 实测：静音 0.0037 / 语音 0.7823）。
#: 留足余量，因为它们要挡的是"尺度或长度配错"这种量级的错误，
#: 不是模型精度的细微差别。
SILENCE_CEILING = 0.10
SPEECH_FLOOR = 0.45


class SileroVad:
    """silero VAD 的 onnx session 包装。

    用法（推荐走 `probability`，它自带 int16 → [-1,1] 的转换）：

        vad = SileroVad()
        prob = vad.probability(pcm_int16_512)   # → 0.0 ~ 1.0
        ...
        vad.reset()                             # 设备重开/断流之后必须调

    线程模型：**不是线程安全的**，也不打算是。它由 `hearing-capture` 这一个
    线程独占（session 的 state 是有状态的，两个线程交错喂帧会得到垃圾）。
    """

    def __init__(self, model_path=None, threads: int = 1):
        self._path = Path(model_path or SILERO_VAD_ONNX)
        self._threads = max(1, int(threads))
        self._sess = None
        self._names = {}
        self._state_shape = _FALLBACK_STATE_SHAPE
        self._state = None
        self._context = None
        self._loaded = False
        #: 统计，给 diag/status 用
        self.n_frames = 0

    # ── 生命周期 ────────────────────────────────────────────────

    @property
    def loaded(self) -> bool:
        return self._loaded

    def ensure_loaded(self) -> None:
        """第一次调用时才建 session（照项目惯例：模块注册要廉价）"""
        if self._loaded:
            return
        self._load()

    def _load(self) -> None:
        import onnxruntime as ort

        if not self._path.is_file():
            raise FileNotFoundError(f"缺 silero 模型：{self._path}")

        opts = ort.SessionOptions()
        # 照 check_audio_env.py 里验过的配置：单线程。
        # 这一层每帧只有 32ms 的预算，多线程反而在争抢中增加抖动。
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = self._threads
        self._sess = ort.InferenceSession(
            str(self._path), sess_options=opts, providers=["CPUExecutionProvider"],
        )

        ins = {i.name: i for i in self._sess.get_inputs()}
        outs = [o.name for o in self._sess.get_outputs()]

        # 按名字找，不假设顺序 —— 但**必须找得到**。
        # v4 的旧导出是 h/c 两个 state 输入；那份在这台机器上没验过，
        # 与其让它带着一个错的 state 约定静默跑，不如在这里就炸。
        if not {"input", "state", "sr"} <= set(ins):
            raise RuntimeError(
                f"这份 silero 导出的输入不是 input/state/sr，而是 {sorted(ins)}。"
                "本文件只对 2026-09-13 实测过的那份导出负责"
                "（D:/ai-models/silero/silero_vad.onnx，spox 导出，576 点输入）。"
                "换了模型必须重新实测输入长度 —— 喂错长度不会报错，只会静默算出垃圾概率。"
            )
        if len(outs) < 2:
            raise RuntimeError(f"silero 的输出应该有两个（概率 + stateN），实际 {outs}")

        # state 形状从模型读，不写死
        raw = ins["state"].shape
        self._state_shape = tuple(d if isinstance(d, int) else 1 for d in raw)
        self._names = {"input": "input", "state": "state", "sr": "sr",
                       "prob": outs[0], "state_out": outs[1]}

        self._state = np.zeros(self._state_shape, dtype=np.float32)
        self._context = np.zeros(CONTEXT_SAMPLES, dtype=np.float32)
        self._loaded = True

        # 结构自检：576 点静音必须能跑通，且给出一个合法概率。
        # ★ 这一条只能验"结构对"，验不了"行为对" —— 因为静音在**配错长度时
        #   也是低概率**（实测 0.0037 vs 0.0006，分不开）。
        #   真正的行为自检（静音低、语音高）需要真语音，在
        #   scripts/check_audio_env.py 里用 TTS 夹具做。
        p = self.feed(np.zeros(WINDOW_SAMPLES, dtype=np.float32))
        if not (0.0 <= p <= 1.0):
            raise RuntimeError(f"silero 对静音返回了 {p}，不是合法概率")

    def reset(self) -> None:
        """清空上下文与 state。

        **设备重开、断流恢复、或任何音频时间轴出现不连续之后都必须调。**
        不调的话，上一段的末尾 64 个采样点会被当成这一段的上下文 ——
        模型会以为声音是连续的，在断点附近给出一个假边界。
        """
        if not self._loaded:
            return
        self._state = np.zeros(self._state_shape, dtype=np.float32)
        self._context = np.zeros(CONTEXT_SAMPLES, dtype=np.float32)

    def close(self) -> None:
        self._sess = None
        self._loaded = False
        self._state = None
        self._context = None

    # ── 推理 ────────────────────────────────────────────────────

    def probability(self, pcm16) -> float:
        """**主入口。** 收麦克风给的 int16 512 点，返回人声概率。

        单独留这个方法而不是让调用方自己转，是为了封死一个坑：
        实测 int16 尺度（不除 32768）喂进去，模型**不报错**，
        只是给出另一个看起来也像概率的数 —— 又一个静默失效。
        调用方看不到尺度的存在，就没法配错。
        """
        return self.feed(pcm16_to_float(pcm16))

    def feed(self, samples) -> float:
        """底层入口：收 **[-1, 1] 的 float32，恰好 512 点**，返回概率。

        长度错了直接抛 —— 这是**故意的**，见文件头：喂 512 或 575 都不会报错，
        只会静默算出垃圾概率，所以长度这件事必须由我们这边自己守。
        （`microphone.py` 的 CHUNK 关卡守的是设备帧长；这一条守的是模型输入，
         两道关卡含义不同，都要有。）
        """
        self.ensure_loaded()

        chunk = np.asarray(samples)
        if not np.issubdtype(chunk.dtype, np.floating):
            raise TypeError(
                f"feed() 只收 [-1,1] 的浮点，收到 {chunk.dtype}。"
                "int16 请走 probability()，或先过 fbank.pcm16_to_float()。"
                "（int16 尺度喂进去不会报错，只会静默给出错的概率）"
            )
        chunk = chunk.astype(np.float32, copy=False).reshape(-1)
        if len(chunk) != WINDOW_SAMPLES:
            raise ValueError(
                f"silero 每次要 {WINDOW_SAMPLES} 个**新**采样点"
                f"（本层内部会再补 {CONTEXT_SAMPLES} 个上下文凑成 {MODEL_SAMPLES}），"
                f"收到 {len(chunk)}。"
                "★ 长度配错**不会报错**：实测喂 512 或 575 都只是静默返回垃圾概率"
                "（0.0006，而正确长度是 0.73），整条流水线会永远听不见 —— "
                "所以这里直接抛。"
            )

        inp = np.concatenate([self._context, chunk]).reshape(1, -1)
        out = self._sess.run(
            None,
            {
                self._names["input"]: inp,
                self._names["state"]: self._state,
                self._names["sr"]: np.array(16000, dtype=np.int64),
            },
        )

        self._state = np.asarray(out[1], dtype=np.float32)
        # 上下文 = 刚喂进去那 576 点的**末尾 64 个**（即本块的最后 64 点），
        # 照官方 OnnxWrapper 的 `self._context = x[..., -64:]`
        self._context = inp[0, -CONTEXT_SAMPLES:].copy()
        self.n_frames += 1
        return float(np.asarray(out[0]).reshape(-1)[0])

    # ── 自检 ────────────────────────────────────────────────────

    def self_check(self, speech_pcm16) -> dict:
        """拿一段**真语音**验行为是否正确。

        ★ 这个方法存在的理由：`ensure_loaded()` 里的结构自检**验不了这个**。
        配错长度时静音也是低概率（0.0037 vs 0.0006），分不开。
        只有"真语音必须高、静音必须低"才分得开 —— 而那需要真语音。

        返回 {'silence': 均值, 'speech': 均值, 'ok': bool}，不抛异常
        （它是给人看的诊断，不是断言）。
        """
        self.reset()
        silence = self._sweep(np.zeros(16000 * 2, dtype=np.int16))
        self.reset()
        speech = self._sweep(np.asarray(speech_pcm16, dtype=np.int16))
        return {
            "silence": float(np.mean(silence)) if len(silence) else 0.0,
            "speech": float(np.mean(speech)) if len(speech) else 0.0,
            "silence_max": float(np.max(silence)) if len(silence) else 0.0,
            "speech_max": float(np.max(speech)) if len(speech) else 0.0,
            "ok": (len(silence) > 0 and len(speech) > 0
                   and float(np.max(silence)) <= SILENCE_CEILING
                   and float(np.mean(speech)) >= SPEECH_FLOOR),
        }

    def _sweep(self, pcm16) -> np.ndarray:
        pcm16 = np.asarray(pcm16, dtype=np.int16).reshape(-1)
        n = len(pcm16) // WINDOW_SAMPLES
        out = np.empty(n, dtype=np.float32)
        for i in range(n):
            out[i] = self.probability(pcm16[i * WINDOW_SAMPLES:(i + 1) * WINDOW_SAMPLES])
        return out
