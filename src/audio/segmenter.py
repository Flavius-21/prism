"""切段器 —— 概率序列 → 语音段。**纯状态机，不 import 任何重库。**

这个文件是整条听觉流水线里唯一能用**合成数据**测的部件，所以它必须能独立 import：
不碰 onnxruntime、不碰 pyaudio、不开线程。`scripts/test_hearing_events.py`
喂进去的是**概率序列**，不是音频 —— 要验的东西不在模型里，
喂真音频只会把逻辑埋进模型精度的噪声里。

（照 `test_vision_events.py` 的做法：那轮也是喂合成的人脸检测结果，不是真图。）

★★ 一个必须写下来的判断：`min_segment_ms` 按**净语音**算，不按段长算。

"显然"的读法是按段长（"多短的段算不是说话"）。**那样写出来的是死代码。**
算一下：VAD 要连续 `start_hits`（3 帧 = 96ms）才肯起段，收段又得等
`end_silence_ms`（700ms）静音 —— 所以**每一个段的总长都 ≥ 796ms**，
而闸门是 350ms：它一次都不可能响。

按净语音算才有牙齿。真实场景正是这样：
    300ms 前置静音 + 50ms 咳嗽 + 700ms 拖尾 = 段长 1050ms、净语音 50ms
按段长判 → 放行（咳嗽被送去 Whisper）；按净语音判 → 挡下。
这也让 `min_segment_ms`(350) 与 `min_asr_segment_ms`(500) 的关系说得通了：
前者是"这算不算一次说话"，后者是"够不够送进 Whisper"。

★★ 第二个要写下来的性质：**只在状态迁移时 emit。**

视觉那轮的去重有三层，中间那层（`self._present` 那个 dict）存在是因为
**帧是连续的**（5fps），必须有个地方把成千上万帧压成"出现/离开"两个迁移。
音频这一层是**免费**的：`push()` 一帧最多返回一个 `Segment`，
且只在段真正收尾时返回。这条性质**由本文件的接口形状保证** ——
不需要再补一层，补了才是多余的。后面的人看到 vision 有三层、
这里只有两层时，别以为漏了一层。
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from src.config import get_config
from src.modules.microphone import CHUNK, SAMPLE_RATE

#: 本文件消费的配置键。**只列它自己用的** ——
#: `hearing.py` 有它自己那份，两边不重叠所以不会漂移。
SEGMENTER_DEFAULTS = {
    "vad_threshold": 0.5,        # silero 概率 >= 此值算"这一帧是人声"
    "start_hits": 3,             # 连续几帧才起段（3 × 32ms = 96ms）
    "end_silence_ms": 700,       # **最敏感的一项**，见 `DEFAULTS` 下面的说明
    "pre_roll_ms": 300,          # 段起点往前回退多少 —— 没有它会吃掉第一个字
    "min_segment_ms": 350,       # 净语音下限（**不是段长**，见文件头）
    "max_segment_seconds": 15,   # 硬上限。没有它，持续音源让段长无上限
}


def _cfg():
    merged = dict(SEGMENTER_DEFAULTS)
    user = get_config("hearing") or {}
    for k, v in user.items():
        if k in merged and v is not None:
            merged[k] = v
    return merged


def _frames(ms, sample_rate=SAMPLE_RATE, chunk=CHUNK):
    """毫秒 → 帧数，**向上取整**。

    向上取整是故意的：`end_silence_ms` 宁可多等一帧也不要早切
    （早切会把唤醒词切成两段，而那是本轮最贵的失败模式）；
    `pre_roll_ms` 同理，宁可多回退一帧也不要丢掉第一个字。
    700ms → 22 帧（704ms）；300ms → 10 块（320ms）。
    """
    return max(1, int(math.ceil(ms * sample_rate / 1000.0 / chunk)))


@dataclass
class Segment:
    """一段切好的语音。

    ★★ `pcm` 与 `speech_spans` 是**两个不同的东西，各有各的消费者**，
    合并不是简化，是引入 bug：

    - `pcm` —— 完整段（含 pre_roll 与拖尾静音）→ **给 Whisper**。
      Whisper 喜欢上下文，多几百毫秒静音无害。
    - `speech_spans` —— VAD 判为人声的采样点区间 → **给声纹**。

    为什么声纹绝不能吃整段：2026-09-13 实测（WeSpeaker resnet34 + 自写 fbank），
    喂带静音的整段时**异人余弦高达 0.878** —— 高过任何合理阈值，
    声纹闸门会直接放行陌生人，而且不报错、不崩溃、日志里看不出任何异常。
    机理是静音经 CMN 后不是零而是一个**与说话人无关的固定方向**，
    时间平均里静音帧越多，所有人的嵌入越被拉向同一个点
    （纯静音两次嵌入的余弦恰好 1.000000）。
    只喂净语音时异人余弦降到 0.319。

    ⇒ 这就是 `speech_pcm()` 存在的理由：**它是声纹唯一的入口**，
      没有"传整段"这条路可走。
    """

    #: 完整段（int16，与麦克风同格式）
    pcm: np.ndarray
    #: VAD 判为人声的区间，**相对 pcm 起点**的 (start, end) 采样点，左闭右开
    speech_spans: list = field(default_factory=list)
    #: 整段在音频流里的绝对起点采样号（用于排查"这句是什么时候说的"）
    start_sample: int = 0
    #: 收尾原因：'silence' 正常收 / 'max_length' 撞上限强收
    reason: str = "silence"
    #: 净语音采样点数（= speech_spans 的总长）
    n_speech_samples: int = 0

    @property
    def n_samples(self) -> int:
        return int(len(self.pcm))

    @property
    def duration(self) -> float:
        """段长（秒）。**含**前置与拖尾静音。"""
        return len(self.pcm) / SAMPLE_RATE

    @property
    def speech_seconds(self) -> float:
        """**净语音**时长（秒）。闸门与声纹都必须用这个，不是 `duration`。"""
        return self.n_speech_samples / SAMPLE_RATE

    @property
    def speech_ratio(self) -> float:
        """净语音占比。声纹录入的质量判据要用它。"""
        return self.n_speech_samples / len(self.pcm) if len(self.pcm) else 0.0

    @property
    def truncated(self) -> bool:
        return self.reason == "max_length"

    def speech_pcm(self) -> np.ndarray:
        """**只**返回 VAD 判为人声的样本，按时间顺序拼起来。

        ★ 声纹唯一的入口。不要绕过它去用 `self.pcm` —— 见 `Segment` 的文档。
        """
        if not self.speech_spans:
            return self.pcm[:0]
        return np.concatenate([self.pcm[s:e] for s, e in self.speech_spans])

    def to_dict(self) -> dict:
        return {
            "start_sample": self.start_sample,
            "n_samples": self.n_samples,
            "duration": round(self.duration, 3),
            "speech_seconds": round(self.speech_seconds, 3),
            "speech_ratio": round(self.speech_ratio, 3),
            "n_spans": len(self.speech_spans),
            "reason": self.reason,
        }


class Segmenter:
    """概率序列 → 语音段。

    两个缓冲区，**两个都用**（不是一个的退化情形）：

    - **段起点之前**用环形缓冲（`pre_roll_chunks` 帧的 deque，在 IDLE 态持续滚动）。
      段开始时整个倒进累积器 —— 这就是"起点回退"。
    - **段开始之后**用线性 list：段长 1–15 秒差 15 倍，
      预分配要么浪费要么截断。

    状态：

        IDLE  ──连续 start_hits 帧过阈值──▶  SPEECH  ──连续 end_silence 帧静音──▶  收段
         ▲                                    │
         └────────── 清空累积器 ◀─────────────┴──── 段长撞 max_segment_seconds 也强收

    每帧 `push()` 最多产出一个 `Segment`，且只在**收段那一刻**产出。
    """

    def __init__(self, cfg=None, sample_rate=SAMPLE_RATE, chunk=CHUNK):
        c = dict(SEGMENTER_DEFAULTS)
        for k, v in (cfg or _cfg()).items():
            if k in c and v is not None:
                c[k] = v

        self.sample_rate = int(sample_rate)
        self.chunk = int(chunk)
        self.threshold = float(c["vad_threshold"])
        self.start_hits = max(1, int(c["start_hits"]))
        self.end_frames = _frames(c["end_silence_ms"], self.sample_rate, self.chunk)
        self.pre_chunks = _frames(c["pre_roll_ms"], self.sample_rate, self.chunk)
        self.max_frames = max(1, int(math.ceil(
            float(c["max_segment_seconds"]) * self.sample_rate / self.chunk)))
        # ★ 净语音下限，不是段长下限 —— 见文件头
        self.min_speech_samples = max(1, int(round(
            float(c["min_segment_ms"]) * self.sample_rate / 1000.0)))

        self.reset()
        #: 统计
        self.n_segments = 0
        self.n_dropped_short = 0
        self.n_truncated = 0

    # ── 状态 ────────────────────────────────────────────────────

    def reset(self):
        """清空一切，**包括采样计数**。

        **设备断流/重开之后必须调** —— 否则上一段音频会和新的拼在一起，
        在断点处给出一个假边界。

        ★ 收段**不走这里**，走 `_clear()`。收段必须保留 `_n`，
        否则每段的 `start_sample` 都从 0 重新数 —— 那是一个静默的时间轴错位：
        段本身切得对、概率也对，只有"这句是什么时候说的"全错。
        """
        self._n = 0
        self._clear()

    def _clear(self):
        """收完一段后清空累积器，**保留 `_n`**（见 `reset()`）。"""
        self._state = "idle"
        self._recent = deque(maxlen=self.pre_chunks)
        self._pending = []                # 连击中的块（还没确认起段）
        self._hits = 0
        self._acc = []
        self._acc_start = 0
        self._spans = []
        self._span_start = None
        self._sil = 0
        #: 本段已经吃了多少帧。**不能用 `len(self._acc)` 代替** ——
        #: 不喂 PCM 的纯逻辑模式下 `_acc` 恒为空，那个判据会永远不成立，
        #: 于是"撞上限强收"这条路径在测试里根本走不到。
        self._seg_frames = 0

    @property
    def in_speech(self) -> bool:
        return self._state == "speech"

    def stats(self) -> dict:
        return {
            "state": self._state,
            "n_segments": self.n_segments,
            "n_dropped_short": self.n_dropped_short,
            "n_truncated": self.n_truncated,
            "end_frames": self.end_frames,
            "pre_chunks": self.pre_chunks,
            "max_frames": self.max_frames,
            "min_speech_samples": self.min_speech_samples,
        }

    # ── 主循环 ──────────────────────────────────────────────────

    def push(self, prob: float, chunk=None):
        """喂一帧。返回 `Segment` 或 None。

        `prob` 是这一帧的人声概率；`chunk` 是这一帧的 PCM
        （不传则只跑状态机、不累积音频 —— 纯逻辑测试用得上）。
        """
        if chunk is not None:
            chunk = np.asarray(chunk)
            if len(chunk) != self.chunk:
                raise ValueError(
                    f"切段器每帧要 {self.chunk} 个采样点，收到 {len(chunk)}。"
                    "帧长不一致会让时间轴静默错位。")

        seg = None
        if self._state == "idle":
            seg = self._push_idle(prob, chunk)
        else:
            seg = self._push_speech(prob, chunk)

        self._n += self.chunk
        return seg

    def flush(self):
        """把**正在说、还没等到静音**的那一段收出来。返回 `Segment` 或 None。

        ★★ 为什么必须有它 —— 这是"每份上传音频的最后一句都会消失"那个 bug

        收段的正常判据只有一条：**静音够了**（`end_silence_ms` = 700ms）。
        实时监听时这没问题，人总会停下来。但**文件是有尽头的**：
        上传一段录音，用户说完了就按停止，后面没有那 700ms 静音。
        于是最后一段永远等不到收段条件 —— 而这不是边界情况，
        **"说完就停"是最常见的那种录音**。

        失败方式是完全静默的：文件里明明有 3 句话，程序只报 2 句，
        不报错、不警告、日志里看不出异常。而且丢的恰好是最后一句
        （内容上往往是最完整的那一句）。

        收尾原因记 `"eof"`，与撞上限的 `"max_length"` 分开：
        **EOF 收尾不算截断**（`Segment.truncated` 只看 max_length）——
        我们无从知道音频是"说完了"还是"被切断了"，而"说完了"是常态，
        把常态标成截断会让这个标记失去意义。

        质量闸门（净语音下限）照常生效 —— 走的是同一个 `_finalize`。
        """
        if self._state != "speech":
            return None
        return self._finalize("eof")

    def _push_idle(self, prob, chunk):
        if prob >= self.threshold:
            self._hits += 1
            if chunk is not None:
                self._pending.append(chunk)
            if self._hits >= self.start_hits:
                return self._enter_speech()
            return None

        # 连击断了：这几块降级成普通历史（它们也可能是"下一个真段"的 pre_roll）
        if self._hits:
            self._hits = 0
            if chunk is not None:
                self._recent.extend(self._pending)
                self._pending = []
        if chunk is not None:
            self._recent.append(chunk)
        return None

    def _enter_speech(self):
        hits = self._hits
        n_recent = len(self._recent) if self._recent else 0
        # 段起点 = 第一个命中帧的绝对位置 − 环形缓冲里的块数
        # （第一个命中帧是 _pending 里的第 0 块；当前块是最后一帧，
        #   它的起点是 self._n，所以往前 (hits-1) 块）
        first_hit = self._n - (hits - 1) * self.chunk
        self._acc_start = first_hit - n_recent * self.chunk

        self._acc = list(self._recent) + list(self._pending)
        self._recent.clear()
        self._pending = []
        self._hits = 0
        self._spans = []
        self._span_start = first_hit
        self._sil = 0
        self._seg_frames = hits          # 起段这几帧本身就是语音，已经吃进来了
        self._state = "speech"
        return None

    def _push_speech(self, prob, chunk):
        if chunk is not None:
            self._acc.append(chunk)
        self._seg_frames += 1

        if prob >= self.threshold:
            self._sil = 0
            if self._span_start is None:
                self._span_start = self._n
        else:
            if self._span_start is not None:
                self._spans.append((self._span_start, self._n))
                self._span_start = None
            self._sil += 1

        hit_max = self._seg_frames >= self.max_frames
        if self._sil >= self.end_frames or hit_max:
            # 撞上限优先报 max_length：正常收段的判据是"静音够了"
            reason = "max_length" if hit_max else "silence"
            return self._finalize(reason)
        return None

    def _finalize(self, reason):
        if self._span_start is not None:
            self._spans.append((self._span_start, self._n + self.chunk))

        n_speech = int(sum(e - s for s, e in self._spans))

        # ★ 闸门：按**净语音**判，不按段长 —— 见文件头。
        # 放在拼音频之前，所以**不喂 PCM 的纯逻辑模式也走这条闸门**
        # （否则纯逻辑测试会测不到它，而那正是这个文件唯一能测的地方）。
        if n_speech < self.min_speech_samples:
            self.n_dropped_short += 1
            self._clear()
            return None

        if self._acc:
            pcm = np.concatenate(self._acc)
            rel = [(max(0, s - self._acc_start), min(len(pcm), e - self._acc_start))
                   for s, e in self._spans]
            rel = [(s, e) for s, e in rel if e > s]
        else:
            # 纯逻辑模式：只报"这一段该收了"，不带音频
            pcm = np.empty(0, dtype=np.int16)
            rel = []

        seg = Segment(pcm=pcm, speech_spans=rel, start_sample=self._acc_start,
                      reason=reason, n_speech_samples=n_speech)
        self.n_segments += 1
        if reason == "max_length":
            self.n_truncated += 1
        self._clear()
        return seg
