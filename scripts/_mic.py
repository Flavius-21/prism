"""真机诊断共用的录音部分 —— 挑设备 + 「录一句，返回 Segment」

## 为什么有这个文件

`diag_vad_segments` / `diag_voiceprint` / `diag_asr_quality` / `diag_wake_word`
四个诊断脚本都要做同一件事：开麦克风 → silero → 切段 → 拿到一段音频。
「同一份东西写两遍就会漂移」（`_tts.py` 是第一次，这是第二次），
而这里漂移的后果比 TTS 夹具严重得多：

★ **设备挑选里那个环回陷阱的判据必须只有一份。**
这台机器上「立体声混音」是 ACTIVE 的（录的是扬声器输出，不是麦克风）。
四个脚本各写各的挑选逻辑，就会给出四种不同的"这台机器上哪个麦克风可用" ——
于是某个诊断脚本"听不见人说话"时，没人知道是麦克风选错了还是代码坏了。

## 为什么不用 MicrophoneService 的常驻循环

诊断脚本要的是**一次一段**，而常驻模块要的是**一直听**。
把前者做成后者会引入一堆与诊断无关的状态（租约、线程、冷却）。
这里只是把「开设备 → 读帧 → silero → 切段」这条链包成 `Recorder`，
会话结束时整个拆掉 —— 与 `hearing.py` 的常驻循环是**两件事**，不要合并。
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.audio.capture import capture_segment  # noqa: E402
from src.audio.segmenter import CHUNK, SAMPLE_RATE, Segmenter  # noqa: E402
from src.audio.vad import SileroVad  # noqa: E402
from src.modules.microphone import microphone  # noqa: E402


def pick_device(explicit=None, *, quiet=False):
    """挑一个能用的输入设备。返回 index，或 None（并已打印原因）。

    判据两条，都来自 `check_audio_env.py` 第 4 节的实测：
    `supports_16k_mono`（端点在 16k 单声道上真的能开）+
    **不是环回端点**（`looks_like_loopback`）。
    """
    if explicit is not None:
        return explicit

    devices = MicrophoneService.list_devices()
    usable = [d for d in devices if d["supports_16k_mono"] and not d["looks_like_loopback"]]
    traps = [d for d in devices if d["looks_like_loopback"]]
    if traps and not quiet:
        print("⚠ 发现疑似环回端点（录的是扬声器输出，不是麦克风）：")
        for d in traps:
            print(f"     [{d['index']:2}] {d['name']}")
    if not usable:
        print("✗ 没有可用的 16k 单声道输入设备")
        print("  跑 venv/Scripts/python.exe scripts/check_audio_env.py 看第 4 节")
        return None
    d = next((x for x in usable if x["is_default"]), usable[0])
    return d["index"]


class Recorder:
    """开一次设备，然后反复「录一句」。

    用法：

        with Recorder() as rec:
            seg = rec.record(timeout=20)

    `record()` 返回 `Segment` 或 None（超时/没听到人说话）。
    最后一段的逐帧耗时与丢帧数在 `rec.last_stats` 里。
    """

    def __init__(self, device_index=None, owner="diag", vad=None):
        self.device_index = device_index
        self.owner = owner
        self._vad = vad
        self._mic = None
        self._lease = None
        self._seg = None
        self.last_stats = {}

    # ── 生命周期 ──────────────────────────────────────────────

    def start(self, *, quiet=False):
        idx = pick_device(self.device_index, quiet=quiet)
        if idx is None:
            return False
        self.device_index = idx

        self._vad = self._vad or SileroVad()
        # ★ session 先建好并**单独计时**：不这么做，第一帧的耗时里会混进
        #   onnx 的建会话开销（实测约 115ms），于是"最大耗时"那一栏报出一个
        #   看着像"某帧卡了 115ms"的假问题。（`diag_vad_segments.py` 踩过。）
        self._vad.ensure_loaded()

        try:
            # ★ 用模块级的单例（`microphone.py` 末尾那个），不是新造一个
            #   `MicrophoneService()` —— 后者会开出**第二条 portaudio 流**，
            #   而"全项目只有一处开设备"是这个项目的硬规矩（租约机制就是为它建的）。
            self._mic = microphone
            ok, msg = self._mic.start(device_index=idx)
        except Exception as e:
            print(f"✗ 麦克风不可用：{type(e).__name__}: {e}")
            return False
        if not ok:
            print(f"✗ 启动失败：{msg}")
            return False

        self._lease = self._mic.lease(self.owner)
        self._seg = Segmenter()
        return True

    def close(self):
        if self._lease is not None:
            self._lease.close()
            self._lease = None
        if self._mic is not None:
            self._mic.stop()
            self._mic = None

    def __enter__(self):
        if not self.start():
            raise RuntimeError("麦克风起不来，见上面的输出")
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    # ── 录一段 ────────────────────────────────────────────────

    def record(self, *, timeout=20.0, on_frame=None, max_seconds=None):
        """等到切出一段为止。返回 `Segment` 或 None。

        Args:
            timeout: 多久还没切出完整段就放弃（**没听到人说话**的正常结局）
            on_frame: `fn(prob, elapsed)`，画进度用
            max_seconds: 硬上限，超过也放弃（给"一直有背景音"的场景兜底）
        """
        if self._lease is None:
            raise RuntimeError("Recorder 还没 start()")

        frame_ms = []
        seg = capture_segment(self._lease, self._vad, self._seg,
                              timeout=timeout, max_seconds=max_seconds,
                              on_frame=on_frame, frame_ms=frame_ms)
        st = self._lease.stats()
        self.last_stats = {
            "n_frames": len(frame_ms),
            "audio_seconds": len(frame_ms) * CHUNK / SAMPLE_RATE,
            "frame_ms": frame_ms,
            "dropped": st.get("dropped", 0),
        }
        return seg


def frame_timing_line(frame_ms):
    """把逐帧耗时打成一行。**p95 是这里唯一值得看的数** ——
    32ms 是硬预算，超过就意味着采集跟不上，而跟不上表现为丢帧（不是报错）。"""
    if not frame_ms:
        return "（没有帧）"
    import numpy as np

    fm = np.array(frame_ms)
    return (f"p50 {np.percentile(fm,50):.2f}ms  "
            f"p95 {np.percentile(fm,95):.2f}ms  最大 {fm.max():.2f}ms")


def dropped_line(dropped):
    if not dropped:
        return "✓ 丢帧 0"
    return (f"✗ 丢了 {dropped} 帧 —— 音频里会多出 {dropped} 个不连续点，"
            f"silero 可能在那里给出假边界")
