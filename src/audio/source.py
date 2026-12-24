"""音频文件 → PCM —— 让"上传一个音频文件"和"对着麦克风说话"走同一条路

## 为什么这么切

`capture.py` 的逐帧循环与数据来源之间只隔着一个**两方法的鸭子接口**：

    read_chunk(timeout) -> int16 数组 或 None
    close()

麦克风那边是 `MicrophoneLease`。这里是 `PcmLease` —— 同样的两个方法，
只不过数据来自内存里的一个数组而不是声卡。于是**整条 VAD → 切段 →
声纹/转写的流水线一个字都不用改**，包括那条硬约束「声纹只喂净语音」
（它是 `Segment` 上的性质，与音频从哪来无关）。

## ★ 字节进内存，不落盘

`decode_to_pcm16(bytes)` 用 `av.open(io.BytesIO(...))` 解码。
用户要的是"原文件处理完即删"，这里做到的是"**从来没写过**" ——
没有临时文件，也不会有临时文件泄漏在 C 盘的 TEMP 里。

## ★★ EOF 必须抛异常，不能返回 None

`capture.py` 里对 `read_chunk` 返回 None 的处理是 `continue`，注释写得很清楚：
"读不到不是错，这一刻设备没给数据，继续等就是了"。对麦克风这是对的。

但文件**有尽头**。如果读到末尾也返回 None，那个循环会永远转下去 ——
不是报错，是**卡死**，而且 CPU 跑满。所以这里读到末尾抛 `SourceExhausted`，
由 `_drain` 捕获后正常收尾。

同一个 `None` 在两个数据源上必须有两种含义，这是它们唯一的实质差别，
所以它值得一个显式的异常类型而不是一个布尔标志。
"""

import io

import numpy as np

from src.audio.segmenter import CHUNK, SAMPLE_RATE

#: 单个文件解码后的上限（秒）。防止用户拖进一个 3 小时的录音把内存吃光。
#: int16 单声道 16k 下 30 分钟约 57MB —— 在可接受范围内。
MAX_AUDIO_SECONDS = 1800


class SourceExhausted(Exception):
    """音频读到末尾了。

    **不是错误**，是正常结局 —— `_drain` 捕获它就当作"这段听完了"。
    之所以用异常而不是返回 None：见文件头，None 在麦克风那边表示
    "这一刻没数据，继续等"，两者混用会让循环永远转下去。
    """


def decode_to_pcm16(data, *, sample_rate=SAMPLE_RATE, max_seconds=None):
    """音频文件的字节 → 16k 单声道 int16 numpy 数组

    Args:
        data: 文件内容（mp3 / wav / m4a / ogg / flac … 由 PyAV 决定）
        sample_rate: 目标采样率。**不要改** —— VAD 与声纹都按 16k 建模
        max_seconds: 时长上限，默认 `MAX_AUDIO_SECONDS`

    Raises:
        ValueError: 不是能解码的音频、里面没有音轨、或超长
    """
    import av

    if not data:
        raise ValueError("这是个空文件，里面没有音频数据")

    limit = MAX_AUDIO_SECONDS if max_seconds is None else float(max_seconds)

    try:
        container = av.open(io.BytesIO(data))
    except Exception as e:                              # noqa: BLE001
        raise ValueError(f"这不是能解码的音频文件：{e}") from e

    try:
        if not container.streams.audio:
            raise ValueError("这个文件里没有音轨"
                             "（只支持音频；视频文件请先取出声音）")

        # 重采样到 VAD/声纹要的格式。PyAV 的 resampler 会缓存不足一帧的
        # 余量，**末尾必须用 resample(None) 冲出来** —— 不冲的话每次解码
        # 都会少最后几十毫秒（对 1 秒的唤醒词那就是 3%）。
        resampler = av.AudioResampler(format="s16", layout="mono",
                                      rate=sample_rate)
        parts = []
        n = 0
        cap = int(limit * sample_rate)

        def _take(frames):
            nonlocal n
            for r in frames:
                arr = np.frombuffer(r.to_ndarray().tobytes(), dtype=np.int16)
                if arr.size:
                    parts.append(arr)
                    n += arr.size

        for frame in container.decode(audio=0):
            _take(resampler.resample(frame))
            if n > cap:
                raise ValueError(
                    f"音频超过 {limit/60:.0f} 分钟的上限"
                    f"（这个限制是防止一次把内存吃光）—— 请截取本人说话的那一段")
        _take(resampler.resample(None))

    except ValueError:
        raise
    except Exception as e:                              # noqa: BLE001
        raise ValueError(f"解码这个音频时出错：{e}") from e
    finally:
        container.close()

    if not parts:
        raise ValueError("这个音频里没有解出任何采样点（可能是空音轨）")

    return np.concatenate(parts).astype(np.int16)


class PcmLease:
    """一段内存里的 PCM，装成 `MicrophoneLease` 的样子

    `read_chunk` 每次给**恰好** `chunk` 个采样点 —— 切段器对帧长有硬要求
    （见 `Segmenter.push` 里的 ValueError）。末尾不足一帧的余数**丢弃**，
    不补零：补零会喂一帧假静音给 VAD，而静音在声纹里是个"把所有人拉向
    同一点"的固定点（见 `voiceprint.py` 文件头），宁可少 32ms。
    """

    def __init__(self, pcm, *, chunk=CHUNK, max_samples=None):
        self._pcm = np.asarray(pcm, dtype=np.int16).reshape(-1)
        self.chunk = int(chunk)
        self._pos = 0
        if max_samples is not None:
            self._pcm = self._pcm[:int(max_samples)]
        #: 因为不足一帧而被丢掉的采样点数（诊断要看）
        self.dropped_tail = len(self._pcm) % self.chunk

    # ── MicrophoneLease 的鸭子接口 ──

    def read_chunk(self, timeout=None):
        """下一帧。读完抛 `SourceExhausted`。

        `timeout` 收下但**忽略** —— 内存读取不会阻塞。留着是为了和
        `MicrophoneLease` 同形，让 `_drain` 不必区分两种来源。
        """
        end = self._pos + self.chunk
        if end > len(self._pcm):
            raise SourceExhausted()
        out = self._pcm[self._pos:end]
        self._pos = end
        return out

    def close(self):
        """同形接口，**故意什么都不做**。

        内存里的数组没有句柄要释放。而"关闭 = 读到末尾"在这里反而是错的：
        `position_seconds()` 会被进度条读，把位置推到末尾会让它在关闭的
        瞬间跳到 100% —— 一个凭空多出来的读数。
        """
        pass

    # ── 给调用方看的 ──

    def position_seconds(self):
        """已读到的**音频**位置（秒）。

        ★ 这是文件场景下真正的"进度" —— 不是墙上时间。解码比实时快得多，
          用墙上时间当进度条会瞬间跑满然后长时间不动。
        """
        return self._pos / float(SAMPLE_RATE)

    @property
    def duration_seconds(self):
        return len(self._pcm) / float(SAMPLE_RATE)
