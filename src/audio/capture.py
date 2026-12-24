"""录一段 —— 「已经开着的麦克风租约」→ 一个 `Segment`

## 为什么单独一个文件

三个消费者：`/voice enroll`（`main.py`）、四个诊断脚本（`scripts/_mic.py`）、
以及**从音频文件录入**（`enroll_from_audio`）。
各写一遍的话，「每遍之间必须 reset」这类细节必然只在一处被记住，
而它忘掉的后果不是崩溃，是**第二遍开始分数虚高** —— 一个谁都查不出来的假象。

## ★ 逐帧循环只有一份

`capture_segment`（实时，收第一段就返回）与 `segment_all`（文件，收到末尾）
**共用同一个 `_drain`**。这不是为了少写几行：两条路要各自维护
「reset 的时机」「帧耗时的记录」「EOF 怎么处理」，而它们必然漂移 ——
本项目已经为"同一件事写两遍"付过多次学费（幻觉过滤写了两遍且已漂移、
TTS 夹具写了三遍）。

`test_voiceprint.py` 里有一条断言盯着 `def capture_segment(` 的**份数**，
那是"同一份东西不许有两份"这条规矩在文件级的表达。

## 它不拥有设备

只收一个租约（`MicrophoneLease` 或 `PcmLease`），不 `start()` 也不 `stop()`。
设备归谁管是 `microphone.py` 的租约机制的事（第一个租约开、最后一个关），
这里多插一手就会让「hearing 关掉时把 enroll 的麦克风也带走」这类事发生。
"""

import time

from src.audio.segmenter import SAMPLE_RATE
from src.audio.source import PcmLease, SourceExhausted


def capture_segment(lease, vad, segmenter, *, timeout=20.0, max_seconds=None,
                    on_frame=None, frame_ms=None, reset=True):
    """一直读到切出一个完整的段为止。

    Args:
        lease: `MicrophoneLease`
        vad: `SileroVad`
        segmenter: `Segmenter`
        timeout: 多久没切出完整的段就放弃。**返回 None 是正常结局** ——
                 意思是"这段时间里没听到人说话"，不是出错。
        max_seconds: 硬上限。给"一直有背景音"的场景兜底（否则永远收不了段）
        on_frame: `fn(prob, elapsed)`，画进度用
        frame_ms: 传一个 list 进来，逐帧耗时会被 append 进去（诊断要看 p95）
        reset: 是否先复位。**批量录音时必须 True**（见文件头），
               连续监听时才关掉 —— 那种场合复位等于把上一句的尾巴丢掉。
    Returns:
        `Segment` 或 None
    """
    if reset:
        # ★ silero 的内部状态（64 点上下文）和切段器的 pre_roll 都会跨遍残留。
        #   不复位的话第二遍是用第一遍的尾巴"垫"出来的，同人分数会虚高。
        segmenter.reset()
        vad.reset()

    for seg in _drain(lease, vad, segmenter, timeout=timeout,
                      max_seconds=max_seconds, on_frame=on_frame,
                      frame_ms=frame_ms):
        return seg
    return None


def _drain(lease, vad, segmenter, *, timeout=None, max_seconds=None,
           on_frame=None, frame_ms=None, clock=None):
    """逐帧读 → VAD → 切段，**产出每一个切出来的 `Segment`**。

    这是全项目唯一一份逐帧循环。两个公开入口都是它的薄壳：
    `capture_segment` 取第一个就停，`segment_all` 收完为止。

    Args:
        timeout: 墙上时间的上限（秒）。**默认 None = 不设限** —— 实时场景
                 由调用方给 20 秒，文件场景不该有它（见下）
        max_seconds: 墙上时间的硬上限，给"一直有背景音"的实时场景兜底
        clock: `fn() -> 秒`，喂给 `on_frame` 的第二个参数。**实时场景要的是
               墙上时间，文件场景要的是音频位置** —— 解码比实时快得多，
               拿墙上时间当进度条会瞬间跑满然后长时间不动

    ★ 文件场景为什么不能有墙上时间的 timeout：
      3 分钟的音频，处理要真花时间，而"多久没听到人说话"这个判据
      对文件毫无意义 —— 文件里的内容早就定好了。给文件设墙上超时，
      表现是**长音频被拦腰截断**，而它看起来像"这段录音没人说话"。
      文件的边界应该是**读到 EOF**，那是 `SourceExhausted` 的事。
    """
    t0 = time.monotonic()
    deadline = t0 + timeout if timeout is not None else None
    hard = t0 + max_seconds if max_seconds is not None else None

    while True:
        now = time.monotonic()
        if deadline is not None and now > deadline:
            return
        if hard is not None and now > hard:
            return

        try:
            pcm = lease.read_chunk(timeout=0.5)
        except SourceExhausted:
            # 文件读完了。**这是正常结局**，不是错误 —— 交给调用方
            # 决定要不要 flush 最后那一段（见 Segmenter.flush）。
            return

        if pcm is None:
            # ★ 读不到不是错。租约队列空 = 这一刻设备没给数据（或还没启动），
            #   继续等就是了 —— 超时由上面那个 deadline 管。
            #   （文件来源**不会**走这里：它读到末尾抛 SourceExhausted，
            #     因为返回 None 会让这个循环永远转下去。）
            continue

        a = time.perf_counter()
        prob = vad.probability(pcm)
        if frame_ms is not None:
            frame_ms.append((time.perf_counter() - a) * 1000.0)

        if on_frame:
            on_frame(prob, clock() if clock is not None else (now - t0))

        seg = segmenter.push(prob, pcm)
        if seg is not None:
            yield seg


def segment_all(pcm, vad, segmenter, *, max_seconds=None, on_frame=None,
                frame_ms=None, reset=True):
    """把**内存里的一整段 PCM** 切完，返回**所有**段（不是第一段）。

    实时场景第一段就是用户刚说的那句，所以 `capture_segment` 拿一个就够。
    但一个音频文件里可能有「嗯…（停顿）…今天天气不错」这种多段，
    所以要全都要 —— 由调用方去挑（挑法是调用方的事，见 `enroll.py`：
    **一个文件算一遍，段不互相印证**）。

    ★ 末尾一定要 `flush()`。收段的正常判据是 700ms 静音，而文件说完就结束了，
    没有那 700ms —— 不 flush 的话**每份音频的最后一句都会消失**，
    静默地。

    Args:
        pcm: int16 numpy 数组（16k 单声道）。用 `source.decode_to_pcm16()` 拿
        max_seconds: **音频时长**上限（秒），不是墙上时间。从源头截断，
                     所以后面的段根本不会产生
        reset: 是否先复位。默认 True —— 文件之间必须复位，理由同 `capture_segment`

    Returns:
        `[Segment, ...]`（可能为空：整段音频里没有够长的语音）
    """
    if reset:
        segmenter.reset()
        vad.reset()

    lease = PcmLease(
        pcm,
        max_samples=None if max_seconds is None
        else int(max_seconds * SAMPLE_RATE),
    )

    segs = list(_drain(lease, vad, segmenter, on_frame=on_frame,
                       frame_ms=frame_ms, clock=lease.position_seconds))

    tail = segmenter.flush()
    if tail is not None:
        segs.append(tail)

    return segs


def segment_progress_line(prob, elapsed, width=20):
    """一行进度条，给"正在听"的等待期用 —— 没有它用户不知道程序是不是卡住了。"""
    bar = "█" * int(max(0.0, min(1.0, prob)) * width)
    return f"  [{elapsed:5.1f}s] {prob:4.2f} {bar:<{width}}"
