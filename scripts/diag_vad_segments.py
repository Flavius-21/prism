"""真机切段诊断 —— 「你说了几段，它切了几段」

这是 Phase 3 的验收工具。它**不写记忆、不做声纹、不转写**，只做一件事：
把麦克风 → silero → 切段器这条链跑起来，把每一段和每一帧的耗时打出来给人看。

**唯一的判据是人**：你对着麦克风说 10 句话（中间正常停顿），
然后数屏幕上切出来几段。段数明显多于 10 → `end_silence_ms` 太大或
`vad_threshold` 太低；少于 10 → 有话被吞了，多半是 `min_segment_ms` 或
`pre_roll_ms`。

★ 为什么非要真人跑一遍：`scripts/test_hearing_events.py` 那些断言喂的是
  **合成概率序列**，它验的是"状态机在给定概率下对不对"。
  它**验不了**"真语音在这套参数下会被切成几段" —— 那个问题只在真人说话时才有答案。
  这与「用户看到的指标必须从用户那一端起测」是同一条。

★ 另一个只有这里才看得到的数：**每帧耗时**。
  32ms 是硬预算 —— silero 跑不完一帧就意味着采集线程跟不上，
  而跟不上会表现为**丢帧**（队列满 → 丢最旧），不是报错。

用法：
    venv/Scripts/python.exe scripts/diag_vad_segments.py            # 说 60 秒
    venv/Scripts/python.exe scripts/diag_vad_segments.py --seconds 20
    venv/Scripts/python.exe scripts/diag_vad_segments.py --device 21
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _console  # noqa: F401  Windows 控制台 UTF-8

import numpy as np  # noqa: E402

# ★ 挑设备的判据只此一份（`scripts/_mic.py`）—— 四个诊断脚本各写各的，
#   就会出现四种"这台机器上哪个麦克风可用"，而"听不见人说话"时
#   没人知道是设备选错了还是代码坏了。
from _mic import dropped_line, pick_device  # noqa: E402
from src.audio.segmenter import CHUNK, SAMPLE_RATE, Segmenter  # noqa: E402
from src.audio.vad import SileroVad  # noqa: E402
from src.modules.microphone import microphone  # noqa: E402

OWNER = "diag_vad_segments"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=60.0, help="录多久（默认 60 秒）")
    ap.add_argument("--device", type=int, default=None, help="设备索引，默认自动挑")
    args = ap.parse_args()

    idx = pick_device(args.device)
    if idx is None:
        return 1

    print(f"\n设备 idx {idx}，采样率 {SAMPLE_RATE}Hz，帧长 {CHUNK} 点（32ms）")
    print(f"要录 {args.seconds:.0f} 秒。")

    vad = SileroVad()
    seg = Segmenter()

    # ★ 先把 session 建好，**并且单独计时**。
    # 不这么做的话，第一帧的耗时里会包含 onnx session 的创建（实测约 115ms），
    # 于是"最大耗时"那一栏报出一个看着像"某帧卡了 115ms"的数 ——
    # 而它其实与逐帧性能毫无关系。这种数比没有数更糟：它会让人去查一个不存在的问题。
    _t = time.perf_counter()
    vad.ensure_loaded()
    load_ms = (time.perf_counter() - _t) * 1000.0
    print(f"\nsilero session 建好（{load_ms:.0f}ms，一次性开销，不计入逐帧耗时）")

    print("\n" + "─" * 60)
    print("现在开始说话。**中间正常停顿**，把一句话说完再停。")
    print("说完后数一数你说了几句 —— 下面会告诉你它切了几段。")
    print("─" * 60)

    try:
        # 模块级单例，不是新造一个 `MicrophoneService()` —— 后者会开出
        # 第二条 portaudio 流（"全项目只有一处开设备"是这个项目的硬规矩）
        mic = microphone
    except Exception as e:
        print(f"✗ 麦克风不可用：{type(e).__name__}: {e}")
        return 1

    ok, msg = mic.start(device_index=idx)
    if not ok:
        print(f"✗ 启动失败：{msg}")
        return 1

    lease = mic.lease(OWNER)
    frame_ms = []
    segments = []
    probs = []
    t0 = time.monotonic()
    n_frames = 0
    n_none = 0

    try:
        while time.monotonic() - t0 < args.seconds:
            pcm = lease.read_chunk(timeout=1.0)
            if pcm is None:
                n_none += 1
                if n_none >= 5:
                    print("  ⚠ 连续 5 次读不到数据，提前结束")
                    break
                continue
            n_none = 0

            a = time.perf_counter()
            p = vad.probability(pcm)
            frame_ms.append((time.perf_counter() - a) * 1000.0)
            probs.append(p)
            n_frames += 1

            s = seg.push(p, pcm)
            if s is not None:
                segments.append(s)
                t = time.monotonic() - t0
                print(f"  [{t:6.1f}s] 段 {len(segments):2d}  "
                      f"时长 {s.duration:5.2f}s  净语音 {s.speech_seconds:5.2f}s "
                      f"({s.speech_ratio*100:4.0f}%)  {len(s.speech_spans)} 个语音区间"
                      + ("  ★截断" if s.truncated else ""))
            elif n_frames % 30 == 0:
                # 每约 1 秒给一个"还活着"的信号，免得用户以为卡住了
                bar = "█" * int(p * 20)
                print(f"  [{time.monotonic()-t0:6.1f}s] 概率 {p:4.2f} {bar:<20}",
                      end="\r")
    except KeyboardInterrupt:
        print("\n（手动停止）")
    finally:
        lease.close()
        mic.stop()

    wall = time.monotonic() - t0
    print("\n\n" + "═" * 60)
    print("结果")
    print("═" * 60)

    if not frame_ms:
        print("✗ 一帧都没读到 —— 检查麦克风是否被占用/静音")
        return 1

    fm = np.array(frame_ms)
    probs = np.array(probs)
    print(f"读了 {n_frames} 帧 = {n_frames*CHUNK/SAMPLE_RATE:.1f}s 音频，墙钟 {wall:.1f}s")
    st = lease.stats()
    print(f"  丢帧 {st['dropped']}  读超时 {n_none}  "
          f"结束时队列 {st['queued']}/{st['capacity']}")
    # 丢帧是这一节最该看的一个数：它意味着**采集线程没跟上**，
    # 而丢帧的表现不是报错，是队列里少掉几帧 —— 音频里多一个不连续点，
    # silero 会在那里给出一个假边界。所以它必须是 0。
    print("  " + dropped_line(st["dropped"]))

    print(f"\n每帧耗时：p50 {np.percentile(fm,50):.2f}ms  "
          f"p95 {np.percentile(fm,95):.2f}ms  最大 {fm.max():.2f}ms")
    p95 = np.percentile(fm, 95)
    if p95 < 10:
        print("  ✓ p95 < 10ms，32ms 的预算是宽裕的")
    elif p95 < 32:
        print(f"  ⚠ p95 {p95:.1f}ms 还在 32ms 内，但没多少余量了")
    else:
        print(f"  ✗ p95 {p95:.1f}ms **超过 32ms 的帧预算** —— "
              f"采集线程跟不上，会表现为丢帧（不是报错）")

    print(f"\n概率分布：均值 {probs.mean():.3f}  p95 {np.percentile(probs,95):.3f}  "
          f"最大 {probs.max():.3f}")
    print(f"  高于阈值 {seg.threshold} 的帧：{int((probs>=seg.threshold).sum())}/{n_frames}")

    print(f"\n★ 切出 {len(segments)} 段")
    print(f"  丢弃（净语音不足 {seg.min_speech_samples/SAMPLE_RATE*1000:.0f}ms）："
          f"{seg.n_dropped_short} 段")
    print(f"  截断（撞 {seg.max_frames*CHUNK/SAMPLE_RATE:.0f}s 上限）：{seg.n_truncated} 段")

    if segments:
        tot_seg = sum(s.duration for s in segments)
        tot_sp = sum(s.speech_seconds for s in segments)
        print(f"  段总时长 {tot_seg:.1f}s，其中净语音 {tot_sp:.1f}s "
              f"（{tot_sp/tot_seg*100:.0f}%）")

    print("\n" + "─" * 60)
    print("**请对照上面的段数：你说了几句话？**")
    print("  段数 ≈ 句数  → 参数合适")
    print("  段数 >> 句数  → 一句话被切碎了：end_silence_ms 调大，或 vad_threshold 调高")
    print("  段数 << 句数  → 有话被吞了：看上面「丢弃」的条数，"
          "min_segment_ms 调小或 pre_roll_ms 调大")
    print("─" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
