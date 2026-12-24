"""裸 cv2 读帧时序实测：cap.read() 到底是**阻塞等驱动**还是**立刻从队列返回**

## 要回答的问题

camera 模块的读循环里有这个节流：

    elapsed = time.monotonic() - t0
    if elapsed < interval:
        time.sleep(interval - elapsed)

2026-09-13 实测到**双峰**：网页帧率在 19.9 和 29.2 之间跳，不是连续分布。
20 与 30 差一个 15.6ms（Windows 计时器刻度），所以有两种可能：

  A) read() 确实按驱动节奏阻塞 ~33ms，只是偶尔略早返回几毫秒，
     于是那句 sleep(几毫秒) 被抬成 15.6ms → 33+15.6 ≈ 49ms → 20fps
  B) BUFFERSIZE=1 没生效、驱动在排队，read() 立刻返回旧帧，
     于是循环全靠软件节流，而软件节流又被粒度毁掉

A 和 B 的修法完全不同，所以必须先分开。这个脚本直接量 read() 的耗时分布。
"""

import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _console  # noqa: F401  Windows 控制台 UTF-8

import cv2  # noqa: E402

SIZE = (1280, 720)
WANT_FPS = 30
WARMUP_S = 1.5
MEASURE_S = 4.0


def measure(cap, label):
    time.sleep(WARMUP_S)
    dts = []
    t_end = time.time() + MEASURE_S
    while time.time() < t_end:
        t = time.perf_counter()
        ok, frame = cap.read()
        dt = time.perf_counter() - t
        if not ok:
            print(f"  {label}: 读到失败帧，中止")
            return
        dts.append(dt)

    dts.sort()
    n = len(dts)
    print(f"  {label}")
    print(f"    帧数 {n}，合计 {sum(dts):.2f}s → {n / sum(dts):.1f} fps")
    print(f"    read() 耗时 中位 {statistics.median(dts) * 1000:6.2f}ms  "
          f"最小 {dts[0] * 1000:6.2f}ms  最大 {dts[-1] * 1000:6.2f}ms")
    # 判据：中位数接近 33ms = 阻塞等驱动（A）；接近 0 = 从队列立刻返回（B）
    med = statistics.median(dts)
    if med > 0.020:
        print(f"    ⇒ 阻塞等驱动：read() 自己就是节拍器")
    elif med < 0.005:
        print(f"    ⇒ 立刻返回：驱动在排队，循环节奏全靠软件节流")
    else:
        print(f"    ⇒ 介于两者之间，不稳定")


def main():
    print("=" * 66)
    print(f"cap.read() 时序实测 {SIZE[0]}x{SIZE[1]} 目标 {WANT_FPS}fps")
    print("=" * 66)

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ 打不开摄像头")
        return 1

    try:
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, SIZE[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, SIZE[1])

        print(f"未设 FPS 前，驱动报的 CAP_PROP_FPS = "
              f"{cap.get(cv2.CAP_PROP_FPS):.1f}")
        measure(cap, "【不设 FPS】")

        cap.set(cv2.CAP_PROP_FPS, WANT_FPS)
        print(f"设 FPS={WANT_FPS} 后，读回 CAP_PROP_FPS = "
              f"{cap.get(cv2.CAP_PROP_FPS):.1f}")
        measure(cap, "【设 FPS=30】")
    finally:
        cap.release()
        print("摄像头已释放")
    return 0


if __name__ == "__main__":
    sys.exit(main())
