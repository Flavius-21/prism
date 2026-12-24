"""摄像头真实帧率能力探测

背景：`camera.py` 的 `_open_device()` 只设了分辨率和 BUFFERSIZE，
**从来没设过 CAP_PROP_FPS，也没设过 FOURCC**。所以「15 帧」一直是
软件循环自己限速的结果，摄像头实际协商到多少帧是个未知数。

要把帧率提到 30，先得回答两个不能靠猜的问题：
  1. 摄像头在 720p 下**实际**能给多少帧？
  2. 如果不给 30，是不是换了 FOURCC（MJPG）就能给？
     —— 很多 USB 摄像头在 YUY2 下 720p 只能跑 5-10 帧，
        因为 YUY2 是未压缩的，USB 2.0 带宽根本不够；
        MJPG 是压缩的，同样带宽下能跑满 30。

本脚本对每种组合：打开 → 设分辨率/FOURCC/FPS → **丢弃若干帧让自动曝光稳定**
→ 再连续读 N 帧计时 → 用「实际读到的帧数 / 实际耗时」算真实帧率。
读回值 `CAP_PROP_FPS` 单独打印：它经常是驱动报的**期望值**而非实测值，
两者不一致时以实测为准。
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _console  # noqa: F401  Windows 控制台 UTF-8

import cv2  # noqa: E402

INDEX = 0
SIZE = (1280, 720)
WARMUP = 10      # 丢掉的预热帧
MEASURE = 60     # 计时读取的帧数
TIMEOUT_S = 8.0  # 单帧等待上限，防止设备卡死时脚本挂住

FOURCCS = [
    ("MJPG", cv2.VideoWriter_fourcc(*"MJPG")),
    ("YUY2", cv2.VideoWriter_fourcc(*"YUY2")),
    (None, 0),   # 不设，用驱动默认
]


def probe(label, fourcc, set_fps):
    cap = cv2.VideoCapture(INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"  {label:<26} 打不开设备")
        cap.release()
        return None

    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, SIZE[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, SIZE[1])
        if fourcc is not None:
            cap.set(cv2.CAP_PROP_FOURCC, fourcc)
        if set_fps:
            cap.set(cv2.CAP_PROP_FPS, set_fps)

        real_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        real_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        reported = cap.get(cv2.CAP_PROP_FPS)
        # 驱动回报的 FOURCC 是个整数打包，解成四字符才看得懂
        fc = int(cap.get(cv2.CAP_PROP_FOURCC))
        fc_s = "".join(chr((fc >> (8 * i)) & 0xFF) for i in range(4))

        for _ in range(WARMUP):
            cap.read()

        t0 = time.monotonic()
        got = 0
        deadline = t0 + TIMEOUT_S
        for _ in range(MEASURE):
            if time.monotonic() > deadline:
                break
            ret, _f = cap.read()
            if ret:
                got += 1
        dt = time.monotonic() - t0
    finally:
        cap.release()

    if dt <= 0 or got == 0:
        print(f"  {label:<26} 读不到帧")
        return None

    measured = got / dt
    print(f"  {label:<26} 实测 {measured:5.1f} fps   "
          f"驱动报 {reported:5.1f}   {real_w}x{real_h}   fourcc={fc_s}")
    return measured


def main():
    print("=" * 74)
    print("摄像头帧率能力探测  —— 目标 1280x720")
    print("=" * 74)
    print(f"  预热 {WARMUP} 帧后连续读 {MEASURE} 帧计时；"
          f"驱动报的 CAP_PROP_FPS 只是期望值，以实测为准")
    print()

    results = {}
    for name, fc in FOURCCS:
        for fps in (30, 0):
            label = f"{name or '默认'} / {'要30' if fps else '不限'}"
            r = probe(label, fc, fps)
            if r is not None:
                results[label] = r
        print()

    print("=" * 74)
    if not results:
        print("❌ 全部失败：摄像头可能被占用，或设备本身有问题")
        return
    best = max(results, key=results.get)
    print(f"最快组合: {best}  →  {results[best]:.1f} fps")
    if results[best] >= 28:
        print("✅ 能给到 30 帧")
    elif results[best] >= 20:
        print("⚠️  给不满 30，但明显高于当前 15 —— 按实测值设更诚实")
    else:
        print("❌ 给不了高帧率，保持 15 更稳")


if __name__ == "__main__":
    main()
