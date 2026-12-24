"""端到端帧率实测：摄像头模块在**带 JPEG 编码负载**下的真实推送帧率

和 `diag_camera_fps.py` 的区别：
  - diag_camera_fps.py 测的是**设备能力**（裸 cv2 读帧能跑多快）
  - 本脚本测的是**模块实际交付**的帧率，含 JPEG 编码 —— 那才是网页看到的

为什么必须分开测：JPEG 编码 1280x720 约 12-20ms，而 30fps 每帧预算只有
33ms。设备能给 30fps ≠ 端到端能交付 30fps，中间差的就是这个编码。
「改了帧率」如果只测设备侧，等于没验证。
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _console  # noqa: F401  Windows 控制台 UTF-8

from src.modules.camera import camera  # noqa: E402

WARMUP_S = 1.0
MEASURE_S = 6.0
TARGET = 30


def main():
    print("=" * 66)
    print(f"端到端帧率实测（目标 {TARGET}fps，含 JPEG 编码负载）")
    print("=" * 66)

    ok, msg = camera.start(index=0, size=(1280, 720), fps=TARGET)
    print(f"启动: {ok}  {msg}")
    if not ok:
        print("❌ 摄像头起不来，无法测")
        return 1

    try:
        time.sleep(WARMUP_S)
        idle_fps = camera.status()["fps"]
        print(f"无人观看时的采集帧率: {idle_fps:.1f} fps"
              f"   （此时不编 JPEG）")

        # 加订阅者 —— 这才是「有人在看」的真实负载
        camera.add_subscriber()   # 计数器，不发凭据；remove 也不带参数
        try:
            t0 = time.time()
            seen = 0
            last_seq = None
            last = None
            while time.time() - t0 < MEASURE_S:
                # get_jpeg() 返回 (seq, bytes)：同一个 seq 只编一次、
                # 多个观看者复用同一份 bytes，所以只能靠 seq 变化数帧
                seq, jpeg = camera.get_jpeg()
                if seq is not None and seq != last_seq:
                    last_seq = seq
                    last = jpeg
                    seen += 1
                time.sleep(0.001)
            dt = time.time() - t0
        finally:
            camera.remove_subscriber()

        deliver = seen / dt
        print(f"有人观看时的推送帧率: {deliver:.1f} fps "
              f"（{seen} 帧 / {dt:.1f} 秒）")
        print(f"JPEG 大小: {len(last) // 1024 if last else 0} KB")

        print()
        print("-" * 66)
        if deliver >= TARGET * 0.9:
            print(f"✅ 端到端稳住了 {deliver:.1f}fps —— 编码没有拖垮帧率")
            return 0
        if deliver >= TARGET * 0.6:
            print(f"⚠️  只交付 {deliver:.1f}fps，明显低于目标 {TARGET} —— "
                  f"瓶颈在 JPEG 编码，不在设备")
            return 1
        print(f"❌ 只交付 {deliver:.1f}fps，编码把帧率拖垮了")
        return 1
    finally:
        camera.stop()
        print("已停止，摄像头已释放")


if __name__ == "__main__":
    sys.exit(main())
