"""网页影像流帧率实测 —— 真正走 /stream 端点，用 HTTP 客户端数帧

## 和 diag_stream_fps.py 的区别（这个区别害过一次人）

  diag_stream_fps.py   测 camera 模块**产出** JPEG 的速率（get_jpeg() 紧循环）
  本脚本               测浏览器**拿到**的帧率（GET /stream，过真实 HTTP）

2026-09-13 实测：前者 29.7fps，后者只有 14.9fps —— 差整整一倍。
原因是 /stream 每轮 `await asyncio.sleep(STREAM_INTERVAL)`，一轮最多推一帧，
而当时 STREAM_INTERVAL 还是 1/15。**摄像头提速对这个数字毫无影响。**

那次教训：改完帧率只测设备侧、报了「端到端 30fps」，而用户打开网页
一帧都不会变快。所以本脚本存在的意义就是 —— 用户问「网页帧率能不能到 30」，
唯一算数的是**这里**的数字，模块侧的漂亮数字不算数。
"""

import http.client
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _console  # noqa: F401  Windows 控制台 UTF-8
import _sandbox  # noqa: E402

_sandbox.use_temp_state("diag_web_stream")   # 不动用户真实的模块开关

from src.modules import register_builtin  # noqa: E402
from src.modules.camera import camera  # noqa: E402
from src.modules.manager import manager  # noqa: E402
from src.modules.web_ui import BIND_HOST, port_in_use  # noqa: E402

PORT = 8765
BOUNDARY = b"--frame\r\n"
WARMUP_S = 2.5
MEASURE_S = 6.0
TARGET = 30


def count_frames(resp, seconds):
    """从 MJPEG 响应里数帧，返回 (帧数, 字节数, 实际秒数, 中途设备帧率)

    按 multipart 边界数，而不是按 JPEG 的 FFD8 —— 边界是协议层的事实，
    不会像 FFD8 那样有「恰好出现在图像数据里」的理论风险。

    设备帧率在**测量中途**取样：status()["fps"] 是 30 帧滑动窗口，
    在测量结束后才读会混进「订阅者刚断开」那一段，读出一个比交付还低的
    数（实测出现过 -8.4% 的负丢帧率）。中途取样才是同一负载下的对照。
    """
    buf = b""
    frames = 0
    total = 0
    mid_fps = 0.0
    t0 = time.time()
    mid_mark = seconds / 2

    while True:
        elapsed = time.time() - t0
        if elapsed >= seconds:
            break
        if mid_fps == 0.0 and elapsed >= mid_mark:
            mid_fps = camera.status()["fps"]

        # read1：有数据就返回，不等满 amt。MJPEG 是无长度流（uvicorn 用
        # chunked 编码），read(amt) 会一直等满 amt 才回来，计时就不准了
        chunk = resp.read1(8192)
        if not chunk:
            break
        total += len(chunk)
        buf += chunk

        while True:
            i = buf.find(BOUNDARY)
            if i < 0:
                # 只留 len(BOUNDARY)-1 字节的尾巴：边界可能正好被切在
                # 两次 read 中间，整段丢掉会漏数一帧
                buf = buf[-(len(BOUNDARY) - 1):]
                break
            frames += 1
            buf = buf[i + len(BOUNDARY):]

    return frames, total, time.time() - t0, mid_fps


def main():
    print("=" * 66)
    print(f"网页影像流实测：GET http://{BIND_HOST}:{PORT}/stream"
          f"（目标 {TARGET}fps）")
    print("=" * 66)

    if port_in_use(BIND_HOST, PORT):
        print(f"❌ {PORT} 已被占用 —— agent 是不是正在跑？先退掉再测")
        return 1

    register_builtin()

    ok, msg = camera.start(index=0, size=(1280, 720), fps=TARGET)
    print(f"摄像头: {ok}  {msg}")
    if not ok:
        print("❌ 摄像头起不来，测不了真实帧率")
        return 1

    try:
        ok, msg = manager.start("web")
        print(f"网页   : {ok}  {msg}")
        if not ok:
            return 1

        time.sleep(WARMUP_S)

        # 无人观看时 camera 不编 JPEG，这个数字只是设备采集能力
        # 注意：status()["fps"] 是**30 帧滑动窗口**的估计，窗口填满前会被
        # 启动时的慢帧拉低。实测过一次 1 秒就取，读出 20.0fps，而同一轮
        # 网页明明收到了 28.6fps —— 交付高于产出，说明这个数才是假的。
        # 所以预热要够长（WARMUP_S=2.5），并且它只是参考值。
        idle_fps = camera.status()["fps"]

        conn = http.client.HTTPConnection(BIND_HOST, PORT, timeout=15)
        conn.request("GET", "/stream")
        resp = conn.getresponse()
        print(f"响应   : HTTP {resp.status} {resp.reason}  "
              f"content-type={resp.getheader('content-type')}")
        if resp.status != 200:
            print(f"❌ /stream 没回 200")
            return 1

        frames, total, dt, loaded_fps = count_frames(resp, MEASURE_S)
        conn.close()

        deliver = frames / dt if dt else 0.0
        mbps = total / dt / 1024 / 1024 * 8 if dt else 0.0
        loss = (1 - deliver / loaded_fps) * 100 if loaded_fps else 0.0

        print()
        print("-" * 66)
        print(f"设备采集（无人观看）  : {idle_fps:.1f} fps   （未编码，仅参考）")
        print(f"设备产出（有人在看）  : {loaded_fps:.1f} fps   （含 JPEG 编码）")
        print(f"网页实际收到          : {deliver:.1f} fps"
              f"（{frames} 帧 / {dt:.1f} 秒）")
        print(f"带宽                  : {mbps:.1f} Mbps"
              f"（{total // 1024} KB / {dt:.1f} 秒）")
        print(f"HTTP 段丢帧           : {loss:.1f}%")
        print("-" * 66)

        if deliver >= TARGET * 0.85:
            print(f"✅ 网页拿到 {deliver:.1f}fps —— 与目标 {TARGET}fps 相符")
            return 0
        if deliver >= TARGET * 0.5:
            print(f"⚠️  网页只有 {deliver:.1f}fps，明显低于目标 {TARGET}")
            print(f"   设备采集是 {idle_fps:.1f}fps，所以瓶颈不在摄像头 —— "
                  f"查 STREAM_INTERVAL")
            return 1
        print(f"❌ 网页只有 {deliver:.1f}fps，链路被卡死了")
        return 1
    finally:
        manager.stop("web")
        camera.stop()
        print("已停止，摄像头已释放")


if __name__ == "__main__":
    sys.exit(main())
