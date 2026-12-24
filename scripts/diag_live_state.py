"""读正在运行的那个 agent 的实时状态（非侵入：只发 HTTP，不碰摄像头）

用途：用户报「画面上没有框」时，先分清是**后端没产出**还是**前端没画出来**。
分不清就会瞎猜 —— 而这两半的修法毫无关系。

  - 后端没产出：vision 没跑 / 模型没加载 / 真的没人脸
  - 前端没画出来：SSE 有数据但页面上没框 → 问题在 JS（看浏览器控制台）

顺带读一帧 SSE，看 people 数组里到底是什么。
"""

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _console  # noqa: F401  Windows 控制台 UTF-8

BASE = "http://127.0.0.1:8765"


def get(path, timeout=10):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def first_sse_event(timeout=12):
    """读 /api/detections 的第一个事件（这是 SSE，不是普通 JSON）"""
    req = urllib.request.Request(BASE + "/api/detections")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        buf = ""
        while True:
            line = r.readline()
            if not line:
                return None
            line = line.decode("utf-8", "replace").rstrip("\r\n")
            if line.startswith("data: "):
                return json.loads(line[6:])
            buf += line
            if len(buf) > 100000:
                return None


def main():
    print("=" * 66)
    print(f"读运行中的 agent: {BASE}")
    print("=" * 66)

    try:
        st = get("/api/state")
    except urllib.error.URLError as e:
        print(f"❌ 连不上 {BASE} —— agent 没在跑？（{e}）")
        print("   先双击启动器把 agent 起来，再跑本脚本")
        return 1

    cam = st.get("camera") or {}
    vis = st.get("vision") or {}

    print("\n【摄像头】")
    print(f"  状态      : {cam.get('state')}   running={cam.get('running')}")
    print(f"  分辨率    : {cam.get('resolution')}")
    print(f"  实测帧率  : {cam.get('fps')}")
    print(f"  帧号      : {cam.get('seq')}   has_frame={cam.get('has_frame')}")
    print(f"  观看者    : {cam.get('subscribers')}")

    print("\n【视觉】")
    print(f"  running   : {vis.get('running')}")
    print(f"  模型已加载: {vis.get('model_loaded')}   模型={vis.get('model')}")
    print(f"  统计      : {json.dumps(vis.get('stats'), ensure_ascii=False)}")
    print(f"  在场      : {vis.get('present')}")
    print(f"  已登记人数: {vis.get('registered')}"
          f"（其中录了人脸 {vis.get('registered_with_face')}）")

    print("\n【检测流（SSE 首帧）】")
    try:
        ev = first_sse_event()
    except Exception as e:
        print(f"  ❌ 读 SSE 失败：{type(e).__name__}: {e}")
        ev = None

    if ev is None:
        print("  ❌ 没读到事件（SSE 没起来？）")
    else:
        dets = ev.get("people") or []
        print(f"  seq={ev.get('seq')}  vision_running={ev.get('vision_running')}")
        print(f"  people 条数: {len(dets)}")
        if dets:
            for d in dets:
                print("    " + json.dumps(d, ensure_ascii=False))
        else:
            print("    （空数组 —— 后端这一帧画面里没有身体轨迹）")
        print(f"  stats: {json.dumps(ev.get('stats'), ensure_ascii=False)}")

    print("\n" + "=" * 66)
    print("判读方法：")
    print("  · stats 里帧数在涨、但 people 空 → 后端在跑，只是画面里没人")
    print("  · people 有条目、页面上却没框 → 问题在**前端 JS**，")
    print("    请按 F12 看 Console 有没有红色报错，把它发我")
    print("  · vision_running=False → 视觉模块没启用")
    print("=" * 66)
    return 0


if __name__ == "__main__":
    sys.exit(main())
