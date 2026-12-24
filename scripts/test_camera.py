"""摄像头单例验证

分三部分：
  1. 纯逻辑（不需要摄像头）—— 状态机去重、静态检查
  2. 需要摄像头 —— 取帧、拷贝、释放
  3. 与 sensor_tools 的协作 —— 服务在跑 / 没跑两条路径

没有摄像头时第 2、3 部分会跳过并明确说明，不会伪装成通过。
"""

import _console  # noqa: F401  (Windows 控制台 UTF-8)
import hashlib
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _sandbox  # noqa: E402

_sandbox.use_temp_memory("test_camera")  # 不污染真实记忆库

from src.memory.store import store  # noqa: E402
from src.modules.camera import (  # noqa: E402
    LIVE,
    LOST,
    STOPPED,
    CameraService,
    camera,
)

_results = []


def check(name, cond, detail=""):
    _results.append(bool(cond))
    print(f"  {'✓' if cond else '✗'} {name}")
    if not cond and detail:
        print(f"      {detail}")
    return bool(cond)


def section(title):
    print(f"\n{'─' * 56}\n{title}\n{'─' * 56}")


def has_camera():
    """探测本机有没有可用摄像头，顺带确认能被外部打开"""
    try:
        import cv2
    except ImportError:
        return False, "cv2 未安装"
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    ok = cap.isOpened()
    if ok:
        ret, _ = cap.read()
        ok = bool(ret)
    cap.release()
    return ok, "" if ok else "摄像头打不开或读不到帧"


# ══════════════════════════════════════════════════════════
# 1. 纯逻辑（不需要摄像头）
# ══════════════════════════════════════════════════════════

def test_state_dedup():
    """状态迁移去重 —— 故障不该被记成三百条

    这是「分类权」教训的孪生兄弟：摄像头拔了十分钟，记忆里应该是一条
    「断了」，不是六百条。做法是只有状态真的变了才通知。
    """
    section("1. 状态迁移去重（不需要摄像头）")

    events = []

    def recorder(from_state, to_state, detail):
        events.append((from_state, to_state))

    svc = CameraService(on_transition=recorder)

    # 初始状态要在驱动它之前查 —— 放到后面查的话，它早被推成 LIVE 了
    check("新建的服务 running 为 False", not svc.running)
    check("初始状态是 STOPPED", svc.state == STOPPED, f"实际 {svc.state}")
    check("初始状态没有产生任何通知", len(events) == 0, f"实际 {len(events)} 次")

    svc._set_state(LOST, "拔了")
    check("第一次进入 LOST 会通知", len(events) == 1, f"实际 {len(events)} 次")

    # 模拟重连期间反复判定失败
    for _ in range(50):
        svc._set_state(LOST, "还在失败")
    check("重复进入同一状态不再通知（50 次只算 1 次）", len(events) == 1,
          f"实际 {len(events)} 次：{events}")

    svc._set_state(LIVE, "回来了")
    check("恢复时通知一次", len(events) == 2, f"实际 {len(events)} 次")

    for _ in range(10):
        svc._set_state(LIVE, "一直正常")
    check("重复进入 LIVE 不再通知", len(events) == 2, f"实际 {len(events)} 次")

    check("驱动后 running 为 True", svc.running)


def test_no_toplevel_cv2():
    """静态检查：sensor_tools 顶层不能 import cv2

    这条直接决定「没装视觉栈时，麦克风工具还能不能用」。
    原来 cv2 在第一行，导致 mic_record / speech_to_text 也一起注册不上。
    """
    section("2. 静态检查：顶层不 import cv2")

    path = Path(__file__).resolve().parent.parent / "src" / "tools" / "sensor_tools.py"
    lines = path.read_text(encoding="utf-8").splitlines()

    toplevel = []
    for i, line in enumerate(lines, 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        # Python 的顶层：行首没有缩进
        if line[0] not in (" ", "\t") and (stripped.startswith("import ") or stripped.startswith("from ")):
            toplevel.append((i, stripped))

    cv2_imports = [x for x in toplevel if "cv2" in x[1]]
    check("顶层没有 import cv2", not cv2_imports,
          f"发现于第 {[i for i, _ in cv2_imports]} 行：{[s for _, s in cv2_imports]}")

    print(f"      顶层导入共 {len(toplevel)} 条：")
    for i, s in toplevel:
        print(f"        {i}: {s}")

    # 顺带确认 camera.py 也守规矩
    capath = Path(__file__).resolve().parent.parent / "src" / "modules" / "camera.py"
    bad = [
        i
        for i, line in enumerate(capath.read_text(encoding="utf-8").splitlines(), 1)
        if line.strip()
        and line[0] not in (" ", "\t")
        and line.strip().startswith("import cv2")
    ]
    check("camera.py 顶层没有 import cv2", not bad, f"发现于第 {bad} 行")


# ══════════════════════════════════════════════════════════
# 3. 需要摄像头
# ══════════════════════════════════════════════════════════

def test_frame_integrity(ok_cam, why):
    """取帧与拷贝"""
    section("3. 取帧、拷贝、释放（需要摄像头）")

    if not ok_cam:
        print(f"  ⊘ 跳过：{why}")
        return

    ok, msg = camera.start(index=0)
    check("摄像头启动成功", ok, msg)
    print(f"      {msg}")

    if not ok:
        return

    try:
        st = camera.status()
        print(f"      状态: {st['state']} {st['resolution'][0]}x{st['resolution'][1]}")

        # ── 等第一帧 ──
        seq, frame = camera.wait_for_frame(None, timeout=5.0)
        check("能取到第一帧", frame is not None)

        # ── 连续 30 帧都能取到，且序列号递增 ──
        seqs = [seq]
        for _ in range(30):
            s2, f2 = camera.wait_for_seq(seqs[-1] + 1, timeout=3.0)
            if f2 is None:
                break
            seqs.append(s2)
        check(f"连续取到 30 帧（实际 {len(seqs) - 1}）", len(seqs) - 1 >= 30)
        check("帧序号严格递增", all(b > a for a, b in zip(seqs, seqs[1:])),
              f"seq 序列：{seqs[:5]}...{seqs[-3:]}")

        # ── 核心：拷贝验证 ──
        # 取一帧存住，让它身后再流过 30 帧。
        # 如果 get_frame 漏了 .copy()，返回的就是内部 buffer，
        # 这 30 次 read 会把它的内容原地覆写 —— 哈希必然变化。
        seq_a, frame_a = camera.get_frame()
        digest_before = hashlib.md5(frame_a.tobytes()).hexdigest()

        last = seq_a
        for _ in range(30):
            s, _ = camera.wait_for_seq(last + 1, timeout=3.0)
            if s is None:
                break
            last = s

        digest_after = hashlib.md5(frame_a.tobytes()).hexdigest()
        check("持有的帧在 30 帧之后内容未变（.copy() 生效）",
              digest_before == digest_after,
              f"取帧时 {digest_before[:12]} → 30 帧后 {digest_after[:12]}；"
              f"若不同说明返回的是内部 buffer，画面会撕裂")

        # ── 两次 get_frame 不应是同一个对象 ──
        _, f1 = camera.get_frame()
        _, f2 = camera.get_frame()
        check("两次取帧返回的是不同对象（不是同一个 buffer）", f1 is not f2)

        # ── 分辨率 ──
        real = camera.status()["resolution"]
        check(f"分辨率 {real[0]}x{real[1]}（优先 720p，不支持则回落）",
              real[0] >= 640 and real[1] >= 480)

    finally:
        ok, msg = camera.stop()
        check("停止成功", ok, msg)

    # ── 真正释放的硬证据：外部能重新打开 ──
    import cv2
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    opened = cap.isOpened()
    cap.release()
    check("停止后外部进程能重新打开摄像头（设备真的释放了）", opened,
          "打不开说明 stop() 只是把状态改成了 stopped，设备还占着")


def test_wrong_index():
    """不存在的摄像头索引 —— 恰好记一条，且不刷屏"""
    section("4. 打不开的设备只记一条")

    before = len(store.query_events(event_type="camera_issue", limit=200))

    ok, msg = camera.start(index=999)
    check("索引 999 启动失败（符合预期）", not ok, f"竟然成功了: {msg}")
    print(f"      返回: {msg}")

    mid = len(store.query_events(event_type="camera_issue", limit=200))
    check("写入了恰好 1 条 camera_issue", mid - before == 1,
          f"实际新增 {mid - before} 条")

    print("      等 5 秒，确认不再新增…")
    time.sleep(5)
    after = len(store.query_events(event_type="camera_issue", limit=200))
    check("5 秒后没有新增（没有空转刷屏）", after == mid,
          f"又新增了 {after - mid} 条")

    camera.stop()


def test_sensor_tools_cooperation(ok_cam, why):
    """与 sensor_tools 的两条路径"""
    section("5. 与 sensor_tools 协作（服务关着 → 借用；服务开着 → 复用）")

    if not ok_cam:
        print(f"  ⊘ 跳过：{why}")
        return

    from src.tools.sensor_tools import camera_snapshot

    # ── 服务关着：走一次性借用 ──
    camera.stop()
    check("此刻服务未运行", not camera.running)

    r = camera_snapshot(save=False)
    check("视觉模块关着时，拍照仍然可用（一次性借用）", "error" not in r,
          str(r.get("error")))
    if "error" not in r:
        check("借用路径标记为 borrow", r.get("origin") == "borrow", f"实际 {r.get('origin')}")

    # ── 连调 10 次都要成功 ──
    camera.stop()
    fails = []
    for i in range(10):
        rr = camera_snapshot(save=False)
        if "error" in rr:
            fails.append(f"第 {i + 1} 次: {rr['error']}")
    check("关着时连调 camera_snapshot 10 次全成功", not fails,
          "；".join(fails))

    # ── 服务开着：直接用服务的帧 ──
    ok, msg = camera.start(index=0)
    check("启动服务", ok, msg)
    if not ok:
        return

    try:
        camera.wait_for_frame(None, timeout=5.0)
        r = camera_snapshot(save=False)
        check("服务开着时拍照成功", "error" not in r, str(r.get("error")))
        if "error" not in r:
            check("走的是服务路径，不是借用", r.get("origin") == "service",
                  f"实际 {r.get('origin')}")
            svc_seq = camera.seq
            check("返回的帧序号不超过服务当前序号（就是服务出的帧）",
                  r.get("seq") is not None and r["seq"] <= svc_seq,
                  f"工具返回 seq={r.get('seq')}，服务当前 seq={svc_seq}")

        # ── 按帧序号等待，而不是 sleep 固定时长 ──
        # 这条原本验的是 motion_detect（它要取间隔两帧比较）。那个工具已经
        # 删掉了（运动判断现在是视觉模块内部信号 —— 留着工具等于给模型
        # 多一条答错的路："有运动" ≠ "有人" ≠ "是妈妈"），但它依赖的这个
        # 能力还在，仍然值得单独验：等帧到达就返回，不空耗时间
        t0 = time.time()
        cur = camera.seq
        seq2, frame2 = camera.wait_for_seq(cur + 3, timeout=5.0)
        dt = time.time() - t0
        check("wait_for_seq 拿到了更新的帧",
              seq2 is not None and seq2 >= cur + 3 and frame2 is not None,
              f"等 {cur + 3}，拿到 {seq2}")
        check("等帧不空耗（帧到了就返回，不卡满 timeout）", dt < 2.0,
              f"用了 {dt:.2f}s")

        # ── 回归守卫：motion_detect 不该被加回来 ──
        from src.tools.registry import registry
        check("注册表里没有 motion_detect（已收敛，别加回来）",
              "motion_detect" not in registry.all(),
              "它给的「有运动」会被模型当成「有人」，是个不会报错的错答案")

    finally:
        camera.stop()

    check("停止后状态回到 stopped", camera.state == STOPPED, f"实际 {camera.state}")


def test_thread_hygiene(ok_cam, why):
    """反复启停不漏线程

    camera 现在有**两个**线程：camera-reader（读帧）和 camera-encoder
    （JPEG 编码，2026-09-13 从读线程里拆出来的 —— 编码串在读线程里会把
    30fps 压成 20fps，而且**只有人看的时候才掉帧**，极难发现）。

    每多一个线程就多一个漏的机会，而用户切几次 `/modules on/off vision`
    就会把泄漏累积出来。这个断言是那种"以后加线程的人不会主动想起"的守卫，
    所以必须在这里。
    """
    section("6. 启停不漏线程（需要摄像头）")

    if not ok_cam:
        print(f"  ⊘ 跳过：{why}")
        return

    def cam_threads():
        return sorted(
            t.name for t in threading.enumerate() if t.name.startswith("camera-")
        )

    baseline = cam_threads()
    check("起始没有残留的 camera 线程", not baseline, f"实际 {baseline}")

    problems = []
    for i in range(3):
        ok, msg = camera.start(index=0)
        if not ok:
            check(f"第 {i + 1} 轮启动成功", False, msg)
            return

        during = cam_threads()
        if len(during) != 2:
            problems.append(f"第 {i + 1} 轮运行中线程数 {len(during)}（应为 2）: {during}")

        ok, msg = camera.stop()
        if not ok:
            problems.append(f"第 {i + 1} 轮 stop 失败: {msg}")

        after = cam_threads()
        if after:
            problems.append(f"第 {i + 1} 轮停止后残留 {after}")

    check("启停 3 轮后没有残留线程", not problems, "；".join(problems))
    # 反向验证过：把 stop() 里收编码线程那段去掉 → 35/36，红在**上面那条
    # 起始基线**上（前一个测试留下的线程还没自己退出就被这节看见了）。
    # 注意「3 轮后」那条反而会绿 —— 泄漏的线程会在 0.5s 内自己超时退出，
    # 所以基线那条才是真正抓得住它的。删哪条都不能删基线那条。


def main():
    print("摄像头单例验证")
    print("=" * 56)

    ok_cam, why = has_camera()
    print(f"\n摄像头探测: {'可用' if ok_cam else '不可用 — ' + why}")

    test_state_dedup()
    test_no_toplevel_cv2()
    test_frame_integrity(ok_cam, why)
    test_wrong_index()
    test_sensor_tools_cooperation(ok_cam, why)
    test_thread_hygiene(ok_cam, why)

    passed = sum(_results)
    total = len(_results)
    print("\n" + "=" * 56)
    if passed == total:
        print(f"✅ 全部通过：{passed}/{total}")
        return 0
    print(f"❌ 失败 {total - passed} 项：通过 {passed}/{total}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
