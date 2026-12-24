"""模块开关框架验证（Phase 4）

## 本脚本的重点是「真正释放资源」的硬证据

用户明确要求模块必须能真正释放资源，而这是最容易做假的地方 ——
daemon 线程看着像停了，设备还占着；状态字段写着 stopped，socket 还听着。

所以这里**不许用状态字段当证据**，每条都用外部可观测的事实：
  · 线程     → threading.active_count() 回落
  · 摄像头   → **外部** cv2.VideoCapture(0) 能重新打开
  · 端口     → socket 能重新 bind

## 模块 ≠ 工具

这里验的是 `src/modules/` 下的常驻体（有 start/stop、持有资源），
不是 `src/tools/` 下给 LLM 的门面。后者由 test_tools.py 覆盖。
"""

import _console  # noqa: F401  (Windows 控制台 UTF-8)
import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _sandbox  # noqa: E402

_sandbox.use_temp_memory("test_modules")
STATE_PATH = _sandbox.use_temp_state("test_modules")   # 不污染真实开关设置

from src.modules import register_builtin  # noqa: E402
from src.modules.base import Module  # noqa: E402
from src.modules.manager import manager  # noqa: E402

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
    return ok, "" if ok else "摄像头打不开"


def can_open_camera():
    """外部进程视角：能不能拿到摄像头"""
    import cv2
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    opened = cap.isOpened()
    if opened:
        cap.read()
    cap.release()
    return opened


def camera_seq():
    """摄像头服务的当前帧序号。用来判断帧流有没有在推进"""
    from src.modules.camera import camera
    return camera.seq


# ══════════════════════════════════════════════════════════
# 1. 注册与依赖检查
# ══════════════════════════════════════════════════════════

def test_registration():
    section("1. 注册与依赖检查")

    t0 = time.time()
    register_builtin()
    dt = time.time() - t0
    check(f"注册耗时 {dt * 1000:.0f}ms（<1500ms 说明没 import 重库）", dt < 1.5,
          f"用了 {dt:.2f}s —— 注册阶段不该加载 cv2/insightface/uvicorn")

    check("注册了 vision 模块", "vision" in manager)
    check("注册了 web 模块", "web" in manager)

    # 幂等
    n = len(manager)
    register_builtin()
    check("重复注册不改变模块数", len(manager) == n, f"{n} → {len(manager)}")

    # check 不抛异常
    try:
        results = manager.check_all()
        raised = None
    except Exception as e:
        raised = e
        results = {}
    check("check_all 不抛异常（依赖缺失是预期情况，不是异常）", raised is None,
          str(raised))
    check("每个模块都有检查结果",
          set(results.keys()) == set(manager.names()), str(list(results.keys())))

    for name, (ok, msg) in results.items():
        print(f"      {name}: {'✓' if ok else '✗'} {msg}")


def test_check_reports_reason():
    """check 失败时必须给出可读的原因，不能只返回 False"""
    section("2. 依赖缺失时给出可读原因")

    class BrokenModule(Module):
        name = "broken_test"
        description = "故意制造依赖检查失败"

        @staticmethod
        def check():
            return False, "缺少依赖: 某个不存在的包（pip install 它）"

        def start(self, **kw):
            return True, "ok"

        def stop(self, **kw):
            return True, "ok"

    manager.register(BrokenModule())

    ok, msg = manager.check("broken_test")
    check("check 返回 False", not ok)
    check("原因里有具体缺什么包", "某个不存在的包" in msg, msg)

    ok, msg = manager.start("broken_test")
    check("依赖不满足时 start 被拒", not ok)
    check("拒绝原因可读", "缺少依赖" in msg, msg)

    # 清理
    manager._modules.pop("broken_test", None)
    manager._order.remove("broken_test")


# ══════════════════════════════════════════════════════════
# 3. 真正释放：线程 / 摄像头
# ══════════════════════════════════════════════════════════

def test_vision_release(ok_cam, why):
    section("3. 视觉模块的资源释放（硬证据，不看状态字段）")

    if not ok_cam:
        print(f"  ⊘ 跳过：{why}")
        return

    threads_before = threading.active_count()
    print(f"      启动前线程数: {threads_before}")

    ok, msg = manager.start("vision")
    check("启动 vision", ok, msg)
    print(f"      {msg}")

    if not ok:
        return

    try:
        time.sleep(1.5)
        threads_running = threading.active_count()
        print(f"      运行中线程数: {threads_running}")
        check("启动后线程数增加", threads_running > threads_before,
              f"{threads_before} → {threads_running}")

        check("vision.running 为真", manager.get("vision").running)

        # ── 关于「独占」的一个实测结论 ──
        # 原本这里断言「模块持有设备时外部打不开」，**这条是错的**。
        # 实测：Windows 的 DirectShow 默认不强制独占，两个进程能同时打开
        # 同一个摄像头并各自拿到帧。
        #
        # 所以摄像头单例的正当性不在"防止外部抢设备"（防不住），而在
        # 进程**内部**：原来的 sensor_tools 会自己 VideoCapture 再 release，
        # 和常驻循环抢的是同一个进程里的同一个句柄，那才会互相打断。
        # 这个前提写错了，断言也就没意义 —— 换成下面真正该验的东西。
        if can_open_camera():
            print("      注：本机 DirectShow 不强制独占，外部可同时打开摄像头")
        else:
            print("      注：本机外部打不开摄像头（独占生效）")

        # 真正该验的：外部程序插进来开了一次摄像头之后，
        # 模块自己的帧流不该被打断 —— 这才是用户会遇到的风险
        # （另一个程序开了下摄像头，这边就再也不出帧了）
        seq_before = camera_seq()
        time.sleep(1.5)
        seq_after = camera_seq()
        check("外部程序开过摄像头之后，模块的帧流仍然连续",
              seq_after is not None and seq_before is not None
              and seq_after > seq_before,
              f"帧序号 {seq_before} → {seq_after}，没有推进说明帧流被打断了")
    finally:
        ok, msg = manager.stop("vision")
        check("停止 vision 成功", ok, msg)
        print(f"      {msg}")

    # ── 硬证据 1：线程回落 ──
    time.sleep(1.0)
    threads_after = threading.active_count()
    print(f"      停止后线程数: {threads_after}")
    check(f"线程数回落到启动前（{threads_before} → {threads_after}）",
          threads_after <= threads_before,
          f"还多出 {threads_after - threads_before} 个线程")

    # ── 硬证据 2：外部能重新打开摄像头 ──
    # 这条是「真正释放」的判据。只把状态字段改成 stopped 是骗不过它的
    time.sleep(0.5)
    check("停止后**外部进程**能重新打开摄像头（设备真的交还了）",
          can_open_camera(),
          "打不开说明 stop() 只是改了状态字段，句柄还占着")

    check("vision.running 为假", not manager.get("vision").running)


def test_stop_idempotent(ok_cam, why):
    section("4. stop 幂等")

    ok, msg = manager.stop("vision")
    check("未运行时 stop 也返回成功", ok, msg)

    ok2, msg2 = manager.stop("vision")
    check("连调两次都是成功", ok2, msg2)


# ══════════════════════════════════════════════════════════
# 5. 端口释放（web 模块）
# ══════════════════════════════════════════════════════════

def test_web_release():
    section("5. Web 模块的端口释放（硬证据：socket 能重新 bind）")

    from src.modules.web_ui import BIND_HOST, WebModule, port_in_use

    ok, msg = manager.start("web")
    check("启动 web", ok, msg)
    print(f"      {msg}")

    if not ok:
        check("端口被占用时给出可读原因", "占用" in msg or "已被" in msg, msg)
        return

    try:
        check("web.running 为真", manager.get("web").running)
        check("端口已被监听", port_in_use(BIND_HOST, manager.get("web")._port))
        check("绑定地址是 127.0.0.1（不是 0.0.0.0 —— 这是房间里的摄像头画面）",
              BIND_HOST == "127.0.0.1", BIND_HOST)
    finally:
        ok, msg = manager.stop("web")
        check("停止 web 成功", ok, msg)
        print(f"      {msg}")

    # ── 硬证据：端口能重新 bind ──
    port = 8765
    check("停止后端口可重新 bind（socket 真的放开了）",
          not port_in_use(BIND_HOST, port),
          f"{port} 仍被占用")

    # 再起一次，确认能恢复
    ok, msg = manager.start("web")
    check("停止后能再次启动（可恢复）", ok, msg)
    if ok:
        manager.stop("web")


def test_web_port_conflict():
    """端口被占时给可读原因，而不是一个埋在日志里的 OSError"""
    section("6. 端口冲突的可读报错")

    import socket

    from src.modules.web_ui import BIND_HOST

    blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    blocker.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    blocker.bind((BIND_HOST, 8765))
    blocker.listen(1)
    try:
        ok, msg = manager.start("web")
        check("端口被占时启动失败（符合预期）", not ok, f"竟然成功了: {msg}")
        check("给出了可读的原因，而不是抛异常", "占用" in msg, msg)
        print(f"      {msg}")
    finally:
        blocker.close()


# ══════════════════════════════════════════════════════════
# 7. 状态持久化
# ══════════════════════════════════════════════════════════

def test_persistence():
    section("7. 状态持久化（只存 enabled，永不存 running）")

    manager.set_enabled("vision", True)
    manager.set_enabled("web", False)

    check("状态文件已写出", STATE_PATH.exists(), str(STATE_PATH))
    if not STATE_PATH.exists():
        return

    data = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    print(f"      文件内容: {json.dumps(data, ensure_ascii=False)[:160]}")

    check("有 enabled 节", isinstance(data.get("enabled"), dict), str(data.keys()))
    check("enabled 里都是布尔值",
          all(isinstance(v, bool) for v in data["enabled"].values()),
          str(data["enabled"]))

    # ── 最关键的一条：running 绝不能被持久化 ──
    # 崩溃后 running=true 就是一句谎话。下次启动会照着它去信一个
    # 根本没在跑的东西 —— 而它不会报错，只会表现成"启用了但没反应"
    check("顶层没有 running 字段", "running" not in data,
          f"顶层键: {sorted(data.keys())} —— 跑着的时候存 running=true，"
          f"崩溃后就永远是真的了")
    check("enabled 的值里没有夹带 running 之类的状态",
          not any(isinstance(v, dict) for v in data["enabled"].values()),
          str(data["enabled"]))

    # ── 重新读回 ──
    manager._enabled.clear()
    manager._loaded_state = False
    check("重新读回：vision 是开启的", manager.is_enabled("vision") is True)
    check("重新读回：web 是关闭的", manager.is_enabled("web") is False)


def test_failure_isolation():
    """一个模块启动失败，不影响其他模块"""
    section("8. 失败隔离")

    class BoomModule(Module):
        name = "boom_test"
        description = "start 时抛异常"

        @staticmethod
        def check():
            return True, "就绪"

        def start(self, **kw):
            raise RuntimeError("故意炸")

        def stop(self, **kw):
            return True, "ok"

    manager.register(BoomModule())

    try:
        ok, msg = manager.start("boom_test")
        check("启动失败被捕获，没有把异常抛出去", not ok, f"竟然成功了: {msg}")
        check("错误原因被记录", "故意炸" in (manager._errors.get("boom_test") or ""),
              str(manager._errors.get("boom_test")))

        # 其他模块仍然可用
        ok2, msg2 = manager.start("web")
        check("另一个模块仍能正常启动（隔离生效）", ok2, msg2)
        if ok2:
            manager.stop("web")

        rows = manager.list_modules()
        boom = next((r for r in rows if r["name"] == "boom_test"), None)
        check("失败模块在列表里显示错误", boom and boom["error"], str(boom))

    finally:
        manager._modules.pop("boom_test", None)
        manager._order.remove("boom_test")


def test_stop_all():
    section("9. stop_all 与退出兜底")

    manager.start("web")
    manager.stop_all()

    for name in manager.names():
        m = manager.get(name)
        check(f"{name} 已停止", not m.running)

    # atexit 注册本身
    manager.install_atexit()
    check("已注册 atexit 兜底（main.py 有 3 条退出路径，靠显式调用会漏）",
          manager._atexit_registered)


def main():
    print("模块开关框架验证（Phase 4）")
    print("=" * 56)

    ok_cam, why = has_camera()
    print(f"\n摄像头: {'可用' if ok_cam else '不可用 — ' + why}")

    test_registration()
    test_check_reports_reason()
    test_vision_release(ok_cam, why)
    test_stop_idempotent(ok_cam, why)
    test_web_release()
    test_web_port_conflict()
    test_persistence()
    test_failure_isolation()
    test_stop_all()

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
