"""视觉引擎验证（Phase 2）—— 模型 + 识别 + 阈值

本脚本**不启动常驻循环**，只验证「识别」这一层。事件写入（迟滞、节流）
是 Phase 3 的事，放在 test_vision_events.py。

最重要的一条在最后：**视觉开着时的对话 tok/s**。
计划里把它列成风险 1 —— onnxruntime 默认吃满所有核，Ollama 的 tok/s 会掉。
但这件事**放在最后才回头看就晚了**：等 web、事件、界面全做完才发现
「开了视觉对话就卡」，要回头改的是整条链。所以 Phase 2 就必须测。
"""

import _console  # noqa: F401  (Windows 控制台 UTF-8)
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _sandbox  # noqa: E402

_sandbox.use_temp_memory("test_face")  # 不污染真实记忆库

import numpy as np  # noqa: E402

from src.memory.store import store  # noqa: E402
from src.modules.vision import vision  # noqa: E402
from src.paths import INSIGHTFACE_ROOT  # noqa: E402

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
    return ok, "" if ok else "摄像头打不开或读不到帧"


def face_available():
    d = Path(INSIGHTFACE_ROOT) / "models" / "buffalo_s"
    if not d.is_dir():
        return False, f"模型目录不存在: {d}"
    onnx = list(d.glob("*.onnx"))
    if not onnx:
        return False, f"模型目录下没有 onnx 文件: {d}"
    return True, ""


# ══════════════════════════════════════════════════════════
# 1. 模型加载（不需要摄像头）
# ══════════════════════════════════════════════════════════

def test_model_load(ok_model, why):
    section("1. 模型加载与后端（不需要摄像头）")

    if not ok_model:
        print(f"  ⊘ 跳过：{why}")
        return

    # ── 依赖检查不该 import 重库 ──
    t0 = time.time()
    ok, msg = vision.check()
    dt = time.time() - t0
    check("check() 报告依赖齐备", ok, msg)
    check(f"check() 很快（{dt * 1000:.0f}ms，说明没 import 重库）", dt < 0.5,
          f"用了 {dt:.2f}s —— 若超过 0.5s 说明 check 里偷偷 import 了 cv2/insightface，"
          f"注册阶段会拖慢启动")

    # ── 加载 ──
    t0 = time.time()
    app = vision._load_model()
    load_ms = (time.time() - t0) * 1000
    print(f"      首次加载 {load_ms:.0f}ms")
    check("模型加载成功", app is not None)
    check("model_loaded 标志为真", vision.model_loaded)

    # ── 只加载一次 ──
    t0 = time.time()
    app2 = vision._load_model()
    again_ms = (time.time() - t0) * 1000
    check("再次调用直接返回缓存（不重复加载）", app2 is app)
    check(f"第二次是瞬时的（{again_ms:.1f}ms）", again_ms < 50,
          f"用了 {again_ms:.0f}ms")

    # ── 后端必须是 CPU ──
    # 这条是「显存全留给 qwen3.5:9b」的守卫。ctx_id=0 或默认 providers
    # **不会报错**，只会静默抢显存，表现是 LLM 变慢而没人知道为什么。
    providers = set()
    for name, model in app.models.items():
        try:
            providers.update(model.session.get_providers())
        except Exception:
            pass
    print(f"      实际 providers: {sorted(providers)}")
    check("所有子模型都跑在 CPU（CPUExecutionProvider）",
          providers == {"CPUExecutionProvider"},
          f"实际 {sorted(providers)} —— 出现 CUDA 就是在和 LLM 抢显存")

    # ── 模型根目录在 D 盘 ──
    check("模型根目录在 D 盘", str(INSIGHTFACE_ROOT).startswith("D:"),
          str(INSIGHTFACE_ROOT))
    c_insight = Path.home() / ".insightface"
    check("C:\\Users\\<用户>\\.insightface 不存在（没有泄漏）",
          not c_insight.exists(), f"竟然存在: {c_insight}")


# ══════════════════════════════════════════════════════════
# 2. 录入与匹配
# ══════════════════════════════════════════════════════════

def test_embedding_store(ok_model, why):
    """embedding 的存取与比对 —— 不需要摄像头，用合成向量

    注意这里测的是 **store 的管道**（归一化、比对、模型隔离），
    不是真实人脸的相似度水平。真人同脸的相似度大约在 0.5-0.7，
    而下面用的是合成向量，所以分数会偏高 —— 不要把这些数字
    当成阈值的依据，阈值要用真实人脸实测（见第 3 节）。
    """
    section("2. embedding 存取与模型隔离（不需要摄像头）")

    # 清掉可能残留的测试数据（临时库，仅防重复运行）
    for p in store.list_people():
        if p["name"].startswith("测试"):
            store.clear_face_embedding(p["name"])

    rng = np.random.default_rng(42)

    def unit(v):
        return v / np.linalg.norm(v)

    base = unit(rng.normal(size=512).astype("float32"))

    # 512 维下余弦相似度和噪声尺度的关系：cos ≈ 1/sqrt(1 + 512·s²)。
    # s=0.05 时只有 0.66 —— 想要 >0.9 得 s<0.021，取 0.015 得约 0.947。
    same = unit(base + rng.normal(scale=0.015, size=512).astype("float32"))
    other = unit(rng.normal(size=512).astype("float32"))   # 独立随机 → 期望 0

    store.upsert_person("测试甲")
    store.set_face_embedding("测试甲", base, model="buffalo_s")

    p = store.get_person("测试甲")
    check("录入后 has_face 为真", p.get("has_face"), str(p))
    check("记录了模型名", p.get("face_model") == "buffalo_s", str(p.get("face_model")))
    check("记录了录入时间", bool(p.get("face_updated_at")))

    embs = store.get_face_embeddings("buffalo_s")
    check("向量已入库", "测试甲" in embs["names"], str(embs["names"]))
    if "测试甲" in embs["names"]:
        i = embs["names"].index("测试甲")
        check("维度记录为 512", embs["dims"][i] == 512, f"实际 {embs['dims'][i]}")

    # ── 同一个人应该分高 ──
    res = store.best_match(same, model="buffalo_s")
    score_same = res["matches"][0]["score"] if res.get("matches") else 0
    print(f"      同一人扰动后相似度: {score_same:.3f}")
    check("同一人（加噪）相似度 > 0.9", score_same > 0.9, f"实际 {score_same:.3f}")

    # ── 另一个人应该分低 ──
    res2 = store.best_match(other, model="buffalo_s")
    score_other = res2["matches"][0]["score"] if res2.get("matches") else 0
    print(f"      陌生人相似度: {score_other:.3f}")
    check("陌生人相似度 < 0.3", score_other < 0.3, f"实际 {score_other:.3f}")

    # ── best_match 只给分数，不做阈值判断 ──
    # 阈值是视觉模块的策略，store 不该替它决定（遵守 store.py 开头的分层声明）
    check("best_match 返回的是分数，不含 accepted 之类的判定字段",
          "accepted" not in res and "is_match" not in res,
          f"返回了 {sorted(res.keys())}")

    # ── 模型隔离：最容易被漏、后果最隐蔽的一条 ──
    # 不同模型的 embedding 完全不可比。静默算出一个无意义的相似度，
    # 比报错危险得多 —— 因为它看起来"工作了"。
    res3 = store.best_match(base, model="buffalo_l")
    check("用别的模型查时，一条都不匹配", not res3["matches"],
          f"竟然匹配上了: {res3['matches']}")
    check("对不上的模型被列进 mismatched（可提示重新录入）",
          "测试甲" in res3["mismatched"], f"实际 {res3}")

    # ── 归一化：存进去的和取出来的一致 ──
    # 录入时不归、比对时归，两边尺度不一致就会算出错的相似度 ——
    # 而且不报错，只是识别结果悄悄变差
    if "测试甲" in embs["names"]:
        v = embs["vectors"][embs["names"].index("测试甲")]
        norm = float(np.linalg.norm(v))
        check(f"取出的向量已归一化（模长 {norm:.4f}）", abs(norm - 1.0) < 1e-3,
              f"实际 {norm:.6f}")
        check("向量 dtype 是 float32（2KB/人，不是 JSON 的 6-8KB）",
              v.dtype == np.float32, str(v.dtype))

    store.clear_face_embedding("测试甲")


# ══════════════════════════════════════════════════════════
# 3. 真实画面识别
# ══════════════════════════════════════════════════════════

def test_real_detection(ok_cam, why):
    section("3. 真实画面识别（需要摄像头）")

    if not ok_cam:
        print(f"  ⊘ 跳过：{why}")
        return

    import cv2

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    for _ in range(5):      # 丢掉前几帧，等曝光稳定
        cap.read()
    ret, frame = cap.read()
    cap.release()

    if not ret:
        check("能取到一帧用于测试", False, "读帧失败")
        return

    h, w = frame.shape[:2]
    print(f"      测试帧 {w}x{h}")

    # ── 单帧耗时（决定 det_size 和 detect_interval_ms）──
    ts = []
    results = None
    for _ in range(10):
        t0 = time.perf_counter()
        results = vision.analyze(frame)
        ts.append((time.perf_counter() - t0) * 1000)

    ts.sort()
    avg, p50, mx = sum(ts) / len(ts), ts[len(ts) // 2], ts[-1]
    print(f"      单帧耗时: 平均 {avg:.0f}ms  中位 {p50:.0f}ms  最慢 {mx:.0f}ms")
    check(f"单帧平均 < 300ms（实测 {avg:.0f}ms）", avg < 300,
          "超过 300ms 说明 det_size 需要调小，或 CPU 被别的东西占了")

    # ── 结果结构 ──
    check("analyze 返回列表", isinstance(results, list))
    if results:
        r = results[0]
        check("结果含 bbox", "bbox" in r and len(r["bbox"]) == 4, str(r.keys()))
        check("bbox 是 [x, y, 宽, 高] 且宽高为正",
              r["bbox"][2] > 0 and r["bbox"][3] > 0, str(r["bbox"]))
        check("结果含 embedding", r["embedding"] is not None)
        print(f"      检测到 {len(results)} 张脸，"
              f"置信度 {r['score']:.2f}，bbox {[round(v) for v in r['bbox']]}")
    else:
        print("      ⚠️  这一帧没检测到人脸 —— 请坐到镜头前重跑本脚本")

    # ── 同一画面重复识别，分数应稳定 ──
    # 若同一帧两次结果的分数差异很大，说明阈值不能定得太死
    if results and results[0]["embedding"] is not None:
        a = results[0]["candidate_score"]
        b = vision.analyze(frame)[0]["candidate_score"] if vision.analyze(frame) else None
        if a is not None and b is not None:
            print(f"      同一帧两次的相似度: {a} / {b}")
            check("同一帧重复识别，候选分数稳定", abs(a - b) < 0.05,
                  f"{a} vs {b} —— 差太多说明阈值需要留余量")


# ══════════════════════════════════════════════════════════
# 4. 干扰下的 LLM 速度 ← 计划里的风险 1
# ══════════════════════════════════════════════════════════

def test_llm_speed_under_vision(ok_model, why):
    """视觉推理开着时，对话 tok/s 掉多少

    这是计划里风险 1 的验收。onnxruntime 默认吃满所有核，而 Ollama 也要 CPU。
    两条线抢核的结果是「开了视觉，对话明显变慢」—— 但这件事不做对照测试
    就发现不了，因为用户会以为"本来就慢"。
    """
    section("4. 视觉推理对对话速度的影响（计划风险 1）")

    if not ok_model:
        print(f"  ⊘ 跳过：{why}")
        return

    try:
        import requests
    except ImportError:
        print("  ⊘ 跳过：没装 requests，无法测 Ollama")
        return

    # 找 Ollama 和一个可用的模型
    try:
        r = requests.get("http://127.0.0.1:11434/api/tags", timeout=3)
        models = [m["name"] for m in r.json().get("models", [])]
    except Exception as e:
        print(f"  ⊘ 跳过：Ollama 未运行（{type(e).__name__}）")
        return

    if not models:
        print("  ⊘ 跳过：Ollama 里没有模型")
        return

    target = next((m for m in models if "qwen3.5:9b" in m), models[0])
    print(f"      测试模型: {target}")

    def measure():
        """跑一次生成，返回 tok/s"""
        payload = {
            "model": target,
            "prompt": "用一句话说明什么是摄像头。",
            "stream": False,
            "options": {"num_predict": 60},
        }
        t0 = time.time()
        r = requests.post("http://127.0.0.1:11434/api/generate",
                          json=payload, timeout=180)
        dt = time.time() - t0
        data = r.json()
        n = data.get("eval_count", 0)
        eval_ns = data.get("eval_duration", 1)
        return (n / (eval_ns / 1e9)) if eval_ns else (n / dt)

    print("      ① 基线（视觉闲置）…")
    base = measure()
    print(f"         {base:.1f} tok/s")

    # ── 造出真实的推理负载 ──
    print("      ② 视觉推理满载（连续 15 秒）…")
    stop = time.time() + 15
    import threading
    load_count = [0]

    def load():
        if not ok_cam_ok[0]:
            # 没摄像头就喂合成图：模型照样跑，CPU 照样被占
            img = np.random.randint(0, 255, (720, 1280, 3), dtype="uint8")
        while time.time() < stop:
            try:
                if ok_cam_ok[0]:
                    import cv2
                    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
                    for _ in range(3):
                        cap.read()
                    ret, f = cap.read()
                    cap.release()
                    if ret:
                        vision.analyze(f)
                else:
                    vision.analyze(img)
                load_count[0] += 1
            except Exception:
                time.sleep(0.05)

    th = threading.Thread(target=load, daemon=True)
    th.start()
    time.sleep(1.0)

    busy = measure()
    th.join(timeout=20)
    print(f"         {busy:.1f} tok/s（期间跑了 {load_count[0]} 次推理）")

    if base > 0:
        drop = (base - busy) / base * 100
        print(f"      下降 {drop:.1f}%")
        # 阈值定在 40%：视觉每 200ms 才取一帧，加上 threads=2 限制，
        # 正常应该掉得有限。掉超过 40% 说明线程数没限住。
        check(f"视觉满载时对话速度下降 < 40%（实测 {drop:.1f}%）", drop < 40,
              f"{base:.1f} → {busy:.1f} tok/s。若掉太多，检查 "
              f"vision.threads（当前 {vision._cfg['threads']}）和 OMP_NUM_THREADS")


#: 供 load() 读取摄像头可用性（闭包需要，写成可变容器）
ok_cam_ok = [False]


def main():
    print("视觉引擎验证（Phase 2）")
    print("=" * 56)

    ok_model, model_why = face_available()
    ok_cam, cam_why = has_camera()
    ok_cam_ok[0] = ok_cam

    print(f"\n模型: {'就位' if ok_model else '缺失 — ' + model_why}")
    print(f"摄像头: {'可用' if ok_cam else '不可用 — ' + cam_why}")

    test_model_load(ok_model, model_why)
    test_embedding_store(ok_model, model_why)
    test_real_detection(ok_cam, cam_why)
    test_llm_speed_under_vision(ok_model, model_why)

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
