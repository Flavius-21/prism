"""表情模型（FER+ ONNX）真机评估 —— 决定 `src/vision/emotion.py` 接不接

计划原文：「**本阶段第一件事是评估，不是集成**：先写一份诊断脚本，喂真实裁脸图，
看它到底判不判得动、判错成什么样」「★ **若评估证明它没用**：只保留几何线索
那一行，表情那一行显示「不可判」……**不为了交付而接一个会乱说的东西。**」
这个脚本就是那次评估。

★ 它**不宣称准确率** —— 没有标注数据。任何人从这份输出里读出"准确率 85%"
都是读错了。它能回答的只有：**稳不稳、动不动、和不和你的观察对得上。**

三段：

  A. 契约与耗时 —— I/O 形状、类别顺序到底读不读得出来、单帧多少毫秒
  B. 它会不会乱说 —— 非人脸 / 合成图喂进去，看输出随不随输入变
     ★ 顺带复验「输入必须是 raw 0–255」：按 1/255 缩放后，三张**完全不同**的图
       会塌成几乎同一个向量 —— 那就是"网络对输入内容失明"的直接证据
  C. 真人 —— 连续裁脸，量**相邻帧 top-1 的抖动率**（"判不判得动"的自动化代理，
     不需要标注数据）+ 两段式对照（先平静、再笑一个），自动比对两段分布

★ 隐私硬约束：**一帧裁图都不落盘**。全部在内存里，跑完什么都不剩。
"""

import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _console  # noqa: F401  Windows 控制台 UTF-8

import numpy as np  # noqa: E402

from src import paths  # noqa: E402
from src.vision import emotion  # noqa: E402

TIMING_N = 20        # 计时跑多少次（取中位）
PHASE_FRAMES = 12    # C 段每段采多少帧


def section(title):
    print(f"\n{'─' * 66}\n{title}\n{'─' * 66}")


def _vec(sess, arr):
    """直接喂一张 64×64 灰度（float32，**不缩放**）→ 8 个原始输出。"""
    x = np.asarray(arr, dtype=np.float32).reshape(1, 1, 64, 64)
    return list(sess.run(None, {sess.get_inputs()[0].name: x})[0].reshape(-1))


def _fmt(v, n=6):
    return "[" + " ".join(f"{x:+.2f}" for x in list(v)[:n]) + " …]"


def _maxdiff(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


# ─────────────── A. 契约与耗时 ───────────────

def section_a(cls):
    section("A. 契约与耗时")

    p = Path(cls.model_path)
    if not p.exists():
        print(f"  ✗ 模型不在：{p}")
        return None
    print(f"  模型：{p}")
    print(f"  字节：{p.stat().st_size:,}")

    sess = cls.session()
    for i in sess.get_inputs():
        print(f"  输入 {i.name}: {list(i.shape)} {i.type}")
    for o in sess.get_outputs():
        print(f"  输出 {o.name}: {list(o.shape)} {o.type}")

    md = sess.get_modelmeta()
    print(f"  producer={md.producer_name}  graph={md.graph_name}  domain={md.domain}")
    meta = dict(md.custom_metadata_map or {})
    print(f"  custom_metadata_map={meta or '{}（空）'}")
    print(f"  → 类别顺序在这份文件里**读不出来**：表是空的，"
          f"代码里的 LABELS 只能靠 C 段由你确认")

    patch = np.full((96, 96), 128, np.uint8)
    ts = []
    for _ in range(TIMING_N):
        t0 = time.perf_counter()
        cls.probs(patch)
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    print(f"  单帧耗时：中位 {ts[len(ts) // 2]:.2f}ms / 最快 {ts[0]:.2f}ms / "
          f"最慢 {ts[-1]:.2f}ms（{TIMING_N} 次，含预处理）")
    return sess


# ─────────────── B. 它会不会乱说 ───────────────

def synth():
    """六张合成图。**没有一张是真人脸** —— 这一段的全部意义就在于此。"""
    rng = np.random.default_rng(0)
    h = w = 64
    yy, xx = np.mgrid[0:h, 0:w]

    face = np.full((h, w), 60, np.uint8)                     # 画出来的"脸"
    face[((xx - 32) / 22.0) ** 2 + ((yy - 34) / 28.0) ** 2 <= 1] = 190
    face[24:29, 22:28] = 40                                  # 左眼
    face[24:29, 37:43] = 40                                  # 右眼
    face[44:46, 26:39] = 50                                  # 嘴

    return {
        "均匀灰128": np.full((h, w), 128, np.uint8),
        "纯黑0": np.zeros((h, w), np.uint8),
        "纯白255": np.full((h, w), 255, np.uint8),
        "噪声": rng.integers(0, 256, (h, w), dtype=np.uint8),
        "渐变": np.tile(np.linspace(0, 255, w, dtype=np.uint8), (h, 1)),
        "画的脸": face,
    }


def section_b(cls, sess):
    section("B. 它会不会乱说（全部是非人脸输入）")
    figs = synth()
    for name, g in figs.items():
        probs = cls.probs(g)
        top = emotion.pick(probs)
        print(f"  {name:<8} → {top['label']:<10} {top['prob']:.3f}"
              f"  {'（自信）' if top['confident'] else '（不自信）'}"
              f"   原始 {_fmt(_vec(sess, g), 4)}")

    print("\n  ★ 输入尺度复验（raw 0–255 还是 0–1）：")
    keys = ["均匀灰128", "噪声", "渐变"]
    raw = {k: _vec(sess, figs[k]) for k in keys}
    sc = {k: _vec(sess, figs[k].astype(np.float32) / 255.0) for k in keys}
    for fam, name in ((raw, "raw 0–255"), (sc, "缩放到 0–1")):
        a, b = keys[0], keys[1]
        c = keys[2]
        print(f"    {name:<10} 三张图两两最大差："
              f"灰/噪声 {_maxdiff(fam[a], fam[b]):.3f}  "
              f"灰/渐变 {_maxdiff(fam[a], fam[c]):.3f}  "
              f"噪声/渐变 {_maxdiff(fam[b], fam[c]):.3f}")
    print("    （缩放那一行差得越小 = 网络对'图里是什么'越失明）")


# ─────────────── C. 真人 ───────────────

def _phase(cls, camera, fe, frames=PHASE_FRAMES):
    """连续采若干帧、裁脸、跑模型。返回每帧的结论（采不到的就是空的）。"""
    out = []
    for i in range(frames):
        with camera.borrow() as frame:
            if frame is None:
                print(f"    第 {i + 1:2d} 帧：取不到画面")
                continue
            w = frame.shape[1]
            best = None
            for f in fe.detect(frame):
                ok, _ = emotion.can_judge(f["bbox"], frame_w=w)
                if ok and (best is None or f["bbox"][2] > best["bbox"][2]):
                    best = f          # 画面里有多张脸时取最大的那张（离得最近的）
            if best is None:
                print(f"    第 {i + 1:2d} 帧：没有可判的脸（太远 / 侧脸 / 没人）")
                continue
            probs = cls.probs(emotion.crop_face(frame, best["bbox"]))
            if probs is None:
                print(f"    第 {i + 1:2d} 帧：裁脸失败")
                continue
            top = emotion.pick(probs, min_top=0.0)
            order = sorted(range(len(probs)), key=lambda k: -probs[k])[:3]
            t3 = "  ".join(f"{emotion.LABELS[k]} {probs[k]:.2f}" for k in order)
            out.append({"label": top["label"], "prob": top["prob"]})
            print(f"    第 {i + 1:2d} 帧：{top['label']:<10} {top['prob']:.2f}   | {t3}")
    return out


def _jitter(samples):
    """相邻帧 top-1 变了多少次 / 比较次数。判不动的话它会很高。"""
    if len(samples) < 2:
        return None
    ch = sum(1 for a, b in zip(samples, samples[1:]) if a["label"] != b["label"])
    return ch / (len(samples) - 1)


def _summarize(name, samples):
    if not samples:
        print(f"  {name}：一帧都没采到")
        return None
    dist = Counter(s["label"] for s in samples)
    common, n = dist.most_common(1)[0]
    mean_p = sum(s["prob"] for s in samples) / len(samples)
    j = _jitter(samples)
    top = "  ".join(f"{k}×{v}" for k, v in dist.most_common())
    print(f"  {name}：{len(samples)} 帧   众数 {common}（{n}/{len(samples)}）   "
          f"平均 top 概率 {mean_p:.2f}   抖动率 "
          f"{'—' if j is None else f'{j:.0%}'}")
    print(f"      分布：{top}")
    return {"mode": common, "jitter": j, "n": len(samples)}


def section_c(cls):
    section("C. 真人（★ 一帧都不落盘）")
    from src.modules.camera import camera
    from src.vision.face_engine import FaceEngine

    print(f"  规则：{PHASE_FRAMES} 帧一段，中间会停下来等你。"
          f"**脸正对镜头、别动、别说话。**")
    print("  第一段：保持平常表情。")
    input("  准备好了按回车开始…")
    fe = FaceEngine(model="buffalo_s", warmup=True)   # 不是单例，现场构造
    calm = _phase(cls, camera, fe)
    c = _summarize("平静段", calm)

    print("\n  第二段：**笑一个**（保持住别笑完就收）。")
    input("  笑好了按回车开始…")
    smile = _phase(cls, camera, fe)
    s = _summarize("微笑段", smile)

    section("C 的结论（自己判断，脚本不替你下结论）")
    if not calm or not smile:
        print("  ⚠️ 有一段没采到脸 —— 这次评估是**不完整的**，别拿它下结论。")
        return
    if c["mode"] == s["mode"]:
        print(f"  ★ 两段的众数**是同一个**（{c['mode']}）：它对这个变化没有反应。")
    else:
        print(f"  ★ 两段的众数不同（{c['mode']} → {s['mode']}）：它确实随输入变了。"
              f"**但类别顺序仍要你亲眼确认**（见下）。")
    for tag, r in (("平静段", c), ("微笑段", s)):
        if r["jitter"] is not None and r["jitter"] > 0.4:
            print(f"  ★ {tag}的抖动率 {r['jitter']:.0%}：同一个人没怎么动，"
                  f"相邻帧的 top-1 却一直在换 —— 这是**判不动**的典型形状。")
    print("\n  ★ 类别顺序（`emotion.LABELS` 是照 FER+ 抄的，模型文件里读不出来）：")
    print("     你笑的那一段，上面 top-3 里排第一的是不是 happiness？")
    print("     如果不是，`LABELS` 的顺序就是错的 —— 那比「判不准」更糟，"
          "因为它**看起来完全正常**，只是把笑说成难过。")


def main():
    print("=" * 66)
    print("表情模型真机评估（FER+ / emotion-ferplus-8.onnx）")
    print("=" * 66)

    cls = emotion.EmotionClassifier(warmup=True)
    try:
        sess = section_a(cls)
    except Exception as e:                       # noqa: BLE001
        print(f"\n  ✗ 模型起不来：{type(e).__name__}: {e}")
        print("  → 这一阶段到此为止：表情那条线接不了，界面上写「不可判」。")
        return 1
    if sess is None:
        return 1

    section_b(cls, sess)
    try:
        section_c(cls)
    except KeyboardInterrupt:
        print("\n  已中断（没采到真人那一段，评估不完整）。")
    except EOFError:
        # 没有交互输入（例如被重定向 / 自动化跑）—— A、B 两段照样有效
        print("\n  ⚠️ 没有交互输入，跳过了真人那一段。"
              "★ 光凭 A、B 两段**不能**决定接不接：那两段只能证明它不乱说，"
              "证明不了它判得动。")

    print("\n" + "=" * 66)
    print("怎么读这份输出（看现象，别看数字）：")
    print("  1. B 段：非人脸输入能不能被区分 —— 三张完全不同的图给出同一个向量，")
    print("     说明它对这些输入是瞎的（这也是 preprocess 不除 255 的依据）")
    print("  2. C 段抖动率：同一个人没动的时候 top-1 换来换去 = 判不动")
    print("  3. C 段两段对照：平静和微笑给出同一个众数 = 对表情没反应")
    print("  4. 类别顺序**只有你能确认**。这一条错了，界面上会自信地说反话")
    print("  ⚠️ 这份输出**给不出准确率** —— 没有标注数据，谁算出准确率谁是编的。")
    print("=" * 66)
    return 0


if __name__ == "__main__":
    sys.exit(main())
