"""表情纯函数（src/vision/emotion.py）手造输入断言

**这里一条都不碰模型** —— 验的全是模块级纯函数（`softmax` / `pick` /
`can_judge` / `crop_face` / `preprocess`）。理由和 test_pose.py 一样：
判决逻辑一行都不许藏在模型那条路上，否则它就没法被验。

★ 这个脚本**不宣称准确率**。模型的真实可用性由 `diag_emotion.py` 的真人段
（C 段）判，那一步必须由人坐在镜头前做 —— 没有标注数据，谁算出准确率谁是编的。
"""

import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _console  # noqa: F401,E402

import numpy as np  # noqa: E402

from src.vision import emotion  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "vision" / "emotion.py"
POSE_SRC = ROOT / "src" / "vision" / "pose.py"

HEAVY = {"numpy", "cv2", "onnxruntime", "ultralytics", "torch"}

_results = []


def check(name, cond, detail=""):
    _results.append(bool(cond))
    print(f"  {'✓' if cond else '✗'} {name}")
    if not cond and detail:
        print(f"      {detail}")
    return bool(cond)


def section(title):
    print(f"\n{'─' * 56}\n{title}\n{'─' * 56}")


# ─────────────── 1. softmax ───────────────

def test_softmax():
    section("1. softmax：这个模型吐的是 logits，必须过这一步")
    p = emotion.softmax([0.0, 0.0])
    check("全等 logits → 均匀分布", p == [0.5, 0.5])
    check("和恒为 1", abs(sum(emotion.softmax([1.0, 2.0, 3.0])) - 1.0) < 1e-12)

    big = emotion.softmax([1000.0, 999.0])
    check("★ 大数不溢出（先减 max 的意义）",
          abs(sum(big) - 1.0) < 1e-12 and big[0] > big[1], f"实际 {big}")
    neg = emotion.softmax([-1000.0, -1001.0])
    check("全负数也正常（logits 本来就可为负）",
          abs(sum(neg) - 1.0) < 1e-12 and neg[0] > neg[1], f"实际 {neg}")

    check("空输入 → 空列表", emotion.softmax([]) == [])

    # 实测契约：这个模型的输出 sum ≈ 0.37–0.43、有负值。直接当概率用是废数。
    raw = [4.04, 1.69, -0.26, 3.19, -0.2, -3.05, -2.44, -2.53]
    sp = emotion.softmax(raw)
    check("★ 拿 diag 实测的那组原始输出过一遍：8 个概率、和 1、最大的是第 0 个",
          len(sp) == 8 and abs(sum(sp) - 1) < 1e-9 and sp.index(max(sp)) == 0,
          f"实际 {[round(v, 3) for v in sp]}")


# ─────────────── 2. pick ───────────────

def test_pick():
    section("2. pick：取 top-1 并标出这个结论虚不虚")
    r = emotion.pick([0.1, 0.7, 0.2])
    check("取到最大值并映射成标签",
          r["label"] == "happiness" and abs(r["prob"] - 0.7) < 1e-9)
    check("0.7 ≥ 0.45 → confident", r["confident"] is True)

    check("★ 分布平的时候标不自信（0.34 那种时候不该斩钉截铁）",
          emotion.pick([0.34, 0.33, 0.33])["confident"] is False)
    check("阈值是闭区间（恰好 0.45 算自信，差一点点就不算）",
          emotion.pick([0.45, 0.40])["confident"] is True
          and emotion.pick([0.44, 0.40])["confident"] is False)

    check("空输入 → None", emotion.pick([]) is None and emotion.pick(None) is None)
    check("标签比概率少时不越界（返回序号而不是抛异常）",
          emotion.pick([0.1, 0.9], labels=("only",))["label"] == "1")
    check("★ min_top=0.0 可以让 diag 拿到「原始结论」（评估时不该被闸门挡掉）",
          emotion.pick([0.34, 0.66], min_top=0.0)["label"] == "happiness")


# ─────────────── 3. can_judge ───────────────

def test_can_judge():
    section("3. can_judge：判不了就说判不了，绝不猜")
    for bad in (None, [], [1, 2], [0, 0, 0, 50]):
        ok, why = emotion.can_judge(bad)
        check(f"没有脸（{bad!r}）→ 拒绝", ok is False and why == "没有脸")

    ok, why = emotion.can_judge([0, 0, 10, 10], frame_w=1000)
    check("脸太小 → 拒绝", ok is False and why == "脸太小")
    check("★ 脸大小的判据是**比例**不是像素（同一个框，画面宽 100 就够）",
          emotion.can_judge([0, 0, 10, 10], frame_w=100)[0] is True)
    check("frame_w 不给就不按大小拦",
          emotion.can_judge([0, 0, 5, 5])[0] is True)

    for face in ("side", "back"):
        ok, why = emotion.can_judge([0, 0, 100, 100], facing=face)
        check(f"facing={face} → 拒绝（{why}）", ok is False and why == "不是正脸")
    check("★ facing=front / None 都放行（None = 没拿到姿态，不该当成侧脸）",
          emotion.can_judge([0, 0, 100, 100], facing="front")[0] is True
          and emotion.can_judge([0, 0, 100, 100], facing=None)[0] is True)


# ─────────────── 4. crop_face / to_gray ───────────────

def test_crop():
    section("4. crop_face：越界直接截，不补边")
    frame = np.zeros((100, 100, 3), np.uint8)
    frame[40:60, 40:60] = 200                 # 一块亮区当"脸"
    g = emotion.crop_face(frame, [40, 40, 20, 20])
    check("裁出来是灰度（2 维）", g is not None and g.ndim == 2)
    check("★ margin 真的向外扩了（0.10 × 20 = 2px → 24×24）",
          g.shape == (24, 24), f"实际 {g.shape}")

    # 框从 -20 起、宽 50、margin 5 → 越过左上角 25px，画面里剩 35px
    edge = emotion.crop_face(frame, [-20, -20, 50, 50])
    check("框有一半在画面外 → 裁出剩下那半，尺寸变小而不是补黑边",
          edge is not None and edge.shape == (35, 35), f"实际 {None if edge is None else edge.shape}")

    check("框完全在画面外 → None（不是空数组，也不是全黑图）",
          emotion.crop_face(frame, [500, 500, 50, 50]) is None)
    check("宽/高为 0 → None", emotion.crop_face(frame, [10, 10, 0, 20]) is None)
    check("frame 是 None → None", emotion.crop_face(None, [10, 10, 20, 20]) is None)

    gray = np.full((8, 8), 7, np.uint8)
    check("★ 已是灰度就直通（同一个对象，不白跑一次 cvtColor）",
          emotion.to_gray(gray) is gray)
    check("BGR 走 cv2（cv2 是函数内 import 的）",
          emotion.to_gray(np.zeros((8, 8, 3), np.uint8)).ndim == 2)
    check("None 直通 None", emotion.to_gray(None) is None)


# ─────────────── 5. preprocess ───────────────

def test_preprocess():
    section("5. preprocess：★ raw 0–255，不除 255")
    x = emotion.preprocess(np.full((64, 64), 255, np.uint8))
    check("形状是 NCHW 的 [1, 1, 64, 64]", x.shape == (1, 1, 64, 64), f"实际 {x.shape}")
    check("dtype float32", x.dtype == np.float32)
    check("★ 满值 255 进去，最大值出来**还是 255**（除 255 的话这里会是 1.0）",
          float(x.max()) == 255.0, f"实际 {float(x.max())}")

    big = emotion.preprocess(np.full((200, 300), 128, np.uint8))
    check("大图缩到 64×64（长宽比不管，模型要的就是方形）",
          big.shape == (1, 1, 64, 64))
    check("灰度直通到 resize 那一步，BGR 也能收",
          emotion.preprocess(np.zeros((80, 80, 3), np.uint8)).shape == (1, 1, 64, 64))
    check("None → None", emotion.preprocess(None) is None)


# ─────────────── 6. 静态 ───────────────

def _top_modules(path):
    out = set()
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Import):
            out.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            out.add(node.module or "")
    return out


def _all_modules(path):
    """任意深度的 import（只取顶层包名）。"""
    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            out.add((node.module or "").split(".")[0])
    return out


def test_static():
    section("6. 静态：纯函数层零重依赖 / 路径不硬编码")
    check("顶层只 import math",
          _top_modules(SRC) == {"math"}, f"实际：{sorted(_top_modules(SRC))}")
    check("★ 重库只出现在函数内（顶层能零依赖地被测试与 diag 调用）",
          not (HEAVY & _top_modules(SRC)), f"顶层混进了：{sorted(HEAVY & _top_modules(SRC))}")
    check("这些库确实用得到（只是下沉了）—— 不是「其实没引」",
          {"numpy", "cv2", "onnxruntime"} <= _all_modules(SRC),
          f"实际：{sorted(_all_modules(SRC))}")
    check("探针：同一把尺子在 pose.py 上能量出函数内的 ultralytics（不是空扫描）",
          "ultralytics" in _all_modules(POSE_SRC))

    src = SRC.read_text(encoding="utf-8")
    check("★ 模型路径来自 paths，不是字面量（全文件没有 .onnx 字符串）",
          ".onnx" not in src and "paths.EMOTION_ONNX" in src)
    check("★ 不落盘：整个文件没有任何写文件的调用",
          not any(w in src for w in ("imwrite", "imencode", "torch.save",
                                     "'wb'", '"wb"', "savez")))


def test_labels_zh():
    section("7. 中文词表：与 LABELS 一一对应，且只用描述性的词")

    keys = set(emotion.LABELS_ZH)
    check("★ 8 类**一个不缺、一个不多**（漏一个 = 那一类在界面上显示英文）",
          keys == set(emotion.LABELS),
          f"缺 {sorted(set(emotion.LABELS) - keys)} / 多 {sorted(keys - set(emotion.LABELS))}")
    check("○ 非空探针：这张表真的抽到了 8 条（不是两个空集相等）",
          len(keys) == 8 and len(emotion.LABELS) == 8, f"实际 {len(keys)}")
    check("★ 每个中文值都不是空的（空串在界面上就是「表情：」后面什么也没有）",
          all(str(v).strip() for v in emotion.LABELS_ZH.values()),
          f"实际 {emotion.LABELS_ZH}")

    # ★ 硬规格：界面措辞只用**描述性**的词。这几个是"下结论"的词，
    #   出现在这张表里就说明有人把 FER+ 的英文类名直接翻成了judgment。
    banned = ("愤怒", "攻击", "威胁", "暴力", "危险", "凶")
    hit = [v for v in emotion.LABELS_ZH.values() if any(b in v for b in banned)]
    check("★ 词表里没有下结论的词（硬规格：只描述，不judgment）",
          not hit, f"实际命中：{hit}")

    # ★ 一处**真变异探针**：临时把一类的中文改掉，确认上面那条"一一对应"
    #   量的是真东西（改坏了会红），然后还原。
    old = emotion.LABELS_ZH["happiness"]
    try:
        del emotion.LABELS_ZH["happiness"]
        check("○ 变异探针：拿掉一类之后「一一对应」那条**确实会红**",
              set(emotion.LABELS_ZH) != set(emotion.LABELS))
    finally:
        emotion.LABELS_ZH["happiness"] = old


def main():
    print("表情纯函数（src/vision/emotion.py）")
    print("=" * 56)
    test_softmax()
    test_pick()
    test_can_judge()
    test_crop()
    test_preprocess()
    test_static()
    test_labels_zh()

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
