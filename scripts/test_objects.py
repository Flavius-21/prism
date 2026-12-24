"""识物（src/vision/objects.py）手造输入断言

**这里一条都不碰真模型** —— 验的全是模块级纯函数（`box_area` / `dedupe` /
`clean`）和 `ObjectDetector` 的加载契约。理由和 test_pose.py / test_emotion.py
一样：判决逻辑一行都不许藏在模型那条路上，否则它就没法被验。

★ 这个脚本**不宣称准确率**。YOLO-World 在真人真物上认得准不准，只能靠
Phase 5 那个真机诊断脚本对着实物跑一遍看 —— **这里故意不写它的文件名**：
它现在还不存在，而 `test_repo_refs.py` 会（正确地）因为「注释里提到了一个
不存在的脚本」报红。它写出来之后，这里再改成真名字。
这里验的是"接线对不对"。
"""

import ast
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _console  # noqa: F401,E402

from src.vision import objects, vocab  # noqa: E402
from src.vision import tracker  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "vision" / "objects.py"
BAKE_SRC = ROOT / "scripts" / "bake_world_vocab.py"
VISION_SRC = ROOT / "src" / "modules" / "vision.py"

HEAVY = {"numpy", "cv2", "onnxruntime", "ultralytics", "torch", "clip"}

_results = []


def check(name, cond, detail=""):
    _results.append(bool(cond))
    print(f"  {'✓' if cond else '✗'} {name}")
    if not cond and detail:
        print(f"      {detail}")
    return bool(cond)


def section(title):
    print(f"\n{'─' * 56}\n{title}\n{'─' * 56}")


def det(bbox, score=0.9, en="knife"):
    return {"bbox": list(bbox), "score": score, "en": en}


# ─────────────── 1. box_area / dedupe ───────────────

def test_dedupe():
    section("1. dedupe：近义词去重（同一件实物只留一条）")
    check("面积就是宽乘高", objects.box_area([0, 0, 30, 20]) == 600.0)
    check("负的宽高算 0，不是负数", objects.box_area([0, 0, -5, 20]) == 0.0)
    check("框不合法 → 0（不是抛异常）",
          objects.box_area(None) == 0.0 and objects.box_area([1, 2]) == 0.0)

    check("空输入 → 空", objects.dedupe([]) == [])

    # 两件真的分开的东西：都是刀，但**不是同一把**
    a, b = det([0, 0, 60, 60], 0.70), det([300, 0, 60, 60], 0.65)
    check("★ 两把分开的刀都留着 —— 去重去的是「同一件实物」，不是「同一个名字」",
          len(objects.dedupe([a, b])) == 2)

    # 同一件实物被两个近义词同时点亮
    k1 = det([100, 100, 200, 200], 0.72, "knife")
    k2 = det([102, 101, 198, 199], 0.55, "kitchen knife")
    kept = objects.dedupe([k2, k1])
    check("★ 同一件实物上 knife + kitchen knife → 只留一条",
          len(kept) == 1, f"实际留了 {len(kept)} 条")
    check("留的是分高的那个（不是先来先得）", kept[0]["en"] == "knife")
    check("留的是**原对象**，字段没被改写", kept[0] is k1)

    # 同分时留面积大的
    big = det([0, 0, 100, 100], 0.50, "bottle")
    small = det([5, 5, 80, 80], 0.50, "wine bottle")
    check("★ 同分时留面积大的（排序键是确定的，不靠字典序碰运气）",
          objects.dedupe([small, big])[0]["en"] == "bottle")

    # 三个近义词叠在一件实物上
    trio = [det([0, 0, 100, 100], 0.30, "package"),
            det([2, 2, 99, 99], 0.60, "backpack"),
            det([1, 1, 98, 98], 0.45, "box")]
    check("三个近义词叠在一起也只留一条",
          [d["en"] for d in objects.dedupe(trio)] == ["backpack"])

    # 阈值边界：IoU 恰好 0.60 算同一件
    # [0,0,100,100] 与 [40,0,100,100] → 交 60×100、并 14000 → 0.4286（低于阈值）
    check("重叠不够就不合并（挨着的两个杯子各留各的）",
          len(objects.dedupe([det([0, 0, 100, 100]), det([40, 0, 100, 100])])) == 2)


# ─────────────── 2. clean ───────────────

def test_clean():
    section("2. clean：筛掉不该上屏的，富化该上屏的")

    check("空输入 → 空（None 也不炸）",
          objects.clean([]) == [] and objects.clean(None) == [])

    check("★ person 组丢掉（那是人脸/姿态那条线的活）",
          objects.clean([det([0, 0, 400, 400], 0.99, "person")]) == [])

    check("低于 CONF_MIN 丢掉",
          objects.clean([det([0, 0, 400, 400], 0.29)]) == []
          and len(objects.clean([det([0, 0, 400, 400], 0.30)])) == 1)
    check("★ 阈值是闭区间（0.30 算数）", objects.CONF_MIN == 0.30)

    small = det([0, 0, 15, 15])
    check("太小（不足画面宽 2%）丢掉", objects.clean([small], frame_w=1000) == [])
    check("★ 同一个框，画面窄一点就算数（判据是比例不是像素）",
          len(objects.clean([small], frame_w=500)) == 1)
    check("frame_w 不给就不按大小拦", len(objects.clean([small])) == 1)

    check("宽或高为 0 丢掉（退化框）",
          objects.clean([det([0, 0, 0, 50])]) == []
          and objects.clean([det([0, 0, 50, 0])]) == [])

    one = objects.clean([det([10, 20, 300, 200], 0.8123, "knife")])
    check("★ 输出恰好 6 个键（下游risk引擎读的就是这几个）",
          len(one) == 1 and set(one[0]) == {"bbox", "score", "en", "zh", "group", "area"},
          f"实际 {sorted(one[0]) if one else None}")
    r = one[0]
    check("bbox 保持 [x, y, w, h] 像素、左上角", r["bbox"] == [10.0, 20.0, 300.0, 200.0])
    check("分数是四舍五入过的读数", r["score"] == 0.812)
    check("面积 = 宽 × 高", r["area"] == 60000.0)
    check("★ zh / group 来自 vocab，不是这里拼的",
          r["zh"] == vocab.zh_of("knife") and r["group"] == vocab.group_of("knife"))

    weird = objects.clean([det([0, 0, 300, 200], 0.9, "ufo")])
    check("★ 词表里没有的名字：group 退成最保守的 object、zh 原样回英文",
          weird[0]["group"] == "object" and weird[0]["zh"] == "ufo")

    far = objects.clean([det([0, 0, 50, 50], 0.9), det([0, 0, 300, 300], 0.9)])
    check("★ 按面积降序 —— 近的东西先显示", [d["area"] for d in far] == [90000.0, 2500.0])

    # ★ 去重必须**真的接在 clean 里** —— 第 1 节直接验 `dedupe()` 这个函数，
    #   所以把 clean 里那次调用摘掉它照样全绿（这条破坏第一版就是这么假绿的）。
    same = objects.clean([det([100, 100, 200, 200], 0.80, "knife"),
                          det([102, 101, 198, 199], 0.60, "kitchen knife")])
    check("★ clean 里真的接了去重：一件实物两个标签 → 只留一行（留分高的）",
          len(same) == 1 and same[0]["en"] == "knife", f"实际 {[d['en'] for d in same]}")

    many = objects.clean([det([i * 60, 0, 50, 50], 0.9) for i in range(20)])
    check("超过 MAX_ITEMS 就截断",
          len(many) == objects.MAX_ITEMS == 12, f"实际 {len(many)}")

    # 一帧里既有该丢的也有该留的
    mixed = objects.clean([
        det([0, 0, 400, 400], 0.99, "person"),
        det([0, 0, 400, 400], 0.10, "knife"),
        det([500, 0, 400, 400], 0.80, "knife"),
    ], frame_w=1280)
    check("★ 混在一起的：只留下那一条该留的",
          len(mixed) == 1 and mixed[0]["en"] == "knife" and mixed[0]["bbox"][0] == 500.0)


# ─────────────── 3. 词表复验 ───────────────

class _Names:
    """只带 `names` 属性的桩，专门喂给 `_check_names`。"""

    def __init__(self, names):
        self.names = names


def test_check_names():
    section("3. _check_names：★ 顺序即索引，对不上宁可不启动")
    want = list(vocab.en_names())

    check("逐位相同的 dict 放行",
          objects.ObjectDetector._check_names(_Names(dict(enumerate(want)))) is None)
    check("list 形式也收（ultralytics 两种都出现过）",
          objects.ObjectDetector._check_names(_Names(list(want))) is None)

    swapped = list(want)
    swapped[0], swapped[1] = swapped[1], swapped[0]
    try:
        objects.ObjectDetector._check_names(_Names(dict(enumerate(swapped))))
        err = None
    except RuntimeError as e:
        err = str(e)
    check("★ 两条名字**换了个位置** → 拒绝（长度一样、内容一样，只有顺序不同）",
          err is not None, f"实际 {err!r}")
    check("报错里说清了该怎么办（重跑烘焙脚本）",
          err is not None and "bake_world_vocab" in err and "vocab.py" in err)

    try:
        objects.ObjectDetector._check_names(_Names(list(want) + ["extra"]))
        err2 = None
    except RuntimeError as e:
        err2 = str(e)
    check("长度不同 → 拒绝，且报出两边的条数",
          err2 is not None and str(len(want)) in err2, f"实际 {err2!r}")


# ─────────────── 4. 加载契约（全程用桩，不碰真 ultralytics） ───────────────

def test_loading():
    section("4. ObjectDetector：懒加载 / 失败粘住 / 复验真的接在加载路径上")
    saved = sys.modules.get("ultralytics")
    calls = []

    class _Boom:
        def __init__(self, *a, **k):
            calls.append(a)
            raise RuntimeError("假装权重文件不在")

    stub = types.ModuleType("ultralytics")
    stub.YOLO = _Boom
    sys.modules["ultralytics"] = stub
    try:
        d = objects.ObjectDetector(weights="不存在.pt", warmup=False)
        check("还没用的时候没有加载任何东西（懒加载）",
              d.loaded is False and d.error is None and calls == [])

        try:
            d.model()
            first = None
        except RuntimeError as e:
            first = str(e)
        check("加载失败 → 抛 RuntimeError，并说清是识物模型加载失败",
              first is not None and "识物模型加载失败" in first, f"实际 {first!r}")
        check("★ 失败粘住：error 有内容、loaded 仍是 False",
              d.error is not None and d.loaded is False)

        try:
            d.model()
            second = None
        except RuntimeError as e:
            second = str(e)
        check("★ 第二次不再重试（只构造了一次模型）",
              len(calls) == 1 and second == first, f"构造了 {len(calls)} 次")

        # 词表复验必须**真的接在加载路径上**，否则它只是个没人调的函数
        class _Stub:
            def __init__(self, w):
                swapped = list(vocab.en_names())
                swapped[0], swapped[1] = swapped[1], swapped[0]
                self.names = dict(enumerate(swapped))

        stub.YOLO = _Stub
        bad = objects.ObjectDetector(weights="错位的.pt", warmup=False)
        try:
            bad.model()
            bad_err = None
        except RuntimeError as e:
            bad_err = str(e)
        check("★★ 加载时**真的**复验了词表（桩的词表错位 → 起不来）",
              bad_err is not None and "对不上" in bad_err, f"实际 {bad_err!r}")
        check("错位的模型不会被当成加载成功的",
              bad.loaded is False and bad.error is not None)

        class _Good:
            def __init__(self, w):
                self.names = dict(enumerate(vocab.en_names()))

        stub.YOLO = _Good
        good = objects.ObjectDetector(weights="对的.pt", warmup=False)
        check("词表对得上 → loaded 变 True、error 仍是 None",
              good.model() is not None and good.loaded is True and good.error is None)
        check("★ 默认权重是烘焙产物 WORLD_WEIGHTS，不是 WORLD_BASE_WEIGHTS",
              "worldv2-pma" in objects.ObjectDetector(weights=None, warmup=False).weights)
    finally:
        if saved is None:
            sys.modules.pop("ultralytics", None)
        else:
            sys.modules["ultralytics"] = saved


# ─────────────── 5. detect 那一层把这一帧的宽度接下去 ───────────────

def test_detect_wiring():
    section("5. detect：★ frame_w 取自这一帧，不是配置里的数")

    class _Fake(objects.ObjectDetector):
        def __init__(self, raw):
            super().__init__(weights="x.pt", warmup=False)
            self._raw = raw

        def detect_raw(self, frame):
            return self._raw

    class _Frame:
        def __init__(self, shape):
            self.shape = shape

    raw = [det([0, 0, 20, 30], 0.9, "knife")]   # 20px 宽
    out = _Fake(raw).detect(_Frame((480, 1280, 3)))
    check("★ 画面 1280 宽时 20px 的框被拦掉（2% = 25.6px）", out == [])
    check("★ 同一个 20px 框，画面 640 宽就留下（阈值跟着这一帧走）",
          len(_Fake(raw).detect(_Frame((480, 640, 3)))) == 1)
    check("没有 shape 的东西也不炸（拿不到宽度就不按大小拦）",
          len(_Fake(raw).detect("not a frame")) == 1)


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
    """源码里所有 import 的**包全路径**（顶层和函数内都算）。

    ★ 收完整路径而不是首段：`from src.memory import store` 与
      `from src.vision import vocab` 的首段都是 `src`，按首段收的话
      「识物开始写事件」这条破坏**量不出来**（第一版就是这么假绿的）。
    """
    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            out.add(node.module or "")
    return out


def _called(path):
    """源码里所有被**调用**的名字（`f(...)` 取 `f`，`a.f(...)` 取 `f`）。"""
    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name):
                out.add(f.id)
            elif isinstance(f, ast.Attribute):
                out.add(f.attr)
    return out


def _attrs(path):
    """源码里出现过的**标识符**：`a.b` 取 `b`，裸名字 `X` 也算。

    ★ 两样都要：`objects.py` 里是 `paths.WORLD_WEIGHTS`（Attribute），
      而 `paths.py` 里是 `WORLD_WEIGHTS = ...`（赋值语句的 Name）——
      只认 Attribute 的话，拿 paths.py 当探针会量出**空**，
      而空会让「没有 WORLD_BASE_WEIGHTS」那条一次通过。
    """
    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Attribute):
            out.add(node.attr)
        elif isinstance(node, ast.Name):
            out.add(node.id)
    return out


def _defs(path):
    """源码里所有函数/方法的**定义**名。"""
    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.add(node.name)
    return out


def _strings(path):
    """源码里所有字符串**字面量**（注释不在其中 —— 这正是用 AST 的理由）。"""
    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            out.add(node.value)
    return out


def test_static():
    section("6. 静态：零 CLIP / 不落盘 / 不写库 / 只有一份 IoU")
    # ★ 判据一律走 AST，不走文本子串：objects.py 的 docstring 里**故意**写着
    #   「绝不调 set_classes()」和「不是 WORLD_BASE_WEIGHTS」—— 子串匹配会把
    #   这两句解释性的话判成违规（check_audio_env.py 第 3b 节栽过同一个坑）。
    src = SRC.read_text(encoding="utf-8")

    check("★ 顶层不 import 重库",
          not (HEAVY & _top_modules(SRC)), f"顶层混进了：{sorted(HEAVY & _top_modules(SRC))}")
    check("这些库确实用得到（只是下沉到函数里了）—— 不是「其实没引」",
          {"ultralytics", "numpy"} <= _all_modules(SRC),
          f"实际：{sorted(_all_modules(SRC))}")
    check("探针：同一把尺子在 pose.py 上能量出函数内的 ultralytics",
          "ultralytics" in _all_modules(ROOT / "src" / "vision" / "pose.py"))

    check("★★ 全文件零 `set_classes` 调用（运行时绝不碰 CLIP 文本编码）",
          "set_classes" not in _called(SRC))
    check("探针：这把尺子在烘焙脚本上能量出 set_classes（不是空扫描）",
          "set_classes" in _called(BAKE_SRC))

    check("★ 默认权重走 paths.WORLD_WEIGHTS",
          "WORLD_WEIGHTS" in _attrs(SRC))
    check("★ 也没引用 WORLD_BASE_WEIGHTS（跑错那个 = 词表整个是 COCO 的）",
          "WORLD_BASE_WEIGHTS" not in _attrs(SRC))
    check("探针：同一把尺子在 paths.py 上能量出 WORLD_BASE_WEIGHTS",
          "WORLD_BASE_WEIGHTS" in _attrs(ROOT / "src" / "paths.py"))

    check("★ 权重不做成路径字面量（只有 paths.py 知道它在哪）",
          not any(".pt" in s for s in _strings(SRC)),
          f"字面量里出现了：{sorted(s for s in _strings(SRC) if '.pt' in s)}")

    check("★ 不落盘：没有任何写文件的调用",
          not ({"imwrite", "imencode", "savez", "save"} & _called(SRC))
          and not any("wb" == s for s in _strings(SRC)))
    check("★ 物品不写事件：不调 log_event、不碰 store",
          "log_event" not in _called(SRC)
          and not ({"store", "write_event"} & _attrs(SRC)))
    check("★ 拉得起的包**恰好是这些**（不碰记忆、不碰 cv2、不碰配置）",
          _all_modules(SRC) <= {"src", "src.vision", "src.vision.tracker",
                                "ultralytics", "numpy"},
          f"实际：{sorted(_all_modules(SRC))}")
    check("探针：同一把尺子在 vision.py 上能量出 log_event（不是空扫描）",
          "log_event" in _called(VISION_SRC))

    check("★ 全仓只有一份 IoU：objects.py 里没有第二份实现",
          not ({"iou", "_iou"} & _defs(SRC)))
    check("★ 用的就是 tracker 那一把尺子（同一个函数对象）",
          objects.box_iou is tracker.iou)


def main():
    print("识物（src/vision/objects.py）")
    print("=" * 56)
    test_dedupe()
    test_clean()
    test_check_names()
    test_loading()
    test_detect_wiring()
    test_static()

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
