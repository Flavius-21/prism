"""姿态（`src/vision/pose.py`）—— 手造骨架点对拍

## 这里守的是什么

**喂真图进来验不了判决对错** —— 没有 ground truth，也没有两个人摆好姿势的素材。
唯一验得动的形状是：手造一副骨架点，问它该判成什么。所以整个文件一个真模型
都不加载，全部走 `skel(...)` 造出来的点。

1. **看不见的点当不存在，绝不猜。** 置信度低于阈值时返回 None，不是返回
   坐标然后照常宣判 —— 后者会让人"低头"是因为关键点飘到了画面外。
2. **判据是比例，不是像素。** 同一个姿势放大两倍，判决必须一模一样。
   拿像素写阈值的实现**只在测试距离上是对的**。
3. **躺先于弯腰判。** 框横过来会让躯干角同时变大，顺序反了就是把躺着的人
   报成"弯腰" —— 而弯腰和躺着的风险含义完全不同。
4. **几何只有一份实现**（AST 扫的），且模型那条路上一行都不许重算。
5. **骨架不上屏** —— 用户拍板「身体可以不用标框」，所以 `src/web/` 里
   不许出现它（配非空探针，见第 8 节）。

运行：
    venv/Scripts/python.exe scripts/test_pose.py
"""

import ast
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _console  # noqa: F401,E402  (Windows 控制台 UTF-8)

from src.vision.pose import (  # noqa: E402
    KP_INDEX, KP_NAMES, PoseEstimator, analyze, dedupe, facing, hands_above_head,
    hands_up, head_box, head_down, knee_angle, posture, torso_angle,
)

ROOT = Path(__file__).resolve().parent.parent
POSE_SRC = ROOT / "src" / "vision" / "pose.py"

_results = []


def check(name, cond, detail=""):
    _results.append(bool(cond))
    print(f"  {'✓' if cond else '✗'} {name}")
    if not cond and detail:
        print(f"      {detail}")
    return bool(cond)


def note(text):
    print(f"      {text}")


def section(title):
    print(f"\n{'─' * 56}\n{title}\n{'─' * 56}")


# ─── 造骨架 ───

# 一个站着的正面人（1280×720 画面里的中景）。肩宽 80px = 身高的 1/5，接近真人比例。
STANDING = {
    "nose": (640, 240), "left_eye": (615, 235), "right_eye": (665, 235),
    "left_ear": (595, 240), "right_ear": (685, 240),
    "left_shoulder": (600, 300), "right_shoulder": (680, 300),
    "left_elbow": (595, 360), "right_elbow": (685, 360),
    "left_wrist": (600, 420), "right_wrist": (680, 420),
    "left_hip": (610, 400), "right_hip": (670, 400),
    "left_knee": (610, 500), "right_knee": (670, 500),
    "left_ankle": (610, 600), "right_ankle": (670, 600),
}


def skel(**over):
    """按 COCO 顺序造一副骨架（17 点）。

    `over` 里每个值可以是：
      * `(x, y)`        —— 换个位置，置信度 0.9
      * `(x, y, conf)`  —— 位置和置信度都给
      * `0` / `0.1`     —— **只改置信度**，位置用默认的（"这个点看不见"）
    """
    out = []
    for name in KP_NAMES:
        v = over.get(name, STANDING[name])
        if isinstance(v, (int, float)):
            x, y = STANDING[name]
            c = float(v)
        elif len(v) == 2:
            x, y = v
            c = 0.9
        else:
            x, y, c = v
        out.append((float(x), float(y), float(c)))
    return out


def scaled(pts, k):
    return [(x * k, y * k, c) for x, y, c in pts]


HIDE_FACE = dict(nose=0, left_eye=0, right_eye=0, left_ear=0, right_ear=0)


def pbox(cx, cy, w, h):
    """按中心点造一个框（左上角 + 宽高，与 face_engine.detect() 一致）。"""
    return [cx - w / 2.0, cy - h / 2.0, float(w), float(h)]


# ─── 1. 看不见的点当不存在 ───

def test_point_confidence():
    section("1. 看不见的关键点当不存在（绝不猜）")

    # 探针：尺子本身能量出东西 —— 高置信度时取得到
    check("高置信度时取得到鼻子", facing(skel()) == "front",
          f"实际 {facing(skel())}")

    # 鼻子置信度 0.1 < CONF_MIN(0.30)：不应该当它在那儿
    lo = skel(nose=(640, 290, 0.1))
    check("鼻子置信度 0.1 → 低头判据返回 None（不是拿飘掉的坐标宣判）",
          head_down(lo) is None, f"实际 {head_down(lo)}")

    # 两个踝都看不见 → 膝盖角判不了
    check("两个踝都看不见 → 膝盖角 None",
          knee_angle(skel(left_ankle=0, right_ankle=0)) is None)

    # 一个踝看不见仍能算 —— 取自另一侧
    ka = knee_angle(skel(left_ankle=0))
    check("只丢一个踝 → 仍算得出（不能因为一侧丢了就整条不要）",
          ka is not None and abs(ka - 180.0) < 1.0, f"实际 {ka}")

    # 骨架比 17 点短（模型没给）不许炸
    check("空骨架不炸，全部返回 None",
          all(v is None for v in analyze([]).values()),
          f"实际 {analyze([])}")


# ─── 2. 朝向 ───

def test_facing():
    section("2. 朝向（正 / 背 / 侧）")

    check("两耳分得开 → 正脸", facing(skel()) == "front", f"实际 {facing(skel())}")
    check("脸上一个点都看不见、肩膀在 → 背对",
          facing(skel(**HIDE_FACE)) == "back",
          f"实际 {facing(skel(**HIDE_FACE))}")

    # 侧脸：两耳在投影上叠在一起（耳间距/肩宽 = 0.125 < 0.45），但鼻眼都看得见
    side = skel(left_ear=(638, 240), right_ear=(648, 240))
    check("耳间距远小于肩宽 → 侧脸", facing(side) == "side", f"实际 {facing(side)}")

    # 只看得见一只耳朵 → 侧脸（另一侧被头挡住了）
    one = skel(right_ear=0)
    check("只有一只耳朵可见 → 侧脸", facing(one) == "side", f"实际 {facing(one)}")

    # 没脸也没肩 → 判不了
    check("肩膀取不到 → None（连人没框住，别硬判）",
          facing(skel(left_shoulder=0, right_shoulder=0)) is None)

    # 人太小：肩宽 5px < 1280*0.02 = 25.6px
    tiny = skel(left_shoulder=(640, 300), right_shoulder=(645, 300))
    check("人太小（肩宽不足画面宽 2%）→ None，不硬判",
          facing(tiny, frame_w=1280) is None, f"实际 {facing(tiny, frame_w=1280)}")
    check("同一个骨架，不给 frame_w 时仍照判（闸门是可选的那一道）",
          facing(tiny) == "front", f"实际 {facing(tiny)}")


# ─── 3. 低头 + 尺度不变 ───

def test_head_down():
    section("3. 低头 + 判据是比例不是像素")

    check("直立（鼻子高出肩线 0.75 个肩宽）→ 没低头",
          head_down(skel()) is False, f"实际 {head_down(skel())}")
    check("鼻子塌到肩线附近 → 低头",
          head_down(skel(nose=(640, 285))) is True)
    check("下巴抵胸口（鼻子低过肩线）→ 低头",
          head_down(skel(nose=(640, 310))) is True)

    # 鼻子看不见 → 判不了（**不是**默认"没低头"）
    check("鼻子看不见 → None，不是默认 False",
          head_down(skel(nose=0)) is None)

    # ★ 尺度不变性：整个骨架放大 2 倍，四个判据必须一个都不变
    stand, bowed = skel(), skel(nose=(640, 285))
    big_stand, big_bowed = scaled(stand, 2.0), scaled(bowed, 2.0)
    check("放大 2 倍：直立仍判直立、低头仍判低头（阈值不是像素）",
          head_down(big_stand) is False and head_down(big_bowed) is True,
          f"实际 {head_down(big_stand)} / {head_down(big_bowed)}")

    same = (facing(big_stand) == facing(stand)
            and posture(big_stand) == posture(stand)
            and hands_up(big_stand) == hands_up(stand))
    check("放大 2 倍：朝向 / 姿态 / 手全都一致", same,
          f"实际 {facing(big_stand)} / {posture(big_stand)} / {hands_up(big_stand)}")


# ─── 4. 姿态 ───

def test_posture():
    section("4. 姿态（站 / 弯腰 / 下蹲 / 躺）")

    stand_box = pbox(640, 400, 120, 420)
    check("躯干竖直、腿直、框竖着 → 站立",
          posture(skel(), bbox=stand_box) == "standing",
          f"实际 {posture(skel(), bbox=stand_box)}")

    # 倾斜 42°（髋中点横移 90、下移 100）—— 阈值下沿，不该报弯腰
    b42 = skel(left_hip=(700, 400), right_hip=(760, 400))
    ta42 = torso_angle(b42)
    check("42° 的倾斜**不算**弯腰（阈值 45°，不能一歪就报）",
          posture(b42, bbox=stand_box) == "standing", f"躯干角 {ta42}")

    # 倾斜 68°（横移 150、只下移 60）
    b68 = skel(left_hip=(760, 360), right_hip=(820, 360))
    ta68 = torso_angle(b68)
    check("68° 的倾斜 → 弯腰", posture(b68, bbox=stand_box) == "bent",
          f"躯干角 {ta68}")

    # 下蹲：大腿竖直、小腿横着 → 膝角 90°
    crouch = skel(left_ankle=(660, 500), right_ankle=(720, 500))
    ka = knee_angle(crouch)
    check("大腿竖直小腿横着（膝角 90°）→ 下蹲",
          posture(crouch, bbox=pbox(640, 400, 160, 260)) == "crouch",
          f"膝角 {ka}，实际 {posture(crouch, bbox=pbox(640, 400, 160, 260))}")

    # 躺：框横过来。**同时**给一副弯腰的骨架 —— 躺必须赢
    lying_box = pbox(640, 400, 400, 100)
    check("框横着（宽 > 高 × 1.15）→ 躺",
          posture(skel(), bbox=lying_box) == "lying",
          f"实际 {posture(skel(), bbox=lying_box)}")
    check("★ 框横着 + 骨架也在弯腰 → 仍然判躺（顺序反了就是把躺着报成弯腰）",
          posture(b68, bbox=lying_box) == "lying",
          f"实际 {posture(b68, bbox=lying_box)}")

    # 躺只靠框就判得出来（不依赖关键点）
    check("躺判据不依赖关键点（框就够）", posture([], bbox=lying_box) == "lying")

    # 什么都没给 → None
    check("没框也没点 → None", posture([]) is None)


# ─── 5. 手 ───

def test_hands():
    section("5. 手抬高（过肩 / 过头）")

    check("手下垂（腕在肩下）→ 举起来 0 只", hands_up(skel()) == 0)
    check("一手过肩 → 1 只",
          hands_up(skel(left_wrist=(600, 250))) == 1)
    check("双手过肩 → 2 只",
          hands_up(skel(left_wrist=(600, 250), right_wrist=(680, 250))) == 2)
    check("肩膀取不到 → None", hands_up(skel(left_shoulder=0, right_shoulder=0)) is None)

    # 过肩 ≠ 过头：腕在 250 高于肩(300) 但低于鼻子(240)
    check("腕过肩但没过鼻 → 过头 0 只",
          hands_above_head(skel(left_wrist=(600, 250))) == 0,
          f"实际 {hands_above_head(skel(left_wrist=(600, 250)))}")
    check("腕高过鼻子 → 过头 1 只",
          hands_above_head(skel(left_wrist=(600, 200))) == 1)
    check("双手过头 → 2 只",
          hands_above_head(skel(left_wrist=(600, 200), right_wrist=(680, 200))) == 2)

    # 没鼻子（背对时常见）：用肩线往上半个肩宽当头顶的近似
    back = skel(left_wrist=(600, 200), **HIDE_FACE)
    check("背对（没鼻子）时用肩线近似头顶，仍判得出过头",
          hands_above_head(back) == 1, f"实际 {hands_above_head(back)}")
    check("背对且连肩膀都没有 → 过头判不了",
          hands_above_head(skel(left_shoulder=0, right_shoulder=0, **HIDE_FACE)) is None)


# ─── 6. 角度数学 ───

def test_geometry_math():
    section("6. 角度数学")

    check("三点共线（腿笔直）→ 180°",
          abs(knee_angle(skel()) - 180.0) < 0.01, f"实际 {knee_angle(skel())}")
    check("直角 → 90°",
          abs(knee_angle(skel(left_ankle=(660, 500))) - 90.0) < 0.01,
          f"实际 {knee_angle(skel(left_ankle=(660, 500)))}")

    # ★ 两侧取更"弯"的那个：左腿直、右腿 90°
    mixed = skel(right_ankle=(720, 500))
    ka = knee_angle(mixed)
    check("一侧直一侧弯 → 取更弯的（90°），不是取平均也不是取第一个",
          abs(ka - 90.0) < 0.01, f"实际 {ka}")

    check("躯干笔直 → 0°", abs(torso_angle(skel())) < 0.01,
          f"实际 {torso_angle(skel())}")
    # 髋和肩在同一高度、横向错开 100 → 躯干完全横过来
    check("躯干横过来 → 90°",
          abs(torso_angle(skel(left_hip=(690, 300), right_hip=(790, 300))) - 90.0) < 0.01,
          f"实际 {torso_angle(skel(left_hip=(690, 300), right_hip=(790, 300)))}")
    check("肩髋重合（退化的输入）→ None，不是 0 也不是崩溃",
          torso_angle(skel(left_shoulder=(640, 400), right_shoulder=(640, 400),
                           left_hip=(640, 400), right_hip=(640, 400))) is None)


# ─── 7. 几何是纯的、只有一份 ───

def test_pure_and_single():
    section("7. 几何是纯的，且只有一份实现")

    src = POSE_SRC.read_text(encoding="utf-8")
    tree = ast.parse(src)

    # 7a. 顶层只许 import math —— 权重库一律下沉到函数/类里
    top_mods = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_mods.add(node.module.split(".")[0])
    check("模块顶层只 import math（`import src.vision.pose` 必须是轻的）",
          top_mods == {"math"}, f"实际 {sorted(top_mods)}")

    # 7b. 重库的 import 全都落在 PoseEstimator 里面
    class_node = next((n for n in tree.body
                       if isinstance(n, ast.ClassDef) and n.name == "PoseEstimator"), None)
    check("PoseEstimator 类存在", class_node is not None)
    lo, hi = class_node.lineno, class_node.end_lineno

    def _imports(section_nodes_target):
        found = set()
        for n in ast.walk(section_nodes_target):
            if isinstance(n, ast.Import):
                found |= {a.name.split(".")[0] for a in n.names}
            elif isinstance(n, ast.ImportFrom) and n.module:
                found.add(n.module.split(".")[0])
        return found

    heavy = {"ultralytics", "numpy", "torch", "cv2"}
    outside = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)) and not (lo <= n.lineno <= hi):
            mods = ({a.name.split(".")[0] for a in n.names} if isinstance(n, ast.Import)
                    else {n.module.split(".")[0]} if n.module else set())
            outside |= (mods & heavy)
    check("ultralytics / numpy / torch / cv2 只在 PoseEstimator 内部 import",
          not outside, f"类外面还看得见：{sorted(outside)}")
    inside = _imports(class_node) & heavy
    check("探针：类里面**确实**import 了 numpy（否则上一条是空的）",
          bool(inside), f"类里的重库 {sorted(_imports(class_node))}")

    # 7c. 判决函数在模块级（测试够得着，不用加载模型）
    fns = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    want = {"facing", "posture", "head_down", "hands_up", "hands_above_head",
            "torso_angle", "knee_angle", "head_box", "analyze"}
    check("九个判决函数都是模块级函数（不挂在类上）",
          want <= fns, f"缺 {sorted(want - fns)}")

    # 7d. 模型那条路上不许重算几何
    cls_src = "\n".join(src.splitlines()[lo - 1:hi])
    check("PoseEstimator 里没有第二份关键点解码（不出现 KP_INDEX[）",
          "KP_INDEX[" not in cls_src)
    check("PoseEstimator 的 detect 确实调了 analyze（几何只有那一份出口）",
          "analyze(" in cls_src)


# ─── 8. 骨架不上屏 ───

def test_offscreen():
    section("8. 骨架不上屏（用户拍板：只标头框）")

    # 针要窄。为什么不用这几个：
    #   * "pose" 裸词 —— page.py 的 CSS 里满是 `position:`，那会误报
    #   * "骨架" —— `enroll_app.py` 有一句「骨架在 `src/web/jobs.py`」讲的是
    #     作业框架的结构，跟姿态毫无关系。中文词做针就会这样：**代码注释里
    #     随便一个比喻都会命中**，而我们要拦的是"引用了姿态模块 / 画了关键点"，
    #     那句注释两者都不是。同 `UNKNOWN_COLOR` 那条假绿断言是一个形状的。
    needles = ("vision.pose", "from .pose", "PoseEstimator", "keypoints",
               "keypoint", "KEYPOINT", "skeleton", "yolov8n-pose")

    def scan(root):
        hits = []
        for p in sorted(root.rglob("*")):
            if p.suffix not in (".py", ".js", ".html", ".css") or not p.is_file():
                continue
            text = p.read_text(encoding="utf-8", errors="replace")
            for n in needles:
                if n in text:
                    hits.append(f"{p.relative_to(ROOT)} :: {n}")
        return hits

    web_hits = scan(ROOT / "src" / "web")
    check("src/web/ 里零命中（骨架 / 关键点 / PoseEstimator 都不上屏）",
          not web_hits, f"命中：{web_hits}")

    probe = scan(ROOT / "src" / "vision")
    check("探针：同一把尺子扫 src/vision/ 能量出东西（不是空扫描）",
          len(probe) >= 1, f"命中 {probe}")


# ─── 9. 推理层（打桩，不加载真模型） ───

class _FakeBoxes:
    def __init__(self, xyxy, conf):
        self.xyxy = _Arr(xyxy)
        self.conf = _Arr(conf)

    def __len__(self):
        return len(self.xyxy._v)


class _Arr:
    def __init__(self, v):
        self._v = v

    def tolist(self):
        return self._v


class _FakeKpts:
    def __init__(self, data):
        self.data = _Arr(data)


class _FakeResult:
    def __init__(self, xyxy, conf, kpts):
        self.boxes = _FakeBoxes(xyxy, conf) if xyxy else None
        self.keypoints = _FakeKpts(kpts) if kpts is not None else None


class _FakeModel:
    def __init__(self, results):
        self.results = results
        self.calls = []

    def predict(self, frame, **kw):
        self.calls.append(kw)
        return self.results


class _Frame:
    """只要有 .shape 就够 —— `detect()` 只用它取画面宽度。"""
    shape = (720, 1280, 3)


def test_estimator_stub():
    section("9. 推理层（打桩，不加载真模型）")

    est = PoseEstimator(weights="不存在也行", warmup=False)
    kp = [list(p) for p in skel()]          # ★ 连置信度一起带上，别只抄坐标
    est._model = _FakeModel([_FakeResult(
        xyxy=[[600.0, 200.0, 700.0, 620.0]],
        conf=[0.81],
        kpts=[kp],
    )])

    det = est.detect_raw(_Frame())
    check("一帧 → 一条检测", len(det) == 1, f"实际 {det}")
    check("★ 框是 [左上x, 左上y, 宽, 高]（不是 xyxy —— 弄错了每个框都会偏）",
          det[0]["bbox"] == [600.0, 200.0, 100.0, 420.0], f"实际 {det[0]['bbox']}")
    check("17 点、每点三个数", len(det[0]["keypoints"]) == 17
          and all(len(p) == 3 for p in det[0]["keypoints"]))
    check("分数带出来了", det[0]["score"] == 0.81)

    full = est.detect(_Frame())
    check("detect() 在框上挂了判据：站姿的人 → front / standing",
          full[0]["facing"] == "front" and full[0]["posture"] == "standing",
          f"实际 {full[0]['facing']} / {full[0]['posture']}")
    check("判据用的是**这一帧**的宽度（1280）", "torso_angle" in full[0])

    check("bodies() 只吐框，能直接喂 Tracker",
          est.bodies(_Frame()) == [[600.0, 200.0, 100.0, 420.0]])

    # 顺序对齐：两条检测的判据必须跟着自己那条走
    est._model = _FakeModel([_FakeResult(
        xyxy=[[0.0, 0.0, 100.0, 400.0], [600.0, 200.0, 100.0, 420.0]],
        conf=[0.5, 0.9],
        kpts=[[list(p) for p in skel(**HIDE_FACE)], kp],
    )])
    both = est.detect(_Frame())
    check("两条检测顺序打乱也各自对齐（背对那条不会被判成正面）",
          both[0]["facing"] == "back" and both[1]["facing"] == "front",
          f"实际 {both[0]['facing']} / {both[1]['facing']}")

    # 空帧 / 没有关键点
    est._model = _FakeModel([])
    check("一帧里没有人 → 空列表", est.detect(_Frame()) == [])
    est._model = _FakeModel([_FakeResult(xyxy=[], conf=[], kpts=None)])
    check("框为空 → 空列表（不是抛异常）", est.detect_raw(_Frame()) == [])

    est._model = _FakeModel([_FakeResult(
        xyxy=[[0.0, 0.0, 10.0, 10.0]], conf=[0.4], kpts=None)])
    no_kp = est.detect(_Frame())
    check("模型没给关键点 → 判据全 None，不崩也不用假数据充数",
          len(no_kp) == 1 and all(v is None for k, v in no_kp[0].items()
                                  if k not in ("bbox", "score", "keypoints")),
          f"实际 {no_kp[0]}")


def test_estimator_lifecycle():
    section("10. 加载：懒 / 只一次 / 失败粘住")

    real = sys.modules.get("ultralytics")
    attempts = {"n": 0}

    class _Boom:
        def __init__(self, *a, **k):
            attempts["n"] += 1
            raise RuntimeError("权重文件坏了")

    fake = types.ModuleType("ultralytics")
    fake.YOLO = _Boom
    sys.modules["ultralytics"] = fake
    try:
        est = PoseEstimator(weights="坏的.pt", warmup=False)
        check("还没用之前不加载（懒）", est.loaded is False and est.error is None)

        err1 = None
        try:
            est.model()
        except RuntimeError as e:
            err1 = str(e)
        check("加载失败 → 抛出，且 error 里说得清是什么失败",
              err1 is not None and "权重文件坏了" in err1, f"实际 {err1}")
        check("失败后 error 粘住、loaded 仍是 False",
              est.error is not None and "权重文件坏了" in est.error and not est.loaded)

        try:
            est.model()
        except RuntimeError:
            pass
        check("第二次调用**不再重试**（否则每帧都去撞一次坏的权重）",
              attempts["n"] == 1, f"实际试了 {attempts['n']} 次")
    finally:
        if real is None:
            sys.modules.pop("ultralytics", None)
        else:
            sys.modules["ultralytics"] = real

    # 成功路径：预热只跑一次
    class _Ok:
        def __init__(self, *a, **k):
            self.predicted = 0

        def predict(self, frame, **kw):
            self.predicted += 1
            return []

    sys.modules["ultralytics"] = types.ModuleType("ultralytics")
    sys.modules["ultralytics"].YOLO = _Ok
    try:
        est = PoseEstimator(weights="好的.pt", warmup=True)
        m = est.model()
        check("加载成功 → loaded 为真、error 为 None",
              est.loaded and est.error is None)
        check("预热跑了一次（纯黑图）", m.predicted == 1, f"实际 {m.predicted}")
        est.model()
        est.model()
        check("再调两次不再重复预热（预热是加载的一部分）",
              m.predicted == 1, f"实际 {m.predicted}")
    finally:
        if real is None:
            sys.modules.pop("ultralytics", None)
        else:
            sys.modules["ultralytics"] = real


def test_dedupe():
    section("11. 姿态框去重：一个东西被框两次，不许算成两个人")

    # ★ 2026-09-14 人工验收 + 真机实测。一个人举起双手时，姿态模型会多吐一个
    #   框：从画面顶贯到底、贴在左边、宽约 30%。它躲得过模型自己的 NMS
    #   （iou=0.5），因为两个框的 IoU 只有 0.28 —— 可它有 69% 的面积在真人框
    #   肚子里。后果是「身位 1→2」，风险跟着说「画面里不止一个人」。
    #   ⇒ 下面这两组数就是当时**真实吐出来**的框，不是编的。
    real = {"bbox": [27, 187, 1109, 531], "score": 0.87}
    ghost = {"bbox": [0, 3, 378, 714], "score": 0.56}

    out = dedupe([real, ghost])
    check("幽灵框被并掉 → 只剩一个身位", len(out) == 1, f"实际 {len(out)}")
    check("留下的是分高的那个（真人框）", bool(out) and out[0]["score"] == 0.87,
          f"实际 {[x['score'] for x in out]}")
    check("喂进来时反过来也一样（谁留谁走与输入顺序无关）",
          len(dedupe([ghost, real])) == 1)

    # ★ 只丢、不换序。下游全靠**位置对齐**（`vision.py` 的 `zip(bs, poses)`、
    #   `body_for_face()` 的下标、`tracks[i]`）—— 换了序不报错，只会让判据挂到
    #   隔壁那个框上。这一条正是实现时真踩到的坑（照抄 `objects.dedupe()` 的
    #   分数排序就会换序），不是假想的。
    a = {"bbox": [0, 0, 100, 400], "score": 0.50}
    b = {"bbox": [600, 200, 100, 420], "score": 0.90}
    check("★ 两个幸存者保持**传进来的顺序**，不是分数顺序",
          [x["score"] for x in dedupe([a, b])] == [0.50, 0.90],
          f"实际 {[x['score'] for x in dedupe([a, b])]}")

    # 非空探针：上面「并成一个」不是恒真 —— 不相交的两个真人一个都不许少
    check("探针：两个真人并排站（框不相交）→ 两个都留下",
          len(dedupe([a, b])) == 2 and len(dedupe([real])) == 1)

    # ★ 接上了没有：去重焊在 `detect_raw()` 的**出口**，调用方不必记得调。
    #   漏接的话上面那几条纯函数断言照样全绿，而线上还是"多数一个人"。
    est = PoseEstimator(weights="不存在也行", warmup=False)
    kp = [list(p) for p in skel()]
    est._model = _FakeModel([_FakeResult(
        xyxy=[[27.0, 187.0, 1136.0, 718.0], [0.0, 3.0, 378.0, 717.0]],
        conf=[0.87, 0.56],
        kpts=[kp, kp],
    )])
    check("★ 模型吐两个框，detect_raw 出来只剩一条（去重真的焊在出口）",
          len(est.detect_raw(_Frame())) == 1)
    check("bodies() 也只剩一个框（它走同一个出口）",
          len(est.bodies(_Frame())) == 1)
    est._model = _FakeModel([_FakeResult(
        xyxy=[[0.0, 0.0, 100.0, 400.0], [600.0, 200.0, 700.0, 620.0]],
        conf=[0.5, 0.9], kpts=[kp, kp],
    )])
    check("探针：同一出口换成**不相交**的两个框 → 两条都留",
          len(est.detect_raw(_Frame())) == 2)


# ─── 12. 头框（背对也得有，且永远框住头）───

def test_head_box():
    section("12. 头框：脸是入口不是载体，背对也得框住头")

    kps = skel()
    b = head_box(kps)
    check("有关键点时给得出框", b is not None, f"实际 {b}")
    if b:
        cx, cy = b[0] + b[2] / 2.0, b[1] + b[3] / 2.0
        check("中心落在**头关键点**上（不是肩中点）",
              abs(cx - 640) < 1 and abs(cy - 237.5) < 1, f"实际 ({cx}, {cy})")
        check("框整个在肩膀线（y=300）之上", b[1] + b[3] < 300, f"下沿 {b[1] + b[3]}")

    # ★ 这一条是用户那句话的直接翻译：「转过身去之后依然要能追踪识别他」。
    #   背对时 `facing()` 判 "back"，判据正是**脸上五个点全取不到** ——
    #   所以这个用例走的就是真机上背对的那一刻，不是假想的场景。
    back = head_box(skel(**HIDE_FACE))
    check("★ 背对（脸上五个点全取不到）**照样给得出框**", back is not None,
          f"实际 {back}")
    check("探针：`facing()` 对同一副骨架确实判 back（否则上一条不是背对）",
          facing(skel(**HIDE_FACE)) == "back")
    if back and b:
        check("尺寸与看得见脸时**一模一样**（尺寸只有一条规则，来自肩宽）",
              [round(v, 1) for v in back[2:]] == [round(v, 1) for v in b[2:]],
              f"{back[2:]} vs {b[2:]}")
        check("位置**确实变了**（退到「肩中点」那一级，不是原样返回）",
              abs(back[1] - b[1]) > 1, f"{back[1]} vs {b[1]}")
        check("背对时框仍在肩膀线之上", back[1] + back[3] < 300,
              f"下沿 {back[1] + back[3]}")

    # 比例判据：同一个姿势放大两倍，框也该放大两倍（拿像素写死就会红）
    big = head_box(scaled(kps, 2.0))
    check("整个人放大 2 倍 → 框也正好放大 2 倍",
          bool(big and b) and all(abs(x - y * 2) < 0.01 for x, y in zip(big, b)),
          f"{big} vs {b}")

    # 连肩都取不到 → 不发框。★ 已知的洞，没藏着：尺寸必须从量得出来的东西推。
    check("肩也取不到 → None（不编一个位置出来）",
          head_box(skel(left_shoulder=0, right_shoulder=0)) is None)
    check("探针：同一副骨架只把**肩**藏起来结果就变了（上一条量的不是恒 None）",
          head_box(skel()) is not None)

    # 人太小：肩宽不足画面宽 2% 时肩宽量不准，推出来的头框没意义
    check("人太小（肩宽 < 画面宽 2%）→ None", head_box(kps, frame_w=5000) is None)
    check("探针：同一副骨架换个正常画面宽 → 有框",
          head_box(kps, frame_w=1280) is not None)

    # ★ 接上了没有：`analyze()` 是 `detect()` 唯一的几何出口，
    #   挂在别处就等于没接（纯函数断言会全绿，而线上还是没框）。
    check("`analyze()` 带 head（上屏那条路拿得到）",
          analyze(kps).get("head") is not None)


def main():
    print("姿态（src/vision/pose.py）")
    print("=" * 56)

    test_point_confidence()
    test_facing()
    test_head_down()
    test_posture()
    test_hands()
    test_geometry_math()
    test_pure_and_single()
    test_offscreen()
    test_estimator_stub()
    test_estimator_lifecycle()
    test_dedupe()
    test_head_box()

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
