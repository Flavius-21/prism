"""追踪器（`src/vision/tracker.py`）—— 合成轨迹对拍

## 这里守的是什么

tracker 的输出（轨迹 / 速度 / 方向）**不上屏**，只喂行为分析与风险引擎。
用户拍板：「实时画面上只需要在信息栏那里增加情绪、行为和暴力行为风险等级」。
所以这个文件守两半 —— 算法本身对不对，以及**它有没有偷偷被接到前端去**。

1. **稳定 trackId。** 同一个人的框在连续帧里必须拿到同一个 id，交叉之后
   不许互换。换了的后果是 A 的轨迹记到 B 头上，两个人的风险等级从此互相
   污染，而**界面上完全看不出来**。
2. **遮挡不换人。** 短时消失（< `max_missed` 帧）回来还是同一个人；超过就
   真的删掉。判据是"回来后 id 变没变"，不是"代码里有没有那行"。
3. **速度是画面相对量。** 用**假时间戳**验精确值（墙钟不可复现），单位 px/s。
   单目测不出 m/s，这条前提写在 tracker 文件头 —— 这里断言**没有第二个
   速度口径**：快照的键恰好是那六个。
4. **输出与输入一一对齐。** 检测框顺序打乱时 `results[i]` 仍对应
   `detections[i]`，否则下游会把 A 的速度记到 B 头上。
5. **纯算法层 + 不上屏。** 静态扫 import 与前端引用（带探针，见第 9 节）。

运行：
    venv/Scripts/python.exe scripts/test_tracker.py
"""

import ast
import sys
from math import atan2, degrees
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _console  # noqa: F401,E402  (Windows 控制台 UTF-8)

from src.vision.tracker import Tracker, contained, iou  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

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


def box(cx, cy, w=50.0, h=60.0):
    """按中心点造一个检测框（左上角 + 宽高，与 face_engine.detect() 一致）。"""
    return {"bbox": [cx - w / 2.0, cy - h / 2.0, w, h]}


def ids_of(results):
    return [r["track_id"] for r in results]


# ─────────────────────────── 1. 基本 ───────────────────────────

def test_basic():
    section("1. 基本：新框开新 track，没历史就没有速度")

    tk = Tracker()
    r = tk.update([box(100, 100)], t=0.0)
    check("一个框 → 一个结果", len(r) == 1)
    check("新 track 没有速度（历史不足，不许猜）", r[0]["speed"] is None)
    check("新 track 没有方向", r[0]["direction"] is None)
    check("age 从 0 起", r[0]["age"] == 0.0)
    check("h 就是框高（单目下唯一能拿到的远近代理，不是真实距离）",
          r[0]["h"] == 60.0)

    r2 = tk.update([box(100, 100)], t=0.04)
    check("同一位置第二帧还是同一个 track", ids_of(r2) == ids_of(r))
    check("还是不动 → 速度 0（不是 None）", r2[0]["speed"] == 0.0)
    check("age 随时间增长", r2[0]["age"] == 0.04)

    many = tk.update([box(100, 100), box(400, 400), box(700, 200)], t=0.08)
    check("三个框 → 三个不同的 id", len(set(ids_of(many))) == 3)
    check("id 不复用（旧的仍在）", ids_of(r)[0] in ids_of(many))


# ─────────────────────── 2. 直线穿越 ───────────────────────

def test_straight():
    section("2. 直线穿越：id 不变，速度与方向精确")

    tk = Tracker()
    xs = [100, 110, 120, 130, 140, 150]
    seen = []
    for i, x in enumerate(xs):
        last = tk.update([box(x, 100)], t=i * 0.04)
        seen.append(last[0]["track_id"])
    check("六帧一路向右 → 始终同一个 id", len(set(seen)) == 1, f"{seen}")
    check("速度 = 50px / 0.2s = 250 px/s（假时间戳，精确值）",
          last[0]["speed"] == 250.0, f"实际 {last[0]['speed']}")
    check("向右 → 方向 0°", last[0]["direction"] == 0.0)
    check("id 从 1 开始且全程没变（不是每帧新建）", last[0]["track_id"] == 1)

    # 向左
    tk = Tracker()
    for i, x in enumerate([300, 280, 260]):
        last = tk.update([box(x, 100)], t=i * 0.04)
    check("向左 → 方向 180°", last[0]["direction"] == 180.0,
          f"实际 {last[0]['direction']}")
    check("向左速度 = 40px / 0.08s = 500 px/s", last[0]["speed"] == 500.0)

    # 向上 / 向下
    tk = Tracker()
    for i, y in enumerate([300, 290, 280]):
        last = tk.update([box(100, y)], t=i * 0.04)
    check("向上 → 方向 -90°", last[0]["direction"] == -90.0,
          f"实际 {last[0]['direction']}")

    tk = Tracker()
    for i, y in enumerate([100, 110, 120]):
        last = tk.update([box(100, y)], t=i * 0.04)
    check("向下 → 方向 90°", last[0]["direction"] == 90.0)

    # 斜向：dx=30, dy=40 → 3-4-5
    tk = Tracker()
    for i, (x, y) in enumerate([(100, 100), (130, 140)]):
        last = tk.update([box(x, y)], t=i * 0.1)
    check("斜下：速度 = 50px / 0.1s = 500 px/s", last[0]["speed"] == 500.0)
    check("斜下：方向 = atan2(40,30) = 53.1°（正下方 90° 与正右 0° 之间）",
          last[0]["direction"] == round(degrees(atan2(40.0, 30.0)), 1),
          f"实际 {last[0]['direction']}")


# ─────────────── 3. speed_window 真的在起作用 ───────────────

def test_speed_window():
    section("3. speed_window：同一个动作，窗口不同读数不同")

    # x: 100 →(0.1)→ 110 →(0.1)→ 120 →(0.1)→ 160  前半慢、后半快
    pts = [(0.0, 100), (0.1, 110), (0.2, 120), (0.3, 160)]

    wide = Tracker(speed_window=0.5)
    narrow = Tracker(speed_window=0.15)
    for t, x in pts:
        rw = wide.update([box(x, 100)], t=t)
        rn = narrow.update([box(x, 100)], t=t)

    # 宽窗：锚点 t=0（100）→ dt=0.3, dx=60 → 200 px/s
    check("宽窗（0.5s）把前半段的慢也算进去 → 200 px/s",
          rw[0]["speed"] == 200.0, f"实际 {rw[0]['speed']}")
    # 窄窗：锚点 t=0.2（120）→ dt=0.1, dx=40 → 400 px/s
    check("窄窗（0.15s）只看到最后一跳 → 400 px/s",
          rn[0]["speed"] == 400.0, f"实际 {rn[0]['speed']}")
    check("★ 两个读数不一样（否则这条断言是空的）",
          rw[0]["speed"] != rn[0]["speed"])


# ──────────────────── 4. 交叉后不串号 ────────────────────

def test_crossing():
    section("4. 交叉：两个人换边之后 id 不许互换")

    # A 向右，B 向左，在中间几帧贴得非常近（10px）后各自走远
    a = [25, 85, 145, 205]
    b = [265, 200, 135, 70]
    tk = Tracker()
    for i, (ax, bx) in enumerate(zip(a, b)):
        r = tk.update([box(ax, 100), box(bx, 100)], t=i * 0.04)

    id_a, id_b = ids_of(r)
    check("交叉后 A 的 id 还在最左边那个（205 位置的框）",
          r[0]["center"][0] == 205.0)
    check("交叉后 B 的 id 还在最右边那个（70 位置的框）",
          r[1]["center"][0] == 70.0)
    check("A、B 是两个不同的 id", id_a != id_b)

    # 逐帧回看：id 从头到尾没换过主人
    tk2 = Tracker()
    seen = {}
    for i, (ax, bx) in enumerate(zip(a, b)):
        r2 = tk2.update([box(ax, 100), box(bx, 100)], t=i * 0.04)
        seen.setdefault("a", []).append(r2[0]["track_id"])
        seen.setdefault("b", []).append(r2[1]["track_id"])
    check("A 的 id 四帧全同", len(set(seen["a"])) == 1, f"{seen['a']}")
    check("B 的 id 四帧全同", len(set(seen["b"])) == 1, f"{seen['b']}")
    check("两条轨迹的 id 从头到尾都是 1 和 2（没有中间插进来的新 id）",
          sorted(set(seen["a"] + seen["b"])) == [1, 2])


# ─────────────────── 5. 遮挡复原 / 超时删除 ───────────────────

def test_occlusion():
    section("5. 遮挡：短时消失回来还是同一个人，超时才算新人")

    tk = Tracker(max_missed=10)
    last = None
    for i, x in enumerate([100, 105, 110, 115, 120]):
        last = tk.update([box(x, 100)], t=i * 0.04)
    tid = last[0]["track_id"]

    for j in range(4):                     # 连缺 4 帧
        empty = tk.update([], t=0.20 + j * 0.04)
    check("缺帧期间没有检测结果", empty == [])
    check("连缺 4 帧（< max_missed）后那条 track 还挂着",
          [r["track_id"] for r in tk.snapshot(t=0.36)] == [tid])

    back = tk.update([box(130, 100)], t=0.36)
    check("★ 回来还是同一个 id（遮挡没换人）", back[0]["track_id"] == tid,
          f"实际 {back[0]['track_id']}，原来 {tid}")

    # 超时：max_missed=3
    tk3 = Tracker(max_missed=3)
    first = tk3.update([box(100, 100)], t=0.0)[0]["track_id"]
    for j in range(2):
        tk3.update([], t=0.04 + j * 0.04)
    check("max_missed=3、缺 2 帧 → 还在", len(tk3.snapshot(t=0.12)) == 1)
    tk3.update([], t=0.12)
    check("缺第 3 帧 → 真的删掉了（不许让死人无限期挂着接新人）",
          tk3.snapshot(t=0.16) == [])

    new = tk3.update([box(100, 100)], t=0.16)
    check("★ 删掉之后再出现 = 新 id（不是接回旧的）",
          new[0]["track_id"] != first, f"新 {new[0]['track_id']} vs 旧 {first}")
    check("新 id 更大，旧 id 不复用", new[0]["track_id"] > first)


# ──────────────── 6. 质心兜底（IoU 归零） ────────────────

def test_centroid_fallback():
    section("6. 快速移动：IoU 归零时靠预测位置接上")

    # 先两帧建立速度（+10/帧），第三帧直接跳 +100
    tk = Tracker()
    tk.update([box(100, 100)], t=0.0)
    tk.update([box(110, 100)], t=0.04)
    r = tk.update([box(210, 100)], t=0.08)
    check("跳 100px 仍是同一个 id（质心 + 预测接上）", r[0]["track_id"] == 1)

    from src.vision.tracker import iou
    check("这一跳的 IoU 确实是 0（所以接上它的不是 IoU）",
          iou([85, 70, 50, 60], [185, 70, 50, 60]) == 0.0)

    # 把 IoU 门槛拉到 1.0（等于关掉 IoU 那一层），仍应接上
    tk2 = Tracker(iou_min=1.0)
    tk2.update([box(100, 100)], t=0.0)
    tk2.update([box(110, 100)], t=0.04)
    r2 = tk2.update([box(210, 100)], t=0.08)
    check("★ 关掉 IoU 那一层后照样接上 → 证明走的是质心那一层",
          r2[0]["track_id"] == 1)

    # 超过 centroid_max 就不该硬接（宁可当新人，也不许串号）
    tk3 = Tracker(centroid_max=120.0)
    tk3.update([box(100, 100)], t=0.0)
    tk3.update([box(110, 100)], t=0.04)
    r3 = tk3.update([box(600, 100)], t=0.08)
    check("跳出 centroid_max 之外 → 开新 track（不许远程硬接）",
          r3[0]["track_id"] != 1, f"实际 {r3[0]['track_id']}")


# ──────────────── 7. 输出与输入一一对齐 ────────────────

def test_alignment():
    section("7. 对齐：检测框顺序打乱时，results[i] 仍对应 detections[i]")

    tk = Tracker()
    # 第一帧顺序 A、B
    tk.update([box(100, 100), box(600, 100)], t=0.0)
    # 第二帧把顺序倒过来：B 在前
    r = tk.update([box(605, 100), box(105, 100)], t=0.04)
    check("第 0 项对应的是 B（605 那个框）", r[0]["center"][0] == 605.0)
    check("第 1 项对应的是 A（105 那个框）", r[1]["center"][0] == 105.0)
    check("★ id 跟着人走，不跟着下标走",
          r[0]["track_id"] != r[1]["track_id"])

    # 第三帧恢复顺序，id 必须回到各自的人身上
    r2 = tk.update([box(110, 100), box(610, 100)], t=0.08)
    check("恢复顺序后，A 拿回它自己的 id", r2[0]["track_id"] == r[1]["track_id"])
    check("恢复顺序后，B 拿回它自己的 id", r2[1]["track_id"] == r[0]["track_id"])

    check("结果条数与检测框条数总是相等",
          len(r2) == 2 and len(tk.update([], t=0.12)) == 0)


# ──────────────── 8. 生命周期与读数契约 ────────────────

def test_lifecycle():
    section("8. 生命周期：reset / 快照键集 / 轨迹出口")

    tk = Tracker()
    for i, x in enumerate([100, 110, 120]):
        tk.update([box(x, 100)], t=i * 0.04)
    check("快照条数 = 存活 track 数", len(tk.snapshot(t=0.12)) == 1)

    keys = set(tk.snapshot(t=0.12)[0])
    check("★ 快照的键恰好是这六个（加字段必须是有意识的一次决定）",
          keys == {"track_id", "age", "center", "h", "speed", "direction"},
          f"实际 {sorted(keys)}")
    check("速度的出口叫 speed（单位 px/s），没有第二个速度口径",
          "speed" in keys and "velocity" not in keys and "mps" not in keys)

    traj = tk.trajectories()
    check("轨迹出口给出每个 track 的点列", list(traj) == [1] and len(traj[1]) == 3)
    check("轨迹点 = (t, cx, cy, h) 四元组", len(traj[1][0]) == 4)
    check("轨迹点带的是单调时钟的时间戳（帧本身没有时间戳）",
          traj[1][0][0] == 0.0 and traj[1][2][0] == 0.08)

    tk.reset()
    check("reset 清空所有 track", tk.snapshot(t=9.0) == [])
    r = tk.update([box(100, 100)], t=9.0)
    check("reset 后 id 从 1 重新开始（不是接着旧号，避免跨会话串号）",
          r[0]["track_id"] == 1)

    hist = Tracker(history=3)
    for i in range(6):
        hist.update([box(100 + i, 100)], t=i * 0.04)
    check("history 是硬上界（deque maxlen）—— 内存不许无限涨",
          len(hist.trajectories()[1]) == 3)


# ──────────── 9. 静态：纯算法层 + 绝不上屏 ────────────

def _identifiers(src):
    """一段源码里出现过的所有名字（变量 / 属性 / 字符串 / 形参 / 导入别名）。

    ★ 单独成函数是为了**能给它写探针** —— 「某处没有 X」的断言在扫描范围
      恒空时恒真，而它是绿的（本项目栽过三次，见
      `absence-assertions-need-a-nonempty-probe`）。下面拿一段确实含
      `tracker` 的假源码喂它，证明这把尺能量出东西。
    """
    out = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Name):
            out.add(node.id)
        elif isinstance(node, ast.Attribute):
            out.add(node.attr)
        elif isinstance(node, ast.arg):
            out.add(node.arg)
        elif isinstance(node, ast.keyword) and node.arg:
            out.add(node.arg)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            out.add(node.value)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(node.name)
        elif isinstance(node, ast.alias):
            out.add(node.name.split(".")[-1])
            if node.asname:
                out.add(node.asname)
    return out


def _modules_of(path):
    """这个文件 import 了哪些顶层模块。"""
    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            out.add(node.module)
            out |= {f"{node.module}.{a.name}" for a in node.names}
    return out


def test_pure_and_offscreen():
    section("9. 静态：纯算法层，且没有任何前端文件碰它")

    src = ROOT / "src" / "vision" / "tracker.py"
    mods = _modules_of(src)
    banned = {
        "threading": "纯算法层不碰线程",
        "sqlite3": "不碰 DB",
        "yaml": "不碰配置",
        "cv2": "不碰设备/图像",
        "numpy": "不碰数值栈",
        "onnxruntime": "不碰推理后端",
        "src.memory": "不碰记忆库",
        "src.web": "不碰界面",
        "src.modules": "不碰编排层",
    }
    hit = sorted(m for m in mods if m in banned)
    check("tracker 是纯算法层（不 import 线程 / DB / 配置 / 设备 / 界面）",
          not hit, f"实际多出 {hit}")

    # ★ 用户拍板：轨迹、速度、方向都不上屏，只喂分析层
    words = {"tracker", "Tracker", "track_id", "trackId", "trajectories"}
    offenders = []
    for f in sorted((ROOT / "src" / "web").rglob("*.py")):
        found = _identifiers(f.read_text(encoding="utf-8")) & words
        if found:
            offenders.append(f"{f.relative_to(ROOT)}: {sorted(found)}")
    check("★ src/web/ 下没有任何文件引用 tracker（用户要求它不上屏）",
          not offenders, "；".join(offenders))

    probe = _identifiers("r = tracker.update([])\nfrom src.vision import tracker\n")
    check("探针：这段扫描器确实抓得到 tracker（否则上面那条恒绿）",
          "tracker" in probe, f"实际 {sorted(probe)}")


def test_contained():
    section("10. contained()：「被吞掉多少」—— 与 iou() 是两把不同的尺子")

    # ★ 2026-09-14 真机实测（`scripts/diag_behavior.py`，一个人举起双手）里两个
    #   tick 的**原始框**。左边是姿态模型多吐的幽灵框，右边是真人框。
    real13, ghost13 = [27, 187, 1109, 531], [0, 3, 378, 714]
    real22, ghost22 = [35, 191, 1130, 526], [1, 179, 489, 532]

    check("幽灵框有 69% 落在真人框里（实测 #13 那一 tick）",
          0.68 <= contained(real13, ghost13) <= 0.70,
          f"实际 {contained(real13, ghost13):.3f}")
    check("幽灵框有 91% 落在真人框里（实测 #22 那一 tick）",
          0.90 <= contained(real22, ghost22) <= 0.92,
          f"实际 {contained(real22, ghost22):.3f}")
    check("方向不能反：真人框落在幽灵框里的比例低得多",
          contained(ghost13, real13) < 0.70,
          f"实际 {contained(ghost13, real13):.3f}")

    # ★ 这一条才是「为什么非要新写一个函数」的**牙齿**：同一对框，IoU 低于模型
    #   NMS 的 0.5（所以 NMS 压不掉它，它活到了下游），而 contained 高到 0.69。
    #   两把尺子对同一对框给出**相反**的结论 —— 缺了这条，`contained` 只是
    #   `iou` 的一个换皮写法。
    check("同一对框的 IoU 只有 0.28 / 0.38 —— 低于 NMS 阈值 0.5，所以它活下来了",
          iou(real13, ghost13) < 0.30 and iou(real22, ghost22) < 0.40,
          f"实际 {iou(real13, ghost13):.3f} / {iou(real22, ghost22):.3f}")
    check("探针：两把尺子在这对框上确实给出不同结论（否则上一条是空的）",
          contained(real13, ghost13) - iou(real13, ghost13) > 0.30,
          f"差 {contained(real13, ghost13) - iou(real13, ghost13):.3f}")

    # 不相交 / 并排 → 0，两个真人一个都不许被并掉
    check("完全不相交 → 0.0",
          contained([0, 0, 100, 400], [600, 200, 100, 420]) == 0.0)
    check("并排站着（只擦到边）→ 0.0",
          contained([0, 0, 300, 600], [320, 0, 300, 600]) == 0.0)
    check("探针：同样的框叠在自己身上是 1.0（否则上面两条是「框本身就无效」）",
          contained([0, 0, 300, 600], [0, 0, 300, 600]) == 1.0)
    check("退化框（宽 0）不炸、返回 0.0",
          contained([0, 0, 0, 0], [0, 0, 100, 100]) == 0.0)


def main():
    print("追踪器（src/vision/tracker.py）")
    print("=" * 56)

    test_basic()
    test_straight()
    test_speed_window()
    test_crossing()
    test_occlusion()
    test_centroid_fallback()
    test_alignment()
    test_lifecycle()
    test_pure_and_offscreen()
    test_contained()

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
