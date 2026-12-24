"""身体轨迹 + 脸↔身绑定（src/vision/bodies.py）的**合成时序**断言

为什么是合成序列：这里要验的全是**时序语义** —— 绑上 / 脸没了不解绑 /
不许改绑 / 什么时候才允许重绑。真拿摄像头拍不出来，没人能保证"这一遍
正好是正脸 3 帧、然后转身 5 帧"。合成序列是唯一验得动的形状，
和 test_pose.py 手造骨架点是同一个理由。
"""

import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _console  # noqa: F401,E402

from src.vision.bodies import (  # noqa: E402
    CONFIRM_FRAMES, BodyTracker, _contains, body_for_face,
)
from src.vision.tracker import Tracker  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "vision" / "bodies.py"
POSE_SRC = ROOT / "src" / "vision" / "pose.py"

_results = []


def check(name, cond, detail=""):
    _results.append(bool(cond))
    print(f"  {'✓' if cond else '✗'} {name}")
    if not cond and detail:
        print(f"      {detail}")
    return bool(cond)


def section(title):
    print(f"\n{'─' * 56}\n{title}\n{'─' * 56}")


# ─────────────── 夹具 ───────────────

def body(cx, cy, w=120.0, h=320.0):
    """按中心点造一个身体框（左上角 + 宽高，与 pose/face_engine 一致）。"""
    return [cx - w / 2.0, cy - h / 2.0, float(w), float(h)]


def face_in(box, person_id, up=0.15):
    """在这个身体框的头部位置造一张脸。`up` 是脸顶离框顶的比例。"""
    x, y, w, h = box
    fw, fh = w * 0.32, h * 0.22
    return {"bbox": [x + w / 2 - fw / 2, y + h * up, fw, fh], "person_id": person_id}


class Run:
    """推进器：自己走时钟，省得每个用例都写 t=。"""

    def __init__(self, confirm=CONFIRM_FRAMES, max_missed=10, dt=0.1):
        self.bt = BodyTracker(confirm_frames=confirm,
                              tracker=Tracker(max_missed=max_missed))
        self.n = 0
        self.dt = dt

    def __call__(self, bodies, faces=()):
        # 单个框（`[x,y,w,h]`）和框的列表都收 —— 这里唯一一处"两种写法"的
        # 归一化。`update()` 本身只收列表（输出要与它一一对齐）。
        if bodies and isinstance(bodies[0], (int, float)):
            bodies = [bodies]
        t = self.n * self.dt
        self.n += 1
        return self.bt.update(bodies, faces, t=t)

    def repeat(self, n, bodies, faces=()):
        out = None
        for _ in range(n):
            out = self(bodies, faces)
        return out


# ─────────────── 1. 多帧确认 ───────────────

def test_confirm():
    section("1. 多帧确认：一帧不绑，连续 N 帧才落定")
    r = Run()
    b = body(600, 400)
    f = [face_in(b, "A")]
    o1, o2, o3 = r(b, f), r(b, f), r(b, f)
    check("第 1 帧不绑（一帧就绑会把某一帧的错认粘死在身体上）",
          o1[0]["person_id"] is None)
    check("第 2 帧仍不绑", o2[0]["person_id"] is None)
    check(f"连续第 {CONFIRM_FRAMES} 帧才落定", o3[0]["person_id"] == "A")
    check("落定后 stats 里 bound == 1", r.bt.stats()["bound"] == 1)

    section("2. 中间断一帧 → 重新数（不是累计）")
    r = Run()
    b = body(600, 400)
    f = [face_in(b, "A")]
    r(b, f)
    r(b, [])                       # 这一帧脸没了 —— 计数必须清零
    o1, o2 = r(b, f), r(b, f)
    check("断开后再数两帧仍然不绑", o1[0]["person_id"] is None
          and o2[0]["person_id"] is None)
    check("再连够 3 帧才绑上", r(b, f)[0]["person_id"] == "A")


# ─────────────── 2. 核心规格 ───────────────

def test_sticks():
    section("3. ★ 脸消失只剩身体 —— 身份还在（用户要的「哪怕背过去了」）")
    r = Run()
    b = body(600, 400)
    r.repeat(3, b, [face_in(b, "A")])
    seen = []
    for i in range(5):
        seen.append(r(body(600 + i * 8, 400), [])[0])   # 人走开了，脸一直看不见
    check("★ 脸消失 5 帧，身份一直在", all(s["person_id"] == "A" for s in seen))
    check("这 5 帧 face 标志确实都是 False（真的没脸，不是没记）",
          not any(s["face"] for s in seen))
    check("轨迹没断（始终是同一条 track_id）",
          len({s["track_id"] for s in seen}) == 1)

    section("4. 短暂 lost 不解绑 —— 只有 reap 才释放")
    r = Run(max_missed=3)
    b = body(600, 400)
    r.repeat(3, b, [face_in(b, "A")])
    tid = r(b, [])[0]["track_id"]
    r([], [])                      # 身体整帧消失：track 挂起，但还活着
    check("身体消失 1 帧后绑定还在（track 还没被算死）", r.bt.binding(tid) == "A")
    check("released 仍是 0", r.bt.stats()["released"] == 0)
    back = r(b, [])[0]
    check("人回到画面 → 同一条 track_id，身份还是 A",
          back["track_id"] == tid and back["person_id"] == "A")


def test_no_rebind():
    section("5. ★ 同一身体框里出现别人的脸 → 不许悄悄改绑")
    r = Run()
    b = body(600, 400)
    r.repeat(3, b, [face_in(b, "A")])
    before = r.bt.stats()["conflicts"]
    outs = [r(b, [face_in(b, "B")])[0] for _ in range(8)]
    check("★ 8 帧里一直是别人的脸，身份仍然是 A（没有把 A 的身份挪给 B）",
          all(o["person_id"] == "A" for o in outs))
    check("冲突被记下来了（不许静默吞掉）",
          r.bt.stats()["conflicts"] - before >= 8)

    section("6. ★ 旧主体真的被算死 → 才允许重绑")
    r = Run(max_missed=2)
    b = body(600, 400)
    r.repeat(3, b, [face_in(b, "A")])
    old_tid = next(iter(r.bt.bindings()))
    r([], [])
    r([], [])                      # 连续两帧没人 → 旧 track 被 reap
    check("旧 track 被算死之后，绑定释放了", r.bt.bindings() == {})
    check("released 记了一笔", r.bt.stats()["released"] == 1)
    new = r.repeat(3, b, [face_in(b, "B")])
    check("★ 换人之后才重绑成 B", new[0]["person_id"] == "B")
    check("新的是另一条 track（不是把旧 id 复活）", new[0]["track_id"] != old_tid)


def test_edges():
    section("7. 一张脸落在两个身体框里 → 绑面积更小的那个")
    r = Run()
    small = body(600, 300, 100, 200)
    big = body(700, 400, 500, 600)          # 把同一张脸也罩住
    f = [face_in(small, "A")]
    out = r.repeat(3, [big, small], f)      # 大的排在前面
    bound = [o for o in out if o["person_id"] == "A"]
    check("绑到了面积更小的那个框（重叠时小框才是离镜头近的那个人）",
          len(bound) == 1 and bound[0]["bbox"] == [float(v) for v in small])

    section("8. 脸不在任何身体框里 → 不绑，也不动已有的绑定")
    r = Run()
    b = body(600, 400)
    r.repeat(3, b, [face_in(b, "A")])
    far = [{"bbox": [50.0, 50.0, 40.0, 40.0], "person_id": "B"}]
    o = r(b, far)[0]
    check("身体框外的脸既不绑人也不解绑",
          o["person_id"] == "A" and o["face"] is False)
    check("它不算冲突", r.bt.stats()["conflicts"] == 0)
    check("也不进待确认队列", r.bt.stats()["pending"] == 0)

    section("9. 同一帧同一身体框里两张不同身份的脸 → 歧义，谁都不确认")
    r = Run()
    b = body(600, 400)
    outs = [r(b, [face_in(b, "A"), face_in(b, "B", up=0.09)])[0] for _ in range(6)]
    check("6 帧歧义，一次都没绑", all(o["person_id"] is None for o in outs))
    check("pending 是空的（没有攒着 A 又攒着 B）", r.bt.stats()["pending"] == 0)

    section("10. 认不出身份的脸：不绑，但 face=True —— 陌生人判据的落点")
    r = Run()
    b = body(600, 400)
    outs = [r(b, [face_in(b, None)])[0] for _ in range(5)]
    check("认不出身份的脸永远不绑", all(o["person_id"] is None for o in outs))
    check("★ 但 face 标志是 True：「有脸但没认出来」必须能传到风险引擎",
          all(o["face"] is True for o in outs))
    check("它也不占待确认队列", r.bt.stats()["pending"] == 0)


def test_contract():
    section("11. 输出契约与入参形状")
    o = Run()(body(600, 400), [])[0]
    check("快照的键恰好是那九个（加字段必须是有意识的一次决定）",
          sorted(o) == sorted(["track_id", "bbox", "center", "h", "age",
                               "speed", "direction", "person_id", "face"]))
    r1, r2 = Run(), Run()
    b = body(600, 400)
    o1 = r1.repeat(3, [b], [face_in(b, "A")])[0]
    o2 = r2.repeat(3, [{"bbox": b}], [face_in(b, "A")])[0]
    check("身体框既收 [x,y,w,h] 也收 {\"bbox\": [...]}，结果一致",
          o1["person_id"] == o2["person_id"] == "A"
          and o1["track_id"] == o2["track_id"])

    section("12. reset")
    r = Run()
    b = body(600, 400)
    r.repeat(3, b, [face_in(b, "A")])
    r.bt.reset()
    check("reset 之后什么都不剩",
          r.bt.stats() == {"tracks": 0, "bound": 0, "pending": 0,
                           "conflicts": 0, "released": 0})
    check("reset 之后同一条轨迹不继承旧身份",
          r(b, [face_in(b, "A")])[0]["person_id"] is None)

    section("13. 包含判据（margin 按框高算）")
    box = [100.0, 100.0, 100.0, 200.0]
    check("框里的点算数", _contains(box, (150, 200)))
    check("框外远处的点不算", not _contains(box, (150, 400)))
    check("贴着上沿、略高出一点的脸仍算（pose 的框会切在下巴上）",
          _contains(box, (150, 96)))

    section("14. 脸 → 身体：取面积最小的包含框（发布路径也走它）")
    wide = [500.0, 100.0, 400.0, 400.0]      # 面积 160000，多半是后面那个人
    tight = [520.0, 120.0, 200.0, 200.0]     # 面积 40000
    f = [560.0, 180.0, 40.0, 40.0]           # 中心 (580, 200)：两张框都包含它
    check("两张框都包含它 → 取面积小的那张",
          body_for_face(f, [wide, tight]) == 1, f"实际 {body_for_face(f, [wide, tight])}")
    check("顺序反过来结论不变（判据不是「第一个命中的」）",
          body_for_face(f, [tight, wide]) == 0)
    check("没有一张包含它 → None",
          body_for_face([0.0, 0.0, 10.0, 10.0], [wide, tight]) is None)
    check("空列表不炸", body_for_face(f, []) is None)
    check("list 与 {\"bbox\": ...} 两种写法都收（上层两种都有）",
          body_for_face({"bbox": f}, [{"bbox": wide}, {"bbox": tight}]) == 1)
    check("★ 中心略高出框顶仍算（margin 按框高算 —— 少了它，半身坐着的人会丢标签）",
          body_for_face([560.0, 95.0, 40.0, 40.0], [tight]) == 0)

    #: ★ 「唯一一份实现」这条要钉住：发布路径（Phase 6b 的头框等级）
    #:   自己再写一遍配对判据的话，表现是**等级挂到旁边那个人头上** ——
    #:   数字都在合理范围内，界面上看不出任何异常。
    tree = ast.parse((Path(__file__).resolve().parent.parent
                      / "src" / "vision" / "bodies.py").read_text(encoding="utf-8"))
    match = next(n for n in ast.walk(tree)
                 if isinstance(n, ast.FunctionDef) and n.name == "_match")
    called = {s.func.attr for s in ast.walk(match)
              if isinstance(s, ast.Call) and isinstance(s.func, ast.Attribute)}
    called |= {s.func.id for s in ast.walk(match)
               if isinstance(s, ast.Call) and isinstance(s.func, ast.Name)}
    check("★ _match 走的就是 body_for_face（配对判据没有第二份）",
          "body_for_face" in called, f"实际 {sorted(called)}")
    #: 非空探针：同一把尺子量 `update()` 时量得出东西 —— 否则上面那条在
    #: 「扫描器抓不到任何调用」时也是绿的。
    upd = next(n for n in ast.walk(tree)
               if isinstance(n, ast.FunctionDef) and n.name == "update")
    upd_called = {s.func.attr for s in ast.walk(upd)
                  if isinstance(s, ast.Call) and isinstance(s.func, ast.Attribute)}
    upd_called |= {s.func.id for s in ast.walk(upd)
                   if isinstance(s, ast.Call) and isinstance(s.func, ast.Name)}
    check("○ 非空探针：同一把尺子在 update() 上量出 _match / _release_dead（不是恒空）",
          {"_match", "_release_dead"} <= upd_called, f"实际 {sorted(upd_called)}")


# ─────────────── 静态 ───────────────

def _top_modules(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            out.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            out.add(node.module or "")
    return out


def _all_modules(path):
    """任意深度的 import 名（只取顶层包名）。"""
    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            out.add((node.module or "").split(".")[0])
    return out


def test_static():
    section("14. 静态：纯算法层 / 绑定只有一个出口")
    check("顶层只 import time 与 tracker",
          _top_modules(SRC) == {"time", "src.vision.tracker"},
          f"实际：{sorted(_top_modules(SRC))}")
    check("整个文件都不引重库（numpy / cv2 / ultralytics / torch）",
          _all_modules(SRC) == {"time", "src"},
          f"实际：{sorted(_all_modules(SRC))}")
    check("探针：同一把尺子在 pose.py 上能量出函数内的 import（不是空扫描）",
          {"numpy", "ultralytics"} <= _all_modules(POSE_SRC),
          f"命中：{sorted(_all_modules(POSE_SRC))}")

    src = SRC.read_text(encoding="utf-8")
    n_del = src.count("del self._bindings")
    n_new = src.count("self._bindings[tid] = pid")
    check("★ 释放绑定只有一个出口（del 那句只出现一次）", n_del == 1, f"实际 {n_del}")
    check("★ 新绑定也只有一个出口", n_new == 1, f"实际 {n_new}")
    check("探针：这把尺子数得出来（人造文本里两个都数得到）",
          "del self._bindings\ndel self._bindings".count("del self._bindings") == 2)

    section("15. 静态：身体轨迹不上屏（与轨迹 / 骨架同一条理由）")
    needles = ("vision.bodies", "from .bodies", "BodyTracker")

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
    check("src/web/ 里零命中（身体轨迹 / trackId 都不上屏）",
          not web_hits, f"命中：{web_hits}")
    probe = scan(ROOT / "src" / "vision")
    check("探针：同一把尺子扫 src/vision/ 能量出东西（不是空扫描）",
          len(probe) >= 1, f"命中 {probe}")


def main():
    print("身体轨迹 + 脸↔身绑定（src/vision/bodies.py）")
    print("=" * 56)
    test_confirm()
    test_sticks()
    test_no_rebind()
    test_edges()
    test_contract()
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
