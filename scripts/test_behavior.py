"""行为分析（`src/vision/behavior.py`）—— 线索翻译层

## 这里守的是什么

1. **每一路信号的判据都能手造输入驱动。** 这个文件里**没有摄像头、没有模型、
   没有数据库** —— 全部输入是字面量字典。翻译层要是写进 `vision.py` 的
   `_loop` 里，这些断言就只能靠真人站到镜头前。
2. **`stranger` 的判据是「有脸但没认出来」，不是「没有身份」。** 后者会把
   一个转过身去又转回来的已登记者报成陌生人。
3. **速度是身位/秒，不是 px/s。** 同一个 px/s 在两个身高下必须给出不同结论
   —— 这一条是拿**同一个输入的两个尺度**对拍的，不是复述注释。
4. **`lying` 故意不映射。** 缺口要能被看见，而不是悄悄算成「弯腰」。
5. **`SOUND_EVENTS` 的键必须真的在 `store.EVENT_TYPES` 里。** 听觉那一路的
   分类改个名，这里就会**静默失效**：线索再也不生成，等级再也升不上去，
   而没有任何地方会报错。
6. **纯算法层**：不 import `store` / 线程 / 重库（AST 扫的，配非空探针）。

运行：
    venv/Scripts/python.exe scripts/test_behavior.py
"""

import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _console  # noqa: F401,E402  (Windows 控制台 UTF-8)
import _sandbox  # noqa: E402

#: 必须在 import store 之前把库指向临时文件 —— 下面要读它的事件词表
_sandbox.use_temp_memory("behavior-test")

from src.memory.store import EVENT_TYPES  # noqa: E402
from src.vision import behavior as B  # noqa: E402
from src.vision import risk  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BEHAVIOR_SRC = ROOT / "src" / "vision" / "behavior.py"

_results = []


def check(name, cond, detail=""):
    _results.append(bool(cond))
    print(f"  {'✓' if cond else '✗'} {name}{('  ← ' + detail) if detail and not cond else ''}")


def body(**kw):
    """造一条身体轨迹快照（`bodies.py` 输出的形状）。"""
    b = {"track_id": 1, "bbox": [0, 0, 100, 200], "center": (50, 100), "h": 200.0,
         "age": 1.0, "speed": None, "direction": None,
         "person_id": None, "face": False, "posture": None, "hands_up": None}
    b.update(kw)
    return b


def kinds(clues):
    return sorted(c["kind"] for c in clues)


# ─────────────── 1. 物品 ───────────────

def test_objects():
    print("\n[1] 物品 —— hazard / weapon，各取第一条命中的")

    objs = [{"group": "object", "zh": "杯子"},
            {"group": "weapon", "zh": "菜刀"},
            {"group": "weapon", "zh": "剪刀"}]
    cs = B.object_clues(objs)
    check("刀 → weapon，且只生成一条（不叠加）", kinds(cs) == ["weapon"], f"实际 {cs}")
    check("detail 是那件东西的中文名", cs[0]["detail"] == "菜刀", f"实际 {cs[0]}")
    check("zh 取自 risk.CLUES（文案只有一份）",
          cs[0]["zh"] == risk.CLUES["weapon"]["zh"], f"实际 {cs[0]['zh']}")

    check("没有刀火时一条都不生成", B.object_clues([{"group": "object", "zh": "杯子"}]) == [])

    cs = B.object_clues([{"group": "hazard", "zh": "烟"}, {"group": "weapon", "zh": "刀"}])
    check("火/烟与刀同时出现时两条都要（不同来源）",
          kinds(cs) == ["hazard", "weapon"], f"实际 {kinds(cs)}")


# ─────────────── 2. 身份 ───────────────

def test_identity():
    print("\n[2] 身份 —— stranger 是「有脸但没认出来」")

    cs = B.identity_clues([body(face=True, person_id=None)])
    check("有脸、没身份 → stranger", kinds(cs) == ["stranger"], f"实际 {cs}")

    cs = B.identity_clues([body(face=True, person_id="测试员")])
    check("认出来的脸不是陌生人", cs == [], f"实际 {cs}")

    cs = B.identity_clues([body(face=False, person_id=None)])
    check("★ 没脸也没身份（背对着镜头）**不**报陌生人 —— 分不清是陌生人还是"
          "转过身去的屋主，这是有意留的缺口", cs == [], f"实际 {cs}")

    cs = B.identity_clues([body(face=False, person_id="测试员")])
    check("★ 转过身去身份还在（不算陌生人、也不算没人）", cs == [], f"实际 {cs}")

    cs = B.identity_clues([body(face=True, person_id=None), body(track_id=2)])
    check("两个人 → 再加 crowd", kinds(cs) == ["crowd", "stranger"], f"实际 {kinds(cs)}")
    check("detail 报出人数", "2" in [c["detail"] for c in cs if c["kind"] == "crowd"][0],
          f"实际 {cs}")

    check("一个人时没有 crowd", kinds(B.identity_clues([body()])) == [], "空表才干净")


# ─────────────── 3. 运动 ───────────────

def test_motion():
    print("\n[3] 运动 —— 速度用身位/秒")

    check("没有速度、没有姿态 → 一条都不生成", B.motion_clues([body()]) == [])

    # ★ 同一个 px/s，两个身高 → 两个结论。这条是「不许写 px/s」的对拍。
    tall = body(h=200.0, speed=240.0)     # 240/200 = 1.2 身位/秒
    small = body(h=400.0, speed=240.0)    # 240/400 = 0.6 身位/秒
    check("240px/s 在 200px 高的身上 = 1.2 身位/秒 → rush",
          kinds(B.motion_clues([tall])) == ["rush"], f"实际 {B.motion_clues([tall])}")
    check("★ 同一个 240px/s 在 400px 高的身上 = 0.6 → 不报 rush（写 px/s 就分不开）",
          B.motion_clues([small]) == [], f"实际 {B.motion_clues([small])}")

    check("h 小于 1px 时速度量不出来（除法保护，不是阈值）",
          B.body_speed(body(h=0.5, speed=999.0)) is None)
    check("speed 为 None 时返回 None，不当成 0", B.body_speed(body(h=200.0)) is None)

    cs = B.motion_clues([body(hands_up=2)])
    check("举手 → raised，并报出只数",
          kinds(cs) == ["raised"] and "2" in cs[0]["detail"], f"实际 {cs}")

    cs = B.motion_clues([body(posture="bent")])
    check("posture=bent → bent（detail 是中文）",
          kinds(cs) == ["bent"] and cs[0]["detail"] == "弯腰", f"实际 {cs}")
    check("posture=crouch 也算",
          kinds(B.motion_clues([body(posture="crouch")])) == ["bent"])

    cs = B.motion_clues([body(posture="lying")])
    check("★ posture=lying 不映射成任何线索（CLEUES 里没有它的位置，"
          "挂「弯腰」名下就是界面在说假话）", cs == [], f"实际 {cs}")
    check("★ lying 也不会因为别的原因变成 bent",
          not any(c["kind"] == "bent" for c in B.motion_clues(
              [body(posture="lying", hands_up=None, speed=0.0)])), "缺口要留着")


# ─────────────── 4. assault：三条缺一不可 ───────────────

def test_assault():
    print("\n[4] assault —— 靠近 + 举手 + 快速，缺一条都不算")

    # 中心距 100px，身高都是 200 → 100 ≤ 200×1.5，算靠近
    near_a = body(track_id=1, center=(100, 100), h=200.0, hands_up=1, speed=200.0)
    near_b = body(track_id=2, center=(200, 100), h=200.0)
    check("靠近 + 举手 + 0.9 身位/秒 → assault",
          "assault" in kinds(B.motion_clues([near_a, near_b])),
          f"实际 {B.motion_clues([near_a, near_b])}")

    far_b = body(track_id=2, center=(900, 100), h=200.0)
    check("离得远（400px > 300px）就不算",
          "assault" not in kinds(B.motion_clues([near_a, far_b])),
          f"实际 {B.motion_clues([near_a, far_b])}")

    slow_a = body(track_id=1, center=(100, 100), h=200.0, hands_up=1, speed=100.0)
    check("举着手但只有 0.5 身位/秒（静止对峙）不算",
          "assault" not in kinds(B.motion_clues([slow_a, near_b])),
          f"实际 {B.motion_clues([slow_a, near_b])}")

    quiet_a = body(track_id=1, center=(100, 100), h=200.0, hands_up=None, speed=200.0)
    check("靠近而且快，但没人举手 —— 只是跑过去，不算",
          "assault" not in kinds(B.motion_clues([quiet_a, near_b])),
          f"实际 {B.motion_clues([quiet_a, near_b])}")

    check("只有一个人时不可能有 assault",
          "assault" not in kinds(B.motion_clues([near_a])))


# ─────────────── 4.5 归到人（Phase 6b） ───────────────

def test_per_person():
    print("\n[4.5] 归到人 —— 动作按轨迹、物品按几何（带半径上限）")

    # ── 半径上限：这条防的是「界面说了一句假话」 ──
    only = body(track_id=7, center=(100, 100), h=200.0)
    check("★ 画面另一头的物体归不到唯一那个人头上（4 身位 > 1.5）",
          B.nearest_body([only], (900.0, 100.0)) is None,
          f"实际 {B.nearest_body([only], (900.0, 100.0))}")
    near = B.nearest_body([only], (150.0, 100.0))
    check("○ 非空探针：身边的量得出来（尺子不是恒 None）",
          near is not None and near[0] == 0 and abs(near[1] - 0.25) < 1e-6,
          f"实际 {near}")

    a = body(track_id=1, center=(100, 100), h=200.0)
    b = body(track_id=2, center=(500, 100), h=200.0)
    got = B.nearest_body([a, b], (520.0, 100.0))
    check("两个人时取近的那个", got is not None and got[0] == 1, f"实际 {got}")
    check("身高量不出来（h 太小）就跳过，不是当成 0 距离",
          B.nearest_body([body(center=(100, 100), h=0.5)], (100.0, 100.0)) is None)

    # ── 动作：自己的属性归自己 ──
    who = B.person_clues([body(track_id=1, h=200.0, speed=240.0),   # 1.2 身位/秒
                          body(track_id=2, hands_up=2),
                          body(track_id=3, posture="bent"),
                          body(track_id=4)], [])
    check("速度 / 举手 / 姿态各归到那条轨迹自己头上",
          kinds(who.get(1) or []) == ["rush"] and kinds(who.get(2) or []) == ["raised"]
          and kinds(who.get(3) or []) == ["bent"], f"实际 {who}")
    check("★ 没有线索的人根本不在结果里（界面据此不显示那一行，而不是显示「低」）",
          set(who) == {1, 2, 3}, f"实际 {sorted(who)}")
    check("★ 用的是同一条速度判据：240px/s 在 400px 高的身上（0.6 身位/秒）不报",
          B.person_clues([body(track_id=1, h=400.0, speed=240.0)], []) == {})

    check("stranger 同 identity_clues 那条判据：有脸但没认出来",
          kinds(B.person_clues([body(track_id=5, face=True)], [])[5]) == ["stranger"])
    check("转过身去（没脸 / 已认出）都不算陌生人",
          B.person_clues([body(track_id=5, face=True, person_id="A"),
                          body(track_id=6)], []) == {})

    # ── assault 是两个人的事 ──
    p1 = body(track_id=1, center=(100, 100), h=200.0, hands_up=1, speed=200.0)
    p2 = body(track_id=2, center=(200, 100), h=200.0)
    both = B.person_clues([p1, p2], [])
    a1 = [c for c in both.get(1) or [] if c["kind"] == "assault"]
    a2 = [c for c in both.get(2) or [] if c["kind"] == "assault"]
    check("★ assault 记到**两个人**头上（只标一个等于说另一个没参与）",
          len(a1) == 1 and len(a2) == 1, f"实际 {both}")
    a1[0]["detail"] = "改过"
    check("★ 两份是各自的副本 —— 改一个人的线索不动另一个人",
          a2[0]["detail"] != "改过", f"实际 {a2}")

    # ── 物品：按几何归，且有半径上限 ──
    owner = body(track_id=1, center=(100, 100), h=200.0)
    knife = {"group": "weapon", "zh": "刀", "bbox": [140, 80, 20, 20]}
    obj = B.person_clues([owner], [knife])
    check("身边的刀归到那个人头上，措辞只说**身边**（单帧分不出拿没拿在手里）",
          kinds(obj.get(1) or []) == ["weapon"] and "身边" in obj[1][0]["detail"],
          f"实际 {obj}")
    check("★ 屋子另一头的刀不归给他 —— 宁可少一条线索，不编一句假话",
          B.person_clues([owner], [dict(knife, bbox=[900, 80, 20, 20])]) == {})

    # ── 环境不是某个人的属性 ──
    check("★ 环境类线索永远不归人：alone / night / crowd / 听觉四种",
          B.person_clues([body(track_id=1)], []) == {},
          "环境线索一旦落到某人头上，就是拿环境去指控一个人")
    check("○ 非空探针：同一把尺子量得出 stranger（不是恒空）",
          B.person_clues([body(track_id=1, face=True)], []) != {})


# ─────────────── 4.6 当下动作（头框上那一行）───────────────

def test_action_text():
    print("\n[4.6] action_text —— 此刻的动作，措辞与线索**同源**")

    check("站着不动 = 没有这一行（返回 None，不是空串、不是「站立」）",
          B.action_text(body()) is None, f"实际 {B.action_text(body())!r}")
    check("★ 举手的措辞与 `_raised_clue()` **同一份**（改一处两处都变）",
          B.action_text(body(hands_up=2)) == B._raised_clue(2)["detail"]
          and B.action_text(body(hands_up=1)) == B._raised_clue(1)["detail"],
          f"实际 {B.action_text(body(hands_up=2))!r}")
    check("★ 弯腰 / 下蹲的措辞与 `BENT_POSTURES` **同一份**（不是另抄一张表）",
          all(B.action_text(body(posture=p)) == zh
              for p, zh in B.BENT_POSTURES.items()),
          f"实际 {[B.action_text(body(posture=p)) for p in B.BENT_POSTURES]}")
    # ★ 真探针：**改那张表**，看同一个输入跟不跟着变 —— 这才证明它读的是
    #   表；只对着字面量断言的话，"碰巧写对了同一个词"和"真读了表"分不开。
    B.BENT_POSTURES["bent"] = "（改过）"
    try:
        probe = B.action_text(body(posture="bent"))
    finally:
        B.BENT_POSTURES["bent"] = "弯腰"
    check("○ 非空探针：改 `BENT_POSTURES` 之后同一个输入跟着变（读的就是那张表）",
          probe == "（改过）", f"实际 {probe!r}")
    check("两个动作同时成立时两截都在",
          B.action_text(body(posture="crouch", hands_up=1))
          == f'{B._raised_clue(1)["detail"]}、{B.BENT_POSTURES["crouch"]}',
          f"实际 {B.action_text(body(posture='crouch', hands_up=1))!r}")
    # ★ `lying` 故意不映射（见文件头）：缺口要能被看见，不是悄悄算成「弯腰」
    check("★ `lying` 不给动作（与 `motion_clues()` 同一条，不是漏了）",
          B.action_text(body(posture="lying")) is None,
          f"实际 {B.action_text(body(posture='lying'))!r}")
    # ★ 它量的是**此刻**，不是 8 秒窗口里的线索 —— 人站起来之后窗口里还留着
    #   「弯腰」，拿那个当"现在在做什么"就是把过期信息当现状说。
    check("★ 速度不进这一行（那是线索那一层的事，不是「此刻在做什么」）",
          B.action_text(body(speed=240.0, h=200.0)) is None,
          f"实际 {B.action_text(body(speed=240.0, h=200.0))!r}")
    check("○ 非空探针：同一条轨迹确实能吐出动作（不是恒 None）",
          B.action_text(body(posture="bent")) is not None)


# ─────────────── 5. 记忆 ───────────────

def test_memory():
    print("\n[5] 记忆 —— alone，但「没查成」不算「没人」")

    check("空列表（真的没人）→ alone",
          kinds(B.memory_clues([])) == ["alone"], f"实际 {B.memory_clues([])}")

    check("★ None（没查成）不生成线索",
          B.memory_clues(None) == [], f"实际 {B.memory_clues(None)}")

    check("有人在家就不生成",
          B.memory_clues([{"name": "测试员"}]) == [],
          f"实际 {B.memory_clues([{'name': '测试员'}])}")


# ─────────────── 6. 听觉 ───────────────

def test_hearing():
    print("\n[6] 听觉 —— 三条映射 + 秒级窗口")

    now = 1_800_000_000.0
    from datetime import datetime
    iso = lambda t: datetime.fromtimestamp(t).isoformat()   # noqa: E731

    evs = [{"type": "sound_scream", "timestamp": iso(now - 3)},
           {"type": "sound_glass", "timestamp": iso(now - 7)},
           {"type": "sound_knock", "timestamp": iso(now - 2)}]
    cs = B.hearing_clues(evs, now)
    check("尖叫 / 玻璃都认，敲门不认（词表里没有它的位置）",
          kinds(cs) == ["glass", "scream"], f"实际 {kinds(cs)}")
    check("detail 报出多久以前", any("3 秒前" in c["detail"] for c in cs), f"实际 {cs}")

    old = [{"type": "sound_scream", "timestamp": iso(now - 50)}]
    check("★ 50 秒前的尖叫不进窗口 —— store 的 minutes=1 是粗筛，"
          "秒级窗口必须自己再过滤一次", B.hearing_clues(old, now) == [],
          f"实际 {B.hearing_clues(old, now)}")

    just_out = [{"type": "sound_scream", "timestamp": iso(now - 8.5)}]
    check("窗口边缘（8.5 > WINDOW 8.0）也不进",
          B.hearing_clues(just_out, now) == [], f"实际 {B.hearing_clues(just_out, now)}")

    check("★ SOUND_WINDOW 与风险窗口是同一个数（不许抄一份 8.0）",
          B.SOUND_WINDOW == risk.WINDOW_SECONDS)

    bad = [{"type": "sound_scream", "timestamp": "不是时间"}]
    check("时间戳解析不了就跳过，不崩也不瞎算",
          B.hearing_clues(bad, now) == [], f"实际 {B.hearing_clues(bad, now)}")

    dup = [{"type": "sound_scream", "timestamp": iso(now - 1)},
           {"type": "sound_scream", "timestamp": iso(now - 5)}]
    check("同一类响声在窗口里出现两次也只出一条（同类不叠加）",
          len(B.hearing_clues(dup, now)) == 1, f"实际 {B.hearing_clues(dup, now)}")

    check("空表 / None 都安全",
          B.hearing_clues(None, now) == [] and B.hearing_clues([], now) == [])


# ─────────────── 7. 时钟 ───────────────

def test_clock():
    print("\n[7] 时钟 —— night")

    check("凌晨 2 点 → night", kinds(B.clock_clues(2)) == ["night"])
    check("深夜 23 点 → night", kinds(B.clock_clues(23)) == ["night"])
    check("下午 3 点不是 night", B.clock_clues(15) == [], f"实际 {B.clock_clues(15)}")
    check("★ hour=None（不知道几点）不生成线索", B.clock_clues(None) == [])


# ─────────────── 8. 静态 ───────────────

def test_static():
    print("\n[8] 静态 —— 纯算法层 + 线索名都在风险词表里")

    src = BEHAVIOR_SRC.read_text(encoding="utf-8")
    tree = ast.parse(src)

    tops = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            tops |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            tops.add((node.module or "").split(".")[0])
    check(f"顶层只 import 轻库（实际 {sorted(tops)}）",
          tops <= {"datetime", "math", "src"}, f"实际 {sorted(tops)}")

    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    heavy = {"store", "sqlite3", "threading", "numpy", "np", "cv2", "torch",
             "ultralytics", "speaker", "microphone"}
    hit = sorted(heavy & names)
    check("整个文件里没有 store / 线程 / 重库 / 发声的名字", not hit, f"实际 {hit}")

    #: ★ 非空探针：同一把尺子量 `src/modules/vision.py` 时能量出 store。
    probe = ast.parse((ROOT / "src" / "modules" / "vision.py").read_text(encoding="utf-8"))
    probe_names = {n.attr for n in ast.walk(probe) if isinstance(n, ast.Attribute)}
    probe_names |= {n.id for n in ast.walk(probe) if isinstance(n, ast.Name)}
    check("探针：同一把尺子在 src/modules/vision.py 上量得出 store（尺子不是空的）",
          "store" in probe_names)

    #: ★ `risk.evidence_of()` 对表外的 kind 是**静默丢掉**的。所以「这里造的
    #:  每个 kind 都在表里」必须有断言，否则一个拼错的线索名永远不会被任何人发现。
    made = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and getattr(node.func, "id", None) == "clue"
                and node.args and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)):
            made.add(node.args[0].value)
    check(f"扫描器抓得到线索名（抓到 {len(made)} 个，不是空扫）", len(made) >= 8,
          f"实际 {sorted(made)}")
    unknown = sorted(made - set(risk.CLUES))
    check("behavior.py 造的每个 kind 都在 risk.CLUES 里", not unknown, f"实际 {unknown}")

    #: 听觉那一路的键。改名而这里不动 = 线索静默消失。
    missing = sorted(set(B.SOUND_EVENTS) - set(EVENT_TYPES))
    check("SOUND_EVENTS 的每个键都是 store 认可的事件分类",
          not missing, f"实际缺 {missing}")
    check("非空探针：EVENT_TYPES 读得到（不是空表）", len(EVENT_TYPES) >= 10,
          f"实际 {len(EVENT_TYPES)}")
    check("映射的目标都在 risk.CLUES 里",
          set(B.SOUND_EVENTS.values()) <= set(risk.CLUES))

    #: ★ 接线之后的新出口：常驻循环自己写的那几个分类，必须真的在词表里。
    #:  `store.log_event` 对词表外的分类是 **raise ValueError**（docstring 说的
    #:  「返回 None」是假的）—— 写错一个名字，那一条事件永远写不进去，
    #:  而且只在真的触发时才会炸。
    written = set()
    vtree = ast.parse((ROOT / "src" / "modules" / "vision.py").read_text(encoding="utf-8"))
    for node in ast.walk(vtree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "log_event" and node.args
                and isinstance(node.args[0], ast.Constant)):
            written.add(node.args[0].value)
    check(f"扫描器抓得到 vision.py 写的事件分类（抓到 {len(written)} 个，不是空扫）",
          len(written) >= 4, f"实际 {sorted(written)}")
    bad_types = sorted(written - set(EVENT_TYPES))
    check("vision.py 写的事件分类都在词表里", not bad_types, f"实际 {bad_types}")
    check("★ risk_elevated 真的在词表里（Phase 5 的唯一新增键）",
          "risk_elevated" in EVENT_TYPES)


# ─────────────── 9.5 接线 ───────────────

def _calls_in(fn_name, tree):
    """某个函数体里调用到的名字（属性名与函数名都算）；找不到那个函数返回 None。"""
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == fn_name:
            names = set()
            for sub in ast.walk(node):
                if not isinstance(sub, ast.Call):
                    continue
                if isinstance(sub.func, ast.Attribute):
                    names.add(sub.func.attr)
                elif isinstance(sub.func, ast.Name):
                    names.add(sub.func.id)
            return names
    return None


def _stores_in(fn_name, tree):
    """某个函数体里给 `self.<名字>` **赋值**的那些属性名。

    `_calls_in` 只看得见调用，看不见赋值 —— 而 `_last_risk_id` 这条约定
    整个是赋值形状（存进去 / 清掉），用调用那把尺子量不到。"""
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == fn_name:
            # 返回**列表不是集合**：同一个名字赋值两次（存 id / 清掉）是这条
            # 约定的全部内容，去重了就等于把「清掉那一半」量没了。
            names = []
            for sub in ast.walk(node):
                if not isinstance(sub, ast.Assign):
                    continue
                for t in sub.targets:
                    if (isinstance(t, ast.Attribute)
                            and isinstance(t.value, ast.Name)
                            and t.value.id == "self"):
                        names.append(t.attr)
            return names
    return None


def test_wiring():
    print("\n[9.5] 接线 —— 态势真的被常驻循环调到了，且节流与落库都在")

    vtree = ast.parse((ROOT / "src" / "modules" / "vision.py").read_text(encoding="utf-8"))

    probe = _calls_in("_finalize_presence", vtree)
    check("探针：同一把尺子在 vision.py 上量得出调用（扫描器不是空的）",
          probe is not None and {"end_visit", "reset"} <= probe, f"实际 {probe}")

    loop = _calls_in("_loop", vtree)
    check("_loop 真的调了 _assess_risk（接线不是只写在文件里）",
          loop is not None and "_assess_risk" in loop, f"实际 {loop}")

    tick = _calls_in("_assess_risk", vtree)
    check("_assess_risk 存在", tick is not None)
    check("★ 节流在：tick 之前先问 due()（不节流就是每帧 70ms 打在常驻循环上）",
          tick is not None and "due" in tick, f"实际 {tick}")
    check("行为分析真的推进了（tick）", tick is not None and "tick" in tick,
          f"实际 {tick}")
    check("风险引擎真的推进了（update）", tick is not None and "update" in tick,
          f"实际 {tick}")
    check("★ 判到该写时真的写了（_write_risk）—— 少了它等级永远不进记忆",
          tick is not None and "_write_risk" in tick, f"实际 {tick}")
    check("★ 硬规格：这一路上没有任何发声调用",
          tick is not None and not ({"speak", "say", "tts"} & tick), f"实际 {tick}")

    # ★ `_last_risk_id` —— **横幅"已读"的唯一键**，2026-09-14 加的。
    #   为什么非要单独存一份：`_last_risk` 每 tick 整个换掉，`risk_id` 只写在
    #   那一 tick 的 dict 里 —— 隔一个 tick 再去问就是查无此 id，于是每 250ms
    #   让用户重读一遍同一条风险（而 Web 那侧是按它记已读的）。
    #   这条约定整个是**赋值**形状，所以用 _stores_in 那把尺子量。
    probe2 = _stores_in("_assess_risk", vtree)
    check("探针：赋值那把尺子在 vision.py 上量得出东西（不是空列表）",
          probe2 is not None and "_last_risk" in probe2, f"实际 {probe2}")
    store = probe2 or []
    check("★ _assess_risk 里 _last_risk_id 赋值两次：落库那次存 id、掉级那次清掉",
          store.count("_last_risk_id") == 2,
          f"实际 {store} —— 少了「存」那一半 risk_state() 里永远是 None，前端"
          f"只好退回按等级记已读；少了「清」那一半，上一场的已读会留到下一场")
    reset = _stores_in("_finalize_presence", vtree) or []
    check("★ 有人走了也复位（人走光 = 上一场的已读不该留着）",
          "_last_risk_id" in reset, f"实际 {reset}")

    # 最后一寸：存了但没发出去，前端照样拿不到 id（上面那两条全绿也没用）
    vsrc = (ROOT / "src" / "modules" / "vision.py").read_text(encoding="utf-8")
    rs = vsrc[vsrc.index("def risk_state"):vsrc.index("def risk_state") + 900]
    # ★ 判据是**赋值两边**，不是"risk_id 这几个字出现过"：写成
    #   `r["risk_id"] = None` 照样含那串字符，一行都不差地留在文件里，
    #   而后果和删掉它一样（前端永远拿不到 id）。
    #   第一版就是这么写的，反向验证时它**全绿** —— 一条没有牙齿的断言。
    check("★ risk_state() 把**存下来的那个** id 放进返回的 dict（不是 None）",
          'r["risk_id"]=self._last_risk_id' in "".join(rs.split()),
          "存了不发 = 前端拿不到 key，退回按等级记已读")
    # 探针：切出来的那段确实是 risk_state（不是切到隔壁函数去了）
    check("○ 探针：切出来的那段量得出该有的东西（last_risk / 返回）",
          "_last_risk" in rs and "return" in rs, f"切出 {len(rs)} 字符")

    # ★ Phase 6b：每个人的等级。三条接线缺一条，头框上就什么都没有。
    #  这条是**赋值**形状（`self._person_levels = self._person_risk.update(...)`），
    #  `_calls_in` 只看得见调用名，量不到 —— 用赋值那把尺子。
    pl = _stores_in("_assess_risk", vtree) or []
    check("★ _assess_risk 里推了**每个人**那份窗口并留下来了"
          "（少了它 _person_levels 永远是空表，头框上永远没有那一行）",
          "_person_levels" in pl, f"实际 {pl}")
    pub = _calls_in("_publish", vtree)
    check("★ _publish 真的给每个人问了等级（算了不发 = 界面上没有那一行）",
          pub is not None and "_risk_payload" in pub, f"实际 {pub}")
    check("★ 配脸→身用的是 bodies.body_for_face（与身份绑定**同一个函数**）—— "
          "各写一份的话名字/风险会挂到旁边那个人头上，而数字看着都合理",
          pub is not None and "body_for_face" in pub, f"实际 {pub}")
    check("★ 头框上的动作走 behavior.action_text（措辞只有那一份，不在前端另抄）",
          pub is not None and "action_text" in pub, f"实际 {pub}")

    #: 下面几条是**字面量/比较**形状，切源码来看比 AST 找调用更直接。
    vsrc2 = (ROOT / "src" / "modules" / "vision.py").read_text(encoding="utf-8")
    fs = vsrc2[vsrc2.index("def _risk_payload"):]
    fs = fs[:fs.index("def _write_risk")]
    flat = "".join(fs.split())
    #: ★ 非空探针：先证明切下来的确实是那个函数体（不是空串 / 切错地方）——
    #: 没有它，下面两条「不含 X」在切空的时候恒真。
    check("○ 非空探针：切下来的确实是 _risk_payload 的函数体",
          len(fs) > 200 and '"level"' in flat, f"实际 {len(fs)} 字符")
    check("★ **三档都发** —— Phase 6b 那条「只发 mid/high」是 2026-09-14 "
          "**有意翻掉**的：低不上屏 = 每个人的框上永远是空的（人工验收发现）",
          '("mid","high")' not in flat, f"实际 {len(fs)} 字符")
    check("★ 不发 score / 权重（界面上不摆内部数字，同一个先例 heardWho）",
          '"score"' not in flat and "weight" not in flat,
          f"实际 {flat[:200]}")

    ps = vsrc2[vsrc2.index("def _publish"):]
    ps = ps[:ps.index("def latest_people")]
    #: ★ 只看**代码**，注释整行剔掉 —— 那几句注释恰恰在**描述**这两条禁令
    #: （「绝不 `or "low"` 兜底」「只当 DOM key」），带着注释扫等于在扫禁令本身，
    #: 于是「不存在 X」恒假。第一版就是这么红的。
    pflat = "".join("".join(
        ln for ln in ps.splitlines() if not ln.strip().startswith("#")).split())
    check("○ 非空探针：切下来的确实是 _publish 的**代码**（不是被剔空）",
          len(pflat) > 600 and '"risk"' in pflat, f"实际 {len(pflat)} 字符")
    # ★ 判据是「`_publish` 里根本不出现 "low" 这个字面量」：档位怎么翻是
    #   `_risk_payload` 的事，发布这一层一旦自己拼一个档，就是把
    #   「还没算出来」说成「算过了，是低」。
    check("★ 「还没算出来」**不许编**一个「低」（兜底 = "
          "把\"还没算\"说成\"算过了，是低\"）",
          '"low"' not in pflat, f"实际 {len(pflat)} 字符")
    check("★ 下发的键叫 body_id，不叫 track_id（一个名字两个意思 = 迟早漂移）",
          '"body_id"' in pflat and '"track_id":' not in pflat,
          f"实际 {len(pflat)} 字符")

# ─────────────── 9. 引擎 ───────────────

def test_engine():
    print("\n[9] 引擎 —— 节流 / 组装 / 复位")

    eng = B.BehaviorAnalyzer(min_interval=0.5, clock=lambda: 100.0)
    check("第一次一定该跑", eng.due() is True)
    check("tick 之前不推进时间戳（due 只读不写）", eng.due() is True)

    out = eng.tick([body(face=True)], [], [], [], hour=15, now=100.0)
    check("tick 返回 clues / bodies / counts（home=[] 是「真的没人」，要出 alone）",
          out["counts"]["bodies"] == 1 and kinds(out["clues"]) == ["alone", "stranger"],
          f"实际 {out}")
    check("★ tick 里带了「归到人」的那一份（Phase 6b 的两个人：整帧一份、每人一份）",
          kinds((out.get("people") or {}).get(1) or []) == ["stranger"]
          and out["counts"].get("people") == 1, f"实际 {out.get('people')}")
    check("跑过之后 0.2 秒内不该再跑", eng.due(100.2) is False)
    check("过了 min_interval 就该跑", eng.due(100.5) is True)

    out = eng.tick([], [{"group": "hazard", "zh": "火"}], None, [], hour=None, now=101.0)
    check("home=None / hour=None 只是少两条线索，其余照常",
          kinds(out["clues"]) == ["hazard"], f"实际 {kinds(out['clues'])}")

    st = eng.status()
    check("status 报出 tick 数与最近一次的计数",
          st["ticks"] == 2 and st["bodies"] == 0 and st["clues"] == 1, f"实际 {st}")

    eng.reset()
    check("reset 之后最近结果清空、节流重来",
          eng.result() == {} and eng.due(101.0) is True)

    #: 组装顺序固定 —— 每次换一个顺序，读日志的人会以为它们有优先级
    allk = kinds(B.collect(
        [body(face=True, posture="bent", track_id=1), body(track_id=2, hands_up=1)],
        [{"group": "weapon", "zh": "刀"}],
        [], [{"type": "sound_alarm"}], 2, 1_800_000_000.0))
    check("collect 把六路都拼上了",
          allk == ["alone", "bent", "crowd", "night", "raised", "stranger", "weapon"],
          f"实际 {allk}")


def main():
    print("=" * 56)
    print("行为分析 —— 线索翻译层（纯算法，手造输入驱动）")
    print("=" * 56)
    test_objects()
    test_identity()
    test_motion()
    test_assault()
    test_per_person()
    test_action_text()
    test_memory()
    test_hearing()
    test_clock()
    test_static()
    test_wiring()
    test_engine()

    passed = sum(_results)
    total = len(_results)
    print("\n" + "=" * 56)
    if passed == total and all(_results):
        print(f"✅ 全部通过：{passed}/{total}")
        return 0
    print(f"❌ 失败 {total - passed} 项：通过 {passed}/{total}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
