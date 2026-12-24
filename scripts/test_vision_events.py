"""感知事件自写验证（Phase 3）—— 迟滞、去重、节流

**这个脚本是本方案「心脏」的守卫。** 它验的不是"能不能识别出人脸"
（那是 Phase 2 的事），而是**判定逻辑**：什么时候该写事件、什么时候不该。

## 为什么不用真实图片序列

计划里写的是"用可注入的脚本化帧源喂预置图片序列"。实现时改成了
**直接注入检测结果 + 接管时钟**，理由有三：

1. **要验的东西不在模型里。** 迟滞（连续 3 帧才确认）、那三层去重、
   陌生人节流 —— 全是纯逻辑。喂真图反而把这些逻辑埋进了模型精度、
   光照、角度的噪声里，测出来的失败分不清是逻辑错还是识别错。
2. **确定性。** 真图跑出来的相似度每次略有不同，而"连续 3 帧"这种
   断言需要精确可控。合成向量可以精确摆布相似度。
3. **能立刻跑。** 不依赖摄像头、不依赖模型文件、不依赖人脸。

代价是它**不覆盖** analyze() 到 decide() 之间的那段（模型输出格式变了
这个测试不会发现）。那段由 Phase 2 的 test_face.py 覆盖。两者互补。

## 时钟为什么必须接管

离开判定是"12 秒没看到"。真等 12 秒会让测试慢且不稳。这里把
vision 模块里的 time 换成一个可拨动的假时钟，时间推进变成一行代码。
"""

import _console  # noqa: F401  (Windows 控制台 UTF-8)
import sys
import time as real_time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _sandbox  # noqa: E402

_sandbox.use_temp_memory("test_vision_events")  # 不污染真实记忆库

import numpy as np  # noqa: E402

import src.modules.vision as vision_mod  # noqa: E402
from src.memory.store import store  # noqa: E402
from src.modules.vision import vision  # noqa: E402

_results = []


def check(name, cond, detail=""):
    _results.append(bool(cond))
    print(f"  {'✓' if cond else '✗'} {name}")
    if not cond and detail:
        print(f"      {detail}")
    return bool(cond)


def section(title):
    print(f"\n{'─' * 56}\n{title}\n{'─' * 56}")


# ══════════════════════════════════════════════════════════
# 可控时钟
# ══════════════════════════════════════════════════════════

class FakeClock:
    """可拨动的假时钟。只替换 vision 模块看到的 time。"""

    def __init__(self, start=10000.0):
        self.now = start

    def time(self):
        return self.now

    def monotonic(self):
        return self.now

    def sleep(self, dt):
        self.now += dt
        return None

    def advance(self, dt):
        self.now += dt


clock = FakeClock()
_real_time_module = vision_mod.time


def install_clock():
    vision_mod.time = clock


def restore_clock():
    vision_mod.time = _real_time_module


# ══════════════════════════════════════════════════════════
# 造检测结果
# ══════════════════════════════════════════════════════════

def _vec(seed):
    """造一个确定性的单位向量"""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=512).astype("float32")
    return v / np.linalg.norm(v)


def known(name, person_id=1):
    """一张已识别的人脸"""
    return {
        "bbox": [10.0, 10.0, 100.0, 100.0],
        "score": 0.9,
        "name": name,
        "person_id": person_id,
        "fuzzy": False,
        "candidate": name,
        "candidate_score": 0.8,
        "embedding": _vec(hash(name) % 10000),
    }


def unknown(seed, fuzzy=False, candidate=None, score=None):
    """一张未识别的人脸"""
    return {
        "bbox": [200.0, 10.0, 100.0, 100.0],
        "score": 0.9,
        "name": None,
        "person_id": None,
        "fuzzy": fuzzy,
        "candidate": candidate,
        "candidate_score": score,
        "embedding": _vec(seed),
    }


BLACK = np.zeros((480, 640, 3), dtype="uint8")


def feed(detections, frames=1, gap=0.2):
    """连续喂 frames 帧，每帧之间推进 gap 秒

    每帧都调 _decide —— 就是常驻循环里做的事，只是帧是造出来的
    """
    for _ in range(frames):
        vision._decide(detections, BLACK)
        clock.advance(gap)


def count(event_type):
    return len(store.query_events(event_type=event_type, limit=500))


def reset_vision_state():
    """把模块的追踪状态清干净，让每个用例独立"""
    vision._present.clear()
    vision._pending.clear()
    vision._unknown_recent.clear()
    vision._last_unknown_at = None      # 时间下限也要复位，否则用例互相压制
    vision._multi_hits = 0
    vision._multi_active = False
    vision._motion_hits = 0
    vision._motion_active = False
    vision._prev_gray = None


# ══════════════════════════════════════════════════════════
# 结构断言 —— 比行为断言更重要
# ══════════════════════════════════════════════════════════

def test_no_llm_dependency():
    """全程不经 LLM —— 这是核心原则的唯一守卫

    「感知事件自写」的意思是：分类权在模块手里，不在模型手里。
    上一轮的教训是同一个事件会被 LLM 记成 person_detected / 人脸出现 /
    人员检测三种 —— 因为分类本身有歧义，而模型只能猜。

    这条如果破了，整套设计就退化成"让模型猜"，而且**不会报错**，
    只会在记忆里慢慢积累不一致的分类。所以必须自动断言。
    """
    section("1. 结构断言：感知链路上没有 LLM")

    # ── vision 模块本身 ──
    src = Path(vision_mod.__file__).read_text(encoding="utf-8")

    bad_imports = []
    for i, line in enumerate(src.splitlines(), 1):
        s = line.strip()
        if not (s.startswith("import ") or s.startswith("from ")):
            continue
        if "src.agent" in s or "langchain" in s or "langgraph" in s or "llm" in s.lower():
            bad_imports.append((i, s))

    check("vision.py 不 import 任何 LLM/agent 相关模块", not bad_imports,
          "；".join(f"第{i}行: {s}" for i, s in bad_imports))

    # ── 本测试脚本自己 ──
    self_src = Path(__file__).read_text(encoding="utf-8")
    self_bad = [
        (i, l.strip())
        for i, l in enumerate(self_src.splitlines(), 1)
        if (l.strip().startswith("import ") or l.strip().startswith("from "))
        and "src.agent" in l
    ]
    check("本脚本不 import src.agent", not self_bad,
          "；".join(f"第{i}行: {s}" for i, s in self_bad))

    # ── 运行期：确认没有把 agent 模块拉进来 ──
    leaked = [m for m in sys.modules if m.startswith("src.agent")]
    check("运行期 sys.modules 里没有 src.agent", not leaked, str(leaked))


# ══════════════════════════════════════════════════════════
# 迟滞：连续 K 帧才确认
# ══════════════════════════════════════════════════════════

def test_hysteresis_enter():
    """已知的人：连续 3 帧才确认在场，且只写一条到访

    这是"到访日志会被 5fps 的记录刷满"的直接防线。
    """
    section("2. 已知的人进入：迟滞确认 + 只写一条")

    reset_vision_state()
    store.upsert_person("张三")
    before = count("person_visit")

    p = known("张三")
    face = [p]

    # 前 2 帧：不够，不该有记录
    feed(face, frames=2)
    check("连续 2 帧还不写（未达确认帧数 3）",
          count("person_visit") == before,
          f"新增了 {count('person_visit') - before} 条")
    check("张三此刻不在场", "张三" not in vision._present)

    # 第 3 帧：够了
    feed(face, frames=1)
    check("第 3 帧写入 1 条到访",
          count("person_visit") - before == 1,
          f"新增了 {count('person_visit') - before} 条")
    check("张三进入在场集合", "张三" in vision._present)

    # 继续 20 帧：不该再写
    feed(face, frames=20)
    check("之后又 20 帧仍然只有 1 条（帧级去重生效）",
          count("person_visit") - before == 1,
          f"总共 {count('person_visit') - before} 条")

    check("who_is_home 里有张三",
          "张三" in [x["name"] for x in store.who_is_home()],
          str(store.who_is_home()))


def test_hysteresis_leave():
    """离开：消失超过阈值才结束，且期间不误判"""
    section("3. 已知的人离开：超时才结束")

    reset_vision_state()
    store.upsert_person("李四")
    p = known("李四")
    feed([p], frames=3)
    check("李四在场", "李四" in vision._present)

    # 消失但没到超时：应还在场
    leave = float(vision._cfg["leave_seconds"])
    feed([], frames=3, gap=1.0)      # 3 秒
    check(f"消失 3 秒（未到 {leave:.0f} 秒）仍算在场",
          "李四" in vision._present,
          f"已经在 {clock.now} 被判离开")

    # 超过超时
    feed([], frames=int(leave) + 2, gap=1.0)
    check("超过阈值后离开判定生效", "李四" not in vision._present,
          f"仍在场集合里")

    home = [x["name"] for x in store.who_is_home()]
    check("who_is_home 不再包含李四", "李四" not in home, str(home))

    # 记录应已闭合（有 end_time）
    rows = store.query_events(event_type="person_visit", limit=50)
    row = next((r for r in rows if r.get("subject") == "李四"), None)
    check("那条到访记录有 end_time（会话已闭合）",
          row is not None and row.get("end_time") is not None,
          f"end_time = {row.get('end_time') if row else '无记录'}")


# ══════════════════════════════════════════════════════════
# 陌生人节流
# ══════════════════════════════════════════════════════════

def test_unknown_throttle():
    """陌生人：聚类 + 时间下限，两层都要

    只用聚类，同一个人换角度会掉破阈值被当成新人；
    只用时间冷却，同时来两个陌生人会漏记一个。
    """
    section("4. 陌生人节流（聚类）")

    reset_vision_state()
    before = count("person_unknown")

    # ── 同一个陌生人连续 10 帧 → 恰好 1 条 ──
    u = unknown(seed=777)
    feed([u], frames=10)
    check("同一个陌生人 10 帧只写 1 条", count("person_unknown") - before == 1,
          f"写了 {count('person_unknown') - before} 条")

    # ── 同一个人换角度（向量加噪但仍是同一张脸）→ 仍不该新增 ──
    # 相似度保持在阈值之上，模拟"同一个人换了个角度"
    base = u["embedding"]
    rng = np.random.default_rng(1)
    tilted = base + rng.normal(scale=0.02, size=512).astype("float32")
    tilted = tilted / np.linalg.norm(tilted)
    u2 = unknown(seed=0)
    u2["embedding"] = tilted
    feed([u2], frames=10)
    check("同一个人换角度，仍不新增（聚类生效）",
          count("person_unknown") - before == 1,
          f"变成了 {count('person_unknown') - before} 条")

    check("节流表里只有 1 个陌生面孔", len(vision._unknown_recent) == 1,
          f"实际 {len(vision._unknown_recent)}")


def test_unknown_time_floor():
    """时间下限 —— 聚类失手时的兜底

    ## 这条是实测撞出来的，不是想出来的

    聚类是**启发式**，它会失手：一个人在镜头前侧个脸、走远一点、
    换个朝向，512 维向量的余弦相似度就可能掉破 0.30，于是被当成
    "又一个新面孔"。实测里一个人在镜头前待了 30 秒，记了 5 条
    person_unknown —— 而冷却时间是 300 秒。

    原因就是时间冷却当时只用来**清理过期条目**，不是一道闸门：
    聚类说不匹配，就立刻写。所以聚类一失手，冷却形同虚设。

    修法：时间下限做闸门，聚类做细化。记录频率有硬上限，
    同时来多个陌生人也不会被丢掉（晚一点记，但会记）。
    """
    section("5. 陌生人节流（时间下限，聚类失手时兜底）")

    reset_vision_state()
    before = count("person_unknown")

    cooldown = float(vision._cfg["unknown_cooldown_seconds"])

    # ── 模拟"同一个人，但相似度掉破阈值"──
    # 池子里已有 seed=777。下面每帧换一个与它几乎正交的向量，
    # 聚类会认为每帧都是新面孔 —— 正是刷屏的触发条件
    for seed in (101, 202, 303, 404, 505):
        feed([unknown(seed=seed)], frames=3)

    check("聚类连续失手 5 次，仍然只写 1 条（这就是时间下限的作用）",
          count("person_unknown") - before == 1,
          f"写了 {count('person_unknown') - before} 条 —— 修之前这里会是 6 条")

    check("但那些面孔并没有被丢掉，都在池子里等着",
          len(vision._unknown_recent) >= 5,
          f"池子里只有 {len(vision._unknown_recent)} 个 —— "
          f"丢掉了就意味着他们永远不会被记录")

    check("记下的那一条之外，其余都标为未记录",
          sum(1 for u in vision._unknown_recent if u["logged"]) == 1,
          f"实际 {sum(1 for u in vision._unknown_recent if u['logged'])} 个已记录")

    # ── 冷却过去，人还在 → 补记一条 ──
    still_here = unknown(seed=505)      # 还在池子里的某一个
    clock.advance(cooldown + 1)
    before2 = count("person_unknown")
    feed([still_here], frames=2)

    check("冷却过去后人还在，补记一条（不会因为'之前压住了'就永远不记）",
          count("person_unknown") - before2 == 1,
          f"实际新增 {count('person_unknown') - before2} 条")

    # ── 冷却期内再来新人 → 仍然压住 ──
    before3 = count("person_unknown")
    for seed in (606, 707, 808):
        feed([unknown(seed=seed)], frames=3)
    check("冷却期内再来的新面孔照样压住（硬上限生效）",
          count("person_unknown") - before3 == 0,
          f"又写了 {count('person_unknown') - before3} 条")


def test_unknown_fuzzy_band():
    """模糊带：不确定的情况要在记忆里可见，而不是被四舍五入成自信答案

    危险的失败是**误接受** —— 把陌生人静默记成家人，然后触发一条规则。
    误拒绝只是显示"陌生人"，可见可恢复。
    """
    section("6. 模糊带（相似度落在 0.30-0.45）")

    reset_vision_state()
    before = count("person_unknown")

    f = unknown(seed=1234, fuzzy=True, candidate="王五", score=0.38)
    feed([f], frames=3)

    check("模糊带的人仍记为 unknown（不是 accepted）",
          count("person_unknown") - before == 1,
          f"新增 {count('person_unknown') - before} 条")

    rows = store.query_events(event_type="person_unknown", limit=20)
    row = next((r for r in rows if r.get("extra")), None)
    check("事件里带上了最接近的候选（事后可分辨是漏识别还是真来了新人）",
          row is not None and "王五" in str(row.get("extra")),
          f"extra = {row.get('extra') if row else '无'}")


# ══════════════════════════════════════════════════════════
# 多人 / 停止收尾
# ══════════════════════════════════════════════════════════

def test_multiple_people():
    section("7. 同帧多人")

    reset_vision_state()
    before = count("person_multiple")

    a, b = known("甲", 1), known("乙", 2)
    feed([a, b], frames=3)
    check("同帧 2 张脸写 1 条 person_multiple",
          count("person_multiple") - before == 1,
          f"写了 {count('person_multiple') - before} 条")

    feed([a, b], frames=10)
    check("持续多人不重复写", count("person_multiple") - before == 1,
          f"变成了 {count('person_multiple') - before} 条")

    # 回到单人，再回到多人 → 应该再写一条（新的一集）
    feed([a], frames=2)
    feed([a, b], frames=3)
    check("回到单人再变多人，算新的一集",
          count("person_multiple") - before == 2,
          f"实际 {count('person_multiple') - before} 条")


def test_stop_finalizes():
    """停止时必须收尾在场记录

    不做的话，每次正常重启都凭空造一批"中断的到访记录" ——
    而且会一直累积，因为没人会去清理它们。这是可测的具体要求。
    """
    section("8. 停止时收尾在场记录")

    reset_vision_state()
    store.upsert_person("赵六")
    feed([known("赵六")], frames=3)
    check("赵六在场", "赵六" in vision._present)

    vision._finalize_presence()

    check("收尾后在场集合清空", len(vision._present) == 0,
          str(vision._present))
    home = [x["name"] for x in store.who_is_home()]
    check("who_is_home 清空（没有留下悬空的到访）", "赵六" not in home, str(home))

    rows = store.query_events(event_type="person_visit", limit=50)
    row = next((r for r in rows if r.get("subject") == "赵六"), None)
    check("赵六的到访记录已闭合",
          row is not None and row.get("end_time") is not None,
          f"end_time = {row.get('end_time') if row else '无记录'}")


# ══════════════════════════════════════════════════════════
# 发布路径 —— 按**身体轨迹**发布，不是按人脸（视觉增强 B 段）
# ══════════════════════════════════════════════════════════

def body(track_id, bbox, head=None, **kw):
    """造一条身体轨迹快照（`bodies.py` 输出 + `vision._assess_risk` 补的字段）"""
    b = {"track_id": track_id, "bbox": list(bbox),
         "center": (bbox[0] + bbox[2] / 2.0, bbox[1] + bbox[3] / 2.0),
         "h": float(bbox[3]), "speed": None, "person_id": None, "face": False,
         "posture": None, "hands_up": None, "head": head}
    b.update(kw)
    return b


def publish_with(bodies, detections, seq=7):
    """把 `_behavior.result()` 换成这一份身体框，然后跑一次 `_publish`。"""
    old = vision._behavior.result
    vision._behavior.result = lambda: {"bodies": bodies}
    try:
        vision._publish(detections, BLACK, seq)
    finally:
        vision._behavior.result = old
    return vision.latest_people()


def test_publish_people():
    section("发布路径：按身体轨迹发（转身也有框、有名字）")

    from src.vision import behavior as B
    from src.vision import risk as R

    store.upsert_person("发布路径甲")
    pid = {p["name"]: p["id"] for p in store.list_people()}["发布路径甲"]

    #: 左边那个人：脸看不见了（转过身去），身份只剩身体轨迹上那份绑定。
    #: 右边那个人：这一帧脸上有脸，但没认出来（陌生人）。
    turned = body(11, (100, 50, 120, 300), head=[120.0, 60.0, 80.0, 80.0],
                  person_id=pid, posture="bent")
    stranger = body(22, (400, 60, 120, 300), head=[420.0, 70.0, 80.0, 80.0],
                    face=True, hands_up=2)
    face = {"bbox": [430.0, 70.0, 90.0, 90.0], "score": 0.9, "name": None,
            "person_id": None, "fuzzy": True, "candidate": "发布路径甲",
            "candidate_score": 0.5, "embedding": None}

    vision._person_levels = {}
    out = publish_with([turned, stranger], [face])
    got = out["people"]
    check("★ 两条身体轨迹各发一项（没脸的也在 —— 旧写法只发人脸框）",
          [d["body_id"] for d in got] == [11, 22], f"实际 {got}")
    check("★ 转身那个名字**还在**（从身体轨迹的绑定翻出来，不是从这一帧的脸）",
          got[0]["name"] == "发布路径甲", f"实际 {got[0]}")
    check("★ 头框走姿态推的那一级（脸看不见，框还在头上）",
          got[0]["head"] == [round(120 / 640, 4), round(60 / 480, 4),
                             round(80 / 640, 4), round(80 / 480, 4)],
          f"实际 {got[0]['head']}")
    check("动作那一行来自同一条轨迹的姿态",
          got[0]["act"] == B.BENT_POSTURES["bent"], f"实际 {got[0]['act']!r}")
    check("有脸那一项用**人脸框**（比姿态准），并带上模糊带候选",
          got[1]["head"] == [round(430 / 640, 4), round(70 / 480, 4),
                             round(90 / 640, 4), round(90 / 480, 4)]
          and got[1]["fuzzy"] is True and got[1]["candidate"] == "发布路径甲"
          and got[1]["name"] is None,
          f"实际 {got[1]}")
    check("举手的措辞与线索同源（不在发布这一层另写一句）",
          got[1]["act"] == B._raised_clue(2)["detail"], f"实际 {got[1]['act']!r}")

    # 「此刻的表情」（用户 2026-09-14 拍板接上）。它和 `act` 走**同一条规矩**：
    # 值来自身体轨迹那一份，**取不到就是空串** —— 前端那一行不出现
    # （用户原话：「信息框那里若有数据采集不到就不显示对应信息」）。
    check("○ 非空探针：这一轮两条轨迹都没挂表情（下面两条不是恒真）",
          all(d["emo"] == "" for d in got), f"实际 {[d['emo'] for d in got]}")
    turned["emo"] = "高兴"
    got = publish_with([turned, stranger], [face])["people"]
    check("★ 表情跟着身体轨迹发出来（这个键后端真的发）",
          got[0]["emo"] == "高兴", f"实际 {got[0]['emo']!r}")
    check("○ 另一条仍是空串（不是把一个人的表情发给所有人）",
          got[1]["emo"] == "", f"实际 {got[1]['emo']!r}")
    turned.pop("emo", None)
    got = publish_with([turned, stranger], [face])["people"]

    # ★ 「还没算出来」不许编：`_person_levels` 里没有他 = 整个键不出现，
    #   而不是 {"level": "low"}。人刚出现的那 250ms 就是这个状态。
    check("○ 非空探针：这一轮 `_person_levels` 确实是空的（下面那条不是恒真）",
          vision._person_levels == {}, f"实际 {vision._person_levels}")
    check("★ 没算过的人**没有 risk 键**（不编一个「低」出来）",
          all("risk" not in d for d in got), f"实际 {got}")

    # ★ 三档都发：低是常态，过滤掉 = 每个人的框上永远是空的。
    vision._person_levels = {11: R.assess([]),
                             22: R.assess([{"kind": "hazard"}])}
    got = publish_with([turned, stranger], [face])["people"]
    check("★ 安静站着的人也有等级，而且是「低」（Phase 6b 的「低不上屏」"
          "是 2026-09-14 有意翻掉的）",
          got[0].get("risk", {}).get("level") == "low"
          and got[0]["risk"]["zh"] == R.LEVEL_ZH["low"], f"实际 {got[0].get('risk')}")
    check("○ 非空探针：同一轮里另一个人的等级不是「低」（不是全都低）",
          got[1].get("risk", {}).get("level") != "low", f"实际 {got[1].get('risk')}")
    check("「低」那一份没有线索可写（why 是空串，前端那一截自然不出现）",
          got[0]["risk"].get("why") == "", f"实际 {got[0]['risk']!r}")
    check("线索那一截来自权重最大的那条（措辞只有 risk.CLUES 那一份）",
          got[1]["risk"]["why"] == R.CLUES["hazard"]["short"],
          f"实际 {got[1]['risk']!r}")

    # ★ 发布这一层不发内部数字（同一个先例：heardWho）
    check("★ 不发 score / 权重（界面上不摆内部数字）",
          all(k not in got[1]["risk"] for k in ("score", "weight", "evidence")),
          f"实际 {got[1]['risk']!r}")
    vision._person_levels = {}


def test_attach_emotions():
    section("表情：挂到身体上（判不了就不挂）")

    from src.vision import emotion as E

    class Stub:
        """假推理器 —— **不碰 ONNX**（这个脚本的立身之本：不依赖模型文件）。

        ★ 它同时是**非空探针**：`calls` 涨了就说明真走到"该推理"那一步了。
          否则「判不了就不挂」那两条在"压根没接上"时也会全绿。
        """
        def __init__(self, label="happiness"):
            self.label, self.calls = label, 0

        def probs(self, patch):
            self.calls += 1
            return [1.0 if E.LABELS[i] == self.label else 0.0
                    for i in range(len(E.LABELS))]

    old = vision._emo_cls
    stub = Stub()
    vision._emo_cls = stub

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    bs = [body(31, (100, 50, 120, 300)), body(32, (400, 50, 120, 300))]
    big = {"bbox": [110.0, 60.0, 200.0, 200.0]}      # 200/640 = 0.31 > 0.06
    small = {"bbox": [410.0, 60.0, 20.0, 20.0]}      # 20/640 = 0.031 → 脸太小
    front = [{"facing": "front"}, {"facing": "front"}]

    try:
        vision._attach_emotions(bs, front, [big, small], frame)
        check("★ 判得了的脸挂上**中文**短语（词表只有 `emotion.LABELS_ZH` 一份）",
              bs[0].get("emo") == E.LABELS_ZH["happiness"],
              f"实际 {bs[0].get('emo')!r}")
        check("★ 判不了的**不挂**（脸太小 —— 用户原话「采集不到就不显示」）",
              "emo" not in bs[1], f"实际 {bs[1].get('emo')!r}")
        check("○ 非空探针：上面两条不是恒真 —— 推理真被调了，且只调了该调的那次",
              stub.calls == 1, f"实际调用 {stub.calls} 次")

        # 背对：`can_judge()` 的另一条判据（人背过去时脸上五个点全取不到）
        bs[0].pop("emo")
        vision._attach_emotions(bs, [{"facing": "back"}, {"facing": "front"}],
                                [big, small], frame)
        check("★ 背对着的脸也不挂（不是正脸）", "emo" not in bs[0],
              f"实际 {bs[0].get('emo')!r}")

        # 脸配不到身体：安静跳过，不许抛异常、更不许挂到别人头上
        vision._attach_emotions(bs, front,
                                [{"bbox": [900.0, 60.0, 200.0, 200.0]}], frame)
        check("脸配不到身体时安静跳过（不崩、也不挂在别人头上）",
              all("emo" not in b for b in bs), f"实际 {bs}")

        # 同一副身体只认第一张脸（两张脸都落在 body 31 上）
        vision._attach_emotions(bs, front,
                                [big, {"bbox": [115.0, 65.0, 200.0, 200.0]}],
                                frame)
        check("★ 同一副身体只认第一张脸（第二张不覆盖）",
              bs[0].get("emo") == E.LABELS_ZH["happiness"] and stub.calls == 2,
              f"实际 {bs[0].get('emo')!r}，调用 {stub.calls} 次")
    finally:
        vision._emo_cls = old


def main():
    print("感知事件自写验证（Phase 3）")
    print("=" * 56)
    print("本脚本不依赖摄像头、模型和人脸 —— 注入检测结果 + 接管时钟")

    install_clock()
    try:
        test_no_llm_dependency()
        test_hysteresis_enter()
        test_hysteresis_leave()
        test_unknown_throttle()
        test_unknown_time_floor()
        test_unknown_fuzzy_band()
        test_multiple_people()
        test_stop_finalizes()
        test_publish_people()
        test_attach_emotions()
    finally:
        restore_clock()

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
