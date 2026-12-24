"""行为分析 —— 把「这一 tick 看到了什么」翻译成风险引擎的线索

纯算法层：不碰库、不碰配置、不碰设备、不碰线程、**不写数据库、不发声**。
和 `risk.py` 同一个形状：① 模块级纯函数（手造输入就能驱动）；② 一个薄薄的
引擎类，只保管节流状态与最近一次的结果。

## 为什么单独一个文件，而不是写在 `src/modules/vision.py` 的 `_loop` 里

`group == "weapon" → weapon 线索`、`有脸但没有身份 → stranger` 这类映射，
正是「同一份东西写两遍就会漂移」的重灾区。判据一旦散进常驻循环，
要验它就只能起摄像头、拉个人站到镜头前 —— 那不叫测试，那叫碰运气。
放这里之后 `scripts/test_behavior.py` 可以直接喂一个手造的 body 列表。

## 外部世界的东西一律由参数传进来

谁在家（`store.who_is_home`）、最近有没有响声（`store.query_events`）、
现在几点（`time.localtime`）—— **本文件一个都不去读**，全部由调用方查询后
传进来。于是「深夜 + 家里没人 + 一声尖叫」这种组合能在测试里被摆出来，
不必真的等到凌晨三点。同 `risk.py` 的 `now` 参数。

## 两份线索：**整帧的**（`collect`）和**归到人身上的**（`person_clues`）

同一个 tick 出两份，判据全都只有一份实现：

- `collect()` → 整帧的线索，喂全局风险引擎（顶部横幅 / 态势面板）
- `person_clues()` → 每个人头上那份（头框上的等级，Phase 6b）

两者**不是包含关系**：`alone` / `night` / `crowd` / 听觉那三种只属于前者
（环境不是某个人的属性），而「谁在快速移动」这类动作线索两边都要。
`_assault_pair()` 与那几个 `_*_clue()` 措辞函数就是为这件事抽出来的。

## 这张表故意**不**映射的东西（都是缺口，如实留着）

- `posture == "lying"`（躺）**不映射成任何线索** —— `risk.CLUES` 里没有它的
  位置。挂到「弯腰」名下就是界面在说假话：一个人躺在地上和一个人弯腰，
  是两件不同的事。
- `emotion.py` 的表情**不进这张表**（2026-09-14 起它已经上屏了 —— 用户拍板
  「准不准不管」，头框上多一行字）。**上屏 ≠ 进风险**：这张表里没有它的权重，
  所以表情**一个字节都不影响等级**。理由是它**证明不了自己判得动**
  （实测六张非人脸输入全判 `neutral` 且自信），拿这种数去加权 = 让噪声决定
  谁"有暴力倾向"。用户要的是"看得见"，不是"算进去"。
- `head_down` / `facing` / `hands_above_head` 不单独成线索：低头看手机和
  低头蓄力在单帧上分不开，分开它们需要的是时间而不是又一个阈值。

## 速度一律用「身位/秒」

`speed / h`，`h` 是这一帧这条轨迹的**身体框高**。绝不写 px/s —— 单目测不出
真实速度，画面里一个远处的快走和一个近处的慢走，px/s 能差三倍。
`h < MIN_BODY_H` 时返回 None 是**除法保护**（框太小，除出来的数没有意义），
不是阈值 —— 真阈值只有两个：`SPEED_RUSH` / `SPEED_ASSAULT`。
"""

from datetime import datetime
from math import hypot

from src.vision import risk

#: 两次 tick 之间至少隔多久。一个 tick 约 41ms（识物中位 24.6ms@1280×720
#: + 姿态 16.5ms），而线索窗口是 8 秒 —— 秒级几条判据就够，
#: 没必要每帧都付这 41ms。
#: ★ **2026-09-14 从 0.5 提到 0.25（用户拍板）**：上屏的头框要跟着人动，
#:   而头框是**姿态**算出来的（`pose.head_box()`）—— 5fps 的头框跟 10Hz 的
#:   人脸框摆在一起，人一走动就能看出"框在跳"。抬到 4fps 后单 tick 的代价
#:   不变（41ms 不是 200ms），只是**每秒付两次变四次**，主循环仍远没到 200ms
#:   那条警戒线（真机数字见 `scripts/diag_behavior.py`，不许手写）。
MIN_INTERVAL = 0.25

#: 身体框高低于这个像素数就不算「身位/秒」。**除法保护，不是阈值**。
MIN_BODY_H = 1.0

#: 画面相对速度阈值，单位是**身位/秒**。
SPEED_RUSH = 1.2
SPEED_ASSAULT = 0.8

#: 两人中心距 ≤ 平均身高 × 这个数，才算「靠近」。
CLOSE_RATIO = 1.5

#: 一件物品**归到某个人头上**的最大距离，单位**身位**（中心距 ÷ 身体框高）。
#: 手定的先验，与 `CLOSE_RATIO` 同量级 —— 一个人伸直手臂够到的范围大约就是
#: 一身位上下。**没有真机标定过**，`diag_behavior.py` 只给观测分布、给不出这个数。
NEAR_RATIO = 1.5

#: 响声线索的窗口。★ **不许抄一份 8.0** —— 风险窗口是「最近这几秒里同时
#: 出现过什么」，两个窗口不一样的话，「尖叫 + 陌生人」这种组合的存活时间
#: 就取决于你读的是哪一半。
SOUND_WINDOW = risk.WINDOW_SECONDS

#: 听觉模块的事件分类 → 线索名。★ 键必须真的在 `store.EVENT_TYPES` 里
#: （`test_behavior.py` 钉着这条）—— 分类改名而这里不动，表现是
#: **听觉那一路的线索从此静默消失，等级再也升不上去，且没有任何报错**。
SOUND_EVENTS = {
    "sound_scream": "scream",
    "sound_glass": "glass",
    "sound_alarm": "alarm",
}

#: 弯腰 / 下蹲的界面措辞。
BENT_POSTURES = {"bent": "弯腰", "crouch": "下蹲"}


def clue(kind, detail=""):
    """造一条线索。`zh` / `source` 现查 `risk.CLUES` —— 文案只有那一份。

    ★ `kind` 拼错的话，`risk.evidence_of()` 会**静默丢掉**它（那一层故意不
      报错，因为权重表是唯一权威）。所以造线索这边必须保证只用表里有的
      kind，那条由 `test_behavior.py` 的静态断言守着。
    """
    base = risk.CLUES.get(kind) or {}
    return {
        "kind": kind,
        "detail": detail,
        "zh": base.get("zh", ""),
        "source": base.get("src", ""),
    }


# ─────────────── 物品 ───────────────

def object_clues(objects):
    """识物结果 → `hazard` / `weapon` 线索。

    ★ 每类只取**第一条命中的**：`objects.clean()` 已经按面积从大到小排过，
      所以第一条就是最靠前、最显眼的那一件。一次画面里出现三把刀，
      不构成三倍风险（`risk.evidence_of()` 那边同样按来源取最大）。
    """
    out = []
    for group, kind in (("hazard", "hazard"), ("weapon", "weapon")):
        for d in objects or ():
            if d.get("group") == group:
                out.append(clue(kind, str(d.get("zh") or d.get("en") or "")))
                break
    return out


# ─────────────── 身份 ───────────────

def identity_clues(bodies):
    """身体轨迹 → `stranger` / `crowd`。

    ★ `stranger` 的判据是 **`face=True` 且没有身份**，不是「没有身份」。
      `bodies.py` 里 `face=True` 的意思是**那条轨迹脸上是有脸的，只是没认出来**
      —— 这才是「未登记的人」。只看 `person_id is None` 的话，
      **一个已经登记的人转过身去，身份还在（这是硬规格），但 tracker 新起的
      轨迹在脸转回来之前 person_id 也是 None**，于是一次回头就会被报成陌生人。
    """
    bodies = list(bodies or ())
    out = []
    if any(b.get("face") and not b.get("person_id") for b in bodies):
        out.append(clue("stranger"))
    if len(bodies) >= 2:
        out.append(clue("crowd", f"{len(bodies)} 个人"))
    return out


# ─────────────── 运动 / 姿态 ───────────────

def body_speed(body):
    """这条轨迹的画面相对速度，单位**身位/秒**；量不出来返回 None。"""
    h = body.get("h")
    s = body.get("speed")
    if h is None or s is None:
        return None
    h = float(h)
    if h < MIN_BODY_H:
        return None
    return float(s) / h


def _assault_pair(bodies, speeds):
    """两人靠近 + 其中一人举着手且在快速移动 → `(i, j, clue)`；否则 None。

    ★ 三个条件缺一不可。「靠近」单独成立只是两个人站得近（排队、递东西），
      「举手」单独成立只是挥手，两者合起来而没有速度，是**静止的面对面对峙**
      —— 那也是画面里最常见的一种，不能算。

    ★ 返回**下标对**而不是一条线索：全局线索只要那一句话，而按人归因
      （`person_clues`）要把它记到**这一对**两个人头上。判据只有这一处，
      两边不可能各说各的。
    """
    for i in range(len(bodies)):
        for j in range(i + 1, len(bodies)):
            bi, bj = bodies[i], bodies[j]
            hi = float(bi.get("h") or 0.0)
            hj = float(bj.get("h") or 0.0)
            if hi < MIN_BODY_H or hj < MIN_BODY_H:
                continue
            ci, cj = bi.get("center"), bj.get("center")
            if not ci or not cj:
                continue
            d = hypot(float(ci[0]) - float(cj[0]), float(ci[1]) - float(cj[1]))
            h_avg = (hi + hj) / 2.0
            if d > h_avg * CLOSE_RATIO:
                continue
            for k in (i, j):
                if bodies[k].get("hands_up") and (speeds[k] or 0.0) >= SPEED_ASSAULT:
                    return (i, j, clue("assault",
                                       f"两人相距 {d / h_avg:.1f} 身位，其中一人挥手"))
    return None


def _rush_clue(per_second):
    """★ `detail` 的措辞只有这一份 —— 全局线索和按人归因共用，
      免得同一条线索在两处写成两句不一样的话。"""
    return clue("rush", f"移动速度 {per_second:.1f} 身位/秒")


def _raised_clue(count):
    return clue("raised", f"举起 {count} 只手" if count > 1 else "举起一只手")


def _bent_clue(postures):
    """`postures` 是中文措辞的可迭代 —— 几个人的合起来用「、」连。"""
    return clue("bent", "、".join(sorted(set(postures))))


def motion_clues(bodies):
    """身体轨迹 → `rush` / `raised` / `bent` / `assault`。

    ★ `lying` 走到这里会被**丢掉**（`BENT_POSTURES` 里没有它）。这是有意的，
      见文件头「故意不映射的东西」。
    """
    bodies = list(bodies or ())
    speeds = [body_speed(b) for b in bodies]
    out = []

    fast = [s for s in speeds if s is not None and s >= SPEED_RUSH]
    if fast:
        out.append(_rush_clue(max(fast)))

    ups = [int(b.get("hands_up") or 0) for b in bodies]
    if any(ups):
        out.append(_raised_clue(max(ups)))

    bent = [BENT_POSTURES[b["posture"]] for b in bodies
            if b.get("posture") in BENT_POSTURES]
    if bent:
        out.append(_bent_clue(bent))

    a = _assault_pair(bodies, speeds)
    if a:
        out.append(a[2])
    return out


# ─────────────── 当下动作（头框上那一行）───────────────

def action_text(body):
    """这条身体轨迹**此刻**在做什么 → 中文短语；看不出来返回 None。

    ★ 与 `person_clues()` 是**两件事**，别混：
      - `person_clues()` 是**8 秒窗口**里的线索，用来算等级 —— 人站起来之后
        窗口里的「弯腰」还会留几秒，那是对的（等级要粘）。
      - 这里是**现在这一帧**的动作，给人看的。拿窗口当"现在在做什么"，
        就是把过期信息当现状说。

    ★ 措辞**复用** `BENT_POSTURES` 与 `_raised_clue()` 那一份 —— 同一个动作
      在头框上和在线索里写成两句不一样的话，是这个项目栽过最多的一类。
    ★ `lying` 不在 `BENT_POSTURES` 里，所以它这里也是 None（与 `motion_clues()`
      同一条：不映射，见文件头「故意不映射的东西」）。
    """
    parts = []
    n = int((body or {}).get("hands_up") or 0)
    if n:
        parts.append(_raised_clue(n)["detail"])
    p = (body or {}).get("posture")
    if p in BENT_POSTURES:
        parts.append(BENT_POSTURES[p])
    return "、".join(parts) if parts else None


# ─────────────── 按人归因（Phase 6b）───────────────

def nearest_body(bodies, point, near_ratio=NEAR_RATIO):
    """`point` 最靠近哪条身体轨迹（距离按**身位**算）。

    Returns:
        `(下标, 距离/身位)`；最近的那条超过 `near_ratio` 身位、或者没有一条
        能量出高度，就返回 None。

    ★ 半径上限不是可选项。没有它的话，画面里只有一个人时，屋子另一头桌上
      的一把刀会被归到**他**头上 —— 界面上就成了一句假话，而且看起来
      完全正常（数字在合理范围，只是不属于他）。
    """
    best = None
    for i, b in enumerate(bodies or ()):
        h = float(b.get("h") or 0.0)
        c = b.get("center")
        if h < MIN_BODY_H or not c:
            continue
        d = hypot(float(c[0]) - float(point[0]),
                  float(c[1]) - float(point[1])) / h
        if d > near_ratio:
            continue
        if best is None or d < best[1]:
            best = (i, d)
    return best


def person_object_clues(bodies, objects):
    """识物 → 归给**最近的人**。返回 `{track_id: [clue, ...]}`。

    每类（`hazard` / `weapon`）只取**第一条命中的**，与 `object_clues()`
    同一个判据（`objects.clean()` 已按面积从大到小排过）。

    ★ 单帧分不出「拿在手里」和「就放在旁边」，所以措辞只说**身边**，
      不说「持有」—— 说「持有」是在替画面下一个它给不出的结论。
    """
    bodies = list(bodies or ())
    out = {}
    for group, kind in (("hazard", "hazard"), ("weapon", "weapon")):
        for d in objects or ():
            if d.get("group") != group:
                continue
            box = list(d.get("bbox") or ())
            if len(box) >= 4:
                near = nearest_body(
                    bodies, (box[0] + box[2] / 2.0, box[1] + box[3] / 2.0))
                if near is not None:
                    tid = bodies[near[0]].get("track_id")
                    zh = str(d.get("zh") or d.get("en") or "")
                    if tid is not None:
                        out.setdefault(tid, []).append(
                            clue(kind, f"身边 {near[1]:.1f} 身位有{zh}"))
            break          # 每类只看第一条命中的那件
    return out


def person_clues(bodies, objects):
    """把这一 tick 的线索**归到每个人头上** —— 头框上那个等级（Phase 6b）。

    归法只有两种，因为线索本身就分两类：

    - **动作类天生带归属。** 速度、举手、姿态都是**某条身体轨迹自己**的属性，
      没有第二种解释。`assault` 是**两个人一起**才成立的，所以那一对
      **两个人都记上** —— 画面里是两个人贴在一起挥手，只标其中一个，
      等于说另一个人没参与。
    - **物品类按几何归给最近的人**，且有半径上限（见 `nearest_body`）。

    ★ 这里**故意不产生** `alone` / `night` / `crowd` / 听觉那三种线索 ——
      它们说的是**整帧 / 整个环境**。「现在是深夜」不是某一个人的属性，
      把它记到画面里那个人头上，就是拿环境去指控一个人。
    ★ 表情（`emotion`）**不进这张表** —— 它只在头框上多一行字，见文件头。

    Returns:
        `{track_id: [clue, ...]}` —— **只含至少有一条线索的人**。
        ★ 这里只回答"有哪些线索"，**不回答"那个人是几级"** —— 「低」由
          `risk.PersonRisk` 给（`alive` 里每个人都有一份，没线索就是
          `assess([])`）。B 段把这条界线翻过一次：「每个人框上永远是空的」
          正是因为当时后端把「低」吃掉了，前端分不清"这个人没事"和
          "这个人还没算出来"。
    """
    bodies = list(bodies or ())
    speeds = [body_speed(b) for b in bodies]
    out = {}

    def add(tid, c):
        if tid is not None:
            out.setdefault(tid, []).append(c)

    for b, s in zip(bodies, speeds):
        tid = b.get("track_id")
        if s is not None and s >= SPEED_RUSH:
            add(tid, _rush_clue(s))
        n = int(b.get("hands_up") or 0)
        if n:
            add(tid, _raised_clue(n))
        if b.get("posture") in BENT_POSTURES:
            add(tid, _bent_clue([BENT_POSTURES[b["posture"]]]))
        # ★ 与 `identity_clues()` 同一条判据：有脸但没认出来才是陌生人
        if b.get("face") and not b.get("person_id"):
            add(tid, clue("stranger"))

    pair = _assault_pair(bodies, speeds)
    if pair:
        for k in (pair[0], pair[1]):
            # 复制一份：两个人各拿各的，别共用同一个 dict —— 共用的东西
            # 一旦有人原地改，改的是两个人的线索，而且看不出是谁改的
            add(bodies[k].get("track_id"), dict(pair[2]))

    for tid, cs in person_object_clues(bodies, objects).items():
        out.setdefault(tid, []).extend(cs)
    return out


# ─────────────── 记忆 / 听觉 / 时钟 ───────────────

def memory_clues(home):
    """`store.who_is_home()` 的结果 → `alone`。

    ★ `home is None`（**没查成**）不生成线索。查数据库失败和「家里确实没人」
      是两件完全不同的事，把前者当成后者，等于每次数据库抖一下就说
      「此刻家里没有登记在册的人」。
    """
    if home is None:
        return []
    if not home:
        return [clue("alone")]
    return []


def _epoch(iso):
    """ISO 时间戳 → Unix 秒；解析不了返回 None。

    `store` 写的是 `datetime.now().isoformat()`（**本地时区的裸时间**），
    和 `time.time()` 同一个基准，`fromisoformat` 后再 `timestamp()` 就对得上。
    """
    if not iso:
        return None
    try:
        return datetime.fromisoformat(str(iso)).timestamp()
    except (ValueError, TypeError):
        return None


def hearing_clues(events, now, window=SOUND_WINDOW):
    """听觉事件 → `scream` / `glass` / `alarm`。

    ★ `store.query_events()` 的 `minutes` 最小是整数 1，**没有秒级入口**，
      所以这里必须按 ISO 时间戳**再过滤一次**到秒级窗口。只信 1 分钟那道
      粗筛的话，一声 50 秒前的尖叫会一直挂在线索窗口里，
      而 `describe()` 会说「刚刚」—— 界面在说假话。
    ★ 返回的键是 **`type`** 不是 `event_type`（`_row_to_event` 的约定；
      这条已经栽过一次，「事件分类永远是 null」而界面上看不出来）。
    """
    out = []
    seen = set()
    for e in events or ():
        kind = SOUND_EVENTS.get(str(e.get("type") or ""))
        if kind is None or kind in seen:
            continue
        at = _epoch(e.get("timestamp"))
        if at is None or not (0.0 <= now - at <= float(window)):
            continue
        seen.add(kind)
        out.append(clue(kind, f"{now - at:.0f} 秒前"))
    return out


def clock_clues(hour):
    """本地小时 → `night`。`hour is None` 不生成线索（不知道就别猜）。"""
    if hour is None:
        return []
    return [clue("night")] if risk.is_night(hour) else []


def collect(bodies, objects, home, events, hour, now, window=SOUND_WINDOW):
    """把六路信号拼成这一 tick 的线索表。

    顺序固定（物品 → 身份 → 运动 → 记忆 → 听觉 → 时钟），这样日志、
    测试和界面上的顺序都一致 —— 同一份东西每次都按不同顺序摆出来，
    看的人会以为它们有优先级。
    """
    return (object_clues(objects)
            + identity_clues(bodies)
            + motion_clues(bodies)
            + memory_clues(home)
            + hearing_clues(events, now, window=window)
            + clock_clues(hour))


# ─────────────── 引擎 ───────────────

class BehaviorAnalyzer:
    """节流 + 组装。**不读库、不写库** —— 那些由调用方查好传进来。

    Args:
        min_interval: 两次 tick 之间至少隔多久（秒）。
        window: 响声线索的秒级窗口。
        clock: 取当前时间的函数。注入它只为让测试确定，生产路径下不传。
    """

    def __init__(self, min_interval=MIN_INTERVAL, window=SOUND_WINDOW, clock=None):
        if clock is None:
            import time
            clock = time.time
        self.min_interval = float(min_interval)
        self.window = float(window)
        self._clock = clock
        self._last_at = None
        self._last = {}
        self._ticks = 0

    def due(self, now=None):
        """这一 tick 该不该跑。★ 只读不写 —— 真正的推进入口是 `tick()`。"""
        now = self._clock() if now is None else float(now)
        return self._last_at is None or (now - self._last_at) >= self.min_interval

    def tick(self, bodies, objects, home, events, hour=None, now=None):
        """跑一 tick，返回 `{at, clues, bodies, people, counts}`。

        `home` 传 `None` 表示**没查成**（不是「没人」）；`hour` 传 `None`
        表示不知道现在几点。两个都会安静地少生成一条线索，
        而不是替调用方编一个答案。

        ★ `bodies` 这一份**留着**（不是顺手带出来的）：发布路径要靠它把
          每个人的等级按几何贴到对应的头框上 —— 那一步与身份绑定用的是
          `bodies.body_for_face()` 同一个函数。`people` 只含**有线索**的人。
        """
        now = self._clock() if now is None else float(now)
        cs = collect(bodies, objects, home, events, hour, now, window=self.window)
        bodies = list(bodies or ())
        people = person_clues(bodies, objects)
        self._last_at = now
        self._ticks += 1
        self._last = {
            "at": now,
            "clues": cs,
            "bodies": [dict(b) for b in bodies],
            "people": people,
            "counts": {
                "bodies": len(bodies),
                "objects": len(objects or ()),
                "clues": len(cs),
                "people": len(people),
            },
        }
        return self._last

    def result(self):
        """最近一次 tick 的结果（没跑过就是空 dict）。"""
        return dict(self._last)

    def status(self):
        """给状态接口 / 网页看的一份。"""
        return {
            "ticks": self._ticks,
            "last_at": self._last_at,
            "interval": self.min_interval,
            "window": self.window,
            **dict(self._last.get("counts") or {}),
        }

    def reset(self):
        """清空节流与最近结果（模块 stop 时调用）。"""
        self._last_at = None
        self._last = {}
