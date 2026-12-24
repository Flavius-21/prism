"""风险引擎 —— 把散落的线索聚合成一个「暴力行为风险等级」

纯算法层：不碰库、不碰配置、不碰设备、不碰线程、**不写数据库、不发声**。
时间由调用方用 `now` 参数注入，所以「30 秒持续高风险只写一条」这件事
**可以在测试里被驱动出来**，不必真的等 30 秒。

它只回答两件事：**现在该报几级**、**这一 tick 该不该落库**。写库由
`src/modules/vision.py` 做（`risk` 不认识 `store`，也就不可能在你没想到的
地方写一条事件）。

## 三条硬规格

1. **单条线索不得单独触发「高」。** 高等级需要**至少两个不同来源**。
   这条是结构性的：`grade()` 同时看分数和来源数，`level == "high"` 蕴含
   来源数 ≥ 2 —— 不存在「一个裸分数单独说了算」的路径。
   ★ 用户 2026-09-14 拍板时明确说不要「尖叫 / 玻璃除外」这个例外，
     与此一致：**没有例外**。明火/烟雾这类终态信号（`hazard`，权重最高）
     单独出现也只到「中」—— 到「中」已经够在历史里留一条等级了，
     而「落库」是另一回事（见 Phase 5 交付说明里那次裁决）。
2. **同类线索不叠加。** 同一个来源里冒出来三条，取权重最大的那一条
   （`evidence_of()`）。两个人同时出现在画面里，不会比一个人危险两倍。
3. **必须有上下文。** 不是单帧判决：引擎保留最近 `WINDOW_SECONDS` 秒的线索，
   每一 tick 对**窗口内全部线索**重新评估。孤立的物品不是证据，
   「一个陌生人 + 一把刀」才是。

## 等级怎么来的（不是评分规则，是结构）

    线索 → 每个来源取最大 → evidence（决定性证据，每来源一条）
         → 跨来源相加 = score
         → grade(score, len(来源)) → low / mid / high
         → 迟滞 + 冷却 → 该不该落库

`evidence` 是「能解释这个分数的**最小**一组线索」。界面要展示全部线索时读
`clues`（窗口里现在有什么），但**等级只由 `evidence` 推出来** —— 这条把
「分数悄悄涨上去而没有任何一条线索说得清为什么」变成不可能。

## 权重表

数值是**手定的先验**，不是拟合出来的。标定它们需要真人素材，现在没有 ——
所以这张表按「哪一类信号单独出现时最值得警惕」排序，并保证任何**单条**
线索都到不了 `HIGH_SCORE`（最高的是 `hazard` 0.60，离 0.70 还差一档）。
改动这张表要连 `scripts/test_risk.py` 里的等级阶梯一起看。
"""

from collections import deque

#: 线索表。**这是唯一一份定义** —— `kind` 拼错会被静默丢掉，
#: 所以有一份静态断言盯着「`behavior.py` 里造的每个 kind 都在这里」
#: （在 `scripts/test_behavior.py` 第 8 节：AST 抓 `clue("...")` 的字面量，
#: 配一条「抓得到 8 个」的非空探针）。
#: `src` 是**来源**，用来判「至少两个独立来源」；权重是单条线索的分值上限。
#:
#: ★ `zh` 是**面板里的整句**，`short` 是**头框上跟在等级后面的那截短语**
#:   （Phase 6b）。两个都在这一张表里 —— 拆成两张表就是「同一份东西写两遍」，
#:   改了一个线索的措辞而另一个表没跟上，界面上会出现两套说法。
#:   每个 kind 都必须有 `short`（`test_risk.py` 钉着这条）。
CLUES = {
    # 听觉（听觉模块写的事件，视觉这边只是读者）
    "scream":   {"w": 0.50, "src": "hearing", "zh": "听到尖叫或呼救",
                 "short": "尖叫或呼救"},
    "glass":    {"w": 0.45, "src": "hearing", "zh": "听到玻璃破碎",
                 "short": "玻璃破碎"},
    "alarm":    {"w": 0.20, "src": "hearing", "zh": "听到警报声",
                 "short": "警报声"},
    # 物品（`objects.py` 的 group 映射过来）
    "hazard":   {"w": 0.60, "src": "object",  "zh": "画面里有明火或烟雾",
                 "short": "明火或烟雾"},
    "weapon":   {"w": 0.55, "src": "object",  "zh": "画面里有可作凶器的物品",
                 "short": "凶器类物品"},
    # 姿态 / 运动（`pose.py` + `tracker.py`）
    "assault":  {"w": 0.50, "src": "motion",  "zh": "有人挥手并快速靠近他人",
                 "short": "挥手靠近"},
    "rush":     {"w": 0.30, "src": "motion",  "zh": "有人快速移动",
                 "short": "快速移动",
                 "why": "画面相对速度，单目测不出真实快慢"},
    "raised":   {"w": 0.25, "src": "motion",  "zh": "有人举起双手",
                 "short": "举起双手"},
    "bent":     {"w": 0.15, "src": "motion",  "zh": "有人弯腰或下蹲",
                 "short": "弯腰或下蹲"},
    # 身份（`bodies.py` 的绑定结果）
    "stranger": {"w": 0.25, "src": "identity", "zh": "画面里有未登记的人",
                 "short": "未登记的人"},
    "crowd":    {"w": 0.15, "src": "identity", "zh": "画面里不止一个人",
                 "short": "不止一个人"},
    # 记忆（`store.who_is_home()`）
    "alone":    {"w": 0.15, "src": "memory",  "zh": "此刻家里没有登记在册的人",
                 "short": "家里没人"},
    # 时钟
    "night":    {"w": 0.15, "src": "clock",   "zh": "现在是深夜时段",
                 "short": "深夜时段"},
}

#: 等级词表。界面只用这些词，措辞是描述性的（「风险等级」），
#: 不是结论性的（「威胁」「攻击性」）。
LEVELS = ("low", "mid", "high")

LEVEL_ZH = {"low": "低", "mid": "中", "high": "高"}

#: 判「高」的分数门槛与**独立来源数**下限。两个条件缺一不可。
HIGH_SCORE = 0.70
MIN_SOURCES_FOR_HIGH = 2

#: 判「中」的分数门槛。
MID_SCORE = 0.40

#: 线索在窗口里保留多久。这是「必须有上下文」的落地：一 tick 一帧判不出
#: 「陌生人 + 刀」，能判出来的是「最近这几秒里同时出现过这两件事」。
WINDOW_SECONDS = 8.0

#: 连续几个 tick 判「高」才认。单 tick 的抖动不该让横幅变红 ——
#: 快速走过镜头也能让速度超阈值，而那不是高风险。
CONFIRM_TICKS = 3

#: 落库之后多久内不再落。与陌生人冷却同量级（视觉那边是 300 秒）。
#: 「30 秒持续高风险只写一条」靠的就是这个，不是靠判据本身不重复。
COOLDOWN_SECONDS = 300.0

#: 深夜时段（含起、不含止）。按本地时间的**小时**算。
NIGHT_HOURS = (23, 0, 1, 2, 3, 4, 5)


# ─────────────── 纯函数 ───────────────

def is_night(hour):
    """这个小时算不算深夜。`hour` 是 0–23 的整数。"""
    return int(hour) in NIGHT_HOURS


def evidence_of(clues):
    """窗口里的线索 → **决定性证据**：每个来源只留权重最大的一条。

    ★ 这就是「同类线索不叠加」的落地。返回按权重从大到小排。
    表里没有的 `kind` 一律丢掉（拼错的名字不该悄悄改变等级）——
    前提是「造线索的那边只造表里有的 kind」，那条由静态断言守着。
    """
    best = {}
    for c in clues or ():
        kind = c.get("kind")
        base = CLUES.get(kind)
        if base is None:
            continue
        w = c.get("weight")
        w = base["w"] if w is None else float(w)
        cur = best.get(kind)
        if cur is None or w > cur["weight"]:
            best[kind] = {
                "kind": kind,
                "source": base["src"],
                "weight": round(w, 4),
                "zh": base["zh"],
                # 头框上跟在等级后面的那截短语（Phase 6b）。从表里现取，
                # 不走 clue() —— 这样即使调用方手造的线索没带 short，
                # 界面上也不会缺字。
                "short": base.get("short") or base["zh"],
                "detail": c.get("detail") or "",
            }
    by_source = {}
    for e in best.values():
        s = e["source"]
        if s not in by_source or e["weight"] > by_source[s]["weight"]:
            by_source[s] = e
    return sorted(by_source.values(), key=lambda e: (-e["weight"], e["kind"]))


def total(evidence):
    """跨来源求和。`evidence` 已经是每来源一条，所以这里直接加。"""
    return round(sum(float(e["weight"]) for e in evidence or ()), 4)


def grade(score, sources, high=HIGH_SCORE, mid=MID_SCORE,
          min_sources=MIN_SOURCES_FOR_HIGH):
    """分数 + 独立来源数 → 等级。

    ★ 「高」需要两个条件同时成立。分数够而来源只有一个时**落到「中」** ——
    这正是「单条线索不得单独触发高」，而且它是**结构性**的：
    没有任何参数组合能让一条线索判出「高」。
    """
    n = len(sources)
    if score >= high and n >= min_sources:
        return "high"
    if score >= mid:
        return "mid"
    return "low"


def assess(clues):
    """窗口里的线索 → 一次完整评估（不含迟滞/冷却）。

    Returns:
        {"level", "score", "evidence", "sources", "clues"}
        `level` 完全由 `evidence` 推出来，没有第二条路径。
    """
    clues = list(clues or ())
    ev = evidence_of(clues)
    sources = sorted({e["source"] for e in ev})
    sc = total(ev)
    return {
        "level": grade(sc, sources),
        "score": sc,
        "evidence": ev,
        "sources": sources,
        "clues": clues,
    }


def describe(result):
    """一句话说清这条风险是怎么来的（描述性的，不下结论）。

    措辞只用「风险等级」「线索」这类词 —— 「威胁」「攻击性」这类结论词
    一旦出现在界面上，就是在替用户下判断。
    """
    ev = result.get("evidence") or []
    if not ev:
        return "没有线索"
    parts = [e["zh"] for e in ev]
    return "、".join(parts)


# ─────────────── 引擎 ───────────────

class RiskEngine:
    """带窗口、迟滞与冷却的风险引擎。

    Args:
        window: 线索保留多少秒。
        confirm_ticks: 连续几 tick 判「高」才认。
        cooldown: 落库之后多久内不再落。
        clock: 取当前时间的函数（默认 `time.time`，与 `store` 的时间戳同源）。
            注入它只为让测试确定 —— 生产路径下不许传。

    ★ 时间一律由调用方通过 `now` 传进来，不一致的时间基准会让窗口与冷却
      同时失去意义（负的间隔会被当成 0，表现是「永远在冷却」）。
    """

    def __init__(self, window=WINDOW_SECONDS, confirm_ticks=CONFIRM_TICKS,
                 cooldown=COOLDOWN_SECONDS, clock=None):
        if clock is None:
            import time
            clock = time.time
        self.window = float(window)
        self.confirm_ticks = max(1, int(confirm_ticks))
        self.cooldown = float(cooldown)
        self._clock = clock
        self._clues = deque()          # (at, clue)
        self._streak = 0               # 连续判「高」的 tick 数
        self._last_write_at = None     # 上次落库的时刻
        self._writes = 0

    # ─────────────── 主入口 ───────────────

    def update(self, clues, now=None):
        """推进一 tick：塞线索 → 评估 → 迟滞 + 冷却。

        Args:
            clues: `[{"kind", "weight"?, "detail"?}, ...]` —— **这一 tick 新看到的**。
                窗口里的旧线索由引擎自己留着，调用方不必重复给。
            now: 当前时刻（与 `store` 时间戳同一个基准）。

        Returns:
            `assess()` 的那个 dict，外加：
            `raw_level`（这一 tick 证据直接推出的等级）、
            `level`（**迟滞之后**的等级，界面读这个）、
            `should_write`（这一 tick 该不该写一条 `risk_elevated`）、
            `write_reason`（不写时为什么）。
        """
        now = self._clock() if now is None else float(now)
        self.observe(clues, now)
        out = assess([c for _, c in self._clues])
        out["raw_level"] = out["level"]

        if out["level"] == "high":
            self._streak += 1
        else:
            self._streak = 0

        # 迟滞：判「高」要在连续 confirm_ticks 个 tick 里都成立。
        # 「中」和「低」不做迟滞 —— 它们不落库、不改横幅颜色，抖动无害。
        if out["level"] == "high" and self._streak < self.confirm_ticks:
            out["level"] = "mid"
            out["write_reason"] = (f"高等级还没连续成立"
                                   f"（{self._streak}/{self.confirm_ticks}）")
        elif out["level"] != "high":
            out["write_reason"] = f"等级是「{LEVEL_ZH[out['level']]}」，不落库"
        else:
            out["write_reason"] = ""

        out["streak"] = self._streak
        out["should_write"] = False
        if out["level"] == "high":
            left = (None if self._last_write_at is None
                    else self.cooldown - (now - self._last_write_at))
            if left is not None and left > 0:
                out["write_reason"] = f"冷却中，还剩 {left:.0f} 秒"
            else:
                out["should_write"] = True
                # 冷却从现在起算。**在写之前就记下** —— 写库失败时宁可
                # 少写一条，也不要每一 tick 都重试到写进去为止。
                self._last_write_at = now
                self._writes += 1
                out["write_reason"] = ""
                # ★ 这里**不**重置 `_streak`。重置的话，写完之后接下来两个
                # tick 会因为"还没连续成立"掉回「中」—— 横幅红→黄→红抖一下。
                # 连续计数只由「等级掉下去」清零，不由「写过了」清零。
        out["describe"] = describe(out)
        return out

    # ─────────────── 窗口 ───────────────

    def observe(self, clues, now):
        """把这一 tick 的线索塞进窗口，并裁掉过期的。"""
        for c in clues or ():
            if c.get("kind"):
                self._clues.append((float(now), dict(c)))
        cutoff = float(now) - self.window
        while self._clues and self._clues[0][0] < cutoff:
            self._clues.popleft()

    def peek(self, now=None):
        """窗口里现在有什么（给状态接口 / 诊断看）。"""
        now = self._clock() if now is None else float(now)
        self.observe((), now)
        return [dict(c) for _, c in self._clues]

    def reset(self):
        """清空窗口与迟滞状态。模块 stop 时调用。

        ★ 冷却**不**清 —— 它记的是「已经写进记忆的那条」，重启视觉模块
          不该让同一起事件再写一条。
        """
        self._clues.clear()
        self._streak = 0

    def stats(self):
        """给状态接口看的计数。"""
        return {
            "window": self.window,
            "in_window": len(self._clues),
            "streak": self._streak,
            "writes": self._writes,
            "last_write_at": self._last_write_at,
        }


# ─────────────── 每个人的风险等级（Phase 6b）───────────────

class PersonRisk:
    """把线索按**人**归集，每人一份窗口 —— 头框上那个等级。

    ## 为什么另起一个引擎，而不是复用 `RiskEngine`

    `RiskEngine` 是**整帧**的一个数：一个窗口、一次评估、一个迟滞计数器。
    Phase 6b 要的是**每人**一个数，而「每人一份窗口」这件事在结构上就不一样
    —— 谁走出画面，谁的窗口就该消失；两个人同时在画面里，是两份独立的历史。

    ## 但判据**完全复用** `assess()`

    ★ 于是「**单条线索不得单独触发「高」**」（`grade()` 里分数与来源数两个
      条件同时成立）在个人层面**自动**成立 —— 不是又写了一套判据，
      也不可能出现「全局说单条不许判高、个人说可以」这种两套规矩。
      权重表也只有 `CLUES` 那一份。

    ## ★ 每个人都有一份（2026-09-14 **有意识翻掉**的一条前提）

    这里原先**只给「窗口里还有线索的人」发条目**，docstring 还写着「界面据此
    不显示那一行」。人工验收当场发现那句话的后果：**每个人的框上永远是空的**
    —— 安静站着的人压根不在结果里，屏幕上于是只有全局那一个等级，用户要的
    「个人的风险」看不见。所以改成：**`alive` 里每个人都给一份**。

    没有线索的人拿到 `assess([])` = 低 / 0.0，**判据一个字没改** —— 只是从
    「给有线索的人算」变成「给活着的人都算」。**永远不给某个人另立一套阈值。**

    ★ 窗口语义没变：「低」= **这 8 秒里没有够分量的线索**，不是"这个人没事"。
      走出画面整份丢掉那条也照旧（下一条 track 复用这个号时不许继承别人的历史）。

    ## 窗口本身就是平滑，所以**没有**迟滞

    `RiskEngine` 的 `confirm_ticks` 是给「单 tick 抖动」用的（快速走过镜头也能
    让速度超阈值）。这里不需要另加一层：Clue 进了窗口就留 `WINDOW_SECONDS` 秒，
    所以个人等级一旦上去，是**粘住**的，不是闪的；它只会随着线索老化自然回落。
    再加迟滞只会让它更粘，不会更准。

    ## key 是 `track_id`，不是身份

    陌生人没有身份（这正是 `stranger` 的来源），而身份粘的是**身体轨迹**。
    ★ 发布路径按 `track_id` 直接取（Phase 6b 的「画面中的人」改完之后不再需要
      几何配对），但**它到了网页那边叫 `body_id`**，且只当 DOM key 与归并键用、
      **永远不渲染**（硬规格：轨迹 / trackId 不上屏）。

    Args:
        window: 线索保留多少秒（默认与全局同长）。
        clock: 取当前时间的函数。注入它只为让测试确定 —— 生产路径下不许传。
    """

    def __init__(self, window=WINDOW_SECONDS, clock=None):
        if clock is None:
            import time
            clock = time.time
        self.window = float(window)
        self._clock = clock
        self._clues = {}          # track_id -> deque[(at, clue)]
        self._last = {}

    def update(self, by_person, alive, now=None):
        """推进一 tick。

        Args:
            by_person: `{track_id: [clue, ...]}` —— **这一 tick 新归到这个
                人头上的线索**（`behavior.person_clues()` 的产物）。只含
                「这一 tick 有线索」的人；没有线索的人不必出现在这里。
            alive: 这一 tick **还活着**的 track_id。★ 它不是可选的：
                没有它，「这个人这一 tick 没有新线索」与「这个人已经走出
                画面」在数据上分不开 —— 前者要保留窗口，后者要丢掉。
            now: 当前时刻。

        Returns:
            `{track_id: assess() 的结果}` —— **`alive` 里的每个人都在**。
            没有线索的人拿到的是 `assess([])` = 低 / 0.0，与「他没事」不是
            一回事：说的是**这 8 秒里没有够分量的线索**。见类 docstring
            「每个人都有一份」。
        """
        now = self._clock() if now is None else float(now)
        alive = list(alive or ())
        ids = set(alive)

        for tid in alive:
            for c in (by_person or {}).get(tid) or ():
                if c.get("kind"):
                    self._clues.setdefault(tid, deque()).append((now, dict(c)))

        # 走出画面的人：整份窗口丢掉。留着的话，下一条轨迹复用到这个号时
        # 会继承上一个人的历史 —— 而那是**别人**的风险等级。
        for tid in [t for t in self._clues if t not in ids]:
            del self._clues[tid]

        cutoff = now - self.window
        out = {}
        for tid in alive:
            dq = self._clues.get(tid)
            if dq:
                while dq and dq[0][0] < cutoff:
                    dq.popleft()
                if not dq:
                    del self._clues[tid]
                    dq = None
            out[tid] = assess([c for _, c in (dq or ())])

        self._last = out
        return out

    def result(self):
        """最近一次的结果（没跑过就是空 dict）。"""
        return dict(self._last)

    def reset(self):
        """清空全部窗口（模块 stop 时调用）。"""
        self._clues.clear()
        self._last = {}

    def stats(self):
        """给状态接口看的计数。**不含 track_id**（硬规格）。"""
        return {
            "window": self.window,
            "people": len(self._clues),
            "in_window": sum(len(d) for d in self._clues.values()),
        }
