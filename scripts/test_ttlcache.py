"""`src/ttlcache.py` —— 过期、上限、以及「过期即删」这条不显眼的规矩

## 为什么这个文件值得单独存在

`TtlCache` 是**照片暂存和音频暂存共用的那一份**实现（`PhotoCache` 是它的
子类）。它上面最容易悄悄失效的一条是 **「过期是读过就删，不只是读的时候
当作没有」**：

    只判不删 → 那个条目还在 `_items` 里 → 一个再也不会被读到的嵌入
    一直躺在内存里 → 而「只留特征、不长期留存」这条规矩就这样**慢慢**失效了

「慢慢失效」的意思是：没有任何报错、没有任何界面异常、只有内存里多了几 MB。
所以这里断的是 `len(cache)` **真的变小了**，不是"get 返回了 None" ——
后者在只判不删的实现下**照样成立**（这正是本项目反复栽的那个形态：
断言验的是调用方看得见的那一半）。

## 反向验证过的破坏（`scripts/_breakrun.py`）

| 破坏 | 变红 |
|---|---|
| `ttl_no_delete` —— 过期只判不删 | 2 条（含 `len` 那条） |
| `ttl_reject_new` —— 满了拒绝新的而不是丢最旧的 | 1 条 |
| `ttl_wall_clock` —— 用 `time.time()` 而不是注入的 clock | 1 条 |

运行：
    venv/Scripts/python.exe scripts/test_ttlcache.py
"""

import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _console  # noqa: F401,E402  (Windows 控制台 UTF-8)

from src.ttlcache import TtlCache  # noqa: E402

_results = []


def check(name, cond, detail=""):
    _results.append(bool(cond))
    print(f"  {'✓' if cond else '✗'} {name}")
    if not cond and detail:
        print(f"      {detail}")
    return bool(cond)


def section(title):
    print(f"\n{'─' * 56}\n{title}\n{'─' * 56}")


def note(msg):
    print(f"    {msg}")


class FakeClock:
    """假的单调钟。**只有它能验过期** —— 真等 30 分钟不是测试。"""

    def __init__(self, t=1000.0):
        self.t = float(t)

    def __call__(self):
        return self.t

    def tick(self, seconds):
        self.t += float(seconds)


# ── 1. 基本读写 ───────────────────────────────────────────────

def test_basic():
    section("1. 存 / 取 / 删 / 清")

    c = TtlCache(max_items=4, ttl=60.0)
    check("put 返回存进去的那个值本身（不是拷贝、也不是 None）",
          c.put("a", {"v": 1}) == {"v": 1})
    check("get 拿得回来", c.get("a") == {"v": 1})
    check("不存在的键 → None", c.get("nope") is None)
    check("len 数得对", len(c) == 1)

    c.drop("a")
    check("drop 之后取不到", c.get("a") is None and len(c) == 0)

    c.put("x", 1)
    c.put("y", 2)
    c.clear()
    check("clear 之后是空的", len(c) == 0 and c.get("x") is None)


# ── 2. ★ 过期是「读过就删」────────────────────────────────────

def test_expiry_deletes():
    section("2. ★ 过期必须**真的删掉**，不只是「读的时候当作没有」")

    clock = FakeClock()
    c = TtlCache(max_items=8, ttl=30.0, clock=clock)
    c.put("a", "A")
    clock.tick(10.0)
    c.put("b", "B")                       # b 比 a 晚 10 秒

    clock.tick(19.0)                      # a 过了 29 秒，b 过了 19 秒
    check("还没到点，拿得到", c.get("a") == "A")

    clock.tick(2.0)                       # a 过了 31 秒（过期），b 过 21 秒
    check("过点了 → None", c.get("a") is None)
    check("★ 而且**真的从容器里少了一条**（只判不删的话这里还是 2）",
          len(c) == 2 - 1, f"实际 len={len(c)} —— 那条过期的还躺在里面")
    check("★ 只删过期的那个，**没误伤**还没到点的那个",
          c.get("b") == "B" and len(c) == 1,
          f"b={c.get('b')!r} len={len(c)}")

    # 边界：正好等于 TTL 不算过期（判据是 `>` 而不是 `>=`）
    c2 = TtlCache(max_items=4, ttl=30.0, clock=clock)
    c2.put("e", 1)
    clock.tick(30.0)
    check("正好等于 TTL 时还不算过期（判据是 > 不是 >=）", c2.get("e") == 1)
    clock.tick(0.001)
    check("超过一点点就过期", c2.get("e") is None,
          f"过了 30.001 秒还拿得到 {c2.get('e')!r}")


# ── 3. 满了丢最旧的 ───────────────────────────────────────────

def test_capacity():
    section("3. 满了**丢最旧的**，不是拒绝新的")

    clock = FakeClock()
    c = TtlCache(max_items=2, ttl=600.0, clock=clock)

    c.put("old", 1)
    clock.tick(1.0)
    c.put("mid", 2)
    clock.tick(1.0)
    c.put("new", 3)

    check("只留得下 2 条", len(c) == 2, f"实际 {len(c)}")
    check("★ 丢的是**最旧的**", c.get("old") is None)
    check("★ 刚放进去的那条在（用户正在用的是它）", c.get("new") == 3)
    check("中间那条也还在", c.get("mid") == 2)

    # ★ 反方向：满了**不是**拒绝新的。拒绝新的那种写法下，
    #   `new` 会取不到，而 `old` 还在 —— 表现是"我明明刚拖进来"。
    check("★ 新的那条**没被拒绝**（拒绝新的会导致「我刚拖进来它就说没有」）",
          c.get("new") is not None and c.get("old") is None)


# ── 4. 覆盖会刷新时刻 ─────────────────────────────────────────

def test_overwrite_refreshes():
    section("4. 同一个键再放一次 = 重新计时")

    clock = FakeClock()
    c = TtlCache(max_items=4, ttl=30.0, clock=clock)
    c.put("a", 1)
    clock.tick(20.0)
    c.put("a", 2)
    clock.tick(20.0)                     # 距最后一次 put 只有 20 秒
    check("★ 重新放过之后不会按**第一次**的时刻过期",
          c.get("a") == 2, "实际 None —— 说明时刻没刷新")
    clock.tick(11.0)                     # 距最后一次 put 31 秒
    check("但从**最后一次**起算还是会过期", c.get("a") is None)


# ── 5. 用注入的钟，不偷看墙上时间 ─────────────────────────────

def test_uses_injected_clock():
    section("5. 过期判据走的是注入的钟（不是 time.time）")

    clock = FakeClock()
    c = TtlCache(max_items=4, ttl=0.001, clock=clock)
    c.put("a", 1)
    # 真墙上时间在这里已经过去了几微秒 —— 如果实现里混用了 time.time()，
    # TTL=0.001 秒这条几乎必然已经过期
    clock.tick(0.0)
    check("★ 注入假钟 TTL 就要按假钟算，不能被挂钟时间影响", c.get("a") == 1)
    clock.tick(0.002)
    check("假钟走到头就过期", c.get("a") is None)
    note("用单调钟（time.monotonic）而不是 time.time()：后者会被系统对时往回拨，"
         "于是刚放进去的条目可以「还没过期就已经是过去的」")


# ── 6. `in` 不判过期（这是**已知的陷阱**，不是特性）────────────

def test_contains_does_not_expire():
    section("6. `in` 只问存在性，**不判过期** —— 这是要记住的陷阱")

    clock = FakeClock()
    c = TtlCache(max_items=4, ttl=10.0, clock=clock)
    c.put("unread", 1)                    # 过期后**没被 get 过**
    c.put("read", 2)
    clock.tick(11.0)

    check("★ 过期之后 `get()` 是 None", c.get("read") is None)
    check("★ 一个过期但**还没被读过**的键，`in` 仍然是 True"
          " —— 因为条目还在字典里，`in` 不判过期",
          ("unread" in c) is True)
    check("★ 而**读过一次**之后它就被删了，`in` 跟着变 False"
          " —— 这正是 `in` 不能代替 `get()` 的证据",
          ("read" in c) is False)
    check("不存在的键 `in` 是 False（`in` 不是恒真的）",
          ("zzz" in c) is False)
    note("要分开说「过期了」和「没上传过」，只能用 get()；"
         "`in` 回答的是「这个键在字典里吗」，而过期是**读的时候**才发生的"
         "—— 所以它是一个随调用历史变化的值，不能当判据")


# ── 7. 并发 ───────────────────────────────────────────────────

def test_threads():
    section("7. 并发读写不炸")

    c = TtlCache(max_items=64, ttl=600.0)
    errors = []

    def writer(n):
        try:
            for i in range(300):
                c.put(f"k{n}-{i}", i)
        except Exception as e:                                  # noqa: BLE001
            errors.append(f"写线程 {n}: {type(e).__name__}: {e}")

    def reader():
        try:
            for i in range(300):
                c.get(f"k0-{i}")
                c.get("k1-0")
                len(c)
        except Exception as e:                                  # noqa: BLE001
            errors.append(f"读线程: {type(e).__name__}: {e}")

    ts = [threading.Thread(target=writer, args=(n,)) for n in range(3)]
    ts += [threading.Thread(target=reader) for _ in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(20)

    check("★ 没有线程在遍历/改字典时炸掉（`dictionary changed size` 那个形态）",
          not errors, "；".join(errors[:3]))
    check("并发写完长度被上限压住了（没超 max_items）", len(c) <= 64,
          f"实际 {len(c)}")
    note("这一条是**概率性**的：没加锁的实现不一定会每次都炸。"
         "所以它只当补充，不是「有没有锁」的判据 —— 那条由 TtlCache 只有"
         "一份实现（照片/音频共用）来保证")


def main():
    for fn in (test_basic, test_expiry_deletes, test_capacity,
               test_overwrite_refreshes, test_uses_injected_clock,
               test_contains_does_not_expire, test_threads):
        fn()

    total = len(_results)
    passed = sum(_results)
    print(f"\n{'═' * 56}")
    print(f"TTL 暂存：{passed}/{total} 通过")
    if passed != total:
        print(f"★ {total - passed} 条失败")
    print(f"{'═' * 56}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
