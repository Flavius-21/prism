"""风险引擎（`src/vision/risk.py`）—— 等级阶梯 + 窗口 + 迟滞 + 冷却

## 这里守的是什么

1. **单条线索永远到不了「高」。** 这不是举例，是**穷举**：分数 0 → 1 按 0.005
   扫一遍 × 来源数 0–4，凡是判「高」的都必须有 ≥2 个来源。举例只能证明
   "我想到的那个组合不行"，穷举才证明**没有那条路**。
2. **同类不叠加。** 两个人同时出现，不该比一个人危险两倍。
3. **必须有上下文。** 窗口滑过去之后，等级要掉下来 —— 不然「最近 8 秒里
   同时出现过」这句话就是假的，它变成了"历史上出现过"。
4. **★ 30 秒持续高风险只写一条。** 这是计划里点名要验的那条。它靠的是冷却，
   不是靠判据本身不重复 —— 所以这条断言真的驱动 60 个 tick 走一遍。
5. **纯算法层**：不认识 `store`、不碰线程/重库（AST 扫的，配非空探针）。

运行：
    venv/Scripts/python.exe scripts/test_risk.py
"""

import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _console  # noqa: F401,E402  (Windows 控制台 UTF-8)

from src.vision.risk import (  # noqa: E402
    CLUES, COOLDOWN_SECONDS, HIGH_SCORE, LEVELS, MID_SCORE, MIN_SOURCES_FOR_HIGH,
    NIGHT_HOURS, WINDOW_SECONDS, PersonRisk, RiskEngine, assess, describe,
    evidence_of, grade, is_night, total,
)

ROOT = Path(__file__).resolve().parent.parent
RISK_SRC = ROOT / "src" / "vision" / "risk.py"
VISION_SRC = ROOT / "src" / "modules" / "vision.py"

_results = []


def check(name, cond, detail=""):
    _results.append(bool(cond))
    print(f"  {'✓' if cond else '✗'} {name}{('  ← ' + detail) if detail and not cond else ''}")


def clues(*kinds):
    return [{"kind": k} for k in kinds]


# ─────────────── 1. 证据聚合 ───────────────

def test_evidence():
    print("\n[1] 证据聚合 —— 同类取最大，异类各留一条")

    ev = evidence_of(clues("stranger", "crowd"))
    check("同来源只留一条（stranger 0.25 > crowd 0.15）",
          len(ev) == 1 and ev[0]["kind"] == "stranger", f"实际 {ev}")

    ev = evidence_of(clues("crowd", "stranger", "stranger"))
    check("重复的同一条不会把权重加起来", ev[0]["weight"] == 0.25, f"实际 {ev}")

    ev = evidence_of(clues("weapon", "stranger", "night"))
    check("三个来源各留一条", len(ev) == 3, f"实际 {len(ev)} 条")
    check("按权重从大到小排",
          [e["kind"] for e in ev] == ["weapon", "stranger", "night"],
          f"实际 {[e['kind'] for e in ev]}")
    check("三条来源互不相同", len({e["source"] for e in ev}) == 3)

    check("表里没有的 kind 被丢掉（不是悄悄算进去）",
          evidence_of(clues("screamm", "stranger")) == evidence_of(clues("stranger")))
    check("空输入 → 空证据", evidence_of([]) == [] and evidence_of(None) == [])

    ev = evidence_of([{"kind": "weapon", "detail": "厨房刀"}])
    check("detail 原样带过来", ev[0]["detail"] == "厨房刀", f"实际 {ev}")

    check("total 就是各来源权重相加",
          total(evidence_of(clues("scream", "stranger"))) == 0.75,
          f"实际 {total(evidence_of(clues('scream', 'stranger')))}")


# ─────────────── 2. 「高」需要两个独立来源（穷举） ───────────────

def test_high_needs_two_sources():
    print("\n[2] 「高」蕴含 ≥2 个独立来源 —— 穷举，不是举例")

    bad = []
    for i in range(0, 201):
        s = i * 0.005
        for n in range(0, 5):
            src = [f"s{j}" for j in range(n)]
            if grade(s, src) == "high" and n < MIN_SOURCES_FOR_HIGH:
                bad.append((round(s, 3), n))
    check(f"分数 0→1（步长 0.005）× 来源 0–4 共 1005 种组合，没有一种能靠一条线索判「高」",
          not bad, f"漏了 {bad[:5]}")

    check("分数刚刚够、来源只有一个 → 落到「中」（不是「高」）",
          grade(HIGH_SCORE, ["a"]) == "mid")
    check("同样的分数、两个来源 → 「高」",
          grade(HIGH_SCORE, ["a", "b"]) == "high")

    one = [k for k in CLUES if assess(clues(k))["level"] == "high"]
    check(f"词表里 {len(CLUES)} 条线索**逐条单独**试一遍，没有一条判「高」",
          not one, f"实际 {one}")

    solo = [k for k in CLUES if assess(clues(k))["level"] == "low"
            and CLUES[k]["w"] >= MID_SCORE]
    check("没有哪条线索权重够「中」却被判成「低」", not solo, f"实际 {solo}")

    check(f"★ 权重最高的那条（hazard {CLUES['hazard']['w']}）仍低于 HIGH_SCORE",
          max(c["w"] for c in CLUES.values()) < HIGH_SCORE)


# ─────────────── 3. 等级阶梯 ───────────────

def test_ladder():
    print("\n[3] 等级阶梯（手工验过的那几组）")

    cases = [
        (("scream", "stranger"), "high", 0.75),   # 听到 + 看到陌生人
        (("scream",), "mid", 0.50),               # 只有听到
        (("glass",), "mid", 0.45),
        (("weapon", "stranger"), "high", 0.80),
        (("weapon",), "mid", 0.55),               # 孤立物品不是证据
        (("hazard",), "mid", 0.60),               # ★ 明火也一样，无例外
        (("assault", "stranger"), "high", 0.75),  # 挥击逼近
        (("rush", "stranger"), "mid", 0.55),      # 够两个来源，但分数不够
        (("night", "stranger"), "mid", 0.40),     # 恰好压在 MID_SCORE 上
        (("alone", "stranger"), "mid", 0.40),
        (("stranger",), "low", 0.25),
        (("stranger", "crowd"), "low", 0.25),     # ★ 同来源不叠加
        ((), "low", 0.0),
    ]
    for ks, want_level, want_score in cases:
        r = assess(clues(*ks))
        label = "+".join(ks) or "（空）"
        check(f"{label} → {want_level}（{want_score}）",
              r["level"] == want_level and abs(r["score"] - want_score) < 1e-9,
              f"实际 {r['level']} / {r['score']}")

    r = assess(clues("scream", "stranger"))
    check("等级由证据推出来：改写证据就改写等级，没有第二条路径",
          r["level"] == grade(total(r["evidence"]), r["sources"]))

    r = assess(clues("stranger", "crowd", "scream"))
    check("窗口里 3 条线索、证据 2 条（同一来源被并掉）",
          len(r["clues"]) == 3 and len(r["evidence"]) == 2,
          f"实际 {len(r['clues'])} / {len(r['evidence'])}")
    check("describe() 说的是描述性线索，不是结论",
          describe(r) == "听到尖叫或呼救、画面里有未登记的人", f"实际 {describe(r)}")
    check("没有线索时说得出口", describe(assess([])) == "没有线索")


# ─────────────── 4. 窗口 ───────────────

def test_window():
    print("\n[4] 上下文窗口 —— 滑过去就该掉下来")

    eng = RiskEngine()
    eng.update(clues("weapon", "stranger"), now=100.0)
    r = eng.update([], now=100.0 + WINDOW_SECONDS - 0.5)
    check(f"{WINDOW_SECONDS - 0.5} 秒后线索还在",
          len(r["clues"]) == 2 and r["raw_level"] == "high", f"实际 {r['raw_level']}")

    r = eng.update([], now=100.0 + WINDOW_SECONDS + 0.5)
    check(f"{WINDOW_SECONDS + 0.5} 秒后线索全部过期 → 掉回「低」",
          r["clues"] == [] and r["raw_level"] == "low", f"实际 {r['raw_level']}")

    eng.reset()
    check("reset() 清空窗口", eng.stats()["in_window"] == 0)

    eng = RiskEngine(window=1.0)
    eng.update(clues("scream"), now=0.0)
    r = eng.update([], now=0.5)
    check("window 是可配的（1 秒窗口下 0.5 秒后还在）", r["clues"] != [])
    r = eng.update([], now=1.5)
    check("同上，1.5 秒后没了", r["clues"] == [])


# ─────────────── 5. 迟滞 ───────────────

def test_hysteresis():
    print("\n[5] 迟滞 —— 单 tick 的抖动不该让横幅变红")

    eng = RiskEngine()
    seen = []
    for i in range(3):
        r = eng.update(clues("scream", "stranger"), now=100.0 + i * 0.5)
        seen.append((r["level"], r["raw_level"], r["should_write"]))
    check("第 1、2 tick：原始等级已是「高」，报出来的还是「中」",
          [s[0] for s in seen[:2]] == ["mid", "mid"], f"实际 {seen}")
    check("原始等级一直记着是「高」（不是把判据改了）",
          all(s[1] == "high" for s in seen), f"实际 {seen}")
    check("第 3 tick（连续够了）才报「高」并写", seen[2] == ("high", "high", True),
          f"实际 {seen[2]}")
    r = eng.update([], now=100.0 + 1.5)
    check("★ 写完之后 streak 不归零（归零会让横幅红→黄→红抖一下），"
          "所以这一 tick 仍在冷却中、理由说得出口",
          r["streak"] >= eng.confirm_ticks and "冷却中" in r["write_reason"],
          f"实际 streak={r['streak']} reason={r['write_reason']!r}")

    eng = RiskEngine()
    r = eng.update(clues("scream"), now=0.0)
    check("「中」不做迟滞（当场就是「中」，只是不落库）",
          r["level"] == "mid" and r["should_write"] is False, f"实际 {r}")
    check("不落库时给出的理由是等级不够", "不落库" in r["write_reason"],
          f"实际 {r['write_reason']!r}")


# ─────────────── 6. 冷却：30 秒持续高风险只写一条 ───────────────

def test_cooldown():
    print("\n[6] 冷却 —— ★ 30 秒持续高风险只写一条")

    t0 = 1000.0
    eng = RiskEngine()
    writes, levels = 0, []
    for i in range(60):                       # 60 tick × 0.5 秒 = 30 秒
        r = eng.update(clues("weapon", "stranger"), now=t0 + i * 0.5)
        levels.append(r["level"])
        if r["should_write"]:
            writes += 1
    check("30 秒（60 个 tick）持续「高」→ 恰好写 1 条", writes == 1, f"实际 {writes}")

    mid = [i for i, lv in enumerate(levels) if lv == "mid"]
    check("头两个 tick 因为迟滞还是「中」，第 3 tick 起一直是「高」",
          mid == [0, 1], f"实际 {mid}")
    r = eng.update(clues("weapon", "stranger"), now=t0 + 60 * 0.5 + 0.5)
    check("冷却中明确说得出还剩多少秒",
          "冷却中" in r["write_reason"] and r["level"] == "high",
          f"实际 {r['level']} / {r['write_reason']!r}")

    eng = RiskEngine()
    eng.update(clues("weapon", "stranger"), now=t0)
    eng.update(clues("weapon", "stranger"), now=t0 + 0.5)
    eng.update(clues("weapon", "stranger"), now=t0 + 1.0)   # 这里写下第 1 条
    r = eng.update(clues("weapon", "stranger"),
                   now=t0 + 1.0 + COOLDOWN_SECONDS + 0.1)
    check(f"冷却（{COOLDOWN_SECONDS:.0f} 秒）过去之后能再写一条",
          r["should_write"] is True, f"实际 {r['write_reason']!r}")

    eng = RiskEngine()
    w = sum(1 for i in range(60)
            if eng.update(clues("scream"), now=t0 + i * 0.5)["should_write"])
    check("★ 「中」跑满 30 秒一条都不写（低/中不落库）", w == 0, f"实际 {w}")

    # 高 → 低 → 高：streak 必须归零。
    # ★ 窗口故意缩到 0.1 秒 —— 8 秒窗口下，"这一 tick 不喂新线索"并不等于
    #   「掉下去」，旧线索还在窗口里。这正是「必须有上下文」那条硬规格的语义。
    eng = RiskEngine(window=0.1)
    for i in range(4):
        eng.update(clues("weapon", "stranger") if i != 2 else [],
                   now=t0 + i * 0.5)
    check("中间真的掉下去一次 → 重新数连续 tick（不会攒着两次半截就放行）",
          eng.stats()["streak"] == 1, f"实际 {eng.stats()['streak']}")

    eng = RiskEngine()
    for i in range(3):                       # 推满 3 tick，真的写下一条
        eng.update(clues("weapon", "stranger"), now=t0 + i * 0.5)
    check("前提：这 3 tick 真的写了一条", eng.stats()["writes"] == 1)
    eng.reset()
    r = eng.update(clues("weapon", "stranger"), now=t0 + 1.5)
    r = eng.update(clues("weapon", "stranger"), now=t0 + 2.0)
    r = eng.update(clues("weapon", "stranger"), now=t0 + 2.5)
    check("reset()（模块重启）**不**清冷却 —— 同一起事件不该再写一条",
          r["should_write"] is False and eng.stats()["writes"] == 1,
          f"实际 writes={eng.stats()['writes']} / {r['write_reason']!r}")

    check("stats() 里有写入计数", set(RiskEngine().stats()) ==
          {"window", "in_window", "streak", "writes", "last_write_at"})


# ─────────────── 7. 深夜 ───────────────

def test_night():
    print("\n[7] 深夜时段")
    check("23 点到凌晨 5 点算深夜", all(is_night(h) for h in NIGHT_HOURS))
    check("白天不算",
          not any(is_night(h) for h in (6, 12, 18, 22)),
          f"实际 {[h for h in (6, 12, 18, 22) if is_night(h)]}")
    check("time.localtime().tm_hour 这种返回值（int）能直接用",
          is_night(int(23)) is True and is_night(int(12)) is False)
    check("等级词表就是三个", LEVELS == ("low", "mid", "high"))


# ─────────────── 7.5 每个人的窗口（Phase 6b） ───────────────

def test_person_risk():
    print("\n[7.5] 每个人的风险 —— 一人一份窗口，判据复用 assess()")

    t = [1000.0]
    clock = lambda: t[0]                                   # noqa: E731
    pr = PersonRisk(window=WINDOW_SECONDS, clock=clock)
    win = clues("stranger", "rush")

    out = pr.update({1: win}, [1], now=t[0])
    # ★ 这条是这一节的核心：**不是**又写了一套判据。等级必须与「拿同一份窗口
    #   去问全局 assess()」逐字节相同 —— 于是「单条线索不得单独触发高」
    #   在个人层面自动成立，也不可能出现「全局一个规矩、个人另一个规矩」。
    check("★ 个人等级 == 对同一份窗口调 assess()（判据只有那一份）",
          out[1] == assess(win), f"实际 {out[1]}")

    #   ★ 窗口是**累积**的：同一个引擎里再加一条 hazard，窗口里就是三条线索
    #   三个来源，那本来就该是「高」。要单独量一条线索就得**另起一个引擎**。
    solo = PersonRisk(window=WINDOW_SECONDS, clock=clock)
    lv = solo.update({1: clues("hazard")}, [1], now=t[0])[1]["level"]
    check("★ 单条线索（哪怕权重最高的 hazard）到不了「高」—— 个人层面自动成立",
          lv != "high", f"实际 {lv}")

    two = pr.update({}, [1, 2], now=t[0] + 0.2)
    # ★ 2026-09-14 **有意识翻掉**的一条：原来是「窗口里没有线索的人根本不出
    #   现」。后果在人工验收里当场看见了 —— **每个人的框上永远是空的**，
    #   屏幕上只剩全局那一个等级。改成 alive 里每个人都给一份，判据一个字没改。
    check("★ 画面里活着的人**都在**结果里（没线索的也在，不是漏掉）",
          set(two) == {1, 2}, f"实际 {sorted(two)}")
    check("★ 没线索的那个人拿到的是「低」/ score 0.0（不是别的档、也不是 None）",
          two[2] == assess([]), f"实际 {two.get(2)}")
    # ★ 非空探针：同一个用例里带线索的那个**必须**不是低 —— 否则上面那条
    #   量的其实是「全都低」，它照样绿。
    check("○ 非空探针：同一用例里带线索的那个不是「低」"
          "（不然上面那条只证明了「全都低」）",
          two[1]["level"] != "low", f"实际 {two.get(1)}")

    t[0] += WINDOW_SECONDS + 0.1
    aged = pr.update({}, [1], now=t[0])
    check("线索老化掉之后那个人**还在**，等级自然回落到「低」"
          "（等级是**粘**的，但窗口一空就没有依据了）",
          set(aged) == {1} and aged[1] == assess([]), f"实际 {aged}")

    # ── 人走出画面：整份窗口丢掉 ──
    pr2 = PersonRisk(window=WINDOW_SECONDS, clock=clock)
    pr2.update({1: clues("hazard")}, [1], now=t[0])
    st = pr2.stats()
    check("○ 非空探针：窗口里确实装过东西（不是恒空的尺子）",
          st["people"] == 1 and st["in_window"] == 1, f"实际 {st}")
    check("人走出画面 → 结果里立刻没有他", pr2.update({}, [], now=t[0]) == {})
    check("★ 那条 track_id 再出现时不继承上一个人的历史"
          "（留着的话，下一个拿到这个号的人会**继承别人的等级**）",
          pr2.update({}, [1], now=t[0] + 0.1)[1] == assess([]),
          f"实际 {pr2.result()}")
    check("stats 之后报了空", pr2.stats()["people"] == 0, f"实际 {pr2.stats()}")

    pr2.reset()
    check("reset 之后连结果带窗口全清", pr2.result() == {} and pr2.stats()["in_window"] == 0)


# ─────────────── 8. 静态：纯算法层 ───────────────

def test_static():
    print("\n[8] 静态 —— 纯算法层，不碰数据库 / 线程 / 重库")

    tree = ast.parse(RISK_SRC.read_text(encoding="utf-8"))
    tops = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            tops |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            tops.add((node.module or "").split(".")[0])
    check(f"顶层只 import 轻库（实际 {sorted(tops)}）", tops <= {"collections", "time"},
          f"实际 {sorted(tops)}")

    attrs = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            attrs.add(node.attr)
        elif isinstance(node, ast.Name):
            attrs.add(node.id)
    heavy = {"store", "sqlite3", "threading", "numpy", "np", "cv2",
             "torch", "ultralytics", "speaker", "microphone"}
    hit = sorted(heavy & attrs)
    check("整个文件里没有 store / 线程 / 重库 / 发声的名字", not hit, f"实际 {hit}")

    #: ★ 非空探针：同一把尺子量别的文件时能量出东西，否则上面那条是恒真的。
    probe = ast.parse(VISION_SRC.read_text(encoding="utf-8"))
    probe_attrs = {n.attr for n in ast.walk(probe) if isinstance(n, ast.Attribute)}
    probe_attrs |= {n.id for n in ast.walk(probe) if isinstance(n, ast.Name)}
    check("探针：同一把尺子在 src/modules/vision.py 上量得出 store（尺子不是空的）",
          "store" in probe_attrs)

    bad = [k for k, c in CLUES.items()
           if any(w in c["zh"] for w in ("威胁", "攻击", "危险", "敌意", "暴力"))]
    check("线索文案里没有下结论的词（只用描述性的说法）", not bad, f"实际 {bad}")
    srcs = {c["src"] for c in CLUES.values()}
    check("来源词表收敛（听觉/物品/运动/身份/记忆/时钟）",
          srcs == {"hearing", "object", "motion", "identity", "memory", "clock"},
          f"实际 {sorted(srcs)}")

    #: ★ `short` 是 Phase 6b 头框上跟在等级后面的那截短语。发布路径
    #:   `_risk_for_face()` 直接读它、缺了退回整句 —— 所以缺一条不会报错，
    #:   只会让某个人的框上突然摆出一整句话，而没人知道为什么。
    check("○ 非空探针：CLUES 读得到（不是空表）", len(CLUES) >= 10, f"实际 {len(CLUES)}")
    missing = sorted(k for k, c in CLUES.items() if not c.get("short"))
    check("每个线索都有 short", not missing, f"实际缺 {missing}")
    long = sorted(k for k, c in CLUES.items() if c.get("short") == c.get("zh"))
    check("★ short 不是整句的复制（头框上只能摆一截短语，摆整句就是没写）",
          not long, f"实际 {long}")
    #: 发布路径拿的是 `evidence` 里那一份，而不是现查表 —— 两处都带上才算通。
    ev = evidence_of([{"kind": "rush"}])
    check("evidence 里带 short（发布路径直接用，不必再查一次表）",
          bool(ev) and ev[0].get("short") == CLUES["rush"]["short"], f"实际 {ev}")


def main():
    print("=" * 56)
    print("风险引擎 —— 等级阶梯 / 窗口 / 迟滞 / 冷却")
    print("=" * 56)
    test_evidence()
    test_high_needs_two_sources()
    test_ladder()
    test_window()
    test_hysteresis()
    test_cooldown()
    test_night()
    test_person_risk()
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
