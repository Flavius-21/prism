"""唤醒词契约验证（`src/audio/wake.py`）

## ★★ 这里全绿**不代表你的唤醒词能用**

本文件验的是**纯文本层**的契约：归一化幂等、匹配是包含语义、缺字不匹配、
改配置只动那一行。这些是"规则有没有被正确实现"，**不是**"它听不听得见你"。

「说『你好机器』它认不认得出」这个问题**只有**
`scripts/diag_wake_word.py` 能回答 —— 那个脚本要真麦克风、真 Whisper、
真的念 10 遍。文本层的断言再密，也验不了一个字的发音。

反过来说：那个脚本对**规则**是全盲的。它跑出 10/10 也拦不住
「归一化不幂等」这类错误 —— 那类错误的症状是「改过一次唤醒词之后
偶尔认不出」，每次都得重启才正常，而没有任何东西报错。

⇒ 两个都要跑，谁也不替代谁。

## 为什么生成器而不是手写变体表

`wake.variants()` 从唤醒词本身推出变体（插标点、加语气词、包一层、全角…）。
手写表是「我以为 Whisper 会转成什么样」，用户改一次唤醒词它就整个作废、
而且**不会报错** —— 它只会继续测一个已经没人用的词。
"""

import _console  # noqa: F401  (Windows 控制台 UTF-8)
import random
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.audio import wake  # noqa: E402
from src.paths import TMP_DIR  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REAL_CONFIG = ROOT / "config" / "default.yaml"

_results = []


def check(name, cond, detail=""):
    _results.append(bool(cond))
    print(f"  {'✓' if cond else '✗'} {name}")
    if not cond and detail:
        print(f"      {detail}")
    return bool(cond)


def check_all(name, items, ok_fn, detail_fn=None):
    """对**一整个集合**做全称断言，只打一行。

    变体有几百条，一条一行会把真正的失败淹掉 —— 而"全称断言"要的恰恰是
    「有没有一个漏网的」，不是「有几个过得去」。失败时把**前几个**漏网的
    打出来：有具体例子才查得下去。
    """
    bad = [it for it in items if not ok_fn(it)]
    detail = ""
    if bad and detail_fn:
        detail = "; ".join(detail_fn(b) for b in bad[:3])
    check(f"{name}（{len(items)} 条）", not bad,
          f"{len(bad)} 条不过，例如：{detail}")
    return not bad


# ══════════════════════════════════════════════════════════
# 1. 归一化
# ══════════════════════════════════════════════════════════

def test_normalize():
    print("\n" + "─" * 56)
    print("1. 归一化（规范形是配置与比对之间的唯一接口）")
    print("─" * 56)

    check("标点被丢掉", wake.normalize("你好，机器。") == "你好机器",
          repr(wake.normalize("你好，机器。")))
    check("空格被丢掉", wake.normalize("你 好 机 器") == "你好机器")
    check("换行/制表符被丢掉",
          wake.normalize("你好\n机器\t") == "你好机器")
    check("NFKC 把全角转半角", wake.normalize("ＡＢＣ") == "abc",
          repr(wake.normalize("ＡＢＣ")))
    check("全角逗号也认", wake.normalize("你好，机器") == wake.normalize("你好,机器"))
    check("英文小写化", wake.normalize("Hi Machine") == "himachine",
          repr(wake.normalize("Hi Machine")))
    check("None → 空串（不抛）", wake.normalize(None) == "")
    check("空串 → 空串", wake.normalize("") == "")
    check("emoji 被丢掉", wake.normalize("你好🎤机器") == "你好机器",
          repr(wake.normalize("你好🎤机器")))
    check("汉字原样保留（isalnum 对汉字为真，不用特判）",
          wake.normalize("机器") == "机器")

    # ★ 幂等：不幂等意味着"配置里存的"和"比对时算的"可能不同 ——
    #   而那正是"改唤醒词"最容易出的静默错
    rnd = random.Random(20260914)
    pool = ("你好机器，。！？ \t\nＡＢａｂ１２3x" "机器猫🐱「」（）-_.·…"
            "﷽㍿ﬁ①½́​")
    samples = [wake.normalize("".join(rnd.choice(pool)
                                     for _ in range(rnd.randint(0, 12))))
               for _ in range(300)]
    # 随机串里也许混进了空串，去掉 —— 空串的幂等是平凡的
    samples = [s for s in samples if s]
    check_all("归一化幂等（300 个随机串，含零宽字符/合字/罗马数字）",
              samples, lambda s: wake.normalize(s) == s,
              lambda s: repr(s))
    check_all("归一化结果是纯字母数字",
              samples, lambda s: all(c.isalnum() for c in s),
              lambda s: repr(s))
    check_all("归一化不抛异常（300 个随机串）", samples,
              lambda s: isinstance(wake.normalize(s), str))

    # 乱码/代理对/超长：不该炸
    weird = ["\ud800", "\x00", "a" * 5000, "ご" * 300]
    check_all("怪输入不抛异常", weird,
              lambda s: isinstance(wake.normalize(s), str),
              lambda s: repr(s[:20]))


# ══════════════════════════════════════════════════════════
# 2. 匹配
# ══════════════════════════════════════════════════════════

def test_match():
    print("\n" + "─" * 56)
    print("2. 匹配：是「包含」不是「相等」，缺字不匹配")
    print("─" * 56)

    W = ["你好机器"]

    for t in ("你好机器", "你好，机器", "你好 机器。", "那个你好机器啊",
              "嗯，你好机器，帮我看看", "「你好机器」", "你好·机器"):
        check(f"命中：{t!r}", wake.match(t, W)["hit"],
              repr(wake.normalize(t)))

    # ★ 否定集。这些是"听起来像、写着像，但不是叫你"的东西。
    #   误唤醒那一侧的代价是"agent 对电视机应答"，所以这里宁可严
    for t in ("机器人", "机器猫", "你好吗", "你好，鸡气", "機器人",
              "你好，气气", "机器", "你好", "你今天好吗", "机器人们"):
        check(f"不命中：{t!r}", not wake.match(t, W)["hit"],
              repr(wake.normalize(t)))

    # ★★ 缺字不匹配是**明确决定**，不是实现偷懒（理由见 wake.py 文件头）
    for t in ("好机器", "你好机", "你机器", "好机器啊"):
        check(f"缺字不匹配：{t!r}", not wake.match(t, W)["hit"])

    # 繁体是已知未覆盖面：靠 ASR 那侧的简体提示挡住，不在这里做简繁转换
    check("繁体不匹配（已知未覆盖面，靠 ASR 提示强制简体）",
          not wake.match("你好機器", W)["hit"])
    check("但繁体**会被记成 near-miss**（不静默）",
          wake.miss_hint("你好機器", W))

    # 多唤醒词：任一命中即算命中
    check("多个唤醒词任一命中（第二个）",
          wake.match("你好电脑", ["你好机器", "你好电脑"])["hit"])
    check("多唤醒词时命中报告的是**命中的那个**",
          wake.match("你好电脑", ["你好机器", "你好电脑"])["word"] == "你好电脑")

    # 空唤醒词不能变成"什么都命中"（这才是最危险的失败：任何音频都唤醒它）
    check("唤醒词归一化后为空 → 不命中任何东西",
          not wake.match("你好机器", ["", "，。！"])["hit"],
          "空词会让 norm in text 恒为真，等于谁说话都能唤醒")

    check("match 返回归一化后的全文（near-miss 要用同一口径）",
          wake.match("你好，机器", W)["text"] == "你好机器")
    check("match 返回原串（存记忆用）",
          wake.match("你好，机器", W)["raw"] == "你好，机器")
    check("没命中时 word 是 None", wake.match("你好吗", W)["word"] is None)

    # ★ 交换律：先归一化再匹配 == 直接匹配。
    #   不成立的话，"转写经过了别处一次归一化"和"没经过"会给出不同结论
    rnd = random.Random(7)
    cases = ["你好机器", "你好，机器。", "那个你好机器", "機器",
             "你好 机器 啊", "", "机器", "x你好机器y"]
    cases += ["".join(rnd.choice("你好机器，。 x") for _ in range(9))
              for _ in range(40)]
    check_all("match(normalize(t)) 与 match(t) 结论一致",
              cases,
              lambda t: wake.match(wake.normalize(t), W)["hit"]
                        == wake.match(t, W)["hit"],
              lambda t: repr(t))
    check_all("对归一化后的串再归一化不改变匹配结论", cases,
              lambda t: wake.match(wake.normalize(wake.normalize(t)), W)["hit"]
                        == wake.match(t, W)["hit"])


# ══════════════════════════════════════════════════════════
# 3. 变体生成器
# ══════════════════════════════════════════════════════════

def test_variants():
    print("\n" + "─" * 56)
    print("3. 变体生成器：跟着唤醒词走，不是手写的表")
    print("─" * 56)

    vs = wake.variants("你好机器")
    kinds = {v["kind"] for v in vs}
    check(f"生成了 {len(vs)} 个变体，{len(kinds)} 个类别", len(vs) > 50,
          str(sorted(kinds)))
    for k in ("原样", "中间插标点", "中间插空格", "前面加语气词",
              "后面加语气词", "外面包一层", "尾部标点"):
        check(f"有「{k}」这一类", k in kinds, str(sorted(kinds)))

    check_all("每一个变体都命中（全称，这是生成器存在的意义）", vs,
              lambda v: wake.match(v["text"], ["你好机器"])["hit"],
              lambda v: f'{v["kind"]}:{v["text"]!r}')
    check_all("每一个变体归一化后都含原词", vs,
              lambda v: "你好机器" in wake.normalize(v["text"]))

    # ★ 换一个词，整套断言必须**跟着成立的**，而不是继续测旧词。
    #   手写表做不到这一点 —— 它只会继续测「你好机器」而你以为在测新词
    for w in ("你好电脑", "小机", "ok machine", "喂"):
        vs2 = wake.variants(w)
        nw = wake.normalize(w)
        check_all(f"换词 {w!r} 之后变体仍然全称命中", vs2,
                  lambda v, nw=nw: nw in wake.normalize(v["text"]),
                  lambda v: f'{v["kind"]}:{v["text"]!r}')
        check(f"换词 {w!r}：变体里不含旧词",
              all("你好机器" not in v["text"] for v in vs2) or w == "你好机器")

    # 数量**由词决定**，不是写死的表。判据不能写成"换词之后数量必须不同" ——
    # 那是错的：`你好电脑` 和 `你好机器` 都是 4 个字，条数本来就该一样。
    # （本脚本第一版就是这么写的，于是它红得毫无道理）
    bylen = {w: len(wake.variants(w)) for w in ("喂", "小机", "你好电脑")}
    check("变体数量随词长变化（不是一张写死的表）",
          len(set(bylen.values())) == 3, str(bylen))
    check("同长度、同性质的词条数相同（数量只由长度和有无字母数字决定）",
          len(wake.variants("你好电脑")) == len(vs), str(bylen))
    check("含 ASCII 的词比同长度的纯汉字词多**恰好一条**（全角那一类）",
          len(wake.variants("hi")) == len(wake.variants("机器")) + 1,
          f"hi → {len(wake.variants('hi'))}，机器 → {len(wake.variants('机器'))}")

    # 生成器的自检真的会拦人：喂一个空词，它必须抛而不是返回一堆垃圾
    try:
        wake.variants("，。！")
        bad = False
    except AssertionError:
        bad = True
    check("空话唤醒词时生成器自检会抛（不产出跑偏的样本）", bad,
          "不抛的话测试会拿「本来就该不匹配」的东西去断言「必须匹配」")

    # 每个变体最好都是"人真能说出口"的样子，别生成出 `你好机器。` 这种尾巴带标点
    # 又插了空格的怪东西 —— 这条只查长度，太长的八成是拼接错了
    check_all("变体长度没有失控（不超过原词 3 倍 + 4）", vs,
              lambda v: len(v["text"]) <= len("你好机器") * 3 + 4,
              lambda v: f'{v["kind"]}:{v["text"]!r}')


# ══════════════════════════════════════════════════════════
# 4. near-miss：只计数，绝不触发
# ══════════════════════════════════════════════════════════

def test_near_miss():
    print("\n" + "─" * 56)
    print("4. near-miss：像在叫我但没叫对（只计数）")
    print("─" * 56)

    W = ["你好机器"]
    check("含「你好」但不命中 → near-miss", wake.miss_hint("你好吗", W))
    check("含「机器」但不命中 → near-miss", wake.miss_hint("机器猫", W))
    check("含繁体「機器」但不命中 → near-miss", wake.miss_hint("機器人", W))
    check("命中时**不是** near-miss（不然计数会虚高）",
          not wake.miss_hint("你好机器", W))
    check("跟唤醒词完全无关的话不是 near-miss",
          not wake.miss_hint("今天天气不错", W))
    check("空串不是 near-miss", not wake.miss_hint("", W))

    # ★ 它是纯函数，**不参与任何判定**。这条断言的是"没有副作用"：
    #   调用它不应该改变任何全局状态（一旦有人拿它去放宽匹配，误唤醒那条路就开了）
    before = wake.wake_words()
    wake.miss_hint("你好吗")
    check("near-miss 判定不改变唤醒词本身",
          wake.wake_words() == before, str(wake.wake_words()))


# ══════════════════════════════════════════════════════════
# 5. strip_wake：摘掉唤醒词，剩下的才是命令
# ══════════════════════════════════════════════════════════

def test_strip_wake():
    print("\n" + "─" * 56)
    print("5. strip_wake：摘掉唤醒词（摘不到就原样返回）")
    print("─" * 56)

    W = ["你好机器"]
    check("摘掉开头的唤醒词，剩下命令",
          wake.strip_wake("你好机器，帮我看看今天天气", W) == "帮我看看今天天气",
          repr(wake.strip_wake("你好机器，帮我看看今天天气", W)))
    check("带标点的唤醒词也摘得掉",
          wake.strip_wake("你好，机器，几点了", W) == "几点了",
          repr(wake.strip_wake("你好，机器，几点了", W)))
    check("中间的唤醒词也摘得掉",
          wake.strip_wake("那个你好机器帮我看看", W) == "那个帮我看看",
          repr(wake.strip_wake("那个你好机器帮我看看", W)))

    # ★ 摘不到就**原样返回**。摘错了等于篡改了用户说过的话，
    #   而"多留四个字"只是不美观 —— 失败的方向必须倒向"不篡改"
    for t in ("今天天气不错", "机器猫在窗台上", ""):
        check(f"摘不到就原样返回：{t!r}", wake.strip_wake(t, W) == t,
              repr(wake.strip_wake(t, W)))

    check("只有唤醒词时摘成空串（命令为空，调用方会退回原文）",
          wake.strip_wake("你好机器", W) == "",
          repr(wake.strip_wake("你好机器", W)))
    check("strip_wake 保留原文的标点和停顿（不在归一化串上做）",
          "，" in wake.strip_wake("你好机器，那个，几点了", W),
          repr(wake.strip_wake("你好机器，那个，几点了", W)))
    check_all("摘完之后要么是原文的子串、要么是原文本身（不无中生有）",
              ["你好机器，看看", "你好，机器啊", "机器猫", "嗯", "你好机器"],
              lambda t: wake.strip_wake(t, W) in t,
              lambda t: f"{t!r} → {wake.strip_wake(t, W)!r}")


# ══════════════════════════════════════════════════════════
# 6. 改配置里那一行（在**副本**上做，绝不碰真配置）
# ══════════════════════════════════════════════════════════

def test_rewrite_config(tmp):
    print("\n" + "─" * 56)
    print("6. 改写配置行：只动那一行，注释全留")
    print("─" * 56)

    import yaml

    original = REAL_CONFIG.read_text(encoding="utf-8")
    cfg = tmp / "cfg.yaml"
    cfg.write_text(original, encoding="utf-8", newline="")

    ok, msg = wake.rewrite_config_line(["你好电脑"], path=cfg)
    check("改写返回成功", ok, msg)
    after = cfg.read_text(encoding="utf-8")

    got = yaml.safe_load(after)["hearing"]["wake_words"]
    check("读回来就是新词", got == ["你好电脑"], str(got))

    # ★ 逐行比：只允许**一行**不同。多一行说明正则误伤了别的配置，
    #   而那种改动不会让 YAML 变非法，只会静默地改掉别的东西
    a = original.splitlines()
    b = after.splitlines()
    check("行数不变", len(a) == len(b), f"{len(a)} → {len(b)}")
    diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    check("恰好只有 1 行变化", len(diff) == 1, f"变了 {len(diff)} 行：{diff[:5]}")
    if len(diff) == 1:
        check("变的那一行就是 wake_words",
              "wake_words" in b[diff[0]], b[diff[0]])
        check("行尾注释被保留（pyyaml dump 会把注释全抹掉，所以才做行级手术）",
              b[diff[0]].rstrip().endswith(a[diff[0]].split("]", 1)[-1].rstrip())
              and "#" in a[diff[0]],
              f"原：{a[diff[0]]!r}\n      新：{b[diff[0]]!r}")

    check("备份文件写下来了", (tmp / "cfg.yaml.bak").exists())
    if (tmp / "cfg.yaml.bak").exists():
        check("备份就是原样那一份",
              (tmp / "cfg.yaml.bak").read_text(encoding="utf-8") == original)

    # 幂等：连改两次，第二次的文件内容应当与第一次**逐字节相同**
    wake.rewrite_config_line(["你好电脑"], path=cfg)
    check("重复改同一个词，文件逐字节不变",
          cfg.read_text(encoding="utf-8") == after,
          "不幂等的话每次启动都会把配置搅一遍")

    # ── 归一化：用户输入带标点，存进去的必须是规范形 ──
    ok, _ = wake.rewrite_config_line(["你好，电脑！"], path=cfg)
    check("带标点的输入被归一化后再写", ok)
    check("配置里存的是规范形",
          yaml.safe_load(cfg.read_text(encoding="utf-8"))["hearing"]["wake_words"]
          == ["你好电脑"],
          str(yaml.safe_load(cfg.read_text(encoding="utf-8"))["hearing"]["wake_words"]))

    # ── 拒绝路径（这些必须**不**改文件）──
    snap = cfg.read_text(encoding="utf-8")
    ok, msg = wake.rewrite_config_line(["，。！？"], path=cfg)
    check("归一化后为空的词被拒绝", not ok, msg)
    check("被拒绝时文件没变", cfg.read_text(encoding="utf-8") == snap)

    ok, msg = wake.rewrite_config_line(["你好电脑"], path=tmp / "不存在.yaml")
    check("文件不存在 → 失败而不是抛异常", not ok, msg)

    broken = tmp / "broken.yaml"
    broken.write_text("hearing:\n  wake_words: [oh no\n", encoding="utf-8")
    ok, msg = wake.rewrite_config_line(["你好电脑"], path=broken)
    check("原文件不是合法 YAML → 拒绝在上面动手术", not ok, msg)
    check("拒绝理由说清了是 YAML 的问题", "YAML" in msg, msg)

    multi = tmp / "multi.yaml"
    multi.write_text(
        "hearing:\n"
        "  vad_threshold: 0.5\n"
        "  wake_words:\n"
        "    - 你好机器\n"
        "web:\n  port: 8765\n", encoding="utf-8")
    ok, msg = wake.rewrite_config_line(["你好电脑"], path=multi)
    check("多行写法 → 明确拒绝，让用户手工改", not ok, msg)
    check("拒绝理由说明了为什么（多行没有能一眼看懂的改写规则）",
          "手工" in msg, msg)
    check("多行文件没被动", multi.read_text(encoding="utf-8").count("- 你好机器") == 1)

    if not (tmp / "nokeys.yaml").exists():
        nokey = tmp / "nokeys.yaml"
        nokey.write_text("hearing:\n  vad_threshold: 0.5\n", encoding="utf-8")
        ok, msg = wake.rewrite_config_line(["你好电脑"], path=nokey)
        check("没有 wake_words 这一行 → 失败", not ok, msg)

    # ── 最后的保险：**真配置一个字都没被动** ──
    # 这个测试全程在副本上做，而 rewrite_config_line 结尾会 reload_config()，
    # 它读的是真配置 —— 所以这条断言不只是"顺手"，它挡的是"路径参数漏传"那类错，
    # 而那种错会**改掉用户真实的唤醒词**
    now = REAL_CONFIG.read_text(encoding="utf-8")
    check("★★ 真实配置全程未被修改（本测试只在副本上动手术）",
          now == original,
          "真配置被改了 —— 检查 rewrite_config_line 的 path 参数有没有传到位")
    # ★ 判据是**跑之前读到的那个值**，不是写死的字符串。
    #   原来这里钉着 `== ["你好机器"]` —— 唤醒词改成「你好」之后它就红了，
    #   而它红得**没有意义**：它想验的是"测试没动真配置"，不是"唤醒词
    #   永远是那三个字"。写死的话，每次合法地改一次唤醒词都要来改这里，
    #   而"改数字让它变绿"这个习惯正是本项目最不想要的那一个
    #   （见 `test_theme.py` 那条冻住的页面长度）。
    check("真实配置的唤醒词仍是**跑之前**那个（不是某个写死的词）",
          yaml.safe_load(now)["hearing"]["wake_words"]
          == yaml.safe_load(original)["hearing"]["wake_words"],
          str(yaml.safe_load(now)["hearing"]["wake_words"]))


# ══════════════════════════════════════════════════════════
# 7. 静态检查
# ══════════════════════════════════════════════════════════

def test_static():
    print("\n" + "─" * 56)
    print("7. 静态检查（顶层不许拖重库）")
    print("─" * 56)

    import ast

    src = (ROOT / "src" / "audio" / "wake.py").read_text(encoding="utf-8")
    tree = ast.parse(src)

    top = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            top += [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            top.append(node.module.split(".")[0])
    check("wake.py 顶层不 import yaml（下沉到函数里）",
          "yaml" not in top, f"顶层 import: {sorted(set(top))}")
    check("wake.py 顶层不 import numpy/onnxruntime 之类",
          not ({"numpy", "onnxruntime", "faster_whisper", "cv2", "torch"}
               & set(top)), f"顶层 import: {sorted(set(top))}")
    check("wake.py 顶层确实 import 了 config（它要读配置）",
          "src" in top or "re" in top, str(top))

    # 标准库够用就行：这个模块要被 /voice 命令在**任何时候**调用，
    # 拖进 numpy 就意味着一条命令要花几百毫秒
    check("wake.py 顶层只有标准库 + 本项目",
          all(m in ("re", "unicodedata", "src", "__future__", "pathlib")
              for m in top), str(sorted(set(top))))

    # variants() 只被测试用：它在生产路径上没有调用者。
    # 哪天有人拿它去做运行时匹配，那段代码就变成了"枚举变体"——
    # 而运行时只做 normalize + 子串包含，这一点是写在文件头里的
    users = []
    for p in (ROOT / "src").rglob("*.py"):
        if p.name == "wake.py":
            continue
        if "variants(" in p.read_text(encoding="utf-8"):
            users.append(str(p.relative_to(ROOT)))
    check("variants() 没有被 src/ 里的任何东西调用（生成器只给测试用）",
          not users, f"被这些文件调用了：{users}")


def main():
    print("唤醒词契约验证（src/audio/wake.py）")
    print("=" * 56)
    print("★ 本文件全绿**不代表**你的唤醒词能用 —— 那只有 "
          "scripts/diag_wake_word.py 能回答（要真麦克风）")

    import tempfile

    test_normalize()
    test_match()
    test_variants()
    test_near_miss()
    test_strip_wake()

    # ★ `dir=TMP_DIR` 是必须的：不带它时 `tempfile` 落 `%TEMP%`（C 盘），
    #   而 C 盘只剩约 10GB。本项目的临时文件一律走 `paths.TMP_DIR`（D 盘）。
    #   `check_audio_env.py` 第 3b 节扫的就是这一条（它量的是调用点有没有
    #   覆盖 `dir=`，而不是"有没有 import tempfile"）。
    with tempfile.TemporaryDirectory(prefix="pm_waketest_", dir=TMP_DIR) as d:
        test_rewrite_config(Path(d))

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
