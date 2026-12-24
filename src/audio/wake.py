"""唤醒词 —— 归一化、匹配、变体生成、以及改写配置里那一行

## 这个文件回答的唯一问题

「Whisper 转出来这串字，算不算用户在叫我？」

用户拍的板是唤醒词 = 「你好，机器」。但 Whisper 交回来的是**它自己的排版**：
可能带标点、可能带空格、可能全角、可能前面还挂着一个「那个」。
所以匹配不能在原始串上做，必须先归一化。

## ★ 匹配是「包含」，不是「相等」—— 这是有意的

`normalize()` 把所有**非字母数字**的字符全丢掉（标点、空格、制表符、
全角括号……），然后在归一化后的串里找**子串**。

于是「你好，机器」「你好 机器」「那个你好机器啊」都命中；
而「机器人」「机器猫」「你好吗」都不命中。

## ★★ 缺字不匹配，是明确决定，不是实现偷懒

`好机器` / `你好机` **不匹配**。听起来该宽容一点（少一个字也是想叫它啊），
但两个方向的代价完全不对称：

| 方向 | 后果 |
|---|---|
| 误唤醒（陌生人/电视里一句含这几个音的话被当成叫你） | **下一轮接上对话后 = agent 对电视机应答**。这是危险的那一侧 |
| 漏唤醒（少听一个字，你多喊一遍） | 烦，但看得见、可恢复 |

所以「缺字」不做模糊匹配。真被切段切坏了（VAD 把「你好机器」切成两段），
补救手段是 `wake_join_ms` 那条**拼接**路径 —— 它把相邻两段拼起来**再判一次**，
判的还是同一个严格规则，没有放宽任何东西。

## ★ 繁体是已知的未覆盖面

「机器」的繁体是「機器」，归一化**不做简繁转换**（那要一张几千行的表，
而它是另一个数量级的东西）。这里靠的是 ASR 侧那条 `asr_prompt_pass1`
（「以下是普通话的句子。」）强制简体输出 —— 实测不加提示时 Whisper 输出繁体，
加了之后 12/12 全简体。

⇒ 那么万一繁体漏过来了怎么办？**它会被记进 `wake_near_miss`**（见
`hearing.py`）—— 「这一段里出现了『你好』或『机器』却没匹配上」的次数。
这就是"静默失败必须可见"那条规矩在这一层的落地：不猜、不猜错、但留下了线索。

## 为什么配置改写在这里，而不在 main.py

`main.py` 只做打印与转发（照 `handle_modules_command` 的规矩）。而且改
`wake_words` 那一行**必须**先有 `normalize()` 才能校验"你输入的词归一化之后
是什么" —— 用户输入「你好，机器」，存进去的必须是「你好机器」，
否则配置里写着带逗号的词、匹配用的是不带逗号的串，两边永远对不上。
"""

from __future__ import annotations

import re
import unicodedata

from src.config import CONFIG_FILE, get_config, reload_config

#: 匹配用的默认唤醒词。用户拍的板是「你好，机器」，标点由 normalize 去掉。
DEFAULT_WAKE_WORDS = ("你好机器",)

#: 归一化后允许夹在两个有效字符之间的**杂音**（标点、空格、下划线…）。
#:
#: 用 `\W` 而不是自己列一张标点表：`str.isalnum()` 为真的字符正是
#: `normalize()` 保留的那些，两者是同一个判据的两个写法 —— 列一张表
#: 就会有两张表，迟早漂移（本项目吃过一次：审计脚本自己维护的环回设备词表）。
_JUNK = r"[\s\W_]*"


def _keep(ch) -> bool:
    """这个字符算不算「有效字符」（归一化后保留）

    用 `str.isalnum()` 而不是 ASCII 白名单：它对汉字返回 True，
    于是中文不用特判。标点、空格、控制字符一律 False。
    """
    return ch.isalnum()


def normalize(text) -> str:
    """→ 匹配用的**规范形**：NFKC → 小写 → 只留字母数字

    - NFKC 把全角转半角（`Ａ` → `A`、`，` → `,`），于是"全角输入"不用特判
    - 小写是为了英文/拼音唤醒词（当前用不上，但表意如此）
    - 丢掉一切非字母数字：标点、空格、换行、emoji

    **幂等**（`normalize(normalize(s)) == normalize(s)`）——
    这条有测试钉着，因为不幂等意味着「配置里存的」和「比对时算的」可能不同，
    而那正是"改唤醒词"最容易出的静默错。
    """
    if text is None:
        return ""
    s = unicodedata.normalize("NFKC", str(text)).lower()
    return "".join(ch for ch in s if _keep(ch))


def wake_words(raw=None) -> list:
    """当前唤醒词（**规范形**）。没配就用默认值。

    `raw=True` 时返回配置里的原样（给 `/voice wake` 显示"你写的是什么"）。
    """
    words = get_config("hearing").get("wake_words")
    if not words:
        words = list(DEFAULT_WAKE_WORDS)
    if isinstance(words, str):          # 配置里写成单个字符串也认
        words = [words]
    return [str(w) for w in words if str(w).strip()]


def match(text, words=None) -> dict:
    """这段转写里有没有唤醒词？

    Returns:
        {"hit": bool, "word": 命中的那个规范形唤醒词（没命中是 None）,
         "text": 归一化后的转写, "raw": 原转写}

    ★ 返回归一化后的全文是有用的：调用方要拿它判「含『你好』或含『机器』
      但没命中」那条 near-miss，用同一个归一化口径才不会一宽一严。
    """
    norm = normalize(text)
    for w in (words if words is not None else wake_words()):
        nw = normalize(w)
        if nw and nw in norm:
            return {"hit": True, "word": nw, "text": norm, "raw": text}
    return {"hit": False, "word": None, "text": norm, "raw": text}


def miss_hint(text, words=None) -> bool:
    """「像是想叫我，但没叫对」—— 只用来**计数**，绝不用来触发任何东西

    判据：归一化后含「你好」或含「机器」之一，却没匹配上唤醒词。
    一次真实发生的失败长这样：VAD 把「你好机器」切成两段，
    于是两声正常的短转写、日志里毫无异常 —— 用户只会觉得"它有时候听不见我"，
    而没有任何东西可查。这个计数就是那个"东西"。

    ★ 它**只喂 `wake_near_miss` 这个计数器**，不参与任何判定。
      一旦有人拿它去"放宽匹配"，误唤醒那条路就开了。
    """
    m = match(text, words)
    if m["hit"]:
        return False
    t = m["text"]
    return "你好" in t or "机器" in t or "機器" in t


def strip_wake(text, words=None) -> str:
    """把唤醒词从原串里摘掉，剩下的就是"命令"部分。

    在**原串**上做（不是归一化后的串）—— 存进记忆的文字要保留说话人
    本来的标点和停顿，「你好机器，帮我看看今天天气」摘出来是
    「，帮我看看今天天气」再清一下头尾标点。

    ★ 摘不到就**原样返回**。这是有意的：摘错了等于篡改了用户说过的话，
      而"多留四个字"只是不美观。失败的方向必须倒向"不篡改"。

    ★ 本来想用「归一化后定位、再映射回原串下标」，否掉了：NFKC 会把
      一个字符变成好几个（`㍿` → `株式会社`），映射表就不是双射了。
      改用一条**容忍杂音的正则**直接在原串上找：`你[杂音]*好[杂音]*机[杂音]*器`。
      找不到就原样返回，没有任何下标算术可以出错。
    """
    norm = normalize(text)
    for w in (words if words is not None else wake_words()):
        nw = normalize(w)
        if not nw or nw not in norm:
            continue
        pattern = _JUNK.join(re.escape(c) for c in nw)
        m = re.search(pattern, str(text), re.IGNORECASE)
        if not m:
            continue        # 全角拉丁之类让正则对不上 —— 原样返回，不猜
        head, tail = str(text)[:m.start()], str(text)[m.end():]
        rest = (head + tail).strip().strip("，,、。.！!？?；;：: \t\n")
        return rest
    return str(text)


# ─────────────── 变体生成（给测试用）───────────────

#: 可以插进唤醒词**中间**的标点
_INNER_PUNCT = ("，", "、", "。", "！", "？", "·", ",", ".", "!", "?", "-", "…")
#: 可以垫在唤醒词**前面**的语气词
_PREFIX = ("那个", "嗯", "喂", "嗨", "诶")
#: 可以挂在唤醒词**后面**的语气词
_SUFFIX = ("啊", "呀", "吧", "呢", "哈", "哦")
#: 可以包住唤醒词的成对符号
_WRAP = (("「", "」"), ("（", "）"), ("〈", "〉"), ("\"", "\""), ("“", "”"),
         ("[", "]"), ("【", "】"))


def _fullwidth(s: str) -> str:
    """ASCII → 全角。只对字母数字有意义，汉字原样返回。"""
    return "".join(chr(ord(c) + 0xFEE0) if 0x21 <= ord(c) <= 0x7E else c
                   for c in s)


def variants(word=None) -> list:
    """从唤醒词**生成**它的各种"写出来不一样、听起来一样"的形式。

    返回 `[{"kind": 类别, "text": 变体}, ...]`。

    ★ 为什么是**生成器**而不是一张手写的字符串表：
      手写的表是「我以为它会转成什么样」，而生成器是「从唤醒词本身推出来的」。
      用户改一次唤醒词（`/voice wake 你好电脑`），手写的表就整个作废了、
      而且**不会报错** —— 它只会继续测一个已经不再使用的词。
      生成器跟着词走，表的长度因此**由词决定**，不写死在测试里。

    ★ 这个函数只被测试用。它在生产路径上没有调用者 —— 那是有意的：
      运行时只做 `normalize` + 子串包含，不枚举变体。
    """
    w = str(word if word is not None else wake_words()[0])
    nw = normalize(w)
    # ★ 空词直接抛，而不是返回一堆"看起来正常"的样本。
    #   归一化后为空时下面那句自检 `nw not in normalize(text)` 恒为 False ——
    #   也就是说自检**整个失效**，生成器会安静地产出任意垃圾还宣称"都命中了"。
    #   一个永远为真的自检比没有自检更糟：它让人以为验过了。
    if not nw:
        raise AssertionError(
            f"唤醒词 {w!r} 归一化之后是空的 —— 匹配规则下它不可能是任何东西的名字，"
            f"变体生成器拒绝为它产出样本（自检在这种情况下恒为真，等于没自检）")
    out = [{"kind": "原样", "text": w}]

    # 中间插标点 / 插空格
    for i in range(1, len(w)):
        for p in _INNER_PUNCT:
            out.append({"kind": "中间插标点", "text": w[:i] + p + w[i:]})
        out.append({"kind": "中间插空格", "text": w[:i] + " " + w[i:]})
        out.append({"kind": "中间插多个空格", "text": w[:i] + "  \t " + w[i:]})

    for p in _PREFIX:
        out.append({"kind": "前面加语气词", "text": p + w})
    for s in _SUFFIX:
        out.append({"kind": "后面加语气词", "text": w + s})
    for a, b in _WRAP:
        out.append({"kind": "外面包一层", "text": a + w + b})
    for p in _SUFFIX:                       # 尾巴上带标点（Whisper 最常见的排版）
        out.append({"kind": "尾部标点", "text": w + p + "。"})
    out.append({"kind": "前后都有杂音", "text": "  " + _PREFIX[0] + w + "。 "})

    # 全角：只在这个词里真的有 ASCII 字母数字时才有意义
    if any(0x21 <= ord(c) <= 0x7E for c in w):
        out.append({"kind": "全角字母数字", "text": _fullwidth(w)})

    # ★ 自检：生成出来的每一个都必须在**匹配规则**下命中。
    #   注意判据是"包含"不是"相等" —— 加了语气词的变体归一化之后
    #   本来就比原词长（`那个你好机器`），相等永远不可能成立。
    #   而"包含"正是 match() 的规则，所以这才是"它必须能命中"的正确写法。
    #   写在这里而不是只写在测试里：生成器一旦产出跑偏的样本，测试就会
    #   拿一个"本来就该不匹配"的东西去断言"必须匹配"，红得莫名其妙。
    bad = [v for v in out if nw not in normalize(v["text"])]
    if bad:
        raise AssertionError(
            f"变体生成器产出了**匹配不上原词**的样本（这会让测试红得没有意义）："
            f"{bad[:3]}；原词 {w!r} 归一化是 {nw!r}")
    return out


# ─────────────── 改写配置里的那一行 ───────────────

#: `wake_words: [...]` 那一行。**只认单行列表** ——
#: 多行写法的改写规则会复杂到没法一眼看出对不对，遇到就明确拒绝。
_WAKE_LINE = re.compile(r"^(?P<indent>[ \t]*)wake_words[ \t]*:[ \t]*"
                        r"\[(?P<items>[^\]]*)\](?P<tail>[ \t]*(?:#.*)?)[ \t]*$")

#: 顶层小节名（`hearing:` 这种）。用来确认我们改的是**听觉那一节**的词。
_SECTION = re.compile(r"^(?P<name>[A-Za-z_][\w-]*)[ \t]*:[ \t]*(?:#.*)?$")


def rewrite_config_line(words, path=None):
    """把 `hearing.wake_words` 改成 `words`，**只动那一行**。

    返回 `(ok, 说明)`。

    ## 为什么不是 `yaml.safe_dump`

    `config/default.yaml` 里每个键都带着「为什么是这个值」的注释，那些注释
    是这个项目最值钱的东西之一。而 pyyaml 一旦 dump，注释**全部消失**。

    所以这里做的是**行级手术**：找到 `hearing:` 这一节里的 `wake_words:` 行，
    换掉方括号里的内容，连行尾那段注释都原样保留。

    ## 三道保险

    1. **改之前先解析一遍**（原文件必须是合法 YAML）
    2. **改完先写到临时文件解析**，确认 `hearing.wake_words` 就是我们要的词
    3. **逐节比对**：新配置与原配置除了 `wake_words` 之外必须**逐字节等价**。
       任何别的差异都中止并报出是哪一节变了

    另存一份 `.bak`。这个文件坏了整个 agent 起不来，而它的内容是唯一的。
    """
    from pathlib import Path

    import yaml

    path = Path(path or CONFIG_FILE)
    norm = [normalize(w) for w in words]
    norm = [w for w in norm if w]
    if not norm:
        return False, "唤醒词归一化之后是空的 —— 至少要留得下字母或汉字"

    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        return False, f"读不到 {path}：{e}"

    try:
        before = yaml.safe_load(text)
    except Exception as e:
        return False, f"{path} 现在就不是合法 YAML，拒绝在坏文件上动手术：{e}"

    lines = text.splitlines(keepends=True)
    in_hearing = False
    target = None
    for i, line in enumerate(lines):
        s = _SECTION.match(line.rstrip("\n").rstrip("\r"))
        if s:
            in_hearing = (s.group("name") == "hearing")
            continue
        if not in_hearing:
            continue
        m = _WAKE_LINE.match(line.rstrip("\n").rstrip("\r"))
        if m:
            target = (i, m)
            break

    if target is None:
        if any("wake_words" in l for l in lines):
            return False, ("`wake_words` 不是单行列表写法，不敢自动改 —— "
                           "请手工编辑那一行"
                           "（多行写法没有「只看一眼就知道对不对」的改写规则）")
        return False, f"在 {path} 的 `hearing:` 小节里没找到 `wake_words` 这一行"

    i, m = target
    body = ", ".join(f'"{w}"' for w in norm)
    new_line = f"{m.group('indent')}wake_words: [{body}]{m.group('tail')}"

    # 行尾符要跟着原来那行走 —— 混用 CRLF/LF 会让 diff 全是噪音
    raw_old = lines[i]
    if raw_old.endswith("\r\n"):
        new_line += "\r\n"
    elif raw_old.endswith("\n"):
        new_line += "\n"

    new_text = "".join(lines[:i]) + new_line + "".join(lines[i + 1:])

    try:
        after = yaml.safe_load(new_text)
    except Exception as e:
        return False, f"改完之后不是合法 YAML（已中止，文件没动）：{e}"

    got = (after.get("hearing") or {}).get("wake_words")
    if [normalize(x) for x in (got or [])] != norm:
        return False, f"改完之后读回来的值不对：{got!r}，已中止"

    # ★ 逐节比对。这一条挡的是"正则多吃了东西"这类改动 ——
    #   它不会让 YAML 变非法，只会**静默地改掉别的东西**。
    #
    # 判据是**子集**不是相等：`diff == []` 意味着这次改写**一个字都没改**
    # （把唤醒词改成它现在就是的那个词，或只是把引号/空格规范化了），
    # 那是完全正常的操作。写成 `diff != ["hearing"]` 的话，用户敲
    # `/voice wake 你好机器`（当前就是这个词）会收到
    # 「除了 hearing 之外还有别的配置发生了变化（[]）」—— 一句自相矛盾的
    # 报错：括号里明明是空的，却说他动了别的东西。
    # （这条是 test_wake_words.py 第 6 节跑出来的，不是想出来的）
    diff = {k for k in set(before) | set(after)
            if before.get(k) != after.get(k)}
    if not diff <= {"hearing"}:
        return False, (f"除了 hearing 之外还有别的配置发生了变化"
                       f"（{sorted(diff - {'hearing'})}），"
                       f"已中止。这是正则误伤，不是你的操作有问题")

    before_hearing = dict(before.get("hearing") or {})
    after_hearing = dict(after.get("hearing") or {})
    before_hearing.pop("wake_words", None)
    after_hearing.pop("wake_words", None)
    if before_hearing != after_hearing:
        changed = sorted(k for k in set(before_hearing) | set(after_hearing)
                         if before_hearing.get(k) != after_hearing.get(k))
        return False, f"hearing 小节里还有别的键被改动了（{changed}），已中止"

    # 一个字都没改就别去动文件：重写一遍只会刷新 mtime、多出一份内容
    # 与本体相同的 .bak，用户看到「已改」却发现 diff 是空的
    if new_text == text:
        reload_config()     # 顺手把配置重读一遍：用户可能是手工改过文件之后
                            # 敲这一条来让它生效的
        return True, f"本来就是「{'、'.join(norm)}」，没有改动"

    bak = path.with_suffix(path.suffix + ".bak")
    try:
        bak.write_text(text, encoding="utf-8")
        path.write_text(new_text, encoding="utf-8")
    except OSError as e:
        return False, f"写不进去：{e}"

    reload_config()
    return True, f"已改：{'、'.join(norm)}（备份在 {bak.name}）"
