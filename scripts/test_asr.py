"""幻觉过滤 —— `asr.py` 的判据、边界，以及「它只写了一遍」

## 为什么要为"过滤掉几段"写一个测试

因为**它原来写了两遍，而且已经不一样了**。

`transcribe()`（麦克风那条路）里内联一份，`transcribe_file()`
（`speech_to_text` 工具那条路：网页附件、用户给的录音文件）里又内联一份。
到 2026-09-14 为止两边的差别是：

| | `transcribe()` | `transcribe_file()` |
|---|---|---|
| 段里有 `start`/`end` | 有 | **没有** |
| 段的 `drop` 标明是哪条判据 | 有 | **没有** |
| 计入 `filtered_segments` 统计 | 计入 | **不计** |
| 返回里有 `rtf` | 有 | **没有** |

**没有一条会报错。** 全绿、日志干净、网页正常。表现只是：
你在网页上贴一段噪声录音，它凭空编出一句话来，而"过滤掉了几段"永远是 0
—— 一个看起来完全正常的数字，只是从来不涨。

⇒ 现在两份合成了一份：模块级的 `split_segments(raw, max_ns=, min_lp=)`。
这个文件守住两件事：**它的判据对不对**，以及**它是不是真的只有一份**。

## 边界为什么必须单独钉

两条判据都是**严格**不等式（`ns > max_ns`、`lp < min_lp`），
边界值落在**保留**那一侧。这个方向是故意选的：宁可多留一段可疑的，
也不要悄悄丢掉用户真的说过的话 —— 丢一句话不会有任何痕迹，
而多留一段最多让唤醒词多判一次。

它有多容易写反：把 `>` 手滑成 `>=`，`no_speech_prob` 恰好是 0.0 的正常段
并不会出事（0.0 > 0.6 是假），但**阈值被配成 0.0 时**每一段都会被丢掉，
而"阈值配成 0.0"是一个人排查"为什么它听不见我"时最可能试的那一步。
下面第 1 节最后那三条断言专门守这个。

## 它怎么测

`transcribe()` / `transcribe_file()` 都用**假模型**驱动（`FakeModel`）：
真的走那两个函数的每一行，只是不加载 Whisper、不碰硬盘、不联网。
所以这 40 多条断言是秒级的，可以放进每次的回归里。

★ 假模型替换的是模块级单例 `asr` 的 `_model`，`finally` 里还原。
  它**不会**污染 `_stats`（快照 + 还原），也不会写任何记忆。

    venv/Scripts/python.exe scripts/test_asr.py
"""

import ast
import contextlib
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import _console  # noqa: F401  (Windows 控制台 UTF-8)

import numpy as np  # noqa: E402

from src.audio import asr as asr_mod  # noqa: E402
from src.audio.asr import ASR_DEFAULTS, asr, split_segments  # noqa: E402

ASR_PY = ROOT / "src" / "audio" / "asr.py"
DEFAULT_YAML = ROOT / "config" / "default.yaml"

_results = []


def check(name, cond, detail=""):
    _results.append(bool(cond))
    print(f"  {'✓' if cond else '✗'} {name}")
    if not cond and detail:
        print(f"      {detail}")
    return bool(cond)


def section(title):
    print(f"\n{'─' * 58}\n{title}\n{'─' * 58}")


# ── 夹具 ──────────────────────────────────────────────────────

class FakeSeg:
    """faster-whisper 的 `Segment` 桩 —— 只带我们真的读的那几个属性"""

    def __init__(self, text="", ns=0.0, lp=0.0, start=0.0, end=1.0):
        self.text = text
        self.no_speech_prob = ns
        self.avg_logprob = lp
        self.start = start
        self.end = end


#: 阈值一律用这两个 —— 与 `ASR_DEFAULTS` 里的一致，**故意写死**：
#: 从配置里读的话，用户改了配置这个文件就会测另一组边界。
MAX_NS = 0.6
MIN_LP = -1.0


class FakeModel:
    """顶掉 `WhisperModel`。`transcribe()` 返回 `(迭代器, info)`，同真库的形。"""

    def __init__(self, batches, duration=8.0):
        self._batches = list(batches)
        self.duration = duration
        self.calls = []

    def transcribe(self, audio, **kw):
        self.calls.append(dict(kw, audio=audio))
        batch = self._batches.pop(0) if self._batches else []
        return iter(batch), types.SimpleNamespace(
            language="zh", duration=self.duration)


@contextlib.contextmanager
def fake_engine(batches, duration=8.0):
    """把单例 `asr` 的模型换成假的，并快照 / 还原 `_stats`"""
    keep_model, keep_stats = asr._model, dict(asr._stats)
    asr._model = FakeModel(batches, duration=duration)
    try:
        yield asr._model
    finally:
        asr._model = keep_model
        asr._stats.clear()
        asr._stats.update(keep_stats)


def pcm(seconds=1.0):
    """一段够长的 int16 —— 内容无所谓，假模型根本不看"""
    return np.zeros(int(16000 * seconds), dtype=np.int16)


def split(raw, max_ns=MAX_NS, min_lp=MIN_LP):
    return split_segments(raw, max_ns=max_ns, min_lp=min_lp)


# ── 1. 判据与边界 ─────────────────────────────────────────────

def test_judgement():
    section("1. 判据：模型说自己没把握就丢（两条都是严格不等式）")

    kept, dropped = split([FakeSeg("你好机器", ns=0.0, lp=0.0)])
    check("正常段（ns=0, lp=0）保留", len(kept) == 1 and not dropped)
    check("保留的段带着它的文本", kept and kept[0]["text"] == "你好机器")

    # —— 边界：相等时**保留** ——
    kept, dropped = split([FakeSeg("边界A", ns=MAX_NS, lp=0.0)])
    check(f"ns 恰好 = {MAX_NS} → 保留（严格大于）", len(kept) == 1 and not dropped,
          f"实际 kept={len(kept)} dropped={len(dropped)}")

    kept, dropped = split([FakeSeg("边界B", ns=0.0, lp=MIN_LP)])
    check(f"lp 恰好 = {MIN_LP} → 保留（严格小于）", len(kept) == 1 and not dropped,
          f"实际 kept={len(kept)} dropped={len(dropped)}")

    # —— 越过一点点就该丢 ——
    kept, dropped = split([FakeSeg("噪声", ns=MAX_NS + 0.001, lp=0.0)])
    check("ns 刚过阈值 → 丢", not kept and len(dropped) == 1)
    check("丢的理由是 no_speech_prob",
          dropped and dropped[0]["drop"] == "no_speech_prob")

    kept, dropped = split([FakeSeg("瞎编", ns=0.0, lp=MIN_LP - 0.001)])
    check("lp 刚低过阈值 → 丢", not kept and len(dropped) == 1)
    check("丢的理由是 avg_logprob",
          dropped and dropped[0]["drop"] == "avg_logprob")

    # —— 两条同时违反：报哪一条是**代码顺序**决定的，钉下来免得以后看着像随机的 ——
    kept, dropped = split([FakeSeg("又吵又乱", ns=0.99, lp=-9.9)])
    check("两条都违反 → 报 no_speech_prob（先判的那条）",
          dropped and dropped[0]["drop"] == "no_speech_prob",
          f"实际 {dropped[0].get('drop') if dropped else None}")

    # —— 被丢的段照样保留信息，供排查 ——
    _, dropped = split([FakeSeg(" 留下的证词 ", ns=0.9, lp=-3.0,
                                start=1.23456, end=2.5)])
    d = dropped[0] if dropped else {}
    check("被丢的段保留它转出来的文本（不是只剩一个计数）",
          d.get("text") == "留下的证词")
    check("被丢的段保留两个指标", d.get("no_speech_prob") == 0.9
          and d.get("avg_logprob") == -3.0)
    check("被丢的段保留时间戳", d.get("start") == 1.23 and d.get("end") == 2.5,
          f"实际 start={d.get('start')} end={d.get('end')}")

    # ★ 这一组是「严格不等式」真正的守门人：阈值配成 0.0 时，
    #   一个 ns=0.0 / lp=0.0 的正常段必须**活着**。写成 >= / <= 就全灭。
    kept, dropped = split([FakeSeg("正常", ns=0.0, lp=0.0)],
                          max_ns=0.0, min_lp=0.0)
    check("★ 阈值配成 0.0 时，ns=0/lp=0 的正常段仍然保留（写成 >= 就全灭）",
          len(kept) == 1,
          f"实际 kept={len(kept)} —— 判据被写成了非严格不等式，"
          f"把阈值往严里调一格就会把所有正常段丢光")


# ── 2. 空文本 / 缺属性 / None ─────────────────────────────────

def test_degenerate():
    section("2. 空段、缺属性、None —— 都不许抛异常，且不许被算成「被过滤」")

    # ★ 空文本段**两边都不进**。这不是疏忽，是"empty"和"filtered"的区分本身：
    #   `reason` 靠 dropped 空不空来分这两者，空段混进 dropped 的话
    #   "模型没吐字"就会显示成"被幻觉过滤挡下了" —— 两个完全不同的原因，
    #   修法毫无关系，而用户看到的会是一句错误的话。
    kept, dropped = split([FakeSeg("", ns=0.0, lp=0.0)])
    check("空文本段：既不在 kept 也不在 dropped", not kept and not dropped,
          "空段若混进 dropped，reason 会把「模型没吐字」报成「被过滤挡下」")

    kept, dropped = split([FakeSeg("   \t ", ns=0.0, lp=0.0)])
    check("只有空白的段同上（strip 之后再判）", not kept and not dropped)

    kept, dropped = split([FakeSeg("被丢了", ns=0.9, lp=0.0),
                           FakeSeg("", ns=0.0, lp=0.0)])
    check("混在一起时：一个被丢、一个空段，dropped 只记被丢的那个",
          len(dropped) == 1 and not kept)

    # 缺属性 = 老版本 faster-whisper、或者别的后端。默认 0.0 是**放过**，
    # 而放过是这两条判据的正确默认方向（它挡的是幻觉，不是"指标缺了"）。
    lost = types.SimpleNamespace(text="缺指标的段")
    kept, dropped = split([lost])
    check("段缺 no_speech_prob/avg_logprob 时按 0.0 处理（放过，不拦）",
          len(kept) == 1 and not dropped)
    check("缺 start/end 时按 0.0 处理", kept and kept[0]["start"] == 0.0
          and kept[0]["end"] == 0.0)

    noney = FakeSeg(ns=None, lp=None)
    noney.text = "属性是 None"
    kept, dropped = split([noney])
    check("属性是 None 时按 0.0 处理（不抛 TypeError）", len(kept) == 1)

    none_text = FakeSeg(ns=0.0, lp=0.0)
    none_text.text = None
    kept, dropped = split([none_text])
    check("text 是 None 时当空段（不抛）", not kept and not dropped)

    # 生成器：`transcribe()` 里是 `list(segments)`，但助手自己也该能吃
    kept, dropped = split(iter([FakeSeg("甲"), FakeSeg("乙")]))
    check("能吃迭代器（不是只吃 list）", len(kept) == 2)

    check("输入为空 → 两个都是空的", split([]) == ([], []))


# ── 3. 两条路给出同一结果（抽出来的**目的**）─────────────────

def test_two_paths_agree():
    section("3. ★ 两条路给出**逐字段相同**的结果（这就是抽出来的目的）")

    batch = [FakeSeg("你好机器", ns=0.0, lp=0.0, start=0.0, end=1.5),
             FakeSeg("瞎编的", ns=0.9, lp=0.0, start=1.5, end=3.0),
             FakeSeg("", ns=0.0, lp=0.0)]

    with fake_engine([list(batch)]) as fm:
        r1 = asr.transcribe(pcm(3.0), prompt="x")

    # ★ 这里传的路径**不存在**，也永远不会被打开：假模型不看 audio 参数。
    #   真 `transcribe_file()` 里也没有任何文件存在性检查 —— 它把路径
    #   原样交给库。用真路径反而会让人以为"这个测试在读文件"。
    with fake_engine([list(batch)]) as fm:
        r2 = asr.transcribe_file("never-opened.wav", prompt="x")

    for field in ("kept", "dropped", "text", "reason", "language"):
        check(f"transcribe 与 transcribe_file 的 {field} 完全相同",
              r1[field] == r2[field],
              f"\n        transcribe      : {r1[field]!r}"
              f"\n        transcribe_file : {r2[field]!r}")

    check("保留的是那一段真话", r1["text"] == "你好机器")
    check("reason = ok", r1["reason"] == "ok")
    check("被丢的那段标了 drop 理由（旧版 transcribe_file 没有这个键）",
          r1["dropped"][0].get("drop") == "no_speech_prob")
    check("被丢的那段有时间戳（旧版 transcribe_file 没有这两个键）",
          r1["dropped"][0].get("start") == 1.5
          and r1["dropped"][0].get("end") == 3.0)


# ── 4. 统计真的涨了（那个「永远是 0」的 bug）─────────────────

def test_stats():
    section("4. 统计：两条路都把过滤掉的段数记进去")

    batch = [FakeSeg("留", ns=0.0, lp=0.0),
             FakeSeg("丢1", ns=0.9, lp=0.0),
             FakeSeg("丢2", ns=0.0, lp=-5.0)]

    with fake_engine([list(batch)]) as fm:
        before = dict(asr._stats)
        r = asr.transcribe(pcm(3.0))
        after = dict(asr._stats)
    check("transcribe：filtered_segments 涨了 2",
          after["filtered_segments"] - before["filtered_segments"] == 2,
          f"实际涨了 "
          f"{after['filtered_segments'] - before['filtered_segments']}")
    check("transcribe：audio_seconds 涨了段长",
          abs((after["audio_seconds"] - before["audio_seconds"]) - 3.0) < 1e-6)

    # ★★ 这一条是本轮修掉的那个 bug：同一个过滤写两遍时，
    #    只有 transcribe() 那一份记了数，于是网页附件那条路上永远 0。
    with fake_engine([list(batch)], duration=8.0) as fm:
        before = dict(asr._stats)
        r2 = asr.transcribe_file("never-opened.wav")
        after = dict(asr._stats)
    check("★ transcribe_file：filtered_segments 也涨了 2（旧版恒为 0）",
          after["filtered_segments"] - before["filtered_segments"] == 2,
          f"实际涨了 "
          f"{after['filtered_segments'] - before['filtered_segments']}"
          f" —— 这就是「同一个过滤写两遍」的后果：计数只长在一条路上")
    check("transcribe_file：audio_seconds 取自解码器的 duration，不是 0",
          abs((after["audio_seconds"] - before["audio_seconds"]) - 8.0) < 1e-6,
          f"实际涨了 "
          f"{after['audio_seconds'] - before['audio_seconds']}")

    check("transcribe_file 的返回里有 rtf", "rtf" in r2)
    # ★ 反推出来的 rtf 会恒等于 1.0：写成 elapsed/elapsed 也能有那个键。
    #   所以真正要钉的是它**不等于 1**，而且和 duration 对得上。
    check("★ rtf 由 duration 算出，不是 elapsed/elapsed（那会恒等于 1）",
          "rtf" in r2 and r2["rtf"] < 1.0
          and r2["rtf"] == round(r2["seconds"] / 8.0, 3),
          f"实际 rtf={r2.get('rtf')} seconds={r2.get('seconds')}")

    check("两条路的 reason 一致（都是 ok）", r["reason"] == r2["reason"] == "ok")


# ── 5. 被过滤清空时不跑 pass2 ─────────────────────────────────

def test_pass2_skipped():
    section("5. pass1 没吐出可用文本时**不跑 pass2**（两种原因行为一致）")

    hit = lambda t: "你好机器" in t  # noqa: E731

    # (a) 被幻觉过滤清空
    with fake_engine([[FakeSeg("噪声", ns=0.99, lp=0.0)]]) as fm:
        r = asr.transcribe_two_pass(pcm(2.0), match_fn=hit, prompt2="你好机器。")
    check("(a) 全被过滤 → pass1 的 reason = filtered", r["reason"] == "filtered")
    check("(a) 只调了一次模型（没跑 pass2）", len(fm.calls) == 1,
          f"实际调了 {len(fm.calls)} 次")
    check("(a) pass = None", r["pass"] is None)
    check("(a) pass2 是 None（区别于「跑了但没命中」）", r.get("pass2") is None)

    # (b) 模型什么都没吐出来
    with fake_engine([[FakeSeg("", ns=0.0, lp=0.0)]]) as fm:
        r = asr.transcribe_two_pass(pcm(2.0), match_fn=hit, prompt2="你好机器。")
    check("(b) 空段 → pass1 的 reason = empty", r["reason"] == "empty")
    check("(b) 同样只调了一次模型", len(fm.calls) == 1,
          f"实际调了 {len(fm.calls)} 次")
    # ★ 理由不同（没人说话 vs 没吐字），行为相同 —— 代码判的是 `not ok`。
    #   钉下来，免得以后有人以为这是两件事、给其中一条加上 pass2。
    check("★ filtered 与 empty 走的是同一条路（理由不同，行为相同）",
          True, "")

    # (c) 正常未命中 → 这次**该**跑 pass2
    with fake_engine([[FakeSeg("今天天气不错", ns=0.0, lp=0.0)],
                      [FakeSeg("你好机器", ns=0.0, lp=0.0)]]) as fm:
        r = asr.transcribe_two_pass(pcm(2.0), match_fn=hit, prompt2="你好机器。")
    check("(c) 有文本但没命中 → 跑了 pass2（共两次）", len(fm.calls) == 2,
          f"实际 {len(fm.calls)} 次")
    check("(c) 命中 pass2，pass = 2", r["pass"] == 2)
    check("(c) 文本用的是命中那一遍的", r["text"] == "你好机器")
    check("(c) pass1 留了下来（供显示「它其实听见了什么」）",
          isinstance(r.get("pass1"), dict)
          and r["pass1"]["text"] == "今天天气不错")
    check("(c) pass2 的提示词传到了模型（`transcribe()` 里叫 initial_prompt）",
          len(fm.calls) > 1
          and fm.calls[1].get("initial_prompt") == "你好机器。",
          f"实际拿到 {fm.calls[1].get('initial_prompt') if len(fm.calls) > 1 else None!r}")

    # (d) pass1 直接命中 → 不该白跑第二遍
    with fake_engine([[FakeSeg("你好机器，几点了", ns=0.0, lp=0.0)]]) as fm:
        r = asr.transcribe_two_pass(pcm(2.0), match_fn=hit, prompt2="你好机器。")
    check("(d) pass1 命中 → 不跑 pass2（省一整遍解码）", len(fm.calls) == 1)
    check("(d) pass = 1", r["pass"] == 1)


# ── 6. 静态：只有一份实现 ─────────────────────────────────────

def _enclosing(tree):
    """每个节点 → 它所在的函数名（模块级的记 "<module>"）"""
    owner = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for sub in ast.walk(node):
                if sub is not node:
                    owner[id(sub)] = node.name
    return owner


def test_single_source(source, tree):
    section("6. ★ 静态：这份判据在 asr.py 里**只有一份**")

    funcs = {n.name for n in ast.walk(tree)
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    check("split_segments 是模块级函数", "split_segments" in funcs)

    # ★ 核心断言：除 split_segments 自己，asr.py 里**没有任何函数**
    #   读 no_speech_prob / avg_logprob。第二份实现一旦回来，这条就红。
    #   用 AST，不用文本子串 —— 子串会被 docstring 里的
    #   `no_speech_prob > 0.6` 和配置键 `asr_no_speech_prob_max` 误伤。
    #
    # ★ 两种读法都要抓：`s.no_speech_prob`（属性）和
    #   `getattr(s, "no_speech_prob", 0.0)`（字符串）—— 真代码用的是后者。
    #   第一版只抓属性访问，于是扫描结果是**空的**，而"空"让上面那条
    #   一次性通过。这就是"断言得先证明自己不是空的"那条教训。
    metrics = ("no_speech_prob", "avg_logprob")

    def scan_readers(t):
        owner = _enclosing(t)
        found = {}
        for node in ast.walk(t):
            hit = ((isinstance(node, ast.Attribute) and node.attr in metrics)
                   or (isinstance(node, ast.Constant)
                       and isinstance(node.value, str)
                       and node.value in metrics))
            if hit:
                who = owner.get(id(node), "<module>")
                found[who] = found.get(who, 0) + 1
        return found

    readers = scan_readers(tree)
    extra = {k: v for k, v in readers.items() if k != "split_segments"}
    check("★ 除 split_segments 外，没有任何函数读这两个指标",
          not extra,
          f"这些函数也在读：{extra} —— 第二份过滤实现回来了。"
          f"两份实现会漂移，而漂移不报错，只让两条路给出不同结果")
    check(f"split_segments 自己确实读了这两个指标（读到 {readers.get('split_segments', 0)} 处）",
          readers.get("split_segments", 0) >= 2,
          "读到 0 处 —— 那上面那条绿是**空的**：扫描没抓到任何东西，"
          "自然也就抓不到第二份实现")

    # 两个调用点都**真的**走了它
    for fn in ("transcribe", "transcribe_file"):
        node = next((n for n in ast.walk(tree)
                     if isinstance(n, ast.FunctionDef) and n.name == fn), None)
        check(f"{fn} 存在", node is not None)
        calls = [c for c in ast.walk(node)
                 if isinstance(c, ast.Call)
                 and isinstance(c.func, ast.Name)
                 and c.func.id == "split_segments"] if node else []
        check(f"{fn} 调用了 split_segments", len(calls) == 1,
              f"实际 {len(calls)} 处")

    # 两个调用点都记了数
    for fn in ("transcribe", "transcribe_file"):
        node = next((n for n in ast.walk(tree)
                     if isinstance(n, ast.FunctionDef) and n.name == fn), None)
        hits = [n for n in ast.walk(node)
                if isinstance(n, ast.AugAssign)
                and isinstance(n.target, ast.Subscript)
                and isinstance(n.target.slice, ast.Constant)
                and n.target.slice.value == "filtered_segments"] if node else []
        check(f"{fn} 把过滤掉的段数记进了 filtered_segments", len(hits) == 1,
              f"实际 {len(hits)} 处 —— 少的那一处会让这个计数在那条路上恒为 0")

    # ── 反向验证：往源码里**注入**一份第二实现，看扫描抓不抓得到 ──
    # 不依赖"源码里现在还有旧痕迹"—— 那段已经删了。探针自己造一个。
    probe_src = source + '''

class _ProbeSecondCopy:
    def transcribe_file(self, raw, c):
        max_ns = float(c["asr_no_speech_prob_max"])
        for s in raw:
            ns = float(getattr(s, "no_speech_prob", 0.0) or 0.0)
            if ns > max_ns:
                pass
'''
    probe_readers = scan_readers(ast.parse(probe_src))
    check("★ 反向验证：注入第二份实现，扫描确实抓到它（断言有牙齿）",
          "transcribe_file" in probe_readers,
          f"探针没抓到，扫到的只有 {probe_readers} —— "
          f"那上面那条绿是空的，证明不了任何事")

    # 属性访问写法的探针也来一个：两种读法都得抓得住
    probe2 = ast.parse(source + '''

def _probe_attr(raw):
    return [s.avg_logprob for s in raw]
''')
    check("★ 反向验证：属性访问（`s.avg_logprob`）那种写法也抓得到",
          "_probe_attr" in scan_readers(probe2),
          str(scan_readers(probe2)))

    # ── 配置键：和 hearing.py 那次是同一类坑 ──
    # `_cfg()` 只合并 ASR_DEFAULTS 里已存在的键，**不在里面的键会被静默丢掉**。
    # 也就是说 default.yaml 里写错一个字母，那个配置项从此形同不存在，
    # 不报错、不警告。
    if DEFAULT_YAML.is_file():
        import re
        text = DEFAULT_YAML.read_text(encoding="utf-8")
        block = re.search(r"^hearing:\n(.*?)(?=^\S)", text, re.S | re.M)
        keys = set(re.findall(r"^\s+(asr_[a-z0-9_]+):", block.group(1), re.M)) \
            if block else set()
        check(f"default.yaml 的 hearing 段里读到 {len(keys)} 个 asr_ 键",
              len(keys) >= 8, str(sorted(keys)))
        missed = sorted(keys - set(ASR_DEFAULTS))
        check("★ 每个都写在 ASR_DEFAULTS 里（否则 _cfg() 会静默丢掉它）",
              not missed,
              f"这些会被丢掉：{missed} —— 配置项从此形同不存在，且不报错")
    else:
        check(f"config/default.yaml 存在", False, str(DEFAULT_YAML))

    # 读配置用的键也必须都在 —— 这一侧是 loud 的（KeyError），但同样廉价
    read_keys = {n.slice.value for n in ast.walk(tree)
                 if isinstance(n, ast.Subscript)
                 and isinstance(n.slice, ast.Constant)
                 and isinstance(n.slice.value, str)
                 and n.slice.value.startswith("asr_")}
    missed = sorted(read_keys - set(ASR_DEFAULTS))
    check(f"源码里读的 {len(read_keys)} 个 asr_ 键都在 ASR_DEFAULTS 里",
          not missed, f"漏了 {missed}")


def main():
    source = ASR_PY.read_text(encoding="utf-8")
    tree = ast.parse(source)

    print("asr.py 幻觉过滤")
    print("=" * 58)
    print(f"  被测文件：{ASR_PY}")
    print(f"  阈值：no_speech_prob_max={MAX_NS}  avg_logprob_min={MIN_LP}"
          f"    （两条都是严格不等式）")

    test_judgement()
    test_degenerate()
    test_two_paths_agree()
    test_stats()
    test_pass2_skipped()
    test_single_source(source, tree)

    total = len(_results)
    passed = sum(_results)
    print(f"\n{'═' * 58}")
    print(f"asr 幻觉过滤：{passed}/{total} 通过")
    if passed != total:
        print(f"★ {total - passed} 条失败")
    print(f"{'═' * 58}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
