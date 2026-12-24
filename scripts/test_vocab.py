"""识物词表（`src/vision/vocab.py`）—— 那份被注释引用了很久的测试

`vocab.py` 的文件头从写下的第一天就写着「只能靠这条注释和 `test_vocab.py`
里的断言挡住」。`scripts/test_repo_refs.py` 专治"注释里提到的脚本不存在"，
所以这个文件不是可选的。

## 这里守的是什么

词表有两类失败**不会报任何错**，只能靠断言挡：

1. **喂给 CLIP 的不是英文。** ViT-B/32 的 tokenizer 是英文 BPE，喂中文进去
   不抛异常，它把每个汉字切成字节级 token，得到一组与语义无关的向量 ——
   模型从此"什么都能检出来一点、什么都检不准"。这一条是词表层面最大的雷。
2. **两个索引指向同一个名字**（重名）。模型的输出是**类别索引**，重名意味着
   有两个索引永远无法区分，而 `names` 列表看上去完全正常。

## 刻意**不**在这里钉的东西：词表的顺序

`vocab.py` 的注释说「顺序即类别索引，只许在末尾追加」。但**这里不断言顺序**，
因为顺序的判据在另一处，而且那处更强：烘焙产物自己的 `names` 里存着那份
逐位的顺序，`scripts/bake_world_vocab.py --verify` 直接断言
`list(w.names) == en_names()`。也就是说「改了词表却没重烘焙」在那里是红的，
而且是拿**模型文件里的那份**去比的，不是拿一份人抄的快照。

在这里再钉一份冻住的列表，只会变成"每次合法地追加一个词都要来改测试"——
那正是本项目最不想要的那个习惯（见 `test_theme.py` 里 40871 那条的教训）。

运行：
    venv/Scripts/python.exe scripts/test_vocab.py
"""

import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _console  # noqa: F401,E402  (Windows 控制台 UTF-8)

from src.vision.vocab import (  # noqa: E402
    GROUP_BY_EN,
    VOCAB,
    ZH_BY_EN,
    en_names,
    group_of,
    zh_of,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BAKE_SCRIPT = PROJECT_ROOT / "scripts" / "bake_world_vocab.py"

#: 词表本体。第 7 节要**排除它**再看别人 —— 它是唯一被允许取 `en` 键的地方。
VOCAB_FILE = PROJECT_ROOT / "src" / "vision" / "vocab.py"

#: 分组只允许这四个。`risk.py` 按组决定"这一条能不能单独升级"，
#: 冒出一个没被处理过的组名，等于那类东西**静默地不参与风险判断**。
GROUPS = ("person", "weapon", "hazard", "object")

_results = []


def check(name, cond, detail=""):
    _results.append(bool(cond))
    print(f"  {'✓' if cond else '✗'} {name}")
    if not cond and detail:
        print(f"      {detail}")
    return bool(cond)


def note(text):
    print(f"      {text}")


def section(title):
    print(f"\n{'─' * 56}\n{title}\n{'─' * 56}")


def _non_ascii(names):
    """挑出含非 ASCII 字符的名字。

    ★ 单独一个函数是为了**能给它写探针**：这条断言是"没有非 ASCII"，
      而"没有"类断言在判据写错时永远是绿的（本项目栽过三次，见
      `absence-assertions-need-a-nonempty-probe`）。第 2 节末尾拿一个
      真的含中文的列表喂它，证明它抓得到。
    """
    return [n for n in names if any(ord(c) > 127 for c in n)]


def _reads_en_key(src, where="<src>"):
    """源码里**自己取 `en` 这个键**的地方（`x["en"]` 或 `x.get("en")`）。

    词表只有一个出口（`en_names()`）。手拼一份的后果不是"多写了几行"，
    而是**两份可以不一致** —— 而词表的顺序就是模型输出类别的索引。

    ★ 判据必须是「取了 `en` 这个键」，**不能是「遍历了 VOCAB」**：
      `bake_world_vocab.py` 里有一句
      `sum(1 for e in VOCAB if e["group"] == g)`（数每个组几条，纯打印用），
      它遍历 VOCAB 但一个字都没碰 `en`。按「遍历」判会**冤枉它**。
      第一版就是那么写的，红在这条上。

    ★ 也不能用文本匹配：`vocab.py` 第 86 行的 docstring 里**原样写着**
      `[e["en"] for e in VOCAB]` 这句反例 —— 文本匹配会把它当成真的手拼，
      而 AST 看不见字符串里面。
    """
    hits = []
    for node in ast.walk(ast.parse(src, filename=where)):
        if isinstance(node, ast.Subscript):
            sl = node.slice
            if isinstance(sl, ast.Constant) and sl.value == "en":
                hits.append(f"{where}:{node.lineno} x[\"en\"]")
        elif isinstance(node, ast.Call):
            f = node.func
            if (isinstance(f, ast.Attribute) and f.attr == "get"
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and node.args[0].value == "en"):
                hits.append(f"{where}:{node.lineno} x.get(\"en\")")
    return hits


def test_shape():
    section("1. 形状")

    check("VOCAB 是元组（有序，不是 set/dict）", isinstance(VOCAB, tuple))
    check(f"VOCAB 非空（{len(VOCAB)} 条）", len(VOCAB) > 0)

    bad_keys, bad_type = [], []
    for i, e in enumerate(VOCAB):
        if set(e) != {"en", "zh", "group"}:
            bad_keys.append(f"[{i}] 键是 {sorted(e)}")
        if not all(isinstance(v, str) and v.strip() for v in e.values()):
            bad_type.append(f"[{i}] 有空值或非字符串：{e}")
    check("每条恰好有 en / zh / group 三个键", not bad_keys,
          "\n      ".join(bad_keys))
    check("每个值都是非空字符串", not bad_type, "\n      ".join(bad_type))


def test_english():
    """★ 本文件最重要的一节：喂 CLIP 的必须是英文。"""

    section("2. 喂 CLIP 的必须是英文（非 ASCII 会静默失真）")

    names = en_names()
    bad = _non_ascii(names)
    check("en 全部是 ASCII（英文）", not bad,
          f"这些不是英文：{bad}\n"
          f"      CLIP 的 tokenizer 是英文 BPE，喂中文不报错，"
          f"它会把每个汉字切成一堆字节级 token")

    # ★ 尺子先量自己：这两条探针证明 _non_ascii 抓得到东西。
    check("探针：混合列表里的中文被抓到",
          _non_ascii(["knife", "菜刀", "bat"]) == ["菜刀"])
    check("探针：全英文列表返回空（不误报）", _non_ascii(["knife", "bat"]) == [])

    # en 是拿去喂 tokenizer 的，前后空格会让同一个词编出不同的向量
    spaces = [n for n in names if n != n.strip()]
    check("en 首尾没有多余空格", not spaces, str(spaces))

    # 大小写：CLIP 的 BPE 区分大小写，"Knife" 与 "knife" 是两个不同的嵌入。
    # 词表要可预测，一律小写（"cell phone" 这种词组也全小写）。
    upper = [n for n in names if n != n.lower()]
    check("en 全部小写（BPE 区分大小写，混用会让同一个词有两个嵌入）",
          not upper, str(upper))


def test_unique():
    section("3. 没有重名（模型的输出是索引，重名 = 两个索引永远分不开）")

    names = en_names()
    dup = sorted({n for n in names if names.count(n) > 1})
    check("en 无重复", not dup, f"重复的：{dup}")

    zhs = [e["zh"] for e in VOCAB]
    dup_zh = sorted({z for z in zhs if zhs.count(z) > 1})
    # 中文重名的后果比英文轻（只影响显示），但界面上两个框标同一个词
    # 会让人以为是同一个东西，所以也判红
    check("zh 无重复", not dup_zh, f"重复的：{dup_zh}")

    check("en_names() 与 VOCAB 条数一致", len(names) == len(VOCAB),
          f"{len(names)} vs {len(VOCAB)}")


def test_groups():
    section("4. 分组（决定「能不能单独升级风险」）")

    seen = {e["group"] for e in VOCAB}
    unknown = sorted(seen - set(GROUPS))
    check(f"分组都在 {GROUPS} 里", not unknown,
          f"这些组名没有对应的处理逻辑（= 静默不参与风险判断）：{unknown}")

    for g in ("weapon", "hazard", "object"):
        n = sum(1 for e in VOCAB if e["group"] == g)
        check(f"{g} 组非空（{n} 条）", n > 0,
              f"{g} 组空了的话，risk.py 里「它可以单独触发」那条逻辑就成了空话")

    # 分组应当是连续的块（文件里用 `# ── 人 ──` 这样的行分隔）。
    # 这一条能抓住"把一个武器词插进了 object 块中间"——那种插入会让
    # 已烘焙权重的索引整体错位，而文件本身看上去完全正常。
    order, seen_g, viol = [], set(), []
    for e in VOCAB:
        g = e["group"]
        if not order or order[-1] != g:
            if g in seen_g:
                viol.append(f"{e['en']} 的组 {g} 又开了一块（中间被别的组隔开）")
            order.append(g)
            seen_g.add(g)
    check("每个组是一整块（插入到别的组中间会让索引整体错位）", not viol,
          "\n      ".join(viol))
    note(f"块的顺序：{' → '.join(order)}")


def test_maps():
    section("5. 两张映射表与 VOCAB 逐条一致")

    check("ZH_BY_EN 无遗漏", set(ZH_BY_EN) == set(en_names()),
          f"只在 VOCAB 里：{sorted(set(en_names()) - set(ZH_BY_EN))}；"
          f"只在表里：{sorted(set(ZH_BY_EN) - set(en_names()))}")
    check("GROUP_BY_EN 无遗漏", set(GROUP_BY_EN) == set(en_names()))

    mism = [e["en"] for e in VOCAB
            if ZH_BY_EN.get(e["en"]) != e["zh"]
            or GROUP_BY_EN.get(e["en"]) != e["group"]]
    check("两条映射与 VOCAB 里的值逐条相同", not mism,
          f"对不上的：{mism} —— 说明映射表被手改过，没有从 VOCAB 生成")

    # 每个 zh 都真的翻过（不是"英文原样抄进 zh"那种漏翻）
    untranslated = [e["en"] for e in VOCAB if e["zh"] == e["en"]]
    check("没有「照抄英文当中文」的条目", not untranslated, str(untranslated))


def test_lookup():
    section("6. 查表函数的回落语义")

    # 词表外的名字是**可能**出现的（换了权重、或旧权重对不上）
    check("group_of 未知名字 → object（最保守的那一组，不升级风险）",
          group_of("definitely-not-in-vocab") == "object")
    check("group_of 已知名字 → 它的组",
          group_of("knife") == "weapon" and group_of("fire") == "hazard")

    # ★ zh_of 未知时原样返回英文，是**故意的**：返回「未知物体」或空串
    #   会把"词表对不上"这件事藏起来，而那是需要被发现的。
    check("zh_of 未知名字 → 原样返回（让「没翻译」看得见）",
          zh_of("definitely-not-in-vocab") == "definitely-not-in-vocab")
    check("zh_of 已知名字 → 中文",
          zh_of("knife") == "刀" and zh_of("fire") == "火")

    for e in VOCAB:
        if zh_of(e["en"]) != e["zh"] or group_of(e["en"]) != e["group"]:
            check(f"{e['en']} 的查表结果与 VOCAB 一致", False, str(e))
            return
    check("逐条查表结果与 VOCAB 一致", True)


def test_single_source():
    """★ 词表只能有一个出口 —— 见 `vocab.py` 里 `en_names()` 的 docstring。

    外部自己拼一份 `[e["en"] for e in VOCAB]` 的话，两者从此可以不一致，
    而词表的顺序**就是模型输出类别的索引**，顺序一变所有检测到的东西
    都会指到别的名字上。

    查的是**整个 `src/`**（`vocab.py` 自己除外）：这条不变量的说法是
    「除了词表那个文件，谁都不许取 `en` 这个键」，而不只是"烘焙脚本别取"。
    """
    section("7. 没有第二份词表（只有 vocab.py 能取 en 这个键）")

    files = sorted(p for p in (PROJECT_ROOT / "src").rglob("*.py")
                   if p != VOCAB_FILE)
    # ★ 尺子先量一下自己：扫到 0 个文件时下面那条会**恒真**
    check(f"扫到了 src/ 下的 .py（{len(files)} 个，判据不是空的）",
          len(files) >= 5)

    offenders = []
    for p in files:
        offenders += _reads_en_key(p.read_text(encoding="utf-8"),
                                   p.relative_to(PROJECT_ROOT).as_posix())
    check("除 vocab.py 外，src/ 里没有谁自己取 en 这个键", not offenders,
          "这些地方在拼第二份词表（该走 en_names() / zh_of() / group_of()）：\n"
          + "\n      ".join(offenders))

    # 探针：三种写法，加上一个**必须不被冤枉**的对照
    probes = (
        ('names = [e["en"] for e in VOCAB]\n', True),
        ("names.append(e.get('en'))\n", True),
        ('for g in GROUPS:\n    n = sum(1 for e in VOCAB if e["group"] == g)\n', False),
    )
    caught = sum(1 for src, want in probes if bool(_reads_en_key(src)) == want)
    check(f"探针：{len(probes)} 段样例（2 段手拼 / 1 段只是遍历）判得都对",
          caught == len(probes),
          f"judged {caught}/{len(probes)} —— 判据要么漏、要么冤枉，"
          f"那条「没有第二份」的断言就证明不了任何事")

    # 反过来那半：en_names() 自己不能被绕开地改成读别的东西
    vocab_tree = ast.parse(VOCAB_FILE.read_text(encoding="utf-8"))
    fn = next((n for n in ast.walk(vocab_tree)
               if isinstance(n, ast.FunctionDef) and n.name == "en_names"), None)
    check("en_names() 存在", fn is not None)
    if fn is not None:
        body_src = ast.unparse(fn)
        check("en_names() 直接读 VOCAB（不经过第二份列表）",
              "VOCAB" in body_src and "return" in body_src, body_src)


def main():
    print("识物词表（src/vision/vocab.py）")
    print("=" * 56)

    test_shape()
    test_english()
    test_unique()
    test_groups()
    test_maps()
    test_lookup()
    test_single_source()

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
