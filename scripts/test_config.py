"""配置的三份键集必须对得上（视觉增强 Phase 7 的收口之一）

## 守的是什么

配置在代码里其实是**三份**，分别由三个人维护：

    源码里读的键        ←→  模块的默认表 `*_DEFAULTS`  ←→  `config/default.yaml`

三者之间任何一条线断了，症状都是**同一个**：不报错、不警告、日志干净，
只是那个配置项从此形同不存在。本项目在 `asr_prompt_pass1` 上真栽过一次
（见 memory: config-key-must-be-in-defaults）：一个键漏进默认表 → Whisper
一直输出繁体 → 唤醒词匹配不上 → **唤醒功能静默失效**，而照症状去查会
一直在错的层里找。

## 为什么是运行时而不是 AST

"读的键在不在表里"这件事，AST 得先知道**哪个变量是配置对象**。这个项目里
至少有四种写法：

    _cfg()["asr_model"]          # 直接取
    c = _cfg();  c["asr_model"]  # 局部名
    cfg = self._cfg; cfg["…"]    # 存成实例属性再取
    c = dict(SEGMENTER_DEFAULTS) # 表自己就是起点
    for k, v in (cfg or _cfg()).items(): …   # 表 + 用户配置现合并

给前三种写别名识别，第四五种就漏；给全部写数据流分析，就是给一个
二十行的检查配一个两百行的解析器 —— 而且**它自己会漂**。

所以第 1 节走**真路径**：给每个键喂一个唯一哨兵值，调真的 `_cfg()`，
看哪些键**活着出来**。静默丢弃的机理就在 `_cfg()` 那一行（`if k in merged`），
喂进去再捞出来是唯一骗不过它的办法。

运行：
    venv/Scripts/python.exe scripts/test_config.py
"""

import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _console  # noqa: F401,E402  (Windows 控制台 UTF-8)

ROOT = Path(__file__).resolve().parent.parent

#: (模块, 表名, 它读哪一节)。**三样都要自己填** —— 第 4 节会拿源码里
#: `get_config("…")` 的实参去对第三个，写错了会红（这个项目已经有过
#: "表按 A 节的形状写、代码读的却是 B 节"这种断线）。
TABLES = [
    ("src.modules.vision", "DEFAULTS", "vision"),
    ("src.vision.face_flow", "FACE_FLOW_DEFAULTS", "vision"),
    ("src.modules.hearing", "HEARING_DEFAULTS", "hearing"),
    ("src.audio.asr", "ASR_DEFAULTS", "hearing"),
    ("src.audio.enroll", "ENROLL_DEFAULTS", "hearing"),
    ("src.audio.segmenter", "SEGMENTER_DEFAULTS", "hearing"),
    ("src.audio.voiceprint", "VOICEPRINT_DEFAULTS", "hearing"),
    ("src.audio.speaker", "SPEAKER_DEFAULTS", "speaker"),
]

#: `default.yaml` 里**故意不进任何默认表**的键。每个都要写清谁在读它 ——
#: 白名单是"这条线不是断了，是本来就不走这儿"，没写清就变成藏 bug 的地方。
#: 第 1 节的第二条断言会保证白名单里的键**真的还在 YAML 里**（否则这名单
#: 会自己烂掉，最后变成三个没人敢删的字符串）。
EXEMPT = {
    "vision": {
        "enabled": "模块开关：modules/manager.py 读 data/modules.json，"
                   "YAML 里这个只是首次运行的默认值",
    },
    "hearing": {
        "enabled": "同上（模块开关不走配置表）",
        "wake_words": "src/audio/wake.py:101 直接读这一节；它要能被 "
                      "/voice wake 现改，不能走 `_cfg()` 那个启动时缓存的副本",
    },
    "speaker": {},
}

_results = []


def check(name, cond, detail=""):
    _results.append(bool(cond))
    print(f"  {'✓' if cond else '✗'} {name}"
          f"{('  ← ' + detail) if detail and not cond else ''}")


def section(title):
    print(f"\n{title}")
    print("─" * 58)


def yaml_sections():
    import yaml

    return yaml.safe_load((ROOT / "config" / "default.yaml").read_text(
        encoding="utf-8")) or {}


def table_of(mod_name, table_name):
    """表的内容用 AST 取字面量，**不 import 那个模块** —— 表是纯字面量字典，
    静态取得（import 会把 onnx / torch 那一串拖进来，而这个检查一秒钟就该跑完）。"""
    rel = Path(*mod_name.split(".")).with_suffix(".py")
    tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == table_name:
                    return ast.literal_eval(node.value), tree
    return None, tree


# ══ 1. 每个 YAML 键都得有人认（运行时哨兵并集）══════════════════════

def test_no_orphan_yaml_key():
    section("1. ★ default.yaml 里的每个键，都得被某张默认表接住")
    print("  （喂哨兵值 → 调真的 _cfg() → 看谁活着出来；静默丢弃骗不过这一步）")

    import importlib

    import src.config as C

    sections = yaml_sections()
    C.load_config()                      # 先把缓存捂热，好拿到它用的那个 key
    cache_key = next(iter(C._cache))
    saved = C._cache[cache_key]

    # ★ 先把 8 个模块按**真配置** import 完，再换缓存。
    #   顺序反过来的话，`src/modules/vision.py` 末尾那句模块级的
    #   `vision = VisionModule()` 会在 import 时读到哨兵值，然后
    #   `int("SENTINEL::threads")` 当场抛 ValueError —— 那时红的是
    #   "这个测试脚本自己崩了"，而它真正要量的那句话根本没机会执行
    #   （这个项目栽过同一种：扫描器写错时红的是脚本抛异常）。
    mods = {name: importlib.import_module(name) for name, _, _ in TABLES}

    sentinel = lambda k: f"SENTINEL::{k}"  # noqa: E731

    # 只喂三个有表的节；其余节留空 —— `get_config()` 对缺失的节返回 {}，
    # 于是合并结果里只有表自己的默认值，不会污染这一节的判定
    fake = {s: {k: sentinel(k) for k in (sections.get(s) or {})}
            for s in ("vision", "hearing", "speaker")}
    C._cache[cache_key] = fake

    survivors = {}          # 节 -> 活下来的键
    try:
        for mod_name, table_name, sec in TABLES:
            merged = getattr(mods[mod_name], "_cfg")()
            for k, v in merged.items():
                # 活着 = 值还是我喂进去的那个哨兵（被别处的同名默认值顶掉就不算）
                if v == sentinel(k) and k in fake.get(sec, {}):
                    survivors.setdefault(sec, set()).add(k)
    finally:
        C._cache[cache_key] = saved

    # 非空探针：哨兵根本没进到 _cfg() 里的话，下面那条会**恒真**
    total = sum(len(v) for v in survivors.values())
    check(f"★ 非空探针：哨兵确实穿过了 _cfg()（捞出 {total} 个键）",
          total >= 30, f"只捞到 {total} 个 —— 注入没生效，下面那条绿是空的")

    for sec in ("vision", "hearing", "speaker"):
        keys = set(sections.get(sec) or {})
        exempt = set(EXEMPT.get(sec, {}))
        orphans = sorted(keys - survivors.get(sec, set()) - exempt)
        check(f"  『{sec}』节的 {len(keys)} 个键都有人认",
              not orphans,
              f"没有任何默认表认这些键：{orphans} —— "
              f"用户写进 YAML 也会被 _cfg() 静默丢掉，"
              f"配置项从此形同不存在（asr_prompt_pass1 就是这么丢的）")

    # 白名单自己也得是活的：键从 YAML 里删了，名单里那一行就该跟着消失
    dead_rows = sorted(f"{sec}.{k}" for sec, d in EXEMPT.items()
                       for k in d if k not in (sections.get(sec) or {}))
    check("  白名单里的每条都还对应一个真的 YAML 键",
          not dead_rows, f"YAML 里已经没有：{dead_rows} —— 把这几行删掉")
    check("  白名单不是空表（否则上面那条量的是空集）",
          sum(len(d) for d in EXEMPT.values()) >= 2,
          f"只有 {sum(len(d) for d in EXEMPT.values())} 条")


# ══ 2. 表里的每个键都得写在 YAML 里（用户改得到）════════════════════

def test_table_keys_are_in_yaml():
    section("2. ★ 每张默认表里的键，default.yaml 里都得有（否则用户改不了）")

    sections = yaml_sections()
    for mod_name, table_name, sec in TABLES:
        table, _ = table_of(mod_name, table_name)
        check(f"  {mod_name}::{table_name} 取得出来", table is not None,
              "AST 没找到这个字面量字典（改名了？）")
        if table is None:
            continue
        absent = sorted(k for k in table if k not in (sections.get(sec) or {}))
        check(f"    └ {len(table)} 个键都在 YAML 的『{sec}』节里",
              not absent,
              f"YAML 里没有：{absent} —— 这些键读得到、默认值也对，"
              f"但**用户改不了**：改了 YAML 那一行会毫无反应")


# ══ 3. 表里的键得真的有人读（没人读的键是个陷阱）════════════════════

def test_table_keys_are_read():
    section("3. ★ 每张表里的键，源码里都得真的有人读")
    print("  （扫全 src/ 的字面量下标与 .get 实参 —— 这把尺子是**宽**的：")
    print("    用变名下标的读法会被漏掉，所以它只用在「没人读」这一侧；")
    print("    代价写在下面那条的失败说明里。）")

    literals = set()
    for p in (ROOT / "src").rglob("*.py"):
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Subscript) \
                    and isinstance(node.slice, ast.Constant) \
                    and isinstance(node.slice.value, str):
                literals.add(node.slice.value)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                    and node.func.attr == "get" and node.args \
                    and isinstance(node.args[0], ast.Constant) \
                    and isinstance(node.args[0].value, str):
                literals.add(node.args[0].value)

    # 非空探针：这把尺子要能认出**确实被读**的键，否则下面全绿是空的
    probe = {"vad_threshold", "confirm_frames", "paragraph_break_ms",
             "min_asr_segment_ms", "voiceprint_model"}
    check(f"★ 非空探针：尺子认得出现成被读的键（扫到 {len(literals)} 个字面量）",
          probe <= literals, f"没扫到：{sorted(probe - literals)}")

    for mod_name, table_name, _ in TABLES:
        table, _ = table_of(mod_name, table_name)
        if table is None:
            continue
        dead = sorted(k for k in table if k not in literals)
        check(f"  {table_name} 里没有「没人读」的键", not dead,
              f"没人读：{dead} —— 这种键是个陷阱：用户改了它、代码里"
              f"一行都没引用，界面上看不出任何变化。"
              f"（若它是用 `**cfg` 展开或别的取法读的，那把那一行写进说明，"
              f"别直接往表里加键。）")


# ══ 4. 每张表读的节，与登记的一致 ═══════════════════════════════════

def test_section_declaration():
    section("4. 每张表读的是哪一节 —— 源码说的和登记的一样")

    for mod_name, table_name, sec in TABLES:
        rel = Path(*mod_name.split(".")).with_suffix(".py")
        tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
        found = None
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                    and node.func.id == "get_config" and node.args:
                found = ast.literal_eval(node.args[0])
                break
        check(f"  {mod_name} 读的是『{sec}』", found == sec,
              f"源码里读的是『{found}』 —— 登记表和代码指的不是同一节，"
              f"那第 1、2 节量的是别人的键")


def main():
    print("配置：源码读的键 / 默认表 / default.yaml，三份必须对得上")
    print("=" * 58)

    test_no_orphan_yaml_key()
    test_table_keys_are_in_yaml()
    test_table_keys_are_read()
    test_section_declaration()

    total = len(_results)
    passed = sum(_results)
    print(f"\n{'═' * 58}")
    print(f"配置对齐：{passed}/{total} 通过")
    if passed != total:
        print(f"★ {total - passed} 条失败")
    print(f"{'═' * 58}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
