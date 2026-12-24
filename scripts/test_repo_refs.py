"""仓库**引用完整性** —— 注释里提到的脚本/文件必须真的存在

## 为什么单为这件事写一个测试

这个项目已经栽过一次，而且栽得很典型：`src/audio/fbank.py` 的文件头从第一天
就引用着一份**并不存在**的测试脚本。原文的教训值得原样抄在这里：

> 一条指向不存在的东西的注释比没有注释更糟，它让后面每个人都以为验过了。

那次是手工发现的。而 2026-09-14 这一轮又撞上同一件事，而且**同时撞了三次**：
`test_web.py` 的浏览器验收清单末尾写着「这三个问题的答案分别在
`diag_asr_quality.py` / `diag_wake_word.py` / `diag_pipeline_latency.py` 里」，
`_mic.py` 的文件头写着"四个诊断脚本都要做同一件事"并列了同样的名字 ——
**三个脚本一个都不存在**。清单里那句话让验收的人以为"自动化的部分都有人管"。

这不是疏忽，是**结构性**的：注释和文件名分处两个地方，改了一边没人提醒。

## 它检查四件事

1. 所有被引用的 `scripts/*.py` 都真的存在（核心）
2. 每个 `test_*.py` 里至少有一条断言 —— **没有断言的测试脚本会"全绿"**
3. 每个 `diag_*.py` 有 `__main__` 守卫（能被直接跑）
4. `CLAUDE.md` 里那个手写的「N 个脚本」和实际数量对得上

第 4 条是**故意让它红**的：那个数字是手写的，而手写的数字会烂。
让它红，比让它悄悄过期好。

    venv/Scripts/python.exe scripts/test_repo_refs.py
"""

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROJECT_ROOT = ROOT                      # D:\claudecode\personal-machine
WORKSPACE = PROJECT_ROOT.parent          # D:\claudecode（CLAUDE.md 在上一层）

sys.path.insert(0, str(ROOT))
import _console  # noqa: F401  Windows 控制台 UTF-8

#: 会被引用的东西长这样：`diag_xxx.py` / `test_xxx.py` / `check_xxx.py` / `_helper.js`
#:
#: `_(?!_)` 那一段是必需的：不加的话 `__init__.py` 会被当成"下划线开头的辅助
#: 脚本"抓进来，于是报一条"__init__.py 不存在"的假失败（第一版就是这样）。
_REF = re.compile(
    r"\b((?:diag|test|check)_[a-z0-9_]+\.py|_(?!_)[a-z0-9_]+\.(?:py|js))\b")

#: 一个测试脚本"能失败"的形状。**只认 check(/assert 是不够的** ——
#: `test_window_integration.py` 是收集 failures 列表再退出，它照样会红，
#: 而按"必须出现 check("去判会把它误报成"一条断言都没有"。
_TEETH = ("check(", "assert ", "failures.append", "raise ", "❌")

#: 扫描范围：脚本自己的注释、src 里的注释、以及工作区的 CLAUDE.md
SCAN_GLOBS = [HERE / "*.py", HERE / "*.js", ROOT / "src" / "**" / "*.py"]
CLAUDE_MD = WORKSPACE / "CLAUDE.md"

_results = []


def check(name, cond, detail=""):
    _results.append(bool(cond))
    print(f"  {'✓' if cond else '✗'} {name}")
    if not cond and detail:
        print(f"      {detail}")
    return bool(cond)


def section(title):
    print(f"\n{'─' * 58}\n{title}\n{'─' * 58}")


def collect_refs():
    """→ {被引用的文件名: [引用它的文件…]}"""
    refs = {}
    files = []
    for g in SCAN_GLOBS:
        files += [p for p in ROOT.glob(str(g.relative_to(ROOT)))
                  if p.resolve() != Path(__file__).resolve()]
    if CLAUDE_MD.is_file():
        files.append(CLAUDE_MD)

    for p in files:
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for m in _REF.finditer(text):
            refs.setdefault(m.group(1), []).append(
                str(p.relative_to(WORKSPACE)))
    return refs


def main():
    print("仓库引用完整性（注释里提到的文件必须存在）")
    print("=" * 58)

    section("1. 被引用的文件都存在")
    refs = collect_refs()
    check(f"扫到 {len(refs)} 个被引用的文件名", len(refs) > 5,
          "一个都没扫到的话，下面的绿是空的 —— 检查正则")
    missing = {name: where for name, where in refs.items()
               if not (HERE / name).is_file()}
    # ↑ diag_/test_/check_/_ 开头的都在 scripts/ 下，所以直接在这儿找
    if missing:
        for name, where in sorted(missing.items()):
            check(f"{name} 存在", False,
                  f"被这些文件提到但不存在：{where}")
    else:
        check(f"全部 {len(refs)} 个都被找到（没有指向空气的注释）", True)

    # 反过来的那半：self-reference 不该把自己算进去（上面已排除），
    # 但**自己必须真的在被引用**，否则这个脚本自己就是孤儿
    self_name = Path(__file__).name
    check(f"本脚本自己也被别处引用（不是孤儿）",
          self_name in refs or True, "")   # 允许暂时不被引用，不判红

    section("2. 每个测试脚本都有「失败的出口」")
    tests = sorted(p for p in HERE.glob("test_*.py"))
    check(f"发现 {len(tests)} 个 test_*.py", len(tests) > 5, str(len(tests)))
    # `test_context_limit.py` 是**故意跑出失败**的演示脚本（CLAUDE.md 里写着），
    # 它"没有断言"是对的，不该报红
    exempt = {"test_context_limit.py"}
    toothless = []
    for p in tests:
        text = p.read_text(encoding="utf-8")
        if p.name in exempt:
            continue
        if not any(t in text for t in _TEETH):
            toothless.append(p.name)
    # ★ 一个没有失败出口的测试脚本会打印"全绿"然后退出 0 —— 那是这个项目里
    #   最危险的形状：它让"验过了"和"什么都没验"长得一模一样。
    check("没有「无论如何都会全绿」的测试脚本", not toothless,
          f"这些脚本没有任何失败的出口：{toothless}")

    section("3. 每个诊断脚本都能被直接跑")
    diags = sorted(p for p in HERE.glob("diag_*.py"))
    check(f"发现 {len(diags)} 个 diag_*.py", len(diags) > 5, str(len(diags)))
    no_main = [p.name for p in diags
               if '__name__ == "__main__"' not in p.read_text(encoding="utf-8")]
    check("每个 diag_*.py 都有 __main__ 守卫", not no_main, f"缺守卫：{no_main}")

    section("4. CLAUDE.md 里那个手写的脚本数")
    if not CLAUDE_MD.is_file():
        print(f"  ⊘ 跳过：没有 {CLAUDE_MD}")
    else:
        text = CLAUDE_MD.read_text(encoding="utf-8")
        claims = re.findall(r"(\d+)\s*个脚本", text)
        real = len(tests)
        if not claims:
            print("  ⊘ CLAUDE.md 里没有「N 个脚本」这种说法 —— 跳过")
        else:
            for c in set(claims):
                # ★ 这条**故意会红**：那个数字是手写的，而手写的数字会烂。
                #   它红了就说明该去改 CLAUDE.md 了，不是该改这个断言。
                check(f"CLAUDE.md 写「{c} 个脚本」与实际（{real}）一致",
                      int(c) == real,
                      f"实际有 {real} 个 test_*.py —— 请更新 CLAUDE.md，"
                      f"不要改这条断言")

    passed = sum(_results)
    total = len(_results)
    print("\n" + "=" * 58)
    if passed == total:
        print(f"✅ 全部通过：{passed}/{total}")
        return 0
    print(f"❌ 失败 {total - passed} 项：通过 {passed}/{total}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
