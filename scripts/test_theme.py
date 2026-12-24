"""主题抽取（Phase 6）—— `theme.py` 与 `page.py` 的拼装契约

## 这个文件在守什么

`page.py` 的 1125 行页面字符串里有两块（配色变量表 `:root{...}`、
角色取色 `ROLE_COLORS`/`roleColor()`）被抽到了 `src/web/theme.py`，
好让独立录入程序的页面用**同一套**视觉语言而不是复制一份。

抽取那一次的验收是「`render_page()` 的输出**逐字节不变**」——
那次是手工比 sha256 比的（40871 字节，拆分前后同一个哈希）。

★ 那个 40871 **已经不再被断言了**，第 1 节里换成了"摘掉 THEME_CSS 之后
页面里不该再有 `--变量:` 声明"。原因写在那一处：冻住的长度会训练人改数字，
而且它守的那件事（"和拆分之前逐字节相同"）在页面第一次改动之后就永远
无法再验证了。数字留在这里只为记录当时的事实。
但**手工比过一次不算数**：以后任何人往 `page.py` 里贴回一份配色，
页面上都看不出来，只有哪天两边颜色不一样了才会有人发现。
所以这里把那次比对的**判据**变成常驻断言：

1. 两块在 `render_page()` 的输出里**各出现恰好一次**（抽了但没接回去 = 0 次）
2. 位置与拼装点一致（`<style>\n` 紧接 THEME_CSS、ROLE_JS 后面紧接
   `/* 角色词表`）—— 这一条能挡住"重新缩进过 theme"和"改错了标点"
3. `page.py` 的**源码**里没有第二份（内容级判据，不是"出现过没有"）
4. `theme.py` 不依赖 `page.py`、不依赖 FastAPI（否则抽取就成了循环依赖）
5. **折叠栏那对常量（`FOLD_CSS` / `FOLD_JS`，2026-09-14 加的）同上** ——
   两个页面各出现恰好一次、源码里没有第二份、两个页面都真的用了它。
   第 5 节是照第 1/3 节的样子写的，理由也一样：折叠**只有几十行**，
   恰恰是"这边记得存 localStorage、那边忘了"最容易发生的地方，
   而两页行为不一致时用户**看不出来为什么**。

★ 刻意**没有**钉整个页面的 sha256。那会让以后任何一次正当的样式改动
  都要去改这个测试，而改它的动作是"把新哈希粘进去" —— 教人闭着眼粘
  哈希，比不钉更糟。上面 4 条只在"拼装关系被破坏"时才红。

## 反向验证过的破坏

- 把 THEME_CSS 从拼装里拿掉 → 第 1 节红
- 给 THEME_CSS 的每行多加两个空格 → 第 2 节红
- 把 `:root{...}` 复制回 page.py 的 PAGE 里 → 第 1、3 节红（出现 2 次）
- 让 theme.py `from src.web.page import ...` → 第 4 节红

运行：
    venv/Scripts/python.exe scripts/test_theme.py
"""

import ast
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _console  # noqa: F401,E402  (Windows 控制台 UTF-8)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC = PROJECT_ROOT / "src"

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


# ── 1. 两块在渲染输出里各出现恰好一次 ───────────────────────────

def test_blocks_used_once():
    section("1. 两块在 render_page() 的输出里各出现恰好一次")

    from src.web.page import render_page
    from src.web.theme import ROLE_JS, THEME_CSS

    page = render_page()

    check("THEME_CSS 在输出里出现 1 次",
          page.count(THEME_CSS) == 1, f"实际 {page.count(THEME_CSS)} 次")
    check("ROLE_JS 在输出里出现 1 次",
          page.count(ROLE_JS) == 1, f"实际 {page.count(ROLE_JS)} 次")

    # ★ 上面两条在"抽了但没接回去"时是 0 次，在"贴回来一份"时是 2 次 ——
    #   两个方向都红，这才是它们的作用。下面证明尺子不是空的。
    check("○ 探针：这两块确实**非空**（空串的 count 恒为 1，那条等于没验）",
          len(THEME_CSS) > 100 and len(ROLE_JS) > 100,
          f"THEME_CSS {len(THEME_CSS)} 字符 / ROLE_JS {len(ROLE_JS)} 字符")

    check("渲染出来的页面仍然是完整的（有 </html>）", page.rstrip().endswith("</html>"))

    # ★ 这里原来钉的是「页面长度 == 40871」—— 那是一次性验收留下的**快照**：
    #   抽取那天的验收是「输出逐字节不变」，那个数就是当时的长度。
    #   它有两个毛病，第二个是硬的：
    #   1. 任何**合法**的页面改动都会让它红，于是养成"顺手把数字改大"的习惯 ——
    #      而那正是"手写的数字会烂"这条教训里最坏的一半：它训练人改数字。
    #   2. 那个基线**已经不存在了**。页面早就改过好几轮，"和拆分之前逐字节
    #      相同"这件事在第一次改动之后就永远无法再验证，钉一个冻住的长度
    #      只是在假装还能验证它。
    #   ⇒ 换成同一件事**可长期成立**的那一面：抽取**没漏下东西** ——
    #   把 THEME_CSS 从输出里摘掉之后，剩下的页面里不该再有任何 `--变量:`
    #   声明。漏了变量（留在 page.py 模板里）或新加变量时加错了地方，都红。
    from src.web.theme import THEME_CSS as _css

    stray = re.findall(r"--[a-z0-9-]+\s*:", page.replace(_css, "", 1))
    check("★ 摘掉 THEME_CSS 之后，页面里再没有 --变量 声明（抽取没漏下东西）",
          stray == [], f"漏在外面：{stray}")
    check("○ 探针：这条判据在 THEME_CSS 自己身上量得出东西（否则恒真）",
          len(re.findall(r"--[a-z0-9-]+\s*:", _css)) == 12,
          f"THEME_CSS 里数到 {len(re.findall(r'--[a-z0-9-]+', _css))} 个")


# ── 2. 拼装点 ─────────────────────────────────────────────────

def test_seams():
    section("2. 拼装点：两块落在它们该落的位置")

    from src.web.page import render_page
    from src.web.theme import ROLE_JS, THEME_CSS

    page = render_page()

    # ★ 这是"逐字节不变"里最容易坏掉的那一半：内容搬对了、缩进改了，
    #   页面上只有 CSS 多几个空格 —— 看不出来，但 diff 已经不一样了。
    check("★ `<style>\\n` 之后紧跟 THEME_CSS",
          f"<style>\n{THEME_CSS}" in page,
          "THEME_CSS 的原始缩进被改过（它是按嵌在 2 格缩进里写的）")
    check("★ THEME_CSS 之后紧跟 `  *{box-sizing`",
          f"{THEME_CSS}  *{{box-sizing" in page,
          "THEME_CSS 的收尾被改过")
    check('★ `"use strict";\\n\\n` 之后紧跟 ROLE_JS',
          f'"use strict";\n\n{ROLE_JS}' in page)
    check("★ ROLE_JS 之后紧跟中间那句注释（原样）",
          f"{ROLE_JS}\n\n/* 角色词表" in page,
          "ROLE_JS 的收尾或后面的接缝被改过")

    # ★ 两块各自**自带**收尾的换行（THEME_CSS 末尾是 `\n  }\n`、
    #   ROLE_JS 末尾是 `}` 不带换行）—— 拼装点因此不对称。
    #   这正是"逐字节不变"最脆的地方：谁"顺手"把尾部换行归一化一下，
    #   页面就多一个/少一个空行。
    check("THEME_CSS 以 `  :root{` 开头、以 `\\n  }\\n` 结尾",
          THEME_CSS.startswith("  :root{") and THEME_CSS.endswith("\n  }\n"),
          repr(THEME_CSS[:12]) + " … " + repr(THEME_CSS[-6:]))
    check("★ ROLE_JS 末尾**不带**换行（收尾靠拼装时那句 `\\n\\n`）",
          ROLE_JS.endswith("}"),
          repr(ROLE_JS[-6:]))


# ── 3. page.py 源码里没有第二份 ─────────────────────────────────

def test_no_second_copy():
    section("3. page.py 的源码里没有第二份配色（内容级判据）")

    page_src = (SRC / "web" / "page.py").read_text(encoding="utf-8")

    # ★ 判据必须是**内容**而不是"某个词出现过"。
    #   本项目的教训：`"UNKNOWN_COLOR" in page and "#ffb000" in page` 在
    #   取色表被整个删掉之后**依然通过**（#ffb000 作为 --amber 还在）。
    #   这里取的是两块里各自**独有**的一行，删掉/复制回来都会让计数变。
    probes = {
        "--bg:#05070a 那一行": "  :root{\n    --bg:#05070a;",
        "ROLE_COLORS 的声明行": "const ROLE_COLORS = {",
        "UNKNOWN_COLOR 的声明行": 'const UNKNOWN_COLOR = "#ffffff";',
        "roleColor 的定义行": "function roleColor(role){",
    }
    check("○ 探针：每个判据在 theme.py 里都数得到（否则下面全是 0 == 0）",
          all((SRC / "web" / "theme.py").read_text(encoding="utf-8").count(v) == 1
              for v in probes.values()),
          f"实际 {[(k, (SRC / 'web' / 'theme.py').read_text(encoding='utf-8').count(v)) for k, v in probes.items()]}")

    for label, needle in probes.items():
        check(f"★ page.py 源码里没有 {label}（只有 theme.py 那一份）",
              page_src.count(needle) == 0,
              f"出现了 {page_src.count(needle)} 次 —— 又抄了一份回来")

    check("page.py 确实 import 了 theme（是引用，不是各自一份）",
          "from src.web.theme import" in page_src)

    # ── 颜色表的完整性：抽的时候漏掉一行，是这种重构最典型的失手 ──
    from src.web.theme import ROLE_JS

    for value, color in (("creator", "#ffd166"), ("admin", "#ffd166"),
                         ("known", "#00ffc8"), ("enemy", "#ff3b30")):
        check(f"ROLE_JS 里角色 {value} → {color}",
              f'{value}:"{color}"' in ROLE_JS.replace(" ", ""),
              "角色色表是框和侧边栏的唯一颜色来源")
    check("ROLE_JS 里有 UNKNOWN_COLOR（陌生人白）",
          'UNKNOWN_COLOR="#ffffff"' in ROLE_JS.replace(" ", ""))
    check("ROLE_JS 里取了色（roleColor 真的查表）",
          "ROLE_COLORS[role] || UNKNOWN_COLOR" in ROLE_JS)

    # ★ 变量只能用**正则数**，不能按行数：`:root` 块里一行写了三个声明
    #   （`--bg:#05070a; --panel:#0f1319; --panel2:#0b0f14;`）。
    #   theme.py 里删掉的那个 `css_vars()` 正是栽在这里 —— 按行
    #   `partition(":")` 每行只拿得到第一个，12 个变量返回 5 个，**不报错**。
    from src.web.theme import THEME_CSS

    names = re.findall(r"(--[a-z0-9-]+)\s*:", THEME_CSS)
    want = ["--bg", "--panel", "--panel2", "--line", "--line-dim",
            "--cyan", "--amber", "--magenta", "--blue", "--text", "--dim",
            "--mono"]
    check(f"THEME_CSS 里恰好 {len(want)} 个变量，一个不多一个不少",
          sorted(names) == sorted(want),
          f"实际 {sorted(names)}")
    check("○ 探针：一行多声明的那些真的都被数到了（否则上面那条会漏数还通过）",
          names.count("--panel2") == 1 and names.count("--line-dim") == 1
          and names.count("--mono") == 1,
          "按行解析会漏掉 --panel2 / --line-dim，这条专门盯住它")


# ── 4. theme.py 的依赖方向 ─────────────────────────────────────

def test_theme_is_leaf():
    section("4. theme.py 是个叶子 —— 不依赖 page、不依赖 FastAPI")

    src = (SRC / "web" / "theme.py").read_text(encoding="utf-8")
    tree = ast.parse(src)

    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            imports.append(node.module or "")
    check("theme.py 没有任何 import（纯常量，连 fastapi 都不引）",
          imports == [], f"实际 {imports}")
    check("★ 没有 import src.web.page（否则抽取变成循环依赖）",
          not any("page" in (m or "") for m in imports))

    check("theme.py 里没有定义函数（几个常量就是全部）",
          not any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                  for n in ast.walk(tree)),
          "★ 曾经有个 css_vars()，它是个解析器且第一版就数错了变量 —— "
          "删掉的理由写在那个位置的注释里")
    # ★ 这里原来说的是「那两个常量」—— 2026-09-14 加了折叠栏那对之后
    #   `all(...)` 仍然通过、但**文案已经在说假话**（说"两个"而实际四个）。
    #   这类"数字写进断言名里"的写法会随功能长，所以这次不改成"四个"，
    #   改成不写数目，并**另加一条数得出来的**（见下）。
    const_names = [n.targets[0].id for n in tree.body
                   if isinstance(n, ast.Assign)
                   and isinstance(n.value, ast.Constant)
                   and isinstance(n.value.value, str)]
    check("所有模块级常量都是字符串",
          len(const_names) == len([n for n in tree.body
                                   if isinstance(n, ast.Assign)]),
          f"实际 {const_names}")
    check(f"theme.py 导出 {len(const_names)} 个常量：{const_names}",
          const_names == ["THEME_CSS", "FOLD_CSS", "FOLD_JS", "ROLE_JS"],
          "加新东西是允许的，但必须是有意识的一次 —— 这条会红着提醒你")


# ── 5. 折叠栏那一份也只有一个来源 ───────────────────────────────

def test_fold_shared():
    section("5. 折叠栏（FOLD_CSS / FOLD_JS）两个页面共用同一份")

    from src.web import enroll_page
    from src.web.page import render_page as render_agent
    from src.web.theme import FOLD_CSS, FOLD_JS

    pages = {"agent 的 POI 页面": render_agent(),
             "独立录入程序的页面": enroll_page.render_page()}

    check("○ 探针：这两块确实**非空**（空串的 count 恒为 1，那条等于没验）",
          len(FOLD_CSS) > 100 and len(FOLD_JS) > 100,
          f"FOLD_CSS {len(FOLD_CSS)} 字符 / FOLD_JS {len(FOLD_JS)} 字符")

    for label, html in pages.items():
        check(f"{label}：FOLD_CSS 出现 1 次",
              html.count(FOLD_CSS) == 1, f"实际 {html.count(FOLD_CSS)} 次")
        check(f"{label}：FOLD_JS 出现 1 次",
              html.count(FOLD_JS) == 1, f"实际 {html.count(FOLD_JS)} 次")

    # ★ 2026-09-14 人工验收发现：收起靠给正文盖 `display:none`，而正文**常自带
    #   display** —— `#person .pf-f{display:flex}` 的选择器带 id（权重 1,1,0），
    #   压过这条折叠规则（0,3,0）。失效形态：`.collapsed` 类**加上了**，
    #   那一串"点标题 → 收起"的 JS 测试**全绿**（它们只断言类名），
    #   而浏览器里一个像素都不收 —— 用户看到的是「点标题没反应」。
    #   这条钉住 `!important`：它没了，**上面那些 JS 测试一条都不会红**。
    check("收起规则带 !important（正文自带 display 时也压得住）",
          "[data-fold].collapsed > :not(:first-child){display:none!important}"
          in FOLD_CSS,
          "少了它，#person / #ask / #roster 这些带 id 的 display 会顶掉收起")

    # ★ 上面四条在两个方向都红：抽了没接回去 = 0 次；在页面里又抄一份 = 2 次。
    #   但"抄一份"还有一种形态**逃过计数**：抄的时候顺手改了格式（缩进/换行），
    #   于是 count 变 0、同时页面里**确实有第二份实现**。所以再加一条内容级判据
    #   —— 取折叠 JS 里独有的那几行，页面源码里不该数得到（和上面第 3 节
    #   对配色用的是同一个办法）。
    probes = {
        "localStorage 的键": 'const FOLD_KEY = "pma.fold";',
        "取状态的函数": "function foldSaved(){",
        "初始化函数": "function initFolds(){",
    }
    for label, needle in probes.items():
        for name, path in (("page.py", SRC / "web" / "page.py"),
                           ("enroll_page.py", SRC / "web" / "enroll_page.py")):
            src = path.read_text(encoding="utf-8")
            check(f"★ {name} 源码里没有{label}（只有 theme.py 那一份）",
                  src.count(needle) == 0,
                  f"出现了 {src.count(needle)} 次 —— 又抄了一份回来")

    check("○ 探针：上面三个判据在 theme.py 里都数得到（否则全是 0 == 0）",
          all((SRC / "web" / "theme.py").read_text(encoding="utf-8").count(v) == 1
              for v in probes.values()),
          f"实际 {[(k, (SRC / 'web' / 'theme.py').read_text(encoding='utf-8').count(v)) for k, v in probes.items()]}")

    # 折叠栏靠 `[data-fold]` 认块，**页面里有哪些块**的知识只在 HTML 上 ——
    # 两个页面都得真的用起来，否则"共用"这件事只是形状上成立（常量在里面躺着）。
    #
    # ★ id **必须各不相同**：两个块共用一个 id 时，收起其中一个会把另一个
    #   也收起来（状态是按 id 存的一份数组），而页面上看只会觉得"这块点不动"。
    #   这类撞名在加面板时很容易发生（复制一段 HTML 忘了改属性）。
    #
    # ★ 数块这件事走 `_htmlscan.fold_ids()`（**一处实现**）。原来这里和
    #   `test_page_overlay.py` 各写了一遍 `re.findall(r'data-fold="…"')`，
    #   两处**错在同一个地方**：那个串在注释和 CSS 里到处都是，只有
    #   标记里那一处才是块。2026-09-14 实测 page.py 数出 9 个而真值是 6 个。
    #   详见 `_htmlscan.py` 的文件头。
    import _htmlscan

    # ⚠️ 2026-09-14：`person` 那一块拿到折叠契约时（page.py 里 `#person` 上的
    #    `data-fold="person"`），这个计数**没跟着改**，于是这条一直是红的 ——
    #    而它红的理由是对的（真值就是 7）。加/删折叠块时**这里必须一起改**。
    for name, path, want in (("page.py", SRC / "web" / "page.py", 7),
                             ("enroll_page.py", SRC / "web" / "enroll_page.py", 5)):
        src = path.read_text(encoding="utf-8")
        ids = _htmlscan.fold_ids(src)
        check(f"{name} 里 {want} 个块写了 data-fold（不是把常量白放着）",
              len(ids) == want, f"实际 {len(ids)} 个：{ids}")
        check(f"{name} 里这些 id 互不重复（撞名 = 收起一个会连带收起另一个）",
              len(ids) == len(set(ids)), f"实际 {ids}")
        # ★ 探针：剥噪音的尺子不是空的 —— 剥完之后**真标记还在**（`<section`
        #   量得到），而**噪音确实被剥掉了**（样式变量与 HTML 注释都没了）。
        #
        #   ⚠️ 这一条原来写的是 `src.count('data-fold="') > len(ids)`
        #   （"源码里那个串比真块多"），本轮换了判据，理由要说清楚：
        #   它在 page.py 上成立（9 处 vs 6 块 —— CSS 规则和注释里都有），
        #   在 enroll_page.py 上**不成立**：那个文件的 `data-fold="` 恰好只出现在
        #   真块上（它的 CSS 用的是不带引号的 `[data-fold]`）。于是这条探针
        #   绑在了"这两个文件**碰巧**各有几处噪音"上 —— 往 enroll_page.py
        #   加一个折叠块（本轮加 `jobbox`）它就翻面，而它红的时候说的是
        #   "剥噪音没在干活"，与真正发生的事（我加了一个块）毫无关系。
        #   **判据不能依赖"某个文件里恰好有几处噪音"。**
        #   换成两件在哪个文件上都成立、且不循环的事：标记在、噪音没了。
        stripped = _htmlscan.markup_of(src)
        check(f"○ 探针：{name} 剥噪音之后真标记还在，而样式与注释真的被剥掉了",
              "<section" in stripped
              and "--cyan:#00ffc8" not in stripped and "<!--" not in stripped,
              f"块 {len(ids)} 个 / 剥后还剩 {stripped.count('--cyan:#00ffc8')} 处"
              f"样式变量、{stripped.count('<!--')} 处注释")
        check(f"{name} 里调了 initFolds()（不调 = 那些块点不动）",
              "initFolds();" in src)


def main():
    # ★ 第 4 节**必须第一个跑**。它读的是文件文本、不做 import，而它挡的
    #   那个错误（theme.py 反向 import page.py）会让后面每一节的
    #   `from src.web.page import ...` 直接 ImportError 崩掉 ——
    #   于是真正被违反的那条断言**根本没机会执行**，脚本只是抛了个
    #   循环导入的 traceback。反向验证时正是这个形状（红是红了，
    #   但没人知道红在哪）。先跑它，红的就是那一行。
    for fn in (test_theme_is_leaf, test_blocks_used_once, test_seams,
               test_no_second_copy, test_fold_shared):
        fn()

    total = len(_results)
    passed = sum(_results)
    print(f"\n{'═' * 56}")
    print(f"主题抽取：{passed}/{total} 通过")
    if passed != total:
        print(f"★ {total - passed} 条失败")
    print(f"{'═' * 56}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
