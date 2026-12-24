"""从**页面标记**里数折叠块 —— 一处实现，两个测试脚本共用

## 为什么要有这个文件

「页面上有哪些 `data-fold` 块」这件事，`test_theme.py` 和
`test_page_overlay.py` 都要问一遍。第一版各自写了一句

    re.findall(r'data-fold="([^"]+)"', 源码文本)

**两处都错在同一个地方**：那个串在页面里到处都是，而**只有一处**是块。

2026-09-14 实测（加上人物档案面板之后暴露的）：`page.py` 里
`data-fold="ask"` 出现 **4 次**，真的块只有 **1 个** ——

    1. `<section class="panel" data-fold="ask">`      ← 块，只有这个算
    2. CSS 里 `.panel[data-fold="ask"]{flex:1 1 auto}` ← 样式规则
    3. 注释里「`.panel[data-fold="ask"]` 和 `#ask` 那两条规则已经做了」
    4. 注释里另一处同样的写法

后果不是"多算几个"这么轻：那两个脚本会拿这份名单去建 DOM 桩、
去比对 id 列表，于是**桩里冒出三个同名的 `ask` 块**，
`getElementById` 只命中其中一个 —— `test_page_overlay.py` 里
「点这一块、别的不动」那条断言当场**假红**，而它红在一个和病因
毫无关系的地方（表现是"折叠串味了"，实际是"数块的方法错了"）。

⇒ 判据必须是「**标记里**有几个块」，不是「这几个字在文件里出现过几次」。
所以剥掉两类噪音再数：HTML 注释、`<style>` 段。

★ 为什么放在 `scripts/` 而不是 `src/web/theme.py`：它**没有生产消费者**，
只服务于"验页面结构"这件事。放进生产模块是为了省一次 import 而给
运行时添一块没人调的死代码。
"""

import re

#: `<style>` 段整段不要：里面只有样式，而**样式规则里就写着**
#: `.panel[data-fold="ask"]{…}` —— 那不是块。
_STYLE_BLOCK = re.compile(r"<style\b.*?</style>", re.S)
#: `<script>` 段要**留下代码、剥掉注释**：那些注释里全是在用散文解释契约，
#: 写满了 `data-fold="xxx"`，而代码里一个都没有。
_SCRIPT_BLOCK = re.compile(r"<script\b.*?</script>", re.S)
_JS_COMMENT = re.compile(r"/\*.*?\*/", re.S)
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)


def markup_of(src):
    """页面源码 → 只剩**标记**的那一份

    ★ 顺序和范围都不是随手写的，各配一个真实的坑：

      · `<style>` 段**整段删掉**，而**不是**在全文上剥 `/* */` 注释。
        第一版就是全文剥 —— 于是 `enroll_page.py` 里那个
        `<input type="file" accept="image/*">` 里的 `/*` 被当成了 CSS 注释
        的开头，一路吞到下一个 `*/`（在 70 行之后的 JS 注释里）。
        后果：`sec-audio` 和 `live` 这两个块**凭空消失**，
        而报出来的症状是「enroll_page.py 只有 2 个块」—— 一个看起来
        完全正常的数字，只是少了两个。
        （这个坑和本项目的 `accept_waveform` 那条是同一类：
          **先确认两边在处理同一个东西**。）

      · 所以 CSS 注释只在 `<style>` 段里剥，JS 注释只在 `<script>` 段里剥。
        在**标记**里，`/*` 和 `//` 都只是普通字符。
    """
    def _strip_js(m):
        return _JS_COMMENT.sub("", m.group(0))

    out = _STYLE_BLOCK.sub("", src)
    out = _SCRIPT_BLOCK.sub(_strip_js, out)
    out = _HTML_COMMENT.sub("", out)
    return out


_FOLD_ATTR = re.compile(r'data-fold="([^"]+)"')
#: **运行时才拼出来的**折叠 id：`data-fold="pc-${p.body_id}"`（「画面中的人」卡片，
#: 2026-09-14 加的）。它是"会建出很多块"的那个**模板**，不是页面标记里的**一块**。
_DYNAMIC_FOLD = re.compile(r'data-fold="([^"]*\$\{[^"]*)"')


def fold_ids(src):
    """页面**标记**里静态的折叠块 → `[id, ...]`，按出现顺序

    ★ 调用方拿到的这份名单同时喂给 DOM 桩（桩按它建块）——
      "两个脚本各写一遍、取法还不一样"正是上面那件事的成因，
      所以这里**只此一份**，两个脚本都从这儿拿。

    ★ 2026-09-14 加了第三类噪音：**动态 id**。`renderPersonList` 里那张卡片写的是
      `data-fold="pc-${p.body_id}"`，它落在 `<script>` 段里、又不在注释里，
      所以前两类剥离**一个都挡不住它**。收进来的后果是名单里多一个
      ``pc-${p.body_id}``，而桩会照着建出一个叫这个名字的块 ——
      和当初那三个同名 `ask` 块是同一种病。
      ⇒ 判据改成「标记里有**静态的**块」：带 `${` 的一律不收，
        它们由 `dynamic_fold()` 单独回答。
    """
    return [i for i in _FOLD_ATTR.findall(markup_of(src)) if "${" not in i]


def dynamic_fold(src):
    """页面里由 JS 在运行时拼出来的折叠 id **模板** → `[模板, ...]`

    ★ 它不是"多一个函数好看"：给 `fold_ids()` 里那句 `"${" not in i` 当
      **非空探针**用的。没有它的话，那个过滤可以是**任何**东西
      （写成 `if False: ...` 甚至直接返回空表，调用方的断言照样全绿），
      而它真正的意思是"静态的那几个还在，只是多了个动态的"——
      这两句话只有在这张表**非空**时才区分得开。
    """
    return _DYNAMIC_FOLD.findall(markup_of(src))


def element_ids(src):
    """页面里出现过的**元素 id** → `[id, ...]`（去重、按首次出现排序）

    给 DOM 桩建元素用：桩不解析 HTML，凡是脚本会 `$("…")` 的 id 都得先存在，
    否则那一下是 `TypeError: Cannot read properties of null`
    —— 症状是"测试脚本在第 990 行炸了"，和"页面上少了什么"看不出关系。

    ★ 原来是**手抄一份**在 `_domstub.js` 里（"默认 = agent 的 POI 页面"）。
      手抄的那份只会朝一个方向错：页面上**新增**一个 id，副本里没有，
      桩里就不存在 —— 表现是上面那个 TypeError，每次都得回来补一行。
      这里从真页面摘，加 id 不必再动测试。
    ★ 收的是 **markup + 脚本里的字符串**（`markup_of` 只剥注释，不剥代码）——
      有些元素是 `innerHTML` 建出来的，它们的 id 只以字符串形式存在。
    """
    seen = []
    for m in re.finditer(r'id="([^"]+)"', markup_of(src)):
        if m.group(1) not in seen:
            seen.append(m.group(1))
    return seen
