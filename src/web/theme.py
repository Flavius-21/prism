"""两个页面共用的视觉底座 —— **配色变量**与**角色取色**

## 为什么抽出来

agent 的 POI 页面（`page.py`）与独立录入程序的页面（`enroll_page.py`）是
**两个程序、两个 FastAPI、两个端口**，但必须是**同一套视觉语言** ——
用户在两个窗口之间来回看，配色不一样会像是两个不相干的东西。

复制一份 CSS 是能用的，但那是"同一份东西写两遍"，而本项目的经验是：
**写两遍的东西一定会漂移**（`enroll.py` 的两份幻觉过滤、两份 TTS 夹具、
唤醒词的第二份副本，全是这么栽的）。所以这里只留一份。

## ★ 这里的取舍：**纯文本常量，一个字符都不改**

两个常量是**原样搬过来**的字符串，带着它们在 `page.py` 里的原始缩进
（`:root` 那一块整体缩进 2 格、JS 那一块顶格）。理由：

1. `render_page()` 的输出有"**逐字节不变**"的验收要求。重新排版过的
   CSS 会让那个验收无从谈起 —— 而一个"大概一样"的页面，改坏的可能是
   任何一处，diff 里看不出来。
2. 拼装点只有两处，都在 `page.py` 里显式写着 `+ THEME_CSS +` /
   `+ ROLE_JS +`。看代码的人一眼知道这两块从哪来。

⇒ 代价是这两个常量带着"不属于自己文件的缩进"。这是**故意**的：
  它们是要嵌回那个上下文里的。

## 独立程序该怎么用

    from src.web.theme import ROLE_JS, THEME_CSS

    PAGE = (
        "<style>\\n" + THEME_CSS + "\\n  你自己的样式，变量直接用 var(--cyan)\\n</style>"
        "<script>\\n" + ROLE_JS + "\\n  你自己的脚本\\n</script>"
    )

★ `ROLE_JS` 里定义了 `const ROLE_COLORS` / `const UNKNOWN_COLOR` /
  `function roleColor()`。**别在同一个 `<script>` 里再声明一遍同名 const**
  —— `const` 重复声明会抛 SyntaxError，而一整段脚本抛错 = **白屏**
  （本项目在 `let ROLES` 那件事上栽过：声明位置挪一下就白屏）。
"""


# 曾经在这里写过一个 `css_vars()`，把 `:root` 那块的变量解析成 Python dict，
# 理由是"服务端渲染时需要一个色值"。**已经删掉了**，两个原因：
#
# 1. 它是个**解析器**，而我第一版就没写对 —— `--bg:#05070a; --panel:#0f1319;`
#    这样的行里有三个声明，按行 `partition(":")` 只拿得到第一个。
#    9 个变量返回 5 个，**不报错、不抛异常**，只是少了一半。
#    这正是本项目反复栽的那种形状：返回一个看起来完全正常的残缺结果。
# 2. 没有任何调用方。它是"以后可能会用到"的产物，而那种东西一旦
#    和 `:root` 漂移，就会变成一个**第二份真相**。
#
# 要用色值的话，页面里直接写 `var(--cyan)`；真需要 Python 侧的色值，
# 就从 `ROLE_JS` 那张表里取（它本来就只有一张表）。


#: CSS 自定义属性（`:root{...}` 整块，含其原始的 2 格缩进）。
#: ★ 别重新缩进它 —— `render_page()` 的输出要逐字节不变，见文件头。
THEME_CSS = r"""  :root{
    --bg:#05070a; --panel:#0f1319; --panel2:#0b0f14;
    --line:rgba(0,255,200,.15); --line-dim:rgba(0,255,200,.07);
    --cyan:#00ffc8; --amber:#ffb000; --magenta:#ff2d55; --blue:#00a3ff;
    --text:#c8d6d2; --dim:#5c6b70;
    --mono:ui-monospace,"SF Mono",Consolas,"Liberation Mono",monospace;
  }
"""


# ══ 折叠栏（2026-09-14）════════════════════════════════════════
#
# ## 为什么放在这里
#
# 和配色一样：两个页面要的是**同一套行为**，而"同一份东西写两遍就会漂移"
# 是这个项目付过学费的（幻觉过滤两份、TTS 夹具三份）。折叠看似只有几十行，
# 但它恰好是那种"一边记得存 localStorage、另一边忘了"的东西 ——
# 而两页的折叠行为不一致，用户是**看不出来为什么**的。
#
# ## ★ 为什么不塞进 THEME_CSS
#
# `test_theme.py` 第 2 节钉着 THEME_CSS 的**首尾**（`startswith("  :root{")` /
# `endswith("\n  }\n")`）和它后面紧跟的那句 `  *{box-sizing` ——
# 那是 Phase 6 抽取时"逐字节不变"留下的拼装契约，而且它红得**有道理**：
# THEME_CSS 的语义是「配色变量表」，不是「什么样式都能往里塞的桶」。
# ⇒ 新东西走**新的拼装点**，各页各自 `+ FOLD_CSS +` / `+ FOLD_JS +`。
#
# ## 契约（两个页面必须一致）
#
# 任何元素写上 `data-fold=<唯一 id>` 就成为一个可折叠块，约定：
#
# 1. 它的**第一个子元素**是标题 —— 点它、或聚焦后回车/空格，整块切换
# 2. 其余子元素是正文 —— 收起时 `display:none!important`
#    （正文常自带 display，普通权重压不住，理由见 FOLD_CSS 里那条注释）
# 3. **默认全部展开**；收起了哪几块记在 localStorage 的 `pma.fold`（数组）
#
# 标题认"第一个子元素"而不是加个 `.foldhead` 类，是为了**不动模板标记**：
# 现存标题既有 `<h2>`（agent 侧栏）又有 `<div class="shead">`（录入程序），
# 按类名就得回去改五处 HTML，而改 HTML 会碰到别处钉着的结构。
#
# ★ 折叠块**不**依赖 `renderVoiceJob` 那套 `started_at` 机制。那一套解决的是
#   "用户关掉了作业进度板，而下一轮轮询又把它画回来"——它折叠的是**会变的
#   内容**，所以要记住"关的是哪一个版本"。面板是静态的，没有版本可言。
FOLD_CSS = r"""
  /* ── 折叠栏：共用实现，见 theme.py ── */
  [data-fold] > :first-child{cursor:pointer; user-select:none}
  /* 指示符走 `::after`，**不动模板标记**。
     `float:right` 是为了让它在块级标题里贴到最右边（两侧栏的标题都是整条
     可点的，指示符在行尾最像"这一行可以收"）；标题是 flex 容器时 float
     会被忽略，那时它就是最后一个 flex item，靠 margin-left 与正文隔开。 */
  [data-fold] > :first-child::after{
    content:" −"; float:right; margin-left:9px; letter-spacing:0;
    font-size:11px; color:var(--dim)}
  [data-fold].collapsed > :first-child::after{content:" +"}
  [data-fold] > :first-child:hover::after{color:var(--cyan)}
  /* ★★ 这里的 `!important` 是**必须的**，不是偷懒（2026-09-14 人工验收发现）。
     收起靠给正文盖一个 `display:none`，而正文经常**自带 display** ——
     `#person .pf-f{display:flex}`（选择器带 id，权重 1,1,0）就**压过**这一条
     （属性 + 类 + `:not(:first-child)` = 0,3,0）。失效形态极隐蔽：
       · `.collapsed` 类**确实加上了**，`foldSet()` 照常落盘，那一串
         "点标题 → 收起"的 JS 测试**全是绿的**（它们只断言类名，DOM 桩不算 CSS）
       · 而浏览器里**一个像素都没收起来** —— 表现为「点标题没反应」
     也**不是 `#person` 独有的**：`#ask{display:flex}`、`#roster{display:flex}`
     都是折叠块的**直接子元素**，一样收不起来。
     ⇒ 所以修在**契约这一层**（一份实现、所有块同时生效），而不是回去给
       `#person .pf-f` 逐个降权重：那样只是挪开了这一次的冲突，下一个带 id 的
       display 规则又会把它顶掉，而且每加一块都要重查一遍。
     `display` 上挂 `!important` 是标准做法（浏览器给 `[hidden]` 的就是这条），
     这里语义也正好：**收起 = 正文必须消失，没有例外**。 */
  [data-fold].collapsed > :not(:first-child){display:none!important}
"""


#: 折叠栏的 JS。见上面 FOLD_CSS 那段说明（契约、为什么不塞进 THEME_CSS）。
#:
#: 三处刻意的健壮性，各自对应一个"用户会遇到的真事"：
#:
#: - `localStorage` 整个包在 try/catch 里：隐私模式/被策略禁用时**读会抛异常**，
#:   不接住就是整段脚本挂掉 = 白屏（本项目在 `let ROLES` 上栽过一次白屏）。
#:   接住之后的降级是"这一页的折叠记不住"，而不是"这一页用不了"。
#: - 存进去的东西**校验是不是数组**、元素是不是字符串：别的代码/旧版本/手改
#:   都可能留下别的东西。坏数据要当"没有记录"用，不能让它把页面带崩。
#: - 每次切换都**重新读一遍**再写（不是缓存一份在内存里）：两页各自
#:   `initFolds()` 一次，读-改-写基于磁盘上的真值，互不覆盖。
FOLD_JS = r"""/* ══════════════════════════════════════════════════════════
   折叠栏 —— 两个页面共用

   契约见 theme.py 的 FOLD_CSS。要点：块上写 `data-fold=<id>`，
   **第一个子元素是标题**，点它切换；收起状态记在 localStorage。

   ★ 这里**没有**任何"页面里有哪些块"的知识 —— 全部来自 `[data-fold]`。
     加一块新面板只要在 HTML 上写一个属性，不用回来改这个文件。
     这正是它值得共用、而不是每页抄一份的原因。
   ══════════════════════════════════════════════════════════ */
const FOLD_KEY = "pma.fold";

function foldSaved(){
  try{
    const raw = localStorage.getItem(FOLD_KEY);
    const arr = raw ? JSON.parse(raw) : [];
    return Array.isArray(arr) ? arr.filter(x => typeof x === "string") : [];
  }catch(e){
    return [];        // 坏了/不可用 = 没有记录，不是"用不了"
  }
}

function foldSave(ids){
  try{ localStorage.setItem(FOLD_KEY, JSON.stringify(ids)); }catch(e){}
}

/* 按 id 设一块的收起状态（`off=true` 是**收起**）。
 *
 * ★ 它是给"程序自己"用的那个口，不是给点击用的 —— 点击走 `initFolds()` 里
 *   绑的监听器。存在的理由是：**折叠状态是页面级偏好，而有些动作必须压过它**。
 *   具体那件事：agent 侧栏的 `#person`（人物档案）是可折叠的，于是会出现
 *   「用户点 SUBJECTS 里的名字 → 面板**收起着**打开 → 看起来什么都没发生」。
 *   那种"点了没反应"是最难查的失效形态，而它跟折叠本身无关 ——
 *   是"偏好"和"这一次的意图"打架。
 *   ⇒ 打开一份档案时显式展开（`openPerson()` 里那一行）。
 *
 * ★ 放在这里而不是让调用方直接碰 localStorage：键名和"是个数组"这两件事
 *   只能有一处知道，抄一份出去就是两份会各自漂移的实现。 */
function foldSet(id, off){
  for (const b of document.querySelectorAll("[data-fold]")){
    if (b.getAttribute("data-fold") !== id) continue;
    b.classList.toggle("collapsed", !!off);
    const head = b.firstElementChild;
    if (head) head.setAttribute("aria-expanded", off ? "false" : "true");
  }
  const now = foldSaved().filter(x => x !== id);
  if (off) now.push(id);
  foldSave(now);
}

/* 把一块的收起状态**从记录里抹掉**（不是"设成展开"）。
 *
 * ★ 存在的理由：「画面中的人」那些卡片的折叠 id 是 `pc-<body_id>`，而
 *   `body_id` **只涨不落** —— 人走出画面、卡片丢掉之后，那个 id 还留在
 *   记录数组里。只记不抹的话这个数组会一直涨，涨到 localStorage 写不进去
 *   为止；而 `foldSave()` 里那个 `try` 会**静默**吞掉写失败的异常，
 *   于是表现成「所有块的折叠状态从此不再保存」，界面上**看不出任何异常**。
 *   这是"有一天突然不记得了"那种最难查的形态。
 * ★ 和 `foldSet()` 的分工：`foldSet` 记的是"用户此刻选的"，`foldForget`
 *   处理的是"这一块已经不存在了"。丢掉卡片时调一次 ——
 *   **折叠状态的读写只此一份**，调用方不碰 localStorage、也不碰键名。 */
function foldForget(id){
  foldSave(foldSaved().filter(x => x !== id));
}

function initFolds(){
  const closed = foldSaved();
  for (const b of document.querySelectorAll("[data-fold]")){
    const id = b.getAttribute("data-fold");
    const head = b.firstElementChild;
    if (!id || !head) continue;
    const apply = (off) => {
      b.classList.toggle("collapsed", off);
      head.setAttribute("aria-expanded", off ? "false" : "true");
    };
    apply(closed.indexOf(id) >= 0);
    /* 状态每次都重新落一遍（重复调用要能反映最新的记录），但**监听器只绑一次**：
       绑两遍的后果是点一下切换两次 —— 表现为「点了没反应」，是那种最难查的
       失效形态。真页面只调一次，但这条的成本近乎零。 */
    if (head.getAttribute("data-fold-wired")) continue;
    head.setAttribute("data-fold-wired", "1");
    head.tabIndex = 0;
    /* 点击走 foldSet() —— 读-改-写落盘那三行只此一份。
       每一块各自再写一遍的话，改存储格式时要改的地方会随块数增长。 */
    const flip = () => foldSet(id, !b.classList.contains("collapsed"));
    head.addEventListener("click", flip);
    head.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " "){ e.preventDefault(); flip(); }
    });
  }
}"""


#: `ROLE_COLORS` / `UNKNOWN_COLOR` / `roleColor()`，含上方那段说明。
#: ★ 同上：原样，别动缩进。
ROLE_JS = r"""/* ══════════════════════════════════════════════════════════
   框的颜色 —— 按**角色**取色，不按人来取

   2026-09-13 改版。原方案是「每个已登记的人一个专属色」
   （people.id % palette）。现在改成角色色：颜色本身就是身份信号 ——
   看到黄色就是管理员，红色就是敌人，一眼就懂，不用去认名字。

   代价是没有了「每人一色」，两个普通人都显示青绿。这是明确的取舍：
   按角色区分身份，比按人区分个体更重要。

   ★ 这张表是颜色的**唯一**来源：影像上的框和侧边栏 SUBJECTS 都调
     roleColor()。两边各写一份的话，「列表颜色和框对不上」这种 bug
     迟早会出现 —— 而这一版恰恰就是要保证它们一致。
   ══════════════════════════════════════════════════════════ */
const ROLE_COLORS = {
  creator: "#ffd166",   // 创生人 ── 黄
  admin:   "#ffd166",   // 管理员 ── 黄（与创生人同色：都是"自己人"）
  known:   "#00ffc8",   // 普通人 ── 青绿
  enemy:   "#ff3b30",   // 敌人   ── 红
};
const UNKNOWN_COLOR = "#ffffff";   // 陌生人 ── 白

/* 取色统一走这里。传进来的 role 为 null/undefined 时落到白色 ——
   「没匹配上任何已登记的人」在语义上就是陌生人，不需要一个单独的标记 */
function roleColor(role){
  return ROLE_COLORS[role] || UNKNOWN_COLOR;
}"""
