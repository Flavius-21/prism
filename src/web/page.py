"""POI 风格页面的 HTML/CSS/JS

**全部内联在一个字符串里，包括 CSS 和 JS。** 不引 CDN、不引 npm、不引图片
或 SVG 文件。三个理由：

1. 这是隐私项目 —— 任何外部请求都是一次泄漏，哪怕只是字体
2. 要离线可用 —— 断网时界面不该变成白板
3. 只有一个页面 —— 拆成静态文件目录只会多出一堆路径要维护

## ★ 下面这个 `PAGE` 是**拼**出来的，不是一整段

有两块来自 `src/web/theme.py`（`+ THEME_CSS +` 与 `+ ROLE_JS +`）：
配色变量表和角色取色。原因见那个文件的头 —— 独立录入程序的页面
（`enroll_page.py`）要用**同一套**视觉语言，而写两遍的东西一定会漂移。

拼装点只有两处，都是显式的 `+`。**`render_page()` 的输出与拆分之前
逐字节相同**（40871 字节 / 同一个 sha256），`scripts/test_theme.py`
把这件事的判据（两块在输出里各出现一次、位置与拼装点一致、
`page.py` 源码里没有第二份）钉住了。

⇒ 改这里的时候：样式改动写在这一段里，**不要**把 theme 那两块的内容
  复制回来一份。复制回来的那份会和 theme 里的那份漂移，而页面上
  看不出来 —— 直到某天两边的颜色不一样。

## 版面：影像是主角

用户明确要求「实时影像可以大一些」。所以用
`grid-template-columns: minmax(0, 1fr) 400px`：侧边栏是**固定** 400px，
影像吃掉所有剩余空间。窗口拉宽时，收益全归影像。

侧边栏用固定宽度而不是百分比，是因为百分比会让两边一起变宽 ——
拉大窗口时影像只拿到六成收益。

## 框为什么由前端画，而不是服务端画进 JPEG

POI 的美感是**排版**美感：细线、字距、荧光辉光、L 形角标。
OpenCV 的 putText 画不出这个效果，而且改一次样式就要重跑一次推理。
代价是要把 bbox 单独送到前端（SSE），值得。
"""

from src.web.theme import FOLD_CSS, FOLD_JS, ROLE_JS, THEME_CSS


PAGE = (
    r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PERSONAL MACHINE</title>
<style>
"""
    + THEME_CSS
    + r"""  *{box-sizing:border-box;margin:0;padding:0}
  html,body{height:100%}
  body{
    background:var(--bg); color:var(--text); font-family:var(--mono);
    font-size:13px; line-height:1.5; overflow:hidden;
    display:grid; grid-template-rows:1fr auto;
    grid-template-columns:minmax(0,1fr) 400px;
    gap:1px; background-color:#000;
  }
"""
    # ★ 折叠栏的 CSS 走**新的拼装点**，不塞进 THEME_CSS —— 那一块的语义是
    #   「配色变量表」，而且 `test_theme.py` 第 2 节钉着它的首尾和它后面那句
    #   `  *{box-sizing`。理由写在 theme.py 里 FOLD_CSS 的说明中。
    + FOLD_CSS
    + r"""

  /* ── 实时影像格：吃掉所有剩余空间 ── */
  #stage{
    position:relative; background:#000; overflow:hidden;
    display:flex; align-items:center; justify-content:center;
  }
  #stage img{display:block; max-width:100%; max-height:100%;}
  /* 扫描线：用 repeating-linear-gradient，不引图片
     ★ z-index 曾经是 5，而覆盖层（#overlay）是 4 —— 于是扫描线**永远压在
       头部的标签上面**：名字、角色、基础信息那几行字上盖着一层条纹。
       它不难看，所以看不出来是错，只觉得"字有点糊"。
       ⇒ 扫描线只该盖住**画面**，不该盖住**读数**。降到 1（img 之上、
       overlay 之下）。 */
  #stage::after{
    content:""; position:absolute; inset:0; pointer-events:none; z-index:1;
    background:repeating-linear-gradient(
      to bottom, rgba(0,255,200,.022) 0 1px, transparent 1px 3px);
  }

  /* 覆盖层精确对齐到画面的实际显示区域（object-fit 会留黑边） */
  #overlay{position:absolute; pointer-events:none; z-index:4}

  /* ── 头部的框 ── */
  .box{position:absolute; border:1px solid currentColor;
       box-shadow:0 0 8px -2px currentColor, inset 0 0 12px -8px currentColor;
       transition:left .12s linear, top .12s linear,
                  width .12s linear, height .12s linear;
       color:var(--cyan)}
  /* L 形角标 —— POI 的观感主要来自这四笔 */
  .box::before,.box::after{
    content:""; position:absolute; width:9px; height:9px;
    border:2px solid currentColor;
  }
  .box::before{top:-2px; left:-2px; border-right:0; border-bottom:0}
  .box::after{bottom:-2px; right:-2px; border-left:0; border-top:0}

  .tag{
    /* 用 bottom:100% 锚在框上方，不用 top:-19px —— 标签是两行、高度不定，
       固定 top 会让它往下长、压到脸上。bottom 锚定才能保证整体悬在框外 */
    position:absolute; bottom:calc(100% + 4px); left:-1px; white-space:nowrap;
    background:var(--bg); padding:1px 5px; font-size:11px;
    letter-spacing:.06em; border:1px solid currentColor;
    text-shadow:0 0 6px currentColor;
  }
  /* 框贴着画面顶端时，上方没地方放标签 —— 翻到框下方。
     不翻的话人一站起来名字就被裁掉，而这恰恰是最常见的情况 */
  .box.tag-below .tag{bottom:auto; top:calc(100% + 4px)}
  .tag .conf{opacity:.6; margin-left:5px}
  /* 第二行：角色 + 基础信息，比名字小一号、暗一档，不喧宾夺主 */
  .tag .sub{display:block; font-size:10px; letter-spacing:.04em; opacity:.78}

  /* 第三行：**此刻**在做什么（`behavior.action_text()` 那一份措辞）。
     和上面那行风险是两件事：这一行说"现在"，风险那行说"这 8 秒里" */
  .tag .actline{display:block; font-size:10px; letter-spacing:.04em; opacity:.8}

  /* 第四行：**此刻**的表情（`emotion.LABELS_ZH` 那一份措辞）。
     ★ 同样是描述性的词（「表情：中性」），不写"这是个什么心情的人" ——
       硬规格：界面上只用描述性的说法。
     ★ **取不到就整行不出现**（后端给空串），所以这里没有"不可判"的样式，
       也不需要 —— 不显示比显示一个"没看到"干净。 */
  .tag .emoline{display:block; font-size:10px; letter-spacing:.04em; opacity:.8}

  /* 第五行：**这个人自己的**风险等级（视觉增强 Phase 6b）。
     ★ 它和上面那个横幅**不是同一个数**：横幅说的是整帧，这一行说的是框住的
       那个人。措辞都用「风险等级：X」是因为它们说的本来就是同一件事，
       只是对象不同（用户 2026-09-14 拍板时选的就是这个说法）。
     ★ **三档都会走到这里**。B 段（2026-09-14）把「后端只发中/高」翻掉了：
       不发"低"的那一版里，「低」和「还没算出来」在前端长得一模一样，
       于是每个人的框上永远是空的 —— 分不清"没事"和"没算"。现在
       「还没算出来」= **没有 risk 这个键**，前端因此画得出区别。
     ★ 「低」要**弱化**（dim 那一档，不是 cyan）：它是最常见的一档，
       框上人人一行醒目的话，看画面的人会当成人人都有问题。
     ★ 颜色与横幅**同一套变量**（amber / magenta）：同屏两处说的是同一件事，
       两套颜色会让人以为它们是两个指标。 */
  /* ★ 三档颜色**不带 `.tag`**。「画面中的人」卡片上也画这一行（用的是同一个
     `riskLine()`），选择器从前写成 `.tag .riskline.low` —— 那样卡片上那一行
     取不到色，而它看起来完全正常，只是**永远是灰的**（浏览器默认色）。
     颜色只此一份，排版各写各行（头框要 `display:block`，卡片里就是一行）。 */
  .riskline{letter-spacing:.04em}
  .riskline.low{color:var(--dim)}
  .riskline.mid{color:var(--amber)}
  .riskline.high{color:var(--magenta)}
  .tag .riskline{display:block; font-size:10px}

  /* ── 风险横幅（全局风险等级 · 2026-09-14 视觉增强 Phase 6）──
     ★ 压在**影像上**，不把影像往下推 —— 推下去的话整块版面会在等级变化的
       那一刻抖一下，而那一刻恰恰是最需要看清画面的时候。
     ★ 它说的是**整帧**的风险（全局），不是某个人的 —— 每个人的倾向等级
       将来跟着头框走（Phase 6b），两者不是同一个数，别摆在一起比。
     ★ z-index 6：高于覆盖层（4）和扫描线（1）。扫描线那件事本项目栽过一次：
       它压在标签上面，看起来只是"字有点糊"，其实是读数被盖住了。 */
  #riskbar{
    position:absolute; left:10px; top:10px; z-index:6;
    max-width:calc(100% - 20px);
    display:flex; align-items:flex-start; gap:9px;
    padding:6px 8px; font-size:12px; letter-spacing:.04em;
    background:rgba(5,7,10,.88); border:1px solid currentColor;
    box-shadow:0 0 14px -5px currentColor;
    color:var(--amber);
  }
  /* ★ 这一条不能少：下面给它写了 `display:flex`，而 flex 会**盖过**浏览器
     给 `[hidden]` 的那条 `display:none` —— 少了它，`bar.hidden = true`
     什么也不做，横幅永远挂在画面上，且不报错。 */
  #riskbar[hidden]{display:none}
  #riskbar.high{color:var(--magenta)}
  #riskbar .lv{font-weight:600; letter-spacing:.16em; white-space:nowrap}
  #riskbar .why{opacity:.88}
  #riskbar .x{background:transparent; border:0; color:inherit; opacity:.55;
              cursor:pointer; font-size:14px; line-height:1; padding:0 2px}
  #riskbar .x:hover{opacity:1}

  /* ── 侧边栏 ── */
  #side{
    background:var(--panel);
    /* ★ 原来是 `display:grid; grid-template-rows:auto minmax(0,1fr) auto`
       —— **3 条行轨，7 个子元素**（5 个 .panel + #person + #vjob）。
       那个本意是"吃掉剩余空间"的 `minmax(0,1fr)` 因此落在**第 2 个子元素
       Hearing** 上，而 Hearing 自己写着 `max-height:190px`，1fr 行被它自己
       的上限封死；Ask / Subjects / Modules 全是隐式 `auto` 行。
       ⇒ `#ask{flex:1}` 那条链**从来没真正生效过**，Ask 的高度一直是内容高度。
       这不是"参数没调好"，是行轨数错了 —— 多一个面板就错一格，且不报错。
       改成 flex 列：**不再需要数子元素个数**，加面板不会错位。 */
    display:flex; flex-direction:column;
    min-height:0;
    /* ★ 第五块面板（听觉）加进来之后，固定高度的面板加起来可能超过一屏，
       而 `body{overflow:hidden}` 会把超出的部分**无声地裁掉** ——
       症状是「Modules 那栏有时候不见了一半」，看起来像渲染 bug。
       让侧栏自己能滚：装得下时和以前完全一样（没有滚动条），
       装不下时用户至少能滚到。 */
    overflow-y:auto;
  }
  /* flex:none：面板按内容定高，不参与拉伸 —— 剩余空间留给侧栏自己滚。
     ★ 改成 flex 列之后，子元素默认 `flex-shrink:1`，装不下时**每一块都会
       被压扁**（包括标题），那是比裁掉底部更难看的形状。 */
  .panel{border-bottom:1px solid var(--line-dim); min-height:0; flex:none;
         display:flex; flex-direction:column}
  /* ★ 面板标题的样式。判据是「.panel 的直接子元素 h2」——
     所以**结构必须让 h2 当直接子元素**，否则这一条静默失效，那块面板的标题
     会掉回浏览器默认的大粗白字，而其它四块是青色小字距带 ▎。
     Ask 那块就栽在这上面：它的 h2 原本裹在一层 `display:flex` 的 div 里
     （为了让 #log 能 flex），于是 `.panel > h2` 匹配不到 —— 五个面板里
     它一个长得不一样。修的是**结构**（把 data-fold 挪到 section 上，
     h2 提成直接子元素），不是给这里补一条 `.panel > div > h2`：
     补选择器只是在盖症状，下一个面板再裹一层就又漏了。 */
  .panel > h2{
    font-size:10px; font-weight:600; letter-spacing:.22em; color:var(--cyan);
    padding:7px 12px; border-bottom:1px solid var(--line-dim);
    background:var(--panel2); text-transform:uppercase; flex:none;
  }
  .panel > h2::before{content:"▎"; margin-right:5px; opacity:.7}
  .body{padding:9px 12px; overflow-y:auto; min-height:0}

  .row{display:flex; justify-content:space-between; gap:10px; padding:2px 0}
  .row .k{color:var(--dim)}
  .row .v{text-align:right; font-variant-numeric:tabular-nums}

  .live{color:var(--cyan)} .warn{color:var(--amber)}
  .crit{color:var(--magenta)} .info{color:var(--blue)}
  .muted{color:var(--dim)}

  /* 呼吸点：表示在跑 */
  .dot{display:inline-block; width:7px; height:7px; border-radius:50%;
       background:currentColor; margin-right:6px; vertical-align:middle;
       box-shadow:0 0 7px currentColor; animation:breathe 2s ease-in-out infinite}
  @keyframes breathe{0%,100%{opacity:1}50%{opacity:.32}}

  /* ── 提问区 ── */
  /* ★ Ask 是唯一一块**吃掉剩余空间**的面板（其余 `.panel` 都是 flex:none）。
     不给它 `flex-grow` 的话，`#ask{flex:1}` 与 `#log{flex:1}` 那两条链
     全是死的 —— 而它们看起来完全正常，只是不生效。
     为什么是 `flex:1 1 auto` 而不是 `1 0 auto`：侧栏装不下时要**允许它被压**，
     否则撑出去的部分会被 `body{overflow:hidden}` 无声裁掉。
     `flex-grow` 只在**有剩余空间**时起作用，所以它不会把别的面板挤出去。 */
  /* ★★ 但「允许被压」不等于「允许压到零」（2026-09-14 人工验收发现）。
     原来这里是 `min-height:0`，把地板也拆了。而**整条侧栏只有 Ask 一个人
     flex-shrink 不为 0**（其余 `.panel` 都是 `flex:none`）—— 于是
     **展开任何一块面板，被拿走空间的全是 Ask**。两个症状同一个根因：
       · 打开别的栏 → Ask 很窄（`#log` 的 min-height 也是 0，被压到零，
         只剩标题 + 输入框；`#log` 的 max-height 管不住这一侧）
       · 打开 Subjects → 它长高之后正好**接管** Ask 让出的那块地，
         看着像"盖在 Ask 上面"。那不是叠层，是同一条 flex 链的后果。
     地板取「标题 + 输入框 + 三四行对话」：
       · 装得下时与没有它**完全一样**（地板低于自然高度，不参与布局）
       · 装不下时 Ask 停在地板，`#side{overflow-y:auto}` 才真正开始滚 ——
         而不是把 Ask 压没（原来那样，滚动条永远不出现，因为内容"装下了"）
     为什么带 24vh：矮窗口里跟着窗口走，否则地板本身就成了溢出的来源。 */
  .panel[data-fold="ask"]{flex:1 1 auto; min-height:min(150px,24vh)}
  #ask{display:flex; flex-direction:column; min-height:0; flex:1}
  /* ★ 上界是必要的：#log 原来是**唯一没有上界的滚动区**，对话一长侧栏就被
     撑得比一屏还高（`flex:1` 那条又不生效，等于纯内容高度）。
     有了它，聊多久侧栏都还是一屏内的事 —— 长对话在讨论区里滚，不是把
     下面的面板顶出屏幕。32vh 与 300px 取小：矮窗口里跟窗口走，高窗口里封顶。 */
  #log{flex:1; overflow-y:auto; padding:9px 12px; min-height:0;
       max-height:min(32vh,300px)}
  .msg{margin-bottom:9px; word-break:break-word}
  .msg .who{font-size:10px; letter-spacing:.14em; color:var(--dim);
            display:block; margin-bottom:2px}
  .msg.me .who{color:var(--blue)}
  .msg.ai .who{color:var(--cyan)}
  .msg.me .txt{color:#9fb3ae}
  .msg.ai .txt{white-space:pre-wrap}
  .msg.err .txt{color:var(--magenta)}
  .thinking{color:var(--amber); font-size:12px}
  .thinking::after{content:"…"; animation:dots 1.2s steps(4,end) infinite}
  @keyframes dots{0%{content:""}25%{content:"."}50%{content:".."}75%{content:"..."}}

  /* `margin-top:auto`：Ask 长出剩余空间、而 #log 已经顶到自己的 max-height
     时，多出来的那截留在哪由这里决定。不加的话输入框会浮在半空、下面空一片。
     auto 把它推到面板底部，多出来的空间落在对话区和输入框之间。 */
  #askform{display:flex; gap:6px; padding:8px 10px; margin-top:auto;
           border-top:1px solid var(--line-dim); flex:none}
  #q{
    flex:1; background:#070a0e; border:1px solid var(--line);
    color:var(--text); font-family:var(--mono); font-size:13px;
    padding:7px 9px; outline:none;
  }
  #q:focus{border-color:var(--cyan); box-shadow:0 0 0 1px rgba(0,255,200,.18)}
  #send{
    background:transparent; border:1px solid var(--line); color:var(--cyan);
    font-family:var(--mono); font-size:11px; letter-spacing:.1em;
    padding:0 13px; cursor:pointer;
  }
  #send:hover{background:rgba(0,255,200,.09)}
  #send:disabled{opacity:.35; cursor:not-allowed}

  /* ── 列表项 ── */
  .item{padding:5px 0; border-bottom:1px solid rgba(255,255,255,.035)}
  .item:last-child{border-bottom:0}
  .item .name{color:var(--cyan)}
  .item .meta{color:var(--dim); font-size:11px}
  .item[data-person]{cursor:pointer}
  .item[data-person]:hover{background:rgba(255,255,255,.03)}
  /* 角色标签跟在名字后面。做成小号大字距，像 POI 的身份注释 */
  .item .role{font-size:9px; letter-spacing:.16em; opacity:.62; margin-left:6px}
  .ev{display:flex; gap:8px; padding:3px 0; font-size:12px}
  .ev .t{color:var(--dim); flex:none; font-variant-numeric:tabular-nums}
  .ev .d{overflow:hidden; text-overflow:ellipsis; white-space:nowrap}

  /* ── 态势面板里的线索条目 ──
     每条线索 = 「因为什么」+「具体读数」。刻意**不做成可折叠的一层**：
     面板要能一眼看完，展开动作留给"看细节"的场合（目前没有那个场合）。 */
  .clue{display:flex; gap:8px; padding:2px 0; font-size:12px}
  .clue .zh{color:var(--cyan); flex:none}
  .clue .dt{color:var(--dim); overflow:hidden; text-overflow:ellipsis;
            white-space:nowrap}
  /* 面板里的小节标题（「线索」「读数」）。**不写 text-transform:uppercase**
     —— 这几行是中文，大写变换对中文字符什么也不做，留着就是一条
     看着生效、实际不生效的规则（本项目对这类东西的判词是"总有一天有人
     照着它改英文标签，然后发现哪儿都没变"）。 */
  .shead2{font-size:10px; letter-spacing:.16em; color:var(--dim);
          padding:7px 0 2px}

  /* 人名输入行 —— 「+ 档案」（视觉）和「录声纹 / 试音」（听觉）长得一模一样，
     所以共用这三条规则。分成两份写的话，改了一边忘一边，两边就会**慢慢**长歪，
     而"慢慢长歪"是没人会去查的那种不一致 */
  #roster, #vroster{display:flex; gap:6px; padding:8px 10px;
          border-top:1px solid var(--line-dim); flex:none}
  #who, #vwho{flex:1; min-width:0; background:#070a0e; border:1px solid var(--line);
       color:var(--text); font-family:var(--mono); font-size:12px;
       padding:5px 8px; outline:none}
  #reg, #plist, #vrec, #vtest{background:transparent; border:1px solid var(--line);
       color:var(--cyan); font-family:var(--mono); font-size:11px;
       padding:0 11px; cursor:pointer; flex:none}
  #vrec:disabled, #vtest:disabled{opacity:.35; cursor:not-allowed}
  /* ★ `#roster` 现在是**三个**盒子（输入框 + 两个按钮）。不换行的话第三个按钮
       会把输入框压窄 —— 和下面 `#vroster` 同一条理由，用同一个办法。 */
  #roster{flex-wrap:wrap}
  /* ★ 提示要**独占一行**：`#vroster` 是 flex 行，不换行的话这句会挤在
       「试音」右边把按钮压窄 —— 而它是"按下去之前要读到"的那句，
       挤成一小条就白写了。顺带让窄窗口下按钮自己换行，不互相压。 */
  #vroster{flex-wrap:wrap}
  #vroster .vhint{flex:1 0 100%; font-size:10px; color:var(--dim);
       font-family:var(--mono); margin-top:1px}
  /* 语音回答开关。**常驻一行**（不是只在有回复时才出现）——
     用户要在"喊醒它之前"就能决定它要不要出声。
     ★ 态势面板底下那个「线索」开关（Phase 6b）和它是**同一个形状**，
       所以规则写在一起 —— 两个勾选框长着两个样子，看起来就像两件事。 */
  #vreply-wrap, #vclues-wrap{display:flex; align-items:center; gap:7px;
       padding:7px 10px; border-top:1px solid var(--line-dim); flex:none;
       cursor:pointer; font-family:var(--mono); font-size:11px;
       color:var(--text)}
  #vreply, #vclues{accent-color:var(--cyan); margin:0; flex:none;
       cursor:pointer}
  #vreply-note, #vclues-note{font-size:10px; margin-left:auto}

  /* ── 声纹作业进度（录声纹 / 试音）── */
  #vjob{flex:none; border-top:1px solid var(--line-dim); padding:8px 10px;
        background:rgba(0,0,0,.22); font-size:11px; max-height:150px;
        overflow-y:auto}
  #vjob[hidden]{display:none}
  #vjob .vhead{display:flex; justify-content:space-between; align-items:center;
               margin-bottom:5px}
  #vjob .vtitle{font-size:10px; letter-spacing:.2em; color:var(--cyan)}
  #vjob .vx{background:transparent; border:0; color:var(--dim);
            font-family:var(--mono); font-size:13px; cursor:pointer; padding:0 4px}
  #vjob .vx:hover{color:var(--magenta)}
  #vjob .vmsg{font-size:11px; margin-bottom:4px}
  #vjob .vline{color:var(--dim); font-size:10px; padding:1px 0;
               font-variant-numeric:tabular-nums}
  #vjob .vres{font-size:11px; color:var(--dim); margin-top:5px;
              display:flex; flex-wrap:wrap; gap:2px 12px}
  #vjob .vres b{color:var(--text); font-weight:400}

  /* ── 「念这一句」 ──
     字号刻意比正文（13px）大一档：它是**站在电脑前要念出来的字**，
     和界面上的读数不是一类东西。 */
  #vsay{margin:8px 10px; padding:7px 9px; border:1px solid var(--line);
        background:rgba(0,255,200,.05)}
  #vsay[hidden]{display:none}
  #vsay .vsay-k{font-size:10px; letter-spacing:.14em; color:var(--dim);
                margin-bottom:3px}
  #vsay .vsay-t{font-size:14px; color:var(--cyan); line-height:1.5;
                word-break:break-word}
  #vsay .vsay-n{font-size:10px; color:var(--dim); margin-top:3px}

  /* ── 人物档案：查看 / 编辑 ── */
  /* ★ 上界同上：档案字段（姓名/角色/国籍/生日/身份/备注/声纹…）一多，
     #person 会把侧栏撑得很长，而它原先也没有上界。 */
  #person{flex:none; border-top:1px solid var(--line-dim); padding:9px 10px;
          background:rgba(0,0,0,.22);
          max-height:56vh; overflow-y:auto}
  #person[hidden]{display:none}
  #person .pf-head{display:flex; align-items:center; margin-bottom:7px}
  #person .pf-title{font-size:10px; letter-spacing:.2em; color:var(--cyan)}
  #person .pf-f{display:flex; align-items:center; gap:7px; margin-bottom:5px}
  #person .pf-f label{flex:none; width:34px; font-size:10px; letter-spacing:.1em;
                      color:var(--dim)}
  #person .pf-f input, #person .pf-f select, #person .pf-f textarea{
    flex:1; min-width:0; background:#070a0e; border:1px solid var(--line);
    color:var(--text); font-family:var(--mono); font-size:12px;
    padding:4px 7px; outline:none;
  }
  #person .pf-f input:focus, #person .pf-f select:focus,
  #person .pf-f textarea:focus{border-color:var(--cyan)}
  #person .pf-f textarea{resize:vertical; min-height:28px; max-height:70px}
  #person .pf-f select{cursor:pointer}
  /* 生日期控件在暗色主题下默认是白的，这里压暗，否则整块刺眼 */
  #person input[type=date]{color-scheme:dark}
  #person .pf-act{display:flex; gap:6px; align-items:center; margin-top:8px}
  #person .pf-act button{background:transparent; border:1px solid var(--line);
                         color:var(--cyan); font-family:var(--mono); font-size:11px;
                         padding:4px 12px; cursor:pointer}
  #person .pf-act button.pf-save{border-color:var(--cyan)}
  #person .pf-act button:disabled{opacity:.4; cursor:not-allowed}
  #person .pf-chk{display:flex; align-items:center; gap:5px; font-size:11px;
                  color:var(--dim); cursor:pointer; margin-right:auto}
  #person .pf-msg{font-size:11px; margin-top:6px; min-height:14px}
  #person .pf-msg.ok{color:var(--cyan)} #person .pf-msg.err{color:var(--magenta)}
  /* 只读的档案详情（没填的字段后端就不传值，这里也不渲染空行） */
  #person .pf-info{font-size:11px; color:var(--dim); margin-bottom:8px;
                   display:flex; flex-wrap:wrap; gap:3px 12px}
  #person .pf-info b{color:var(--text); font-weight:400}

  /* ── 「画面中的人」卡片（`#person` 的**列表模式** · 2026-09-14）──
     用户原话：「我想把人物档案打开后显示的是画面中每个人物的档案栏
     （**同样可伸缩**）」—— 所以每张卡片自己就是一个折叠块，
     `data-fold="pc-<body_id>"`，★ **第一个子元素必须是 `.pc-head`**（折叠契约）。
     ★ 「← 返回」放头部但**不能靠冒泡**：折叠的监听器绑在整个 `.pf-head` 上，
       点它会**同时**返回和收放。见 openPerson 里那个 stopPropagation 的注释。 */
  #person .pf-back{background:transparent; border:1px solid var(--line);
                   color:var(--cyan); font-family:var(--mono); font-size:10px;
                   padding:2px 7px; margin-right:8px; cursor:pointer; flex:none}
  #person .pcard{border-left:2px solid var(--line); padding:6px 0 6px 9px;
                 margin-bottom:7px}
  #person .pcard:last-child{margin-bottom:0}
  #person .pc-head{font-size:12px}
  #person .pc-head .role{font-size:9px; letter-spacing:.16em; opacity:.62;
                         margin-left:6px}
  #person .pc-body{margin-top:4px; font-size:11px; color:var(--dim)}
  #person .pc-open{margin-top:6px; background:transparent;
                   border:1px solid var(--line); color:var(--cyan);
                   font-family:var(--mono); font-size:10px; padding:2px 9px;
                   cursor:pointer}
  /* 「已离开」是**陈述**不是警告 —— 所以只是变淡，不加感叹号也不上色。
     颜色一律不上：他走了这件事和他此刻是什么等级是两码事。 */
  #person .pcard.gone{opacity:.45}
  #person .pcard.gone .pc-head{color:var(--dim)}
  #person .pc-gone{font-size:10px; margin-left:6px}
  #person .pc-empty{font-size:12px; color:var(--dim)}

  /* ── 模块开关 ── */
  .mod{display:flex; justify-content:space-between; align-items:center;
       padding:6px 0; border-bottom:1px solid rgba(255,255,255,.035)}
  .mod:last-child{border-bottom:0}
  .sw{background:transparent; border:1px solid var(--line); color:var(--dim);
      font-family:var(--mono); font-size:10px; letter-spacing:.1em;
      padding:3px 9px; cursor:pointer; min-width:60px}
  .sw.on{color:var(--cyan); border-color:var(--cyan)}
  .sw:disabled{opacity:.3; cursor:not-allowed}

  /* ── 底栏 ── */
  #foot{
    grid-column:1/-1; background:var(--panel2); border-top:1px solid var(--line);
    padding:5px 12px; font-size:11px; color:var(--dim);
    display:flex; gap:18px; flex-wrap:wrap; align-items:center;
  }
  #foot .sep{opacity:.3}

  /* ── 窄窗口降级为上下堆叠 ── */
  @media (max-width:1100px){
    body{grid-template-columns:1fr; grid-template-rows:auto 1fr auto;
         overflow:auto}
    #stage{height:56vh}
    #side{border-top:1px solid var(--line)}
    #log{max-height:220px}
  }
  ::-webkit-scrollbar{width:7px;height:7px}
  ::-webkit-scrollbar-thumb{background:rgba(0,255,200,.16)}
  ::-webkit-scrollbar-track{background:transparent}
</style>
</head>
<body>

<!-- ══ 实时影像 ══ -->
<div id="stage">
  <img id="feed" src="/stream" alt="">
  <div id="overlay"></div>
  <!-- ══ 风险横幅（全局风险等级）══
       ★ 措辞只用描述性的词：「风险等级」+ 线索名。**不许**出现「威胁」
         「攻击性」「愤怒」这类下结论的词 —— 那是替用户做判断。
         `scripts/test_web.py` 有一条断言盯着这几个词，全文件都不许有。
       ★ 等级到「低」就整条消失（用户拍板：低=面板可见、不落库、不弹横幅）。
         「中」和「高」才出来，高是红色。
       ★ × 只是**收起这一条**：记已读的凭据是服务端的 `risk_id`（落库那条的
         行号），所以同一条风险在你点掉之后不会再弹回来；换一条新的（新的
         id）会重新出现。这一层是页面内的，刷新后没读过的那条会再出现 ——
         这是有意的：刷新之后你确实没看过它。 -->
  <div id="riskbar" hidden>
    <span class="lv" id="riskbar-lv"></span>
    <span class="why" id="riskbar-why"></span>
    <button class="x" id="riskbar-x" type="button" title="收起（不再提示这一条）">×</button>
  </div>
</div>

<!-- ══ 侧边栏 ══ -->
<aside id="side">

  <!-- ★ 侧栏每个面板都带 `data-fold=<id>`：点标题整条收起/展开，状态记在
       localStorage（见 theme.py 的 FOLD_CSS/FOLD_JS）。标题就是"第一个子元素"，
       所以不用给 h2 加类名 —— 契约写在 theme.py 里，两个页面共用同一份实现。 -->
  <section class="panel" data-fold="status">
    <h2>Status</h2>
    <div class="body" id="status"></div>
  </section>

  <!-- ══ 态势（全局风险等级）══
       ★ 标题用英文 "Situation" 是为了和上面四块一致（Status / Hearing /
         Ask / Subjects），面板**正文**全是中文 —— 这个侧栏一直是这个分工。
       ★ 折叠契约：data-fold 挂在 section 上、**第一个子元素是 h2**
         （见 theme.py 的 FOLD_CSS/FOLD_JS）。加新面板时唯一要守的就是这条。
       ★ 这一块和横幅说的是**同一个数**（整帧的风险等级），只是横幅是
         "变的那一刻立刻告诉你"、这里是"随时能看到它现在是什么、因为什么"。
       ★ 这里**没有表情那一行**，理由和"接没接"无关：这一块说的是
         **整帧 / 环境**，而表情是**某个人的脸** —— 摆在这儿等于拿它去说
         环境。表情上屏了（2026-09-14），但**只上头框**，就是这条。
         ⚠️ 本条原文写的是「表情分类还没定案…所以还没接进来」，那句在
         表情上屏之后就成了假话；Phase 7 收口时改掉。 -->
  <section class="panel" data-fold="situation">
    <h2>Situation</h2>
    <div class="body" id="situation" style="max-height:230px"></div>
    <!-- ★ 这个开关管的是**头框上**那一行（每个人自己的等级），不是这一块
         面板（整帧的等级）—— 面板里的线索**始终**都在，它本来就是
         "因为什么"那一栏。所以勾选框贴着面板底部、措辞点名"头框"，
         否则用户会以为这个勾管的是上面那块面板。
       ★ 左边说的是勾的是什么，右边说的是**此刻的效果**，一个词都不重复
         （和旁边那个「念出回答」同一条约定）。 -->
    <label id="vclues-wrap" for="vclues">
      <input id="vclues" type="checkbox">
      <span>头框上跟一句线索</span>
      <span class="muted" id="vclues-note"></span>
    </label>
  </section>

  <!-- ══ 听觉 ══
       和视觉共用同一个 /api/state（2 秒一拉），**不另开一条状态通道** ——
       两条通道各有一个计时器，然后慢慢跑偏，最后可能一边显示"正在听"
       一边显示"已停止" -->
  <section class="panel" data-fold="hearing">
    <h2>Hearing</h2>
    <div class="body" id="hearing" style="max-height:190px"></div>
    <div id="vroster">
      <input id="vwho" placeholder="姓名（录声纹）" autocomplete="off">
      <button id="vrec" type="button">录声纹</button>
      <button id="vtest" type="button">试音</button>
      <!-- ★ 这一句是本轮**唯一新增**的文字，而且是必须的：
           句子改成「点了才出现」之后，屏幕上就没有任何地方提前告诉用户
           "按下去会有提示"，他只会看到按了之后突然冒出来一句话。
           它守的是上一轮那条诉求（用户要在念之前知道念什么）——
           只是把"提前摆着"换成了"提前知道去哪看"。 -->
      <div class="vhint">按「录声纹」，这里会告诉你要念哪一句</div>
    </div>
    <!-- ══ 「念这一句」 ══
         ★ 用户原话（上一轮）：「录声纹我要说什么我也不知道啊」。在那之前，
           那句话**从来没进过浏览器**：`ENROLL_SENTENCE` 唯一的出口是
           `enroll()` 的 `prompt` 回调，而两个网页调用点都没传 ——
           不传就是既不提示也不等，用户看到的只有「第 1/3 遍」。
         ★ 位置**在按钮之后**（上一版在按钮之前，那条顺序断言本轮反转了）。
           理由是本节随之而来的那件事：它现在**点了才出现**，而它一出现
           就会把下面的东西推下去 —— 摆在按钮上方的话，被推下去的正是
           用户刚点过的按钮那一排。摆在下方，按钮纹丝不动。
         ★ 句子由 /api/state 下发，不在页面里写死 —— 写死就会和
           src/audio/enroll.py 里那句漂移。 -->
    <div id="vsay" hidden>
      <div class="vsay-k" id="vsay-head"></div>
      <div class="vsay-t" id="vsay-text"></div>
      <div class="vsay-n">离麦克风正常距离，别凑近也别喊</div>
    </div>
    <!-- ══ 语音回答开关 ══
         ★ 用户原话：「选中时语音和文字都有，取消勾选后只有文字输出」。
         ★ 它**不是**配置项：配置写"默认值和理由"，`data/hearing.json` 写
           "用户此刻选了什么"（和 `data/modules.json` 同一条分工）。
           于是勾一下**立刻生效**，不用重启听觉模块。
         ★ 状态由 `/api/state` 下发（`h.voice_reply`），**不在页面里存** ——
           页面自己存的话，另一台设备/CLI 改过之后这个勾就是错的。 -->
    <!-- ★ 标签原来是「语音回答（勾上=念出来，取消=只出文字）」，
         右边又跟一个「会出声 / 只出文字」—— **同一件事说两遍，还是两套词**。
         用户要的两条语义本来就是这样：文字**始终**都有，这个勾只决定
         要不要**多念一遍**。所以左边只说这一件事（勾的是什么），
         右边只说**此刻的效果**（现在是哪样），一个词都不重复。
         ★ 左边括号里那句「文字始终都有」不是装饰：没有它，用户没法从
           "取消勾选"推断出"文字还在"，而上一轮的反馈正是"只有文字时不要播语音"
           —— 那句话就是在回答它。 -->
    <label id="vreply-wrap" for="vreply">
      <input id="vreply" type="checkbox">
      <span>念出回答（文字始终都有）</span>
      <span class="muted" id="vreply-note"></span>
    </label>
    <div id="vjob" hidden></div>
  </section>

  <section class="panel" data-fold="ask">
    <!-- ★★ 这一块的形状改过一次，原因是**结构性**的、不是排版问题：
        它原来是 `<section class="panel">` 里裹一层 `<div data-fold="ask"
        style="display:flex;…">`，h2 在**那层 div** 里 —— 于是
        `.panel > h2`（标题样式）**匹配不到它**。
        后果：另外四个面板的标题是青色小字距带 ▎，Ask 的是浏览器默认的大粗
        白字。五个面板一个长得不一样，而 CSS 那条规则本身完全正确。
        ⇒ 现在 `data-fold` 挂在 section 上、h2 是它的**第一个子元素**：
           折叠契约满足，`.panel > h2` 也匹配得上，那层内联 flex 样式
           （本来就是为了给 #log 让出高度）也一并删了 —— 它做的事
           `.panel[data-fold="ask"]` 和 `#ask` 那两条规则已经做了。
        ★ 加新面板时唯一要注意的还是折叠契约：**第一个子元素是标题**。 -->
    <h2>Ask</h2>
    <div id="ask">
      <div id="log"></div>
      <form id="askform" autocomplete="off">
        <input id="q" placeholder="问点什么…" autocomplete="off">
        <button id="send" type="submit">SEND</button>
      </form>
    </div>
  </section>

  <section class="panel" data-fold="subjects">
    <h2>Subjects · Events</h2>
    <div class="body" style="max-height:230px">
      <div id="subjects"></div>
      <div id="events" style="margin-top:9px"></div>
    </div>
    <div id="roster">
      <input id="who" placeholder="姓名（新建档案）" autocomplete="off">
      <button id="reg" type="button">+ 档案</button>
      <!-- ★ 「画面中的人」= `#person` 的**列表模式**（卡片，同样可伸缩）。
           用户 2026-09-14 原话：「我想把人物档案打开后显示的是画面中每个人物的
           档案栏（同样可伸缩）」。入口放在这一行，因为它和 `#reg` 是同一件事的
           两个方向：`#reg` 是"我要建一个"，这个是"看看现在都有谁"。 -->
      <button id="plist" type="button"
              title="列出画面中的每个人（可伸缩）">画面中的人</button>
    </div>
    <!-- ★ 人物档案面板挂折叠契约：展开后它很长（十来个字段 + 两排按钮）。
         `data-fold` 写在**这个 div 上**（不是写在每次重建的 innerHTML 里），
         所以它在 openPerson 反复换内容时活得好好的。
         ⚠️ 它的**第一个子元素**必须是标题（契约要求），也就是下面
         openPerson 里那个 `.pf-head` —— 改模板时别在它前面插东西。 -->
    <div id="person" data-fold="person" hidden></div>
  </section>

  <section class="panel" data-fold="modules">
    <h2>Modules</h2>
    <div class="body" id="modules" style="max-height:150px"></div>
  </section>

</aside>

<div id="foot"></div>

<script>
"use strict";

"""
    + ROLE_JS
    + r"""

/* 角色词表 [{value,label}]，由 renderState 从 /api/state 填进来。
   ★ 必须声明在这里（脚本顶部），不能挪到下面人物档案那一段去：
     renderState 会在启动时就被 pollState 调到，而 `let` 有暂时性死区 ——
     声明若落在调用点之后，会抛 ReferenceError 让**整段脚本不执行 = 白屏**。
     它和 ROLE_COLORS 本来就是一对，放一起也更好找。 */
let ROLES = [];

/* 姓名 → 档案，由 /api/people 填。头部标签的第二行从这儿取。
   ★ 同样声明在顶部（理由同上）。
   为什么不走每帧的 SSE：档案几小时才变一次，检测是 10Hz 在变 ——
   把国籍年龄塞进 SSE 是拿 10Hz 的带宽搬几乎不变的数据。 */
let PROFILES = {};

/* 未知人的编号：POI 的"UNKNOWN #3"就是来自这种带编号的方框。
   ★ **匹配不在这里做了**（C 段，2026-09-14）。旧版前端自己拿 IoU 匹配前后帧
     （iou / assignTrackId / TRACK_TTL 那一套），只为让编号别乱跳；现在后端
     给的是**身体轨迹**（`body_id`），它本来就在做这件事 —— 而且是**为了身份**
     在做的（硬规格：身份粘身体不粘脸）。前端再养一套匹配就是同一份东西写
     两遍，两套编号对不上时表现是**名字/风险挂到隔壁那个人头上**：数字都在
     合理范围内，只是属于别人。
   ★ 但显示用的编号**得另发一套**：`body_id` 是单调增长的（`tracker._next_id`
     只加不减），一场几小时下来屏幕上会出现 "UNKNOWN #247"。所以按 body_id
     **首次出现的顺序**从 1 编起 —— 这是渲染层的事，没有推翻上面那条
     "真相只有一份"：这里只是把 body_id 翻成一个给人看的数字。
   ★ 编号会随身体轨迹一起回收：超过 TTL 没再出现就放掉，下次出现是新的人。
   ★ 而且**回收后再发出去**（FREE 那个栈）：只删不放的话，nextShown 和
     body_id 一样只涨不落，屏幕上迟早还是 "UNKNOWN #247"。放回去之后，
     编号总数就等于"同时在场的人数"，谁走了那个号给下一个人 ——
     旧版（IoU 那套）也是这个行为，观感上画面里出现的永远是 #1 #2 #3。 */
let SHOWN = new Map();     // body_id -> {n, seen}
let nextShown = 1;
let FREE = [];             // 回收下来的编号，优先发这些
const SHOWN_TTL = 3000;

function shownNum(bodyId, now){
  let v = SHOWN.get(bodyId);
  if (!v){
    v = {n: FREE.length ? FREE.pop() : nextShown++};
    SHOWN.set(bodyId, v);
  }
  v.seen = now;
  return v.n;
}

function reapShown(now){
  for (const [id, v] of SHOWN){
    if (now - v.seen > SHOWN_TTL){ SHOWN.delete(id); FREE.push(v.n); }
  }
}

/* ══════════════════════════════════════════════════════════
   覆盖层对齐

   画面用 object-fit 显示，实际显示区域可能小于容器（左右或上下留黑边）。
   框必须画在**实际画面**上，所以要算出那个矩形。
   不这么做的话，窗口比例一变框就整体偏移 —— 而偏移量还随窗口大小变化，
   看起来像识别不准，实际是坐标系错位。
   ══════════════════════════════════════════════════════════ */
function alignOverlay(){
  const img = document.getElementById("feed");
  const stage = document.getElementById("stage");
  const ov = document.getElementById("overlay");
  const nw = img.naturalWidth, nh = img.naturalHeight;
  if (!nw || !nh) return null;

  const cw = stage.clientWidth, ch = stage.clientHeight;
  const scale = Math.min(cw / nw, ch / nh);
  const w = nw * scale, h = nh * scale;
  ov.style.width = w + "px";
  ov.style.height = h + "px";
  ov.style.left = ((cw - w) / 2) + "px";
  ov.style.top = ((ch - h) / 2) + "px";
  return {w, h};
}

/* ══════════════════════════════════════════════════════════
   人物档案 → 头部标签的第二行
   ══════════════════════════════════════════════════════════ */

async function loadProfiles(){
  try{
    const r = await fetch("/api/people");
    const j = await r.json();
    const m = {};
    for (const p of (j.people || [])) m[p.name] = p;
    PROFILES = m;
  }catch(e){
    // 拿不到档案只是少显示一行字，画面本身不该受影响。
    // 所以这里既不弹错也不清空已有的映射
  }
}

/* 第二行内容：角色 + 基础信息。
   ★ 只拼有值的字段。空字段**整段不出现** —— 拼出一个「国籍：」后面空着，
   看的人会以为这是一个真的空值，比不显示更糟。
   顺序是有讲究的：角色（创生人/管理员/敌人）是最要紧的标记，放最前；
   后面才是国籍、年龄、身份。 */
function profileLine(name){
  const p = PROFILES[name];
  if (!p) return "";
  const bits = [];
  if (p.role_desc)  bits.push(p.role_desc);
  if (p.nationality) bits.push(p.nationality);
  if (p.age != null) bits.push(p.age + "岁");
  if (p.occupation)  bits.push(p.occupation);
  if (!bits.length) return "";
  return '<span class="sub">' + esc(bits.join(" · ")) + '</span>';
}

/* ══════════════════════════════════════════════════════════
   「画面中的人」—— `#person` 的**列表模式**（2026-09-14）

   用户原话：「我想把人物档案打开后显示的是画面中每个人物的档案栏
   （同样可伸缩）」。单人表单那一套（`openPerson`）**一个字没动** ——
   这是同一个面板的另一种模式，靠 `PERSON_MODE` 分，共用同一个 `#person`。

   ★ 数据源是 **SSE 那一帧的 `people`**，不是 `/api/state` 的 `st.home`：
     后者**只有登记在册的人**，而这张表要把「未登记」的也列出来 ——
     那正是用户想看的（说不清是谁的那个人到底有几个）。所以要把最后一帧
     存下来（`LAST_PEOPLE`）。
   ★ 10Hz 重画整张表是白费，所以用**签名**挡一道，内容真变了才重建 ——
     和 `app.py` 的 `risk_signature` 是同一个办法（那边挡的是 SSE 带宽）。
     签名里必须含「在场 / 已离开」这一位，否则**人走了卡片不会变成「已离开」**
     （那一帧的内容签名和上一帧一样）。
   ══════════════════════════════════════════════════════════ */
let PERSON_MODE = "single";   // "single" = 单人表单 / "list" = 画面中的人
let LAST_PEOPLE = [];         // SSE 最近一帧的 people（后端按身体轨迹发的那份）
let PCARD_SIG = "";           // 上一次渲染用的签名
let PCAME_FROM_LIST = false;  // 这次单人表单是从列表点进去的吗（决定要不要「← 返回」）

/* body_id -> {lastSeen, person}。人走出画面后 `LAST_PEOPLE` 里就没有他了，
   所以**离场那张卡片的内容只能从这儿取** —— 不能再从最后一帧找。
   ★ 卡片不能在人走出画面的**那一刻**就消失：`PersonRisk` 的窗口是 8 秒，
     刚走出去就撤卡，列表会随人走动闪。留够 **2.5 个窗口**（拿 20 秒对
     8 秒）—— 走出画面两步不该等于"这个人没来过"。 */
const PCARDS = new Map();
const GONE_KEEP_MS = 20000;

/* SSE 断了没有。★ 它只影响**那一句话**：断线时列表是空的，而"空的"有两种
   完全不同的含义 ——「看过了，画面里没人」和「根本没在看」。说错的那一种
   会让用户以为家里没人。 */
let DETECT_LOST = false;

/* 框中心的横坐标。★ 没有头框（`head` 是 `None`）就返回 `Infinity` ——
   他在画面上**没有位置**，编一个出来会让列表的顺序和画面**对不上**，
   而"顺序对不上"是那种看不出错、只觉得别扭的失效。 */
function boxCx(p){
  return (p.head && p.head.length >= 3) ? p.head[0] + p.head[2] / 2 : Infinity;
}

/* 一张卡片。★ `.pc-head` **必须是第一个子元素**（折叠契约）。
   ★ 名字后面那一截直接复用 `profileLine()` —— 头框上第二行用的是同一份。
     卡片上另拼一遍的话，以后加一个字段要改两处，而漏掉的那一处会先上线。 */
function pcardHtml(p, gone){
  const who = p.name
    ? esc(p.name)
    : (p.fuzzy && p.candidate
        ? '未登记<span class="conf">≈' + esc(p.candidate) + '?</span>'
        : "未登记");
  /* 名字后面那一截优先用 `profileLine()`（头框上第二行用的是同一份），
     它本来就含「角色 · 国籍 · 年龄 · 身份」。**兜底**才用后端给的
     `role_desc`：`PROFILES` 是页面启动时拉一次 `/api/people` 装的，
     那之后新登记的人不在里面 —— 不兜底的话他的卡片头一行就只剩一个光名字，
     而"这个人是什么角色"恰恰是这一行要回答的。 */
  const sub = profileLine(p.name)
    || (p.role_desc ? '<span class="sub">' + esc(p.role_desc) + '</span>' : "");
  const prof = p.name ? PROFILES[p.name] : null;
  /* ★ 离场的人**不画风险 / 动作 / 表情**。那三行说的都是"此刻"，而人不在
     画面里就没有"此刻"可言 —— 一张变淡的「已离开」卡片上挂着一句
     「风险等级：高」，读的人会当成现在的事。档案本身留着（那是不会过期的
     事实），那三行不画。 */
  /* ★ 行序**和头框一模一样**（动作 → 表情 → 风险等级，见 drawDetections 里
     那句）：同一个人，头框和卡片摆的是同三行字，顺序不一样会让人以为是
     三件不同的事。这里是**照着那一行的字面形状写**的，`test_web.py` 钉着
     "这两处必须逐字同形" —— 谁改了一处而忘了另一处就会红。 */
  const live = gone ? "" : actLine(p.act) + emoLine(p.emo) + riskLine(p.risk);
  return `
    <div class="pcard${gone ? " gone" : ""}" data-fold="pc-${p.body_id}">
      <div class="pc-head">${who}${sub}${
        gone ? '<span class="pc-gone">已离开</span>' : ""}</div>
      ${live}
      <div class="pc-body">${prof ? pfInfo(prof) : ""}${
        prof ? `<button class="pc-open" data-open-person="${esc(p.name)}">`
             + `打开档案</button>` : ""}</div>
    </div>`;
}

/* 画列表。**重复调用是常态**（SSE 每帧一次），所以先算签名再决定画不画。
   `force` 给入口用：刚打开列表时签名是空的，但用户就是要立刻看到东西。 */
function renderPersonList(force){
  if (PERSON_MODE !== "list") return;
  const el = $("person");
  if (!el || el.hidden) return;

  const now = Date.now();
  const seen = new Set();

  /* 1) 更新注册表：在场的 lastSeen 顶到 now（顺便把这一帧的内容存下来） */
  for (const p of LAST_PEOPLE){
    if (p.body_id == null) continue;
    seen.add(p.body_id);
    PCARDS.set(p.body_id, {lastSeen: now, person: p});
  }
  /* 2) 超时的丢掉，并**把它的折叠记录一起抹掉** —— `body_id` 只涨不落，
        不抹的话 localStorage 里那个数组会一直涨（`foldForget` 的注释写了
        涨到头会怎样：**所有块**的折叠状态从此不再保存，而界面上看不出来） */
  for (const [id, v] of Array.from(PCARDS)){
    if (now - v.lastSeen > GONE_KEEP_MS){
      PCARDS.delete(id);
      foldForget("pc-" + id);
    }
  }
  /* 3) 排顺序：**在场的按框中心 x 从左到右**（和画面上看到的顺序一致），
        离场的一律排后面、按最后出现时间倒序（刚走的在前） */
  const here = [], away = [];
  for (const [id, v] of PCARDS) (seen.has(id) ? here : away).push(v);
  here.sort((a, b) => boxCx(a.person) - boxCx(b.person));
  away.sort((a, b) => b.lastSeen - a.lastSeen);

  /* ★ `showClues` 和 `DETECT_LOST` 都要进签名：前者改的是 `riskLine()` 拼出来
     的那一截「· 快速移动」，后者改的是空列表时那句话 —— 两个都不在卡片数据里，
     不进签名就会出现「扳了开关 / 断了又连上，列表却纹丝不动」。 */
  const sig = (showClues ? "1" : "0") + (DETECT_LOST ? "L" : "") + "|"
    + here.concat(away)
    .map(v => JSON.stringify([v.person.body_id, v.person.name, v.person.role,
                              v.person.risk, v.person.act, v.person.emo,
                              seen.has(v.person.body_id)]))
    .join("|");
  if (!force && sig === PCARD_SIG) return;   // 内容没变，一个字节都不动 DOM
  PCARD_SIG = sig;

  el.innerHTML = here.concat(away).length
    ? here.map(v => pcardHtml(v.person, false)).join("")
      + away.map(v => pcardHtml(v.person, true)).join("")
    : '<div class="pc-empty">'
      + (DETECT_LOST ? "看不到画面（检测流断了）" : "画面里没有人")
      + '</div>';
  /* ★ 整批新元素 → 折叠必须**重新接一次线**（同 openPerson 里那一句：
     新的 `.pc-head` 身上没有 `data-fold-wired`，不重跑就等于这一块点不动）。
     它可重复调用：监听器只绑一次，状态每次按记录重放。 */
  initFolds();
}

function openPersonList(){
  const el = $("person");
  PERSON_MODE = "list";
  el.hidden = false;
  /* 同 openPerson：用户点它就是要看，**压过页面级折叠偏好**，否则会出现
     「点了按钮，屏幕上什么都没发生」（面板收起着打开了） */
  foldSet("person", false);
  renderPersonList(true);
}

/* ══════════════════════════════════════════════════════════
   画框
   ══════════════════════════════════════════════════════════ */
const overlay = document.getElementById("overlay");

/* 头框上要不要跟着显示那一截线索（「· 快速移动」）。
   ★ 服务的**只有等级**是默认（用户 2026-09-14 拍板）；想看"为什么"得扳开关。
   ★ 这个读数的**唯一来源是服务端**（`state.vision.person_clues`，见
     renderCluesSwitch）。这里**不用 localStorage** —— 存了就会出现
     "这台机器上开着、那台上关着"，而它是**模块的**偏好，不是这台浏览器的。
   ★ 声明在这儿而不是下面态势那一节：drawDetections 会用到它，而这个文件
     是顺序执行的，`let` 在声明之前是 TDZ（不是 undefined，是**抛异常**）。
   ★ **别直接写这个变量**，走 `setShowClues()` —— 见那个函数的注释。 */
let showClues = false;

/* 改「头框上要不要多那一句」的**唯一一个口**。
   ★ 它有三个会变的时刻：服务端轮询（renderCluesSwitch）、点开关时就地生效、
     写失败退回去。每一处都补一句"顺便重画列表"的话迟早漏一处，而漏掉的那处
     表现是**「扳了开关，卡片上那半句没跟着变」** —— 列表和头框说的是同一个人
     的同一件事，两处不一致没人看得出是哪边错了。
   ★ `showClues` 进了列表的渲染签名，所以这里只要喊一声重画，它自己会决定
     要不要真动 DOM。 */
function setShowClues(on){
  if (showClues === on) return;
  showClues = on;
  renderPersonList(false);
}

/* 头框上那一行风险。
   ★ **没有 `risk` 这个键 = 还没算出来**（人刚出现、行为 tick 还没轮到他），
     这时整行不出现 —— 绝不 `|| "low"` 兜底：那是把"还没算"说成"算过了"。
   ★ 三档都画（见 .tag .riskline 那段 CSS 的注释）：后端从 B 段起三档都发，
     就是为了让"低"和"没算出来"在前端**分得开**。
   ★ 措辞与横幅、态势面板**同一套词**（「风险等级：中」）—— 用户拍板时
     三处选的是同一个说法，界面上不该出现第二种叫法。
   ★ 那句「为什么」（r.why）要**扳开关**才出现（用户 2026-09-14 原话：
     「只有开关打开时才会显示线索」）。 */
function riskLine(r){
  if (!r) return "";
  let s = "风险等级：" + esc(r.zh || r.level || "");
  if (showClues && r.why) s += " · " + esc(r.why);
  return '<span class="riskline ' + esc(r.level || "") + '">' + s + '</span>';
}

/* 框上那一行「此刻在做什么」（`behavior.action_text()` 给的中文短语）。
   ★ 和 riskLine 里那句 why **不是同一件事**：why 是 8 秒窗口里归到这个人
     头上的线索（"归因"），act 是**这一帧**的姿态（"此刻"）。一个人可能正在
     快速移动而窗口里还没攒够线索 —— 那时 act 有、why 空。
   ★ 措辞**由后端给**（`action_text()` 用的是和风险线索同一份表）。前端不
     自己拼一份：同一份东西写两遍，改一边漏一边是迟早的事。 */
function actLine(a){
  if (!a) return "";
  return '<span class="actline">' + esc(a) + '</span>';
}

/* 框上那一行「此刻的表情」（后端 `emotion.LABELS_ZH` 给的中文短语）。
   ★ 和动作那一行同样是"此刻"：动作说的是身体，这一行说的是脸。
   ★ **取不到就没有这一行**（后端判不了表情时值就是空串）—— 用户
     2026-09-14 拍板：「信息框那里若有数据采集不到就不显示对应信息」。
     所以这里**不写「不可判」占位**：那一行字的含义是"看到了什么"，
     给一个"没看到"的占位只会让四行信息变成噪声。
   ★ 措辞由后端给，前端不自己抄一份词表（同 actLine 的理由）。 */
function emoLine(e){
  if (!e) return "";
  return '<span class="emoline">表情：' + esc(e) + '</span>';
}

/* 画这一帧的「画面中的人」。
   ★ 入参是 `people`：后端按**身体轨迹**发布的那一份（`latest_people()`）。
     旧版这里收的是人脸检测（`detections`），于是「屏幕上画的」和「风险数的」
     是两份名单 —— 一个没有人脸的身体被风险算成一个人、屏幕上却一个框都不画。
   ★ 框的位置是 `head`：人脸框（10Hz、准）或姿态推的头框（`pose.head_box()`），
     后端已经挑好了，前端不重新选。 */
function drawDetections(people){
  const size = alignOverlay();
  if (!size) return;

  const now = Date.now();
  const seen = new Set();

  people.forEach((p) => {
    /* 没有头框 = 姿态那三级瀑布连肩都没取到（整个人被挡住、或只出画一半）。
       **不编一个位置出来**，这一帧就先不画 —— 下一帧取到就补上。
       条目本身照样在后端发着（它是"画面里有这个人"这件事的真相），
       这里只是没地方画。 */
    if (!p.head || p.body_id == null) return;

    const key = "p" + p.body_id;
    seen.add(key);

    let el = document.getElementById(key);
    if (!el){
      el = document.createElement("div");
      el.className = "box";
      // ★ el.id 必须赋 —— 这里少了这一行，后果不是"框画得难看"，而是
      //   **屏幕上一个框都没有**，而且测试全绿：
      //   1) 下一帧 getElementById(key) 查不到（元素没 id 就进不了索引）
      //      → 每帧都新建一个框
      //   2) 下面那句清理读 el.id 得到 ""，seen 里没有它
      //      → **同一帧内把刚建出来的框全删掉**
      //   顺带：框的复用（同一个人不重画）也全靠这个 id。
      //   只有真执行 JS 才看得见，字符串匹配的测试看不见 —— 见
      //   scripts/test_page_overlay.py
      el.id = key;
      el.innerHTML = '<span class="tag"></span>';
      overlay.appendChild(el);
    }

    // 颜色只认 role：后端给不出角色（没匹配上人）就是陌生人白。
    // 不再看 person_id —— 按人取色是上一版的做法
    el.style.color = roleColor(p.role);

    el.style.left   = (p.head[0] * 100) + "%";
    el.style.top    = (p.head[1] * 100) + "%";
    el.style.width  = (p.head[2] * 100) + "%";
    el.style.height = (p.head[3] * 100) + "%";

    const tag = el.querySelector(".tag");
    let head;
    if (p.name){
      /* ★ 检测分数（0.72 那种）**不显示了**。它写在人的名字后面，读的人
         只会当成"这个人有多确定" —— 而它其实是**人脸检测器**的置信度，
         和"是不是这个人"是两件事。一个放在名字旁边、含义又不成立的数字，
         不如不放。要看检测质量有 `diag_live_state.py`。 */
      head = esc(p.name) + profileLine(p.name);
    } else if (p.fuzzy && p.candidate){
      // 模糊带：显示候选但明确标问号，不假装确定。
      // ★ 同样去掉分数（原来是「≈测试员 0.42?」）。留着名字和问号就够了：
      //   问号说的是"没认准"，这正是要传达的那件事。
      // 这里**故意不带候选人的档案信息** —— 都还没认准，把人家的国籍年龄
      // 摆到脸上，看的人会当成确定的
      head = "UNKNOWN #" + shownNum(p.body_id, now) +
        '<span class="conf">≈' + esc(p.candidate) + '?</span>';
    } else {
      head = "UNKNOWN #" + shownNum(p.body_id, now);
    }
    /* ★ 动作 / 表情 / 风险这三行**三种人都要**（认出来的 / 模糊的 / 陌生人）
       —— 所以它们拼在分支**外面**。拼进两个分支里的话，哪天加第三种人，
       新那种就没有这几行，而屏幕上只是"少了几行字"，看不出是漏了。
       ★ 顺序是"此刻"在前、"这 8 秒"在后：动作（这一帧的姿态）→ 表情
         （这一帧的脸）→ 风险等级（窗口里攒出来的）。风险压轴是因为它
         说的是那人整体，前两行是构成它的观测。 */
    tag.innerHTML = head + actLine(p.act) + emoLine(p.emo) + riskLine(p.risk);

    // 框太贴画面顶端就把标签翻到下方，否则名字被裁掉
    el.classList.toggle("tag-below", p.head[1] * size.h < 36);
  });

  // 移除这一帧没出现的框
  for (const el of Array.from(overlay.children)){
    if (!seen.has(el.id)) el.remove();
  }
  reapShown(now);
}

/* ══════════════════════════════════════════════════════════
   检测结果流（SSE）
   ══════════════════════════════════════════════════════════ */
let detectSource = null;

function connectDetections(){
  if (detectSource) detectSource.close();
  detectSource = new EventSource("/api/detections");
  detectSource.onmessage = (ev) => {
    try {
      const m = JSON.parse(ev.data);
      /* ★ 存下这一帧。「画面中的人」那张列表读的是**这里**，不是 `/api/state`
         的 `st.home` —— 后者只有登记在册的人，而列表要把「未登记」的也列出来。
         `renderPersonList` 有自己的签名闸门，10Hz 调它不会白画。 */
      LAST_PEOPLE = m.people || [];
      DETECT_LOST = false;          // 又来帧了 = 没断（下面那句文案跟着变回来）
      drawDetections(LAST_PEOPLE);
      renderPersonList(false);
      /* 态势只在这一份里**变了才带**（见 src/web/app.py 的 risk_signature）——
         所以这里不能拿缺席当成"没有风险"，缺席就是"和上次一样"。
         ★ 它走的是和 /api/state 同一个 renderRisk：横幅要"变的那一刻就
           红起来"，而面板的读数由 2 秒一次的状态轮询补齐，两边不会各说一套。 */
      if (m.risk) renderRisk(m.risk, m.vision_running);
    }
    catch (e) { /* 单帧数据坏了不该让整个界面停摆 */ }
  };
  detectSource.onerror = () => {
    // 断线就清掉框，别让旧框僵在画面上骗人
    overlay.innerHTML = "";
    SHOWN.clear();
    /* ★ 列表同一道理，但**要更狠一点**：不清的话那一帧会一直算数 —— 卡片
       继续显示、`lastSeen` 也不再刷新，20 秒后齐刷刷变成「已离开」。屏幕上
       看起来像"人都走了"，而真相是"我们没在看"。
       ⇒ 数据清空，而且**那一句话也要换**：断线时说「画面里没有人」同样是
       编的（我们根本不知道）。所以置 `DETECT_LOST`，由 renderPersonList
       改成说「看不到画面」。 */
    LAST_PEOPLE = [];
    DETECT_LOST = true;
    PCARDS.forEach((_v, id) => foldForget("pc-" + id));
    PCARDS.clear();
    renderPersonList(true);
    setTimeout(connectDetections, 2000);
  };
}

window.addEventListener("resize", () => alignOverlay());
document.getElementById("feed").addEventListener("load", () => alignOverlay());

/* ══════════════════════════════════════════════════════════
   状态轮询
   ══════════════════════════════════════════════════════════ */
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g,
  c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));

function fmtTime(ts){
  if (!ts) return "--:--";
  const s = String(ts);
  const m = s.match(/(\d{2}:\d{2}:\d{2})/);
  return m ? m[1] : s.slice(11, 19) || s;
}

/* ══════════════════════════════════════════════════════════
   听觉

   和视觉**共用同一个 /api/state**（2 秒一拉），不另开一条状态通道 ——
   两条通道各有自己的计时器，会慢慢跑偏，最后可能一边显示"正在听"
   一边显示"已停止"，而那时没有任何东西是错的，只是两个数字不同步。

   `hearing.status()` 那边为此付出了代价：它**绝不探测设备、绝不加载模型**
   （见那边的注释）。网页这一端能做的就是**别调得比 2 秒更勤**。
   ══════════════════════════════════════════════════════════ */

/* epoch 秒 → "3 分钟前"。不能用上面的 fmtTime ——
   那个是给事件表里 ISO 字符串用的，喂 epoch 数字会得到一串乱码 */
function fmtAgo(ts){
  if (!ts) return "—";
  const s = Math.max(0, Date.now() / 1000 - Number(ts));
  if (s < 60)    return Math.round(s) + " 秒前";
  if (s < 3600)  return Math.round(s / 60) + " 分钟前";
  if (s < 86400) return (s / 3600).toFixed(1) + " 小时前";
  return (s / 86400).toFixed(1) + " 天前";
}

/* 后端 `status` 字段的原样透传，这里只是**翻译给眼睛看**。
   查不到就显示原值，不吞掉 —— 出现没见过的状态时，看见英文原词
   比看见"未知"有用得多 */
/* 「这一句是谁说的」—— ★ 这里原来是个**真缺陷**，不是排版问题。
 *
 * `decide()` 在 fuzzy / unknown 时**也会填 `name`**（"最像的那个人"），
 * 而旧代码判据是 `last.speaker` 有没有值 —— 于是「测试员 0.42」用**绿色**
 * `.live` 画出来，跟确认本人的那一行**一模一样**。读者完全看不出它没过闸门，
 * 而 `HEARD_STATUS` 里那句「模糊带（像但不够像）」**永远没有机会出现**。
 *
 * 症状是"界面在替后端撒谎"：它把一个没达标的判断画成了已达标的判断。
 *
 * ★ 取色跟着 `status` 走，不跟着"有没有名字"走：
 *   只有 `match` 是 live（绿），fuzzy 是 warn（黄），其余是 muted。
 *
 * ★★ 2026-09-14：**那个小数（0.42）去掉了**，这是对上一轮的一个反转，
 *   而且上一轮的理由就写在这里 —— 原文是「用户接下来要拿这一行判断
 *   『阈值 0.45 够不够松』，一行骗人的读数会让那个判断从根上错掉」。
 *
 *   **那个理由现在不成立了**：阈值该由 `scripts/diag_voiceprint.py` 拿
 *   **真人录音**标定（见 CLAUDE.md 的 TODO），不是靠在侧栏上读两位小数
 *   决定的。留着它只有两个后果：用户不知道拿这个数干什么；以及
 *   0.42 和 0.47 长得太像，看着看着就当成同一回事了。
 *
 *   **状态词留着**（本人 / 模糊带（像但不够像）/ 陌生人）—— 那个有用：
 *   它说的是"现在是什么情况"，不是"内部算了多少"。
 *   判据是「这句话说给谁听的」：说给用户的是状态，说给改代码的人是数字。
 */
function heardWho(last){
  const st = last.status || "";
  const label = HEARD_STATUS[st] || st || "未知";
  if (st === "match"){
    return `<span class="live">${esc(last.speaker || label)}</span>`;
  }
  if (!last.speaker){
    return `<span class="muted">${esc(label)}</span>`;
  }
  // 有名字但**没达标**：名字留着（它是最接近的人，有用），
  // 但一定要带上状态文案 —— 否则读者分不出它和"确认本人"
  const cls = st === "fuzzy" ? "warn" : "muted";
  return `<span class="${cls}">${esc(last.speaker)}${esc(" · " + label)}</span>`;
}

const HEARD_STATUS = {
  match:        "本人",
  fuzzy:        "模糊带（像但不够像）",
  unknown:      "陌生人",
  no_identity:  "没听出是谁（段太短）",
  unidentified: "认不出",
  no_enrollment:"还没录过任何声纹",
  stale_model:  "声纹模型换过，旧库不可比",
  skipped_short:"太短，没送转写",
};

/* ══ 「念这一句」 ══
 *
 * ★ 在这之前，**这句话从来没进过浏览器**：`ENROLL_SENTENCE`
 *   （src/audio/enroll.py）唯一的出口是 `enroll()` 的 `prompt` 回调，
 *   而两个网页调用点都没传 —— `prompt=None` 的语义是**既不提示也不等**。
 *   于是用户看到的只有「第 1/3 遍」，屏幕上没有任何地方说要念什么。
 *   用户原话：「录声纹我要说什么我也不知道啊」。
 *
 * ★ 句子由 `/api/state` 下发，**不在页面里写死** —— 页面上再写一份就会和
 *   Python 那句漂移，而漂移之后两边都"看起来对"。遍数同理（原来「三遍」
 *   硬编码在三个地方，`enroll_takes` 一改成别的值，三处一起说假话）。
 *
 * ★★ 显隐判据本轮**反转**了：上一版是**常驻**（跑不跑作业都摆着），
 *   现在是**作业在跑才显示**。用户原话：「最好是我点了要录入的时候再展示」。
 *   为什么按**作业状态**判，而不是"点了按钮就显示"（那是纯前端标志）：
 *     · 请求其实失败了（409 / 麦克风被占）却照样显示 —— 用户对着一句
 *       没人听的话念三遍，而界面上看起来一切正常（失败信息在 #vjob 里，
 *       它在那句话下面）
 *     · 按 F5 之后句子没了，而作业还在跑
 *   作业状态是**服务端**给的，这两个毛病都不存在，而且**刷新还在**。
 *   同一页的进度板早就是这套机制，复用它 = 少一套状态。
 *
 * ★ 上一版那条"必须在按按钮之前读到"的理由**没有丢**，换了个守法的：
 *   句子仍然在开录**之前**出现，而且 `enroll.WEB_PROMPT_LEAD` 那 2 秒
 *   反应时间仍在（它睡在录音开始之前）。代价是用户得先知道"按下去会有
 *   提示" —— 那句写在按钮旁边的 `.vhint` 里，是本轮唯一新增的文字。
 *   ⇒ 见 `scripts/test_page_overlay.py` 里那条顺序断言的反转记录。
 */
function renderSentence(st, job){
  const box = $("vsay");
  const say = (st && st.enroll_sentence) || "";
  const running = !!(job && job.kind === "enroll" && (job.state || "running") === "running");
  if (!say || !running){                    // 老后端没这字段 / 没在录 → 不显示空框
    box.hidden = true;
    return;
  }
  const n = (st && st.enroll_takes) || 0;
  box.hidden = false;
  $("vsay-head").textContent =
    n ? `念这一句 · 共 ${n} 遍` : "念这一句";
  $("vsay-text").textContent = say;
}

/* ── 「语音回答」开关 ──
 *
 * ★ 状态**只由服务端给**（`h.voice_reply`）。页面自己存一份的话，CLI 那边
 *   `/voice reply off` 改过之后这个勾就是错的，而**错的那一边看起来很正常**。
 * ★ 每 2 秒轮询都会走到这里，所以**不能**在用户正点着的时候把值改回去：
 *   只在"服务端给的值和当前显示的值不一样，且这不是我们刚点出去的那一下"
 *   时才重画 —— 否则会出现"点了立刻被弹回来"的手感。
 */
let REPLY_PENDING = 0;      // 刚点出去、还在等回话的时刻（毫秒）

function renderReplySwitch(h){
  const box = $("vreply");
  const note = $("vreply-note");
  const on = h.voice_reply !== false;         // 老后端没这字段 → 按默认开显示
  if (Date.now() - REPLY_PENDING > 4000){     // 等待窗口过了才信服务端
    box.checked = on;
  }
  box.disabled = !h.running;
  /* ★ 右边这一格只说**此刻的效果**，而且**一个词都不和左边重复**。
     原来左边写「勾上=念出来，取消=只出文字」、右边写「会出声 / 只出文字」
     —— 同一件事说两遍，还是两套词。 */
  note.textContent = h.running
    ? (box.checked ? "会跟着念" : "不会出声")
    : "听觉模块没开";
}

function bindReplySwitch(){
  $("vreply").addEventListener("change", async (ev) => {
    const on = ev.target.checked;
    REPLY_PENDING = Date.now();
    $("vreply").disabled = true;              // 写盘期间先别让它再点
    try {
      const r = await fetch("/api/voice/reply", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({on: on}),
      });
      const j = await r.json();
      if (!r.ok || j.status === "error") throw new Error(j.error || "写不进去");
      /* ★ 成功时**不往对话流里插话**。原来这里 addMsg 一句
         「语音回答已打开（回答会念出来）」：开关就在旁边亮着，这是**回声**
         不是说明；而且它**永久留在对话历史**里，翻上去全是这种噪音。
         失败那条**要**留（见下面 catch）—— 那是故障线索，且它本来就不该发生。 */
    } catch (e){
      // ★ 写失败要**说**，而且要把勾**退回去** —— 界面显示成功而实际没写进去，
      //   是"设置了但不生效"里最难查的一种
      addMsg("err", "语音回答", "改不了：" + (e.message || e));
      ev.target.checked = !on;
    } finally {
      $("vreply").disabled = false;
      REPLY_PENDING = 0;                      // 立刻让服务端的值为准
    }
  });
}

/* ── 语音问出来的那一轮回答 → 追加到 Ask 里 ──
 *
 * ★ 判据是 `at` **变了没有**，不是"有没有回答"：`/api/state` 每 2 秒拉一次，
 *   按"有就画"写的话，同一句话会被追加几十遍。
 * ★ **只吞掉「页面打开之前就已经在服务端的那一条」** —— 判据是 `PAGE_T0`，
 *   不是"这是不是第一帧"。原来写的是首帧无条件只记账，于是：
 *   刚打开页面时服务端还没有任何回答（`_replies` 是空的），
 *   你问的第一句正好落在首帧上 → 它被记进 LAST_REPLY_AT 就再也不画了，
 *   **只有声音、文字栏里一个字都没有**（实测就是这个）。
 *   要挡的其实只有 `/api/history` 已经画过的那一条，也就是加载前就存在的回答。
 *   （所以"重新打开网页也看得到最后一条"这件事**由历史那一路保证**，
 *   不是由这里保证的。）
 */
const PAGE_T0 = Date.now() / 1000;
let LAST_REPLY_AT = null;

function renderReply(st){
  const h = (st && st.hearing) || {};
  const r = h.last_reply;
  if (!r || r.at == null) return;
  if (LAST_REPLY_AT === null && r.at < PAGE_T0){ LAST_REPLY_AT = r.at; return; }
  if (r.at === LAST_REPLY_AT) return;
  LAST_REPLY_AT = r.at;
  // ★ 模糊带那条要**标出来**：用户要拿它判断"0.45 够不够松"，
  //   而一条不标状态的回答看起来和确认本人一模一样
  const tag = r.voice_status === "fuzzy" ? "PM · 模糊带"
            : r.voice_status === "match" ? "PM" : "PM · 未确认";
  addMsg("ai", tag, r.reply || "（没有文字）");
}

function renderHearing(st){
  const h = (st && st.hearing) || {};
  const mic = h.microphone || {};
  const s = h.stats || {};
  const f = h.frame_ms || {};
  const el = $("hearing");

  /* ★ 这两件事**放在报错早退之前**：听觉模块挂了的时候，开关也得跟着
     被禁用并说清楚 —— 否则用户点了没反应，而界面上没有任何解释 */
  renderReplySwitch(h);
  renderReply(st);

  /* 状态接口自己挂掉时后端给的是空壳（见 app.py）—— 这里是**只有报错**的一条 */
  if (h.error || !h.microphone){
    el.innerHTML = `<div class="row"><span class="k">HEARING</span>
        <span class="v crit">ERROR</span></div>
      <div class="muted" style="font-size:11px;margin-top:5px">${
        esc(h.error || "听觉模块没有报状态")}</div>`;
    $("vrec").disabled = $("vtest").disabled = true;
    return;
  }
  $("vrec").disabled = $("vtest").disabled = !h.running;

  const micState = mic.state === "live" ? ["live", "LISTENING"]
                 : mic.state === "lost" ? ["crit", "SIGNAL LOST"]
                 : ["muted", "OFFLINE"];

  /* ⚠️ 警告放**最上面**。这几条是要用户动手的，放在可滚动区域的末尾等于没放。
     ★ 原来这里还有一条 `h.thresholds_placeholder`（「声纹阈值 0.5 是占位符，
       还没用真人录音标定过」）。**它从界面上撤掉了**，因为它是写给
       **改这个值的人**看的，不是写给**用它的人**看的 —— 用户看到 0.5 和
       「占位符」不知道要做什么，而"不知道要做什么"的提示就是噪音。
       ★ 这条警告本身**没有消失**，它搬去了 `/voice` 的命令行输出里
       （那儿的读者才是要标定它的人），而且 CLAUDE.md 的 TODO 里挂得更醒目。
       撤掉不等于忘掉。 */
  const warns = [];
  if (!h.registered) warns.push("还没有任何人的声纹 —— 现在谁说话都唤不醒它");
  const warnHtml = warns.length
    ? `<div class="warn" style="font-size:11px;line-height:1.45;margin-bottom:6px">${
        warns.map(w => "⚠️ " + w).join("<br>")}</div>`
    : "";

  const last = h.last;
  const lastHtml = !last
    ? '<div class="muted" style="font-size:12px;margin-top:6px">还没听到过语音</div>'
    : `<div class="item" style="margin-top:6px">
         <div class="name">${fmtAgo(last.at)} · ${heardWho(last)}${
           last.wake ? ' <span class="warn">已唤醒</span>' : ""}</div>
         <div class="meta">${esc(last.text || last.note || "（这一句没有文字）")}</div>
         <div class="meta">净语音 ${last.speech_seconds ?? "?"}s / 段长 ${
           last.seconds ?? "?"}s</div>
       </div>`;

  const dropped = (s.skipped_short || 0) + (s.no_identity || 0)
                + (s.unidentified || 0) + (s.dropped_segments || 0);

  el.innerHTML = warnHtml + `
    <div class="row"><span class="k">MIC</span>
      <span class="v">${esc(mic.device_name || "系统默认")}</span></div>
    <div class="row"><span class="k">INPUT</span>
      <span class="v ${micState[0]}"><i class="dot"></i>${micState[1]}</span></div>
    <div class="row"><span class="k">WAKE</span>
      <span class="v">${esc((h.wake_words || []).join("、") || "—")}</span></div>
    <div class="row"><span class="k">VOICEPRINT</span>
      <span class="v ${h.model_loaded ? "" : "muted"}">${
        esc(h.voiceprint_model || "未加载")}</span></div>
    <div class="row"><span class="k">ENROLLED</span>
      <span class="v ${h.registered ? "" : "warn"}">${h.registered ?? 0} 人</span></div>
    <div class="row"><span class="k">HEARD</span>
      <span class="v">${s.segments ?? 0} 段 · ${s.commands ?? 0} 次唤醒</span></div>
    <div class="row"><span class="k">NEAR MISS</span>
      <span class="v" title="像在叫它、但没叫对音频的次数。只计数，绝不触发">${
        s.wake_near_miss ?? 0}</span></div>
    <div class="row"><span class="k">UNKNOWN</span>
      <span class="v">${s.unknown_events ?? 0}</span></div>
    <div class="row"><span class="k">DROPPED</span>
      <span class="v" title="太短 / 没听出是谁 / 队列满时丢掉的段">${dropped}</span></div>
    <div class="row"><span class="k">FRAME</span>
      <span class="v ${f.p95 > 32 ? "warn" : ""}"
            title="每 32ms 一块的 VAD+切段耗时。p95 超过 32 就是跟不上采集">${
        (f.p50 || 0) + " / " + (f.p95 || 0)} ms</span></div>
    <div class="row"><span class="k">HEARING</span>
      <span class="v ${h.running ? "live" : "muted"}">${
        h.running ? "RUNNING" : "STOPPED"}</span></div>
    ${lastHtml}`;
}

/* ── 声纹作业（录声纹 / 试音）──
   它是**后台线程**，网页 2 秒拉一次进度。用户点过 × 之后不再弹回来：
   否则下一轮状态一到，关掉的那块会自己长回来 —— 那看起来像关不掉 */
let LAST_VJOB = null, VJOB_DISMISSED_AT = 0;

/* ★ 服务端下发的「录几遍」。**一处收、两处用**（进度板的结果行、
   起作业时那句预告），所以不写成函数参数 —— 写成参数就得每个调用点
   各记得传一次，而漏传时它会**静默退回写死的旧值**，正是本轮要清掉的东西。 */
let LAST_TAKES = 0;

function renderVoiceJob(j){
  const el = $("vjob");
  if (!j || !j.kind || j.started_at === VJOB_DISMISSED_AT){
    el.hidden = true;
    el.innerHTML = "";
    return;
  }
  LAST_VJOB = j;
  const state = j.state || "running";
  const chip = state === "running" ? "live" : state === "ok" ? "live" : "crit";
  const prog = (j.progress || []).slice(-8)
    .map(t => `<div class="vline">${esc(t)}</div>`).join("");

  /* ★ 结果里**只留说给用户听的那部分**。
     原来这里有三种数字，全砍了，理由是同一个 —— 用户不知道拿它们干什么：
       · 「三遍最低相似度 0.87」：0.87 和 0.91 对用户是同一个意思
       · 每一遍的相似度：同上，而且一屏数字会盖住"录完了没有"这件事
     留下的是**几遍**和**低置信度**：遍数决定这个声纹可不可信，
     而低置信度声纹正是「以后每次唤醒都安静地把你拒掉、日志里什么都看不出」
     的那种东西 —— 它必须在界面上看得见（同 `pfInfo` 里那条）。
     ★ 「三遍」从写死改成真读数：`enroll_takes` 是可配的，写死就会和
       服务端下发的遍数对不上（本轮之前它硬编码在三个地方）。 */
  let res = "";
  const r = j.result;
  if (r && state !== "running"){
    /* 遍数**只信服务端的真读数**：作业结果里有就用它，没有（老后端）就退回
       `/api/state` 下发的那个；两处都没有时 `n` 是 0，下面两个分支各自
       绕开 —— **绝不写死「三遍」**。 */
    const n = r.takes ?? LAST_TAKES;
    if (j.kind === "enroll" && state === "ok"){
      const bits = [];
      if (n) bits.push(`${n} 遍`);
      // consistency 为 null 且只有一遍 = 单遍路径，**必须标出来**
      if (r.consistency == null && n === 1)
        bits.push('<span class="warn">低置信度</span>');
      res = `<div class="vres"><span>${bits.join(" · ")}声纹已存</span></div>`;
    } else if (j.kind === "test"){
      // 候选按后端给的顺序排（它就是按相似度排的），**分数不显示** ——
      // "最像的是他"这个结论由顺序和 `j.message` 里的判定一起说清楚了
      const m = (r.matches || [])
        .map(x => `<span>${esc(x.name)}</span>`).join("");
      res = `<div class="vres">${m || "<span>没有候选</span>"}${
        r.spoken ? `<span>听到 <b>${esc(r.spoken)}</b></span>` : ""}</div>`;
    }
  }
  el.hidden = false;
  el.innerHTML = `
    <div class="vhead">
      <span class="vtitle">${esc(j.label || "声纹")}${
        j.name ? " · " + esc(j.name) : ""}</span>
      <button class="vx" type="button" title="关掉这块">×</button>
    </div>
    <div class="vmsg">
      <span class="${chip}">${state === "running" ? "进行中" :
        state === "ok" ? "完成" : "失败"}</span>
      ${esc(j.message || "")}${state === "running" ? "（说话…）" : ""}</div>
    ${prog}${res}`;
}

/* ══════════════════════════════════════════════════════════
   态势：全局风险等级
   ══════════════════════════════════════════════════════════
   ★ 两份输入走**同一个渲染函数**，不各写一份：
     横幅要"变的那一刻就红起来"，所以风险随 SSE 下发（快路径）；
     面板要的是"随时可读的聚合读数"，跟 /api/state 每 2 秒一起刷。
     两份各写一个渲染函数的话，改了一边忘一边，两边**慢慢**长歪 ——
     这个项目对这种"同一份东西写两遍"的判词是：它一定会漂移。

   ★ **不显示分数，也不显示权重。** 这是照着上面 `heardWho()` 那条先例
     来的（那里把 0.42 从界面上撤掉了）：说给用户听的是**状态**，
     说给改代码的人听的才是**数字**。分数是权重表里几个手定先验加起来
     的一个数，既不是概率也不是测量值，摆在面板上只会被当成"风险有 0.4"。
     "因为什么"（线索）留着 —— 那是用户能核对的东西。 */
const RISK_ZH = {low:"低", mid:"中", high:"高"};

/* 已经点掉过的横幅。存的是**哪一条风险**，不是"哪一级"—— 见 riskKey()。
   ★ 只存内存，不落地：刷新之后没读过的那条会再出现，而那是**对的** ——
     刷新之后你确实没看过它。 */
let RISK_READ = new Set();
let RISK_SHOWN = "";     //: 此刻横幅上挂着的那一条的 key（点 × 时按它记已读）

function riskKey(r){
  /* ★ 落库的那条（高）按**服务端的 id** 记。按等级记是错的：两条不同的
       高风险会共用同一个 key，用户点掉第一条，第二条就再也不出现了 ——
       而那是另一件事。id 由 `_write_risk()` 返回，就是事件表里的那一行。 */
  if (r && r.risk_id) return "id:" + r.risk_id;
  /* 「中」不落库、没有 id，退回按「等级 + 线索集」记：线索一变就重新出现。
     它挡的是"同一条风险每 2 秒弹回来"，不是"这一级永远不提醒"。 */
  const kinds = ((r && r.evidence) || []).map(e => e.kind).join(",");
  return "lv:" + ((r && r.level) || "") + ":" + kinds;
}

function renderRiskBar(r){
  const bar = $("riskbar");
  const lvl = r && r.level;
  if (lvl !== "mid" && lvl !== "high"){
    /* 回到「低」（或视觉模块停了）＝这一轮结束了，把已读记录清掉。
       不清的话下一轮同样的线索再出现时横幅不弹，而那是**新的一次**。 */
    RISK_READ.clear();
    RISK_SHOWN = "";
    bar.hidden = true;
    return;
  }
  const key = riskKey(r);
  if (RISK_READ.has(key)){ bar.hidden = true; return; }
  RISK_SHOWN = key;
  bar.className = lvl === "high" ? "high" : "";
  bar.hidden = false;
  $("riskbar-lv").textContent = "风险等级：" + RISK_ZH[lvl];
  $("riskbar-why").textContent = r.describe || "没有线索";
}

/* ── 头框线索开关（Phase 6b）──
   形状照抄 `renderReplySwitch`：值**只从服务端来**、等一个窗口才信它、
   右边那格只说此刻的效果。 */
let CLUES_PENDING = 0;      // 刚点出去、还在等回话的时刻（毫秒）

function renderCluesSwitch(vis){
  const box = $("vclues");
  const note = $("vclues-note");
  const on = vis.person_clues === true;       // 老后端没这字段 → 按默认关显示
  if (Date.now() - CLUES_PENDING > 4000){     // 等待窗口过了才信服务端
    box.checked = on;
    setShowClues(on);
  }
  box.disabled = !vis.running;
  note.textContent = vis.running
    ? (box.checked ? "等级后面多一句" : "只看等级")
    : "视觉模块没跑";
}

function bindCluesSwitch(){
  $("vclues").addEventListener("change", async (ev) => {
    const on = ev.target.checked;
    CLUES_PENDING = Date.now();
    $("vclues").disabled = true;              // 写盘期间先别让它再点
    /* ★ 先就地生效，不等那 2 秒一次的状态轮询 —— 勾完要**立刻**看到
       头框上多一句。写失败会在 catch 里退回去。 */
    setShowClues(on);
    try {
      const r = await fetch("/api/vision/clues", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({on: on}),
      });
      const j = await r.json();
      if (!r.ok || j.status === "error") throw new Error(j.error || "写不进去");
      /* ★ 与「念出回答」同一条约定：成功时**不往对话流里插话** ——
         开关就在旁边亮着，那是回声不是说明，而且会永久留在对话历史里。 */
    } catch (e){
      // 写失败要**说**，而且要把勾**退回去** —— 界面显示成功而实际没写进去，
      // 是"设置了但不生效"里最难查的一种
      setShowClues(!on);
      addMsg("err", "头框线索", "改不了：" + (e.message || e));
      ev.target.checked = !on;
    } finally {
      $("vclues").disabled = false;
      CLUES_PENDING = 0;                      // 立刻让服务端的值为准
    }
  });
}

function renderRisk(r, running){
  r = r || {};
  renderRiskBar(r);

  const box = $("situation");
  if (!r.at){
    /* 没评估过 ≠ 没问题。这两种情况都得说出来，不能摆一个「低」——
       那是在替一个没跑过的分析下结论。 */
    box.innerHTML = '<div class="muted" style="font-size:12px">'
      + (running ? "还没有评估结果（态势每 0.25 秒算一次）"
                 : "视觉模块没在跑，态势不算")
      + "</div>";
    return;
  }

  const lvl = r.level;
  const cls = lvl === "high" ? "crit" : lvl === "mid" ? "warn" : "live";
  const ev  = r.evidence || [];
  const eng = r.risk || {};

  const clues = ev.length
    ? ev.map(e => '<div class="clue"><span class="zh">'
        + esc(e.zh || e.kind) + '</span><span class="dt">'
        + esc(e.detail || "") + "</span></div>").join("")
    : '<div class="muted" style="font-size:12px">没有线索</div>';

  box.innerHTML = `
    <div class="row"><span class="k">风险等级</span>
      <span class="v ${cls}">${RISK_ZH[lvl] || "—"}</span></div>
    <div class="shead2">线索</div>${clues}
    <div class="shead2">读数</div>
    <div class="row"><span class="k">窗口内线索</span>
      <span class="v">${eng.in_window ?? 0} 条 / 窗口 ${
         Math.round(eng.window ?? 0)} 秒</span></div>
    <div class="row"><span class="k">已写入记忆</span>
      <span class="v">${eng.writes ?? 0} 条</span></div>
    <div class="row"><span class="k">最后评估</span>
      <span class="v">${fmtAgo(r.at)}</span></div>`;
}

function renderState(st){
  const cam = st.camera || {}, vis = st.vision || {}, conv = st.conversation || {};

  // 角色词表从后端来，前端不写死 —— 加一个角色只改 store.PERSON_ROLES 就够，
  // 不用再回来改这里；写两份的话漏改一份就是"下拉框里没有新角色"
  ROLES = st.roles || ROLES;

  /* STATUS */
  const camState = cam.state === "live" ? ["live","LIVE"]
                 : cam.state === "lost" ? ["crit","SIGNAL LOST"]
                 : ["muted","OFFLINE"];
  const s = vis.stats || {};
  $("status").innerHTML = `
    <div class="row"><span class="k">CAMERA</span>
      <span class="v ${camState[0]}"><i class="dot"></i>${camState[1]}</span></div>
    <div class="row"><span class="k">RESOLUTION</span>
      <span class="v">${(cam.resolution||[0,0]).join(" × ")||"—"}</span></div>
    <div class="row"><span class="k">FPS</span><span class="v">${cam.fps ?? 0}</span></div>
    <div class="row"><span class="k">INFERENCE</span>
      <span class="v">${s.last_ms ? s.last_ms + " ms" : "—"}</span></div>
    <div class="row"><span class="k">FRAMES</span><span class="v">${s.frames ?? 0}</span></div>
    <div class="row"><span class="k">VISION</span>
      <span class="v ${vis.running ? "live" : "muted"}">${vis.running ? "RUNNING" : "STOPPED"}</span></div>
    <div class="row"><span class="k">SUBJECTS</span>
      <span class="v">${(st.home||[]).length} 在场 / ${vis.registered_with_face ?? 0} 已登记</span></div>
    <div class="row"><span class="k">LLM</span>
      <span class="v ${conv.ready ? "info" : "muted"}">${esc(conv.profile || "—")}</span></div>`;

  /* SUBJECTS —— 颜色走和框同一个 roleColor()，两边不可能对不上 */
  const home = st.home || [];
  $("subjects").innerHTML = home.length
    ? home.map(p => `
        <div class="item" data-person="${esc(p.name)}" title="点击查看 / 编辑档案">
          <div class="name" style="color:${roleColor(p.role)}">${esc(p.name)}${
            p.role_desc ? `<span class="role">${esc(p.role_desc)}</span>` : ""
          }</div>
          <div class="meta">${esc(p.since_desc || "")} ${esc(p.duration_desc || "")}</div>
        </div>`).join("")
    : '<div class="muted" style="font-size:12px">画面里没有人</div>';

  /* EVENTS */
  const lv = {critical:"crit", warning:"warn", info:"info"};
  $("events").innerHTML = (st.events||[]).slice(0, 14).map(e => `
    <div class="ev">
      <span class="t">${fmtTime(e.timestamp)}</span>
      <span class="d ${lv[e.level] || "muted"}" title="${esc(e.detail)}">
        ${esc(e.subject ? e.subject + " · " : "")}${esc(e.detail || e.type)}</span>
    </div>`).join("") || '<div class="muted" style="font-size:12px">暂无事件</div>';

  /* MODULES */
  $("modules").innerHTML = (st.modules||[]).map(m => `
    <div class="mod">
      <span style="font-size:12px">
        <span class="${m.running ? "live" : "muted"}">${esc(m.name)}</span>
        ${!m.available ? '<span class="warn" style="font-size:10px"> 依赖缺失</span>' : ""}
      </span>
      <button class="sw ${m.running ? "on" : ""}"
              data-mod="${esc(m.name)}" ${!m.available && !m.running ? "disabled" : ""}>
        ${m.running ? "ON" : "OFF"}</button>
    </div>`).join("");

  /* 态势 —— 和上面几块同一个渲染周期，不各自计时 */
  renderRisk(vis.risk, vis.running);
  /* ★ 和上面同一个渲染周期：这个开关的读数就住在 `vis` 里（服务端下发），
     所以它必须**在视觉模块报错早退之前**被画到 —— 视觉没跑时它也该显示
     "视觉模块没跑"并且点不动，而不是留着上一次的勾 */
  renderCluesSwitch(vis);

  /* HEARING —— 和上面几块同一个渲染周期，不各自计时 */
  renderHearing(st);
  LAST_TAKES = st.enroll_takes || LAST_TAKES;   // 先记账，下面两块都要用
  renderSentence(st, st.voice_job);
  renderVoiceJob(st.voice_job);

  /* FOOT —— ★ 本轮**砍掉三样**，全是和上面重复的读数：
       · `视觉运行中/已停止` —— Status 面板的 VISION 行说的是同一件事
       · `已登记 N 人` —— ★ 它和 Status 的 SUBJECTS 行**用了两个不同的数**
         （这里 `vis.registered`，那里 `vis.registered_with_face`），
         同一个词报出两个数、还**不报错**；留一个（Status 那个，它标的是
         "有脸部特征的"），这里删掉
       · `当前 N 人` —— SUBJECTS 的 `N 在场` 是同一件事
     这一栏从"复述状态"退回成本来该有的样子：**关于这台机器本身**的东西
     （哪路摄像头、服务地址），面板里不会再出现一遍。 */
  $("foot").innerHTML = `
    <span>摄像头 ${cam.index ?? 0}</span>
    <span class="sep">·</span>
    <span>${location.host}</span>`;
}

async function pollState(){
  try {
    const r = await fetch("/api/state");
    renderState(await r.json());
  } catch (e) { /* 服务重启中，下一轮会好 */ }
  // 档案跟着状态一起刷（2 秒一次）。放在这里而不是只在一开始取一次，
  // 是因为改了角色/国籍之后，画面上的头部标签得**立刻**跟着变 ——
  // 否则用户会以为保存没生效
  loadProfiles();
}

/* 模块开关：事件委托，因为按钮是每次渲染重建的 */
$("modules").addEventListener("click", async (ev) => {
  const btn = ev.target.closest(".sw");
  if (!btn || btn.disabled) return;
  const name = btn.dataset.mod;
  btn.disabled = true;
  btn.textContent = "…";
  try {
    const r = await fetch(`/api/modules/${encodeURIComponent(name)}/toggle`,
                          {method: "POST"});
    const j = await r.json();
    if (j.status !== "ok") addMsg("err", "模块", j.error || j.message || "操作失败");
  } catch (e) {
    addMsg("err", "模块", "请求失败：" + e.message);
  }
  await pollState();
});

/* ══════════════════════════════════════════════════════════
   提问
   ══════════════════════════════════════════════════════════ */
const log = $("log");

function addMsg(kind, who, text){
  const d = document.createElement("div");
  d.className = "msg " + kind;
  d.innerHTML = `<span class="who">${esc(who)}</span><span class="txt">${esc(text)}</span>`;
  log.appendChild(d);
  log.scrollTop = log.scrollHeight;
  return d;
}

$("askform").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const input = $("q"), send = $("send");
  const text = input.value.trim();
  if (!text) return;

  input.value = "";
  addMsg("me", "YOU", text);

  const pending = document.createElement("div");
  pending.className = "msg ai";
  pending.innerHTML = '<span class="who">PM</span><span class="thinking">思考中</span>';
  log.appendChild(pending);
  log.scrollTop = log.scrollHeight;

  input.disabled = true; send.disabled = true;
  try {
    const r = await fetch("/api/ask", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({text}),
    });
    const j = await r.json();
    pending.remove();
    if (j.status === "ok") addMsg("ai", "PM", j.reply);
    else addMsg("err", "PM", j.error || "出错了");
  } catch (e) {
    pending.remove();
    addMsg("err", "PM", "请求失败：" + e.message);
  } finally {
    input.disabled = false; send.disabled = false;
    input.focus();
  }
});

/* ══════════════════════════════════════════════════════════
   人物档案：录入 / 查看 / 编辑

   一个面板管三个状态，因为它们是同一件事的三面：
     新建 —— 空表单，勾上「顺便采集人脸」
     编辑 —— 表单预填，不采脸（要重录脸有单独的重采入口）
     查看 —— 从 SUBJECTS 点名字进来，同样是这个表单

   字段：姓名 / 角色 / 国籍 / 生日 / 身份 / 其它
   **年龄不在表单里** —— 它由生日算出来。让人手填一个会过期的数字
   没有意义：后端 age_from_birthday 现算，这边只负责显示。
   ══════════════════════════════════════════════════════════ */

function closePerson(){
  const el = $("person");
  el.hidden = true;
  el.innerHTML = "";
}

function pfMsg(kind, text){
  const m = $("pf-msg");
  if (!m) return;
  m.className = "pf-msg " + (kind || "");
  m.textContent = text || "";
}

/* 只读的一行摘要。**空字段直接不渲染** —— 一行「国籍：」后面什么都没有
   比不显示更糟，它看起来像加载失败 */
function pfInfo(p){
  if (!p || !p.name) return "";
  const bits = [];
  if (p.age != null)    bits.push(`<span>年龄 <b>${p.age}</b></span>`);
  if (p.birthday)       bits.push(`<span>生日 <b>${esc(p.birthday)}</b></span>`);
  if (p.visit_count != null) bits.push(`<span>到访 <b>${p.visit_count}</b> 次</span>`);
  if (p.last_seen_desc) bits.push(`<span>最近 <b>${esc(p.last_seen_desc)}</b></span>`);
  if (p.has_face === false) bits.push(`<span class="warn">未录人脸</span>`);
  /* 脸和声纹**各报各的**。一个人可以只录了脸、只录了声纹、或都录了 ——
     合并成一个"已录入"的话，"他录了脸但没录声纹"就看不出来了，
     而那正是"他能被看见但唤不醒 agent"的原因 */
  if (p.has_voice === false) bits.push(`<span class="warn">未录声纹</span>`);
  /* ★ 只录了 1 遍的声纹**必须在这里说出来**。
     1 遍时 voice_consistency 是 null，而"没测过一致性"和"只录了一遍"在库里
     本来就是两件不同的事 —— 那正是 store 里要加 voice_takes 这一列的原因
     （拿 consistency IS NULL 兼表两件事就永远分不开）。不分开的后果是这里
     只显示「声纹 已录」，看起来和一个录了 3 遍、验过一致性的人一模一样。
     为什么值得单占一行：声纹在这个 agent 里是**门禁**，而低置信度声纹正是
     「以后每次唤醒都安静地把你拒掉、日志里什么都看不出来」的那种东西。 */
  else if (p.voice_takes === 1)
    bits.push(`<span class="warn">声纹 1 遍 · 低置信度</span>`);
  /* ★ 这里原来打的是 `voice_consistency` 那个**小数** —— 而且是个**裸读数**：
     屏幕上就写着「声纹 0.812」，连"这是什么数"都没说。本轮砍掉，
     理由是这一轮统一的那条判据（说给用户听的留下，内部数字砍掉）：
     0.81 和 0.91 对用户是同一个意思。
     留下的是**遍数** —— 它才是"这个声纹可不可信"的那个量，
     而上面那条分支已经把"只有 1 遍 = 低置信度"单独说了。 */
  else if (p.has_voice)      bits.push(
      p.voice_takes ? `<span>声纹 <b>${p.voice_takes}</b> 遍</span>`
                    : `<span>声纹 已录</span>`);
  return bits.length ? `<div class="pf-info">${bits.join("")}</div>` : "";
}

/* name 传空 = 新建；传已有名字 = 打开档案（查不到就当新建，名字预填） */
async function openPerson(name){
  name = (name || "").trim();
  let p = null;
  if (name){
    try {
      const r = await fetch("/api/person/" + encodeURIComponent(name));
      if (r.ok) p = await r.json();
    } catch (e) { /* 拿不到档案就当新建，不要把面板卡住 */ }
  }

  const isNew = !p;
  const d = p || {};
  const el = $("person");

  /* ★ 这里原来有一个 `×` 关闭按钮，本轮**删掉了**，两个理由都是硬的：
       一、它和折叠契约的 `−` **并排挤在同一行**。`.pf-head` 是
           `justify-content:space-between` 的 flex 行，多一个 `::after`
           会把 `×` 挤到**正中间**（三个 item 之间均分空隙）——
           不是"两个按钮挨着"，是"关闭键浮在标题和折叠符中间"。
       二、折叠的监听器绑在**整个 `.pf-head` 上**（契约：第一个子元素是标题）。
           于是点 `×` 会**同时**触发 closePerson() 和 flip() ——
           面板关掉了，而"已收起"这个状态被悄悄写进了 localStorage。
       关掉这个面板的路仍然有：展开状态下底部的「取消」。
       收起状态本身就是"小到只剩一行"的那个形态。 */

  /* ★ 2026-09-14 加了「← 返回」（回到「画面中的人」），它和上面那个 `×`
     踩的是**第二个**坑，所以必须显式处理：
       折叠的监听器绑在**整个 `.pf-head` 上**，点里面的按钮会**冒泡**上去
       → 同时返回 + 收放一次。上面那条 `space-between` 的坑这里没有
       （`.pf-head` 现在是 `display:flex; align-items:center`，没有
       `space-between`，多一个盒子只是把标题往右推，不会浮到中间）。
     ⇒ 返回键的 click / keydown 都 `stopPropagation()`。
     ★ 只在**从列表点进来**时才给这个键：从 SUBJECTS 点名字进来的人没有
       "列表"可回，摆一个按下去不知道去哪的键，比不摆更糟。 */
  const fromList = PCAME_FROM_LIST;
  PCAME_FROM_LIST = false;      // 用完就清：下一次从哪进来由下一次决定
  PERSON_MODE = "single";
  el.innerHTML = `
    <div class="pf-head">
      ${fromList ? '<button type="button" class="pf-back" id="pf-back">← 返回</button>' : ""}
      <span class="pf-title">${isNew ? "新建档案" : "人物档案"}</span>
    </div>
    ${pfInfo(d)}
    <div class="pf-f"><label>姓名</label>
      <input id="pf-name" autocomplete="off" value="${esc(d.name || name)}"
             ${isNew ? "" : "readonly"}></div>
    <div class="pf-f"><label>角色</label>
      <select id="pf-role">${ROLES.map(r => `<option value="${esc(r.value)}"${
        (d.role || "known") === r.value ? " selected" : ""}>${esc(r.label)}</option>`
      ).join("")}</select></div>
    <div class="pf-f"><label>国籍</label>
      <input id="pf-nat" autocomplete="off" value="${esc(d.nationality || "")}"></div>
    <div class="pf-f"><label>生日</label>
      <input id="pf-bday" type="date" value="${esc(d.birthday || "")}"></div>
    <div class="pf-f"><label>身份</label>
      <input id="pf-occ" autocomplete="off" value="${esc(d.occupation || "")}"></div>
    <div class="pf-f"><label>其它</label>
      <textarea id="pf-notes">${esc(d.notes || "")}</textarea></div>
    <div class="pf-act">
      ${isNew ? '<label class="pf-chk"><input type="checkbox" id="pf-face" checked>顺便采集人脸</label>' : ""}
      ${isNew ? "" : '<button type="button" id="pf-voice">录声纹</button>'}
      <button class="pf-save" type="button" id="pf-save">保存</button>
      <button type="button" id="pf-cancel">取消</button>
    </div>
    <div class="pf-msg" id="pf-msg"></div>`;

  el.hidden = false;
  /* ★ 重建了内容 → 折叠要**重新接一次线**。
     `initFolds()` 只在页面加载时跑过一次，而这里刚换掉的是 `.pf-head`
     —— 新的那个元素身上没有 `data-fold-wired`，不重新跑就等于**这一块
     点不动**（契约要求标题是第一个子元素，而它是个新元素）。
     `initFolds()` 可以重复调用：监听器靠 `data-fold-wired` 保证只绑一次，
     状态每次都按记录重放。 */
  initFolds();
  /* ★ 然后把这一块**显式展开**：用户点 SUBJECTS 里的名字是要看档案的。
     而折叠状态是**页面级偏好**（上次收起过就一直记着）—— 不压过它的话，
     就会出现"点了名字，屏幕上什么都没发生"（面板收起着打开了）。 */
  foldSet("person", false);
  $("pf-cancel").addEventListener("click", closePerson);
  $("pf-save").addEventListener("click", () => savePerson(isNew));
  /* 「← 返回」：回列表模式。★ 必须 `stopPropagation()` —— 折叠的监听器绑在
     `.pf-head` 上，不挡的话这一下会**同时**返回和收放（见上面那段注释里的
     `×` 故事，这是它的第二条）。keydown 也要挡：回车激活按钮时事件同样冒泡。 */
  const back = $("pf-back");
  if (back){
    const toList = (e) => { e.stopPropagation(); openPersonList(); };
    back.addEventListener("click", toList);
    back.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " "){ e.preventDefault(); toList(e); }
    });
  }
  /* 已有档案才给「录声纹」—— 新建时还没有人名可挂，声纹是无主之物。
     它和侧栏那排按钮走**同一个** startVoiceJob()，进度也落在同一块板上；
     各写一份的话，两处的提示和超时行为会各自演化 */
  if (!isNew) $("pf-voice").addEventListener("click", () => startVoiceJob("enroll", name));
  if (isNew) $("pf-name").focus();
}

async function savePerson(isNew){
  const name = $("pf-name").value.trim();
  if (!name){ pfMsg("err", "请填姓名"); $("pf-name").focus(); return; }

  const body = {
    name,
    role:        $("pf-role").value,
    nationality: $("pf-nat").value,
    birthday:    $("pf-bday").value,
    occupation:  $("pf-occ").value,
    notes:       $("pf-notes").value,
  };
  const cb = $("pf-face");
  if (isNew) body.capture_face = !!(cb && cb.checked);

  const btn = $("pf-save");
  btn.disabled = true;
  pfMsg("", body.capture_face ? "采集人脸中，请看镜头…" : "保存中…");

  try {
    const r = await fetch("/api/person", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(body),
    });
    const j = await r.json();
    if (j.status === "ok"){
      addMsg("ai", "PM", (j.face && j.face.message) || `已保存 ${name} 的档案`);
      // 存完切成「编辑」态重开：再点一次保存不会重复采脸
      await openPerson(name);
      pollState();
    } else {
      pfMsg("err", j.error || "保存失败");
      btn.disabled = false;
    }
  } catch (e) {
    pfMsg("err", "请求失败：" + e.message);
    btn.disabled = false;
  }
}

/* 顶上的输入框：打完名字回车 = 打开新建表单（不再直接采脸，
   因为现在采不采脸是表单里的一个勾选项） */
$("reg").addEventListener("click", () => {
  const input = $("who");
  const name = input.value.trim();
  input.value = "";
  openPerson(name);
});

$("who").addEventListener("keydown", (e) => {
  if (e.key === "Enter"){ e.preventDefault(); $("reg").click(); }
});

/* 「画面中的人」→ `#person` 切成列表模式 */
$("plist").addEventListener("click", openPersonList);

/* 卡片上的「打开档案」。
   ★ 事件委托挂在**容器**（`#person`）上，不是挂在按钮上 —— 列表每次重建都换
     一批新元素，绑在它们身上会随第一次重画一起丢掉（`#subjects` 那条同形）。
   ★ 点之前先记一句"这次是从列表来的"，回到列表的「← 返回」键靠它决定给不给。
     只有从卡片进来才有列表可回；从 SUBJECTS 点名字进来的人没有。 */
$("person").addEventListener("click", (e) => {
  const b = e.target.closest("[data-open-person]");
  if (!b) return;
  PCAME_FROM_LIST = true;
  openPerson(b.dataset.openPerson);
});

/* 点 SUBJECTS 里的名字 → 打开这个人的档案。
   事件委托挂在容器上：SUBJECTS 每次轮询都重建，直接绑在 item 上会丢 */
$("subjects").addEventListener("click", (e) => {
  const item = e.target.closest("[data-person]");
  if (item) openPerson(item.dataset.person);
});

/* ══════════════════════════════════════════════════════════
   声纹作业

   后端是一个**后台线程**（`POST /api/voice/enroll` 立刻返回，进度靠
   `/api/voice/job` 轮询）。前端这边只做三件事：起作业、显示进度、把
   "这一句没写进记忆"这种话如实说出来。

   ⚠️ 录音期间它**自己借一份麦克风租约**，和 hearing 那份并存 ——
      所以试音的时候 hearing 那边**照样在听**，会在状态里多出几段。
      这不是 bug，但用户会疑惑，所以按钮上要说清楚。
   ══════════════════════════════════════════════════════════ */
async function startVoiceJob(kind, personName){
  const name = (personName || $("vwho").value || "").trim();
  if (kind === "enroll" && !name){
    addMsg("err", "声纹", "先填姓名 —— 声纹要记在某个人名下");
    $("vwho").focus();
    return;
  }
  $("vrec").disabled = $("vtest").disabled = true;
  try {
    const r = await fetch(kind === "enroll" ? "/api/voice/enroll" : "/api/voice/test", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(kind === "enroll" ? {name} : {}),
    });
    const j = await r.json();
    if (j.status !== "ok"){
      addMsg("err", "声纹", j.error || "起不来这个作业");
    } else if (kind === "enroll"){
      /* ★ 用户**点名要留**的一句（原话：「跟着提示念那句话可以保留」）——
         它告诉用户"怎么做"，不是内部数字。只把「三遍」改成**真读数**：
         `enroll_takes` 是可配的，写死就会和服务端下发的遍数对不上，
         而两处对不上时，用户信哪一处都可能是错的。
         遍数拿不到时**不报数**，只说"跟着提示念同一句话" —— 比说一个
         可能错的数字好。 */
      const takesTxt = LAST_TAKES ? `，共 ${LAST_TAKES} 遍` : "";
      addMsg("ai", "声纹", `开始录 ${name} 的声音：跟着提示念同一句话${takesTxt}，`
                         + "中途别停。要念哪一句，看下面那块提示");
    } else {
      /* 用「」不用 **：addMsg 走的是 esc() + innerHTML，没有 markdown。
         写成星号的话用户会**连星号一起看到** */
      addMsg("ai", "声纹", "试音中：现在说一句话。这一遍不会写进记忆，只是试音");
    }
    // 立刻把进度板亮出来，不用等下一次 2 秒轮询 ——
    // 点了按钮什么都没发生的那 2 秒，正是用户会再点一次的时候
    VJOB_DISMISSED_AT = 0;
    if (j.job) renderVoiceJob(j.job);
  } catch (e){
    addMsg("err", "声纹", "请求失败：" + e.message);
  } finally {
    $("vrec").disabled = $("vtest").disabled = false;
  }
  pollState();
}

$("vrec").addEventListener("click", () => startVoiceJob("enroll"));
$("vtest").addEventListener("click", () => startVoiceJob("test"));
$("vwho").addEventListener("keydown", (e) => {
  if (e.key === "Enter"){ e.preventDefault(); startVoiceJob("enroll"); }
});

/* 风险横幅的 × —— 按 `RISK_SHOWN`（渲染那一刻算出来的 key）记已读，而不是
   按"点的时候的风险"：两秒里风险可能已经换成下一条了，那样子点掉的是
   下一条，而眼前这条还会弹回来 —— 看起来像 × 不管用。
   ★ 记的是**哪一条**（服务端的 risk_id），所以同一条不会再弹；换一条新的
     （新的 id）会重新出现。等级到「低」时这份记录会被清掉。 */
$("riskbar-x").addEventListener("click", () => {
  if (RISK_SHOWN) RISK_READ.add(RISK_SHOWN);
  $("riskbar").hidden = true;
});

/* 进度板的 × —— 记下**哪个作业**被关掉了。不记的话下一轮状态一到，
   它自己会长回来（因为状态里那个作业还在），看起来像关不掉 */
$("vjob").addEventListener("click", (e) => {
  if (!e.target.closest(".vx")) return;
  VJOB_DISMISSED_AT = (LAST_VJOB && LAST_VJOB.started_at) || 0;
  $("vjob").hidden = true;
  $("vjob").innerHTML = "";
});

"""

    # 折叠栏的 JS —— 同样走新的拼装点，理由见 theme.py 里 FOLD_CSS 的说明。
    + FOLD_JS
    + r"""

/* ══════════════════════════════════════════════════════════
   启动
   ══════════════════════════════════════════════════════════ */
initFolds();          // 折叠栏：只认 HTML 上的 data-fold，与有没有数据无关
bindReplySwitch();    // 语音回答开关：绑一次，值由 /api/state 每 2 秒下发
bindCluesSwitch();    // 头框线索开关：同上，值住 state.vision.person_clues
connectDetections();
pollState();
setInterval(pollState, 2000);
fetch("/api/history").then(r => r.json()).then(j => {
  (j.messages || []).forEach(m => addMsg(m.role === "human" ? "me" : "ai",
    m.role === "human" ? "YOU" : "PM", m.content));
}).catch(() => {});
$("q").focus();
</script>
</body>
</html>
"""
)


def render_page() -> str:
    return PAGE
