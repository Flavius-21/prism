"""独立录入程序的页面（POI 风格）—— **三栏：个人信息 / 照片 / 音频**

## 与 agent 那个页面的关系

同一套视觉语言，**不是同一份文件**。共用的是 `theme.py` 的两块
（配色变量 + 角色取色），其余各写各的 —— 因为这两个页面的**任务**不同：
agent 那个是"看"（影像为主角，侧栏是读数），这个是"填"（三栏并列，
每一栏都要能滚动、能点选）。

## 三条设计上的规矩

1. **零外部请求**：不引 CDN、不引字体、不引图标。理由与 `page.py` 一致
   （隐私 + 离线可用），这里还多一条 —— 这个程序本身就是用来**录入隐私
   素材**的，页面上任何一个外部请求都会让那句"素材不出这台机器"站不住。

2. **姓名只有一处**：顶部 `#who-input`。三个区**共用**它，谁都不许自己
   再放一个姓名字段。两份姓名 = 用户以为在给甲录脸、程序写进了乙的名字，
   而两处都显示着自己填的那个名字，看不出矛盾。

3. **照片的像素自始至终没离开过浏览器**：服务端只回 `photo_id` 和框的
   坐标，页面用 `URL.createObjectURL(file)` 显示本地那个 `File`。
   所以"画框让用户点选"这件事不需要服务端参与，也不需要把图发回去。

## 「会录成几遍」必须显示出来

一遍 = **一个文件**（用户拍板的决策）。所以一个文件里点 3 段，结果是
**1 遍 → 低置信度**，而不是 3 遍。这件事如果不显示，用户会合理地以为
自己点了 3 段就等于录了 3 遍 —— 而界面上没有任何东西告诉他不是。
`planLine()` 就是为这件事存在的，它把「几个文件 · 几段 → 几遍」算给
用户看，并在只有 1 遍时明确说会被标成低置信度。

## 这一页里的 JS 有真执行测试

`scripts/test_enroll_page.py` 把下面那段脚本放进 node 跑（DOM 桩在
`scripts/_domstub.js`，两个页面共用一份元素工厂）。纯字符串匹配验得了
"函数名在不在"，验不了"拿真数据跑一遍渲染出来是什么" —— 而这个页面里
全是嵌套三元和百分比计算，错一个括号就是**整块空白**。
"""

from src.web.theme import FOLD_CSS, FOLD_JS, ROLE_JS, THEME_CSS


PAGE = (
    r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>人物档案录入</title>
<style>
"""
    + THEME_CSS
    + r"""  *{box-sizing:border-box;margin:0;padding:0}
  html,body{height:100%}
  body{
    background:var(--bg); color:var(--text); font-family:var(--mono);
    font-size:13px; line-height:1.5; height:100vh; overflow:hidden;
    /* ★ 五个区域**显式放置**，不再靠"子元素个数 = 行轨条数"。
       原来是 `grid-template-rows:auto auto auto minmax(0,1fr) auto` ——
       数着有 5 个直接子元素（header / #whobar / #msg / main / footer）写的，
       而 `#msg:empty{display:none}` 会把 #msg 从 grid 流里**摘掉**：
       后面两项因此**整体上提一格** —— main 落进 auto 行（按内容撑高、
       不再吃剩余空间），footer 落进 minmax(0,1fr) 行。
       配上 `body{overflow:hidden}`，超出的一律**从底部无声裁掉**，
       首当其冲的就是最底下的「摄像头拍脸 / 麦克风录声纹」两个按钮。
       而 #msg 每 2 秒轮询都在切换有/无，所以症状是"有时按钮不见了"。
       ⇒ 显式放置之后，#msg 在不在都不影响别的区域落在哪一行。
       （注意：这条改的是**病因**，不是把裁掉的部分藏起来。） */
    display:grid;
    grid-template-rows:auto auto auto minmax(0,1fr) auto;
    grid-template-areas:"head" "who" "msg" "main" "foot";
  }

  /* ── 顶栏：标题 + 三个模型的状态 ── */
  header{grid-area:head;display:flex;align-items:center;gap:10px;flex-wrap:wrap;
         padding:8px 12px;border-bottom:1px solid var(--line);
         background:rgba(0,0,0,.3)}
  header .title{font-size:11px;letter-spacing:.32em;color:var(--cyan)}
  header .spacer{flex:1}
  header .port{color:var(--dim);font-size:10px;font-variant-numeric:tabular-nums}
  #models{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
  .chip{display:inline-flex;align-items:center;gap:5px;font-size:10px;
        color:var(--dim);border:1px solid var(--line-dim);padding:2px 7px}
  .chip .dot{width:6px;height:6px;border-radius:50%;background:var(--dim);
             flex:none}
  .chip.ready .dot{background:var(--cyan);box-shadow:0 0 6px var(--cyan)}
  .chip.ready{color:var(--text)}
  .chip.loading .dot{background:var(--amber)}
  .chip.loading{color:var(--amber)}
  .chip.bad .dot{background:var(--magenta)}
  .chip.bad{color:var(--magenta);border-color:var(--magenta)}
  /* 模型没起来时的告警。**必须看得见**，不能塞进 title 里 ——
     用户不会去悬停一个他没意识到有问题的东西 */
  .mnote{flex-basis:100%;font-size:10px;color:var(--amber);
         border-left:2px solid var(--amber);padding:3px 8px;
         background:rgba(255,176,0,.06);display:flex;gap:10px;
         align-items:center;flex-wrap:wrap}

  /* ── 当前人物 ── */
  #whobar{grid-area:who;display:flex;align-items:center;gap:9px;padding:7px 12px;
          border-bottom:1px solid var(--line-dim);background:rgba(0,0,0,.18)}
  #whobar > label{font-size:10px;letter-spacing:.14em;color:var(--dim);flex:none}
  #who-input{flex:none;width:180px;background:#070a0e;border:1px solid var(--line);
             color:var(--text);font-family:var(--mono);font-size:12px;
             padding:4px 7px;outline:none}
  #who-input:focus{border-color:var(--cyan)}
  #people{display:flex;gap:6px;flex-wrap:wrap;flex:1;min-width:0;
          overflow:hidden}
  .pchip{border:1px solid var(--line-dim);padding:2px 8px;font-size:11px;
         cursor:pointer;background:transparent;color:var(--text);
         font-family:var(--mono);white-space:nowrap}
  .pchip:hover{border-color:var(--cyan)}
  .pchip.on{border-color:var(--cyan);color:var(--cyan)}
  .pchip .m{color:var(--dim);font-size:9px;margin-left:5px}
  .pchip.on .m{color:var(--cyan)}
  .empty{color:var(--dim);font-size:11px}

  /* ── 一句话状态 ──
     ★ `:empty{display:none}` 本身没问题（空的一行不该占地方），问题在它
       会**改变 grid 里后面几项的行号** —— 那已经由 body 的
       `grid-template-areas` 解决了。这里保留它。 */
  #msg{grid-area:msg;padding:5px 12px;font-size:11px;
       border-bottom:1px solid var(--line-dim);
       background:rgba(0,0,0,.12);word-break:break-word}
  #msg:empty{display:none}
  #msg.ok{color:var(--cyan)} #msg.err{color:var(--magenta)}
  #msg.warn{color:var(--amber)} #msg.info{color:var(--dim)}

  /* ── 三栏 ── */
  main{grid-area:main;display:grid;gap:1px;background:var(--line-dim);
       overflow:hidden;
       grid-template-columns:minmax(0,1fr) minmax(0,1.3fr) minmax(0,1.4fr)}
  section{background:var(--panel2);padding:9px 10px;overflow-y:auto;
          min-width:0}
  .shead{display:flex;justify-content:space-between;align-items:baseline;
         gap:8px;margin-bottom:8px}
  /* 折叠指示符（FOLD_CSS 的 `::after`）是这个 flex 行里的第三项。
     让 `.snote` 吃掉左边的剩余空间，指示符才贴得住右端 —— 否则
     space-between 会在三者之间均分空隙，读数会悬在中间。 */
  [data-fold] > .shead > .snote{margin-left:auto}
  .stitle{font-size:10px;letter-spacing:.2em;color:var(--cyan)}
  .snote{font-size:10px;color:var(--dim);font-variant-numeric:tabular-nums}
  .hint{font-size:10px;color:var(--dim);margin-top:8px;line-height:1.45}
  .hint b{color:var(--amber);font-weight:400}

  /* ── 表单 ── */
  .fld{display:flex;align-items:center;gap:7px;margin-bottom:5px}
  .fld > label{flex:none;width:34px;font-size:10px;letter-spacing:.1em;
               color:var(--dim)}
  .fld input, .fld select, .fld textarea{
    flex:1;min-width:0;background:#070a0e;border:1px solid var(--line);
    color:var(--text);font-family:var(--mono);font-size:12px;
    padding:4px 7px;outline:none}
  .fld input:focus, .fld select:focus, .fld textarea:focus{
    border-color:var(--cyan)}
  .fld textarea{resize:vertical;min-height:26px;max-height:64px}
  .fld select{cursor:pointer}
  /* 生日控件在暗色主题下默认是白的 */
  input[type=date]{color-scheme:dark}
  #pf-info{font-size:10px;color:var(--dim);margin-bottom:7px;line-height:1.5}
  #pf-info b{color:var(--text);font-weight:400}
  #pf-info .warn{color:var(--amber)}
  #pf-info .low{color:var(--amber);border-bottom:1px dotted var(--amber)}

  /* ── 按钮 ── */
  .act{display:flex;gap:6px;align-items:center;margin-top:9px;flex-wrap:wrap}
  button.b{background:transparent;border:1px solid var(--line);color:var(--cyan);
           font-family:var(--mono);font-size:11px;padding:4px 12px;
           cursor:pointer}
  button.b:hover{border-color:var(--cyan)}
  button.b.go{border-color:var(--cyan)}
  button.b:disabled{opacity:.32;cursor:not-allowed}
  button.b:disabled:hover{border-color:var(--line)}

  /* ── 拖入区 ── */
  .drop{border:1px dashed var(--line);padding:13px 10px;text-align:center;
        color:var(--dim);font-size:11px;cursor:pointer;margin-bottom:9px;
        line-height:1.6}
  .drop.hot{border-color:var(--cyan);color:var(--cyan)}
  .drop .d{font-size:10px;color:var(--dim)}

  /* ── 照片卡片与脸框 ── */
  .ph{position:relative;margin-bottom:10px;border:1px solid var(--line-dim);
      background:#000;line-height:0}
  .ph img{display:block;width:100%;height:auto}
  .ph .src{position:absolute;left:0;top:0;font-size:9px;color:var(--text);
           background:rgba(0,0,0,.66);padding:1px 6px;max-width:100%;
           overflow:hidden;text-overflow:ellipsis;white-space:nowrap;
           line-height:1.5}
  .fbox{position:absolute;background:transparent;padding:0;cursor:pointer;
        border:1px solid rgba(255,255,255,.7)}
  .fbox:hover{border-color:var(--cyan)}
  .fbox.on{border:2px solid var(--cyan);
           background:rgba(0,255,200,.12)}
  .fbox .fn{position:absolute;left:-1px;top:-15px;font-size:9px;color:#fff;
            background:rgba(0,0,0,.72);padding:0 4px;white-space:nowrap;
            font-family:var(--mono);line-height:1.5}
  .fbox.on .fn{color:var(--cyan)}
  /* ★ 框贴上沿时「脸 N」翻到框**下方**（和 agent 页面 `.tag-below` 同一个做法）。
     原来只有 `top:-15px`：证件照那种"脸就在图片最上沿"的框，标签正好骑出去
     压在同在左上角的 `.ph .src`（来源文件名）上，再往上就是上一张卡片／拖入区。
     ——"框贴顶时标签被裁/被压"这个形状本项目已经栽过一次（见 page.py 的
     `.box.tag-below`），解法照抄，不另发明一套。 */
  .fbox.fn-below .fn{top:auto;bottom:-15px}

  /* ── 音频：一个上传一块，块里一行一段 ── */
  .up{border-top:1px solid var(--line-dim);padding-top:7px;margin-bottom:9px}
  .up:first-child{border-top:0;padding-top:0}
  .up .uh{display:flex;justify-content:space-between;gap:8px;font-size:11px;
          margin-bottom:4px}
  .up .un{color:var(--text);min-width:0;overflow:hidden;
          text-overflow:ellipsis;white-space:nowrap}
  .up .um{color:var(--dim);font-size:10px;flex:none}
  .seg{display:flex;gap:7px;align-items:flex-start;padding:4px 5px;
       margin-bottom:3px;border:1px solid transparent;cursor:pointer}
  .seg:hover{border-color:var(--line)}
  .seg.on{border-color:var(--cyan);background:rgba(0,255,200,.05)}
  .seg.off{opacity:.5;cursor:not-allowed}
  .seg.off:hover{border-color:transparent}
  .seg input{flex:none;margin-top:3px;accent-color:#00ffc8}
  .seg .st{flex:1;min-width:0;font-size:11px;word-break:break-word}
  .seg .sm{flex:none;text-align:right;font-size:10px;color:var(--dim);
           font-variant-numeric:tabular-nums;white-space:nowrap}
  .seg .why{color:var(--amber);font-size:10px}

  .plan{margin-top:9px;padding:6px 8px;border:1px solid var(--line-dim);
        font-size:11px;color:var(--dim);line-height:1.55}
  .plan b{color:var(--text);font-weight:400}
  .plan.low{border-color:var(--amber);color:var(--amber)}
  .plan.low b{color:var(--amber)}

  /* ── 「念这一句」──
     字号比正文大一档：它是**站在电脑前要念出来的字**，和界面读数不是一类。 */
  #say{margin-top:7px;padding:6px 8px;border:1px solid var(--line);
       background:rgba(0,255,200,.05)}
  #say[hidden]{display:none}
  #say .say-k{font-size:10px;letter-spacing:.14em;color:var(--dim);
              margin-bottom:3px}
  #say .say-t{font-size:14px;color:var(--cyan);line-height:1.5;word-break:break-word}
  #say .say-n{font-size:10px;color:var(--dim);margin-top:3px}
  /* ★ 按钮下面那行"按下去会有句子"的指路标。字号与 `.hint` 同档（都是旁注），
     但颜色用 `--text` 而不是 `--dim`：它不像设备独占那段是"知道了就行"的背景，
     它是**句子藏起来之后唯一的路标** —— 用户扫一眼就得看见它。 */
  .sayhint{font-size:10px;color:var(--text);margin-top:4px;
           font-family:var(--mono)}

  /* ── 底部：现场采集 + 作业板 ── */
  footer{grid-area:foot;display:grid;
         grid-template-columns:auto minmax(0,1fr);gap:14px;
         align-items:start;border-top:1px solid var(--line);padding:8px 12px;
         background:rgba(0,0,0,.22)}
  #live{min-width:0}
  #live .act{margin-top:6px}
  /* ★ 132px 是**唯一一处把内容藏起来又不提示**的地方：作业日志（「第 1/3 遍」
     那几行）超过 4 行就没了，而高窗口里本来有的是地方。改成跟着窗口走：
     矮窗口取 34vh、高窗口封顶 260px。它仍然是个滚动区，长日志滚着看。 */
  #jobbox{min-width:0;border-left:1px solid var(--line-dim);padding-left:14px;
          max-height:min(34vh,260px);overflow-y:auto}
  #jobbox[hidden]{display:none}
  #jobbox .vhead{display:flex;justify-content:space-between;align-items:center}
  #jobbox .vtitle{font-size:10px;letter-spacing:.2em;color:var(--cyan)}
  #jobbox .vx{background:transparent;border:0;color:var(--dim);
              font-family:var(--mono);font-size:13px;cursor:pointer;padding:0 4px}
  #jobbox .vx:hover{color:var(--magenta)}
  #jobbox .vobj{font-size:11px;margin-top:3px}
  #jobbox .vobj b{color:var(--cyan);font-weight:400}
  #jobbox .vline{color:var(--dim);font-size:10px;padding:1px 0;
                 font-variant-numeric:tabular-nums}
  #jobbox .vmsg{font-size:11px;margin-top:5px;color:var(--text)}
  #jobbox .vmsg.bad{color:var(--magenta)}
  #jobbox .vmsg.good{color:var(--cyan)}

  /* ── 窄窗口：三栏改上下堆叠 ──
     ★ 原来**一个断点都没有**：窗口一窄，三栏各挤成一条，照片和音频区
       都没法看。agent 那边早有 `@media (max-width:1100px)`，这个页面漏了。
     底部那一栏也一起堆叠 —— 否则窄窗口里作业板会被挤成一条竖缝。 */
  @media (max-width:980px){
    body{overflow:auto; height:auto; min-height:100vh}
    main{grid-template-columns:1fr; overflow:visible}
    section{overflow-y:visible}
    footer{grid-template-columns:1fr}
    #jobbox{border-left:0; padding-left:0; border-top:1px solid var(--line-dim);
            padding-top:8px}
  }
"""
    # ★ 折叠栏的 CSS 走**新的拼装点**，不塞进 THEME_CSS（理由见 theme.py）。
    + FOLD_CSS
    + r"""
</style>
</head>
<body>

<header>
  <span class="title">人物档案录入</span>
  <span class="spacer"></span>
  <div id="models"></div>
  <span class="port" id="port"></span>
</header>

<div id="whobar">
  <label>当前人物</label>
  <input id="who-input" list="who-list" autocomplete="off" spellcheck="false"
         placeholder="输入姓名，或点右边的人">
  <datalist id="who-list"></datalist>
  <div id="people"></div>
</div>

<div id="msg"></div>

<main>
  <section id="sec-person" data-fold="sec-person">
    <div class="shead"><span class="stitle">个人信息</span>
      <span class="snote" id="pf-note"></span></div>
    <div id="pf-info"></div>
    <div class="fld"><label>角色</label><select id="pf-role"></select></div>
    <div class="fld"><label>国籍</label>
      <input id="pf-nat" autocomplete="off"></div>
    <div class="fld"><label>生日</label>
      <input id="pf-bday" type="date"></div>
    <div class="fld"><label>身份</label>
      <input id="pf-occ" autocomplete="off"></div>
    <div class="fld"><label>其它</label><textarea id="pf-notes"></textarea></div>
    <div class="act">
      <button class="b go" type="button" id="pf-save">保存档案</button>
      <button class="b" type="button" id="pf-clear">清空表单</button>
    </div>
    <div class="hint">
      姓名是上面那一栏，这里不再重复一遍 ——
      两个姓名字段迟早会是两个不一样的名字。<br>
      <b>年龄不填</b>：它由生日现算，存下来的岁数第二天就是错的。
    </div>
  </section>

  <section id="sec-photo" data-fold="sec-photo">
    <div class="shead"><span class="stitle">照片 · 人脸</span>
      <span class="snote" id="ph-note"></span></div>
    <div class="drop" id="drop">拖照片到这里，或点一下选文件
      <div class="d">支持一次多张；正面清楚的证件照最好</div></div>
    <input type="file" id="file" accept="image/*" multiple hidden>
    <div id="plist"></div>
    <div class="act">
      <button class="b go" type="button" id="ph-go" disabled>录入选中的人脸</button>
      <button class="b" type="button" id="ph-clear">清空照片</button>
    </div>
    <div class="hint">
      照片只在这台机器上过一遍<b>内存</b>，硬盘上不会留下原图。<br>
      一张照片算一个样本；多张照片会互相比对，差得太多就不入库。
    </div>
  </section>

  <section id="sec-audio" data-fold="sec-audio">
    <div class="shead"><span class="stitle">音频 · 声纹</span>
      <span class="snote" id="au-note"></span></div>
    <div class="drop" id="adrop">拖音频到这里，或点一下选文件
      <div class="d">m4a / mp3 / wav / mp4 都行；一段一个人说话最好</div></div>
    <input type="file" id="afile" accept="audio/*,video/mp4" multiple hidden>
    <div id="alist"></div>
    <div class="plan" id="plan">还没选段。</div>
    <div class="act">
      <button class="b go" type="button" id="au-go" disabled>录入选中的声纹</button>
      <button class="b" type="button" id="au-clear">清空音频</button>
    </div>
    <div class="hint">
      音频同样只过<b>内存</b>，不留原文件。<br>
      一遍 = <b>一个文件</b>。同一个文件里切再多段也只算一遍 ——
      同一场录音里的几段天生就相似，拿它当「多遍互相印证」等于自己证明自己。
    </div>
  </section>
</main>

<footer>
  <div id="live" data-fold="live">
    <span class="stitle">现场采集</span>
    <!-- ══ 「念这一句」 ══
         ★ 用户原话：「录声纹我要说什么我也不知道啊」。在这之前那句话
           **从来没进过浏览器**：`ENROLL_SENTENCE` 唯一的出口是 `enroll()`
           的 `prompt` 回调，而这个调用点没传 —— 不传就是既不提示也不等。
         ★ 句子由 /api/state 下发。页面上**不写死** —— 写死就会和
           src/audio/enroll.py 里那句漂移，而漂移之后两边都看起来对。

         ★★ 上一版这里写的是「它必须**常驻**：用户要在按按钮之前读到它」，
            **那条理由本轮被用户推翻了**，原话是「包括那个录入声纹那句话，
            最好是我点了要录入的时候再展示」。所以现在是**作业驱动**：
            只有录声纹的作业正在跑时才出现（见 renderSay）。
            ⚠️ 那条旧理由不是错，是被**权衡掉了** —— 常驻的那句话在
            不录声纹的时候也占着一行，而它每次轮询都在，用户没法忽略它。
            用户要的是"我要用的时候它在"，不是"它一直在"。
         ⚠️ 所以按钮旁边必须有那句「按「麦克风录声纹」，这里会告诉你要念哪一句」
            —— 句子藏起来之后，**这一句是用户唯一能知道它去哪了的线索**。 -->
    <div id="say" hidden>
      <div class="say-k" id="say-head"></div>
      <div class="say-t" id="say-text"></div>
      <div class="say-n">离麦克风正常距离，别凑近也别喊</div>
    </div>
    <div class="act">
      <button class="b" type="button" id="lv-face">摄像头拍脸</button>
      <button class="b" type="button" id="lv-voice">麦克风录声纹</button>
    </div>
    <!-- ★ 本轮**唯一新增**的一行字，而且它是必须的：句子从常驻改成
         作业驱动之后，页面上就再没有"要念什么"的痕迹了 —— 用户点了按钮
         看到句子，但他**怎么知道按下去会有句子**？这一行就是那个答案。
         没有它，这个改动等于把上一轮解决的问题又制造了一遍。 -->
    <div class="sayhint">按「麦克风录声纹」，这里会告诉你要念哪一句</div>
    <div class="hint">摄像头和麦克风在 Windows 上是<b>独占</b>的：
      agent 开着视觉/听觉模块时，这里会打不开。</div>
  </div>
  <!-- ★ 作业进度板也走折叠契约（`data-fold` 写在**这个 div 上**，
       不是写在 renderJob 每次重建的 innerHTML 里 —— 那样它在每 2 秒的
       轮询里会被换掉，状态就丢了）。
       它原来自带一个 `×` 收起按钮 + `S.jobClosed` 那套「记住收的是哪一个
       作业」的机制，和折叠契约**做的是同一件事**：两套机制并存时，
       收起之后按哪个、刷新之后听谁的，都没有答案。现在只剩一套。
       ⚠️ 第一个子元素必须是标题 —— 也就是 renderJob 里那个 `.vhead`。 -->
  <div id="jobbox" data-fold="jobbox" hidden></div>
</footer>

<script>
"""
    + ROLE_JS
    + FOLD_JS
    + r"""

/* ══════════════════════════════════════════════════════════
   这一页的状态。**只有一份**，三个区共用 —— 它们操作的是同一个人的
   名字、同一批素材、同一个作业槽。
   ══════════════════════════════════════════════════════════ */
const S = {
  roles: {},          // {角色代码: 中文名}，由 /api/state 下发
  people: [],         // 已登记的人（含 has_face / has_voice / voice_takes）
  models: {},         // 三个模型槽的状态
  port: "",
  photos: [],         // {photo_id, source, width, height, faces, url, picked:Set}
  uploads: [],        // {upload_id, file, model, segments, n_segments, truncated, picked:Set}
  busy: false,        // 正在上传，按钮要禁掉
  /* ★ 要念的那一句 + 遍数，从 /api/state 抄一份放在这儿。
     为什么要抄：`startLive()` 在 POST 的**响应**里就拿到了作业快照，
     那一刻想把句子立刻画出来（见那儿的注释），而响应里**只有作业**，
     没有这两个字段。放在 S 上，`renderSay()` 就只认作业、
     不必每个调用点各自记得把 state 传一遍 —— 漏传时它会静默
     退回"没有句子"，而那和"这次不用念"长得一模一样。 */
  say: "",
  takes: 0,
};

const $ = (id) => document.getElementById(id);

function esc(s){
  return String(s == null ? "" : s).replace(/[&<>"']/g, (c) => (
    {"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
}

function fmt(x){
  const n = Number(x);
  return isFinite(n) ? n.toFixed(2) : "-";
}

function setMsg(kind, text){
  const m = $("msg");
  m.className = kind || "";
  m.textContent = text || "";
}

function who(){
  const el = $("who-input");
  return el ? String(el.value || "").trim() : "";
}

/* ── 请求：**永不抛异常**，一律返回 {ok, data} ──
   页面里到处都是 await，抛出去就是"点了没反应"（异常进了 console，
   而用户看不到 console）。所以失败也走返回值，由调用方决定怎么显示。 */
async function api(path, opts){
  try {
    const r = await fetch(path, opts);
    let d = null;
    try { d = await r.json(); } catch (e) { d = null; }
    return {ok: !!r.ok, data: d || {}};
  } catch (e) {
    return {ok: false, data: {error: "请求失败：" + ((e && e.message) || e)}};
  }
}

function post(path, body){
  return api(path, {method: "POST",
                    headers: {"Content-Type": "application/json"},
                    body: JSON.stringify(body || {})});
}

/* 上传走**原始字节** + X-File-Name 头（理由见 enroll_app.py 文件头：
   Starlette 的 multipart 有 1MB 双限制，会把手机照片直接拒掉）。
   文件名要 encodeURIComponent —— HTTP 头是 latin-1，中文直接塞会在
   传输层被拒或者变成乱码。 */
function upload(path, bytes, fname){
  return api(path, {
    method: "POST",
    headers: {"Content-Type": "application/octet-stream",
              "X-File-Name": encodeURIComponent(fname || "未命名")},
    body: bytes,
  });
}

function makeUrl(file){
  try { return URL.createObjectURL(file); } catch (e) { return ""; }
}

function dropUrl(url){
  try { if (url) URL.revokeObjectURL(url); } catch (e) { /* 无所谓 */ }
}

/* ══════════════════════════════════════════════════════════
   顶栏：三个模型槽
   ══════════════════════════════════════════════════════════ */
const MODEL_ZH = {cold: "未加载", loading: "加载中", ready: "就绪",
                  error: "起不来"};

/* ★ 整个顶栏**一次 innerHTML 拼完**（chip + 告警条 + 重试按钮），
   不 createElement 再 appendChild。两个理由：

   1. 页面里所有其他渲染都是这么做的，混两种写法只会让人在两处之间找差别
   2. `scripts/_domstub.js` 里 `innerHTML` 是个**字符串**（它没有 HTML
      解析器）。用 createElement 拼出来的东西在那个桩里是不存在的 ——
      于是"重试按钮有没有接上事件"这件事**测不到**，而它恰恰是那种
      "点了没反应"的 bug。走 innerHTML + 事件委托，桩和浏览器里
      `closest(".mretry")` 的行为才一致。 */
function renderModels(){
  const el = $("models");
  if (!el) return;
  const keys = Object.keys(S.models).sort();
  let html = keys.map((k) => {
    const m = S.models[k] || {};
    const cls = m.state === "ready" ? "ready"
              : m.state === "loading" ? "loading"
              : m.state === "error" ? "bad" : "";
    const zh = MODEL_ZH[m.state] || m.state || "?";
    return '<span class="chip ' + cls + '"><i class="dot"></i>'
         + esc(m.label || k) + " " + esc(zh) + "</span>";
  }).join("");

  /* 起不来的模型要**把原因和该去查什么摊在页面上**。塞进 title 属性
     等于没写：用户不会去悬停一个他没意识到有问题的东西 */
  const bad = keys.filter((k) => S.models[k] && S.models[k].state === "error");
  if (bad.length){
    html += '<div class="mnote">'
          + bad.map((k) => {
              const m = S.models[k];
              return "<span>" + esc(m.label) + "：" + esc(m.error || "")
                   + (m.hint ? "　（" + esc(m.hint) + "）" : "") + "</span>";
            }).join("")
          + '<button class="b mretry" type="button">重试加载</button></div>';
  }
  el.innerHTML = html;
}

async function warmup(){
  setMsg("info", "正在加载模型…");
  const r = await post("/api/warmup", {});
  if (r.data && r.data.models){ S.models = r.data.models; renderModels(); }
  setMsg("info", "模型在后台加载，好了上面的灯会变绿。");
}

/* ══════════════════════════════════════════════════════════
   当前人物：已登记的人 + 表单
   ══════════════════════════════════════════════════════════ */
function marks(p){
  const bits = [];
  if (p.has_face) bits.push("脸");
  if (p.has_voice) bits.push(p.voice_takes === 1 ? "声1" : "声");
  return bits.length ? bits.join("·") : "未录";
}

function renderPeople(){
  const el = $("people");
  const cur = who();
  if (!el) return;
  if (!S.people.length){
    el.innerHTML = '<span class="empty">还没有任何档案 —— '
                 + '在上面填个姓名就能建一个</span>';
  } else {
    el.innerHTML = S.people.map((p) =>
      '<button type="button" class="pchip' + (p.name === cur ? " on" : "")
      + '" data-name="' + esc(p.name) + '">' + esc(p.name)
      + '<span class="m">' + esc(marks(p)) + "</span></button>").join("");
  }
  const dl = $("who-list");
  if (dl) {
    dl.innerHTML = S.people.map((p) =>
      '<option value="' + esc(p.name) + '"></option>').join("");
  }
}

/* ★ 只在**真的变了**的时候重建下拉框。
   这一句是实测出来的：轮询每 2 秒跑一次，无脑重建 innerHTML 会把用户
   已经选好的角色**打回第一个选项** —— 而他正低着头填国籍，不会看见。
   表现是"我明明选了管理员，保存下去变成了普通人"。 */
let _rolesDrawn = "";
function renderRoles(){
  const sel = $("pf-role");
  if (!sel) return;
  const codes = Object.keys(S.roles).sort();
  const sig = codes.map((c) => c + "" + S.roles[c]).join("");
  if (sig === _rolesDrawn) return;
  _rolesDrawn = sig;
  const keep = sel.value;
  sel.innerHTML = codes.map((c) =>
    '<option value="' + esc(c) + '">' + esc(S.roles[c]) + "</option>").join("");
  if (keep) sel.value = keep;
}

/* 只读的一行摘要。**空字段不渲染** —— 一行「国籍：」后面什么都没有，
   看起来像加载失败。低置信度声纹要在这里**明说**：那是会在以后每次
   唤醒时安静地把人拒掉的状态，档案面板上看不见就等于没有。 */
function pfInfo(p){
  if (!p || !p.name) return "";
  const bits = [];
  if (p.age != null) bits.push("<span>年龄 <b>" + esc(p.age) + "</b></span>");
  if (p.birthday) bits.push("<span>生日 <b>" + esc(p.birthday) + "</b></span>");
  if (p.visit_count) bits.push("<span>到访 <b>" + esc(p.visit_count) + "</b> 次</span>");
  if (p.has_face === false) bits.push('<span class="warn">未录人脸</span>');
  else if (p.face_takes) bits.push("<span>人脸 <b>" + esc(p.face_takes) + "</b> 个样本</span>");
  if (p.has_voice === false){
    bits.push('<span class="warn">未录声纹</span>');
  } else if (p.voice_takes === 1){
    bits.push('<span class="low">声纹 <b>1</b> 遍 · 低置信度</span>');
  } else {
    /* ★ 这里原来还跟着「· 最低相似度 0.87」。本轮砍掉，判据是本项目这一轮
       统一那条：**告诉用户怎么做 / 现在什么状态 / 为什么没成 → 留；
       内部数字（分数、阈值、相似度）→ 砍。** 0.81 和 0.91 对用户是同一个
       意思，他不知道拿这个数干什么；而真正决定这个声纹可不可信的是
       **遍数**（上面那个）和**低置信度标记**（前一条分支），两个都还在。 */
    bits.push(p.voice_takes
      ? "<span>声纹 <b>" + esc(p.voice_takes) + "</b> 遍</span>"
      : "<span>声纹 已录</span>");
  }
  return bits.length ? bits.join("　") : "";
}

function fillProfile(p){
  const d = p || {};
  $("pf-role").value = d.role || "known";
  $("pf-nat").value = d.nationality || "";
  $("pf-bday").value = d.birthday || "";
  $("pf-occ").value = d.occupation || "";
  $("pf-notes").value = d.notes || "";
  $("pf-info").innerHTML = pfInfo(d);
  $("pf-note").textContent = p ? "已有档案" : "新建";
}

async function loadProfile(){
  const name = who();
  if (!name){ fillProfile(null); return; }
  const r = await api("/api/person/" + encodeURIComponent(name));
  fillProfile(r.ok ? r.data : null);
}

/* 换人 = 把**勾选**清掉，素材留着。
   不清的话，给甲勾好的那几张脸会在切到乙之后原封不动地挂着，
   而录入按钮上没有任何东西写着"这是给谁录" —— 一次点击就把甲的脸
   写进了乙的名字。素材留着是因为重新拖一遍照片是真正的损失。 */
function switchWho(){
  let had = 0;
  for (const ph of S.photos) had += ph.picked.size;
  for (const u of S.uploads) had += u.picked.size;
  for (const ph of S.photos) ph.picked.clear();
  for (const u of S.uploads) u.picked.clear();
  renderPhotos();
  renderAudio();
  renderPeople();
  if (had) setMsg("warn", "换了人，之前勾选的人脸和片段已经取消（素材还在）。");
  else setMsg("", "");
  loadProfile();
}

async function saveProfile(){
  const name = who();
  if (!name){
    setMsg("err", "先在上面填一个姓名。");
    $("who-input").focus();
    return;
  }
  const body = {
    name: name,
    role: $("pf-role").value,
    nationality: $("pf-nat").value,
    birthday: $("pf-bday").value,
    occupation: $("pf-occ").value,
    notes: $("pf-notes").value,
  };
  setMsg("info", "正在保存档案…");
  const r = await post("/api/person", body);
  if (!r.ok || r.data.status !== "ok"){
    setMsg("err", r.data.error || "保存失败。");
    return;
  }
  fillProfile(r.data.profile);
  setMsg("ok", "已保存 " + name + " 的档案。");
  await refresh();
}

/* ══════════════════════════════════════════════════════════
   照片：上传 → 画框 → 点选
   ══════════════════════════════════════════════════════════ */
/* bbox 是**原图像素**坐标，这里换算成百分比 —— 图片用 width:100% 撑满
   卡片、高度按比例自适应，所以百分比直接对得上，不需要算 letterbox。 */
function pct(v, total){
  const n = total ? (Number(v) / Number(total)) * 100 : 0;
  return Math.max(0, Math.min(100, isFinite(n) ? n : 0)).toFixed(2) + "%";
}

function renderPhotos(){
  const el = $("plist");
  if (!el) return;
  el.innerHTML = S.photos.map((ph) => {
    const boxes = (ph.faces || []).map((f) => {
      const b = f.bbox || [0, 0, 0, 0];
      const on = ph.picked.has(f.index);
      /* ★ 框贴上沿时把「脸 N」翻到框下方（CSS 里是 `.fn-below`）。
         判据是**框顶占图片高度的比例**：小于 6% 时上方装不下那 15px 的标签。
         不翻的话标签会骑出图片、压住左上角的来源名（截图、证件照最常见），
         再往上还可能是上一张卡片 —— 而"脸就在图片最上沿"恰恰是最常见的情况。
         agent 页面当年是同一个形状（框贴顶名字被裁），那里也有 `.tag-below`。 */
      const below = (Number(b[1]) / (ph.height || 1)) < 0.06;
      return '<button type="button" class="fbox' + (on ? " on" : "")
           + (below ? " fn-below" : "")
           + '" data-photo="' + esc(ph.photo_id) + '" data-idx="' + f.index
           /* ★ 悬停提示原来写的是「脸 1 · 检测分数 0.98」，本轮把分数砍掉。
             理由是判据那条：检测分数是**模型内部的读数**，用户拿它选不了脸
              —— 而它在这里还有个具体的害处：**框小的时候分数天然低**，
              于是"哪个框该点"会被一个与"这是不是人"无关的数字带偏。
              点哪个框是**靠眼睛**决定的，提示只需要说清"这是第几张脸"。 */
           + '" title="脸 ' + (f.index + 1) + '"'
           + ' style="left:' + pct(b[0], ph.width)
           + ";top:" + pct(b[1], ph.height)
           + ";width:" + pct(b[2], ph.width)
           + ";height:" + pct(b[3], ph.height) + '">'
           + '<span class="fn">脸 ' + (f.index + 1) + (on ? " ✓" : "")
           + "</span></button>";
    }).join("");
    return '<div class="ph"><img src="' + esc(ph.url) + '" alt="">'
         + '<span class="src">' + esc(ph.source) + " · " + (ph.faces || []).length
         + " 张脸</span>" + boxes + "</div>";
  }).join("");

  const n = pickedFaces().length;
  $("ph-note").textContent = S.photos.length
    ? S.photos.length + " 张 · 选中 " + n : "";
  $("ph-go").disabled = !n || S.busy;
}

function pickedFaces(){
  const out = [];
  for (const ph of S.photos){
    for (const f of (ph.faces || [])){
      if (ph.picked.has(f.index)) out.push([ph.photo_id, f.index]);
    }
  }
  return out;
}

function toggleFace(pid, idx){
  const ph = S.photos.find((p) => p.photo_id === pid);
  if (!ph || !ph.faces.some((f) => f.index === idx)) return false;
  if (ph.picked.has(idx)) ph.picked.delete(idx); else ph.picked.add(idx);
  renderPhotos();
  return ph.picked.has(idx);
}

async function addPhotos(files){
  const list = Array.from(files || []);
  if (!list.length) return;
  if (!who()){ setMsg("err", "先在左上角填一个人的姓名 —— 照片要挂在一个名字上。"); return; }
  if (S.busy) return;

  S.busy = true;
  renderPhotos();
  let ok = 0;
  try {
    for (let i = 0; i < list.length; i++){
      const f = list[i];
      setMsg("info", "正在处理第 " + (i + 1) + "/" + list.length + " 张："
                     + (f.name || ""));
      let buf;
      try { buf = await f.arrayBuffer(); }
      catch (e){ setMsg("err", "读不了「" + (f.name || "") + "」："
                               + ((e && e.message) || e)); continue; }
      const r = await upload("/api/photo", buf, f.name);
      if (!r.ok || r.data.status !== "ok"){
        setMsg("err", r.data.error || r.data.reason || "这张照片用不了。");
        continue;
      }
      S.photos.push({
        photo_id: r.data.photo_id,
        source: r.data.source || f.name || "",
        width: r.data.width, height: r.data.height,
        faces: r.data.faces || [],
        url: makeUrl(f),
        picked: new Set(),
      });
      ok++;
    }
  } finally {
    S.busy = false;
    renderPhotos();
  }
  if (ok) setMsg("ok", "加进来 " + ok + " 张。点框选中要录入的那张脸。");
}

function clearPhotos(){
  /* 对象 URL 是**要还的**：一张 4000x3000 的图在浏览器里是几十 MB，
     不 revoke 就一直留在内存里（这个程序会被人连着传好几张） */
  for (const ph of S.photos) dropUrl(ph.url);
  S.photos = [];
  renderPhotos();
  setMsg("", "");
}

async function enrollFaces(){
  const name = who();
  const sel = pickedFaces();
  if (!name){ setMsg("err", "先填姓名。"); return; }
  if (!sel.length){ setMsg("err", "一张脸都没选。"); return; }
  setMsg("info", "正在算人脸特征并入库…");
  const r = await post("/api/face/enroll", {name: name, selections: sel});
  if (!r.ok || r.data.status !== "ok"){
    setMsg("err", r.data.error || r.data.reason || "录入失败。");
    return;
  }
  const d = r.data;
  /* ★ 这里原来还有「，样本之间最低相似度 0.87」。砍掉的是那个数字，
     留下的是「几个样本」—— 后者才回答"这次录得够不够"。
     ⚠️ 这个数字有个具体的问题：人脸这条路**恒为 1 个 take**（一次上传
     就算一遍，见 enroll.py 那条"一遍 = 一个文件"），而一致性要有两个以上
     样本才谈得上 —— 所以它打出来的时候用户也没有第二个数可以比。 */
  setMsg("ok", "已录入 " + d.name + " 的人脸："
               + (d.takes || []).length + " 个样本。");
  clearPhotos();
  await refresh();
}

/* ══════════════════════════════════════════════════════════
   音频：上传 → 列段 → 点选 → 入库
   ══════════════════════════════════════════════════════════ */
function renderAudio(){
  const el = $("alist");
  if (!el) return;
  el.innerHTML = S.uploads.map((u) => {
    const segs = u.segments || [];
    const rows = segs.map((s) => {
      const on = u.picked.has(s.index);
      const body = s.text
        ? esc(s.text)
        : '<span class="why">' + esc(s.note || "（这一段没转写出文字）") + "</span>";
      const why = !s.ok
        ? '<br><span class="why">' + esc(s.reason || "这一段用不了") + "</span>"
        : "";
      return '<label class="seg' + (on ? " on" : "") + (s.ok ? "" : " off")
           + '"><input type="checkbox"' + (on ? " checked" : "")
           + (s.ok ? "" : " disabled")
           + ' data-upload="' + esc(u.upload_id) + '" data-idx="' + s.index + '">'
           + '<span class="st">' + body + why + "</span>"
           + '<span class="sm">' + fmt(s.speech_seconds) + "s · "
           + Math.round((Number(s.speech_ratio) || 0) * 100) + "%</span></label>";
    }).join("");
    const n_ok = segs.filter((s) => s.ok).length;
    return '<div class="up"><div class="uh"><span class="un">' + esc(u.file)
         + '</span><span class="um">切出 ' + u.n_segments + " 段 · 可选 "
         + n_ok + " 段" + (u.truncated ? "（只列了前 " + segs.length + " 段）" : "")
         + "</span></div>" + rows + "</div>";
  }).join("");

  const p = plan();
  $("au-note").textContent = S.uploads.length
    ? S.uploads.length + " 个文件 · 选中 " + p.segs + " 段" : "";
  $("au-go").disabled = !p.segs || S.busy;
  renderPlan(p);
}

/* 「会录成几遍」—— 见文件头那一节。这是**界面必须回答的问题**：
   用户点了一个文件里的 3 段，他不该以为那是 3 遍。 */
function plan(){
  const files = [];
  let segs = 0;
  for (const u of S.uploads){
    if (!u.picked.size) continue;
    files.push(u.file);
    segs += u.picked.size;
  }
  return {files: files.length, segs: segs, names: files};
}

function renderPlan(p){
  const el = $("plan");
  if (!el) return;
  p = p || plan();
  if (!p.segs){
    el.className = "plan";
    el.innerHTML = "还没选段。上传音频后，上面会把每一段的转写文字和净语音"
                 + "秒数都列出来，点一下要用的那几段。";
    return;
  }
  if (p.files === 1){
    el.className = "plan low";
    el.innerHTML = "选了 <b>" + p.segs + "</b> 段，来自 <b>1</b> 个文件 → "
                 + "会录成 <b>1 遍</b>：同一场录音里的几段不能互相印证，"
                 + "所以这条声纹会被标成<b>低置信度</b>。<br>"
                 + "想让它有把握，再从别的场次传 1–2 个文件。";
    return;
  }
  el.className = "plan";
  el.innerHTML = "选了 <b>" + p.segs + "</b> 段，来自 <b>" + p.files
               + "</b> 个文件 → 会录成 <b>" + p.files + " 遍</b>："
               + "这几个文件之间会互相比对，差得太多就不入库。";
}

function segOf(uid, idx){
  const u = S.uploads.find((x) => x.upload_id === uid);
  if (!u) return null;
  return u.segments.find((s) => s.index === idx) || null;
}

function toggleSeg(uid, idx){
  const u = S.uploads.find((x) => x.upload_id === uid);
  if (!u) return false;
  const s = u.segments.find((x) => x.index === idx);
  if (!s || !s.ok) return false;           // 不合格的段不许勾
  if (u.picked.has(idx)) u.picked.delete(idx); else u.picked.add(idx);
  renderAudio();
  return u.picked.has(idx);
}

async function addAudio(files){
  const list = Array.from(files || []);
  if (!list.length) return;
  if (!who()){ setMsg("err", "先在左上角填一个人的姓名 —— 声纹要挂在一个名字上。"); return; }
  if (S.busy) return;

  S.busy = true;
  renderAudio();
  let ok = 0;
  try {
    for (let i = 0; i < list.length; i++){
      const f = list[i];
      setMsg("info", "正在转写第 " + (i + 1) + "/" + list.length + " 个："
                     + (f.name || "") + "（第一次会加载模型，慢一些）…");
      let buf;
      try { buf = await f.arrayBuffer(); }
      catch (e){ setMsg("err", "读不了「" + (f.name || "") + "」："
                               + ((e && e.message) || e)); continue; }
      const r = await upload("/api/audio", buf, f.name);
      if (!r.ok || r.data.status !== "ok"){
        setMsg("err", r.data.error || r.data.reason || "这个音频用不了。");
        continue;
      }
      S.uploads.push({
        upload_id: r.data.upload_id,
        file: r.data.file || f.name || "",
        model: r.data.model,
        segments: r.data.segments || [],
        n_segments: r.data.n_segments,
        truncated: !!r.data.truncated,
        picked: new Set(),
      });
      ok++;
    }
  } finally {
    S.busy = false;
    renderAudio();
  }
  if (ok) setMsg("ok", "转写好了 " + ok + " 个文件。核对文字，点要用来录声纹的那几段。");
}

function clearAudio(){
  S.uploads = [];
  renderAudio();
  setMsg("", "");
}

async function enrollVoice(){
  const name = who();
  const picks = [];
  for (const u of S.uploads){
    for (const s of u.segments){
      if (u.picked.has(s.index)) picks.push([u.upload_id, s.index]);
    }
  }
  if (!name){ setMsg("err", "先填姓名。"); return; }
  if (!picks.length){ setMsg("err", "一段都没选。"); return; }
  setMsg("info", "正在算声纹并入库…");
  const r = await post("/api/voice/enroll", {name: name, picks: picks});
  if (!r.ok || r.data.status !== "ok"){
    setMsg("err", r.data.error || r.data.reason || "录入失败。");
    return;
  }
  const d = r.data;
  const n = (d.takes || []).length;
  /* ★ 上面那条分支（低置信度）**整句留着** —— 它是"为什么没成 / 后果是什么"，
     正是本轮判据里该留的那一类。下面那条原来跟着「，遍与遍之间最低相似度
     0.87」，那个数字砍掉：用户拿它做不了任何决定，而"几遍"已经在前面了。 */
  setMsg("ok", "已记住 " + d.name + " 的声音：" + n + " 遍"
               + (d.low_confidence
                  ? " · 低置信度（只有 1 遍，没得比对 —— 以后认人的把握会小一些）"
                  : "")
               + "。");
  clearAudio();
  await refresh();
}

/* ══════════════════════════════════════════════════════════
   现场采集：作业 + 轮询
   ══════════════════════════════════════════════════════════ */
const JOB_ZH = {running: "进行中", ok: "完成", error: "失败"};

/* ★ 这一块原来自带一个 `×` 收起按钮 + `S.jobClosed`（「记住被收起的是
   **哪一个作业**」）。它和折叠契约做的是同一件事，而两套并存的后果是
   "收起之后刷新会怎样"没有答案 —— 所以整个换掉了（见 HTML 那边的说明）。

   换过来之后语义**更好**，不只是少了一套机制：
     · 收起状态记在 `localStorage`（折叠契约自己那套）→ **F5 之后仍然是收起的**
     · 而**新作业开始时会显式展开**（下面 `isNewRun` 那一步）→
       不会出现"下一个作业悄悄跑在一个收起的板子里、用户什么都没看见"
       （这恰恰是原来那套 `jobClosed` 最难覆盖的一种情形：
        它只记得"哪一次被关过"，而新作业的 `started_at` 不同、就重新显示了，
        但用户把窗口关掉再打开，`S` 是全新的 —— 那时它会**重新弹出来**） */
let JOB_SEEN_AT = null;

function renderJob(job){
  const box = $("jobbox");
  if (!box) return;
  if (!job){ box.hidden = true; box.innerHTML = ""; JOB_SEEN_AT = null; return; }

  const isNewRun = JOB_SEEN_AT !== job.started_at;
  JOB_SEEN_AT = job.started_at;

  const prog = job.progress || [];
  box.hidden = false;
  /* ★ 标题那一行**只剩标题**：`×` 删了，收起交给折叠契约的 `::after`
     （它在 `.vhead` 这个 flex 行的末尾）。两个收起键并排会让人不知道
     按哪个 —— 而它们的行为还不一样（一个记住、一个不记）。 */
  box.innerHTML =
    '<div class="vhead"><span class="vtitle">' + esc(job.label || "现场采集")
    + " · " + esc(JOB_ZH[job.state] || job.state) + "</span></div>"
    + (job.name ? '<div class="vobj">对象 <b>' + esc(job.name) + "</b></div>" : "")
    + (prog.length
       ? '<div class="vline">' + prog.map((l) => "<div>" + esc(l) + "</div>").join("")
         + "</div>"
       : "")
    + (job.message
       ? '<div class="vmsg ' + (job.state === "error" ? "bad"
                                : job.state === "ok" ? "good" : "") + '">'
         + esc(job.message) + "</div>"
       : "");
  /* 内容是新写的 → 折叠要**重新接一次线**（新的 `.vhead` 身上没有
     `data-fold-wired`，不重跑就等于这块点不动）。`initFolds()` 可以重复
     调用：监听器只绑一次，状态每次按记录重放。 */
  initFolds();
  /* ★ 新作业 → 一定展开。折叠状态是**页面级偏好**（上次收起来过就一直记着），
     不压过它的话，下一个作业会在一个收起的板子里悄悄跑完。 */
  if (isNewRun) foldSet("jobbox", false);
}

async function startLive(which){
  const name = who();
  if (!name){ setMsg("err", "先填姓名 —— 录脸和录声纹都要知道记在谁名下。"); return; }
  const path = which === "face" ? "/api/live/face" : "/api/live/voice";
  /* ★ 原来这里写的是「请准备念三遍（终端窗口里也有提示）…」—— **那是假的**：
     那个终端打的是同一批**不含句子**的日志行，提示不在别处。它比没有提示
     更糟，因为它让用户以为提示在另一个窗口里，于是不会来找。
     现在句子出现在「现场采集」那块（见 renderSay），这里只说做完这一步。
     ⚠️ 句子的出现时机是**下一次轮询**（≤2 秒后作业快照里就有它了），
     不是这一句 setMsg 之后立刻 —— 所以这里说的是"要念的那句话在下方"，
     不是"已经给你了"。 */
  setMsg("info", which === "face"
    ? "正在启动摄像头，请正对镜头…"
    : "开始录声纹 —— 要念的那句话在下方「现场采集」里。");
  const r = await post(path, {name: name});
  if (!r.ok || r.data.status !== "ok"){
    setMsg("err", r.data.error || "起不来。");
    return;
  }
  /* 起点那次 renderJob 里会走 `isNewRun` → 展开（不用在这儿再清一遍状态：
     那个"上一个作业被收起来过"的痕迹在 JOB_SEEN_AT 变了之后自然失效） */
  renderJob(r.data.job);
  /* ★★ 这里**必须**跟着画一次句子，不能只等下一次轮询。
     理由是一个真会踩到的时序问题：`enroll.web_prompt()` 在服务端"打印句子 →
     睡 2 秒 → 才开始录音"，这 2 秒是给用户读到那句话的反应时间。而轮询是
     2 秒一轮 —— 要是句子只由轮询画出来，**它出现的那一刻最晚正好赶上开录**，
     那 2 秒的余量等于不存在，用户会丢掉前半句，然后被
     「净语音 ≥ 1.5 秒」那条闸门判成"没采到"。
     （上一版句子常驻，所以这个问题不存在；句子改成作业驱动之后是**新引入的**，
     这一行就是补它的。） */
  renderSay(r.data.job);
  setMsg("info", "作业已开始，进度在右下角。");
}

/* ══════════════════════════════════════════════════════════
   轮询 / 初始化
   ══════════════════════════════════════════════════════════ */
async function refresh(){
  const r = await api("/api/state");
  if (!r.ok) return;
  const d = r.data;
  if (d.models){ S.models = d.models; renderModels(); }
  if (Array.isArray(d.people)) S.people = d.people;
  if (d.roles && Object.keys(d.roles).length){ S.roles = d.roles; renderRoles(); }
  S.port = d.port || S.port;
  const pe = $("port");
  if (pe) pe.textContent = S.port ? "127.0.0.1:" + S.port : "";
  renderPeople();
  /* ★ 先把这两个字段抄进 S，再画任何东西 —— `renderSay` 读的是 S 里那份。 */
  S.say = d.enroll_sentence || "";
  S.takes = d.enroll_takes || 0;
  renderJob(d.jobs);
  refreshSummary();
  /* ★ 传的是**同一个作业快照**：`renderJob` 拿它画进度板，`renderSay` 拿它
     判断"要不要显示要念的句子"。两处都读 `d.jobs`，所以"板上显示录声纹在跑"
     和"句子出现了"必然同时发生 —— 各读一份别的状态就有机会对不上。 */
  renderSay(d.jobs);
}

/* ══ 「念这一句」 ══
 *
 * ★ 在这之前，**这句话从来没进过浏览器**：`ENROLL_SENTENCE`
 *   （src/audio/enroll.py）唯一的出口是 `enroll()` 的 `prompt` 回调，
 *   而这个页面的调用点没传 —— `prompt=None` 的语义是**既不提示也不等**。
 *   页面上的提示只有那句（假的）「终端窗口里也有提示」。
 *   用户原话：「录声纹我要说什么我也不知道啊」。
 *
 * ★ 句子与遍数**由 /api/state 下发**，页面里不写死。遍数尤其：原来
 *   「三遍」硬编码在三个地方（本页、enroll_app.py 的收尾文案、
 *   app.py 的收尾文案），`enroll_takes` 一改就三处一起说假话。
 *
 * ★★ 判据本轮从「有句子就显示」改成「**录声纹的作业正在跑**才显示」。
 *   用户原话：「包括那个录入声纹那句话，最好是我点了要录入的时候再展示」。
 *
 *   ⚠️ 为什么判据是**作业状态**、不是"用户点过了"这个前端标志：标志有两个
 *      会骗人的情形 —— 请求其实失败了（409 / 麦克风被独占）却照样显示一句
 *      没人念的话；以及按一下 F5 句子就没了（标志活在内存里）。
 *      作业状态是服务端给的，这两个情形它都答得对：作业起不来就没有作业，
 *      刷新之后作业还在跑就还在显示。
 *
 *   ★ 这**不是**在抄 `page.py` 的 `renderVoiceJob`：那边是另一个进程、另一套
 *     作业快照（`voice_job`），这里是 `d.jobs`。两边的 `kind` 都由
 *     `JobSlot.start(kind=...)` 存进快照，所以"是不是录声纹"这件事两边
 *     用的是同一个判据名。
 *
 *   ⚠️ `kind` 不能用 `label`（「录入声纹」那串中文）代替：label 是**给人看的**，
 *      改一次措辞这条判断就**静默失效**，而它失效的样子（"句子不出现"）
 *      和"这次不用念"长得一模一样。 */
function renderSay(job){
  const box = $("say");
  if (!box) return;
  /* 三个条件缺一不可：
       · 服务端给了句子（老后端没这个字段 → 不显示空框）
       · 作业在跑（不是"跑完了"、也不是"报错了" —— 那时候已经不用念了）
       · 而且**这个作业是录声纹**（采脸不用念句子） */
  const running = !!(job && job.kind === "voice"
                     && (job.state || "running") === "running");
  if (!S.say || !running){ box.hidden = true; return; }
  box.hidden = false;
  $("say-head").textContent = S.takes ? `念这一句 · 共 ${S.takes} 遍` : "念这一句";
  $("say-text").textContent = S.say;
}

/* ★ 轮询**只更新只读的那一行摘要**（`#pf-info`），绝不碰表单里的输入框。
   `fillProfile()` 是"把服务端那一份铺到表单上"，每 2 秒调一次的话，
   用户正打到一半的国籍、选好的生日会被**悄悄打回上一次保存的值** ——
   而他盯着的是输入框，看到的是自己的字还在打、过一会儿又变回去了。
   这类 bug 没有任何测试会报红：服务端数据一直是对的。

   `list_people()` 返回的就是完整档案，所以这里不必再发一个请求。 */
function refreshSummary(){
  const name = who();
  const p = name ? S.people.find((x) => x.name === name) : null;
  const info = $("pf-info");
  if (info) info.innerHTML = p ? pfInfo(p) : "";
  const note = $("pf-note");
  if (note) note.textContent = p ? "已有档案" : "新建";
}

function onDrop(zone, input, handler){
  zone.addEventListener("dragover", (e) => {
    if (e && e.preventDefault) e.preventDefault();
    zone.classList.add("hot");
  });
  zone.addEventListener("dragleave", () => zone.classList.remove("hot"));
  zone.addEventListener("drop", (e) => {
    if (e && e.preventDefault) e.preventDefault();
    zone.classList.remove("hot");
    handler(e && e.dataTransfer ? e.dataTransfer.files : null);
  });
  zone.addEventListener("click", () => input.click());
  input.addEventListener("change", () => {
    handler(input.files);
    input.value = "";        // 同一个文件连传两次也要触发 change
  });
}

function init(){
  const wi = $("who-input");
  wi.addEventListener("change", switchWho);
  $("people").addEventListener("click", (e) => {
    const b = e.target && e.target.closest ? e.target.closest(".pchip") : null;
    if (!b) return;
    wi.value = b.dataset ? (b.dataset.name || "") : "";
    switchWho();
  });

  $("pf-save").addEventListener("click", saveProfile);
  $("pf-clear").addEventListener("click", () => { fillProfile(null); });

  onDrop($("drop"), $("file"), addPhotos);
  $("ph-clear").addEventListener("click", clearPhotos);
  $("ph-go").addEventListener("click", enrollFaces);
  $("plist").addEventListener("click", (e) => {
    const b = e.target && e.target.closest ? e.target.closest(".fbox") : null;
    if (!b || !b.dataset) return;
    toggleFace(b.dataset.photo, parseInt(b.dataset.idx, 10));
  });

  onDrop($("adrop"), $("afile"), addAudio);
  $("au-clear").addEventListener("click", clearAudio);
  $("au-go").addEventListener("click", enrollVoice);
  $("alist").addEventListener("change", (e) => {
    const t = e.target;
    if (!t || !t.dataset || t.dataset.upload === undefined) return;
    toggleSeg(t.dataset.upload, parseInt(t.dataset.idx, 10));
  });

  $("models").addEventListener("click", (e) => {
    const b = e.target && e.target.closest ? e.target.closest(".mretry") : null;
    if (b) warmup();
  });

  $("lv-face").addEventListener("click", () => startLive("face"));
  $("lv-voice").addEventListener("click", () => startLive("voice"));

  initFolds();   // 折叠栏：只认 HTML 上的 data-fold，与有没有数据无关
  renderModels();
  renderPeople();
  renderRoles();
  renderPhotos();
  renderAudio();
  renderJob(null);
  refresh();
  /* 模型冷启动要好几秒。页面一打开就让它去预热，而不是等用户第一次
     拖照片的时候才现加载 —— 那样第一次上传会卡在一个没有反馈的等待里 */
  warmup();
  setInterval(refresh, 2000);
}

if (document.readyState === "loading"){
  document.addEventListener("DOMContentLoaded", init);
} else {
  init();
}
</script>
</body>
</html>
"""
)


def render_page() -> str:
    return PAGE
