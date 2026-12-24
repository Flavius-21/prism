"""页面覆盖层的**真执行**测试 —— 把内联 JS 放进 node 跑，不是字符串匹配

## 为什么非要有这个脚本

`test_web.py` 对页面做的是**字符串匹配**：某个函数名在不在、某个色值有没有
出现。它能验"代码里写了什么"，验不了"跑起来会怎样"。

2026-09-13 就栽在这上面：`drawDetections` 里少了 `el.id = key`，后果是
**每帧新建一个框、又在同一帧把它删掉**，屏幕上永远没有框 ——
而 test_web.py 那 100 多项断言**全绿**。用户看到的是「实时图像上没有头框，
也没有信息」，测试看到的是一切正常。

这个 bug 只有执行 JS 才暴露。于是有了这个脚本：
DOM 桩（`_domstub.js`）+ page.py 里的内联脚本 + 断言，一起交给 node 跑。
数据用**后端真实吐出来的那一帧**（见下面 DETECTION）。
"""

import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _console  # noqa: F401  Windows 控制台 UTF-8

HERE = Path(__file__).resolve().parent
STUB = HERE / "_domstub.js"
TMP = HERE / "_page_overlay_check.js"

#: 桩的配置。**id 与折叠块都从真页面里摘**（见 main()），不手写一份 ——
#: 手写的副本在页面上删掉一个 `data-fold` 之后照样是绿的，加一个 id 又会
#: 让桩里查不到那个元素（症状是脚本在别处 `TypeError`，看不出和页面有关）。
CFG_JS = "globalThis.__STUB_CONFIG = {ids: __IDS__, folds: __FOLDS__};\n"

_results = []


def check(name, cond, detail=""):
    _results.append(bool(cond))
    print(f"  {'✓' if cond else '✗'} {name}")
    if not cond and detail:
        print(f"      {detail}")


# 断言部分：跟着页面脚本一起喂给 node。用真实那一帧的字段。
ASSERTIONS = r"""
(async () => {
  const out = [];
  const ok = (n, c, d) => out.push((c ? "OK " : "FAIL ") + n + (c ? "" : " :: " + (d || "")));

  await loadProfiles();          // PROFILES 里要有测试员，第二行才拼得出来

  // 这一帧的形状 = **后端 `people` 里的一条**（`vision._publish()`）：
  // 位置在 `head`（归一化 [x,y,w,h]），身份/风险/动作各一份，没有分数。
  const det = {"head":[0.3989,0.2286,0.1973,0.4413],"body_id":7,"name":"测试员",
               "person_id":1,"role":"creator","role_desc":"创生人",
               "fuzzy":false,"candidate":"测试员","face":true,"act":null};

  // ── 1. 画一帧 ──
  drawDetections([det]);
  const n1 = overlay.children.length;
  ok("画一帧后画面上有 1 个框", n1 === 1,
     "实际 " + n1 + " 个 —— 若为 0，说明框被建出来又在同一帧删掉了"
     + "（清理循环读 el.id 读不到，见 drawDetections）");

  const box = overlay.children[0];
  if (!box) { report(out); return; }

  /* ★ DOM key 是 `"p" + body_id`（C 段，2026-09-14）—— 不是前端自己编的编号。
     这一条钉的是**key 的来源**："这个人还是不是这个人"由服务端的身体轨迹
     说了算，元素复用也就跟着它走。显示编号是渲染层另外发的（下面两条验
     它稳不稳），拿它当 key 等于让渲染层偷偷接管身份判断 —— 哪天两套编号
     的回收规则不一样（显示编号按 TTL 回收复用，body_id 不复用），
     同一个 DOM 元素就会被安到另一个人身上。 */
  ok("★ DOM key 用 body_id（`p7`），不是显示编号",
     box.id === "p7", "实际 id=" + box.id);

  ok("框的颜色 = 创生人的黄 #ffd166", box.style.color === "#ffd166",
     "实际 " + box.style.color);
  ok("框用归一化坐标定位（left 是百分比）",
     String(box.style.left).endsWith("%") && String(box.style.width).endsWith("%"),
     "left=" + box.style.left + " width=" + box.style.width);

  const tagHtml = box.querySelector(".tag").innerHTML;
  ok("标签第一行是名字", tagHtml.indexOf("测试员") >= 0, tagHtml);
  ok("标签第二行有角色「创生人」", tagHtml.indexOf("创生人") >= 0,
     "这一行就是用户要的「头部附近的基础信息」：" + tagHtml);
  ok("第二行用 .sub 样式（比名字小一号）", tagHtml.indexOf('class="sub"') >= 0);
  ok("第二行拼进了国籍", tagHtml.indexOf("中国") >= 0, tagHtml);
  ok("第二行拼进了年龄", tagHtml.indexOf("36岁") >= 0, tagHtml);
  ok("第二行拼进了身份", tagHtml.indexOf("工程师") >= 0, tagHtml);

  // ── 2. 同一帧画第二次：必须复用，不能越堆越多 ──
  drawDetections([det]);
  const n2 = overlay.children.length;
  ok("再画一帧仍然是 1 个框（复用了同一个元素）", n2 === 1,
     "实际 " + n2 + " 个 —— 元素没被复用就会越堆越多");
  ok("复用的确实是同一个元素（不是删了重建）", overlay.children[0] === box,
     "元素身份变了说明每帧都在重建，框就会闪");

  // ── 3. 标签贴画面顶端时要翻到下方 ──
  // ★ 位置改在 `head` 那一格（原来散在 y 上）
  drawDetections([Object.assign({}, det, {head: [0.3989, 0.01, 0.1973, 0.4413]})]);
  const topBox = overlay.children[0];
  ok("框贴顶时标签翻到下方（tag-below）",
     !!topBox && topBox.classList.contains("tag-below"),
     "不翻的话人一站起来名字就被裁掉，而这恰恰是最常见的情况");

  drawDetections([Object.assign({}, det, {head: [0.3989, 0.5, 0.1973, 0.4413]})]);
  ok("框在画面中间时标签回到上方",
     !overlay.children[0].classList.contains("tag-below"));

  // ── 4. 陌生人：白框、没有第二行 ──
  const unknown = {"head":[0.1,0.3,0.2,0.3],"body_id":8,"name":null,
                   "person_id":null,"role":null,"role_desc":"",
                   "fuzzy":false,"candidate":null,"face":true,"act":null};
  drawDetections([unknown]);
  const ub = overlay.children[0];
  ok("陌生人用白框", !!ub && ub.style.color === "#ffffff",
     "实际 " + (ub && ub.style.color));
  ok("陌生人标签写 UNKNOWN #编号",
     !!ub && ub.querySelector(".tag").innerHTML.indexOf("UNKNOWN") >= 0);
  ok("陌生人**没有**第二行档案信息",
     !!ub && ub.querySelector(".tag").innerHTML.indexOf('class="sub"') < 0);

  /* ★ 显示编号是前端另发的一套（body_id 单调增长，直接上屏会出现
     "UNKNOWN #247"）。两条一起看才是完整的一句话：
     同一个人帧间**不换号**，不同的人**不重号**。 */
  const num1 = (ub.querySelector(".tag").innerHTML.match(/#(\d+)/) || [])[1];
  drawDetections([unknown]);
  const num2 = (overlay.children[0].querySelector(".tag").innerHTML
                  .match(/#(\d+)/) || [])[1];
  drawDetections([Object.assign({}, unknown, {body_id: 9})]);
  const num3 = (overlay.children[0].querySelector(".tag").innerHTML
                  .match(/#(\d+)/) || [])[1];
  ok("★ 同一个 body_id 帧间保持同一个显示编号",
     !!num1 && num1 === num2, "第一帧 #" + num1 + " / 第二帧 #" + num2);
  ok("★ 另一个 body_id 拿到另一个编号（不是所有人都叫 #1）",
     !!num3 && num3 !== num1, "#" + num1 + " vs #" + num3);

  // ── 4b. 没有头框的人：这一帧不画，也不留残影 ──
  // `pose.head_box()` 的第三级（连肩都取不到）会给 None。后端照发条目
  // ——它是"画面里有这个人"的真相——但前端**没有位置可画**，
  // 编一个位置出来比不画更糟（框会在别人脸上）。
  drawDetections([Object.assign({}, unknown, {body_id: 8, head: null})]);
  ok("★ head 为 null → 这一帧没有框（不编一个位置出来）",
     overlay.children.length === 0,
     "实际还剩 " + overlay.children.length + " 个");
  drawDetections([unknown]);
  ok("  └ 而且下一帧头框回来时框也跟着回来（不是永久拉黑）",
     overlay.children.length === 1);

  /* ★ 编号**回收后再发出去**（FREE 那个栈）—— 只删不放的话 nextShown 只涨
     不落，屏幕上迟早出现 "UNKNOWN #247"，而"另发一套显示编号"本来就是为了
     躲开这件事，回收没做好等于没解决。
     TTL 是 3 秒，这里把钟往前拨（`Date.now` 是 JS 的全局函数，直接换掉）。 */
  const realNow = Date.now;
  let fake = realNow();
  Date.now = () => fake;
  const numOf = () => (overlay.children[0].querySelector(".tag").innerHTML
                         .match(/#(\d+)/) || [])[1];
  drawDetections([Object.assign({}, unknown, {body_id: 100})]);
  const nA = numOf();
  fake += 4000;                     // 超过 SHOWN_TTL：100 号在这一帧末被回收
  drawDetections([Object.assign({}, unknown, {body_id: 200})]);
  drawDetections([Object.assign({}, unknown, {body_id: 300})]);
  const nC = numOf();
  Date.now = realNow;
  ok("★ 老编号走了之后还回池子，新来的人捡它（不会一路涨到 #247）",
     !!nA && nC === nA,
     "100 号当时是 #" + nA + "，而它走之后来的 300 号拿到 #" + nC);

  // ── 5. 人走了要把框收掉，不能僵在画面上 ──
  drawDetections([]);
  ok("这一帧没人时框被清掉（不留残影）", overlay.children.length === 0,
     "实际还剩 " + overlay.children.length + " 个");

  /* ── 5b. 两个人在场时各画各的 ──
     看起来像废话，但它是上面那条清理循环的**反面对照**：清理按 `el.id`
     整体比对，写错成 `parseInt(el.id)`（NaN）或者 `slice(1)` 之类，
     表现就是"一帧里只剩最后一个框/一个框都不剩"，而单人那几条照样全绿。 */
  drawDetections([det, Object.assign({}, unknown, {body_id: 9})]);
  ok("★ 同帧两个人 → 两个框（清理不会把别人一起收掉）",
     overlay.children.length === 2,
     "实际 " + overlay.children.length + " 个");
  drawDetections([]);

  // ══ 6. 听觉面板（2026-09-14）══
  // 这几条和框那几条是同一个理由：字符串匹配验得了"函数名在不在"，
  // 验不了"拿真数据跑一遍渲染出来是什么"。听觉面板里全是嵌套三元表达式，
  // 错一个括号就是**整块空白**，而 Python 那侧 160 多条断言照样全绿
  const HEAR = {
    running: true, uptime: 30.0,
    microphone: {state: "live", device_name: "麦克风 (USB Audio)", device_index: 2},
    wake_words: ["你好"], model_loaded: true,
    voiceprint_model: "wespeaker-resnet34-waveform.onnx",
    registered: 1,
    stats: {segments: 7, commands: 2, wake_near_miss: 1, unknown_events: 0,
            skipped_short: 3, no_identity: 1, unidentified: 0, dropped_segments: 0},
    last: {at: Date.now() / 1000 - 5, seconds: 2.4, speech_seconds: 1.8,
           text: "你好", speaker: "测试员", score: 0.71, status: "match",
           wake: true, note: ""},
    frame_ms: {p50: 1.2, p95: 3.4, max: 5.6},
    thresholds_placeholder: "声纹阈值还是占位符，必须跑 diag_voiceprint.py",
  };

  renderHearing({hearing: HEAR, voice_job: null});
  const hh = $("hearing").innerHTML;
  ok("听觉面板显示麦克风设备名",
     hh.indexOf("USB Audio") >= 0, hh.slice(0, 200));
  ok("听觉面板显示唤醒词", hh.indexOf("你好") >= 0);
  ok("听觉面板显示已录声纹人数", hh.indexOf("1 人") >= 0);
  ok("听觉面板显示段数与唤醒次数",
     hh.indexOf("7 段") >= 0 && hh.indexOf("2 次唤醒") >= 0, hh.slice(0, 300));
  ok("听觉面板显示 near-miss 计数",
     hh.indexOf("NEAR MISS") >= 0 && hh.indexOf('>1<') >= 0);
  ok("听觉面板显示丢弃的段数（太短 3 + 没听出是谁 1）",
     hh.indexOf(">4<") >= 0, hh.slice(0, 300));
  ok("最近一句带说话人", hh.indexOf("测试员") >= 0);
  ok("最近一句带转出来的文字", hh.indexOf(">你好<") >= 0, hh.slice(0, 300));
  ok("唤醒过的那句标「已唤醒」", hh.indexOf("已唤醒") >= 0);
  ok("听觉在跑时显示 RUNNING", hh.indexOf("RUNNING") >= 0);
  /* ★ 判据本轮**反转**：这条占位符警告**从面板上撤掉了**。
     原来的名字是「阈值占位符的警告排在 MIC 之前」，理由是"警告放到可滚动
     区域末尾等于没放"。现在整个撤掉，因为**它的读者换人了** ——
     它读起来是「声纹阈值 0.5 是占位符，跑 diag_voiceprint.py 标定」，
     那是写给**改它的人**的，而看侧栏的是**用它的人**。用户原话：
     「你把阈值调成了多少多少那种对使用没帮助的」。
     ★ 它**没有消失**：新的家在 `main.py::_print_hearing_runtime()`
        （`/voice` 的输出），那条断言在 `scripts/test_web.py` 里。
        "撤 UI 上的东西时必须确认它在**新家**真的出现过，否则就是删掉了"
        —— 本轮差点就这么干（见那条断言旁边的说明）。
     ★ 配一条非空探针：只验"没有占位符"的话，面板整个没渲染出来时它照样绿。 */
  ok("★ 阈值占位符那串内部数字**不在**面板上了（读者换成 /voice）",
     hh.indexOf("占位符") < 0 && hh.indexOf("diag_voiceprint") < 0, hh.slice(0, 300));
  ok("   └ 上面那条是「有内容」的那种没有，不是整块空白",
     hh.indexOf("麦克风") >= 0 && hh.indexOf("ENROLLED") >= 0, hh.slice(0, 300));

  // 一个人都没录声纹 —— 这时喊它不会有任何反应，必须直说
  renderHearing({hearing: Object.assign({}, HEAR, {registered: 0}),
                 voice_job: null});
  ok("一个人都没录声纹时，面板直说「谁说话都唤不醒它」",
     $("hearing").innerHTML.indexOf("唤不醒") >= 0,
     $("hearing").innerHTML.slice(0, 200));

  // 状态拿不到时后端给的是一个空壳（见 app.py 的 except）——
  // 那时**只能报错**，不能显示成一个"看起来在跑"的面板
  renderHearing({hearing: {running: false, error: "RuntimeError: boom"},
                 voice_job: null});
  const eh = $("hearing").innerHTML;
  ok("听觉状态拿不到时显示 ERROR", eh.indexOf("ERROR") >= 0, eh.slice(0, 200));
  ok("拿不到状态时把录声纹/试音按钮禁掉（点了没反应最糟）",
     $("vrec").disabled === true && $("vtest").disabled === true);
  renderHearing({hearing: Object.assign({}, HEAR, {running: false}),
                 voice_job: null});
  ok("听觉停掉时按钮也禁掉", $("vrec").disabled === true);
  renderHearing({hearing: HEAR, voice_job: null});
  ok("听觉在跑时按钮可用", $("vrec").disabled === false);

  // ══ 7. 声纹作业进度板 ══
  renderVoiceJob(null);
  ok("没有作业时进度板隐藏", $("vjob").hidden === true);
  ok("没有作业时进度板是空的（不留上次的残影）", $("vjob").innerHTML === "");

  const job = {kind: "enroll", label: "录入声纹", name: "测试员",
               state: "running", progress: ["第 1 遍：请说话…"], message: "",
               started_at: 100.0, finished_at: null};
  renderVoiceJob(job);
  const jh = $("vjob").innerHTML;
  ok("有作业时进度板出现", $("vjob").hidden === false);
  ok("进度板写清了在录谁", jh.indexOf("测试员") >= 0, jh.slice(0, 200));
  ok("进度板显示进度行", jh.indexOf("第 1 遍") >= 0);

  $("vjob").dispatch("click", {target: __makeEl("button")});
  ok("点进度板空白处不会把它关掉", $("vjob").hidden === false);

  const xBtn = __makeEl("button"); xBtn.className = "vx";
  $("vjob").dispatch("click", {target: xBtn});
  ok("点 × 能关掉进度板", $("vjob").hidden === true);

  // ★ 作业还在跑，所以下一轮 /api/state 一到就会**重新渲染**它。
  //   不记住"哪个作业被关过"的话，它自己会长回来 —— 看起来就是关不掉
  renderVoiceJob(job);
  ok("关掉之后下一轮状态不会把它画回来（否则看起来像关不掉）",
     $("vjob").hidden === true);
  renderVoiceJob(Object.assign({}, job, {started_at: 200.0}));
  ok("换了一个新作业它会正常出现（关闭只对那一个作业生效）",
     $("vjob").hidden === false);

  renderVoiceJob({kind: "test", label: "试音", name: null, state: "ok",
                  progress: [], message: "判定：本人",
                  result: {name: "测试员", score: 0.72, spoken: "你好机器",
                           matches: [{name: "测试员", score: 0.72},
                                     {name: "邻居", score: 0.31}]},
                  started_at: 300.0, finished_at: 310.0});
  const th = $("vjob").innerHTML;
  /* ★ 判据本轮**反转**：分数砍了，候选名字留着。
     理由是"这句话说给谁听"：用户不知道 0.72 和 0.31 拿干什么用
     （"最像的是他"这个结论由**顺序**和 `message` 里的判定一起说清楚了），
     而一屏数字会盖住"录完了没有"这件事。名字有用 —— 它回答"它认成谁了"。
     ★ 配一条**非空探针**：只验"没有 0.72"的话，`renderVoiceJob` 整个
     不输出结果那一行时它照样绿（本项目栽过三次的坑）。 */
  ok("试音结果列出每个候选（名字留着）",
     th.indexOf("测试员") >= 0 && th.indexOf("邻居") >= 0, th.slice(0, 300));
  ok("   └ 而**分数不显示**（用户不知道拿它干什么）",
     th.indexOf("0.72") < 0 && th.indexOf("0.31") < 0, th.slice(0, 300));
  ok("   └ 上面那条是「有内容」的那种没有，不是整块空白",
     th.indexOf("vres") >= 0 && th.indexOf("判定") >= 0, th.slice(0, 300));
  ok("试音结果的评价是「判定：…」", th.indexOf("判定") >= 0);
  ok("   └ 而试音这一句「听到 …」还留着（它回答我念的话听清了没有）",
     th.indexOf("听到") >= 0 && th.indexOf("你好机器") >= 0, th.slice(0, 300));

  renderVoiceJob({kind: "enroll", label: "录入声纹", name: "甲", state: "error",
                  progress: [], message: "没录上：三遍之间差得太多",
                  result: null, started_at: 400.0, finished_at: 410.0});
  ok("失败时显示「失败」和原因",
     $("vjob").innerHTML.indexOf("失败") >= 0
     && $("vjob").innerHTML.indexOf("没录上") >= 0, $("vjob").innerHTML.slice(0, 200));

  // ── 档案那一行摘要（pfInfo）──
  // ★ 这一条是**门禁**在界面上的可见性：声纹只有 1 遍时，库里
  //   voice_consistency 是 null，而"没测过一致性"和"只录了一遍"在库里
  //   是两件事（所以加了 voice_takes 那一列）。不分开的话这里只显示
  //   「声纹 已录」，看起来和一个录了 3 遍、验过一致性的人一模一样 ——
  //   而低置信度声纹正是"以后每次唤醒都安静地把你拒掉"的那种东西。
  const one = pfInfo({name: "甲", has_voice: true, voice_takes: 1});
  ok("声纹只录 1 遍 → 档案上写着「低置信度」",
     one.indexOf("低置信度") >= 0 && one.indexOf("1 遍") >= 0, one);
  ok("   └ 而且是warn 颜色（不是和正常读数一样的灰）",
     one.indexOf('class="warn"') >= 0, one);

  const three = pfInfo({name: "甲", has_voice: true, voice_takes: 3,
                        voice_consistency: 0.82});
  // ★★ 这一条本轮**反转了**：原来钉的是「不报低置信度，报的是一致性」，
  //   也就是把 `voice_consistency` 那个小数（0.82）打在档案上。
  //   用户这一轮的反馈是「不必要的标注…对使用没帮助的去掉」，而
  //   0.81 和 0.91 对用户是同一个意思 —— 那个数砍了。
  //   ⚠️ 但原来那条断言**想守的东西没丢**：它要区分的是
  //   「3 遍的人」和「1 遍的人（低置信度）」看起来必须不一样。
  //   现在这个区别由**遍数**承载（3 遍 vs 1 遍 · 低置信度），
  //   所以新判据是"报遍数、且不报低置信度、且**再也不许出现那个小数**"。
  //   第三条才是真正新增的牙齿：没有它，把数字加回去这条断言照样绿。
  ok("录了 3 遍 → 报遍数、不报低置信度",
     three.indexOf("低置信度") < 0 && three.indexOf("3") >= 0
     && three.indexOf("遍") >= 0, three);
  ok("  └ 而且那个相似度小数**不在档案上了**（内部数字不给用户看）",
     three.indexOf("0.82") < 0 && three.indexOf("相似度") < 0, three);

  // ★ 边界：**判据是 voice_takes，不是"consistency 是不是 null"**。
  //   2 遍而一致性没测出来（旧库里的老记录就是这样）不该被当成低置信度 ——
  //   那会把一批正常档案全标红，而"标红"这件事一旦有假阳性就没人看了。
  const legacy = pfInfo({name: "甲", has_voice: true, voice_takes: 2,
                         voice_consistency: null});
  ok("2 遍但一致性没测出来（旧库的记录）→ 不算低置信度",
     legacy.indexOf("低置信度") < 0, legacy);

  // 探针：这个函数确实会为别的情况报 warn —— 否则上面那几条
  // "没有低置信度"只是因为 warn 根本没接上
  ok("（探针）没录声纹时它报「未录声纹」",
     pfInfo({name: "甲", has_voice: false}).indexOf("未录声纹") >= 0);

  // ══ 8. 「念这一句」（2026-09-14）══
  // ★ 用户原话（上一轮）：「录声纹我要说什么我也不知道啊」。在那之前那句话
  //   **从来没进过浏览器**：ENROLL_SENTENCE 唯一的出口是 enroll() 的
  //   prompt 回调，而两个网页调用点都没传 —— 不传就是既不提示也不等。
  //
  // ★★ 显隐判据**本轮反转了**（用户：「最好是我点了要录入的时候再展示」）：
  //   上一版是**常驻**，现在是「录声纹作业在跑才显示」。所以这一节验的
  //   从"写了什么"变成"**什么时候写**" —— 下面每一条都带一个作业状态。
  //   反转的理由（写在这里，因为下面那几条断言的名字里还留着旧理由的痕迹）：
  //   「常驻」是为了让用户在按按钮**之前**读到它，代价是没在录的时候
  //   屏幕上也摆着一句让人困惑的话；改成作业驱动之后，按下去它立刻出现、
  //   而且还有约 2 秒才开录（`enroll.WEB_PROMPT_LEAD`），反应时间仍在。
  //   而"按下去之前怎么知道有提示"改由按钮旁边那行 `.vhint` 守
  //   （标记那一半在 FOLD_MARKUP 里验）。
  const VJ_ENROLL_RUN = {kind: "enroll", label: "录入声纹", name: "甲",
                         state: "running", progress: ["第 1/3 遍"],
                         message: "说话…", started_at: 1.0};
  const BASE = {camera: {}, vision: {}, hearing: HEAR, conversation: {},
                home: [], events: [], modules: [], roles: [],
                enroll_sentence: "今天天气不错，我准备出门走走", enroll_takes: 3};
  const st = (extra) => Object.assign({}, BASE, extra);

  renderState(st({voice_job: VJ_ENROLL_RUN}));
  ok("录声纹作业在跑 → 侧栏写出要念的那句话",
     $("vsay-text").textContent.indexOf("今天天气") >= 0, $("vsay-text").textContent);
  ok("   └ 而且不是空框（隐藏 = 用户还是不知道念什么）",
     $("vsay").hidden === false);
  ok("   └ 遍数是真的（不是硬编码的三遍）",
     $("vsay-head").textContent.indexOf("3 遍") >= 0, $("vsay-head").textContent);

  // ★ 这一条就是用户那句话：**没点之前不显示**。
  renderState(st({voice_job: null}));
  ok("★ 没跑作业时整块隐藏（用户「点了要录入的时候再展示」）",
     $("vsay").hidden === true);
  // 作业跑着但**不是录声纹**（试音）—— 试音不要求念固定句子，也不该出现
  renderState(st({voice_job: {kind: "test", label: "试音", name: null,
                              state: "running", progress: [], message: "说话…",
                              started_at: 2.0}}));
  ok("   └ 试音在跑也不显示（那句句子只属于录声纹）",
     $("vsay").hidden === true);
  // 作业**已经结束**——句子跟着消失（它回答的是"现在要念什么"）
  renderState(st({voice_job: Object.assign({}, VJ_ENROLL_RUN,
                                           {state: "ok", result: {takes: 3}})}));
  ok("   └ 作业跑完了也收起来（它回答的是「现在要念什么」）",
     $("vsay").hidden === true);

  renderState(st({voice_job: VJ_ENROLL_RUN, enroll_sentence: ""}));
  ok("服务端没下发句子时整块隐藏（不留一个空框）", $("vsay").hidden === true);
  renderState(st({voice_job: VJ_ENROLL_RUN,
                  enroll_sentence: "换一句", enroll_takes: 2}));
  ok("换了配置页面上跟着换（句子与遍数都不在页面里写死）",
     $("vsay-text").textContent === "换一句"
     && $("vsay-head").textContent.indexOf("2 遍") >= 0,
     $("vsay-head").textContent);

  // ══ 8b. 语音回答：开关 + 回答上线（2026-09-14）══
  // 用户原话：「我问它问题它也不会回答我，文字和语音回答都没有」。
  // 这一节验的三件事**每一件都是用户能看见的**：
  //   ① 模糊的那一行不能再被画成绿色本人 —— 他接下来判断"0.45 够不够松"
  //      全靠这一行，而一行骗人的读数会让那个判断从根上错掉
  //   ② 勾一下复选框要真的 POST 出去（界面显示成功而实际没写进去，
  //      是"设置了但不生效"里最难查的一种）
  //   ③ 回答要出现在 Ask 里，而且**只出现一次** —— /api/state 两秒一轮，
  //      按"有就画"写的话同一句话会被追加几十遍
  //
  // ★ 顺序有讲究：开关那几条要跑在 **dispatch 之前**。
  //   `bindReplySwitch` 在写盘期间会挂一个 4 秒的 `REPLY_PENDING` 窗口
  //   （期间不信服务端的值），而那个窗口要等 fetch 的 promise 落地才关 ——
  //   断言代码是同步的，跑在它前面才看得到"服务端的值说了算"。

  // ① 模糊 ≠ 本人
  const matchRow = heardWho({status: "match", speaker: "测试员", score: 0.71});
  ok("确认本人的那行是绿的（对照组）",
     matchRow.indexOf('<span class="live">测试员</span>') >= 0, matchRow);

  const fuzzyRow = heardWho({status: "fuzzy", speaker: "测试员", score: 0.42});
  ok("模糊那行**不是**绿色本人", fuzzyRow.indexOf('class="live"') < 0, fuzzyRow);
  ok("   └ 而且明写着「模糊带（像但不够像）」",
     fuzzyRow.indexOf("模糊带") >= 0, fuzzyRow);
  ok("   └ 取的是警告色，不是「没问题的颜色」",
     fuzzyRow.indexOf('class="warn"') >= 0, fuzzyRow);
  /* ★ 判据本轮**反转**：名字留着，分数砍了。
     上一轮我在这里写下过理由「用户接下来判断 0.45 够不够松全靠这一行」
     —— **那个理由现在不成立了**：阈值该由 `diag_voiceprint.py` 拿真人录音
     标定，不该靠在侧栏上读两位小数（而且那个数本身就是占位符）。
     用户原话：「你把阈值调成了多少多少那种对使用没帮助的」。
     状态词（本人 / 模糊带 / 陌生人）留着 —— 它回答的才是"这次算不算数"。 */
  ok("   └ 名字还留着（它回答「它以为是谁」）",
     fuzzyRow.indexOf("测试员") >= 0, fuzzyRow);
  ok("   └ 而分数不显示了（用户不知道拿 0.42 干什么）",
     fuzzyRow.indexOf("0.42") < 0, fuzzyRow);
  ok("   └ 它和本人那行**确实长得不一样**（否则读的人分不出过没过闸门）",
     fuzzyRow !== matchRow);

  const unkRow = heardWho({status: "unknown", speaker: "路人", score: 0.18});
  ok("陌生人也不显示成本人",
     unkRow.indexOf('class="live"') < 0 && unkRow.indexOf("陌生人") >= 0, unkRow);
  const shortRow = heardWho({status: "no_identity", speaker: "", score: null});
  ok("段太短（压根没做身份判定）时只说状态，不编一个名字出来",
     shortRow.indexOf("没听出是谁") >= 0 && shortRow.indexOf("测试员") < 0, shortRow);

  // 拿真数据把整块面板跑一遍 —— 单测过了不等于渲染出来对
  // （这一节和上面那几条是同一个理由：嵌套三元表达式错了是**整块空白**）
  renderHearing({hearing: Object.assign({}, HEAR, {
                   last: Object.assign({}, HEAR.last,
                                       {status: "fuzzy", score: 0.42})}),
                 voice_job: null});
  const fh = $("hearing").innerHTML;
  // ★ 判据写死成 `<span class="live">测试员</span>` 而不是 `class="live"` ——
  //   面板里 HEARING RUNNING 那一格本来就带 live，宽判据恒真（恒真的断言
  //   比没有断言更糟：它看起来在守着这件事）
  ok("面板里那一行也带上「模糊带」（不是只有 heardWho 单测里对）",
     fh.indexOf("模糊带") >= 0, fh.slice(0, 300));
  ok("   └ 而且没有被画成 <span class=\"live\">测试员</span>",
     fh.indexOf('<span class="live">测试员</span>') < 0, fh.slice(0, 300));
  renderHearing({hearing: HEAR, voice_job: null});
  ok("（对照）本人那一行在面板里**是**绿的",
     $("hearing").innerHTML.indexOf('<span class="live">测试员</span>') >= 0);

  // ② 开关：值只由服务端给，页面不自己存一份
  /* ★ `vreply-note` 的文案本轮改了：它现在只说**此刻的效果**，
     而且**一个词都不和左边重复**（左边写「念出回答（文字始终都有）」）。
     原来左边写「勾上=念出来，取消=只出文字」、右边写「会出声 / 只出文字」
     —— 同一件事说两遍，还是两套词。
     ⇒ 判据跟着改：右边那格说的是**做/不做那个动作**（跟着念/不出声），
       而不是再描述一遍勾选框的样子。 */
  renderReplySwitch({running: true, voice_reply: false});
  ok("服务端说关着 → 勾取消，右边写「不会出声」",
     $("vreply").checked === false
     && $("vreply-note").textContent === "不会出声",
     $("vreply-note").textContent);
  renderReplySwitch({running: true, voice_reply: true});
  ok("服务端说开着 → 勾上，右边写「会跟着念」",
     $("vreply").checked === true && $("vreply-note").textContent === "会跟着念",
     $("vreply-note").textContent);
  renderReplySwitch({running: false, voice_reply: true});
  ok("听觉模块没开时复选框禁用**并说明原因**（点了没反应最糟）",
     $("vreply").disabled === true
     && $("vreply-note").textContent === "听觉模块没开",
     $("vreply-note").textContent);
  renderReplySwitch({running: true, voice_reply: true});

  // ③ 勾一下 → 真的 POST
  // fetch 桩不记录调用，所以这里临时套一层。**同步**就能拿到：
  // 处理函数是 async，但 `fetch(...)` 在第一个 await **之前**就被调用了。
  const posted = [];
  const realFetch = globalThis.fetch;
  globalThis.fetch = (url, opt) => {
    posted.push({url: String(url), opt: opt || {}});
    return realFetch(url, opt);
  };
  $("vreply").dispatch("change", {target: {checked: false}});
  ok("取消勾选真的 POST 出去了（不是只改了改界面）",
     posted.length === 1 && posted[0].url === "/api/voice/reply",
     JSON.stringify(posted.map(p => p.url)));
  ok("   └ 用的是 POST", posted[0] && posted[0].opt.method === "POST");
  ok("   └ body 是 {\"on\":false}",
     posted[0] && posted[0].opt.body === '{"on":false}',
     posted[0] && posted[0].opt.body);
  $("vreply").dispatch("change", {target: {checked: true}});
  ok("勾回来发的是 {\"on\":true}（同一个端点，幂等）",
     posted.length === 2 && posted[1].opt.body === '{"on":true}',
     posted[1] && posted[1].opt.body);
  globalThis.fetch = realFetch;

  // ★ 新契约（2026-09-14 实测：「开语音的时候文字栏那里就没有回答了，只有声音」）：
  //   首帧要吞的只是**页面打开之前就已经在服务端的那一条**，判据是 PAGE_T0。
  //   原来首帧**无条件**只记账 —— 而页面刚打开时服务端还没有任何回答
  //   （`_replies` 是空的），你问的第一句正好落在首帧上，记完就再也不画了。
  const nFresh = $("log").children.length;
  renderReply({hearing: {last_reply: {at: Date.now() / 1000, reply: "刚来的第一句",
                                      voice_status: "match"}}});
  ok("★ 页面打开**之后**来的第一条回答要画出来（原来被首帧吞掉：只有声音、文字栏空着）",
     $("log").children.length === nFresh + 1,
     "多了 " + ($("log").children.length - nFresh));

  // ④ 回答上线：只追加一次
  // ★ 下面用 at=1000/2000（1970 年，必然早于 PAGE_T0）把"加载前就有的那一句"演出来；
  //   先把记账清零 = 模拟"页面刚刚打开，第一次轮询"
  LAST_REPLY_AT = null;
  const nMsgs = $("log").children.length;
  renderReply({hearing: {last_reply: {at: 1000, reply: "第一句",
                                      voice_status: "match"}}});
  ok("页面打开**之前**就有的那一句不重画（/api/history 已经画过一遍了）",
     $("log").children.length === nMsgs,
     "多了 " + ($("log").children.length - nMsgs));
  renderReply({hearing: {last_reply: {at: 1000, reply: "第一句",
                                      voice_status: "match"}}});
  ok("同一句在下一轮轮询里**不会**重复追加",
     $("log").children.length === nMsgs,
     "多了 " + ($("log").children.length - nMsgs));
  renderReply({hearing: {last_reply: {at: 2000, reply: "第二句",
                                      voice_status: "match"}}});
  ok("at 变了才追加一行", $("log").children.length === nMsgs + 1,
     "多了 " + ($("log").children.length - nMsgs));
  const m2 = $("log").children[$("log").children.length - 1].innerHTML;
  ok("   └ 追加的是回答的内容", m2.indexOf("第二句") >= 0, m2);
  ok("   └ 确认本人的那条挂 PM", m2.indexOf('<span class="who">PM</span>') >= 0, m2);
  ok("   └ 而第一句没有被重复画", m2.indexOf("第一句") < 0, m2);

  renderReply({hearing: {last_reply: {at: 3000, reply: "第三句",
                                      voice_status: "fuzzy"}}});
  const m3 = $("log").children[$("log").children.length - 1].innerHTML;
  ok("模糊带问出来的回答在 Ask 里也标着「模糊带」",
     m3.indexOf("模糊带") >= 0, m3);
  ok("   └ 它和本人那条的署名不一样（读者能分出「这句话没经确认」）",
     m3.indexOf('<span class="who">PM</span>') < 0, m3);
  renderReply({hearing: {last_reply: {at: 4000, reply: "第四句",
                                      voice_status: "no_identity"}}});
  ok("没确认过身份的回答标「未确认」，不是不标",
     $("log").children[$("log").children.length - 1].innerHTML
       .indexOf("未确认") >= 0);

  // 后端没回答过 / 老后端没这个字段 —— 两条都不能崩、也不能画一行空的
  const nAfter = $("log").children.length;
  let rThrew = false;
  try {
    renderReply({hearing: {last_reply: null}});
    renderReply({hearing: {}});
    renderReply({});
    renderReply(null);
  } catch (e) { rThrew = true; }
  ok("没有回答过时不动 Ask，也不抛异常",
     !rThrew && $("log").children.length === nAfter);

  // ══ 9. 折叠栏 ══
  // 行为那一半在这里（点标题塌下去、记得住、坏数据不崩）；
  // 「页面上到底哪几块」那一半在 Python 侧用标记匹配验（见 FOLD_MARKUP
  // 那几条）—— DOM 桩不解析 HTML，量不了那个。
  const FKEY = "pma.fold";
  ok("桩里有真的折叠块（数量与页面上的 data-fold 一致）",
     __FOLD_IDS.length > 0 && __FOLD_IDS.length === __STUB_CONFIG.folds.length,
     "块数 " + __FOLD_IDS.length);

  const blk = (id) => document.getElementById(id);
  const head = (id) => blk(id).firstElementChild;

  ok("默认全展开（localStorage 里什么都没有）",
     __FOLD_IDS.every((id) => !blk(id).classList.contains("collapsed")));

  const f1 = __FOLD_IDS[0];
  head(f1).dispatch("click", {});
  ok("点标题 → 这块收起", blk(f1).classList.contains("collapsed"));
  ok("   └ 收起状态写进了 localStorage",
     __STORE[FKEY] === JSON.stringify([f1]),
     String(__STORE[FKEY]) + "（桩必须真的存，否则「记得住」这条验的是空气）");
  ok("   └ 标题带上 aria-expanded=false",
     head(f1).getAttribute("aria-expanded") === "false");
  ok("   └ 别的块不受影响",
     __FOLD_IDS.slice(1).every((id) => !blk(id).classList.contains("collapsed")));
  head(f1).dispatch("click", {});
  ok("再点一次 → 展开回来", !blk(f1).classList.contains("collapsed"));
  ok("   └ localStorage 里也清了", __STORE[FKEY] === "[]", String(__STORE[FKEY]));

  ok("标题可聚焦（tabIndex 0）", head(f1).tabIndex === 0);
  head(f1).dispatch("keydown", {key: " ", preventDefault(){}});
  ok("空格键也能收起", blk(f1).classList.contains("collapsed"));
  head(f1).dispatch("keydown", {key: "Enter", preventDefault(){}});
  ok("回车键能展开回来", !blk(f1).classList.contains("collapsed"));

  __STORE[FKEY] = JSON.stringify([__FOLD_IDS[2]]);
  initFolds();
  ok("重新加载后记住了收起的是哪一块（读的是存下来的值，不是内存）",
     blk(__FOLD_IDS[2]).classList.contains("collapsed")
     && !blk(f1).classList.contains("collapsed"), String(__STORE[FKEY]));
  head(f1).dispatch("click", {});
  ok("重复装载之后再点，仍然只切换一次（监听器没被绑两遍）",
     blk(f1).classList.contains("collapsed"));
  head(f1).dispatch("click", {});

  for (const bad of ["{不是数组", '"字符串"', '{"a":1}', "null"]) {
    __STORE[FKEY] = bad;
    let threw = false;
    try { initFolds(); } catch (e) { threw = true; }
    ok("坏数据（" + bad + "）时不抛异常、全部展开",
       !threw && __FOLD_IDS.every((id) => !blk(id).classList.contains("collapsed")),
       threw ? "抛了" : "有块被收起了");
  }

  // ══ 9b. 人物档案面板：也是可折叠的，但**打开时一定展开** ══
  // 这一块展开后最长（十来个字段 + 两排按钮），所以它是"更多可伸缩栏"
  // 那件事里最值得收的一个。但它有个别的块都没有的问题：
  // **折叠状态是页面级偏好，而"点一个名字"是这一次的意图** ——
  // 不压过偏好就会出现「点了名字，屏幕上什么都没发生」。
  __STORE[FKEY] = JSON.stringify(["person"]);
  initFolds();
  const pblk = blk("person");
  ok("人物档案面板是可折叠的（桩按页面标记建出来了）",
     !!pblk && !!head("person"));
  ok("上次收起过 → 重新加载后它还是收起的（和别的块一样记着）",
     pblk.classList.contains("collapsed"));

  // ★ 桩不解析 innerHTML，所以 openPerson 里要绑监听器的那几个按钮得由测试
  //   补上（真页面里它们是那段 innerHTML 建出来的）。不给的话
  //   `$("pf-cancel")` 是 null，openPerson 会**抛异常**，而那个异常会从
  //   断言代码里冒出去 —— 整个脚本**一条都不跑**（本项目栽过这个）。
  //   `pf-voice` 也在里面：它是"已有档案"那条分支才会绑的（新建时还没有
  //   人名可挂），而桩的 fetch 对 /api/person/ 也给一份对象 → 走那条分支。
  for (const pid of ["pf-cancel", "pf-save", "pf-voice"]) {
    const e = __makeEl("button"); e.id = pid;
  }
  let openErr = "";
  try { await openPerson("测试员"); } catch (e) { openErr = String(e && e.message || e); }
  ok("打开一份档案没抛异常", !openErr, openErr);
  ok("★ 面板一定被展开（不然就是「点了名字什么都没发生」）",
     !pblk.classList.contains("collapsed"));
  ok("   └ localStorage 里那条也清了（不是只改了 class）",
     __STORE[FKEY] === "[]", String(__STORE[FKEY]));
  ok("面板显示出来了（hidden=false）", pblk.hidden === false);
  ok("   └ 而且面板里没有那个 × 了（它会和折叠符打架，见 openPerson 的注释）",
     pblk.innerHTML.indexOf('class="pf-x"') < 0);
  ok("   └ 探针：那段 innerHTML 真的写出了东西（不是空串）",
     pblk.innerHTML.indexOf("pf-title") >= 0 && pblk.innerHTML.indexOf("保存") >= 0);

  // ══ 10. 态势：全局风险等级 + 横幅（视觉增强 Phase 6）══
  //
  // ★ 这一段非要用真执行不可的理由，和当初"框建了立刻删"那次是同一个：
  //   横幅的显隐全挂在 `hidden` 和 `className` 上，而 `#riskbar` 的 CSS 里
  //   写着 `display:flex` —— **flex 会盖过浏览器给 `[hidden]` 的 display:none**。
  //   少了 `#riskbar[hidden]{display:none}` 那一条，`bar.hidden = true`
  //   什么也不做，横幅永远挂在画面上，而字符串匹配的测试全绿。
  //   桩量不了 CSS，但它量得了"点了 × 之后 hidden 变成什么"。
  const ts = Date.now() / 1000;
  const R_LOW = {level: "low", at: ts, describe: "没有线索", evidence: [],
                 risk_id: null, risk: {window: 50, in_window: 0, writes: 0},
                 behavior: {}};
  const R_MID = {level: "mid", at: ts, describe: "未登记的人、家里没人",
                 evidence: [{kind: "stranger", zh: "未登记的人", detail: "", weight: 0.4},
                            {kind: "alone", zh: "家里没人", detail: "", weight: 0.2}],
                 risk_id: null, risk: {window: 50, in_window: 2, writes: 0},
                 behavior: {}};
  const R_HIGH = Object.assign({}, R_MID, {level: "high", risk_id: 77,
                 risk: {window: 50, in_window: 3, writes: 1}});

  renderRisk(R_LOW, true);
  ok("低 → 面板说「低」、且不弹横幅（用户拍板：低只让面板可见）",
     $("situation").innerHTML.indexOf(">低<") >= 0 && $("riskbar").hidden === true);

  renderRisk(R_MID, true);
  ok("中 → 横幅出现", $("riskbar").hidden === false);
  ok("   └ 横幅上写着等级和依据",
     $("riskbar-lv").textContent.indexOf("风险等级") >= 0
     && $("riskbar-lv").textContent.indexOf("中") >= 0
     && $("riskbar-why").textContent.indexOf("未登记的人") >= 0,
     $("riskbar-lv").textContent + " / " + $("riskbar-why").textContent);
  ok("   └ 中不是红的（红只给高）", $("riskbar").className !== "high",
     "className = " + $("riskbar").className);
  ok("面板列出了每一条线索（名字 + 读数）",
     $("situation").innerHTML.indexOf("未登记的人") >= 0
     && $("situation").innerHTML.indexOf("家里没人") >= 0);
  ok("★ 面板里不摆分数 / 权重（状态说给用户，数字说给改代码的人）",
     renderRisk.toString().indexOf("score") < 0
     && renderRisk.toString().indexOf("weight") < 0,
     "挂一个 0.42 上去，读的人会当成「风险有 0.42」—— 上面 heardWho() 已经撤过一次同样的数");
  ok("★ 面板里没有「表情」这一行（Phase 3 没定案，没接的东西不摆占位）",
     $("situation").innerHTML.indexOf("表情") < 0,
     "接没接是两回事，摆一个「不可判」会让人以为接上了只是没数据");

  $("riskbar-x").dispatch("click", {});
  ok("点 × → 横幅收起", $("riskbar").hidden === true);
  renderRisk(Object.assign({}, R_MID), true);
  ok("同一条「中」（线索没变）再渲染 → 仍然是收起的",
     $("riskbar").hidden === true,
     "不记已读的话它每 2 秒弹回来一次，用户会去点它第二遍");

  renderRisk(R_HIGH, true);
  ok("★ 另一条高风险（新 risk_id=77）→ 重新弹出来，而且是红的",
     $("riskbar").hidden === false && $("riskbar").className === "high",
     "按等级记已读会把它一起吞掉 —— 而那是另一件事");
  $("riskbar-x").dispatch("click", {});
  renderRisk(Object.assign({}, R_HIGH), true);
  ok("落库那一条（risk_id 不变）点掉之后不再弹",
     $("riskbar").hidden === true);
  renderRisk(Object.assign({}, R_HIGH, {risk_id: 78}), true);
  ok("   └ 但换一条新的高风险（新 id）还是会弹（不是「这一级永远不提醒」）",
     $("riskbar").hidden === false);

  renderRisk(R_LOW, true);
  renderRisk(R_MID, true);
  ok("★ 中间回到过「低」→ 已读记录清空，同一条「中」重新弹",
     $("riskbar").hidden === false,
     "不清的话下一轮同样的线索就永远不提醒了，而那是新的一次");

  // ── SSE 那条路（快路径）──
  // 断言代码和页面脚本是同一段脚本，所以 `detectSource` 在这里看得见 ——
  // 直接喂一条 SSE 消息，验的就是连接那一段本身，不是它的副本。
  renderRisk(R_LOW, true);
  detectSource.onmessage({data: JSON.stringify(
    {seq: 11, people: [], vision_running: true, risk: R_MID})});
  ok("SSE 带 risk → 横幅立刻起来（不用等 2 秒一次的状态轮询）",
     $("riskbar").hidden === false);
  detectSource.onmessage({data: JSON.stringify(
    {seq: 12, people: [], vision_running: true})});
  ok("★ SSE 里**没带** risk（＝和上次一样）→ 横幅不动",
     $("riskbar").hidden === false,
     "把缺席当成「没有风险」的话，横幅会在两次评估之间闪掉");

  // ── 整页那条路：证明 renderState 真的调了 renderRisk ──
  // （后端发了、前端不用，等于功能没做 —— 这一条是在挡那个形状）
  renderState(st({vision: {running: true, risk: R_HIGH}}));
  ok("renderState 把 st.vision.risk 画进面板（不另开一条通道）",
     $("situation").innerHTML.indexOf("未登记的人") >= 0);
  renderRisk({}, false);
  ok("★ 没评估过 + 模块没在跑 → 面板说「没在跑」，不画一个「低」",
     $("situation").innerHTML.indexOf("没在跑") >= 0
     && $("riskbar").hidden === true,
     "把「没算过」画成「低」＝替一个没跑过的分析下结论");

  // ══ 9. 头框上的风险等级 + 动作 + 线索开关（Phase 6b / B 段 / C 段）══
  // 用户拍板的两条：① 风险那一行要出现在**每个人的框上**，含陌生人和「低」
  //   —— B 段（2026-09-14）翻掉了原来那条"低不上屏"：那一版里「低」和
  //   「还没算出来」在前端长得一模一样，于是每个人的框上永远是空的；
  // ② 「为什么」那一截要**扳开关**才出现（原话：「只有开关打开时才会显示线索」）。
  // 为什么非真执行不可：`riskLine()` 的返回值是拼进 innerHTML 的，
  // 字符串匹配只能证明那句 `if (showClues && r.why)` **在文件里**——
  // 上一版把这一行拼在两个分支**里面**（第三种人就没有了）照样全绿。
  // ★ 顺序要求：这一段要跑在下面 `dispatch` 之前 —— CLUES_PENDING 还是 0，
  //   服务端的值才说了算（和 8b 那节同一个理由）。

  const withRisk = Object.assign({}, det,
    {risk: {level: "mid", zh: "中", why: "快速移动"}});

  renderCluesSwitch({running: true, person_clues: false});
  ok("服务端说关着 → 勾取消，右边写「只看等级」",
     $("vclues").checked === false && $("vclues-note").textContent === "只看等级",
     $("vclues-note").textContent);

  drawDetections([withRisk]);
  let h = overlay.children[0].querySelector(".tag").innerHTML;
  ok("★ 头框上写出了「风险等级：中」（与横幅/面板同一套词）",
     h.indexOf("风险等级：中") >= 0, h);
  ok("   └ 用的是 .riskline.mid 那一档颜色",
     h.indexOf('class="riskline mid"') >= 0, h);
  ok("★ 开关关着时**不带**那句线索（用户：只有开关打开时才显示线索）",
     h.indexOf("快速移动") < 0, h);

  renderCluesSwitch({running: true, person_clues: true});
  ok("服务端说开着 → 勾上，右边写「等级后面多一句」（只说此刻的效果）",
     $("vclues").checked === true
     && $("vclues-note").textContent === "等级后面多一句",
     $("vclues-note").textContent);

  drawDetections([withRisk]);
  h = overlay.children[0].querySelector(".tag").innerHTML;
  ok("○ 非空探针：开关打开后同一帧**就**带上了那条线索（尺子不是恒空）",
     h.indexOf(" · 快速移动") >= 0, h);

  drawDetections([Object.assign({}, det,
    {risk: {level: "high", zh: "高", why: "明火或烟雾"}})]);
  h = overlay.children[0].querySelector(".tag").innerHTML;
  ok("★ 「高」是另一档颜色（中/高画成一个样，等于两档白分）",
     h.indexOf('class="riskline high"') >= 0
     && h.indexOf("风险等级：高") >= 0, h);

  /* ★ 没有 `risk` 这个键 = **还没算出来**（人刚出现，行为 tick 还没轮到他）。
     B 段之后它**只**表示这个 —— 「低」是另一个键、另画一行。
     兜底成 `|| "low"` 就是把"还没算"说成"算过了，是低"，正是这条挡的事。 */
  drawDetections([det]);
  h = overlay.children[0].querySelector(".tag").innerHTML;
  ok("★ 没有 risk 字段（＝还没算出来）→ 那一行根本不出现",
     h.indexOf("风险等级") < 0, h);

  /* ★ 「低」要**画出来**，用弱化那一档（dim，不是 cyan）。
     这是 C 段**翻掉**的一条：B 段之前后端压根不发低、前端也没有这一档。
     ★ 弱化不是审美：它是最常见的一档，人人框上一行醒目的话，
       看画面的人会当成人人都有问题。 */
  drawDetections([Object.assign({}, det, {risk: {level: "low", zh: "低"}})]);
  h = overlay.children[0].querySelector(".tag").innerHTML;
  ok("★ 「低」也画出来（后端三档都发就是为了让这一档可见）",
     h.indexOf("风险等级：低") >= 0, h);
  ok("   └ 而且是 .riskline.low 那一档（不跟中/高抢眼）",
     h.indexOf('class="riskline low"') >= 0, h);

  drawDetections([Object.assign({}, unknown,
    {risk: {level: "mid", zh: "中", why: "快速移动"}})]);
  h = overlay.children[0].querySelector(".tag").innerHTML;
  ok("★ 陌生人框上也要有这一行（拼在分支**外面** —— 三种人都得说）",
     h.indexOf("UNKNOWN") >= 0 && h.indexOf("风险等级：中") >= 0, h);

  /* ── 动作那一行（B 段：`behavior.action_text()`）──
     ★ 它和风险里那句 why 是**两件事**：一个是"此刻在做什么"，一个是
       "这 8 秒里攒下了什么线索"。后端分成两个键，前端也必须分成两行；
       混成一行的话，看的人会把"此刻在做什么"读成"风险的原因"。 */
  drawDetections([Object.assign({}, det, {act: "举手"})]);
  h = overlay.children[0].querySelector(".tag").innerHTML;
  ok("★ 框上有「此刻在做什么」那一行", h.indexOf("举手") >= 0, h);
  ok("   └ 它是单独一行（.actline），不是拼进风险那句里",
     h.indexOf('class="actline"') >= 0, h);

  drawDetections([det]);
  h = overlay.children[0].querySelector(".tag").innerHTML;
  ok("★ 没有动作时不画那一行（不编一句「站着不动」出来）",
     h.indexOf("actline") < 0, h);

  drawDetections([Object.assign({}, unknown, {act: "弯腰"})]);
  h = overlay.children[0].querySelector(".tag").innerHTML;
  ok("★ 陌生人框上也有动作那一行（同风险那条：拼在分支外面）",
     h.indexOf("UNKNOWN") >= 0 && h.indexOf("弯腰") >= 0, h);

  /* ── 表情那一行（2026-09-14：`emotion.LABELS_ZH` 给的中文短语）──
     ★ 规矩和动作那行**一模一样**：有值才画，取不到就整行不出现
       （用户原话：「信息框那里若有数据采集不到就不显示对应信息」）。
     ★ 这一节里两条互为**非空探针**：上面那条证明这把尺子（indexOf
       "emoline"）能量出"有"，下面那条才敢说"没有"。 */
  drawDetections([Object.assign({}, det, {emo: "中性"})]);
  h = overlay.children[0].querySelector(".tag").innerHTML;
  ok("★ 框上有「表情：中性」那一行（描述性的说法，硬规格要的正是这个）",
     h.indexOf("表情：中性") >= 0, h);
  ok("   └ 它是单独一行（.emoline），不拼进风险那句里",
     h.indexOf('class="emoline"') >= 0, h);

  drawDetections([det]);
  h = overlay.children[0].querySelector(".tag").innerHTML;
  ok("★ 没有表情时不画那一行（也不写「不可判」占位 —— 那一行的含义是"
     + "「看到了什么」，给个「没看到」只会把信息变成噪声）",
     h.indexOf("emoline") < 0, h);

  drawDetections([Object.assign({}, unknown, {emo: "高兴"})]);
  h = overlay.children[0].querySelector(".tag").innerHTML;
  ok("★ 陌生人框上也有表情那一行（同动作/风险：拼在分支外面）",
     h.indexOf("UNKNOWN") >= 0 && h.indexOf("表情：高兴") >= 0, h);

  // 顺序：动作（这一帧的姿态）→ 表情（这一帧的脸）→ 风险（8 秒窗口）
  drawDetections([Object.assign({}, det,
    {act: "举手", emo: "高兴", risk: {level: "mid", zh: "中", why: "快速移动"}})]);
  h = overlay.children[0].querySelector(".tag").innerHTML;
  ok("★ 三行的顺序是 动作 → 表情 → 风险（「此刻」在前，「这 8 秒」在后）",
     h.indexOf("actline") < h.indexOf("emoline")
     && h.indexOf("emoline") < h.indexOf("riskline"), h);

  // 整页那条路：证明 renderState 真的把它交给了开关（后端发了、前端不用 = 没做）
  renderState(st({vision: {running: true, person_clues: true}}));
  ok("renderState 把 st.vision.person_clues 交给开关（不另开一条通道）",
     $("vclues").checked === true);
  renderState(st({vision: {running: false, person_clues: true}}));
  ok("视觉模块没跑时复选框禁用**并说明原因**（点了没反应最糟）",
     $("vclues").disabled === true
     && $("vclues-note").textContent === "视觉模块没跑",
     $("vclues-note").textContent);
  renderCluesSwitch({running: true, person_clues: true});   // 状态归位

  // 勾一下 → 真的 POST（与「念出回答」同一套约定：端点、body、幂等）
  // ★ 事件对象给的是**真元素**（`{target: $("vclues")}`）而不是一个字面量 ——
  //   处理函数最后会 `ev.target.checked = !on` 把勾退回去，给字面量的话那句
  //   写在了一个没人看的对象上，而"退回去了"那条断言会因为**元素从头到尾
  //   没变过**而恒真。桩对不上真 DOM 的地方，能同时造出假红和假绿。
  /* 等异步处理函数跑完。
     ★ **不能**用 `await new Promise(r => setTimeout(r, 0))`：桩把 setTimeout
       换成了**同步调用**（`_domstub.js` 里那一行，为了让页面里的重连/延时
       逻辑在断言里立刻见效），于是它只让出一个微任务，而处理函数里有
       `await fetch` + `await r.json()` **两次** —— 等到一半就往下断言了，
       症状是"写失败的兜底没生效"，而代码本身是对的。
     ⇒ 直接排空微任务队列，排几次由这里自己说了算。 */
  const drain = async (n) => { for (let i = 0; i < (n || 8); i++) await Promise.resolve(); };

  const cposted = [];
  const realFetch2 = globalThis.fetch;
  globalThis.fetch = (url, opt) => {
    cposted.push({url: String(url), opt: opt || {}});
    return realFetch2(url, opt);
  };
  $("vclues").checked = false;
  $("vclues").dispatch("change", {target: $("vclues")});
  ok("取消勾选真的 POST 出去了（不是只改了改界面）",
     cposted.length === 1 && cposted[0].url === "/api/vision/clues",
     JSON.stringify(cposted.map(p => p.url)));
  ok("   └ 用的是 POST，body 是 {\"on\":false}",
     cposted[0] && cposted[0].opt.method === "POST"
     && cposted[0].opt.body === '{"on":false}',
     cposted[0] && cposted[0].opt.body);
  /* 勾完要**立刻**看到效果 —— 不等那 2 秒一次的状态轮询。
     ★ 判据是"**下一帧**就没有了"，不是"元素的 innerHTML 自己变了"：
       标签是 drawDetections 每次重写的，不重画它当然还是旧的那一份。 */
  drawDetections([withRisk]);
  h = overlay.children[0].querySelector(".tag").innerHTML;
  ok("   └ 而且下一帧头框上就没了那一句（不用等下一轮轮询）",
     h.indexOf("快速移动") < 0, h);
  globalThis.fetch = realFetch2;

  // 写失败：勾要退回去，而且**要说** —— 界面显示成功而实际没写进去，
  // 是「设置了但不生效」里最难查的一种
  globalThis.fetch = () => Promise.resolve({
    ok: false,
    json: () => Promise.resolve({status: "error", error: "磁盘只读"}),
  });
  const nLog = $("log").children.length;
  $("vclues").checked = false;                 // 用户又点了一次（这次是关）
  $("vclues").dispatch("change", {target: $("vclues")});
  await drain();
  ok("写不进去时把勾退回去（不能显示成一个生效了的设置）",
     $("vclues").checked === true, "checked = " + $("vclues").checked);
  ok("   └ 而且留下一条错误（失败本来就不该发生，静默吞掉就永远查不出来）",
     $("log").children.length === nLog + 1
     && $("log").children[nLog].innerHTML.indexOf("改不了") >= 0,
     $("log").children.length === nLog + 1
       ? $("log").children[nLog].innerHTML : "一条都没加");
  drawDetections([withRisk]);
  h = overlay.children[0].querySelector(".tag").innerHTML;
  ok("   └ 头框上的线索也没真的改掉（改不了就是不改，不是半改）",
     h.indexOf("快速移动") >= 0, h);
  globalThis.fetch = realFetch2;

  // ══ 10b. 「画面中的人」—— `#person` 的列表模式（2026-09-14）══
  //
  // 用户原话：「我想把人物档案打开后显示的是画面中每个人物的档案栏
  // （**同样可伸缩**）」。单人表单那一段（9b）**一个字没动** —— 这是同一个
  // 面板的另一种模式。下面验四件事：卡片画对了没有、**可伸缩**（折叠契约）、
  // 离场与超时这两条边界、以及两条入口（按钮 / 卡片上的「打开档案」）真的通。
  const P = blk("person");
  const two = [
    Object.assign({}, det, {body_id: 7, name: "测试员", role: "creator",
                            role_desc: "创生人", head: [0.60, 0.2, 0.1, 0.3],
                            risk: {level: "mid", zh: "中", why: "快速移动"},
                            act: "举手", emo: "高兴"}),
    {body_id: 9, name: null, role: "unknown", role_desc: null, fuzzy: false,
     candidate: null, head: [0.10, 0.2, 0.1, 0.3], act: "站着", emo: ""},
    /* ★ 第三个人专门用来验**不在 `PROFILES` 里的人**：页面是启动时拉一次
       `/api/people` 装的，那之后新登记的人不在里面。头一行要退回到后端给的
       `role_desc`（不然只剩一个光名字），而档案字段那一块**什么都不画**
       （没有 `prof` 就没有「打开档案」那个键）。 */
    {body_id: 11, name: "李四", role: "known", role_desc: "访客", fuzzy: false,
     candidate: null, head: [0.35, 0.2, 0.1, 0.3], act: null, emo: null},
  ];
  LAST_PEOPLE = two;
  openPersonList();
  ok("「画面中的人」把 #person 切成列表模式并显示出来",
     PERSON_MODE === "list" && P.hidden === false,
     "mode=" + PERSON_MODE + " hidden=" + P.hidden);

  h = P.innerHTML;
  ok("★ 一张卡片就是一块折叠块（`data-fold=\"pc-<body_id>\"`）—— 用户要的「同样可伸缩」",
     h.indexOf('data-fold="pc-7"') >= 0 && h.indexOf('data-fold="pc-9"') >= 0
     && h.indexOf('data-fold="pc-11"') >= 0, h);
  ok("★ 卡片的第一行是标题 `.pc-head`（折叠契约第一条：第一个子元素是标题）",
     h.indexOf('class="pcard') >= 0
     && h.indexOf('class="pcard') < h.indexOf('class="pc-head"')
     && h.indexOf('class="pc-head"') < h.indexOf('class="pc-body"'), h);
  ok("认出的人：头一行是姓名 + 第二行档案（复用 profileLine，不是另拼一份）",
     h.indexOf("测试员") >= 0 && h.indexOf("创生人 · 中国 · 36岁 · 工程师") >= 0, h);
  ok("没认出来的人写「未登记」而不是空着",
     h.indexOf("未登记") >= 0, h);
  ok("★ 不在 PROFILES 里的人退回到后端的 role_desc（否则头一行只剩光名字）",
     h.indexOf("访客") >= 0, h);
  ok("★ 卡片上也画个人风险 —— 和头框上那一行是**同一个** riskLine()",
     h.indexOf("风险等级：中") >= 0, h);
  ok("★ 动作 / 表情两行同样在卡片上（用户 2026-09-14：头框要显示情绪动作及个人风险）",
     h.indexOf("举手") >= 0 && h.indexOf("表情：高兴") >= 0, h);
  /* ★ 行序必须和头框那一行**一样**（动作 → 表情 → 风险）：同一个人，头框和
     卡片摆的是同三行字，顺序不一样会让人以为是三件不同的事。 */
  ok("★ 三行的顺序和头框一致：动作 → 表情 → 风险",
     h.indexOf("actline") < h.indexOf("emoline")
     && h.indexOf("emoline") < h.indexOf("riskline"), h);
  /* ★ 用户 2026-09-14：「信息框那里若有数据采集不到就不显示对应信息」。
     三个人里只有测试员有表情，所以「表情：」在整张表上**恰好一次** ——
     李四那两个字段是 null。★ 「恰好一次」而不是「>=0」：后者在**一行都
     没画**的时候也成立，那是这条断言真正要防的那件事。 */
  ok("★ 取不到的就不画那一行（用户原话：采集不到就不显示对应信息）",
     (h.match(/表情：/g) || []).length === 1
     && (h.match(/actline/g) || []).length === 2, h);
  ok("没有 PROFILES 的人不画档案字段、也不给「打开档案」（点进去是空表单，不如不给）",
     (h.match(/打开档案/g) || []).length === 1, h);
  ok("★ 在场的按框中心 x 从左到右排（和画面上看到的顺序一致）",
     h.indexOf('data-fold="pc-9"') < h.indexOf('data-fold="pc-11"')
     && h.indexOf('data-fold="pc-11"') < h.indexOf('data-fold="pc-7"'), h);

  /* ★ 签名闸门：SSE 每帧（10Hz）都会调 renderPersonList，内容没变就必须
     **一个字节都不动 DOM** —— 整表重建 10Hz 会让用户框选中的文字、滚动
     位置每 100ms 被清一次（表现是"档案栏根本没法读"）。 */
  P.innerHTML = "SENTINEL";
  renderPersonList(false);
  ok("内容没变就一个字节都不动 DOM（SSE 每帧都调它）",
     P.innerHTML === "SENTINEL", P.innerHTML.slice(0, 40));
  /* ★ 探针用**换一件新对象、值一模一样**的那一份 —— 这正是"SSE 又送来一帧，
     可什么都没变"的样子（JSON 解出来永远是全新的对象）。它必须**不动 DOM**：
     签名要是按引用算的，这道闸门在真机上就完全不生效（每帧都是新数组）。
     最后一跳才改一个字段，证明上面两条不是"反正不会画"。 */
  LAST_PEOPLE = two.map((p) => Object.assign({}, p));
  renderPersonList(false);
  ok("   └ 探针：全新的对象、值没变 → 照样不动 DOM（SSE 每帧就是这样的）",
     P.innerHTML === "SENTINEL", P.innerHTML.slice(0, 40));
  LAST_PEOPLE = two.map((p, i) => (i === 0 ? Object.assign({}, p, {act: "走动"}) : p));
  renderPersonList(false);
  ok("   └ 探针：改一个字段（测试员的动作）就真的重画了",
     P.innerHTML !== "SENTINEL" && P.innerHTML.indexOf("走动") >= 0
     && P.innerHTML.indexOf("举手") < 0, P.innerHTML.slice(0, 40));
  LAST_PEOPLE = two;

  /* 离场：人走出画面后 `LAST_PEOPLE` 里就没有他了。★ 卡片不能立刻消失
     （`PersonRisk` 的窗口是 8 秒，刚走两步就撤卡，列表会随人走动闪），
     但也不能把「此刻」那三行留在上面 —— 一张变淡的卡片上挂着
     「风险等级：中」，读的人会当成现在的事。 */
  LAST_PEOPLE = [two[1]];
  renderPersonList(false);
  h = P.innerHTML;
  ok("★ 走出画面的人不立刻消失，标成「已离开」，档案还留着",
     h.indexOf("已离开") >= 0 && h.indexOf("测试员") >= 0, h);
  ok("★ 但离场那张卡片**不画风险 / 动作 / 表情** —— 那三行说的都是「此刻」",
     h.indexOf("风险等级") < 0 && h.indexOf("表情：") < 0, h);
  ok("   离场的一律排在场的人后面",
     h.indexOf('data-fold="pc-9"') < h.indexOf('data-fold="pc-11"'), h);

  /* 超时：把 `lastSeen` 往回拨过 `GONE_KEEP_MS`。★ 顺手验 `foldForget()` ——
     `body_id` 只涨不落，那个折叠记录只记不抹的话 localStorage 里那个数组
     会一直涨，涨到写不进去为止；而 `foldSave()` 的 try 会**静默**吞掉写失败
     ⇒ 表现是「所有块的折叠状态从此不再保存」，界面上看不出任何异常。 */
  __STORE[FKEY] = JSON.stringify(["pc-11", "status"]);
  PCARDS.get(11).lastSeen -= (GONE_KEEP_MS + 1000);
  renderPersonList(false);
  ok("★ 超过 GONE_KEEP_MS 之后卡片真的丢掉（不是永远挂着）",
     PCARDS.has(11) === false && P.innerHTML.indexOf("李四") < 0, P.innerHTML);
  ok("★ 丢掉的时候把它的折叠记录一起抹掉（留着会涨到 localStorage 写不进去，"
     + "而那时**所有块**都不再记得折叠状态，界面上看不出来）",
     JSON.parse(__STORE[FKEY]).indexOf("pc-11") < 0
     && JSON.parse(__STORE[FKEY]).indexOf("status") >= 0, String(__STORE[FKEY]));

  /* 断线：列表是空的，而"空的"有两种完全不同的含义 ——「看过了，画面里没人」
     和「根本没在看」。说错的那一种会让用户以为家里没人。 */
  LAST_PEOPLE = []; PCARDS.clear(); DETECT_LOST = true;
  renderPersonList(true);
  ok("★ 检测流断了的那句话是「看不到画面」—— 说「画面里没有人」是编的",
     P.innerHTML.indexOf("看不到画面") >= 0, P.innerHTML);
  DETECT_LOST = false;
  renderPersonList(true);
  ok("   └ 探针：接回来之后那句话变回「画面里没有人」（上面那条不是恒真）",
     P.innerHTML.indexOf("画面里没有人") >= 0, P.innerHTML);

  // ── 两条入口 ──
  // 先从 SUBJECTS 那条路进来（`PCAME_FROM_LIST` 是 false），它**不该**有返回键：
  // 从那儿点名字的人没有列表可回，摆一个按下去不知道去哪的键比不摆更糟。
  LAST_PEOPLE = two; PCARDS.clear(); renderPersonList(true);
  await openPerson("测试员");
  ok("从 SUBJECTS 点名字进来：没有「← 返回」（探针：表单本身画出来了）",
     P.innerHTML.indexOf("pf-title") >= 0 && P.innerHTML.indexOf("← 返回") < 0,
     P.innerHTML.slice(0, 60));
  ok("   └ 而且模式切回了单人表单", PERSON_MODE === "single", PERSON_MODE);

  $("plist").dispatch("click", {});
  ok("「画面中的人」按钮点一下就切回列表，卡片都在",
     PERSON_MODE === "list" && P.hidden === false
     && P.innerHTML.indexOf('data-fold="pc-7"') >= 0, P.innerHTML.slice(0, 60));

  /* 卡片上的「打开档案」走的是挂在 `#person` 上的**事件委托**
     （列表每次重建都换一批新元素，绑在按钮上会随第一次重画一起丢）。
     ★ 这里必须给**真元素**、而不是 `{target: {closest: () => ({...})}}`：
       后者把 `closest` 和 `dataset` 两份实现都换成了测试自己写的，
       于是"委托真的找得到那个按钮吗"根本没被验 —— 而桩这两处都栽过
       （`closest` 写死 null = 假绿；`dataset` 不同步 = 按钮点不动而测试全绿）。
     ★ `pf-back` 也要先建出来：真页面里它是 `openPerson` 那段 innerHTML 建的，
       桩不解析 innerHTML ⇒ `$("pf-back")` 是 null ⇒ 那句 `if (back)` 直接跳过
       ⇒ **返回键的接线在桩里是空的**。所以这里补一个真元素，才有东西可点。 */
  const backEl = __makeEl("button"); backEl.id = "pf-back";
  const openEl = __makeEl("button");
  openEl.setAttribute("data-open-person", "测试员");
  P.appendChild(backEl); P.appendChild(openEl);
  P.dispatch("click", {target: openEl});
  await drain(12);                 // openPerson 里有 await fetch + await json
  ok("★ 卡片上「打开档案」真的进了那份档案（委托找得到按钮、取值也对）",
     P.innerHTML.indexOf("pf-title") >= 0
     && P.innerHTML.indexOf('value="测试员"') >= 0, P.innerHTML.slice(0, 80));
  ok("★ 从卡片进来的单人表单**多一个「← 返回」**（它才是回列表的路）",
     P.innerHTML.indexOf("← 返回") >= 0, P.innerHTML.slice(0, 80));

  /* ★ 事件对象要给 `stopPropagation()`：返回键的处理函数第一句就是它
     （不拦的话会冒泡到 `.pf-head` 的折叠监听器，一下点出两件事：
     回到列表 + 面板被收起，而"已收起"还被悄悄写进 localStorage）。
     ⚠️ **桩不做冒泡**（`dispatch` 只喊这一层自己的监听器），所以这一条验的是
        "点了会回列表"，验不了"不会连累折叠" —— 后者只能靠真页面看，
        和页面上其它几处冒泡是同一个盲区，别把这条当成验过了。
     ★ 事件必须发在**返回键自己**身上，不是 `#person` 上：真 DOM 会冒泡，
        桩不会。发在 `#person` 上的话这条断言会红 —— 而红的是测试，不是代码。 */
  backEl.dispatch("click", {stopPropagation(){}});
  ok("★ 点「← 返回」回到列表模式（面板还是那一块，模式切回去）",
     PERSON_MODE === "list" && P.hidden === false
     && P.innerHTML.indexOf('data-fold="pc-7"') >= 0,
     PERSON_MODE + " / " + JSON.stringify(P.innerHTML.slice(0, 40)));
  backEl.remove(); openEl.remove();

  report(out);
})().catch(e => {
  console.log("FAIL 脚本抛异常 :: " + (e && e.stack ? e.stack : e));
  console.log("__END__ 1 0");
});
"""

# 汇总由 JS 侧打印，Python 只负责翻译
REPORT_JS = r"""
function report(out) {
  let pass = 0;
  for (const line of out) {
    console.log(line);
    if (line.startsWith("OK ")) pass++;
  }
  console.log("__END__ " + out.length + " " + pass);
}
"""


def extract_scripts(html):
    blocks = re.findall(r"<script[^>]*>(.*?)</script>", html, re.S)
    return "\n;\n".join(b for b in blocks if b.strip())


def FOLD_MARKUP(html):
    """折叠栏的**标记**那一半（Python 侧，2026-09-14）

    行为那一半在 ASSERTIONS 里用 node 跑。这里只见标记 —— 分工是刻意分开的：
    DOM 桩不解析 HTML，"页面上到底哪几块能折叠"它量不了；而标记匹配量不了
    "点了会怎样"。两条各管一半，合起来才是完整的一句话。
    """
    import _console  # noqa: F401

    # ★ 块名从**剥掉注释与样式段之后**的标记里取，走 `_htmlscan.fold_ids()`
    #   （和 `test_theme.py` 共用**同一份**取法）。直接在原始 html 上
    #   findall 会把注释和 CSS 里的那个串也算成块 —— 实测（2026-09-14）
    #   数出 9 个而真值是 6，桩里随即建出三个**同名**的 `ask` 块，
    #   `getElementById` 只命中其中一个，于是「点这一块、别的不动」
    #   那条断言**假红**（红在一个和病因毫无关系的地方）。
    #   详见 `scripts/_htmlscan.py` 的文件头。
    import _htmlscan

    no_markup_noise = _htmlscan.markup_of(html)
    ids = _htmlscan.fold_ids(html)

    check("侧栏的面板都写了 data-fold（少了哪块就是那块收不起来）",
          ids == ["status", "situation", "hearing", "ask", "subjects", "person",
                  "modules"],
          f"实际 {ids}")
    # ★ 非空探针：动态 id（卡片模板）**确实存在**，而且**确实被挡住了**。
    #   没有这一条的话，`fold_ids()` 里那句 `"${" not in i` 换成任何东西
    #   （包括直接返回空表）上面那条都照样绿 —— 而它真正的意思是
    #   "静态那 7 个还在，只是多半张卡片的模板"，只有这张表非空才区分得开。
    #   见 `_htmlscan.dynamic_fold()` 的注释。
    check("○ 探针：卡片的动态折叠 id 存在，且没有混进静态名单",
          _htmlscan.dynamic_fold(html) == ["pc-${p.body_id}"]
          and "pc-${p.body_id}" not in ids,
          f"动态模板 {_htmlscan.dynamic_fold(html)} / 静态名单 {ids}")
    # ⚠️ 判据必须是"h2 **紧跟着** section 开标签"（也就是直接子元素），
    #   不能只查两段串**各自存在** —— 那样把 h2 裹回一层 div 照样绿，
    #   而裹一层正是这条断言防的那件事（`.panel > h2` 匹配不到）。
    check("★ Ask 的 data-fold 挂在 **section** 上、h2 是它的第一个子元素",
          re.search(r'<section class="panel" data-fold="ask">\s*<h2>Ask</h2>',
                    no_markup_noise) is not None,
          "没有这个形状了 —— 检查 data-fold=ask 挂到了哪一层"
          "（挂在内层 div 上会让 `.panel > h2` 匹配不到，标题样式就掉回"
          "浏览器默认的大粗白字）")
    # 探针：剥注释的前后各数一遍，且必须**数得出东西**。
    # 不配这条的话，"注释剥离"这件事本身出错（比如正则写错把真标记也剥了）
    # 会让上面那条**因为列表变短而更不容易红** —— 那正是"空尺子"的老坑。
    check("○ 探针：剥注释没把真标记一起剥掉，而且确实剥掉了注释里的",
          len(ids) >= 5 and 'id="person"' in no_markup_noise
          and html.count('data-fold="') > len(ids),
          f"剥后 {len(ids)} 个 / 剥前 {html.count('data-fold=' + chr(34))} 处")

    # ── 「念这一句」排在按钮**之后** ──
    # ★ 顺序**本轮反转了**。上一版是"排在按钮之前（人要在按下去之前读到
    #   它）"，理由是常驻；现在它由作业状态驱动、**点了才出现**，
    #   摆在按钮上方的话，它一出现就把按钮那一排**往下推** ——
    #   而用户的手指正停在上面。摆到下方，按钮纹丝不动。
    #   （"按下去之前怎么知道有提示"这件事改由按钮旁边那句 `.vhint` 守。）
    # ★ 这一条必须在**标记**上量，不能在 node 里量：桩建出来的元素彼此
    #   没有父子关系（`parentNode` 是 null），所以"谁排在谁前面"它答不了
    #   —— 我第一次就是写在 node 那边，得到的是 `Cannot read properties
    #   of null`。顺序在这里只是一次字符串定位。
    check("「念这一句」排在「录声纹」按钮之后（它一出现不会把按钮推走）",
          no_markup_noise.index('id="vsay"') > no_markup_noise.index('id="vroster"'),
          "排在按钮前面的话，句子一出现按钮就跳一下")
    check("★ 而按钮旁边那行提示还在（否则用户不知道按下去会有句子）",
          "会告诉你要念哪一句" in no_markup_noise,
          "少了它，「点了才出现」就变成了「按下去才知道有提示」")

    # ── 扫描线不许压在读数上（2026-09-14）──
    # 原来扫描线是 5、覆盖层是 4，于是名字/角色那几行字上**永远盖着条纹**。
    # ★ 判据取的是**两者的关系**（扫描线 < 覆盖层），不是"扫描线等于 1"：
    #   写死 1 的话，以后把两层一起上调（10 和 9）就会假红，而那时候
    #   页面完全是对的 —— 假红会训练人去改数字，正是本项目最不想要的。
    scan_line = re.search(r"#stage::after\{[^}]*?z-index:\s*(\d+)", html, re.S)
    ovl_line = re.search(r"#overlay\{[^}]*?z-index:\s*(\d+)", html)
    check("★ 扫描线的 z-index 低于覆盖层（否则名字上永远盖着条纹）",
          bool(scan_line and ovl_line)
          and int(scan_line.group(1)) < int(ovl_line.group(1)),
          f"扫描线 {scan_line and scan_line.group(1)} / "
          f"覆盖层 {ovl_line and ovl_line.group(1)}")

    # ── 底栏不再重复面板里的读数（2026-09-14）──
    # 底栏原来还报「视觉运行中/已停止」「已登记 N 人」「当前 N 人」，
    # 全是 Status 面板里已有的。★ 其中「已登记」最坏：它和 Status 用的是
    # **两个不同的数**（`vis.registered` vs `vis.registered_with_face`），
    # 同一个词报出两个数、还不报错。
    # 判据是**底栏模板里没有那几个词** —— 而下面的探针保证底栏模板
    # 真的取到了（否则"没有"和"取错了地方"分不开）。
    foot_src = re.search(r'\$\("foot"\)\.innerHTML\s*=\s*`(.*?)`;', html, re.S)
    foot = foot_src.group(1) if foot_src else ""
    check("★ 底栏不重复报面板里已有的读数（视觉状态 / 已登记 / 当前人数）",
          foot_src is not None
          and not any(w in foot for w in ("视觉运行中", "已停止", "已登记", "当前 ")),
          f"底栏里出现了 {[w for w in ('视觉运行中', '已停止', '已登记', '当前 ') if w in foot]}")
    check("  └ 探针：底栏模板真的取到了真内容（否则上面那条量的是空串）",
          "摄像头" in foot and len(foot) > 40, f"底栏模板 {len(foot)} 字符：{foot[:40]}")

    return ids


def main():
    print("页面覆盖层真执行测试（node + DOM 桩）")
    print("=" * 56)

    from src.web.page import render_page

    html = render_page()
    scripts = extract_scripts(html)
    if "function drawDetections" not in scripts:
        print("❌ 没从页面里抽到 drawDetections —— 抽取逻辑或页面结构变了")
        return 1
    print(f"  抽到内联脚本 {len(scripts)} 字符")

    # ── 折叠块：**页面标记**这一半（行为那一半在 node 里验） ──
    # ★ DOM 桩不解析 HTML，所以"页面上哪几块带 data-fold"只能在这里用
    #   标记匹配验。两边都要写清楚，免得下一个人以为某一边验过全部。
    # ★ 这一半**返回**它数出来的块名，桩就用它建折叠块 —— 只有一份取法，
    #   两处各取一遍的话（先前就是：这里在原始 html 上 findall、那边另算）
    #   桩里会多出注释里的同名块，而断言红在一个和病因无关的地方。
    fold_ids = FOLD_MARKUP(html)

    # ★ 元素 id 也**从真页面里摘**（`_htmlscan.element_ids`，与折叠块同一份
    #   取法）。桩不解析 HTML：脚本 `$("x")` 而桩里没有 x，那一下就是
    #   TypeError，症状是"测试在第 N 行炸了"，和"页面上少了什么"看不出关系。
    import _htmlscan
    ids = _htmlscan.element_ids(html)
    check(f"从页面里摘到元素 id（{len(ids)} 个，不是空扫）", len(ids) >= 20,
          f"实际 {ids}")

    # ⚠️ `n_py` 必须取在**所有不经 node 的断言之后** —— 少算一条，
    #    `total + n_py == len(_results)` 就对不上，全部通过时也会打印
    #    「失败 0 项」（判据是**账**，账错一格就报红，这正是它该做的）。
    n_py = len(_results)          # 报总数时要把这几条算进来（它们不过 node）

    js = (CFG_JS.replace("__IDS__", json.dumps(ids))
          .replace("__FOLDS__", json.dumps(fold_ids))
          + STUB.read_text(encoding="utf-8") + "\n" + scripts + "\n"
          + REPORT_JS + "\n" + ASSERTIONS)
    TMP.write_text(js, encoding="utf-8")

    try:
        proc = subprocess.run(
            ["node", str(TMP)], capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=60,
        )
    except FileNotFoundError:
        print("  ⊘ 跳过：没装 node（这个脚本没法用字符串匹配替代，"
              "它是唯一能发现「框建了立刻删」的手段）")
        return 0

    out = (proc.stdout or "") + (proc.stderr or "")
    total = passed = 0
    for line in out.splitlines():
        if line.startswith("__END__"):
            _, t, p = line.split()
            total, passed = int(t), int(p)
            continue
        if line.startswith("OK "):
            check(line[3:], True)
        elif line.startswith("FAIL "):
            name, _, detail = line[5:].partition(" :: ")
            check(name, False, detail)

    if total == 0:
        print("  ❌ node 没跑出任何断言，原始输出：")
        print("\n".join(out.splitlines()[:25]))
        return 1

    print("\n" + "=" * 56)
    # `n_py` = 那些**不经过 node** 的断言（折叠栏的标记那几条）。
    # 不加进来的话，全部通过时也会打印「失败 0 项」—— 判据里
    # `_results` 比 total 长。
    #
    # ★★ `all(_results)` 这一半是**补上去的**，而它补的是一个真洞：
    #    原来判据只有 `passed == total and total + n_py == len(_results)`，
    #    而 `passed`/`total` 是 **node 报的**数。Python 侧 `check(..., False)`
    #    照样往 `_results` 里追一个 False，长度对得上、node 那边也全过 ——
    #    于是**一条 Python 侧的断言红了，脚本却退出码 0**。
    #    实测形状（scripts/_breakrun.py 的 `msg_shift_back`，还原 body 的
    #    行轨写法）：屏幕上明明打着 `  ✗ body 用 grid-template-areas …`，
    #    退出码却是 0，`_breakrun` 报「还是全绿，断言是空的」。
    #    ⇒ 判据必须同时看**结果**，不能只看**账**对不对。
    if passed == total and total + n_py == len(_results) and all(_results):
        print(f"✅ 全部通过：{passed + n_py}/{total + n_py}"
              f"（页面标记 {n_py} + 真执行 {total}）")
        return 0
    n_fail = (total - passed) + (n_py - sum(_results[:n_py]))
    print(f"❌ 失败 {n_fail} 项：通过 {passed + sum(_results[:n_py])}"
          f"/{total + n_py}（真执行 {passed}/{total} + 页面标记 "
          f"{sum(_results[:n_py])}/{n_py}）")
    return 1


if __name__ == "__main__":
    sys.exit(main())
