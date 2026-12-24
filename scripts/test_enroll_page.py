"""录入页面的**真执行**测试 —— 把内联 JS 放进 node 跑，不是字符串匹配

## 为什么不能只做字符串匹配

`test_page_overlay.py` 的文件头写了那个教训：`drawDetections` 少一行
`el.id = key`，框"建了立刻删"，屏幕上永远没有框 —— 而 126 条字符串断言
全绿。**字符串匹配能验"代码里写了什么"，验不了"跑起来会怎样"。**

这个页面里最要紧的三件事全是"跑起来才知道"的：

1. 人脸框的**百分比定位**（`bbox / 图宽`）。算错就是框整体偏移，
   看起来像"识别不准"，实际是坐标系错位 —— 而 `inspect_photo` 那
   100 多条断言一条都不会响
2. `plan()` 算出来的"几遍"。一遍 = 一个文件是用户拍板的决策，
   算错会让"一个文件里点 3 段"被当成 3 遍（**自证**，用户明确拒绝过）
3. 渲染全是嵌套三元 + 字符串拼接，错一个括号就是整块空白

## 桩

`scripts/_domstub.js`，**和 agent 那个页面共用一份元素工厂**（那个 `id`
setter 是它抓 bug 的全部价值所在，复制一份出来一定会漂移）。各页不同的
两样走 `__STUB_CONFIG`，见下面 CONFIG_JS。

★ 桩里 `innerHTML` 是个**字符串**（它没有 HTML 解析器）。所以：
  - 断言渲染结果 → 查 `innerHTML` 字符串里的内容
  - 断言点击行为 → 自己 `__makeEl()` 一个元素、填好 `dataset`、
    `dispatch` 到父元素上，走**真的事件委托**那条路
  这两条合起来才等价于"用户看到什么、点了会怎样"。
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
TMP = HERE / "_enroll_page_check.js"

_results = []


def check(name, cond, detail=""):
    _results.append(bool(cond))
    print(f"  {'✓' if cond else '✗'} {name}")
    if not cond and detail:
        print(f"      {detail}")


def note(text):
    print(f"  · {text}")


#: 必须在桩**之前**跑：桩是加载时就建元素的。
CONFIG_JS = r"""
var __CALLS = [];
globalThis.URL = {
  createObjectURL: (f) => "blob:stub/" + ((f && f.name) || "x"),
  revokeObjectURL: () => {},
};
const __STATE = {
  models: {
    face:  {key:"face",  label:"人脸模型", state:"cold",   seconds:null, error:null, hint:""},
    voice: {key:"voice", label:"声纹模型", state:"ready",  seconds:1.4,  error:null, hint:""},
    asr:   {key:"asr",   label:"语音转写模型", state:"loading", seconds:null, error:null, hint:""},
  },
  jobs: null,
  people: [
    {name:"测试员", role:"creator", role_desc:"创生人", nationality:"中国",
     birthday:"1990-05-04", age:36, occupation:"工程师", notes:"",
     has_face:true, face_takes:5, has_voice:true, voice_takes:3,
     voice_consistency:0.812},
    {name:"半成品", role:"known", role_desc:"普通人", nationality:null,
     birthday:null, age:null, occupation:null, notes:null,
     has_face:true, face_takes:1, has_voice:false, voice_takes:null,
     voice_consistency:null},
  ],
  roles: {creator:"创生人", admin:"管理员", known:"普通人"},
  port: 8766,
  // ★ 「念这一句」由服务端下发（见 enroll_app 的 /api/state）。桩里给它一份，
  //   否则 renderSay 会走"老后端没这个字段"那条分支，而那条分支恰好是
  //   "什么都不显示" —— 于是所有句子断言都在测错误路径。
  enroll_sentence: "今天天气不错，我准备出门走走",
  enroll_takes: 3,
};
globalThis.__STUB_CONFIG = {
  ids: ["models", "port", "who-input", "who-list", "people", "msg",
        "pf-note", "pf-info", "pf-role", "pf-nat", "pf-bday", "pf-occ",
        "pf-notes", "pf-save", "pf-clear",
        "drop", "file", "plist", "ph-note", "ph-go", "ph-clear",
        "adrop", "afile", "alist", "au-note", "plan", "au-go", "au-clear",
        "lv-face", "lv-voice", "jobbox",
        "say", "say-head", "say-text"],
  // 折叠块。**id 从真的页面 HTML 里摘出来**（见 main() 里的 __FOLDS__），
  // 不是手写的 —— 从页面上删掉一个 data-fold，这里就跟着少一个块，
  // 那条计数断言会红。
  folds: __FOLDS__,
  fetch: async (url, opts) => {
    const u = String(url);
    __CALLS.push([(opts && opts.method) || "GET", u]);
    if (u.startsWith("/api/person/")) {
      return {ok: false, json: async () => ({status: "error", error: "没有档案"})};
    }
    if (u === "/api/warmup") {
      return {ok: true, json: async () => ({status: "ok", started: [],
                                            models: __STATE.models})};
    }
    if (u === "/api/state") return {ok: true, json: async () => __STATE};
    return {ok: true, json: async () => ({status: "ok"})};
  },
};
"""


ASSERTIONS = r"""
(async () => {
  const out = [];
  const ok = (n, c, d) => out.push((c ? "OK " : "FAIL ") + n + (c ? "" : " :: " + (d || "")));
  const flush = async (n) => { for (let i = 0; i < (n || 16); i++) await Promise.resolve(); };

  /* 初始化里那几个 fetch 全是微任务（桩里没有真定时器），等够了就都落地了 */
  await flush();

  // ══ 0. 启动就干活 ══
  ok("页面一加载就去拉了状态",
     __CALLS.some(c => c[0] === "GET" && c[1] === "/api/state"),
     JSON.stringify(__CALLS));
  ok("页面一加载就去预热模型（不让用户对着空窗口等）",
     __CALLS.some(c => c[0] === "POST" && c[1] === "/api/warmup"),
     JSON.stringify(__CALLS));
  ok("端口号显示在顶栏（出问题时用户要能说出是哪个程序）",
     $("port").textContent.indexOf("8766") >= 0, $("port").textContent);

  // ══ 1. 三个模型槽 ══
  S.models = {
    face:  {key:"face",  label:"人脸模型", state:"ready",   seconds:2.1, error:null, hint:""},
    voice: {key:"voice", label:"声纹模型", state:"loading", seconds:null, error:null, hint:""},
    asr:   {key:"asr",   label:"语音转写模型", state:"error",
            error:"FileNotFoundError: 没有这个权重",
            hint:"Whisper 权重应装在 D:/ai-models/whisper"},
  };
  renderModels();
  const mh = $("models").innerHTML;
  ok("三个模型槽都画出来",
     mh.indexOf("人脸模型") >= 0 && mh.indexOf("声纹模型") >= 0
     && mh.indexOf("语音转写模型") >= 0, mh);
  ok("就绪的槽标 ready", mh.indexOf("chip ready") >= 0, mh);
  ok("加载中的槽标 loading（用户要知道它在动）", mh.indexOf("chip loading") >= 0, mh);
  ok("起不来的槽标 bad", mh.indexOf("chip bad") >= 0, mh);
  ok("起不来的模型把**原因**摊在页面上，不是塞进 title",
     mh.indexOf("FileNotFoundError") >= 0 && mh.indexOf("mnote") >= 0, mh);
  ok("还把该去查什么一起说了", mh.indexOf("D:/ai-models/whisper") >= 0, mh);
  ok("给了重试按钮", mh.indexOf("mretry") >= 0, mh);

  // 重试按钮必须**真的接上了**（委托在 #models 上）。桩里 innerHTML 是字符串，
  // 所以只有走 closest 这条路才验得到 —— 这也是页面不用 createElement 的原因
  const before = __CALLS.length;
  const rb = __makeEl("button"); rb.className = "b mretry";
  $("models").dispatch("click", {target: rb});
  await flush();
  ok("点「重试加载」真的会去调 /api/warmup",
     __CALLS.slice(before).some(c => c[1] === "/api/warmup"),
     JSON.stringify(__CALLS.slice(before)));

  // ══ 2. 当前人物 ══
  S.people = [];
  renderPeople();
  ok("一个人都没有时明确说「还没有任何档案」",
     $("people").innerHTML.indexOf("还没有任何档案") >= 0, $("people").innerHTML);

  S.people = [
    {name:"测试员", role:"creator", role_desc:"创生人", nationality:"中国",
     birthday:"1990-05-04", age:36, occupation:"工程师",
     has_face:true, face_takes:5, has_voice:true, voice_takes:3,
     voice_consistency:0.812},
    {name:"半成品", role:"known", role_desc:"普通人",
     has_face:true, face_takes:1, has_voice:false, voice_takes:null},
    {name:"光杆", role:"known", role_desc:"普通人",
     has_face:false, has_voice:false},
  ];
  $("who-input").value = "测试员";
  renderPeople();
  const ph = $("people").innerHTML;
  ok("每个已登记的人一个 chip",
     ph.indexOf("测试员") >= 0 && ph.indexOf("半成品") >= 0 && ph.indexOf("光杆") >= 0);
  ok("当前人物那个 chip 高亮（class on）", ph.indexOf("pchip on") >= 0, ph);
  ok("都录了的人标「脸·声」", ph.indexOf("脸·声") >= 0, ph);
  ok("只录了脸的标「脸」", ph.indexOf(">脸<") >= 0 || ph.indexOf("脸</span>") >= 0, ph);
  ok("什么都没录的标「未录」", ph.indexOf("未录") >= 0, ph);
  ok("datalist 填上了名字（输入时有补全）",
     $("who-list").innerHTML.indexOf("测试员") >= 0, $("who-list").innerHTML);

  // 只有 1 遍声纹的那个人：这一条是「低置信度必须看得见」的入口
  S.people = [{name:"甲", role:"known", role_desc:"普通人",
               has_face:true, has_voice:true, voice_takes:1,
               voice_consistency:null}];
  $("who-input").value = "甲";
  renderPeople();
  ok("声纹只有 1 遍的人，chip 上带「声1」标记",
     $("people").innerHTML.indexOf("声1") >= 0, $("people").innerHTML);

  // ══ 3. 档案摘要 pfInfo ══
  const full = {name:"测试员", age:36, birthday:"1990-05-04", visit_count:4,
                has_face:true, face_takes:5, has_voice:true, voice_takes:3,
                voice_consistency:0.812};
  const ih = pfInfo(full);
  ok("摘要有年龄", ih.indexOf("36") >= 0, ih);
  ok("摘要有生日", ih.indexOf("1990-05-04") >= 0, ih);
  ok("人脸记样本数", ih.indexOf("5") >= 0 && ih.indexOf("样本") >= 0, ih);
  ok("3 遍声纹报遍数", ih.indexOf("3") >= 0 && ih.indexOf("遍") >= 0, ih);
  // ★★ 这一条本轮**反转了**：原来钉的是「3 遍声纹报最低相似度」（0.81 必须
  //   出现）。砍掉它的理由和 agent 侧那条一样：用户拿这个数做不了任何决定，
  //   而"几遍"已经在上一行报过了。
  //   ⚠️ 反转的判据必须紧挨着**上面那条还在的断言** —— 上面那条正是它的探针：
  //   这一段摘要是非空的（真的写出了「声纹 3 遍」），所以下面这条
  //   "没有 0.81" 量的是"砍掉了数字"，不是"整段是空的所以什么数字都没有"。
  ok("  └ 而那个相似度小数不在摘要上了（内部数字给用户没用）",
     ih.indexOf("0.81") < 0 && ih.indexOf("相似度") < 0, ih);

  const one = pfInfo({name:"甲", has_face:true, has_voice:true, voice_takes:1,
                      voice_consistency:null});
  ok("只有 1 遍声纹时摘要直说「低置信度」", one.indexOf("低置信度") >= 0, one);
  ok("那条用 low 样式（琥珀色，不是灰的）", one.indexOf('class="low"') >= 0, one);
  ok("1 遍时不去报一个没有的相似度", one.indexOf("相似度") < 0, one);

  const noface = pfInfo({name:"甲", has_face:false, has_voice:false});
  ok("没录人脸标「未录人脸」", noface.indexOf("未录人脸") >= 0, noface);
  ok("没录声纹标「未录声纹」", noface.indexOf("未录声纹") >= 0, noface);
  ok("空字段不渲染（没有「生日：」后面空着这种行）",
     noface.indexOf("生日") < 0 && noface.indexOf("年龄") < 0, noface);
  ok("空档案返回空串（不是一行空 div）", pfInfo({}) === "" && pfInfo(null) === "");

  // ══ 4. 角色词表：不许每轮轮询把用户选的打回去 ══
  S.roles = {creator:"创生人", admin:"管理员", known:"普通人", enemy:"敌人"};
  renderRoles();
  ok("角色下拉框用的是服务端下发的词表（中文名只该有一份）",
     $("pf-role").innerHTML.indexOf("创生人") >= 0
     && $("pf-role").innerHTML.indexOf("敌人") >= 0, $("pf-role").innerHTML);

  // ★ 探针：往元素里塞一个标记，看第二次调用会不会把它冲掉。
  //   直接比较 innerHTML 字符串是**没有牙齿**的 —— 重建出来的字符串
  //   和原来一模一样，比字符串永远相等
  $("pf-role").innerHTML = "MARK";
  renderRoles();
  ok("词表没变时**不重建**下拉框（否则用户选的会被打回第一项）",
     $("pf-role").innerHTML === "MARK", $("pf-role").innerHTML);

  S.roles = {creator:"创生人", admin:"管理员", known:"普通人"};
  renderRoles();
  ok("词表真的变了要重建（上一条的闸门不是「只画一次」）",
     $("pf-role").innerHTML.indexOf("普通人") >= 0
     && $("pf-role").innerHTML.indexOf("敌人") < 0, $("pf-role").innerHTML);

  // ══ 5. 照片：框的百分比定位 ══
  S.photos = [{
    photo_id: "p1", source: "手机.jpg", width: 1000, height: 500,
    url: "blob:stub/手机.jpg", picked: new Set(),
    faces: [{index:0, bbox:[100, 50, 200, 250], score:0.91},
            {index:1, bbox:[700, 100, 100, 100], score:0.44}],
  }];
  renderPhotos();
  const pl = $("plist").innerHTML;
  ok("照片用本地对象 URL 显示（像素不经过服务端）",
     pl.indexOf("blob:stub/") >= 0, pl.slice(0, 200));
  ok("每张脸一个框", (pl.match(/class="fbox/g) || []).length === 2, pl);
  ok("框按 bbox/图宽 换算成百分比",
     pl.indexOf("left:10.00%") >= 0 && pl.indexOf("top:10.00%") >= 0
     && pl.indexOf("width:20.00%") >= 0 && pl.indexOf("height:50.00%") >= 0, pl);
  ok("第二张脸的框用自己的坐标",
     pl.indexOf("left:70.00%") >= 0 && pl.indexOf("height:20.00%") >= 0, pl);
  ok("框上写了是第几张脸", pl.indexOf("脸 1") >= 0 && pl.indexOf("脸 2") >= 0, pl);
  ok("一张都没选时按钮禁用", $("ph-go").disabled === true);
  ok("计数行写「1 张 · 选中 0」",
     $("ph-note").textContent.indexOf("1 张") >= 0
     && $("ph-note").textContent.indexOf("选中 0") >= 0, $("ph-note").textContent);

  // 走真的事件委托：自己造一个 .fbox，填好 dataset，dispatch 到 #plist
  const fb = __makeEl("button"); fb.className = "fbox";
  fb.dataset.photo = "p1"; fb.dataset.idx = "1";
  $("plist").dispatch("click", {target: fb});
  ok("点一个框会选中它", S.photos[0].picked.has(1) === true);
  ok("选中的框带 on 类（看得见的选中态）",
     $("plist").innerHTML.indexOf('class="fbox on"') >= 0, $("plist").innerHTML);
  ok("选中的框上打了勾", $("plist").innerHTML.indexOf("✓") >= 0);
  ok("选中之后按钮可用了", $("ph-go").disabled === false);
  ok("计数行跟着变", $("ph-note").textContent.indexOf("选中 1") >= 0,
     $("ph-note").textContent);
  ok("pickedFaces 给出的就是 [photo_id, 序号]",
     JSON.stringify(pickedFaces()) === '[["p1",1]]', JSON.stringify(pickedFaces()));

  $("plist").dispatch("click", {target: fb});
  ok("再点一下取消选中", S.photos[0].picked.size === 0);
  ok("取消后按钮又禁用", $("ph-go").disabled === true);

  ok("点一个不存在的框不改任何东西",
     toggleFace("不存在", 0) === false && S.photos[0].picked.size === 0);
  ok("点一个不存在的脸序号不改任何东西",
     toggleFace("p1", 9) === false && S.photos[0].picked.size === 0);

  // 一份照片都没有时不许崩，也不许留残影
  S.photos = [];
  renderPhotos();
  ok("清空照片之后列表是空的", $("plist").innerHTML === "");
  ok("清空照片之后按钮禁用", $("ph-go").disabled === true);

  // ══ 6. 音频：列段 + 挑段 + 「会录成几遍」 ══
  S.uploads = [{
    upload_id: "u1", file: "第一场.m4a", model: "wespeaker.onnx",
    n_segments: 3, truncated: false, picked: new Set(),
    segments: [
      {index:0, text:"你好，今天天气不错", note:"", speech_seconds:1.84,
       speech_ratio:0.92, quality:0.8, ok:true, reason:""},
      {index:1, text:"", note:"没转写出文字（全是静音）", speech_seconds:0.22,
       speech_ratio:0.1, quality:0.05, ok:false, reason:"净语音太短（不到 0.5 秒）"},
      {index:2, text:"我准备出门走走", note:"", speech_seconds:2.10,
       speech_ratio:0.88, quality:0.7, ok:true, reason:""},
    ],
  }];
  renderAudio();
  const al = $("alist").innerHTML;
  ok("文件名列出来了", al.indexOf("第一场.m4a") >= 0, al);
  ok("切了几段 / 几段可选都写清楚",
     al.indexOf("切出 3 段") >= 0 && al.indexOf("可选 2 段") >= 0, al);
  ok("每一段的转写文字都列出来（用户靠它认人）",
     al.indexOf("你好，今天天气不错") >= 0 && al.indexOf("我准备出门走走") >= 0, al);
  ok("没转写出文字的段说清是为什么", al.indexOf("没转写出文字") >= 0, al);
  ok("列了净语音秒数", al.indexOf("1.84s") >= 0 && al.indexOf("2.10s") >= 0, al);
  ok("列了语音占比", al.indexOf("92%") >= 0 || al.indexOf("88%") >= 0, al);
  ok("不合格的段标 off（暗下去）", al.indexOf("seg off") >= 0, al);
  ok("不合格的段的勾选框被禁用", al.indexOf("disabled") >= 0, al);
  ok("不合格的段写清了原因", al.indexOf("净语音太短") >= 0, al);

  ok("还没选段时按钮禁用", $("au-go").disabled === true);
  ok("还没选段时提示怎么操作",
     $("plan").innerHTML.indexOf("还没选段") >= 0, $("plan").innerHTML);

  // 不合格的段点了也不许选上
  const cbo = __makeEl("input"); cbo.dataset.upload = "u1"; cbo.dataset.idx = "1";
  $("alist").dispatch("change", {target: cbo});
  ok("点不合格的段不会选中它", S.uploads[0].picked.size === 0,
     "实际选中 " + S.uploads[0].picked.size + " 段");

  const cb0 = __makeEl("input"); cb0.dataset.upload = "u1"; cb0.dataset.idx = "0";
  $("alist").dispatch("change", {target: cb0});
  ok("点合格的段会选中它", S.uploads[0].picked.has(0) === true);
  ok("选中之后按钮可用了", $("au-go").disabled === false);

  // ★ 决策 1 的钉子：一个文件里点 3 段仍然只算 1 遍
  const cb2 = __makeEl("input"); cb2.dataset.upload = "u1"; cb2.dataset.idx = "2";
  $("alist").dispatch("change", {target: cb2});
  const p1 = plan();
  ok("一个文件里点 2 段：算 1 个文件、2 段",
     p1.files === 1 && p1.segs === 2, JSON.stringify(p1));
  const ptxt = $("plan").innerHTML;
  ok("明说「会录成 1 遍」", ptxt.indexOf("1 遍") >= 0, ptxt);
  ok("明说会被标成低置信度", ptxt.indexOf("低置信度") >= 0, ptxt);
  ok("并告诉用户怎么办（再传别的场次）", ptxt.indexOf("别的场次") >= 0, ptxt);
  ok("低置信度那条用 low 样式", $("plan").className.indexOf("low") >= 0,
     $("plan").className);

  // 再来一个文件 → 2 遍，不再是低置信度
  S.uploads.push({
    upload_id: "u2", file: "第二场.m4a", model: "wespeaker.onnx",
    n_segments: 1, truncated: false, picked: new Set([0]),
    segments: [{index:0, text:"喂喂喂", note:"", speech_seconds:1.5,
                speech_ratio:0.9, quality:0.7, ok:true, reason:""}],
  });
  renderAudio();
  const p2 = plan();
  ok("两个文件：算 2 个文件、3 段", p2.files === 2 && p2.segs === 3,
     JSON.stringify(p2));
  const p2txt = $("plan").innerHTML;
  ok("两个文件时说明遍与遍之间会互相比对",
     p2txt.indexOf("2 遍") >= 0 && p2txt.indexOf("比对") >= 0, p2txt);
  ok("不再是低置信度了", p2txt.indexOf("低置信度") < 0, p2txt);
  ok("计数行写「2 个文件 · 选中 3 段」",
     $("au-note").textContent.indexOf("2 个文件") >= 0
     && $("au-note").textContent.indexOf("选中 3 段") >= 0, $("au-note").textContent);

  S.uploads = [];
  renderAudio();
  ok("清空音频后回到「还没选段」",
     $("plan").innerHTML.indexOf("还没选段") >= 0 && $("au-go").disabled === true);

  // ══ 7. 作业板（现在是个折叠块）══
  // ★ 键名提到**这一节之前**：下面几条要读 localStorage，而 `const` 有
  //   暂时性死区 —— 原来它声明在第 10 节（折叠栏）里，那会儿它在下游，
  //   在这里引用会直接 ReferenceError（本项目在 `let ROLES` 上栽过一次白屏）。
  const FKEY = "pma.fold";

  renderJob(null);
  ok("没有作业时作业板隐藏", $("jobbox").hidden === true);
  ok("没有作业时作业板是空的（不留上次的残影）", $("jobbox").innerHTML === "");

  const job = {label:"采集人脸", name:"测试员", state:"running", seq:1,
               progress:["打开摄像头…", "请正对镜头，连拍 5 张…"],
               message:"", started_at:100.0, finished_at:null};
  renderJob(job);
  const jh = $("jobbox").innerHTML;
  ok("有作业时作业板出现", $("jobbox").hidden === false);
  ok("作业板写清了在做什么", jh.indexOf("采集人脸") >= 0, jh);
  ok("作业板写清了在给谁做", jh.indexOf("测试员") >= 0, jh);
  ok("作业板显示进行中", jh.indexOf("进行中") >= 0, jh);
  ok("作业板显示进度行", jh.indexOf("连拍 5 张") >= 0, jh);

  /* ★★ 这一段本轮**整个换掉了**（原来是"点 × 能收起 / 收起之后下一轮
     轮询不会画回来"那两条）。作业板现在走**折叠契约**，`×` 和
     `S.jobClosed` 那套（"记住被收起的是哪一个作业"）都删了 ——
     两套机制做同一件事时，"收起之后刷新听谁的"没有答案。
     换过来之后行为**更好**，所以下面验的是新契约的两半：
       · 收起状态由折叠栏管 → 同一份 `localStorage`，**F5 之后仍然是收起的**
       · 而**新作业开始时会展开** → 不会"下一个作业悄悄跑在收起的板子里" */
  const jblk = $("jobbox");
  const jhead = () => jblk.firstElementChild;
  ok("作业板现在是个折叠块（点了会塌）",
     jblk.getAttribute("data-fold") === "jobbox" && !!jhead(),
     "data-fold=" + jblk.getAttribute("data-fold"));
  ok("   └ 标题那一行**只剩标题**了（那个 × 删了，两个收起键会打架）",
     jblk.innerHTML.indexOf('class="vx"') < 0, jblk.innerHTML.slice(0, 160));
  ok("   └ 探针：那段 innerHTML 真的写出了东西（不是空串）",
     jblk.innerHTML.indexOf("vtitle") >= 0 && jblk.innerHTML.indexOf("测试员") >= 0);

  jhead().dispatch("click", {});
  ok("点标题 → 作业板收起", jblk.classList.contains("collapsed"));
  ok("   └ 收起状态写进了 localStorage（F5 之后还在）",
     __STORE[FKEY] === JSON.stringify(["jobbox"]), String(__STORE[FKEY]));

  renderJob(job);
  ok("同一轮轮询不会把它画回来（内容重写了，折叠状态仍由折叠栏说了算）",
     jblk.classList.contains("collapsed") && jblk.hidden === false,
     "collapsed=" + jblk.classList.contains("collapsed"));

  // ★ 新作业 → **一定展开**。不压过那个页面级偏好，就会出现
  //   "下一个作业悄悄跑在一个收起的板子里、用户什么都没看见"。
  renderJob(Object.assign({}, job, {started_at:200.0}));
  ok("★ 换来一个新作业 → 自动展开（不然新作业会在收起的板子里跑完）",
     !jblk.classList.contains("collapsed"), String(__STORE[FKEY]));
  ok("   └ 而且 localStorage 里那条也清了（不是只改了 class）",
     __STORE[FKEY] === "[]", String(__STORE[FKEY]));

  renderJob(null);
  ok("没有作业时作业板隐藏（且不再记着「上一个作业」）",
     jblk.hidden === true);
  renderJob(job);
  ok("   └ 再来一个作业它照样出现、不残留收起状态",
     jblk.hidden === false && !jblk.classList.contains("collapsed"));

  renderJob({label:"录入声纹", name:"甲", state:"error", seq:2,
             progress:[], message:"没录上：麦克风被别的程序占着",
             started_at:300.0, finished_at:301.0});
  const eh = $("jobbox").innerHTML;
  ok("失败时显示「失败」和原因",
     eh.indexOf("失败") >= 0 && eh.indexOf("麦克风被别的程序占着") >= 0, eh);
  ok("失败那条用 bad 样式（红）", eh.indexOf("vmsg bad") >= 0, eh);

  renderJob({label:"录入声纹", name:"甲", state:"ok", seq:3, progress:[],
             message:"已记住 甲 的声音（3 遍）", started_at:400.0,
             finished_at:412.0});
  ok("成功那条用 good 样式", $("jobbox").innerHTML.indexOf("vmsg good") >= 0);

  // ══ 8. 轮询**不许**碰表单（实测撞出来的那个 bug） ══
  //    ★ 这条的探针是"打到一半的字还在不在"。没有它的话，`refresh()` 里
  //      顺手写的那句 `loadProfile()` 会把用户正在输入的国籍、选好的生日
  //      每 2 秒打回上一次保存的值 —— 而服务端数据一直是对的，
  //      没有任何一条断言会响
  $("who-input").value = "测试员";
  $("pf-nat").value = "打到一半的国籍";
  $("pf-bday").value = "1991-01-01";
  $("pf-notes").value = "打到一半的备注";
  await refresh();
  ok("轮询之后，用户打到一半的国籍还在", $("pf-nat").value === "打到一半的国籍",
     "实际「" + $("pf-nat").value + "」—— 被服务端那份覆盖了");
  ok("轮询之后，用户选好的生日还在", $("pf-bday").value === "1991-01-01",
     "实际「" + $("pf-bday").value + "」");
  ok("轮询之后，用户打到一半的备注还在", $("pf-notes").value === "打到一半的备注",
     "实际「" + $("pf-notes").value + "」");
  ok("但只读的摘要行**要**跟着刷新",
     $("pf-info").innerHTML.indexOf("36") >= 0, $("pf-info").innerHTML);
  ok("摘要行认得出这是已有档案", $("pf-note").textContent === "已有档案",
     $("pf-note").textContent);

  // 换人时**才**把服务端那一份铺进表单
  fillProfile({name:"乙", role:"admin", nationality:"日本",
               birthday:"1988-08-08", occupation:"教师", notes:"备注",
               has_face:true, has_voice:false});
  ok("换人时表单被铺成那个人的档案",
     $("pf-nat").value === "日本" && $("pf-bday").value === "1988-08-08",
     $("pf-nat").value + " / " + $("pf-bday").value);
  ok("换人时角色也跟着走", $("pf-role").value === "admin", $("pf-role").value);
  ok("换人时摘要行换成新那个人（未录声纹）",
     $("pf-info").innerHTML.indexOf("未录声纹") >= 0, $("pf-info").innerHTML);

  // ══ 9. 转义 ══
  ok("esc 转义尖括号和引号",
     esc('<img src="x" onerror=\'y\'>') ===
     "&lt;img src=&quot;x&quot; onerror=&#39;y&#39;&gt;", esc('<img>'));
  ok("esc 把 undefined/null 变成空串", esc(null) === "" && esc(undefined) === "");
  ok("名字里带引号也不会把 HTML 撕开",
     esc('a"b') === "a&quot;b", esc('a"b'));
  S.people = [{name:'<b>坏人</b>', role:"known", has_face:false, has_voice:false}];
  $("who-input").value = "";
  renderPeople();
  ok("人名里的 HTML 被转义（不是原样塞进页面）",
     $("people").innerHTML.indexOf("<b>坏人</b>") < 0
     && $("people").innerHTML.indexOf("&lt;b&gt;") >= 0, $("people").innerHTML);

  // ══ 10. 折叠栏 ══
  // 行为那一半在这里验（点标题塌下去、记得住、坏数据不崩）；
  // 「页面上到底哪几块、各自的第一个子元素是什么」那一半在 Python 侧
  // 用标记匹配验（见 structural_checks）—— DOM 桩不解析 HTML，量不了那个。
  // （`FKEY` 在第 7 节之前就声明了 —— 作业板那一节也要读它。）
  ok("桩里有真的折叠块（数量与页面上的 data-fold 一致）",
     __FOLD_IDS.length > 0 && __FOLD_IDS.length === __STUB_CONFIG.folds.length,
     "块数 " + __FOLD_IDS.length);

  const blk = (id) => document.getElementById(id);
  const head = (id) => blk(id).firstElementChild;

  ok("默认全展开（localStorage 里什么都没有）",
     __FOLD_IDS.every((id) => !blk(id).classList.contains("collapsed")),
     __FOLD_IDS.filter((id) => blk(id).classList.contains("collapsed")).join(","));

  const first = __FOLD_IDS[0];
  head(first).dispatch("click", {});
  ok("点标题 → 这块收起", blk(first).classList.contains("collapsed"));
  ok("   └ 收起状态写进了 localStorage",
     __STORE[FKEY] === JSON.stringify([first]),
     String(__STORE[FKEY]) + "（桩必须真的存，否则「记得住」这条验的是空气）");
  ok("   └ 标题带上 aria-expanded=false",
     head(first).getAttribute("aria-expanded") === "false",
     String(head(first).getAttribute("aria-expanded")));
  ok("   └ 只收起这一块，别的块不受影响",
     __FOLD_IDS.slice(1).every((id) => !blk(id).classList.contains("collapsed")));

  head(first).dispatch("click", {});
  ok("再点一次 → 展开回来", !blk(first).classList.contains("collapsed"));
  ok("   └ localStorage 里也清了", __STORE[FKEY] === "[]", String(__STORE[FKEY]));

  // 键盘：标题 tabIndex=0，回车/空格都能切
  ok("标题可聚焦（tabIndex 0）", head(first).tabIndex === 0);
  head(first).dispatch("keydown", {key: " ", preventDefault(){}});
  ok("空格键也能收起", blk(first).classList.contains("collapsed"));
  head(first).dispatch("keydown", {key: "Enter", preventDefault(){}});
  ok("回车键能展开回来", !blk(first).classList.contains("collapsed"));

  // ★ 「关掉窗口再打开还记得」—— 真页面就是重新加载一次，这里靠
  //   **重新跑一次 initFolds** 来模拟。它同时证明 initFolds 读的是
  //   存起来的值，而不是某个只在内存里活着的变量。
  __STORE[FKEY] = JSON.stringify([__FOLD_IDS[1]]);
  initFolds();
  ok("重新加载后记住了收起的是哪一块（读的是存下来的值，不是内存）",
     blk(__FOLD_IDS[1]).classList.contains("collapsed")
     && !blk(first).classList.contains("collapsed"),
     String(__STORE[FKEY]));
  // 上一条同时钉住"重复 initFolds 不会把监听器绑两遍"——绑两遍的话
  // 点一下会切换两次，看起来就是**点了没反应**
  head(first).dispatch("click", {});
  ok("重复装载之后再点，仍然只切换一次（监听器没被绑两遍）",
     blk(first).classList.contains("collapsed"));
  head(first).dispatch("click", {});

  // 坏数据：不能崩、不能把页面带白屏，最坏的结果是「这次没记住」
  for (const bad of ["{不是数组", '"字符串"', '{"a":1}', "null"]) {
    __STORE[FKEY] = bad;
    let threw = false;
    try { initFolds(); } catch (e) { threw = true; }
    ok("坏数据（" + bad + "）时不抛异常、全部展开",
       !threw && __FOLD_IDS.every((id) => !blk(id).classList.contains("collapsed")),
       threw ? "抛了" : "有块被收起了");
  }

  // ══ 11. 「念这一句」 ══
  // ★ 用户原话（上一轮）：「录声纹我要说什么我也不知道啊」—— 在这之前这句话
  //   **从来没进过浏览器**（enroll() 的 prompt 默认 None = 既不提示也不等）。
  //
  // ★★ 用户原话（本轮）：「包括那个录入声纹那句话，最好是我点了要录入的时候
  //   再展示」。所以**这一节整节反转了** —— 上一版这里钉的判据是
  //   「$("say").hidden === false」（常驻）。
  //
  //   ⚠️ 反转的不只是判据，是**那条理由**：上一版那条断言的名字写着
  //   「隐藏 = 用户还是不知道念什么」。那个担心现在**没有消失**，是换了个
  //   位置被接住的 —— 按钮下面那行「按「麦克风录声纹」，这里会告诉你要念哪一句」
  //   （在 structural_checks 里钉着，见那儿的「句子藏起来之后的唯一路标」）。
  //   判据可以改，**但那条担心必须有新的承担者**，否则这一节就是在
  //   "把绿改成另一种绿"的同时悄悄丢掉一件事。
  //
  //   ⚠️ 判据取的是**作业快照**，不是"用户点过了"这个前端标志。标志在两个
  //   情形下会骗人：请求其实失败了（409 / 麦克风被独占）却照样显示一句没人念
  //   的话；按一下 F5 句子就没了。作业快照是服务端给的，这两个情形它都答得对。
  await refresh();
  ok("★ 没有作业在跑时，句子不显示（用户本轮要求：点了要录入才展示）",
     $("say").hidden === true);

  renderSay({kind: "voice", state: "running"});
  ok("★ 录声纹的作业跑起来之后，句子才出现",
     $("say").hidden === false
     && $("say-text").textContent.indexOf("今天天气") >= 0,
     $("say-text").textContent);
  ok("   └ 遍数是真的（不是硬编码的三遍）",
     $("say-head").textContent.indexOf("3 遍") >= 0, $("say-head").textContent);

  renderSay({kind: "face", state: "running"});
  ok("★ 采脸的作业跑起来时**不**显示（采脸不用念句子）", $("say").hidden === true);

  renderSay({kind: "voice", state: "ok"});
  ok("★ 作业跑完 / 报错之后不显示（那时已经不用再念了）", $("say").hidden === true);

  // 老后端不下发这个字段时：不显示空框，而不是显示一个空句子
  const savedSay = S.say;
  S.say = "";
  renderSay({kind: "voice", state: "running"});
  ok("服务端没下发句子时整块隐藏（不留一个空框）", $("say").hidden === true);

  S.say = "换一句";
  S.takes = 2;
  renderSay({kind: "voice", state: "running"});
  ok("换了配置页面上跟着换（句子与遍数都不在页面里写死）",
     $("say-text").textContent === "换一句"
     && $("say-head").textContent.indexOf("2 遍") >= 0,
     $("say-head").textContent);
  S.say = savedSay;

  report(out);
})().catch(e => {
  console.log("FAIL 脚本抛异常 :: " + (e && e.stack ? e.stack : e));
  console.log("__END__ 1 0");
});
"""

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


def structural_checks():
    """页面**本身**的检查（跟跑不跑得起来无关的那几条）"""
    from src.web.enroll_page import render_page

    html = render_page()

    # ── 零外部请求 ──
    # 这个程序是用来录入隐私素材的，页面上任何一个外部请求都会让
    # 「素材不出这台机器」那句话站不住。所以这里是**硬性**的
    bad = []
    for pat in ("http://", "https://", "//cdn", "<link", "@import",
                "srcset=", "fonts.googleapis", "unpkg", "jsdelivr"):
        if pat in html:
            bad.append(pat)
    check("页面零外部请求（无 CDN / 字体 / 外链）", not bad,
          "出现了：" + "、".join(bad))

    # ── 两个页面共用主题，而不是各抄一份 ──
    check("配色变量来自 theme.py（不是抄了一份）",
          html.count("--cyan:#00ffc8") == 1)
    check("角色取色来自 theme.py（ROLE_COLORS 只有一份）",
          html.count("const ROLE_COLORS") == 1)
    check("没有重复声明 roleColor（const 重名会白屏）",
          html.count("function roleColor") == 1)

    # ── 反复 render 必须一致（拼装是纯字符串，不该有状态） ──
    check("render_page() 两次结果相同", render_page() == html)

    # ── 服务端不给页面嵌入向量的机会 ──
    check("页面里没有任何「向量」字样（特征只该在 Python 侧）",
          "vector" not in html and "embedding" not in html.lower())

    # ── 姓名只有一处 ──
    check("页面里只有一个姓名字段（两个就会是两个不一样的名字）",
          html.count('id="who-input"') == 1
          and html.count('id="pf-name"') == 0)

    # ── 星号不是 Markdown ──
    # ★ 只看**真正会渲染出来的那一段标记**：`<style>` / `<script>` /
    #   HTML 注释（`<!-- -->`）里的内容都是给读代码的人看的，里面写
    #   `**重点**` 无害（这个项目里到处都是）。剩下的那一段里的每个字符，
    #   用户都会在窗口里看到 —— 页面第一版就在三处提示里写了 `**内存**`，
    #   会原样显示成星号。
    markup = re.sub(r"<style>.*?</style>", "", html, flags=re.S)
    markup = markup.split("<script>")[0]
    # ★ 剥注释是这一条**自己的**风险：一个没闭合的 `<!--` 会把后面整段
    #   可见内容一起吃掉，而"剥掉之后没有星号"照样成立 —— 那正是本项目
    #   反复栽过的"判据被自己弄空了"。所以先钉住注释是配对的。
    check("HTML 注释是配对的（不配对的注释会吃掉后面的可见内容）",
          markup.count("<!--") == markup.count("-->"),
          f"<!-- {markup.count('<!--')} 个 / --> {markup.count('-->')} 个")
    markup = re.sub(r"<!--.*?-->", "", markup, flags=re.S)
    check("页面上没有任何 Markdown 星号（会原样显示给用户）", "**" not in markup,
          "在 " + str([l.strip()[:60] for l in markup.splitlines()
                       if "**" in l][:3]) + " 这几行")

    # ── 句子藏起来之后的**唯一路标** ──
    # ★ 「念这一句」改成作业驱动（点了才显示）之后，页面上就再没有"要念什么"
    #   的痕迹了。用户按下去能看见句子，可他**怎么知道按下去会有句子**？
    #   上一版那句话是常驻的，这个问题不存在；这一版它是**新引入的**，
    #   所以必须有个东西接住它 —— 就是按钮下面那一行。
    # ⚠️ 判据是**这一整句原话在标记里**，不是"有没有 sayhint 这个类"：
    #   类名只是挂样式用的，改文案时类名不动，而**改文案恰恰是这里唯一
    #   会出事的地方**（把话说得看不懂）。同理也不写成"包含『麦克风』"这种
    #   半句判据 —— 半句匹配在把整句删掉、只留两个词时照样绿。
    check("★ 按钮下面写着「按『麦克风录声纹』，这里会告诉你要念哪一句」"
          "（句子藏起来之后的唯一路标）",
          "这里会告诉你要念哪一句" in markup and "麦克风录声纹" in markup,
          "标记里找不到这句指路的话 —— 用户不会知道按下去会出句子")
    # ○ 探针：上面那条量的是**标记**，而标记是剥过 script/style/注释的。
    #   探针证明剥完还剩东西（否则"有这句话"和"没有"都是灰的）。
    check("  └ 探针：剥完注释与样式之后标记里量得出东西",
          'id="lv-voice"' in markup and len(markup) > 3000,
          f"剥后 {len(markup)} 字符")

    # ── 五个区域必须**显式**落在自己的行上 ──
    # ★ 这一条钉的是**病因没了**，不是"看起来对了" —— 必须说清楚：
    #   DOM 桩**量不了布局**（它没有盒模型），所以没有任何自动测试能验
    #   "底部按钮真的没被裁掉"。这条能验的是：`body` 再也**不依赖**
    #   "子元素个数 = 行轨条数"了。
    #
    #   原来坏在哪：`grid-template-rows:auto auto auto minmax(0,1fr) auto`
    #   配上 5 个直接子元素，而 `#msg:empty{display:none}` 会把 #msg 从
    #   grid 流里摘掉 —— 后面两项整体上提一格，main 落进 auto 行（不再吃
    #   剩余空间）、footer 落进 1fr 行，再被 `body{overflow:hidden}` 从底部
    #   无声裁掉。所以判据取的是"显式放置"，而不是任何一个高度数字。
    areas = re.search(r"grid-template-areas:\s*([^;]+);", html)
    check("body 用 grid-template-areas 显式放置五个区域",
          bool(areas), "还在靠行轨条数对齐子元素个数")
    if areas:
        named = re.findall(r'"([a-z-]+)"', areas.group(1))
        want = ["head", "who", "msg", "main", "foot"]
        check(f"  五个区域一行一个：{want}",
              named == want, f"实际 {named}")
        # 每个区域都要**真的**被某个选择器认领，否则那一行是空的、
        # 对应元素落回自动放置 —— 那就等于没写
        for area, sel in (("head", "header"), ("who", "#whobar"),
                          ("msg", "#msg"), ("main", "main"),
                          ("foot", "footer")):
            check(f"  {sel} 认领了 grid-area:{area}",
                  re.search(rf"{re.escape(sel)}\{{[^}}]*grid-area:{area}",
                            html) is not None,
                  f"{sel} 没有 grid-area:{area} —— 那一行是空的")
        check("○ 探针：`#msg:empty{display:none}` 还在（上面那条防的正是它）",
              "#msg:empty{display:none}" in html,
              "它不在了的话，这一整组断言防的东西就不存在了")

    # ── 折叠块：**页面标记**这一半（行为那一半在 node 里验） ──
    # ★ 数块走 `_htmlscan.fold_ids()`（**一处实现**，`test_theme.py` 和
    #   `test_page_overlay.py` 用的是同一份）。直接在这个 html 上
    #   findall 会把注释和样式段里的那个串也算成块 —— 见 `_htmlscan.py`
    #   的文件头（那里记着实测：本文件曾被数成 2 个，真值是 4 个）。
    import _htmlscan

    folds = _htmlscan.fold_ids(html)
    check("五个折叠块都在标记上写了 data-fold（本轮新加的是作业板）",
          folds == ["sec-person", "sec-photo", "sec-audio", "live", "jobbox"],
          f"实际 {folds}")
    check("  └ 作业板也在里面（它就是「少一套机制」那件事的落点）",
          "jobbox" in folds and 'id="jobbox" data-fold="jobbox"' in html)
    check("○ 探针：折叠的共用实现确实在页面里（FOLD_JS 的两个函数）",
          "function initFolds(" in html and "const FOLD_KEY" in html)
    check("折叠的 CSS 在页面里（收起时隐藏正文的规则）",
          "[data-fold].collapsed > :not(:first-child){display:none}" in html)

    return html


def main():
    print("录入页面真执行测试（node + DOM 桩）")
    print("=" * 60)

    html = structural_checks()
    # 上面那几条是 Python 侧查的（不经过 node），报总数时要把它们算进来
    n_py = len(_results)
    scripts = extract_scripts(html)
    if "function renderPhotos" not in scripts or "function plan(" not in scripts:
        print("❌ 没从页面里抽到 renderPhotos / plan —— 抽取逻辑或页面结构变了")
        return 1
    print(f"  抽到内联脚本 {len(scripts)} 字符")

    # 折叠块的 id **从真页面里摘**，不手写：页面上少一个 data-fold，
    # 桩里就少一块，那条计数断言会红。手写一份的话，"页面上删掉一个块"
    # 这件事两个地方会一起忘掉。
    fold_ids = re.findall(r'data-fold="([^"]+)"', html)
    cfg = CONFIG_JS.replace("__FOLDS__", json.dumps(fold_ids))

    js = (cfg + "\n" + STUB.read_text(encoding="utf-8") + "\n"
          + scripts + "\n" + REPORT_JS + "\n" + ASSERTIONS)
    TMP.write_text(js, encoding="utf-8")

    try:
        proc = subprocess.run(
            ["node", str(TMP)], capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=60,
        )
    except FileNotFoundError:
        print("  ⊘ 跳过：没装 node（这个脚本没法用字符串匹配替代 —— "
              "它验的是框画在哪儿、算出来几遍）")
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

    print("\n" + "=" * 60)
    # ★★ `all(_results)` 这一半是**补上去的**，补的是一个真洞：
    #    原来判据只有 `passed == total and total + n_py == len(_results)`，
    #    而 `passed`/`total` 是 **node 报的**数。Python 侧 `check(..., False)`
    #    照样往 `_results` 里追一个 False，长度对得上、node 那边也全过 ——
    #    于是**一条 Python 侧的断言红了，脚本却退出码 0**。
    #    实测形状（scripts/_breakrun.py 的 `msg_shift_back`）：屏幕上明明打着
    #    `  ✗ body 用 grid-template-areas …`，退出码却是 0。
    #    ⇒ 判据必须同时看**结果**，不能只看**账**对不对。
    if passed == total and total + n_py == len(_results) and all(_results):
        print(f"✅ 全部通过：{passed + n_py}/{total + n_py}"
              f"（页面结构 {n_py} + 真执行 {total}）")
        return 0
    n_fail = (total - passed) + (n_py - sum(_results[:n_py]))
    print(f"❌ 失败 {n_fail} 项：通过 {passed + sum(_results[:n_py])}"
          f"/{total + n_py}（真执行 {passed}/{total} + 页面结构 "
          f"{sum(_results[:n_py])}/{n_py}）")
    return 1


if __name__ == "__main__":
    sys.exit(main())
