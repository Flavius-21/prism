globalThis.__STUB_CONFIG = {ids: ["stage", "feed", "overlay", "riskbar", "riskbar-lv", "riskbar-why", "riskbar-x", "side", "status", "situation", "vclues-wrap", "vclues", "vclues-note", "hearing", "vroster", "vwho", "vrec", "vtest", "vsay", "vsay-head", "vsay-text", "vreply-wrap", "vreply", "vreply-note", "vjob", "ask", "log", "askform", "q", "send", "subjects", "events", "roster", "who", "reg", "plist", "person", "modules", "foot", "pf-back", "pf-name", "pf-role", "pf-nat", "pf-bday", "pf-occ", "pf-notes", "pf-face", "pf-voice", "pf-save", "pf-cancel", "pf-msg"], folds: ["status", "situation", "hearing", "ask", "subjects", "person", "modules"]};
/* 极简 DOM 桩 —— 让 page.py 的内联脚本能在 node 里跑起来
 *
 * ## 为什么需要它
 *
 * 这个项目里页面 JS 一直是**没有任何测试**的（CLAUDE.md 写着"没有 headless
 * 浏览器可用"，所以浏览器验收只能靠人眼）。结果是：`drawDetections` 里少了
 * 一行 `el.id = key`，框变成"建了立刻删"，屏幕上永远没有框 ——
 * 而 test_web.py 那 100 多项断言**全绿**，因为它只对源码做字符串匹配。
 *
 * 字符串匹配能验"代码里写了什么"，验不了"跑起来会怎样"。
 * 这个桩补的就是后者：把脚本真跑一遍。
 *
 * ## 实现要点
 *
 * - `id` 用 setter 注册到 REG 里，所以 `getElementById` 的行为和真 DOM 一致：
 *   **不赋 id 的元素查不到** —— 这正是上面那个 bug 的机理，桩必须忠实还原它，
 *   否则桩会把 bug 遮掉，等于白写
 * - `querySelector(".tag")` 懒建一个稳定的子元素（对应真实 DOM 里那个 span）
 * - 不实现布局，`getBoundingClientRect` 返回固定尺寸
 *
 * ## 两个页面共用这一个桩
 *
 * 2026-09-14 起，独立录入程序的页面（`enroll_page.py`）也要跑真执行测试。
 * **元素工厂只有这一份** —— 它的价值全在 `id` 那个 setter 上（"忘了赋 id
 * 就查不到"），复制一份出来就一定会漂移，而漂移掉的恰恰是它抓 bug 的能力。
 *
 * 各页不同的那几样（页面里有哪些 id、`fetch` 返回什么、有哪些折叠块）走
 * `__STUB_CONFIG`：
 *
 *     globalThis.__STUB_CONFIG = {ids: [...], folds: [...],
 *                                 fetch: async (url) => ({...})};
 *
 * **必须在这一行之前设好** —— 桩是加载时就建元素的。不设就走下面这套默认值
 * （agent 的 POI 页面），所以 `test_page_overlay.py` 一行都不用改。
 */

const CFG = globalThis.__STUB_CONFIG || {};

const REG = {};

function makeEl(tagName) {
  const el = {
    tagName: (tagName || "div").toUpperCase(),
    _id: "",
    className: "",
    innerHTML: "",
    textContent: "",
    value: "",
    hidden: false,
    disabled: false,
    checked: false,
    type: "",
    parentNode: null,
    children: [],
    dataset: {},
    style: {},
    _listeners: {},
    _tag: null,
    _attrs: {},

    /* 属性表。折叠栏（`data-fold`）靠它认块，所以桩里必须有 ——
       没有的话 `getAttribute` 是 undefined，调一下整段脚本就抛异常了。 */
    getAttribute(k) {
      return Object.prototype.hasOwnProperty.call(this._attrs, k)
        ? this._attrs[k] : null;
    },
    /* ★ `data-*` 属性要**同步到 `dataset`**，因为真 DOM 就是那样的：
       `data-open-person="测试员"` 读出来是 `el.dataset.openPerson`。
       不同步的话，页面里那句 `b.dataset.openPerson` 拿到 undefined ——
       「画面中的人」卡片上「打开档案」那条路径**在桩里根本走不通**
       （点了没反应，而测试全绿），又是"桩把被测代码遮掉"那一种。
       驼峰化规则照 DOM 规范：`-x` → `X`。 */
    setAttribute(k, v) {
      this._attrs[k] = String(v);
      const m = /^data-([a-z-]+)$/.exec(k);
      if (m) this.dataset[m[1].replace(/-([a-z])/g, (_, c) => c.toUpperCase())] =
        String(v);
    },
    removeAttribute(k) {
      delete this._attrs[k];
      const m = /^data-([a-z-]+)$/.exec(k);
      if (m) delete this.dataset[m[1].replace(/-([a-z])/g, (_, c) => c.toUpperCase())];
    },

    // 真 DOM 里 `children` 只含元素，这个桩也不放文本节点，所以是同一个东西
    get firstElementChild() { return this.children.length ? this.children[0] : null; },

    // id 必须走 setter：赋了 id 才进注册表，getElementById 才查得到。
    // 这是本桩最要紧的一处 —— 它让「忘了赋 id」这个 bug 能被复现出来
    get id() { return this._id; },
    set id(v) { this._id = v; if (v) REG[v] = this; },

    classList: {
      _s: new Set(),
      add(c) { this._s.add(c); },
      remove(c) { this._s.delete(c); },
      contains(c) { return this._s.has(c); },
      toggle(c, force) {
        const on = force === undefined ? !this._s.has(c) : !!force;
        if (on) this._s.add(c); else this._s.delete(c);
        return on;
      },
    },

    addEventListener(t, fn) {
      (this._listeners[t] = this._listeners[t] || []).push(fn);
    },
    removeEventListener() {},
    dispatch(t, ev) {
      for (const fn of (this._listeners[t] || [])) fn(ev || {});
    },

    appendChild(c) {
      this.children.push(c); c.parentNode = this;
      if (c._id) REG[c._id] = c;      // 重新挂回树上 = 又能被 getElementById 找到
      return c;
    },
    removeChild(c) {
      const i = this.children.indexOf(c);
      if (i >= 0) this.children.splice(i, 1);
      c.parentNode = null;
      /* ★ 拿掉了就要从注册表里**退出** —— 真 DOM 的 `getElementById` 只在
         **文档树**里找，一个被 remove() 掉的元素是查不到的。原来这里不退出，
         于是 `drawDetections` 的清理循环把框 remove 掉之后，下一帧
         `getElementById("b1")` **又把它找了回来**（一个已经不在画面上的元素）
         → 判定为"复用" → 不再 appendChild → **画面上一个框都没有**。
         症状是测试里 `overlay.children[0]` 是 undefined，而页面代码本身没错。
         ⇒ 桩比真 DOM **宽容**的地方，会同时造出假红和假绿（这一处造的是假红；
         `closest` 写死 null 那次造的是假绿）。 */
      if (c._id && REG[c._id] === c) delete REG[c._id];
    },
    remove() { if (this.parentNode) this.parentNode.removeChild(this); },

    querySelector(sel) {
      if (sel === ".tag") {
        if (!this._tag) { this._tag = makeEl("span"); this._tag.className = "tag"; }
        return this._tag;
      }
      return null;
    },
    querySelectorAll() { return []; },

    /* 沿 parentNode 往上找，支持三种写法：`#id`、`.class`（按 className 的**词**
       匹配，真 DOM 的语义）、`[属性名]`。不支持选择器组合（`a.b`、`x > y`），
       页面里也没人用。

       ★ 原来这里写死 `return null`，于是 `e.target.closest(".vx")` 永远是 null ——
         进度板的 × 按钮在桩里**点不动**，那条"关掉之后不许自己长回来"的断言
         会变成一条永远不触发的空断言。桩把被测代码遮掉，比没有桩更糟。

       ★ 2026-09-14 补 `[属性名]`：事件委托那几处用的是
         `e.target.closest("[data-open-person]")`（「画面中的人」卡片上的
         「打开档案」）和 `closest("[data-person]")`（SUBJECTS 里的名字）。
         不支持的话它们**永远返回 null** ⇒ 点击静默无反应 ⇒
         测试全绿而按钮在真页面里是死的 —— 又一次"假绿"，和上面那次同一种病。
         ⚠️ 只支持**单个属性**，不带值（`[data-x="y"]` 这种还没人用）。 */
    closest(sel) {
      const byId = sel.startsWith("#");
      const byAttr = /^\[([a-zA-Z-]+)\]$/.exec(sel);
      const want = sel.replace(/^[.#]/, "");
      let n = this;
      while (n) {
        if (byId ? n.id === want
                 : byAttr ? n.getAttribute(byAttr[1]) !== null
                 : String(n.className || "").split(/\s+/).includes(want)) return n;
        n = n.parentNode;
      }
      return null;
    },
    focus() {}, blur() {}, click() {},
    scrollIntoView() {},
    getBoundingClientRect() { return { width: 0, height: 0, left: 0, top: 0 }; },
  };
  return el;
}

// 画面里真实存在的元素（默认 = agent 的 POI 页面）
const IDS = CFG.ids || ["feed", "stage", "overlay", "status", "subjects", "modules",
             "events", "log", "foot", "askform", "q", "send", "reg",
             "who", "person", "pf-name", "pf-role", "pf-nat", "pf-bday",
             "pf-occ", "pf-notes", "pf-face", "pf-save", "pf-cancel", "pf-msg",
             "hearing", "vroster", "vwho", "vrec", "vtest", "vjob",
             "vsay", "vsay-head", "vsay-text", "vreply", "vreply-note",
             "situation", "riskbar", "riskbar-lv", "riskbar-why", "riskbar-x"];
for (const id of IDS) { const e = makeEl("div"); e.id = id; }

/* 折叠块（`data-fold`）。
 *
 * ★ 结构**照真页面的契约搭**：第一个子元素是标题、其余是正文。
 *   这是桩唯一能给的东西 —— 它不解析 HTML，所以"页面里到底哪几块、
 *   各自的第一个子元素是什么"这件事桩量不了。
 *   于是分工是：**Python 那侧盯标记**（每个该折叠的块上真的有
 *   `data-fold`，且 id 与这里喂进来的这份对得上），**node 这侧盯行为**
 *   （点了会折叠、记得住、坏数据不崩）。两边都写清楚，免得下一个人
 *   以为这里验过页面结构。
 *
 * 块 id 由测试从 render_page() 的输出里**摘出来**再喂进来，不是手写的 ——
 * 从 HTML 上删掉一个 `data-fold`，这里的块数就跟着少，那条计数断言会红。 */
const FOLD_IDS = CFG.folds || [];
// 给断言用（两个页面测试都数它）。走 globalThis 而不是再声明一个 const ——
// 断言文件是同一条脚本的后半段，`const` 重名会直接 SyntaxError。
globalThis.__FOLD_IDS = FOLD_IDS;
for (const fid of FOLD_IDS) {
  const b = makeEl("section");
  b.id = fid;
  b.setAttribute("data-fold", fid);
  const head = makeEl("h2"); head.className = "foldhead";
  const body = makeEl("div"); body.className = "foldbody";
  b.appendChild(head); b.appendChild(body);
}

// 影像尺寸：alignOverlay 要靠它算出实际显示矩形，给 0 会让它直接 return null。
// ★ 这两个 id 只有 POI 页面有，所以要判空 —— 录入页面的 `stage` 是别的意思
//   （它是人脸框的定位父元素），给了尺寸反而会让那边的断言看起来通过了
const feed = REG["feed"];
if (feed) {
  feed.naturalWidth = 1280;
  feed.naturalHeight = 720;
  feed.clientWidth = 1280;
  feed.clientHeight = 720;
}
const stage = REG["stage"];
if (stage) {
  stage.clientWidth = 1280;
  stage.clientHeight = 720;
}

globalThis.document = {
  getElementById: (id) => REG[id] || null,
  createElement: (t) => makeEl(t),
  addEventListener() {},
  querySelector: () => null,
  // 只支持 `[属性名]` 这一种选择器 —— 折叠栏用的就是它。
  // ★ 不能"顺手"返回空数组了事：折叠栏的全部行为都挂在这个查询上，
  //   返回空 = 一条断言都不会触发，而看起来是全绿（本项目栽过：
  //   `closest` 写死 null 让"关掉之后不许长回来"变成一条永远不触发的空断言）
  querySelectorAll: (sel) => {
    const m = /^\[([a-zA-Z-]+)\]$/.exec(String(sel));
    if (!m) return [];
    return Object.values(REG).filter((e) => e.getAttribute(m[1]) !== null);
  },
  body: makeEl("body"),
};

/* localStorage 桩。**原来没有**，所以折叠栏的状态持久化在桩里根本跑不了。
 *
 * ★ 它必须**真的存**（不是 no-op）："关了窗口再打开还记得"这条行为，
 *   全靠读回来那一步。写个什么都不做的桩，等于把被测代码的关键一半遮掉 ——
 *   本项目对这种桩的判词是"桩把 bug 遮掉，比没有桩更糟"。
 *   所以读回来的路径也验得到，并留 `__STORE` 给测试直接塞坏数据。 */
const STORE = CFG.store || {};
globalThis.localStorage = {
  getItem: (k) => (Object.prototype.hasOwnProperty.call(STORE, k) ? STORE[k] : null),
  setItem: (k, v) => { STORE[k] = String(v); },
  removeItem: (k) => { delete STORE[k]; },
  clear: () => { for (const k of Object.keys(STORE)) delete STORE[k]; },
};
globalThis.__STORE = STORE;
globalThis.window = {
  addEventListener() {},
  matchMedia: () => ({ matches: false, addEventListener() {} }),
};
// 真页面里 `location.host` 会出现在 foot 那一行（"当前窗口是哪个地址"）。
// 缺了它 renderState 会抛 ReferenceError —— 而那个异常会从断言代码里
// 冒出去，整个断言脚本**一条都不跑**（本项目栽过：扫描器写错时红的是
// "脚本抛异常"，而真正被违反的那条断言根本没机会执行）。
globalThis.location = { host: "127.0.0.1:8765" };
globalThis.setInterval = () => 0;
globalThis.clearInterval = () => {};
globalThis.setTimeout = (fn) => { try { fn(); } catch (e) {} return 0; };
globalThis.EventSource = class {
  constructor(url) { this.url = url; this.onmessage = null; this.onerror = null; }
  close() {}
};
const DEFAULT_FETCH = async (url) => ({
  ok: true,
  json: async () => {
    if (String(url).includes("/api/people")) {
      return { people: [{ name: "测试员", role: "creator", role_desc: "创生人",
                          nationality: "中国", age: 36, occupation: "工程师" }] };
    }
    return {
      camera: { state: "live", running: true, resolution: [1280, 720],
                fps: 30, seq: 1, has_frame: true, subscribers: 1 },
      vision: { running: true, model_loaded: true, stats: {}, present: [] },
      // 听觉那一份也要给：页面启动时就会 pollState() 一次，
      // 缺了它 renderHearing 会走进"状态拿不到"的分支（那是给真故障用的），
      // 于是这个桩里所有听觉断言都在测错误路径
      hearing: { running: true, uptime: 1.0,
                 microphone: { state: "live", device_name: "桩麦克风",
                               device_index: 0 },
                 wake_words: ["你好"], model_loaded: true,
                 voiceprint_model: "桩声纹模型", registered: 1,
                 stats: {}, last: null,
                 frame_ms: { p50: 0, p95: 0, max: 0 },
                 thresholds_placeholder: "" },
      voice_job: null,
      // 「念这一句」由 /api/state 下发（见 src/web/app.py）。默认这一份是
      // agent 的 POI 页面用的，所以要给 —— 缺了它 renderSentence 会走
      // "老后端没这个字段"那条分支（整块隐藏），于是所有句子断言都在测错误路径
      enroll_sentence: "今天天气不错，我准备出门走走",
      enroll_takes: 3,
      conversation: {}, home: [], roles: [], events: [], modules: [],
    };
  },
});
globalThis.fetch = CFG.fetch || DEFAULT_FETCH;
globalThis.__REG = REG;
globalThis.__makeEl = makeEl;


"use strict";

/* ══════════════════════════════════════════════════════════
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
}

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

/* ══════════════════════════════════════════════════════════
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
}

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


function report(out) {
  let pass = 0;
  for (const line of out) {
    console.log(line);
    if (line.startsWith("OK ")) pass++;
  }
  console.log("__END__ " + out.length + " " + pass);
}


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
