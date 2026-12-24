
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
  // 折叠块。**id 从真的页面 HTML 里摘出来**（见 main() 里的 ["sec-person", "sec-photo", "sec-audio", "live", "jobbox"]），
  // 不是手写的 —— 从页面上删掉一个 data-fold，这里就跟着少一个块，
  // 那条计数断言会红。
  folds: ["sec-person", "sec-photo", "sec-audio", "live", "jobbox"],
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
}/* ══════════════════════════════════════════════════════════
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
