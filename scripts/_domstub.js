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
