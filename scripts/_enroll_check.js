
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
  jobClosed: null,    // 被用户收起过的那个作业的 started_at
  busy: false,        // 正在上传，按钮要禁掉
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

function renderModels(){
  const el = $("models");
  if (!el) return;
  const keys = Object.keys(S.models).sort();
  el.innerHTML = keys.map((k) => {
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
  if (!bad.length) return;
  const note = document.createElement("div");
  note.className = "mnote";
  note.innerHTML = bad.map((k) => {
    const m = S.models[k];
    return "<span>" + esc(m.label) + "：" + esc(m.error || "")
         + (m.hint ? "　（" + esc(m.hint) + "）" : "") + "</span>";
  }).join("") + '<button class="b" type="button" id="mretry">重试加载</button>';
  el.appendChild(note);
  const btn = $("mretry");
  if (btn) btn.addEventListener("click", warmup);
}

async function warmup(){
  setMsg("info", "正在重新加载模型…");
  const r = await post("/api/warmup", {});
  if (r.data && r.data.models) { S.models = r.data.models; renderModels(); }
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
    bits.push("<span>声纹 <b>" + esc(p.voice_takes || "已录") + "</b> 遍"
              + (p.voice_consistency != null
                 ? " · 最低相似度 <b>" + fmt(p.voice_consistency) + "</b>" : "")
              + "</span>");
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
      return '<button type="button" class="fbox' + (on ? " on" : "")
           + '" data-photo="' + esc(ph.photo_id) + '" data-idx="' + f.index
           + '" title="脸 ' + (f.index + 1) + " · 检测分数 " + fmt(f.score) + '"'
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
  setMsg("ok", "已录入 " + d.name + " 的人脸："
               + (d.takes || []).length + " 个样本"
               + (d.consistency != null
                  ? "，样本之间最低相似度 " + fmt(d.consistency) : "")
               + "。");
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
  setMsg("ok", "已记住 " + d.name + " 的声音：" + n + " 遍"
               + (d.low_confidence
                  ? " · 低置信度（只有 1 遍，没得比对 —— 以后认人的把握会小一些）"
                  : (d.consistency != null
                     ? "，遍与遍之间最低相似度 " + fmt(d.consistency) : ""))
               + "。");
  clearAudio();
  await refresh();
}

/* ══════════════════════════════════════════════════════════
   现场采集：作业 + 轮询
   ══════════════════════════════════════════════════════════ */
const JOB_ZH = {running: "进行中", ok: "完成", error: "失败"};

function renderJob(job){
  const box = $("jobbox");
  if (!box) return;
  S.jobSeen = job;          // 收起按钮要知道收的是哪一个（见那一处）
  if (!job){ box.hidden = true; box.innerHTML = ""; S.jobClosed = null; return; }
  /* 用户收起之后，**下一轮轮询不许把它画回来** —— 不记住"哪个作业被关过"
     的话，2 秒后它自己就长回来了，看起来就是关不掉 */
  if (S.jobClosed === job.started_at){ box.hidden = true; return; }

  const prog = job.progress || [];
  box.hidden = false;
  box.innerHTML =
    '<div class="vhead"><span class="vtitle">' + esc(job.label || "现场采集")
    + " · " + esc(JOB_ZH[job.state] || job.state) + "</span>"
    + '<button type="button" class="vx" title="收起">×</button></div>'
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
}

async function startLive(which){
  const name = who();
  if (!name){ setMsg("err", "先填姓名 —— 录脸和录声纹都要知道记在谁名下。"); return; }
  const path = which === "face" ? "/api/live/face" : "/api/live/voice";
  setMsg("info", which === "face"
    ? "正在启动摄像头，请正对镜头…" : "请准备念三遍（终端窗口里也有提示）…");
  const r = await post(path, {name: name});
  if (!r.ok || r.data.status !== "ok"){
    setMsg("err", r.data.error || "起不来。");
    return;
  }
  S.jobClosed = null;
  renderJob(r.data.job);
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
  renderJob(d.jobs);
  refreshSummary();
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

  $("lv-face").addEventListener("click", () => startLive("face"));
  $("lv-voice").addEventListener("click", () => startLive("voice"));
  $("jobbox").addEventListener("click", (e) => {
    const t = e.target && e.target.closest ? e.target.closest(".vx") : null;
    if (!t) return;
    const cur = S.jobSeen;
    S.jobClosed = cur ? cur.started_at : true;
    $("jobbox").hidden = true;
  });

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
