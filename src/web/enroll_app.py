"""独立人物档案录入程序 —— **自己的** FastAPI 应用（端口 8766）

## 为什么不能直接复用 `src/web/app.py`

`app.py` 是 **agent 的一部分**，它一 import 就会把整个 agent 拉进来：
`src.modules.hearing`（单例，持有 Whisper 和声纹编码器）、
`src.modules.vision`（单例，持有摄像头和人脸引擎）、`src.conversation`、
`src.modules.manager`。在独立程序里 import 它 = **在自己的进程里再建一套
单例**：同一台机器上两份模型、两个摄像头句柄。而摄像头在 Windows 上是
**独占**的，于是表现成"agent 开着的时候，录入程序说摄像头打不开"。

所以这个文件自己组一个 app：自己的模型槽、自己的暂存、自己的作业槽。
**共用的只有真正无状态的那几样** —— 三个录入流水线本身
（`enroll.py` / `face_flow.py`）、`MemoryStore`、`ttlcache`、`app_window`
的纯函数。那是"同一件事只有一处实现"该覆盖的范围；把 agent 的单例也
拖过来不是。

## 三个模型槽：粘性错误 + 后台预热

insightface + Whisper + 声纹，冷启动合计好几秒。**不能让用户对着一个
空窗口猜**：所以页面一打开就后台预热，每个槽的状态（冷/加载中/就绪/失败）
在 `/api/state` 里，界面显示"模型加载中"。

**"粘性"是指失败之后不再自动重试。** 模型加载失败通常是环境问题
（权重不在、依赖缺），重试一百次结果一样，而每次重试都要卡住一个请求
几秒钟 —— 表现成"网页一直在转圈"。失败状态一直留着，直到用户显式点
"重试"（`/api/warmup`），那时才清掉错误重来一次。

## 上传走 raw body

Starlette 的 `max_part_size` 和 `spool_max_size` **都是 1MB**
（`starlette/formparsers.py`），手机拍的 3MB 照片会被它直接拒掉，
而且溢出时会 spool 到 **C 盘 TEMP**（这台机器 C 盘只剩十几 GB）。
所以上传一律 `POST` 原始字节 + `X-File-Name` 头，不走 multipart。
附带好处：**不需要 `python-multipart`** 这个依赖。

大小上限在这边**流式**数着（`MAX_UPLOAD_BYTES`），不是先整个收下来再量。

## 只留特征，原件从来没写过盘

- 照片：`cv2.imdecode(bytes)`，字节在 `inspect_photo` 返回后就没有第二个引用
- 音频：`av.open(io.BytesIO(...))`，同上

程序里**没有任何一行写素材文件**。缓存里躺着的是嵌入（几百个 float），
不是像素也不是 PCM。`data/` 下不会出现"用户上传的图片/tmp 目录"。
"""

import threading
import time
import traceback
import uuid
from urllib.parse import unquote

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

from src.memory.store import PERSON_ROLES, check_role, store
# ★ 这两样**故意复用 agent 的**：绑哪个地址是个决定（`127.0.0.1`，
#   硬编码，绝不放宽），"端口通不通"是个判据。两处各写一份的话，
#   某天有人把 agent 改成绑别处，这个程序会**静默地**绑到老地方。
from src.modules.web_ui import BIND_HOST, port_in_use
from src.ttlcache import TtlCache
from src.web.jobs import JobSlot

#: 独立程序的端口。**必须与 agent 的 8765 错开** —— 撞上的话两个程序
#: 会互相把对方判成"已在运行"，而用户看到的是"双击没反应"。
#: `scripts/test_enroll_web.py` 里有一条断言盯着这两个数不相等。
DEFAULT_PORT = 8766

#: 一次上传的上限。照片 20MB 够任何手机原图，音频 60 分钟 16k 单声道
#: 也就 115MB —— 但这边只收"一段话"，30MB 足够，而且超了要**说清楚**
#: 而不是让进程吃掉内存。
MAX_UPLOAD_BYTES = 30 * 1024 * 1024

#: 音频暂存的存活时间与上限。与照片那份（`face_flow.PHOTO_TTL_SECONDS`）
#: 同一个量级：用户传完音频可能先去填个人信息表单，隔一会儿才回来点段。
AUDIO_TTL_SECONDS = 1800.0
MAX_CACHED_UPLOADS = 24


# ══════════════════════════════════════════════════════════
# 模型槽
# ══════════════════════════════════════════════════════════

class ModelSlot:
    """一个懒加载的模型。**加载失败是粘性的**（见文件头）。

    状态：`cold` → `loading` → `ready` / `error`。
    `error` 之后 `get()` 直接抛同一句话，**不会**每次请求都重试一遍。
    """

    def __init__(self, key, label, loader, hint=""):
        self.key = key
        self.label = label
        self._loader = loader
        self._hint = hint               # 失败时告诉用户该去查什么
        self._lock = threading.Lock()
        self._value = None
        self._error = None
        self._state = "cold"
        self._seconds = None

    @property
    def state(self):
        return self._state

    def get(self):
        """拿到模型。没加载过就**当场加载**（会阻塞几秒）。失败抛 RuntimeError。

        ★ 整段在锁里：两个请求同时进来时，第二个会等第一个加载完，
          然后拿到同一份 —— 而不是各自加载一份（两份模型 = 两倍内存，
          而且两边算出来的向量来自不同实例，难以解释）。
        """
        with self._lock:
            if self._value is not None:
                return self._value
            if self._error is not None:
                raise RuntimeError(self._error)

            self._state = "loading"
            t0 = time.monotonic()
            try:
                value = self._loader()
            except Exception as e:                                  # noqa: BLE001
                self._error = f"{type(e).__name__}: {e}"
                self._state = "error"
                raise RuntimeError(self._error) from e
            self._value = value
            self._seconds = round(time.monotonic() - t0, 1)
            self._state = "ready"
            return value

    def warm(self):
        """后台预热。已经在跑、已经好了、或者**已经失败过**就什么都不做。

        Returns:
            True 表示真的起了一个加载线程
        """
        if self._state in ("loading", "ready", "error"):
            return False
        t = threading.Thread(target=self._warm_main, name=f"warm-{self.key}",
                             daemon=True)
        t.start()
        return True

    def _warm_main(self):
        try:
            self.get()
        except Exception:                                           # noqa: BLE001
            # 预热失败是**正常路径**（模型不在 / 依赖缺），错误已经记在
            # `self._error` 里、界面会显示。这里再往 stderr 打一遍是给
            # 排查问题的人看的（启动器的终端能看到）
            traceback.print_exc()

    def retry(self):
        """把粘性的失败清掉，允许再加载一次。**只由用户显式动作触发。**"""
        with self._lock:
            if self._state == "ready":
                return False
            self._error = None
            self._state = "cold"
        return self.warm()

    def status(self):
        return {"key": self.key, "label": self.label, "state": self._state,
                "seconds": self._seconds, "error": self._error,
                "hint": self._hint if self._state == "error" else ""}


def _load_face_engine():
    """人脸引擎。★ `app()` 是**真的把模型加载起来**那一步 ——
    `make_engine()` 只是构造对象，不调它的话第一次上传会等好几秒。"""
    from src.vision.face_flow import make_engine

    engine = make_engine()
    engine.app()
    return engine


def _load_voice_embedder():
    from src.audio.voiceprint import SpeakerEmbedder

    emb = SpeakerEmbedder()
    emb.ensure_loaded()
    return emb


def _load_asr():
    from src.audio.asr import asr

    asr.ensure_loaded()
    return asr


#: 三个模型槽。**全局唯一** —— 每个进程一份。
#:
#: `hint` 是给用户看的"该去查什么"：模型加载失败时，光说
#: "FileNotFoundError" 是没用的，要说出"权重在哪、怎么装"。
MODELS = {
    "face": ModelSlot(
        "face", "人脸模型",
        _load_face_engine,
        "人脸权重应装在 D:/ai-models/insightface（见 scripts/check_vision_env.py）",
    ),
    "voice": ModelSlot(
        "voice", "声纹模型",
        _load_voice_embedder,
        "声纹权重应装在 D:/ai-models/voiceprint（见 scripts/check_audio_env.py）",
    ),
    "asr": ModelSlot(
        "asr", "语音转写模型",
        _load_asr,
        "Whisper 权重应装在 D:/ai-models/whisper（见 scripts/check_audio_env.py）",
    ),
}


def warm_all():
    """三个都预热。返回真的起了线程的那几个的 key。"""
    return [k for k, m in MODELS.items() if m.warm()]


# ══════════════════════════════════════════════════════════
# 暂存（只留特征）
# ══════════════════════════════════════════════════════════

#: 照片：`photo_id` → 每张脸的嵌入 + 框。与 `face_flow.PhotoCache` 同一套规则，
#: 因为它们共享 `TtlCache`（见那个文件头）。
def _new_photo_cache():
    from src.vision.face_flow import PhotoCache

    return PhotoCache()


photos = _new_photo_cache()

#: 音频：`upload_id` → 那个文件切出的每一段（含嵌入）。
#:
#: ★ 键是 **upload_id**，不是文件名。文件名会撞（`take1.m4a` 传两次），
#:   而 `enroll_from_picked` 是按文件分的遍 —— 撞名会让两个**内容不同**的
#:   上传合成一遍（少算），也会让同一个文件传两次算成两遍（多算、自证）。
#:   两个方向都是静的，所以显示名在下面单独去重。
audio = TtlCache(max_items=MAX_CACHED_UPLOADS, ttl=AUDIO_TTL_SECONDS)

#: 显示名去重用的计数。只存字符串，一个会话几十个，不用回收。
_name_counts = {}
_name_lock = threading.Lock()


def unique_upload_name(name):
    """同一个文件名第 2 次上传时给它起个不重名的**显示名**。

    计数是**只增不减**的：缓存过期之后名字也不会被回收，所以一个会话里
    不可能出现两个同名的上传。代价是"第 3 次上传"这种名字会留在历史里，
    而那正是我们想要的 —— 显示名唯一是 `enroll_from_picked` 按文件分遍
    这条规矩的前提。
    """
    with _name_lock:
        n = _name_counts.get(name, 0) + 1
        _name_counts[name] = n
    return name if n == 1 else f"{name}（第 {n} 次上传）"


# ══════════════════════════════════════════════════════════
# 作业槽 / 应用
# ══════════════════════════════════════════════════════════

#: 现场采集（摄像头拍脸 / 麦克风录声纹）的作业槽。
#: 骨架在 `src/web/jobs.py`，**为什么没和 app.py 那份合并**写在那个文件头。
jobs = JobSlot("现场采集")

app = FastAPI(title="人物档案录入", docs_url=None, redoc_url=None)


def _model_or_error(key):
    """取模型；没起来就返回一句给用户看的话。返回 `(模型或 None, 消息)`。"""
    try:
        return MODELS[key].get(), ""
    except RuntimeError as e:
        return None, f"{MODELS[key].label}没起来：{e}"


def _log(text):
    """三条入库流水线打出来的那些行，**唯一的出口**。

    ★ 三处调用点共用这一个名字，所以"日志去哪"是一个看得见、也能被测试
      接手的地方（`scripts/test_enroll_web.py` 把它接到一个 list 上）。

      不共用一个出口的后果是实测撞到的：流水线自己也往控制台打
      `  ✗ 静音.wav：这段音频里没切出人声` —— 和断言结果**长得一模一样**，
      混在同一份输出里时，`scripts/_breakrun.py` 会把日志当成变红的断言
      报出来（"改了 A，红的是 B"）。
    """
    print(text)


#: 入库流水线返回里**不出进程**的键。
#:
#: `enroll_from_faces` / `enroll_from_picked` 的返回里都带一个 `vector`
#: （几百个 float）。页面上没有任何地方需要它 —— 它已经进了库。
#: 发到浏览器只是让「特征不出这台机器」多一个例外，而例外正是这种东西
#: 的失效方式：先是"就这一处没关系"，然后每一处都变成这一处。
_HIDDEN_KEYS = ("vector", "embedding")


def _public(result):
    """把结果里不该出门的键摘掉 —— **任何一层**（见 `_HIDDEN_KEYS`）。

    ★★ 「任何一层」这四个字是实打实撞出来的。第一版只摘**顶层**：

        return {k: v for k, v in (result or {}).items() if k not in _HIDDEN_KEYS}

    于是 `enroll_from_faces` 顶层那个 `vector` 是挡住的，而它 `takes` 里
    每一条**自己又带一个 `embedding`**（`face_flow.py` 的 `picked.append`），
    于是 `/api/face/enroll` 每次成功都抛
    `TypeError: Object of type ndarray is not JSON serializable` ——
    也就是**点人脸永远 500**。

    这个 bug 的形状值得记：**挡泄漏的规则，深度必须覆盖得住泄漏所在的那一层**。
    只挡顶层时，"顶层干净"和"整个响应干净"看起来是一回事，而它们不是。
    断言那边同样栽了一次：`"vector" not in body` 从来都是绿的，
    而真正的泄漏在 `body["takes"][0]["embedding"]` 里躺着。
    """
    if isinstance(result, dict):
        return {k: _public(v) for k, v in result.items()
                if k not in _HIDDEN_KEYS}
    if isinstance(result, (list, tuple)):
        return [_public(v) for v in result]
    return result


async def _read_body(request, limit=MAX_UPLOAD_BYTES):
    """把请求体读进来，**边读边数**。

    ★ 不能用 `await request.body()`：那是"先整个收下来再看多大"，
      于是一个 2GB 的请求会先把内存吃掉再被拒。流式数着才能在超限时
      当场停手。

    Raises:
        ValueError: 超过上限（调用方翻成 413）
    """
    chunks, total = [], 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > limit:
            raise ValueError(
                f"文件超过 {limit // (1024 * 1024)}MB，这边不处理这么大的。"
                f"照片压一下，音频剪一段再传"
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _file_name(request):
    """从 `X-File-Name` 头取文件名（**只用于显示和日志**）。

    ★ 前端要 `encodeURIComponent` 之后放进去，这里 `unquote` 回来 ——
      HTTP 头是 latin-1 的，直接塞中文文件名会在传输层就被拒或者变成乱码。
      另一条路是让文件名走查询参数，但那会把中文暴露在 URL 里（日志、
      浏览器历史都会记），没有必要。

    ★ 只取**最后一段**：这个名字永远不参与任何路径拼接（程序里没有任何
      写素材文件的地方），但日志里出现 `../..` 这种东西只会让人去查
      一个不存在的漏洞。取 basename 是"让它一眼就是文件名"。
    """
    raw = unquote(request.headers.get("x-file-name") or "")
    raw = raw.replace("\\", "/").rsplit("/", 1)[-1].strip()
    return raw[:120] or "未命名"


# ══════════════════════════════════════════════════════════
# 页面与状态
# ══════════════════════════════════════════════════════════

@app.get("/", response_class=HTMLResponse)
async def index():
    from src.web.enroll_page import render_page

    return HTMLResponse(render_page())


@app.get("/api/state")
async def state():
    """模型状态 + 已登记的人。页面每 2 秒拉一次（和 agent 那边同一节奏）。"""
    # ★ 这个 import 写在函数里，与这个文件里其他几条流水线一致：模块级的
    #   import 会把整条音频栈拉进进程，而这个程序启动时要先把窗口开出来
    #   （见文件头对"启动快"的说明）。`plan()` 只读配置、**不加载模型**，
    #   所以这一步不影响"模型由 /api/warmup 控制冷启动"那件事。
    from src.audio import enroll as enroll_mod

    plan = enroll_mod.plan()
    return {
        "models": {k: m.status() for k, m in MODELS.items()},
        "jobs": jobs.snapshot(),
        "people": store.list_people(),
        # ★ 下发的是一份 `{代码: 中文名}` 的**拷贝**，不是 `list(键)` ——
        #   页面要显示的是「创生人」而不是「creator」，而中文名只该在
        #   Python 这边有一份（页面自己写一份中文词表就会漂移）。
        #   拷一份是因为它会被 json 序列化，别让页面里的东西改到全局词表
        "roles": dict(PERSON_ROLES),
        # 端口号给界面显示用 —— 出问题时用户要能说出"是哪个程序"
        "port": DEFAULT_PORT,
        # ★ 「念这一句」：录声纹时要念的那句话和遍数，**由服务端下发**。
        #   在这之前，这句话从来没进过浏览器 —— `ENROLL_SENTENCE` 唯一的
        #   出口是 `enroll()` 的 `prompt` 回调，而这个调用点没传
        #   （不传 = 既不提示也不等）。用户只看到「第 1/3 遍」，
        #   屏幕上没有任何地方说要念什么。
        #   页面里**不写死**：写死就会和 `src/audio/enroll.py` 那句漂移。
        "enroll_sentence": plan["sentence"],
        "enroll_takes": plan["takes"],
    }


@app.post("/api/warmup")
async def warmup():
    """后台预热三个模型。可以重复调；**失败过的会重试一次**（见 ModelSlot.retry）。"""
    started = []
    for key, slot in MODELS.items():
        if slot.state == "error" and slot.retry():
            started.append(key)
        elif slot.warm():
            started.append(key)
    return {"status": "ok", "started": started,
            "models": {k: m.status() for k, m in MODELS.items()}}


# ══════════════════════════════════════════════════════════
# 个人信息
# ══════════════════════════════════════════════════════════

@app.get("/api/person/{name}")
async def get_person(name: str):
    p = store.get_person(name)
    if not p:
        return JSONResponse({"status": "error", "error": f"没有「{name}」的档案"},
                            status_code=404)
    return p


@app.post("/api/person")
async def save_person(payload: dict):
    """保存个人信息。**不采脸、不录音** —— 那两条各走自己的接口。

    ★ 与 agent 的 `/api/person` 的差别就在这里：那个接口把"采脸"和"写档案"
      绑成一次操作（因为它的入口是"拍下这个人并记档"）。这个程序的路数是
      "先攒素材、再一次性入库"，三个区互不依赖，所以这里只写档案。

    ★ 先 `upsert_person` 再 `set_person_profile`：档案表的写入口要求人已经
      存在。反过来"只填个人信息、还没录脸没录音"也是成立的（用户可能就是想
      先记下这个人的名字和生日）。
    """
    data = payload or {}
    name = (data.get("name") or "").strip()
    if not name:
        return JSONResponse({"status": "error", "error": "需要姓名"},
                            status_code=400)

    # ★ 校验必须**在建档之前**。顺序反过来（先 upsert 再校验）的后果是
    #   角色填错时"报错了，但名字已经进库了" —— 用户下次打开列表会看到
    #   一个只有名字、没有档案的人，而且想不起来是哪一步造的。
    #   校验用的是 store 里那一份，不在这里重写一遍词表。
    try:
        role = check_role(data.get("role"))
    except ValueError as e:
        return JSONResponse({"status": "error", "error": str(e)}, status_code=400)

    store.upsert_person(name)
    try:
        store.set_person_profile(
            name,
            role=role,
            nationality=data.get("nationality"),
            birthday=data.get("birthday"),
            occupation=data.get("occupation"),
            notes=data.get("notes"),
        )
    except ValueError as e:
        # 角色已经在上面校验过了，所以**现在**这里接不到东西。留着是因为
        # `set_person_profile` 的契约里写着它会抛 ValueError —— 将来它多校验
        # 一个字段时，这里仍然返回 400（"你填的不对"）而不是 500（"程序坏了"），
        # 而这两句话对用户的处置完全不同
        return JSONResponse({"status": "error", "error": str(e)}, status_code=400)

    return {"status": "ok", "profile": store.get_person(name)}


# ══════════════════════════════════════════════════════════
# 照片：上传 → 框 → 点选 → 入库
# ══════════════════════════════════════════════════════════

@app.post("/api/photo")
async def upload_photo(request: Request):
    """一张照片的字节 → 人脸框。**嵌入留在这边**，出去的只有框和 photo_id。

    前端拿 `photo_id` 换它本地那个 `File` 对象的像素（`URL.createObjectURL`），
    所以用户看到的图自始至终没离开过浏览器。
    """
    from src.vision.face_flow import inspect_photo

    try:
        data = await _read_body(request)
    except ValueError as e:
        return JSONResponse({"status": "error", "error": str(e)}, status_code=413)

    if not data:
        return JSONResponse({"status": "error", "error": "没有收到文件内容"},
                            status_code=400)

    engine, msg = _model_or_error("face")
    if engine is None:
        return JSONResponse({"status": "error", "error": msg}, status_code=503)

    r = inspect_photo(data, engine=engine, cache=photos, source=_file_name(request))
    out = {"status": "ok" if r["ok"] else "error", **r}
    if not r["ok"]:
        out["error"] = r["reason"]          # 见 `face_enroll` 里那段说明
    return JSONResponse(out, status_code=200 if r["ok"] else 400)


@app.post("/api/face/enroll")
async def face_enroll(payload: dict):
    """用户点选的那几张脸 → 人脸特征入库。

    `selections` 是 `[[photo_id, 框序号], ...]`，**顺序就是用户点的顺序**。
    """
    from src.vision.face_flow import enroll_from_faces

    data = payload or {}
    name = (data.get("name") or "").strip()
    if not name:
        return JSONResponse({"status": "error", "error": "需要姓名"},
                            status_code=400)

    selections = []
    for item in data.get("selections") or []:
        try:
            selections.append((str(item[0]), int(item[1])))
        except (TypeError, ValueError, IndexError):
            return JSONResponse(
                {"status": "error",
                 "error": f"选中的框格式不对：{item!r}（要 [photo_id, 序号]）"},
                status_code=400)

    engine, msg = _model_or_error("face")
    if engine is None:
        return JSONResponse({"status": "error", "error": msg}, status_code=503)

    r = enroll_from_faces(selections, name, cache=photos, model=engine.model,
                          log=_log)
    # ★ 失败时**同时**给 `error` 和 `reason`（同一个字符串）。两条流水线
    #   （音频/照片）自己的字段叫 `reason`，而这一层的其他 endpoint 一律用
    #   `error` —— 页面只读一个键就够了，不必按 endpoint 记住哪个是哪个。
    out = {"status": "ok" if r["ok"] else "error", **_public(r)}
    if not r["ok"]:
        out["error"] = r["reason"]
    return JSONResponse(out, status_code=200 if r["ok"] else 400)


# ══════════════════════════════════════════════════════════
# 音频：上传 → 转写 → 点段 → 入库
# ══════════════════════════════════════════════════════════

@app.post("/api/audio")
async def upload_audio(request: Request):
    """一个音频文件 → **一段一行**（转写文字 + 净语音秒数），嵌入留在这边。

    一次传一个文件，传几个就是几次请求。这样界面上可以传一个看一眼、
    再传下一个 —— 而"要凑够三遍"这件事由用户自己看着办（三遍之间的一致性
    闸门就是靠它们互相印证，凑不齐只会被标低置信度，不会被冒充）。
    """
    from src.audio import enroll as enroll_mod

    try:
        data = await _read_body(request)
    except ValueError as e:
        return JSONResponse({"status": "error", "error": str(e)}, status_code=413)

    if not data:
        return JSONResponse({"status": "error", "error": "没有收到文件内容"},
                            status_code=400)

    embedder, msg = _model_or_error("voice")
    if embedder is None:
        return JSONResponse({"status": "error", "error": msg}, status_code=503)
    asr, msg = _model_or_error("asr")
    if asr is None:
        return JSONResponse({"status": "error", "error": msg}, status_code=503)

    display = unique_upload_name(_file_name(request))
    result = enroll_mod.preview_audio([(display, data)], embedder=embedder,
                                      asr=asr, log=_log)

    if not result["ok"]:
        # 一个文件都没切出段（解不开 / 没语音）。**不缓存** —— 存一个
        # 没有任何段的条目只会占着上限
        return JSONResponse({"status": "error",
                             "error": result["reason"],
                             "files": enroll_mod.preview_for_ui(result)["files"]},
                            status_code=400)

    upload_id = uuid.uuid4().hex[:12]
    audio.put(upload_id, {
        # ★ `file` 存的是**已经去过重的显示名**，`enroll_from_picked`
        #   按它分遍。见 `unique_upload_name`。
        "file": display,
        # 产出这些向量的模型名：**入库时必须用它**，不要现读配置 ——
        # 配置可能在上传之后被改过（与 `face_flow.enroll_from_faces`
        # 的 `model=` 同一条理由）
        "model": result["model"],
        "segments": result["files"][0]["segments"],
    })

    ui = enroll_mod.preview_for_ui(result)
    return {"status": "ok", "upload_id": upload_id,
            "file": display, "model": result["model"],
            "segments": ui["files"][0]["segments"],
            "n_segments": result["files"][0]["n_segments"],
            "truncated": result["files"][0]["truncated"]}


@app.post("/api/voice/enroll")
async def voice_enroll(payload: dict):
    """用户点选的那些段 → 声纹入库。

    `picks` 是 `[[upload_id, 段序号], ...]`。
    """
    from src.audio import enroll as enroll_mod

    data = payload or {}
    name = (data.get("name") or "").strip()
    if not name:
        return JSONResponse({"status": "error", "error": "需要姓名"},
                            status_code=400)

    rows, missing, models = [], [], set()
    for item in data.get("picks") or []:
        try:
            uid, idx = str(item[0]), int(item[1])
        except (TypeError, ValueError, IndexError):
            return JSONResponse(
                {"status": "error",
                 "error": f"选中的段格式不对：{item!r}（要 [upload_id, 序号]）"},
                status_code=400)

        entry = audio.get(uid)
        if entry is None:
            missing.append(uid)
            continue
        seg = next((s for s in entry["segments"] if s["index"] == idx), None)
        if seg is None:
            missing.append(f"{uid}#{idx}")
            continue
        models.add(entry["model"])
        # ★ 构建**新字典**，不就地改缓存里那一条（`preview_for_ui` 的
        #   docstring 里那条规矩：`del row["vector"]` 会毁掉缓存）
        rows.append({**seg, "file": entry["file"]})

    if not rows:
        # 「过期了」和「一段都没选」是**两件不同的事**：前者要重新传，
        # 后者要他去点一下
        why = ("选中的音频已经过期了（超过 %d 分钟没动过）—— 重新传一次"
               % int(AUDIO_TTL_SECONDS // 60)) if missing else "一段都没选"
        return JSONResponse({"status": "error", "error": f"{why}。没有入库。"},
                            status_code=400)

    # ★ 模型名从**缓存里那一条**取（产出这些向量的那个），不现读配置。
    #
    #   而且**必须是同一个**：用户可能先传了一段，然后去改了
    #   `voiceprint.model` 再传第二段 —— 两份向量来自不同模型，它们之间的
    #   余弦是**没有意义的数**（`store` 的 `model` 列存在的唯一理由就是
    #   挡住这件事）。这种时候一律拒绝，不要挑一个名字写进去。
    if len(models) > 1:
        return JSONResponse(
            {"status": "error",
             "error": f"选中的片段来自**不同的声纹模型**（{'、'.join(sorted(models))}）"
                      f"—— 它们之间的相似度没有意义。把同一批素材重新传一遍"
                      f"再来。"},
            status_code=400)
    model = models.pop()

    r = enroll_mod.enroll_from_picked(rows, name, model=model, log=_log)
    out = {"status": "ok" if r["ok"] else "error", **_public(r)}
    if not r["ok"]:
        out["error"] = r["reason"]          # 理由同上一个 endpoint
    if missing:
        out["missing"] = missing
    return JSONResponse(out, status_code=200 if r["ok"] else 400)


# ══════════════════════════════════════════════════════════
# 现场采集（作业 + 轮询）
# ══════════════════════════════════════════════════════════

@app.post("/api/live/face")
async def live_face(payload: dict):
    """摄像头拍脸 → 入库。**后台作业**：连拍要一两秒，同步返回会让页面僵住。"""
    name = ((payload or {}).get("name") or "").strip()
    if not name:
        return JSONResponse({"status": "error", "error": "需要姓名"},
                            status_code=400)
    engine, msg = _model_or_error("face")
    if engine is None:
        return JSONResponse({"status": "error", "error": msg}, status_code=503)

    # → kind 是**机器判据**，网页拿它决定"要不要显示要念的那一句"。
    #   采脸不用念，所以是 "face"（而不是不给 —— 不给的话 kind 是 None，
    #   那条判断靠的是"不等于 voice"，多一个 None 形状要人记）。
    ok, result = jobs.start("采集人脸", _live_face_work, name=name, kind="face")
    if not ok:
        return JSONResponse({"status": "error", "error": result}, status_code=409)
    return {"status": "ok", "job": result}


def _live_face_work(job, log):
    """拍脸作业。**用完就把摄像头关掉。**

    这条程序不是监控程序：用户填表单的时候摄像头不该一直开着（LED 亮着、
    设备句柄被占着，agent 那边就打不开了）。所以是"开 → 拍 → 关"。
    """
    from src.modules.camera import camera
    from src.vision.face_flow import FACE_CAPTURE_SHOTS, capture_from_camera

    engine = MODELS["face"].get()
    name = job["name"]

    # ★ 「我们打开的才由我们关」：`camera.start()` 在摄像头**已经开着**时
    #   返回 True（幂等），那时关掉它就等于把别人的画面掐了。这条程序目前
    #   是唯一的摄像头使用者，所以这个分支现在跑不到 —— 但写成
    #   `finally: camera.stop()` 就等于把一个"将来会咬人"的假设焊死了。
    was_running = camera.running

    log("打开摄像头…")
    ok, msg = camera.start()
    if not ok:
        # ★ 摄像头打不开最常见的原因是**被别的程序占着**（agent 的视觉模块
        #   正开着），而不是设备坏了。这句话要说得出来，否则用户只会一直
        #   试同一件事
        jobs.finish(job, "error",
                    f"{msg} —— 如果 agent 正开着视觉模块，先把它的视觉关掉"
                    f"（摄像头在 Windows 上是独占的）")
        return

    try:
        log(f"请正对镜头，连拍 {FACE_CAPTURE_SHOTS} 张…")
        got = capture_from_camera(camera, engine.detect, log=log)
    finally:
        if not was_running:
            camera.stop()

    if not got["ok"]:
        jobs.finish(job, "error", got["reason"])
        return

    store.set_face_embedding(name, got["vector"], model=engine.model,
                             # 独立样本数 = **1**：连拍的那几帧是同一场、
                             # 同一秒、同一个角度的，不是几个独立样本。
                             # 见 store.set_face_embedding 的 takes 说明
                             takes=1, consistency=None)
    n = got["n_faces"]
    jobs.finish(
        job, "ok",
        f"已录入 {name} 的人脸（{got['shots']} 帧取平均）"
        + (f"，注意：画面里有 {n} 张脸，取的是**最大**的那张" if n > 1 else ""),
        shots=got["shots"], n_faces=n,
    )


@app.post("/api/live/voice")
async def live_voice(payload: dict):
    """麦克风录声纹 → 入库。**后台作业**：念几遍（见 `enroll.plan()`），十几秒。

    ★ 遍数**不在这里写死**：这个 docstring 原来写的是「要念三遍」，
      而 `enroll_takes` 是可配的 —— 改了配置它就开始说假话，且没有任何
      东西会报红。要显示给用户的遍数走 `plan()["takes"]`（接口下发，
      页面渲染），别在文案里写数字。
    """
    name = ((payload or {}).get("name") or "").strip()
    if not name:
        return JSONResponse({"status": "error", "error": "需要姓名"},
                            status_code=400)
    embedder, msg = _model_or_error("voice")
    if embedder is None:
        return JSONResponse({"status": "error", "error": msg}, status_code=503)

    # → 只有这一种 kind 会让网页显示「念这一句」（`enroll_page.renderSay`）。
    #   判据是 kind 而不是 label「录入声纹」那串中文：改一次措辞，
    #   用 label 判断的话句子会**静默不出现**，而它不出现的样子
    #   和"这次不用念"一模一样。
    ok, result = jobs.start("录入声纹", _live_voice_work, name=name, kind="voice")
    if not ok:
        return JSONResponse({"status": "error", "error": result}, status_code=409)
    return {"status": "ok", "job": result}


def _live_voice_work(job, log):
    """录音作业。**借一份自己的租约，用完关掉、把设备释放。**

    ★ 租约的 owner 名带作业序号：`microphone.lease()` 对同一个 owner 是
      **幂等**的（返回同一份租约），那是为了防"模块被 start 两次"。
      上一次的租约万一没关干净，复用同一个名字会让下一次拿到一份**死租约**
      —— 永远读不到数据，也不报错。
    """
    from src.audio import enroll as enroll_mod
    from src.modules.microphone import STOPPED, microphone

    embedder = MODELS["voice"].get()
    name = job["name"]

    # ★ 同摄像头那条：「我们打开的才由我们关」。`microphone.stop()` 会
    #   **作废所有租约**，所以在一个本来就有别人在用的进程里调它，
    #   等于把别人的音频流一起断掉。
    was_running = microphone.state != STOPPED

    lease = None
    try:
        log("打开麦克风…")
        started, msg = microphone.start()
        if not started:
            jobs.finish(job, "error",
                        f"{msg} —— 如果 agent 正开着听觉模块，先把它的听觉关掉")
            return
        try:
            lease = microphone.lease(f"enroll_app#{job['seq']}")
        except Exception as e:                                      # noqa: BLE001
            jobs.finish(job, "error", f"拿不到麦克风：{type(e).__name__}: {e}")
            return

        # ★ `prompt=` 必须传：`enroll()` 的 `prompt` 默认 None 的语义是
        #   **既不提示也不等**，于是页面上一句话都没有（用户原话：
        #   「录声纹我要说什么我也不知道啊」）。`web_prompt(log)` 打印那句
        #   提示 + 睡 WEB_PROMPT_LEAD，补的正是"网页没有 input() 那一步"。
        r = enroll_mod.enroll(lease, name, log=log,
                              prompt=enroll_mod.web_prompt(log),
                              embedder=embedder)
    finally:
        if lease is not None:
            try:
                lease.close()
            except Exception:                                       # noqa: BLE001
                pass
        if not was_running:
            microphone.stop()

    # 这句话由 enroll.py 统一生成。原来这里和 agent 那边各拼一份，
    # 两份都硬编码「三遍」、都对可能为 None 的 consistency 做 :.2f
    jobs.finish(job, "ok" if r["ok"] else "error", enroll_mod.summarize(r),
                consistency=r.get("consistency"), takes=r.get("takes"))


@app.get("/api/job")
async def job_state():
    return {"job": jobs.snapshot()}


@app.get("/api/health")
async def health():
    """给启动器/脚本用的探活。**不做任何模型加载** —— 探活要快。"""
    return {"status": "ok", "port": DEFAULT_PORT,
            "models": {k: m.state for k, m in MODELS.items()}}


# ══════════════════════════════════════════════════════════
# 服务器生命周期
# ══════════════════════════════════════════════════════════

#: uvicorn 的 server 与线程。**这个程序没有模块管理器**（不像 agent 那边
#: 有 `manager` 管着一堆可开关的模块），所以只有这一处状态，就是一个
#: server + 一个线程。
_server = {"server": None, "thread": None, "port": None}


def serve(port=DEFAULT_PORT, timeout=10.0):
    """起 uvicorn（后台线程）。返回 `(ok, 消息)`。

    与 `src/modules/web_ui.py` 的同名动作形状一致，但没有 `Module` 接口 ——
    独立程序里没有东西会去"开关"它，加一层接口只是多一层要读的代码。
    """
    if _server["thread"] is not None and _server["thread"].is_alive():
        return True, f"录入程序已在运行 http://{BIND_HOST}:{_server['port']}"

    if port_in_use(BIND_HOST, port):
        return False, (f"端口 {port} 已被占用 —— 多半是这个程序已经开了一个"
                       f"（看任务栏），或者上一次没退干净。"
                       f"直接打开 http://{BIND_HOST}:{port} 看看")

    import uvicorn

    config = uvicorn.Config(
        app, host=BIND_HOST, port=port, log_level="warning",
        # access_log 会把终端的提示符/日志打碎，而且这个程序只有一个用户
        access_log=False,
        lifespan="on",
    )
    server = uvicorn.Server(config)
    # uvicorn 会自己装信号处理。我们的主线程要管 Edge 窗口的生死，
    # 信号被它截走的话 Ctrl-C 就走不到收尾那条路了
    server.install_signal_handlers = lambda: None

    thread = threading.Thread(target=server.run, name="enroll-uvicorn",
                              daemon=True)
    _server["server"] = server
    _server["thread"] = thread
    _server["port"] = port
    thread.start()

    deadline = time.time() + timeout
    while time.time() < deadline:
        if port_in_use(BIND_HOST, port):
            return True, f"http://{BIND_HOST}:{port}"
        if not thread.is_alive():
            _server.update(server=None, thread=None)
            return False, "uvicorn 线程意外退出，检查依赖是否完整（fastapi/uvicorn）"
        time.sleep(0.1)

    shutdown()
    return False, f"启动超时：{port} 端口 {timeout} 秒内没监听"


def shutdown(timeout=10.0):
    """停服并**真的把端口还回去**。

    判据不是 `should_exit` 这个标志，而是"端口能重新 bind" —— 只设标志的
    话 uvicorn 还要跑完自己的收尾才松 socket（`web_ui.stop()` 里那段
    同样的话是实测出来的）。
    """
    server, thread = _server["server"], _server["thread"]
    if server is None and thread is None:
        return True, "服务器未在运行"

    if server is not None:
        server.should_exit = True
    if thread is not None and thread.is_alive():
        thread.join(timeout=timeout)

    port = _server["port"]
    _server.update(server=None, thread=None, port=None)

    if port is not None and port_in_use(BIND_HOST, port):
        time.sleep(0.5)
        if port_in_use(BIND_HOST, port):
            return False, f"端口 {port} 仍被占用 —— 没有真正释放"

    return True, "服务器已停止，端口已释放"
