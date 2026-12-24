"""照片 → 人脸特征 —— **独立录入程序**的「照片那一半」

## 与 `src/audio/enroll.py` 是一对

| | 音频 | 照片 |
|---|---|---|
| 厚逻辑 | `src/audio/enroll.py` | 这个文件 |
| 一遍 / 一张 | **一个文件** | **一张照片** |
| 素材里有多个候选 | 一个文件切出多段 → 挑净语音最长的 | 一张图检出多张脸 → **让用户点** |
| 多份之间的一致性 | `voice_consistency` | `face_consistency`（同一个 `pairwise_consistency`） |
| 从哪拿素材 | `decode_to_pcm16(io.BytesIO)` | `cv2.imdecode`（`FaceEngine._imdecode`） |

两条路的分岔都在「素材里不止一个候选」这一点上，而处理方式**故意不同**：

- 音频**自动挑**最长的那一段。因为段是人声还是静音有客观判据（VAD），
  而"这几段分别是谁在说"程序不知道 —— 所以把段号和时长**列出来给用户看**
  （`enroll_from_audio` 的 `rows` 里有 `n_segments` / `picked`）。
- 照片**必须让用户点**。框里是谁只有人知道，自动挑"最大的那张"在
  合照里几乎必错，而且错得毫无痕迹。

## ★ 只留特征，原图一个字节都不留

这个文件里没有任何地方缓存像素。`PhotoCache` 存的是
`{photo_id: [(嵌入, 框, 分数), ...]}` —— 上传的照片在
`inspect_bytes()` 返回之后**就没有第二个引用了**，交给 GC。

浏览器那边保留的是**它自己选的那个 `File` 对象**（`URL.createObjectURL`
渲染），所以用户看到的图自始至终没有离开过浏览器。服务器发出去的只有
归一化的框坐标。

⇒ 「处理完即删」在这里是「**从来没写过**」，而且连"短暂留一份"都没有。

## ★ 为什么不合人脸缩略图

`people.thumbnail` 这一列存在，但**没有任何代码写过它** ——
连 agent 的现场采集那条路（`modules/vision.py` 的 `enroll_person`）也没传。
这个程序更不该是第一个写的：写缩略图就等于**把原图的一小块存进库**，
而"不留原件"是用户拍板的硬要求。要真做，得先单独跟用户确认
"缩略图算不算原件" —— 在那之前，这里是 `set_face_embedding` 不传 thumbnail。

## ★ 单张照片**不算低置信度**（与单遍音频不对称，理由如下）

音频那边"单遍 = 低置信度"是因为：声纹在 agent 里是**门禁**，一份单遍声纹
会安静地拒绝本人，且没有任何补救机会 —— 所以它必须在界面上看得见。

人脸不一样，差别是**可补救的**：现场采集随时能补拍，摄像头每帧都在给新素材，
而"这张照片是不是他"这件事**用户点选的时候就知道**，不需要程序事后猜。
所以单张照片照常入库：`face_takes = 1`、`face_consistency = None`
（如实记"没测过"，不编一个数），**不打低置信度标记**。

`face_takes` 仍然要记 —— 它是"这份特征由**几个独立样本**合成"这个事实
（一张照片 = 1，三张 = 3；**摄像头连拍的那 5 帧 = 1**，同一秒的 5 帧不是
5 个独立样本），和"准不准"是两件事。界面上把份数如实显示出来就够了。

⚠️ 别把这个 1 读成"低置信度" —— `store.low_confidence()` **只认
`voice_takes == 1`**。人脸不是门禁，录错了随时能重拍，所以没有这一说。
"""

import time
import uuid

from src.config import get_config
from src.ttlcache import TtlCache
from src.vectors import mean_unit_vectors, pairwise_consistency

#: 与 `hearing.enroll_consistency`（0.60）**故意不同值**。见 `_cfg()` 的注释。
FACE_FLOW_DEFAULTS = {
    "enroll_consistency": 0.45,
}

#: 缓存里最多同时留几张照片的人脸嵌入。
#: 12 张够录一个人（用户一般拖 1–3 张），而每张脸的嵌入是 512 个 float32
#: （约 2KB），12 张封顶也就几十 KB —— 这个上限防的是"拖进来 200 张照片
#: 然后走开"，那是内存泄漏的形状。
MAX_CACHED_PHOTOS = 12

#: 缓存的存活时间。用户拖完照片可能去填个人信息表单，隔一会儿才回来点框，
#: 所以不能太短；但也**必须有过期** —— 嵌入是能反推出人脸的东西，
#: 让它无限期留在内存里，就等于"只留特征"这条规矩随时间慢慢失效。
PHOTO_TTL_SECONDS = 1800.0


def _cfg():
    """读 `vision:` 那节的配置。

    ★ 一致性下限**故意比声纹低**（人脸 0.45 / 声纹 0.60）。这不是拍脑袋：
      项目自己的 `config/default.yaml` 就把这件事写下来了 ——
      「说话人余弦的类间分离度比人脸好」，所以 `unknown_match_threshold`
      声纹取 0.50、人脸取 0.30。人脸的一致性下限照着声纹抄 0.60，
      会把**同一个人正常的不同照片**判成"不是一个人"，而那是这条路最常见的输入。

    ★ 取 `match_threshold` 的同一个值 0.45，是因为它是"这几张互相像"的
      **天然下界**：几张照片要是互相只有 0.40，它们的均值向量连这几张里
      最好的那张都代表不了 —— 存进去必然是个坏档案。

    ⚠️ **占位符。** 真值只能实测：同一个人的 3 张不同照片（正脸/侧脸/不同光照）
      各自算一遍，再看两个不同的人之间是多少，看两群分不分得开。
      在标定之前不要把它当定值用。
    """
    merged = dict(FACE_FLOW_DEFAULTS)
    user = get_config("vision") or {}
    for k, v in user.items():
        if k in merged and v is not None:
            merged[k] = v
    return merged


def make_engine():
    """按 `vision:` 那节的配置造一个 `FaceEngine`。

    ★ **同一个模型名是硬要求**：换模型必须重新录入所有人脸，因为不同模型的
      embedding 完全不可比（`store` 存 `model` 这一列就是为了挡住这件事）。
      所以这个函数读的是 agent 那份配置，而不是自己写一个默认值。

    ★ 返回的是**新实例**，调用方应当自己持有它（放进 app 的 state），
      别每次上传都造一个 —— 真正的开销是 `app.prepare()` 那几秒。
    """
    from src.vision.face_engine import FaceEngine

    v = get_config("vision") or {}
    return FaceEngine(
        model=v.get("model") or "buffalo_s",
        det_size=tuple(v.get("det_size") or (320, 320)),
        threads=int(v.get("threads") or 2),
    )


# ─────────────── 嵌入缓存（只留特征）───────────────

class PhotoCache(TtlCache):
    """`photo_id` → 这张图上每张脸的**嵌入 + 框 + 分数**。**没有像素。**

    为什么要有这一层：用户是"先拖照片、看到框、再点框"的，而点框那一下
    必须能拿回**当初那次检测**的嵌入 —— 重新解码再检一遍的代价是
    "同一张图两次检测结果可能不同"，于是用户点的框和入库的嵌入对不上，
    而这种错位没有任何办法从界面上看出来。

    ★ 有上限、有 TTL（见两个模块级常量），所以"拖 200 张然后走开"
      不会把内存吃掉。过期的那张再点会得到一句"照片过期了，重新拖一次"，
      **不会静默用一张错的图**。

    ★ 上限/过期/加锁那三件事**不在这里**，在 `src/ttlcache.py` ——
      独立录入程序的音频暂存要用同一套规则。见那个文件头。

    ★ 线程安全：FastAPI 的同步 endpoint 跑在线程池里，上传和点选是并发请求。
       那是 `TtlCache` 给的（`clock` 转交给它），这里不再自己加锁。
    """

    def __init__(self, max_photos=MAX_CACHED_PHOTOS, ttl=PHOTO_TTL_SECONDS,
                 clock=None):
        # ★ 参数名叫 max_photos（不是 max_items）是历史 —— 调用点和测试
        #   都在用这个名字，改它只会让改动面变大而没有任何好处。
        super().__init__(max_items=max_photos, ttl=ttl, clock=clock)

    def put(self, photo_id, faces, width, height, source=""):
        """存一张图的人脸。超上限时**丢最旧的那张**（不是拒绝新的）——
        用户刚拖进来的照片才是他正在用的那张。

        `source` 是文件名的显示用副本，一起存下来是为了后面那句日志能说
        「「合照.jpg」里第 2 张脸」而不是「a3f9c1 里第 2 张脸」——
        用户点错人时，能认出是哪张照片是唯一的补救线索。
        """
        return super().put(photo_id, {"width": int(width), "height": int(height),
                                      "faces": faces, "source": source})


# ─────────────── 上传：字节 → 框 ───────────────

def inspect_photo(data, *, engine, cache, source=""):
    """一张照片的字节 → 检测到的人脸框，并把嵌入放进缓存。

    这是"上传"那一步。返回给前端的东西里**没有嵌入**、也没有像素 ——
    只有归一化的框和一个 `photo_id`。前端拿这个 id 换它本地那张图的像素。

    Args:
        data: 图片字节。**只在内存里**，不落盘
        engine: `FaceEngine`（`make_engine()` 造的，调用方持有）
        cache: `PhotoCache`
        source: 文件名的显示用副本（**只进日志和提示，不参与任何判断**）

    Returns:
        {"ok": bool, "photo_id": str 或 None, "width": int, "height": int,
         "faces": [{"index": 0, "bbox": [x, y, w, h], "score": ...}, ...],
         "n_faces": int, "reason": str}

    ★ `reason` 里**"解不开"和"没有人脸"必须能分辨** —— 这是
      `face_engine.py` 文件头那条"模型起不来 vs 图里没有人脸必须能分辨"
      的同一件事往下延了一层：用户拿到的处置完全不同
      （换一张图 / 换一张有正脸的图）。
    """
    try:
        info = engine.inspect_bytes(data)
    except ValueError as e:
        # 图片本身的问题（空字节、截断、非图片格式）
        return {"ok": False, "photo_id": None, "width": 0, "height": 0,
                "faces": [], "n_faces": 0, "source": source,
                "reason": f"{_label(source)}用不了：{e}"}
    except RuntimeError as e:
        # `FaceEngine.app()` 的**粘性错误** —— 模型没起来。换多少张图都没用，
        # 所以这句话必须说的是"模型"而不是"这张图"
        return {"ok": False, "photo_id": None, "width": 0, "height": 0,
                "faces": [], "n_faces": 0, "source": source,
                "reason": f"人脸模型没起来，现在谁都录不了：{e}"}

    faces = info["faces"]
    if not faces:
        return {"ok": False, "photo_id": None,
                "width": info["width"], "height": info["height"],
                "faces": [], "n_faces": 0, "source": source,
                "reason": f"{_label(source)}里没检测到人脸。"
                          f"（正面、清楚、别太暗的证件照最好 —— "
                          f"侧脸、墨镜、大合照里的小脸都会被漏掉）"}

    photo_id = uuid.uuid4().hex[:12]
    cache.put(photo_id, faces, info["width"], info["height"], source=source)
    return {
        "ok": True, "photo_id": photo_id,
        "width": info["width"], "height": info["height"],
        # ★ 只把框和分数发出去 —— `embedding` 留在这边。
        "faces": [{"index": f["index"], "bbox": list(f["bbox"]),
                   "score": f["score"]} for f in faces],
        "n_faces": len(faces), "source": source, "reason": "",
    }


def _label(source):
    return f"「{source}」" if source else "这张照片"


# ─────────────── 点选：框 → 入库 ───────────────

def enroll_from_faces(selections, name, *, cache, model, log=print):
    """把用户**点选的那几张脸**合成一条人脸特征存下去。

    Args:
        selections: `[(photo_id, face_index), ...]`，**顺序就是用户点的顺序**。
                    同一张脸上点两下会被去重（见下）
        name: 人名
        cache: `PhotoCache`
        model: **产出这些嵌入的那个引擎的 `engine.model`**。
               ⚠️ 不要在这里现读配置 —— 配置可能在上传之后被改过，
               那就会把"用 A 模型算的向量"标成 B 模型，而这个标签唯一的
               作用就是防止新旧向量混用，标错等于把它废掉
        log: `log(文本)`，给人看的每一行

    Returns:
        {"ok", "name", "takes": [每条一份记录], "vector", "consistency",
         "model", "low_confidence", "reason"}

    ★ `takes` 里存的是**给人看的记录**（与 `enroll.py` 的 `_store_takes`
      同名同义），条数 = 真正入库的向量数 = `face_takes` 列。
      断言要读 `store` 里那个数，不要读这个显示用的副本 ——
      本项目为这个差别付过学费（见 `test_enroll_from_audio.py` 第 3 节的教训）。
    """
    need = float(_cfg()["enroll_consistency"])

    picked, missing, seen = [], [], set()
    for photo_id, idx in selections:
        key = (str(photo_id), int(idx))
        # ★ 同一张脸点两次只算一次。和音频那边"一个文件切三段不能当三遍"
        #   是同一件事：拿同一份素材冒充两份，一致性就变成了自证。
        #   （照片这边重复点的后果比音频轻 —— 是同一张照片进两次均值，
        #   不会把一致性闸门骗过去 —— 但仍然不该让它悄悄发生。）
        if key in seen:
            continue
        seen.add(key)

        entry = cache.get(key[0])
        if entry is None:
            missing.append(key)
            continue
        face = next((f for f in entry["faces"] if f["index"] == key[1]), None)
        if face is None or face.get("embedding") is None:
            # 检出框但没算出嵌入（insightface 对极小/极糊的脸会这样）
            missing.append(key)
            continue
        picked.append({"index": len(picked) + 1,
                       "photo_id": key[0], "face_index": key[1],
                       "source": entry.get("source", ""),
                       "score": round(float(face["score"]), 3),
                       "bbox": [round(float(v), 4) for v in face["bbox"]],
                       "embedding": face["embedding"]})

    if not picked:
        # ★ 要分开说"没选"和"选了但过期了" —— 前者的处置是"点一个框"，
        #   后者是"重新拖一遍照片"，是两件不同的事。
        why = ("选中的照片已经过期了（超过 %d 分钟没动过）—— "
               "把照片重新拖一遍再来一遍" % int(PHOTO_TTL_SECONDS // 60)
               if missing else "一张脸都没选")
        return {"ok": False, "name": name, "takes": [], "vector": None,
                "consistency": None, "model": model, "low_confidence": False,
                "reason": f"{why}。没有入库。"}

    if missing:
        log(f"  ⚠️ 有 {len(missing)} 张选中的脸取不到了（照片过期了或那张脸没算出特征），"
            f"这次只用剩下的 {len(picked)} 张")

    for p in picked:
        log(f"  🙂 第 {p['index']} 张：{_label(p['source'])}里第 "
            f"{p['face_index'] + 1} 张脸，检测分数 {p['score']}")

    vecs = [p["embedding"] for p in picked]
    if len(vecs) == 1:
        # 单张：照存。**不打低置信度**，理由见文件头那段。
        consistency, vector = None, mean_unit_vectors(vecs)
    else:
        consistency = pairwise_consistency(vecs)
        if consistency < need:
            # ★ 不存。理由与声纹那条一字不差：存一份"自己跟自己对不上"的
            #   特征，只会在以后每次识别时安静地认错人或认不出，
            #   而日志里什么都看不出来。
            return {"ok": False, "name": name, "takes": picked, "vector": None,
                    "consistency": consistency, "model": model,
                    "low_confidence": False,
                    "reason": f"这几张脸互相只有 {consistency:.2f} 像"
                              f"（要 {need:.2f}）—— 是同一个人的照片吗？"
                              f"**没有入库。** 换几张不同角度、光线正常的"
                              f"正脸照再试。（合照里点错人、把两个人点进同一次"
                              f"录入，都会这样）"}
        vector = mean_unit_vectors(vecs)

    # ★ **只有这一处存库**（`test_face_flow.py` 用 AST 数着这件事）。
    #   写成两处（单张一处、多张一处）看着更直白，但 `model=` / `name=`
    #   就有了两份，第二次改动漏掉一边就是"同一件事两种行为"。
    _store().set_face_embedding(name, vector, model=model,
                                takes=len(vecs), consistency=consistency)
    return {"ok": True, "name": name, "takes": picked, "vector": vector,
            "consistency": consistency, "model": model,
            "low_confidence": False, "reason": ""}


# ─────────────── 现场采集：摄像头 → 一个向量 ───────────────

#: 现场拍脸的默认参数。**这组值原来写在 `src/modules/vision.py` 的
#: `register_face()` 里**，现在搬到这里，那个函数改成调本函数 —— 见下面
#: 那段"为什么抽出来"。
FACE_CAPTURE_SHOTS = 5
FACE_CAPTURE_TIMEOUT = 12.0
FACE_CAPTURE_INTERVAL = 0.25


def capture_from_camera(camera, detect, *, shots=FACE_CAPTURE_SHOTS,
                        timeout=FACE_CAPTURE_TIMEOUT,
                        interval=FACE_CAPTURE_INTERVAL, log=print):
    """现场拍脸：连拍若干帧 → 一个平均向量。**不写库。**

    规则（5 张、12 秒上限、取画面里**最大的那张脸**、**先各自归一化再平均**）
    是从 `vision.register_face()` 搬过来的，那个函数现在调这个。理由：
    独立录入程序也要现场拍脸，而"照着抄一份"是本项目反复栽过的那种事
    （两份幻觉过滤、两份 TTS 夹具、两份 TTS 提示词……）。**同一个决定只有一处**，
    包括 `mean_unit_vectors` 那条（insightface 的嵌入没归一化，直接
    `np.mean` 等于按范数加权，而两种写法都返回一个合法向量、都不报错）。

    ★ 为什么取**最大**的那张脸：多人画面里通常离镜头最近的那个才是要录的人。
    这是个会失手的启发式，所以 `n_faces` 要报给调用方、由界面显示出来 ——
    "这一下拍到了 3 张脸，取的是最大的那张"是用户唯一能看出录错人的线索。

    ★ 两个"没拍到"是不同的原因，说的是两句话：**摄像头一帧都没给**（没启动 /
    被别的程序占着）和**画面里没有人脸**。原来只有后一句，于是摄像头打不开时
    用户会一直去调光线。

    Args:
        camera: 有 `get_frame()` 的东西（`src.modules.camera` 的 CameraService）。
                返回 `(seq, frame)`，没有帧时 `(None, None)`
        detect: `detect(frame) -> [{bbox, score, embedding}, ...]`。
                传 `FaceEngine.detect` 或 `vision.analyze` 都行 —— 后者多带
                "这是谁"的字段，本函数用不到，但两者对同一帧给出的
                bbox/score/embedding 是同一份（`analyze` 就在它们之上加了名字）
        log: 一行一行给人看的进度（要不要打是调用方的事）
    Returns:
        {ok, vector, reason, shots, n_faces}
        `shots` 是**真正取到脸**的帧数（不是拍的帧数）；`n_faces` 是最后一帧
        里**能用来录入**的脸有几张（没有嵌入的那几张不算 —— 它们进不了均值）。
    """
    vecs = []
    n_faces = 0
    saw_frame = False
    deadline = time.monotonic() + timeout

    while len(vecs) < shots and time.monotonic() < deadline:
        _seq, frame = camera.get_frame()
        if frame is None:
            # 摄像头还没吐第一帧。**不要**在这里判断"摄像头没开" ——
            # 刚 start() 的头一两百毫秒本来就是空的
            time.sleep(0.1)
            continue
        saw_frame = True

        faces = [f for f in detect(frame) if f.get("embedding") is not None]
        n_faces = len(faces)
        if faces:
            main = max(faces, key=lambda f: f["bbox"][2] * f["bbox"][3])
            vecs.append(main["embedding"])
        time.sleep(interval)

    if not vecs:
        return {"ok": False, "vector": None, "shots": 0, "n_faces": n_faces,
                "reason": ("摄像头一帧都没给 —— 它多半根本没打开"
                           "（被别的程序占着、或者设备不对），"
                           "而不是画面里没人" if not saw_frame else
                           "没检测到人脸。请正对镜头、保证光线充足后重试")}

    log(f"  🙂 拍到 {len(vecs)} 次脸"
        + (f"（最后一帧画面里有 {n_faces} 张脸，取的是最大的那张）"
           if n_faces > 1 else ""))
    return {"ok": True, "vector": mean_unit_vectors(vecs), "shots": len(vecs),
            "n_faces": n_faces, "reason": ""}


def _store():
    """当前生效的 `MemoryStore` 单例。

    抽出来只为了一件事：让测试能替换掉它。真正的实现在
    `src/memory/store.py` —— 那个模块里的 `store` 是按 `data/events.db`
    建好的单例，**和 agent 用的是同一个文件**，这正是要的效果
    （录完人，agent 那边立刻认得）。
    """
    from src.memory.store import store
    return store
