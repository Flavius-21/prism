"""照片 → 人脸特征（独立录入程序）—— 契约、缓存、点选、三条失败路

## 这个文件最重要的两条断言

1. **第 1 节：三条失败路必须各说各的话。** "解不开" / "模型没起来" /
   "图里没有人脸" 对用户的处置完全不同（换一张图 / 找程序员 / 换一张有正脸的图），
   而它们**都是 `ok=False`** —— 只要有一条被合并掉，界面上就会给出一个
   让人白忙的提示，且没有任何测试会红。所以这里断的是"三条 reason 两两不同"，
   不是"三条都是 ok=False"（后者恒真，什么也证明不了）。

2. **第 4 节：点第 2 张脸，入库的必须是第 2 张脸的嵌入。** 一张图检出多张脸时，
   框的顺序与嵌入的顺序一旦错位，**框画得完全正确、用户点得完全正确、
   入库的却是另一个人** —— 而界面上看不出任何异常。这一节用三个正交的向量
   把"点谁进谁"钉住。

## 与真实记忆库的关系

走 `_sandbox.use_temp_memory()`，**不碰 `data/events.db`**。但断言读的是
**真库里的值**（`store.get_person()` / `get_face_embeddings()`），
不是函数返回的显示副本 —— 本项目在这个差别上栽过（见 `test_enroll_from_audio.py`
第 3 节的教训：断言读 `len(r["takes"])` 时，把代码改坏也验不出来）。

## 第 10 节（现场拍脸）的三条断言，反向验证过的破坏在 `scripts/_breakrun.py`

| 破坏 | 变红 |
|---|---|
| `face_no_normalize` —— 合并后不归一化 | 3 条（含「先各自归一化再平均」） |
| `face_first_not_biggest` —— 取第一张脸不取最大的 | 1 条 |
| `face_one_reason` —— 两种「没拍到」合成一句话 | 2 条 |
| `face_inline_back` —— 在 `vision.py` 里又算一遍均值 | 1 条 |

**写这些断言时踩到的两个坑（都会让"红的"指向错的地方）：**

1. **`face_no_normalize` 第一版是用 `np.mean` 写的，而 `face_flow.py` 根本没
   import numpy** —— 于是那处破坏让 face_flow 直接 NameError 崩掉，**第 9 节的
   静态断言**（「没有直接 np.mean」）报了红，而第 10 节真正验数值的那两条
   **一次都没跑到**。表现是"有红、退出码 1、看着验过了"，实际验的是另一件事。
   ⇒ **破坏用的写法必须和真代码一样能跑起来。**（同一个坑的另一副面孔：
   `test_enroll_from_audio.py` 里直接下标导致 KeyError 而不是 ✗。）

2. **用 `_det_const([a, b])` 测"合并两个嵌入"是假的**：手写的 bbox 撞成一样大时
   `max(...)` 平局取第一个，于是**永远只取到 a**，"合并"这件事根本没发生。
   而它是**静默**的 —— 只取一张时 `mean_unit_vectors([v])` 仍是一个合法的
   单位向量，断言照样能过。实测症状是 `cos(结果, 期望)` 拿到 **0.707** 而不是 1.0。
   ⇒ 用 `_det_cycle`，让不同帧给出不同的脸。

运行：
    venv/Scripts/python.exe scripts/test_face_flow.py
"""

import ast
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import _console  # noqa: F401,E402  (Windows 控制台 UTF-8)
import _sandbox  # noqa: E402

_sandbox.use_temp_memory("test_face_flow")   # 必须在 import src.memory.store 之前

import numpy as np  # noqa: E402

from src.memory.store import store  # noqa: E402
from src.paths import INSIGHTFACE_ROOT  # noqa: E402
from src.vectors import cosine, mean_unit_vectors  # noqa: E402
from src.vision.face_flow import (  # noqa: E402
    MAX_CACHED_PHOTOS, PHOTO_TTL_SECONDS, PhotoCache,
    capture_from_camera, enroll_from_faces, inspect_photo,
)
from src.vision.face_engine import FaceEngine  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC = PROJECT_ROOT / "src"

_results = []


def check(name, cond, detail=""):
    _results.append(bool(cond))
    print(f"  {'✓' if cond else '✗'} {name}")
    if not cond and detail:
        print(f"      {detail}")
    return bool(cond)


def section(title):
    print(f"\n{'─' * 56}\n{title}\n{'─' * 56}")


def note(msg):
    print(f"    {msg}")


def skip(msg):
    print(f"  ⏭  {msg}")


# ─────────────── 夹具 ───────────────

class StubEngine:
    """只有 `inspect_bytes` 的鸭子引擎 —— 把一条失败路推一次用的。

    **故意不继承 FaceEngine**：这一节要验的是 `inspect_photo` 对
    "引擎抛什么" 的反应，搬一整个 insightface 进来只会让这条断言
    依赖到无关的东西上。
    """

    def __init__(self, exc=None, faces=None):
        self._exc = exc
        self._faces = faces if faces is not None else []

    def inspect_bytes(self, data):
        if self._exc is not None:
            raise self._exc
        return {"width": 640, "height": 480, "faces": self._faces}


class DetectStubEngine(FaceEngine):
    """真解码、假检测 —— `detect()` 被换成返回固定结果。

    用它是因为：**归一化的分母必须来自真解码**，而"真解码"这件事
    只有真跑一次 `cv2.imdecode` 才能验。检测器本身不是这一节要测的东西。
    """

    def __init__(self, dets):
        super().__init__(warmup=False)      # 不加载任何模型
        self._dets = list(dets)

    def detect(self, frame):
        self.last_shape = frame.shape
        return list(self._dets)


def make_jpeg(w, h, color=(90, 90, 90)):
    """造一张**真** JPEG 字节（真解码那条路要喂真东西）"""
    import cv2
    img = np.zeros((h, w, 3), dtype="uint8")
    img[:, :] = color
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def unit_angle(theta, dim=8):
    """一个单位向量：只在头两维上有分量，两两余弦恰是 cos(θi - θj)"""
    v = np.zeros(dim, dtype=np.float32)
    v[0], v[1] = np.cos(theta), np.sin(theta)
    return v


def face_at(index, embedding, bbox=None):
    return {"index": index,
            "bbox": bbox or [0.1 * index, 0.2, 0.15, 0.25],
            "score": 0.9 - 0.01 * index,
            "embedding": embedding}


def stub_det(pixel_bbox, score=0.99):
    """`FaceEngine.detect()` 形状的返回值（bbox 是**像素**坐标）"""
    return {"bbox": list(pixel_bbox), "score": score, "embedding": None}


def fresh_cache(**kw):
    return PhotoCache(**kw)


def put(cache, faces, source="", w=640, h=480):
    return inspect_photo(make_jpeg(w, h), engine=StubEngine(faces=faces),
                         cache=cache, source=source)


# ── 1. 三条失败路必须各说各的话 ─────────────────────────────────

def test_three_failures():
    section("1. 解不开 / 模型没起来 / 没有人脸 —— 三条路各说各的话")

    cache = fresh_cache()

    r_bad = inspect_photo(b"not an image at all",
                          engine=StubEngine(exc=ValueError(
                              "这不是一张能解码的图片（格式不支持，或文件损坏了）")),
                          cache=cache, source="坏了.jpg")
    r_no_model = inspect_photo(b"whatever",
                               engine=StubEngine(exc=RuntimeError(
                                   "ImportError: No module named onnxruntime")),
                               cache=cache, source="好的.jpg")
    r_no_face = inspect_photo(b"whatever", engine=StubEngine(faces=[]),
                              cache=cache, source="风景.jpg")

    for label, r in (("解不开", r_bad), ("模型没起来", r_no_model),
                     ("没有人脸", r_no_face)):
        check(f"{label} → ok=False", r["ok"] is False, f"实际 {r}")
        check(f"{label} → 有话说", bool(r["reason"].strip()))

    # ★ 有牙齿的那三条：两两必须**不同**。
    #   合并掉任意两条，这里就红 —— 而"三条都是 ok=False" 是恒真的。
    check("★ 「解不开」和「模型没起来」说的不是同一句话",
          r_bad["reason"] != r_no_model["reason"],
          f"两边都是：{r_bad['reason']}")
    check("★ 「模型没起来」和「没有人脸」说的不是同一句话",
          r_no_model["reason"] != r_no_face["reason"],
          f"两边都是：{r_no_model['reason']}")
    check("★ 「解不开」和「没有人脸」说的不是同一句话",
          r_bad["reason"] != r_no_face["reason"])

    check("模型那句话说的是模型（换图没用）",
          "模型" in r_no_model["reason"] and "没起来" in r_no_model["reason"],
          r_no_model["reason"])
    check("没有人脸那句话说的是脸", "没检测到人脸" in r_no_face["reason"],
          r_no_face["reason"])
    # ★ 光是"两句话不相等"挡不住真正的合并错误：只要措辞有一点点差别，
    #   `!=` 就满足了 —— 两句仍然在说同一件事（"没人脸"），用户仍然会
    #   去换一张更好的照片，而有问题的其实是模型。所以要断**内容不相容**：
    #   模型坏了那句不能让人以为问题出在这张图上。
    check("★★ 模型坏了那句**不能**说「没检测到人脸」（那会让人白换照片）",
          "没检测到人脸" not in r_no_model["reason"],
          r_no_model["reason"])
    check("★ 没有人脸那句**不能**说「模型」（那会让人白等重启）",
          "模型" not in r_no_face["reason"],
          r_no_face["reason"])
    check("★ 没有人脸那句要指明是这张图的问题（不是全局故障）",
          "这张照片" in r_no_face["reason"] or "风景" in r_no_face["reason"],
          r_no_face["reason"])
    check("失败的那几次没有往缓存里塞东西",
          len(cache) == 0, f"缓存里有 {len(cache)} 条")


# ── 2. 发出去的只有框，没有嵌入 ─────────────────────────────────

def test_only_boxes_leave():
    section("2. 返回给前端的东西里只有框 —— 嵌入留在服务器这边")

    cache = fresh_cache()
    faces = [face_at(0, unit_angle(0.0)), face_at(1, unit_angle(0.9))]
    r = put(cache, faces, source="合照.jpg")

    check("上传成功", r["ok"] is True, r.get("reason", ""))
    # ★ 非空探针：没有它，下面"没有一个 embedding 键"在 faces 恒空时也成立
    check("○ 探针：这次真的检测出了脸（否则下面那条证明不了任何事）",
          len(r["faces"]) == 2, f"实际 {len(r['faces'])} 张")
    check("★ 发出去的每张脸只有 index / bbox / score 三个键",
          all(set(f) == {"index", "bbox", "score"} for f in r["faces"]),
          f"实际键：{[sorted(f) for f in r['faces']]}")
    check("★ 返回里根本没有 embedding 这个键",
          "embedding" not in r)
    check("返回里有 photo_id（前端靠它换回像素）", bool(r["photo_id"]))
    check("photo_id 不是人脸数据本身（12 位十六进制，不是 base64）",
          len(r["photo_id"]) == 12
          and all(ch in "0123456789abcdef" for ch in r["photo_id"]))

    entry = cache.get(r["photo_id"])
    check("缓存里那张图有 2 张脸", entry is not None and len(entry["faces"]) == 2)
    check("★ 缓存条目里只有尺寸/人脸/来源 —— 没有任何像素字段",
          set(entry) == {"width", "height", "faces", "source"},
          f"实际键：{sorted(entry)}")
    check("每张脸在缓存里带着 embedding（要的就是它）",
          all(isinstance(f["embedding"], np.ndarray) for f in entry["faces"]))


# ── 3. 归一化的分母来自同一次真解码 ─────────────────────────────

def test_normalization_from_real_decode():
    section("3. 框的归一化用的是**同一次真解码**的尺寸")

    cache = fresh_cache()
    for (w, h) in ((800, 600), (400, 300)):
        eng = DetectStubEngine([stub_det([w // 4, h // 8, w // 2, h // 4])])
        r = inspect_photo(make_jpeg(w, h), engine=eng, cache=cache,
                          source=f"{w}x{h}.jpg")
        check(f"{w}x{h}：尺寸来自真解码",
              (r["width"], r["height"]) == (w, h),
              f"实际 {r['width']}x{r['height']}")
        check(f"{w}x{h}：detect 收到的是真图",
              getattr(eng, "last_shape", None)[:2] == (h, w),
              f"实际 {getattr(eng, 'last_shape', None)}")

    # ★ 两张尺寸差一倍的图、框占的比例一样 → 归一化后必须**逐位相同**。
    #   这一条是"分母来自这次解码"的牙齿：换成常量、或换成前端报的尺寸，
    #   只要那个数不等于当前这张图的宽高，这里就红。
    eng_a = DetectStubEngine([stub_det([200, 75, 400, 150])])       # 800x600
    eng_b = DetectStubEngine([stub_det([100, 37.5, 200, 75])])      # 400x300
    ra = inspect_photo(make_jpeg(800, 600), engine=eng_a, cache=cache)
    rb = inspect_photo(make_jpeg(400, 300), engine=eng_b, cache=cache)
    ba, bb = ra["faces"][0]["bbox"], rb["faces"][0]["bbox"]
    check("★ 尺寸差一倍、比例相同 → 归一化框逐位相同",
          all(abs(x - y) < 1e-9 for x, y in zip(ba, bb)),
          f"{ba} vs {bb}")
    check("归一化框落在 0..1 之内", all(0.0 <= v <= 1.0 for v in ba), str(ba))


# ── 4. 点谁进谁 ───────────────────────────────────────────────

def test_click_selects_the_right_face():
    section("4. ★★ 点第 2 张脸 → 入库的必须是第 2 张脸的嵌入")

    cache = fresh_cache()
    # 三个**两两正交**的向量：cos 全是 0，谁都能跟谁分开
    e0, e1, e2 = np.eye(3, dtype=np.float32)[0], np.eye(3, dtype=np.float32)[1], \
        np.eye(3, dtype=np.float32)[2]
    r = put(cache, [face_at(0, e0), face_at(1, e1), face_at(2, e2)],
            source="合照.jpg")
    check("○ 探针：这张图真的检出了 3 张脸", r["n_faces"] == 3)

    out = enroll_from_faces([(r["photo_id"], 2)], "点了第三张",
                            cache=cache, model="stub", log=lambda *_: None)
    check("入库成功", out["ok"] is True, out.get("reason", ""))

    vecs = store.get_face_embeddings(model="stub")
    check("★ 探针：这个模型名下真的读得到一个向量（否则下面的比对是空的）",
          vecs["names"] == ["点了第三张"], f"实际 {vecs['names']}")
    got = vecs["vectors"][0]
    check("★★ 入库的正是第 3 张脸的嵌入（点错人 = 认错人）",
          abs(cosine(got, e2) - 1.0) < 1e-9, f"与 e2 的余弦 {cosine(got, e2):.6f}")
    check("★ 而且**不是**第 1 张脸的嵌入",
          abs(cosine(got, e0)) < 1e-9, f"与 e0 的余弦 {cosine(got, e0):.6f}")
    check("★ 也不是第 2 张脸的嵌入",
          abs(cosine(got, e1)) < 1e-9, f"与 e1 的余弦 {cosine(got, e1):.6f}")


# ── 5. 同一张脸点两次只算一次 ────────────────────────────────────

def test_same_face_twice():
    section("5. 同一张脸上点两下 —— 只算一次")

    cache = fresh_cache()
    e0, e1 = unit_angle(0.0), unit_angle(1.3)
    r = put(cache, [face_at(0, e0), face_at(1, e1)], source="双人.jpg")

    out = enroll_from_faces([(r["photo_id"], 0), (r["photo_id"], 0)],
                            "重复点的人", cache=cache, model="stub",
                            log=lambda *_: None)
    check("入库成功", out["ok"] is True, out.get("reason", ""))
    check("★ 返回的记录只有 1 条（去重了）", len(out["takes"]) == 1,
          f"实际 {len(out['takes'])} 条")

    p = store.get_person("重复点的人")
    check("★★ 库里记的 face_takes 是 1（读的是**存下来的值**，不是显示副本）",
          p["face_takes"] == 1, f"实际 {p['face_takes']}")
    check("★ 单张 / 去重后只剩一张 → consistency 如实记 None（没测过就是没测过）",
          p["face_consistency"] is None, f"实际 {p['face_consistency']}")


# ── 6. 过期 ───────────────────────────────────────────────────

def test_expiry():
    section("6. 缓存会过期 —— 且过期和「一张都没选」不是同一句话")

    now = [1000.0]
    cache = fresh_cache(ttl=60.0, clock=lambda: now[0])
    r = put(cache, [face_at(0, unit_angle(0.0))], source="旧照.jpg")
    pid = r["photo_id"]

    check("刚放进去取得回来", cache.get(pid) is not None)
    now[0] += 59.0
    check("59 秒时还在（TTL 是 60）", cache.get(pid) is not None)
    now[0] += 2.0
    check("★ 61 秒时取不到了", cache.get(pid) is None)
    check("★ 过期的那条被**当场删掉**了，不是只当作没有",
          len(cache) == 0, f"缓存里还剩 {len(cache)} 条")

    out_expired = enroll_from_faces([(pid, 0)], "过期的人",
                                    cache=cache, model="stub", log=lambda *_: None)
    out_empty = enroll_from_faces([], "没选的人",
                                  cache=cache, model="stub", log=lambda *_: None)
    check("过期 → 不入库", out_expired["ok"] is False)
    check("什么都没选 → 不入库", out_empty["ok"] is False)
    check("★ 两种说法的**原因不同**（处置是两件不同的事：重拖照片 vs 点一个框）",
          out_expired["reason"] != out_empty["reason"],
          f"两边都是：{out_expired['reason']}")
    check("过期那句提示用户重新拖照片", "重新拖" in out_expired["reason"],
          out_expired["reason"])
    check("过期那句里写着 TTL 是多少分钟",
          str(int(PHOTO_TTL_SECONDS // 60)) in out_expired["reason"],
          out_expired["reason"])

    # 两种情况都**没有**建档 —— 不入库就是不建档，不留半个空壳
    check("★ 两种失败都没在库里留下档案",
          store.get_person("过期的人") is None
          and store.get_person("没选的人") is None)


# ── 7. 单张 / 多张 / 不一致 ────────────────────────────────────

def test_single_multi_inconsistent():
    section("7. 单张、一致的多张、不一致的多张")

    # 7a. 单张
    cache = fresh_cache()
    r = put(cache, [face_at(0, unit_angle(0.0))], source="一张.jpg")
    out = enroll_from_faces([(r["photo_id"], 0)], "单人一张",
                            cache=cache, model="stub", log=lambda *_: None)
    check("单张：入库成功", out["ok"] is True, out.get("reason", ""))
    p1 = store.get_person("单人一张")
    check("单张：face_takes == 1", p1["face_takes"] == 1, str(p1["face_takes"]))
    check("单张：face_consistency is None（如实记没测过）",
          p1["face_consistency"] is None)
    check("★ 单张**不**打低置信度（人脸与单遍音频不对称，见 face_flow 文件头）",
          out["low_confidence"] is False)

    # 7b. 三张一致
    cache2 = fresh_cache()
    angles = (0.0, 0.2, -0.2)          # 两两 cos：0.980 / 0.980 / 0.921
    # ★ 三个**范数不同**的向量。这不是装饰：insightface 的原始嵌入没有归一化
    #   （`arcface_onnx.get_feat` 直接返回网络输出），而"先归一化再平均"和
    #   "直接平均"只有在**范数不等**时才给出不同结果。
    #   用等范数的素材，两种写法逐位相同 —— 那条断言就成了摆设：
    #   反向验证时把它改成 `np.mean` 依然全绿（这个坑我踩过一次）。
    scales = (3.0, 1.0, 0.5)
    pids = []
    for i, a in enumerate(angles):
        pids.append(put(cache2, [face_at(0, unit_angle(a) * scales[i])],
                        source=f"角度{i}.jpg")["photo_id"])
    out2 = enroll_from_faces([(p, 0) for p in pids], "三张一致",
                             cache=cache2, model="stub", log=lambda *_: None)
    check("三张一致：入库成功", out2["ok"] is True, out2.get("reason", ""))

    want = min(cosine(unit_angle(a), unit_angle(b))
               for i, a in enumerate(angles) for b in list(angles)[i + 1:])
    p2 = store.get_person("三张一致")
    check("★ face_takes 存的是 3", p2["face_takes"] == 3, str(p2["face_takes"]))
    check(f"★ face_consistency 存的是两两最小余弦 {want:.6f}",
          abs(p2["face_consistency"] - want) < 1e-9,
          f"实际 {p2['face_consistency']}")
    check("★ 一致性是**最小值**不是平均（平均会高得多，检验取法）",
          want < float(np.mean([
              cosine(unit_angle(a), unit_angle(b))
              for i, a in enumerate(angles) for b in list(angles)[i + 1:]])),
          "这组素材里 min 与 mean 相等，这条断言证明不了取法")

    # 7c. 三张不一致
    cache3 = fresh_cache()
    bad = (0.0, 1.2, 2.4)              # 两两 cos：0.362 / -0.737 / 0.362
    pids3 = [put(cache3, [face_at(0, unit_angle(a))],
                 source=f"乱{i}.jpg")["photo_id"] for i, a in enumerate(bad)]
    out3 = enroll_from_faces([(p, 0) for p in pids3], "三张不一致",
                             cache=cache3, model="stub", log=lambda *_: None)
    check("三张不一致：不入库", out3["ok"] is False)
    check("★ 探针：`get_person` 对**已入库**的人返回得出来（否则下面那条是空的）",
          store.get_person("三张一致") is not None)
    check("★★ 不一致的那个人**库里没有向量**",
          "三张不一致" not in store.get_face_embeddings(model="stub")["names"],
          f"实际 {store.get_face_embeddings(model='stub')['names']}")
    check("不入库时**不建档**（不留半个空壳让人以为录过了）",
          store.get_person("三张不一致") is None)
    check("原因里报了实际的相似度和要求的门槛",
          f"{out3['consistency']:.2f}" in out3["reason"]
          and "0.45" in out3["reason"],
          out3["reason"])

    # 7d. 均值是「先归一化再平均」
    raw = [unit_angle(a) * scales[i] for i, a in enumerate(angles)]
    want_vec = mean_unit_vectors(raw)
    naive = np.mean(raw, axis=0)                 # 按范数加权的那种写法
    check("○ 探针：三个向量的范数确实不等（否则下面两条证明不了取法）",
          len({round(float(np.linalg.norm(v)), 6) for v in raw}) == 3,
          f"实际范数 {[round(float(np.linalg.norm(v)), 3) for v in raw]}")
    check("○ 探针：两种写法在这组素材上给出的方向确实不同",
          cosine(want_vec, naive) < 0.9999,
          f"两种写法余弦 {cosine(want_vec, naive):.6f} —— 素材选得让它们分不开")

    got = store.get_face_embeddings(model="stub")
    got_vec = got["vectors"][got["names"].index("三张一致")]
    check("★ 库里的向量 == mean_unit_vectors（不是直接 np.mean 原始向量）",
          abs(cosine(got_vec, want_vec) - 1.0) < 1e-6,
          f"余弦 {cosine(got_vec, want_vec):.6f}")
    check("★ 也不是「按范数加权」那个方向",
          cosine(got_vec, naive) < 0.9999,
          f"与加权均值的余弦 {cosine(got_vec, naive):.6f} —— 说明存的是加权均值")


# ── 8. 缓存的上限 ─────────────────────────────────────────────

def test_cache_capacity():
    section("8. 缓存有上限 —— 拖 200 张然后走开不会把内存吃掉")

    check("上限是个有限的数", 0 < MAX_CACHED_PHOTOS < 1000, str(MAX_CACHED_PHOTOS))

    cache = fresh_cache(max_photos=2)
    ids = []
    for i in range(3):
        ids.append(put(cache, [face_at(0, unit_angle(0.1 * i))],
                       source=f"{i}.jpg")["photo_id"])
    check("只留得下 2 张", len(cache) == 2, f"实际 {len(cache)}")
    check("★ 丢的是**最旧的**", cache.get(ids[0]) is None)
    check("★ 最新的那张还在（用户正在用的是它）", cache.get(ids[2]) is not None)

    cache.clear()
    check("clear() 之后是空的", len(cache) == 0 and cache.get(ids[2]) is None)


# ── 9. 结构性：只留特征、只有一处入库 ───────────────────────────

def _count_calls(src, name):
    """AST 数**函数调用**次数。★ 不用子串 —— 本项目注释里真的会写这些名字。"""
    n = 0
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr == name:
            n += 1
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id == name:
            n += 1
    return n


def _count_defs(src, name):
    """AST 数函数**定义**次数（含类方法 —— 所以必须 `ast.walk`，
    只看 `tree.body` 会数到 0，而"0 == 0"式的空断言正是要避免的）"""
    return sum(1 for node in ast.walk(ast.parse(src))
               if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
               and node.name == name)


def test_structure():
    section("9. 结构性守卫：只留特征、只有一处入库、只有一处解码")

    flow_src = (SRC / "vision" / "face_flow.py").read_text(encoding="utf-8")
    eng_src = (SRC / "vision" / "face_engine.py").read_text(encoding="utf-8")

    check("★ `set_face_embedding` 在 face_flow.py 里只有 1 处调用",
          _count_calls(flow_src, "set_face_embedding") == 1,
          f"实际 {_count_calls(flow_src, 'set_face_embedding')} 处 —— "
          f"两处就会让 model=/name= 有两份，改一处漏一处")
    # ★ 全项目**恰好三个**入库路径，而且必须就是我们知道的这三个：
    #   1. `src/modules/vision.py` —— agent 的现场采集（连拍多张取平均，
    #      不查一致性；它比照片那条路早，不在本次范围里）
    #   2. `src/vision/face_flow.py` —— 照片那条路（多张照片走一致性闸门）
    #   3. `src/web/enroll_app.py` —— 独立录入程序的现场采集
    #   写成"恰好这三个"而不是"没有第四个"：出现第四个时，这里要能说出
    #   是哪个文件。
    #
    #   ★ 第 3 个**不是**第二份实现：它 `from src.vision.face_flow import
    #     FACE_CAPTURE_SHOTS, capture_from_camera`，连"拍几张"都是同一份
    #     常量；它自己只负责摄像头的开关时机（"我们打开的才由我们关"）
    #     和落库时 `takes=1, consistency=None` —— 与 `vision.py` 同一个语义：
    #     连拍的几帧是同一场、同一秒、同一个角度的，不是几个独立样本。
    #     所以它落在这一条允许的范围里，而不是被这条断言挡下来。
    #     真正要挡的是"自己又写一条逐帧循环" —— 那件事由本文件第 9 节那条
    #     「`capture_from_camera` 全项目只有 1 个定义」守着（注入第二份
    #     定义就会红）。这一条管的是**谁写库**，那一条管的是**谁拍**。
    callers = sorted(p.relative_to(PROJECT_ROOT).as_posix()
                     for p in SRC.rglob("*.py")
                     if _count_calls(p.read_text(encoding="utf-8"),
                                     "set_face_embedding"))
    check("★ 全 src/ 里调用 `set_face_embedding` 的文件恰好是这三个",
          callers == ["src/modules/vision.py", "src/vision/face_flow.py",
                      "src/web/enroll_app.py"],
          f"实际 {callers}")
    check("合并走的是 mean_unit_vectors（先归一化再平均）",
          _count_calls(flow_src, "mean_unit_vectors") >= 1)
    check("★ 没有直接 `np.mean` 原始向量（那等于按范数加权）",
          _count_calls(flow_src, "mean") == 0,
          f"实际 {_count_calls(flow_src, 'mean')} 处")

    # ★ 「只留特征、原图从来没写过」的守卫。
    #   ⚠️ 先证明尺子能量出东西，再用它量"没有"。
    probe = "import cv2\ncv2.imwrite('x.jpg', img)\nopen('y', 'w').write('')\n"
    check("○ 探针：扫描器确实抓得到落盘/解码（否则下面两条恒真）",
          _count_calls(probe, "imwrite") == 1
          and _count_calls(probe, "open") == 1)
    for name in ("imwrite", "imdecode", "imencode", "open", "NamedTemporaryFile",
                 "mkstemp"):
        check(f"★ face_flow.py 里没有 `{name}`（原图从来没写过，也没解析过）",
              _count_calls(flow_src, name) == 0,
              f"实际 {_count_calls(flow_src, name)} 处")

    check("★ 全项目 `cv2.imdecode` 恰好 1 处（就那一处 _imdecode）",
          sum(_count_calls(p.read_text(encoding="utf-8"), "imdecode")
              for p in list(SRC.rglob("*.py"))
              + list((PROJECT_ROOT / "scripts").glob("*.py"))) == 1,
          "多一处解码路径，就会多一套归一化分母")
    check("★ `_imdecode` 在 face_engine.py 里只有 1 个定义",
          _count_defs(eng_src, "_imdecode") == 1,
          f"实际 {_count_defs(eng_src, '_imdecode')} 个")
    check("detect_bytes 现在走 _imdecode（没有第二份解码）",
          "self._imdecode(" in eng_src)
    check("inspect_bytes 用的是 detect()（框与嵌入同一次检测）",
          _count_calls(eng_src, "detect") == 2,
          f"实际 {_count_calls(eng_src, 'detect')} 处调用 —— "
          f"detect_bytes 与 inspect_bytes 各一次")


# ── 10. 现场拍脸：摄像头 → 一个向量 ────────────────────────────

class StubCamera:
    """`CameraService` 的鸭子替身。

    只实现 `get_frame()` —— `capture_from_camera` 也只用它。真 `CameraService`
    会去开设备、起线程，而这一节要验的是**取脸的规则**，不是摄像头的实现。
    """

    def __init__(self, frames=(), *, always_none=False):
        self._frames = list(frames)
        self._always_none = always_none
        self.calls = 0

    def get_frame(self):
        self.calls += 1
        if self._always_none or not self._frames:
            return None, None
        return self.calls, self._frames.pop(0)


def _det_const(faces):
    """一个 `detect(frame) -> [...]` 桩：每帧都返回同一批脸"""
    return lambda frame: list(faces)


def _det_cycle(faces):
    """每帧换一张脸 —— 「同一个人在不同帧上给出不同嵌入」那条路要它。

    ★ 不能用 `_det_const([a, b])` 代替：手写的 bbox 撞成一样大时
      `max(...)` 平局返回**第一个**，于是永远只取到 a，"合并两个嵌入"
      根本没发生 —— 而断言可能照样通过（只取一张时
      `mean_unit_vectors([v])` 仍是一个合法单位向量）。
      这个坑是实测撞出来的：本来该是 1.0 的 cos 拿到了 **0.707**。
    """
    state = {"i": 0}

    def det(frame):
        f = faces[state["i"] % len(faces)]
        state["i"] += 1
        return [f]

    return det


def test_capture_from_camera():
    section("10. 现场拍脸 —— 取最大的脸、先归一化再平均、两种「没拍到」分开说")

    # ── 取的是**最大**的那张脸 ──────────────────────────────────
    small = face_at(0, unit_angle(0.0), bbox=[10, 10, 40, 40])        # 面积 1600
    big = face_at(1, unit_angle(1.0), bbox=[10, 10, 200, 200])       # 面积 40000
    cam = StubCamera([np.zeros((480, 640, 3), dtype="uint8")] * 8)
    r = capture_from_camera(cam, _det_const([small, big]), shots=3,
                            interval=0.0, log=lambda m: None)
    check("★ 多人画面里取的是**最大**的那张脸（不是第一张）",
          r["ok"] and cosine(r["vector"], unit_angle(1.0)) > 0.999,
          f"取到的是 {small['bbox'] if r['vector'] is None else ''} 那一张？"
          f"cos(结果, 大脸)={cosine(r['vector'], unit_angle(1.0)):.6f}")
    check("★ 报出了「画面里有 2 张脸」（界面靠它提示录的可能不是本人）",
          r["n_faces"] == 2, f"实际 {r['n_faces']}")
    check("shots 是**真正取到脸**的帧数", r["shots"] == 3, f"实际 {r['shots']}")

    # ── ★ 先归一化再平均（不是 np.mean）─────────────────────────
    #   v1 的范数是 v2 的 100 倍。两种写法都返回一个合法单位向量，
    #   只有角度不同 —— 这正是「静默漂移」的形态。
    v1 = (100.0 * unit_angle(0.0)).astype(np.float32)
    v2 = (1.0 * unit_angle(np.pi / 2)).astype(np.float32)
    cam = StubCamera([np.zeros((480, 640, 3), dtype="uint8")] * 8)
    r = capture_from_camera(cam, _det_cycle([face_at(0, v1), face_at(0, v2)]),
                            shots=2, interval=0.0, log=lambda m: None)
    want = mean_unit_vectors([v1, v2])
    naive = np.mean(np.stack([v1, v2]), axis=0)
    naive = naive / np.linalg.norm(naive)
    check("★ 合并走的是「先各自归一化再平均」",
          cosine(r["vector"], want) > 0.9999,
          f"cos(结果, mean_unit_vectors)={cosine(r['vector'], want):.6f}")
    check("★ 并且**不是** np.mean —— 那等于按范数加权（这里差 {:.1f}°）".format(
              float(np.degrees(np.arccos(np.clip(cosine(r["vector"], naive),
                                                -1, 1))))),
          cosine(r["vector"], naive) < 0.99,
          f"cos(结果, np.mean)={cosine(r['vector'], naive):.6f} "
          f"—— 说明合并那一步没归一化")
    check("返回的向量是单位向量",
          abs(float(np.linalg.norm(r["vector"])) - 1.0) < 1e-5,
          f"范数 {float(np.linalg.norm(r['vector'])):.6f}")

    # ── 没有嵌入的脸进不了均值 ─────────────────────────────────
    blind = face_at(0, unit_angle(0.0), bbox=[0, 0, 999, 999])
    blind["embedding"] = None                      # 最大，但没嵌入
    good = face_at(1, unit_angle(1.0), bbox=[10, 10, 100, 100])
    cam = StubCamera([np.zeros((480, 640, 3), dtype="uint8")] * 8)
    r = capture_from_camera(cam, _det_const([blind, good]), shots=2,
                            interval=0.0, log=lambda m: None)
    check("★ 没有嵌入的脸**既不算 n_faces 也不算进均值**（哪怕它是最大的）",
          r["ok"] and r["n_faces"] == 1
          and cosine(r["vector"], unit_angle(1.0)) > 0.999,
          f"n_faces={r['n_faces']} cos={cosine(r['vector'], unit_angle(1.0)):.6f}")

    # ── ★ 两种「没拍到」是两句话 ────────────────────────────────
    cam = StubCamera(always_none=True)
    t0 = time.monotonic()
    no_frame = capture_from_camera(cam, _det_const([good]), shots=5,
                                   timeout=0.4, interval=0.0,
                                   log=lambda m: None)
    elapsed = time.monotonic() - t0
    no_face = capture_from_camera(StubCamera([np.zeros((480, 640, 3), "uint8")] * 8),
                                  _det_const([]), shots=5, timeout=0.4,
                                  interval=0.0, log=lambda m: None)
    check("★ 一帧都没给 → 说的是摄像头，**不是**「没检测到人脸」",
          no_frame["ok"] is False and "摄像头" in no_frame["reason"]
          and "没检测到人脸" not in no_frame["reason"],
          f"实际 {no_frame['reason']}")
    check("★ 有人脸画面但检不到 → 说的是人脸，**不是**摄像头",
          no_face["ok"] is False and "没检测到人脸" in no_face["reason"],
          f"实际 {no_face['reason']}")
    check("★ 两条原因**不是同一句话**（合起来用户就分不清该修哪个）",
          no_frame["reason"] != no_face["reason"])
    check("一帧都没给时 shots = 0，vector = None",
          no_frame["shots"] == 0 and no_frame["vector"] is None)
    check("★ 超时是**有时间上限**的，不会一直等（实测 {:.2f}s / 上限 0.4s）".format(
              elapsed),
          elapsed < 3.0, f"实际 {elapsed:.2f}s")

    # ── 结构：规则只有一处 ─────────────────────────────────────
    vis_src = (SRC / "modules" / "vision.py").read_text(encoding="utf-8")

    def _in_function(src, outer, inner):
        """AST：`inner(...)` 这次调用是不是发生在 `outer` 这个函数体里。

        ★ 不用子串 —— 本项目注释里真的会写 `capture_from_camera()`
          （上面那段 docstring 就在写）。子串匹配会把注释算成调用。
        """
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.FunctionDef) and node.name == outer:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) \
                            and sub.func.id == inner:
                        return True
        return False

    probe = "def a():\n    b()\n"
    check("○ 探针：这个查找器确实找得到「在 a 里调了 b」",
          _in_function(probe, "a", "b") and not _in_function(probe, "a", "c"))
    check("★ `vision.register_face` 现在**委托**给 capture_from_camera",
          _in_function(vis_src, "register_face", "capture_from_camera"),
          "连拍的规则又回到 vision.py 里去了")
    check("★ `capture_from_camera` 全项目只有 1 个定义",
          sum(_count_defs(p.read_text(encoding="utf-8"), "capture_from_camera")
              for p in SRC.rglob("*.py")) == 1)
    check("★ `src/modules/vision.py` 里不再自己调 `mean_unit_vectors`"
          "（重新内联连拍循环必然要把它带回来）",
          _count_calls(vis_src, "mean_unit_vectors") == 0,
          f"实际 {_count_calls(vis_src, 'mean_unit_vectors')} 处 —— "
          f"要么是把循环抄回去了，要么是在那儿另算了一遍均值")


# ── 11. 真机：真模型 + 真解码 ──────────────────────────────────

def test_real_engine():
    section("11. 真机 —— 真 FaceEngine、真解码（不是桩）")

    d = Path(INSIGHTFACE_ROOT) / "models" / "buffalo_s"
    if not d.is_dir():
        skip(f"buffalo_s 模型不在 {d}，跳过真机这一节")
        return

    engine = FaceEngine(warmup=True)
    try:
        engine.app()
    except Exception as e:                              # noqa: BLE001
        check("真模型能加载", False, f"{type(e).__name__}: {e}")
        return

    cache = fresh_cache()
    r = inspect_photo(make_jpeg(640, 480), engine=engine, cache=cache,
                      source="纯色图.jpg")
    check("★ 真模型跑通了（没有异常逃出来）", "reason" in r)
    check("★ 纯色图上检不到脸 —— 走的是「没有人脸」那条，不是别的",
          r["ok"] is False and "没检测到人脸" in r["reason"],
          f"ok={r['ok']} reason={r['reason']}")
    check("尺寸仍然是真的（检测失败也要把图解出来了）",
          (r["width"], r["height"]) == (640, 480),
          f"实际 {r['width']}x{r['height']}")
    note("★ 真照片上的人脸检测需要真人照片 —— 那一步在 Phase 9 的人工验收里"
         "（脚本造不出人脸，造出来的图正是上面这条「检不到」）")


def main():
    for fn in (test_three_failures, test_only_boxes_leave,
               test_normalization_from_real_decode, test_click_selects_the_right_face,
               test_same_face_twice, test_expiry, test_single_multi_inconsistent,
               test_cache_capacity, test_structure, test_capture_from_camera,
               test_real_engine):
        fn()

    total = len(_results)
    passed = sum(_results)
    print(f"\n{'═' * 56}")
    print(f"照片录入：{passed}/{total} 通过")
    if passed != total:
        print(f"★ {total - passed} 条失败")
    print(f"{'═' * 56}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
