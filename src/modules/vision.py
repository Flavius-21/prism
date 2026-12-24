"""视觉模块 - 常驻人脸检测与识别

**本文件的心脏是「感知事件自写」**：所有判断都在这里完成，绝不过 LLM。

为什么这条如此重要（上一轮血的教训）：让 LLM 从自然语言里判断事件分类，
同一个事件会被记成 `person_detected` / `人脸出现` / `人员检测` 三种，
因为**分类本身有歧义** —— "门口有个人"这句话，路过/到访/陌生人三种解释
都成立。而真正有资格判断的是这个模块：只有它知道有没有检测到人脸、
这个人登记过没有、出现了几帧。让模型猜，就是用户说的"考验其能力"。

所以：模块负责「何时写」，store 负责「写得幂等」。

三层去重，各司其职：
  1. 会话模型层（store 的 _open_visit_id）—— 同一人不写第二条未结束到访
  2. 迁移检测层（本模块的 _present）—— **只在集合变化时**调 store，
     这是消除帧级重复的关键
  3. 冷却层（本模块的 _unknown_recent）—— 陌生人没有会话模型，
     节流必须自己做
"""

import threading
import time

# src.paths 必须最先导入：它把 matplotlib 等缓存导流到 D 盘。
# ultralytics 会拖进 matplotlib，而 matplotlib 一被 import 就写字体缓存 ——
# 若它早于 paths 被导入，缓存就落到 C 盘了（实测踩过）。
from src.paths import INSIGHTFACE_ROOT, YOLO_WEIGHTS  # noqa: F401

from src.config import get_config
from src.memory.store import PERSON_ROLES, store
from src.modules.base import Module
from src.modules.camera import camera
from src.vision.behavior import BehaviorAnalyzer, action_text
from src.vision.bodies import BodyTracker, body_for_face
from src.vision.emotion import (EmotionClassifier, LABELS_ZH, can_judge,
                                crop_face, pick)
from src.vision.face_engine import FaceEngine
from src.vision.face_flow import capture_from_camera
from src.vision.objects import ObjectDetector
from src.vision.pose import PoseEstimator
from src.vision.risk import LEVEL_ZH, PersonRisk, RiskEngine
from src.vision.tracker import Tracker

#: 陌生人聚类池的上限（条数）。每条是一个 512 维 float32 ≈ 2KB，
#: 200 条约 400KB。见 _handle_unknown 里为什么需要这个上限
MAX_UNKNOWN_POOL = 200

#: 这份表里**没有** `device` —— 它原来有一个 `"device": "cpu"`，但全工程
#: 没有任何一行读它（2026-09-14 Phase 7 扫出来的）。引擎的 device 是构造
#: 参数里硬编码的 `"cpu"`（pose.py / objects.py / face_engine），理由没变：
#: 显存要全留给 qwen3.5:9b。`scripts/test_config.py` 第 3 节盯着这条 ——
#: 表里再加一个没人读的键，它会红。
DEFAULTS = {
    "model": "buffalo_s",
    "threads": 2,
    "det_size": [320, 320],
    "detect_interval_ms": 200,
    "match_threshold": 0.45,
    #: 低于这个分数算「完全不认识」，不进模糊带
    "fuzzy_threshold": 0.30,
    "confirm_frames": 3,
    "leave_seconds": 12,
    "unknown_cooldown_seconds": 300,
    "unknown_match_threshold": 0.30,
    # 运动检测：连续多少秒「有运动但没脸」才记一条
    "motion_seconds": 5,
    "motion_threshold": 25,
}


def _cfg():
    """读配置并与默认值合并，缺项用默认值补"""
    merged = dict(DEFAULTS)
    user = get_config("vision") or {}
    for k, v in user.items():
        if v is not None:
            merged[k] = v
    return merged


#: 头框上跟不跟着显示线索。**用户运行时偏好**，不是配置项。
#:
#: ★ 默认 False（用户 2026-09-14 拍板）：头框上平时只有「风险等级：中」这一行，
#:   想看**为什么**（「· 快速移动」）得自己把开关扳开。理由是那句话很短、
#:   而头框上已经有动作 / 表情 / 风险三行了，人一多就糊在一起。
#:   （★ 这三行是 2026-09-14 定为「动作 → 表情 → 风险」的，见 `page.py`
#:   头框那段注释；本条原文写的是「身份**和表情**两行」并断言头框上从来没有
#:   表情 —— 那句话在表情上屏之后就成了假话，Phase 7 收口时改掉。）
#:   同一条约束在 `page.py` 的态势面板里也写着（那里也不摆「表情」行 ——
#:   但理由不同：那一块说的是整帧 / 环境，表情是**某个人的脸**）。
#: ★ 这是**显示偏好**，判据不在这里 —— 等级算不算得出来、发到哪一档，
#:   全在 `_person_risk` / `_risk_payload` 那一路，扳这个开关不动任何判断。
PERSON_CLUES_DEFAULT = False


def person_clues_enabled():
    """头框上要不要显示线索？**每次现读** `data/vision.json`。

    与听觉的 `voice_reply_enabled()` 同一个形状、同一份实现
    （`src/prefs.py`）—— 网页勾一下立刻生效，不用重启视觉模块。
    （反面教材：`VisionModule._cfg` 是 `start()` 时缓存的，走它的键
    都得重启模块才改得动，而这个开关是**用户在飞行中扳的**。）
    """
    from src.paths import VISION_PREFS
    from src.prefs import load

    return load(VISION_PREFS, "person_clues", PERSON_CLUES_DEFAULT)


def set_person_clues(ok):
    """把「头框上显不显示线索」写进 `data/vision.json`。返回 `(ok, 说明)`。

    写失败要让调用方知道 —— 网页那个勾选框勾完立刻重画，写没成功却显示成功，
    用户会以为设置生效了。
    """
    from src.paths import VISION_PREFS
    from src.prefs import save

    ok, why = save(VISION_PREFS, "person_clues", ok)
    if not ok:
        return False, why
    return True, ("头框上会跟一句线索" if ok else "头框上只显示风险等级")


class VisionModule(Module):
    """人脸检测与识别。常驻线程，感知结果直接写进记忆。"""

    name = "vision"
    description = "摄像头人脸识别，感知结果自动写入记忆"
    #: 视觉是核心能力，默认开（用户说：核心自动启，其余可开关）
    default_enabled = False
    #: 这些工具在模块关闭时**不摘除**，而是返回可读的中文拒绝语。
    #: 理由见 base.py 文件头规则 1
    tools = ("camera_status", "face_register", "object_detect", "camera_snapshot")

    def __init__(self):
        self._cfg = _cfg()

        # 模型（懒加载，便于 check() 不加载）
        # 人脸那部分委托给 src/vision/face_engine.py —— 那是个**不碰库、不碰
        # 配置**的纯算法层，独立程序（人物档案录入）直接用它，
        # 不必 import 本模块（那会顺带打开并迁移真实数据库、建单例、改环境变量）。
        # 加载策略（懒 + 只一次 + 失败粘住）也随之搬了过去。
        self._engine = FaceEngine(
            model=self._cfg["model"],
            det_size=tuple(self._cfg["det_size"]),
            threads=int(self._cfg["threads"]),
        )
        self._app = None
        self._yolo = None
        self._model_lock = threading.Lock()
        self._model_error = None

        # 常驻循环
        self._thread = None
        self._stop_event = threading.Event()
        self._started_at = None

        # 在场追踪（迟滞用）
        self._present = {}        # name -> 最后一次看到的时刻
        self._pending = {}        # name -> 连续确认帧数
        self._multi_hits = 0      # 连续「多人」帧数
        self._multi_active = False
        self._motion_hits = 0     # 连续「有运动无脸」帧数
        self._motion_active = False

        # 陌生人节流。池子是 [{"vec": 归一化向量, "at": ts, "n": 帧数, "logged": 是否已记录}]
        # logged 这个标志是必需的，见 _handle_unknown 的说明
        self._unknown_recent = []
        #: 上次写 person_unknown 的时刻。**这是时间下限，不是统计量** ——
        #: 没有它，聚类一失手就能无限刷屏（实测踩过）
        self._last_unknown_at = None

        # 最新一帧的检测结果，给网页用
        self._people_lock = threading.Lock()
        self._people = []
        self._people_seq = None

        # 追踪器：纯数据收集，轨迹 / 画面相对速度 / 方向喂给后面的行为分析，
        # 不上屏（用户拍板：实时画面只写风险等级 + 正在做什么）
        self._tracker = Tracker()

        # ── 态势（视觉增强 Phase 5）──
        # 第二个 Tracker：这个跟的是**身体框**（姿态那条线），上面那个跟的是
        # 脸框（界面上的框与编号）。两者输入不同、消费者不同，但共用同一份
        # `tracker.py` 实现 —— 没有第二份「同一把尺子」。
        self._body_tracker = BodyTracker()
        self._behavior = BehaviorAnalyzer()
        self._risk = RiskEngine()
        #: 姿态 / 识物 / 表情推理器：**懒加载** —— 常驻循环只为人脸付启动成本，
        #: 这三个模型等第一次态势 tick 再建（各约 1–2 秒）
        self._pose_est = None
        self._object_det = None
        self._emo_cls = None
        #: 最近一次的风险评估结果（给状态接口 / 网页横幅用）
        self._last_risk = {}
        #: 最近一条落库的 `risk_elevated` 的 id。**单独存一份**是因为
        #: `_last_risk` 每 tick 整个换掉，`risk_id` 只在写库那一 tick 存在 ——
        #: 横幅要按它记「已读」，隔一个 tick 就查无此 id，等于每 250ms
        #: 让用户重新读一遍同一条风险。等级掉下去时清掉（那时横幅本来就该消失）。
        self._last_risk_id = None

        # ── 每个人的风险等级（视觉增强 Phase 6b）──
        #: `{track_id: assess() 结果}`，每 tick 整个换掉。
        #: ★ 发布路径按**几何**把它贴到对应的头框上（`body_for_face()`），
        #:   track_id 到此为止 —— 前端拿到的只有「这个框的等级」。
        self._person_risk = PersonRisk()
        self._person_levels = {}

        # 统计
        self._stats = {"frames": 0, "detections": 0, "last_ms": 0.0,
                       "errors": 0, "risk_ticks": 0, "risk_errors": 0,
                       "emotion_errors": 0}

    # ─────────────── 依赖检查 ───────────────

    @staticmethod
    def check():
        """检查依赖是否齐备。**不 import 重库**，只查是否存在。

        用 find_spec 而不是 import：注册阶段就要能回答「这个模块能不能用」，
        但真去 import cv2/insightface 会让启动慢好几秒，还会把模型框架
        拖进根本不用视觉的进程里。
        """
        import importlib.util

        missing = []
        for mod, why in (
            ("cv2", "opencv-python"),
            ("insightface", "insightface"),
            ("onnxruntime", "onnxruntime"),
            ("numpy", "numpy"),
        ):
            if importlib.util.find_spec(mod) is None:
                missing.append(why)

        if missing:
            return False, "缺少依赖: " + "、".join(missing)

        from pathlib import Path

        model_dir = Path(INSIGHTFACE_ROOT) / "models" / str(_cfg()["model"])
        if not model_dir.is_dir() or not list(model_dir.glob("*.onnx")):
            return False, (f"模型文件未就位: {model_dir}\n"
                           f"　　请先运行 scripts/check_vision_env.py 排查")

        return True, "依赖与模型齐备"

    # ─────────────── 模型加载 ───────────────

    def _load_model(self):
        """加载人脸模型。只加载一次。

        ★ 真正的实现在 `src/vision/face_engine.py`（那边有完整的参数说明，
          以及"sess_options 从来没被传进去"这个 bug 的来龙去脉）。
          这里保留这一层，有两个不肯去掉的理由：

          1. `scripts/test_face.py` 直接调它，并对返回值查 `app.models`
             逐个验 providers —— 那条断言比封装边界重要
          2. 它返回的是**底层 `FaceAnalysis`**，不是 `FaceEngine`，
             所以那个测试一个字都不用改

        `_model_error` 仍然留着：`detect_objects`（YOLO）与状态接口读它。
        """
        with self._model_lock:
            if self._app is not None:
                return self._app
            if self._model_error:
                raise RuntimeError(self._model_error)

            try:
                self._app = self._engine.app()
                return self._app
            except Exception as e:
                self._model_error = f"{type(e).__name__}: {e}"
                raise

    @property
    def model_loaded(self):
        # 两个都看：`_load_model()` 之外还有路能触发加载（`analyze` 直接走
        # engine），只查 `self._app` 会把"其实已经加载好了"报成没加载。
        return self._app is not None or self._engine.loaded

    # ─────────────── 识别 ───────────────

    def analyze(self, frame):
        """对一帧做检测+识别。返回检测结果列表（**不写任何事件**）

        拆成纯函数是有意的：判定逻辑（要不要写事件）与识别逻辑分开，
        测试时可以直接喂图给 analyze，不用起摄像头、不用起线程。

        Returns:
            [{"bbox": [x,y,w,h], "score": 分数, "name": 名字或 None,
              "person_id": id 或 None, "fuzzy": 是否落在模糊带,
              "candidate": 模糊带里最接近的名字, "embedding": 向量}, ...]
        """
        # 这一步纯粹是为了副作用：失败时把原因记进 `_model_error`，
        # 状态接口（`/api/state`）要读它来告诉用户"模型起不来"而不是
        # "画面里没人脸"。加载成功后再调 engine.detect 是零成本的。
        self._load_model()

        out = []
        for det in self._engine.detect(frame):
            item = {
                "bbox": det["bbox"],
                "score": det["score"],
                "name": None,
                "person_id": None,
                "fuzzy": False,
                "candidate": None,
                "candidate_score": None,
                "embedding": None,
            }

            emb = det["embedding"]
            if emb is not None:
                item["embedding"] = emb
                result = store.best_match(emb, model=self._cfg["model"], top_k=1)
                matches = result.get("matches") or []
                if matches:
                    best = matches[0]
                    item["candidate"] = best["name"]
                    item["candidate_score"] = round(best["score"], 3)

                    if best["score"] >= float(self._cfg["match_threshold"]):
                        item["name"] = best["name"]
                        item["person_id"] = self._person_id(best["name"])
                    elif best["score"] >= float(self._cfg["fuzzy_threshold"]):
                        # 模糊带：按未知处理，但把候选记下来。
                        # 危险的失败是**误接受** —— 把陌生人静默记成家人，
                        # 然后触发一条规则。误拒绝只是显示"陌生人"，可见可恢复。
                        item["fuzzy"] = True
            out.append(item)

        return out

    def _person_id(self, name):
        """取人物 id。界面用 id 取模选框颜色 —— 用 hash(名字) 不行，
        Python 的字符串哈希每个进程都不一样，重启后颜色会变。"""
        for p in store.list_people():
            if p["name"] == name:
                return p["id"]
        return None

    # ─────────────── 人脸录入 ───────────────

    def register_face(self, name, shots=5, source=0):
        """录入人脸：连拍多张取平均，提高鲁棒性

        单张容易受角度、光照、表情影响。取多张的平均向量比任何一张都稳。

        ★ 连拍那套规则（5 张 / 12 秒 / 0.25 秒间隔 / 取最大人脸 /
          先归一化再平均）**不在这里**，在 `face_flow.capture_from_camera`。
          独立录入程序也要现场拍脸，规则写两份就会漂移 —— 而这条流水线上
          漂移的代价是静默的（`np.mean` 和 `mean_unit_vectors` 都返回一个
          合法向量，只有精度不同）。见那个函数的 docstring。

        ⚠️ `source` 参数**从来没用过**（历史上想选摄像头设备，实际没接进
          `camera.start()`）。留着是因为它出现在两个调用点的签名里，
          删掉要一起改；但它现在是个**假的**旋钮 —— 传 1 不会换摄像头。

        Returns:
            {"status": "ok"/"error", "message": ...}
        """
        if not camera.running:
            return {"status": "error", "message": "摄像头未运行，请先打开视觉模块"}

        got = capture_from_camera(camera, self.analyze, shots=shots, log=print)
        if not got["ok"]:
            return {"status": "error", "message": got["reason"]}

        _, dim = store.set_face_embedding(
            name, got["vector"], model=self._cfg["model"]
        )

        return {
            "status": "ok",
            "message": f"已录入 {name}（{got['shots']} 张取平均，{dim} 维）",
            "shots": got["shots"],
        }

    # ─────────────── 物体检测（懒加载）───────────────

    def detect_objects(self, frame, confidence=0.5):
        """YOLO 物体检测。**不在 start() 时加载** —— 常驻循环只需要人脸，
        为一个偶发能力付 1-2 秒启动不划算，等真要用再加载并缓存。

        权重传绝对路径：只给 "yolov8n.pt" 的话，ultralytics 先在当前工作目录
        找、找不到就联网下载，两个落点都不可控（当前目录还会随启动方式变）。
        """
        with self._model_lock:
            if self._yolo is None:
                from ultralytics import YOLO

                if not YOLO_WEIGHTS.is_file():
                    raise FileNotFoundError(f"YOLO 权重不存在: {YOLO_WEIGHTS}")
                self._yolo = YOLO(str(YOLO_WEIGHTS))

        results = self._yolo(frame, conf=confidence, verbose=False)
        out = []
        for r in results:
            names = r.names
            for box in r.boxes:
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
                out.append({
                    "class_en": names[int(box.cls)],
                    "confidence": round(float(box.conf), 3),
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                })
        return out

    # ─────────────── 启停 ───────────────

    def start(self, index=None, size=None, fps=None):
        """启动：先起摄像头，再起推理线程。返回 (ok, message)"""
        if self._thread and self._thread.is_alive():
            return True, "视觉模块已在运行"

        s_cfg = (get_config("sensors") or {}).get("camera") or {}
        index = s_cfg.get("default_index", 0) if index is None else index
        size = tuple(s_cfg.get("resolution") or (1280, 720)) if size is None else size
        fps = s_cfg.get("fps", 30) if fps is None else fps

        # 摄像头由视觉模块持有：单独一个摄像头没有意义，
        # 而 /modules on vision 要让「摄像头灯亮」这件事一步到位
        if not camera.running:
            ok, msg = camera.start(index=index, size=size, fps=fps)
            if not ok:
                return False, msg

        self._stop_event.clear()
        self._started_at = time.time()
        self._thread = threading.Thread(
            target=self._loop, name="vision-infer", daemon=True
        )
        self._thread.start()

        store.log_event("system_event", detail="视觉模块已启动", level="info")
        return True, "视觉模块已启动"

    def stop(self, timeout=5.0):
        """停止。**必须收尾在场记录**，否则每次正常重启都凭空造一批
        「中断的到访」—— 这是可测的具体要求，不是可选项。"""
        if self._thread is None or not self._thread.is_alive():
            camera.stop()
            self._finalize_presence()
            return True, "视觉模块未运行"

        self._stop_event.set()
        self._thread.join(timeout=timeout)
        alive = self._thread.is_alive()
        self._thread = None

        camera.stop()
        self._finalize_presence()

        store.log_event("system_event", detail="视觉模块已停止", level="info")
        if alive:
            return False, f"推理线程 {timeout}s 内未退出"
        return True, "视觉模块已停止"

    def _finalize_presence(self):
        """给所有还在场的人补上结束时间"""
        for name in list(self._present.keys()):
            try:
                store.end_visit(name)
            except Exception:
                pass
        self._present.clear()
        self._pending.clear()
        self._tracker.reset()
        # 轨迹与线索窗口都是「这一段时间的画面」，停了就该清 ——
        # 不清的话下次启动会拿上一轮的轨迹继续算身份。
        # ★ 风险引擎的**冷却不清**（`RiskEngine.reset()` 里刻意保留）：
        #   它记的是已经写进记忆的那条，重启不该让同一起事件再写一条。
        self._body_tracker.reset()
        self._behavior.reset()
        self._risk.reset()
        self._last_risk = {}
        self._last_risk_id = None
        # 每个人的窗口同样要清：不清的话下次启动时，新轨迹只要拿到同一个
        # track_id，就会继承上一个人的线索历史
        self._person_risk.reset()
        self._person_levels = {}
        with self._people_lock:
            self._people = []

    @property
    def running(self):
        return self._thread is not None and self._thread.is_alive()

    # ─────────────── 常驻循环 ───────────────

    def _loop(self):
        interval = max(0.05, float(self._cfg["detect_interval_ms"]) / 1000.0)
        fail_streak = 0

        while not self._stop_event.is_set():
            t0 = time.monotonic()

            seq, frame = camera.get_frame()
            if frame is None:
                fail_streak += 1
                if fail_streak > 100:      # 约 20 秒取不到帧，歇一会儿
                    self._stop_event.wait(1.0)
                else:
                    time.sleep(0.05)
                continue
            fail_streak = 0

            try:
                detections = self.analyze(frame)
                tracks = self._tracker.update(detections)
                self._stats["frames"] += 1
                self._stats["last_ms"] = round((time.monotonic() - t0) * 1000, 1)
                self._stats["detections"] += len(detections)
            except Exception as e:
                self._stats["errors"] += 1
                if self._stats["errors"] <= 3:
                    print(f"  ⚠️  视觉推理出错: {type(e).__name__}: {e}")
                self._stop_event.wait(1.0)
                continue

            self._publish(detections, frame, seq)
            self._decide(detections, frame)
            self._assess_risk(detections, frame)

            elapsed = time.monotonic() - t0
            if elapsed < interval:
                self._stop_event.wait(interval - elapsed)

    def _publish(self, detections, frame, seq):
        """把这一帧的「画面中的人」存下来给网页用（归一化坐标）。

        ★ 遍历的是**身体轨迹**，不是人脸检测 —— 用户的模型是「**脸是入口，
          不是载体**」：靠脸**确认**身份，确认之后锁定到身体轨迹，此后转身
          也有框、也有名字。旧写法遍历人脸框，人一转过身去框就没了。
        ★ 身体框来自**上一次行为 tick**（姿态被节流到 4Hz）—— 最多 250ms 前，
          而脸框是这一帧的。站着不动的人无影响；走得快的人可能有一两帧对不
          上，那几帧的头框由姿态那一级顶着，框不会消失。
        """
        h, w = frame.shape[:2]

        # 人表整表查一次（id → 姓名 + 角色），不在循环里逐个查
        try:
            people = store.people_index()
        except Exception:
            # 查不到不该让整个视觉循环挂掉：没有角色就是「没颜色信息」，
            # 前端会落到陌生人那条分支，比黑屏好
            people = {}
        roles = {v["name"]: v["role"] for v in people.values()}

        bodies = self._behavior.result().get("bodies") or []

        # 这一帧有脸的：按 `body_for_face()` 挂到它所属的那条身体轨迹上。
        # ★ 与身份绑定用的是**同一个函数** —— 各写一份的话，表现是名字/风险
        #   挂到旁边那个人头上：数字都在合理范围内，只是属于别人。
        by_body = {}
        for d in detections:
            j = body_for_face(d["bbox"], bodies)
            if j is not None and j not in by_body:
                by_body[j] = d

        items = []
        for j, b in enumerate(bodies):
            d = by_body.get(j)
            # 身份：脸看得见时用这一帧的识别结果；看不见时靠身体轨迹上的绑定
            # —— **名字因此不会随转身消失**（硬规格）。
            # ★ 绑定优先于这一帧的脸：绑上之后就不再改（`bodies.py` 的硬规格
            #   ——旧主体还活着时不许悄悄改绑），而"这一帧的脸"在绑定确认之前
            #   （头 3 帧）是唯一的身份来源，那时还没有绑定可读。
            pid = b.get("person_id")
            if pid is None and d:
                pid = d["person_id"]
            rec = people.get(pid) if pid is not None else None
            name = (rec or {}).get("name") or (d["name"] if d else None)
            role = roles.get(name) if name else None
            # 头框：有脸就用**人脸框**（10Hz、比姿态准），没有就用姿态推的
            # 那一级（`pose.head_box()` 的三级瀑布）；两级都给不出就是 None，
            # 那时前端不画框 —— 不编一个位置出来。
            box = (d["bbox"] if d else None) or b.get("head")
            item = {
                # ★ 身体轨迹的编号，**只当 DOM key 与归并键，永远不渲染**
                #   （口径同旧版的 `track_id`；硬规格：轨迹 / trackId 不上屏）
                "body_id": b.get("track_id"),
                # `[x, y, w, h]`，**归一化** 0-1：网页那边画面是缩放显示的，
                # 给像素坐标前端还得按当前显示尺寸再换算一次，窗口一改就错位
                "head": ([round(v / s, 4) for v, s in zip(box, (w, h, w, h))]
                         if box else None),
                "name": name,
                "person_id": pid,
                # 角色决定框的颜色。中文名在这里一并给出，前端就不必
                # 再抄一份词表 —— 词表放两份，改一边漏一边是迟早的事。
                # 没匹配上人时 role 为 None，前端走「陌生人」分支
                "role": role,
                "role_desc": PERSON_ROLES.get(role, "") if role else "",
                "fuzzy": bool(d["fuzzy"]) if d else False,
                "candidate": d["candidate"] if d else None,
                # 有脸但没认出来 = 陌生人判据（`behavior.identity_clues()` 同一条）
                "face": bool(b.get("face")),
                # **此刻**在做什么。与 8 秒窗口里那些线索是两件事，
                # 见 `behavior.action_text()`。
                "act": action_text(b),
                # **此刻**的表情（中文短语，`emotion.LABELS_ZH`）。
                # ★ 取不到就是空串 → 前端那一行**不出现**（用户 2026-09-14：
                #   「信息框那里若有数据采集不到就不显示对应信息」）。
                #   `act` 走的是同一条规矩，值也同样是空串。
                "emo": b.get("emo") or "",
            }
            # 这个人自己的风险等级。★ 低 / 中 / 高三档**都发**（见
            # `_risk_payload()`）；★ 但"没有这一档"**不许编** ——
            # `_person_levels` 里确实没有他时（人刚出现，行为 tick 还没轮到）
            # **整个键不发**，前端那一瞬只显示名字。绝不 `or "low"` 兜底：
            # 那是把"还没算"说成"算过了，是低"。
            lv = self._person_levels.get(b.get("track_id"))
            if lv:
                item["risk"] = self._risk_payload(lv)
            items.append(item)

        with self._people_lock:
            self._people = items
            self._people_seq = seq

    def latest_people(self):
        """给网页 / SSE 用的「画面中的人」"""
        with self._people_lock:
            return {
                "seq": self._people_seq,
                "people": list(self._people),
                "stats": dict(self._stats),
            }

    # ─────────────── 判定与写事件（本模块的心脏）───────────────

    def _decide(self, detections, frame):
        """根据这一帧的检测结果决定要不要写事件

        **全部判断在这里完成，绝不过 LLM。** 见文件头的说明。
        """
        now = time.time()
        cfg = self._cfg
        confirm = int(cfg["confirm_frames"])
        leave = float(cfg["leave_seconds"])

        # ── 1. 按名字统计这一帧 ──
        seen_known = set()
        unknown_faces = []
        multi = False

        named = [d for d in detections if d["name"]]
        if len(detections) >= 2:
            multi = True

        for d in detections:
            if d["name"]:
                seen_known.add(d["name"])
            elif d["embedding"] is not None:
                unknown_faces.append(d)

        # ── 2. 已知的人：迟滞确认 ──
        # 连续 confirm 帧同名才算「在场」。没有迟滞的话，到访日志会被
        # 5fps 的记录刷满 —— 这是决定体验的第一因素
        for name in seen_known:
            self._pending[name] = self._pending.get(name, 0) + 1

            if name in self._present:
                self._present[name] = now          # 只是刷新，不重复写事件
            elif self._pending[name] >= confirm:
                # 迁移检测层：**只在集合变化时**调 store
                eid, created = store.start_visit(name)
                self._present[name] = now
                if created:
                    print(f"  👤 {name} 进入画面")

        # 这一帧没看到的人，确认计数清零
        for name in list(self._pending.keys()):
            if name not in seen_known:
                del self._pending[name]

        # ── 3. 离开判定 ──
        for name in list(self._present.keys()):
            if now - self._present[name] >= leave:
                store.end_visit(name)
                del self._present[name]
                print(f"  👋 {name} 离开画面")

        # ── 4. 陌生人（带节流）──
        if unknown_faces:
            self._handle_unknown(unknown_faces, now)

        # ── 5. 多人 ──
        if multi:
            self._multi_hits += 1
            if self._multi_hits >= confirm and not self._multi_active:
                self._multi_active = True
                store.log_event(
                    "person_multiple",
                    detail=f"画面中同时出现 {len(detections)} 个人",
                    level="info",
                )
        else:
            self._multi_hits = 0
            self._multi_active = False

        # ── 6. 有运动但持续无脸 ──
        self._check_motion(detections, frame, now)

    def _handle_unknown(self, unknown_faces, now):
        """陌生人节流：聚类 + 时间下限，两层都要

        两层各挡一种失败，缺一层就漏：

          · **只用聚类** —— 同一个人换个角度/侧过脸，相似度会掉破 0.30，
            于是被当成"新面孔"再记一条。实测撞到过：一个人在镜头前
            待了 30 秒，记了 5 条 person_unknown。
            这就是为什么必须有时间下限：**聚类是启发式，会失手；
            时间下限是硬的，失手时它兜底。**

        实测下来这个失手比预想的频繁：静止场景下同一个人的连续帧相似度
        在 0.62-0.85（远高于 0.30），但真实运行时 30 秒就能产生 5 个不同
        的聚类。所以**不能把"聚类能分清同一个人"当成前提** —— 它只是
        一个能让同一时刻的两个陌生人各占一个条目的手段。
          · **只用时间冷却** —— 同时来两个陌生人时会漏记一个。

        ## 为什么"时间不够就先不记"不能简单地把人丢掉

        如果新面孔因为时间没到就丢弃，那第二个人**永远不会被记** ——
        下一帧它匹配上自己的池子条目，走的是"续期"分支，再也不进
        记录分支。正确做法是：池子条目带 `logged` 标志，先记下
        "有这么个人"，等冷却过去、他还在，再补记一条。这样：

          · 记录频率有硬上限（每人每冷却周期最多一条）
          · 同时来两个陌生人，两个都会被记（第二个晚一点，但不会丢）

        「故障被记成刷屏，等于没记」—— 这是拿"漏记一个陌生人"换来的。
        这笔买卖划算：漏记一个陌生人的代价是少一条 warning，
        刷屏的代价是整类记录都没法看了。
        """
        cfg = self._cfg
        cooldown = float(cfg["unknown_cooldown_seconds"])
        match_th = float(cfg["unknown_match_threshold"])

        # 清掉过期的
        self._unknown_recent = [
            u for u in self._unknown_recent if now - u["at"] < cooldown
        ]
        # 再加一道数量上限。过期清理已经能兜住，但那要等 5 分钟 ——
        # 聚类一失手就是每帧一个新条目，5fps × 300 秒能堆到上千个，
        # 每个 2KB。这是个有界的量，不是泄漏，但上界应该是写明的常数，
        # 而不是"取决于帧率和阈值碰巧怎么配合"。
        if len(self._unknown_recent) > MAX_UNKNOWN_POOL:
            self._unknown_recent = self._unknown_recent[-MAX_UNKNOWN_POOL:]

        import numpy as np

        for face in unknown_faces:
            emb = face["embedding"]
            norm = np.linalg.norm(emb)
            if norm <= 0:
                continue
            vec = emb / norm

            matched = None
            for u in self._unknown_recent:
                if float(np.dot(vec, u["vec"])) >= match_th:
                    matched = u
                    break

            if matched is not None:
                matched["at"] = now          # 还在，续期
                matched["n"] += 1
                if matched["logged"]:
                    continue
                # 之前被时间下限压住的那一位，现在到点了 —— 补记
                if self._cooled_down(now, cooldown):
                    matched["logged"] = True
                    self._emit_unknown(face, now)
                continue

            # 确实是个新面孔：先入池，记不记另说
            entry = {"vec": vec, "at": now, "n": 1, "logged": False}
            self._unknown_recent.append(entry)

            if self._cooled_down(now, cooldown):
                entry["logged"] = True
                self._emit_unknown(face, now)

    def _cooled_down(self, now, cooldown):
        """距上次写 person_unknown 是否已经过了冷却时间"""
        return (self._last_unknown_at is None
                or now - self._last_unknown_at >= cooldown)

    def _emit_unknown(self, face, now):
        """写一条 person_unknown。**唯一**写它的地方 —— 这样时间下限不会漏掉某条路径"""
        extra = {}
        if face.get("fuzzy") and face.get("candidate"):
            # 模糊带：不确定的情况要在记忆里**可见**，
            # 而不是被四舍五入成一个自信的答案
            extra = {
                "closest": face["candidate"],
                "closest_score": face["candidate_score"],
                "note": "相似度落在模糊带，未达确认阈值",
            }

        store.log_event(
            "person_unknown",
            detail="画面中出现未登记的人脸",
            level="warning",
            extra=extra or None,
        )
        self._last_unknown_at = now
        print(f"  ⚠️  检测到陌生人"
              + (f"（最接近 {face['candidate']} {face['candidate_score']}）"
                 if extra else ""))

    def _check_motion(self, detections, frame, now):
        """有运动但持续没有脸 —— 相机被遮挡/移动、或者只是有东西在动"""
        cfg = self._cfg
        if detections:
            self._motion_hits = 0
            self._motion_active = False
            self._prev_gray = None
            return

        import cv2
        import numpy as np

        # 缩到很小再比，够用且便宜得多
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (80, 60))
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        prev = getattr(self, "_prev_gray", None)
        self._prev_gray = gray

        if prev is None:
            return

        diff = cv2.absdiff(prev, gray)
        _, thresh = cv2.threshold(diff, int(cfg["motion_threshold"]), 255, cv2.THRESH_BINARY)
        ratio = float(np.count_nonzero(thresh)) / thresh.size

        if ratio > 0.01:
            self._motion_hits += 1
            # 按推理间隔折算：detect_interval_ms=200 时约每秒 5 帧
            needed = max(1, int(float(cfg["motion_seconds"]) * 1000 / float(cfg["detect_interval_ms"])))
            if self._motion_hits >= needed and not self._motion_active:
                self._motion_active = True
                store.log_event(
                    "motion_detected",
                    detail=f"画面中有运动，但没有检测到人脸（持续约 "
                           f"{cfg['motion_seconds']} 秒）",
                    level="info",
                )
        else:
            self._motion_hits = 0
            self._motion_active = False

    # ─────────────── 态势：行为分析 + 风险等级（Phase 5）───────────────

    def _pose_detector(self):
        """姿态推理器，懒加载且**只建一次** —— 每次 tick 新建等于每 250ms
        重新读一遍权重，而那正是「每次调用重新加载模型」那个老毛病。"""
        if self._pose_est is None:
            self._pose_est = PoseEstimator()
        return self._pose_est

    def _object_detector(self):
        """开放词表识物器（烘焙过的 YOLO-World），同上懒加载 + 缓存。"""
        if self._object_det is None:
            self._object_det = ObjectDetector()
        return self._object_det

    def _emotion_classifier(self):
        """表情推理器（FER+），同上懒加载 + 缓存。"""
        if self._emo_cls is None:
            self._emo_cls = EmotionClassifier()
        return self._emo_cls

    def _attach_emotions(self, bodies, poses, detections, frame):
        """给每副身体挂上「此刻的表情」—— 一个**中文短语**，取不到就不挂。

        ★ 用户 2026-09-14 拍板：**准不准不管，直接加上去**（翻掉了
          `emotion.py` 原来那条「没评估通过就不接」）。所以这里**不**看
          `confident` —— top-1 概率低照样显示，那是"判得虚"，不是"没判"。
        ★ 用户同一次说的另一半：「**信息框那里若有数据采集不到就不显示
          对应信息**」⇒ `can_judge()` 判不了时**没有 `emo` 这个键**，
          界面上那一行不出现。判不了的三条理由（没有脸 / 脸太小 / 侧脸背对）
          说的都是**数据本身拿不到**，正是这句话指的情形。
        ★ 挂在 `b` 上而不是另开一张表：`_publish()` 拿到的就是这批 dict
          （`behavior.result()["bodies"]` 是同一批对象，`head` / `posture`
          走的就是这条路）。挂这里 = 只挂一次、只读一次。
        """
        if not detections or not bodies:
            return
        _, frame_w = frame.shape[:2]
        for d in detections:
            j = body_for_face(d["bbox"], bodies)
            if j is None:                      # 这张脸没配到身体 → 无处可挂
                continue
            b = bodies[j]
            if b.get("emo"):                   # 同一副身体只认第一张脸
                continue
            facing = poses[j].get("facing") if j < len(poses) else None
            ok, _why = can_judge(d["bbox"], frame_w=frame_w, facing=facing)
            if not ok:
                continue
            patch = crop_face(frame, d["bbox"])
            if patch is None:
                continue
            top = pick(self._emotion_classifier().probs(patch))
            if not top:                        # 空概率 → 同一个"拿不到"
                continue
            b["emo"] = LABELS_ZH.get(top["label"], top["label"])

    def _assess_risk(self, detections, frame):
        """一 tick：姿态 + 识物 + 记忆 / 听觉 / 时钟 → 线索 → 等级 → 落库。

        ★ **单线程 tick，不另起线程。** `tracker.Tracker.update()` 原地改
          `self._tracks` 且**没有任何锁**，而行为分析要在这条主循环的追踪器上
          读快照 —— 两条线程一起碰就是数据竞争，且它只在时序凑巧时才复现。
          代价是这 41ms（识物中位 24.6ms@1280×720 + 姿态 16.5ms）落在主循环里，
          所以由 `BehaviorAnalyzer.due()` 节流到 250ms 一次。
        ★ 任何风险等级都**不调用 speaker / TTS**（用户拍板的硬规格）。
        ★ 图片推理的帧**不落盘**：这里只把等级与线索写进记忆，画面一个字节都不留。
        """
        now = time.time()
        if not self._behavior.due(now):
            return

        try:
            poses = self._pose_detector().detect(frame)
            # ★ **只调一次 `pose.detect()`**：`pose.bodies()` 是另一个入口，
            #   走它会把同一帧再推理一遍（一帧付两次 16.5ms）。
            #   它输出的每一项都带 bbox，正好能直接喂 BodyTracker。
            bodies = self._body_tracker.update(poses, detections)
            for b, p in zip(bodies, poses):
                b["posture"] = p["posture"]
                b["hands_up"] = p["hands_up"]
                # 上屏的头框（像素）。★ `analyze()` 已经算好了，别在这里
                #   另算一遍 —— 同一件事写两遍就会漂移。`kps` **不外带**：
                #   骨架不该挂在会到处传的这个 dict 上（硬规格：骨架不上屏）。
                b["head"] = p.get("head")
            # 表情（用户 2026-09-14 拍板接上）。★ **单独 try** —— 表情这一行
            # 是锦上添花，风险才是主线：模型起不来时应该"少一行字"，
            # 而不是"整条态势分析停摆"。
            try:
                self._attach_emotions(bodies, poses, detections, frame)
            except Exception as e:
                self._stats["emotion_errors"] += 1
                if self._stats["emotion_errors"] <= 3:
                    print(f"  ⚠️  表情推理出错: {type(e).__name__}: {e}")
            objects = self._object_detector().detect(frame)
            # ★ 查库失败与「家里没人」是两件事：失败时传 None，行为层会安静地
            #   少生成一条线索，而不是替用户编一个「家里没人」。
            try:
                home = store.who_is_home()
            except Exception:
                home = None
            try:
                events = store.query_events(minutes=1, limit=200)
            except Exception:
                events = []
        except Exception as e:
            self._stats["risk_errors"] += 1
            if self._stats["risk_errors"] <= 3:
                print(f"  ⚠️  态势分析出错: {type(e).__name__}: {e}")
            return

        out = self._behavior.tick(bodies, objects, home, events,
                                  hour=time.localtime().tm_hour, now=now)
        result = self._risk.update(out["clues"], now=now)
        result["at"] = now
        # ★ 每个人一份窗口（Phase 6b）。`alive` 不能省 —— 没有它，
        #   「这一 tick 没有新线索」与「这个人已经走出画面」就分不开。
        self._person_levels = self._person_risk.update(
            out.get("people") or {},
            [b.get("track_id") for b in (out.get("bodies") or ())],
            now=now)
        if result["should_write"]:
            # 写库失败时 `_last_risk_id` 保持 None（不留在上一次那条的 id 上）——
            # 横幅会退化成按「等级 + 线索集」记已读，而不是拿一条**别的**风险的
            # id 去顶。id 认错会让用户点掉一条、另一条跟着不出现。
            self._last_risk_id = self._write_risk(result)
        elif result["level"] != "high":
            self._last_risk_id = None
        self._last_risk = result
        self._stats["risk_ticks"] += 1

    def _risk_payload(self, p):
        """`assess()` 的结果 → 上屏那个字典。**全工程只剩这一处**把等级翻成
        界面上的说法（横幅 / 态势面板走的是 `risk_state()`，措辞同源）。

        ★ 低 / 中 / 高**三档都发**：这是 2026-09-14 人工验收**有意识翻掉**的
          一条 Phase 6b 前提（原来是「只发 mid / high」）。翻的理由是用户要的
          正是"低" —— 低是常态，过滤掉等于**每个人的框上永远是空的**，
          而那正是那次验收发现的问题。**代价是 10Hz 每人一份「低」**，认了。
        ★ 这里**不发 score / 权重** —— 界面上不摆内部数字（同一个先例：
          `heardWho()`）。线索只发一截 `short` 短语，且由前端决定**显示偏好**
          （那一截由开关控制，见 `prefs.person_clues_enabled()`）。
        """
        ev = p.get("evidence") or []
        top = ev[0] if ev else {}
        return {
            "level": p["level"],
            "zh": LEVEL_ZH.get(p["level"], p["level"]),
            # 权重最大的那一条（`evidence_of()` 已按权重从大到小排过）。
            # `short` 来自 `risk.CLUES` 的同一张表，缺了退回 `zh`。
            # 没有线索（= 低）时是空串，前端那一截自然不出现。
            "why": str(top.get("short") or top.get("zh") or ""),
        }

    def _write_risk(self, result):
        """写一条 `risk_elevated`。返回它的 id（Phase 6 的横幅按它记「已读」）。

        ★ `store.log_event` 的 docstring 说「不在词表里返回 None」，
          **代码实际是 `raise ValueError`** —— 所以「靠返回 None 兜底」是错的，
          `risk_elevated` 必须先真的进 `EVENT_TYPES`。
        """
        level = result["level"]
        detail = (f"风险等级「{LEVEL_ZH.get(level, level)}」："
                  f"{result.get('describe') or '没有线索'}")
        extra = {
            "level": level,
            "score": result["score"],
            "sources": list(result["sources"]),
            "evidence": [{"kind": e["kind"], "zh": e["zh"],
                          "detail": e.get("detail") or "",
                          "weight": e["weight"]} for e in result["evidence"]],
        }
        try:
            return store.log_event("risk_elevated", detail=detail,
                                   level="warning", extra=extra)
        except Exception as e:
            print(f"  ⚠️  风险事件没写进记忆: {type(e).__name__}: {e}")
            return None

    def risk_state(self):
        """最近一次的风险评估 + 行为分析状态（给状态接口 / Phase 6 的 SSE）。

        ★ `risk_id` 取自 `_last_risk_id` 而不是 `_last_risk` 里的那一份 ——
          后者只在写库那一 tick 存在，而横幅要**一直**能按它记「已读」。
        ★ 这里**不含轨迹、不含骨架、不含 trackId 的坐标**（硬规格）。
          `bodies` 那一份只在 `BehaviorAnalyzer` 里，没有往外发。
        """
        r = dict(self._last_risk)
        r["risk_id"] = self._last_risk_id
        r["behavior"] = self._behavior.status()
        r["risk"] = self._risk.stats()
        # 每个人那一层的计数。**只有计数** —— `PersonRisk.stats()` 里
        # 没有 track_id，也没有任何人的名字。
        r["person"] = self._person_risk.stats()
        return r

    # ─────────────── 状态 ───────────────

    def status(self):
        people = store.list_people()
        reg_with_face = [p for p in people if p["has_face"]]
        return {
            "running": self.running,
            "model_loaded": self.model_loaded,
            "model": self._cfg["model"],
            "camera": camera.status(),
            "stats": dict(self._stats),
            "present": list(self._present.keys()),
            "registered": len(people),
            "registered_with_face": len(reg_with_face),
            "unknown_recent": len(self._unknown_recent),
            #: 态势。**只报等级与线索，不报轨迹 / 骨架**（硬规格：那些不上屏）
            "risk": self.risk_state(),
            #: 头框上跟不跟着显示线索。**由服务端下发**，页面里不许再存一份 ——
            #: 前端自己记（localStorage）就会出现「这台机器上开着、那台上关着」，
            #: 而它是个**模块的**偏好。每 2 秒现读一次，勾完立刻生效。
            "person_clues": person_clues_enabled(),
        }


#: 全局单例
vision = VisionModule()
