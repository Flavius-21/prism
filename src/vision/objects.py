"""识物 —— YOLO-World 开放词表检测

两层，**故意分开**（与 `pose.py` / `emotion.py` 同一个形状）：

1. **纯函数**（模块级）：`box_area()` / `dedupe()` / `clean()`。输入是检测框列表，
   输出是"能上界面的一份"。不碰模型、不碰设备。
2. **推理**：`ObjectDetector`。懒加载权重，失败后粘住。

## ★ 运行时零 CLIP 依赖 —— 靠的是烘焙，不是运气

词表（36 条）在 `scripts/bake_world_vocab.py` 里就被编码成 `txt_feats` 张量
**写进权重文件**了。所以这里**绝不调 `set_classes()`**：上游
`ultralytics/nn/text_model.py` 顶层那句 `import clip` 一旦失败会去装
`git+https://github.com/ultralytics/CLIP.git`，而这台机器 **github 不通**
（实测 21062ms 超时）。这条不是"优化"，是这台机器上唯一走得通的路。

★ 加载时**复验词表**（`_check_names`）—— 那是烘焙脚本最后一条断言的运行时对应物。
词表顺序即类别索引，对不上时的表现是**框上的名字全是错的，而画面上看起来
完全正常**：一把刀被标成「背包」，没有任何东西会报错。

## ★ 物品不写事件

用户拍板 + 计划原文：「**物品不写事件**，只在面板显示 + 工具查询」。
`weapon` 组的物品会喂给风险引擎当**线索**（`risk.py` 读 `group`），
但这一层自己不落库、不发声、不通知。

## 为什么必须去重

词表里有近义词对（`knife`/`kitchen knife`、`bottle`/`wine bottle`/`glass bottle`、
`package`/`backpack`/`box`）—— YOLO-World 在**同一件实物**上会同时点亮多个标签。
不去重的话面板会把一把刀显示成三件东西，而风险引擎正是读这个列表的。
`dedupe()` 用的 IoU 和追踪器**共用同一把尺子**（`tracker.iou`）——
两处各写一份就是「同一份东西写两遍就会漂移」。
"""

from src.vision import vocab
from src.vision.tracker import iou as box_iou

#: 低于这个分数当没看见。YOLO-World 的开放词表在生僻词上会给一堆 0.1–0.2 的
#: 虚检测，0.30 是"宁可漏一个，不许面板上挂着不存在的东西"。
CONF_MIN = 0.30

#: 框宽不足画面宽的这个比例 → 丢掉。远处的一个 8px 的"瓶子"判不出是什么，
#: 而它会一直占着面板上的一行。
MIN_BOX_RATIO = 0.02

#: 一帧最多显示几件。36 条词表全点亮时面板会没法看，风险引擎也会被淹。
MAX_ITEMS = 12

#: 两个框 IoU ≥ 它就当**同一件实物**，只留分高的那个（近义词去重）。
#: 取 0.60 而不是 0.30：同一件实物被两个标签框住时重叠极高，
#: 而两件真的挨着的物品（桌上的两个杯子）不该被合成一件。
DEDUPE_IOU = 0.60

#: 这些组不进结果。`person` 由人脸/姿态那条线负责，词表里留着它只是因为它
#: 是 YOLO-World 的原生类别、烘焙时绕不开。
SKIP_GROUPS = ("person",)


# ─────────────── 纯函数 ───────────────

def box_area(box):
    """框 `[x, y, w, h]` 的像素面积；框非法时 0。"""
    if not box or len(box) < 4:
        return 0.0
    return max(0.0, float(box[2])) * max(0.0, float(box[3]))


def dedupe(dets, iou_min=DEDUPE_IOU):
    """近义词去重：同一件实物被点亮多个标签时只留分数最高的那个。

    Args:
        dets: `[{"bbox", "score", ...}, ...]`。后面的字段原样带过去。
        iou_min: 两个框重叠到这个程度就当它们是同一件东西。
    """
    order = sorted(range(len(dets)),
                   key=lambda i: (-float(dets[i]["score"]),
                                  -box_area(dets[i]["bbox"]), i))
    kept = []
    for i in order:
        b = dets[i]["bbox"]
        if any(box_iou(b, dets[j]["bbox"]) >= iou_min for j in kept):
            continue
        kept.append(i)
    return [dets[i] for i in kept]


def clean(dets, frame_w=None, conf_min=CONF_MIN, dedupe_iou=DEDUPE_IOU,
          max_items=MAX_ITEMS, skip_groups=SKIP_GROUPS):
    """原始检测 → 面板/风险引擎真正要用的一份。

    **一件实物一行**（去重后），按面积从大到小 —— 近的东西先显示。

    Args:
        dets: `[{"bbox", "score", "en"}, ...]`（`detect_raw()` 的产物）。
        frame_w: 这一帧的真实宽度（不是配置里的数）；None = 不按大小拦。

    Returns:
        `[{"bbox", "score", "en", "zh", "group", "area"}, ...]`
    """
    kept = []
    for d in dets or ():
        box = list(d.get("bbox") or ())
        if len(box) < 4:
            continue
        x, y, w, h = (float(v) for v in box[:4])
        if w <= 0 or h <= 0:
            continue
        score = float(d.get("score", 0.0))
        if score < conf_min:
            continue
        if frame_w and w < float(frame_w) * MIN_BOX_RATIO:
            continue
        en = str(d.get("en", ""))
        group = vocab.group_of(en)
        if group in skip_groups:
            continue
        kept.append({
            "bbox": [x, y, w, h],
            "score": round(score, 3),
            "en": en,
            "zh": vocab.zh_of(en),
            "group": group,
            "area": round(w * h, 1),
        })
    kept = dedupe(kept, iou_min=dedupe_iou)
    kept.sort(key=lambda d: -d["area"])
    return kept[:max_items]


# ─────────────── 推理 ───────────────

class ObjectDetector:
    """一帧图 → 物品列表。**懒加载、只加载一次、失败后粘住**

    ★ 词表**不在这个类里**，也不在构造参数里 —— 它烘焙在权重里，
      唯一的一份定义是 `src/vision/vocab.py`。
    """

    def __init__(self, weights=None, conf=CONF_MIN, iou=0.5, imgsz=640,
                 device="cpu", warmup=True):
        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.device = str(device)
        self.warmup = bool(warmup)
        if weights is None:
            from src import paths
            #: ★ 是**烘焙产物**，不是 `WORLD_BASE_WEIGHTS`。跑错了那个的话
            #: 词表是 COCO 的 80 类，框上的名字与词表毫无关系。
            weights = paths.WORLD_WEIGHTS
        self.weights = str(weights)
        self._model = None
        self._error = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def error(self):
        """上次加载失败的原因（没失败过就是 None）。"模型起不来"和
        "这一帧里没东西"必须能分辨 —— 界面要显示的正是前者。"""
        return self._error

    def model(self):
        """底层的 ultralytics 模型，按需加载。

        ★ `ultralytics` 在**函数里** import：它顶层拖 torch，而本项目已经
          栽过一次"顶层 import 重库把别的工具拖垮"。★ 加载完立刻复验词表。
        """
        if self._model is not None:
            return self._model
        if self._error:
            raise RuntimeError(self._error)
        try:
            from ultralytics import YOLO
            m = YOLO(self.weights)
            self._check_names(m)
            self._model = m
        except Exception as e:                      # noqa: BLE001 —— 要的就是粘住
            self._error = f"识物模型加载失败：{type(e).__name__}: {e}"
            raise RuntimeError(self._error) from e
        if self.warmup:
            self._warmup(self._model)
        return self._model

    @staticmethod
    def _check_names(model):
        """权重里的词表必须与 `vocab.en_names()` **逐位相同**。

        ★ 顺序即索引。对不上 = 框上的名字全是错的，且**看起来完全正常** ——
          所以这件事宁可不启动，也不能带着错位跑。
        """
        got = (list(model.names.values()) if isinstance(model.names, dict)
               else list(model.names))
        want = list(vocab.en_names())
        if got != want:
            raise RuntimeError(
                f"权重里的词表与 src/vision/vocab.py 对不上："
                f"权重 {len(got)} 条、词表 {len(want)} 条。"
                f"★ 词表顺序即类别索引，错位时框上的名字会全是错的而画面上"
                f"看起来正常。改了 vocab.py 必须重跑 "
                f"scripts/bake_world_vocab.py 重新烘焙。")

    def _warmup(self, model):
        """拿纯黑图先跑一次。第一次 `predict()` 里含模型初始化，实测比稳定态
        慢一个量级；不预热的话，那一次会**老老实实发生在真人走进画面的那一帧**。"""
        try:
            import numpy as np
            model.predict(np.zeros((480, 640, 3), dtype=np.uint8),
                          verbose=False, device=self.device)
        except Exception:                           # noqa: BLE001
            pass

    def detect_raw(self, frame):
        """一帧 → `[{"bbox": [x, y, w, h], "score", "en"}]`。**纯的**：
        不筛、不去重、不查词表分组。框是像素坐标、左上角 + 宽高
        （与 `face_engine.detect()` 同一个约定）。"""
        model = self.model()
        names = model.names
        res = model.predict(frame, conf=self.conf, iou=self.iou,
                            imgsz=self.imgsz, verbose=False, device=self.device)
        out = []
        for r in res:
            boxes = getattr(r, "boxes", None)
            if boxes is None or len(boxes) == 0:
                continue
            xyxy = boxes.xyxy.tolist()
            scores = boxes.conf.tolist()
            clss = boxes.cls.tolist()
            for (x1, y1, x2, y2), sc, c in zip(xyxy, scores, clss):
                k = int(c)
                en = names.get(k) if isinstance(names, dict) else names[k]
                out.append({
                    "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    "score": float(sc),
                    "en": str(en),
                })
        return out

    def detect(self, frame):
        """一帧 → 去重筛过的一份（`detect_raw` + `clean`）。
        ★ `frame_w` 取自这一帧的真实宽度，不是配置里的数。"""
        w = frame.shape[1] if hasattr(frame, "shape") else None
        return clean(self.detect_raw(frame), frame_w=w)
